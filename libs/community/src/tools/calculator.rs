//! A calculator for arithmetic expressions, like `Calculator` of LangChain
//! JS, with a small evaluator written for the purpose instead of a general
//! expression language.
//!
//! No network access, no environment variables, no keys.

use std::fmt;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::common::{definition, parse_args};

/// Longest expression accepted, in bytes.
pub const MAX_EXPRESSION_BYTES: usize = 1000;
/// Deepest nesting of parentheses accepted.
pub const MAX_DEPTH: usize = 32;

const DESCRIPTION: &str = "Useful for getting the result of a math expression. The input to \
     this tool should be a valid mathematical expression that could be executed by a simple \
     calculator, using + - * / % ^, parentheses, the constants pi and e, and the functions \
     sqrt, abs, ln, log (base 10), sin, cos, tan (radians), min, max, floor, ceil and round.";

/// Evaluates arithmetic expressions: `+ - * / %` (remainder), `^` (power,
/// right-associative and binding tighter than unary minus, so `-2^2` is
/// -4), parentheses, unary `+`/`-`, decimal and scientific numbers, the
/// constants `pi` and `e`, and the functions `sqrt`, `abs`, `ln`, `log`
/// (base 10), `sin`, `cos`, `tan` (radians), `min`, `max` (one or more
/// arguments), `floor`, `ceil` and `round`.
///
/// Expressions are at most [`MAX_EXPRESSION_BYTES`] long and nest at most
/// [`MAX_DEPTH`] parentheses; evaluation uses explicit stacks, not
/// recursion. Division by zero, results that are not real numbers (such as
/// `sqrt(-1)`) and overflow are errors the model can read.
///
/// ```
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::tools::Calculator;
/// use langchain_core::Tool;
/// use serde_json::json;
///
/// let calculator = Calculator::new();
/// assert_eq!(calculator.call(json!({"input": "2 * (3 + 4) ^ 2"})).await?, "98");
/// # Ok(())
/// # }
/// ```
pub struct Calculator {
    definition: ToolDefinition,
}

impl fmt::Debug for Calculator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Calculator").field("name", &self.definition.name).finish()
    }
}

impl Default for Calculator {
    fn default() -> Self {
        Self::new()
    }
}

/// Arguments of [`Calculator`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CalculatorInput {
    /// The expression to evaluate, such as `2 * (3 + 4)`.
    pub input: String,
}

impl Calculator {
    /// The tool, named `calculator`.
    pub fn new() -> Self {
        Self { definition: definition::<CalculatorInput>("calculator", DESCRIPTION) }
    }

    /// Renames the tool. Names are 1 to 64 ASCII letters, digits, `_` or `-`.
    pub fn with_name(mut self, name: &str) -> Result<Self> {
        self.definition.name = name.to_owned();
        self.definition.validate()?;
        Ok(self)
    }
}

#[async_trait]
impl Tool for Calculator {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let CalculatorInput { input } = parse_args(args)?;
        evaluate(&input).map(format_number)
    }
}

/// Evaluates `expression`; see [`Calculator`] for the syntax.
pub fn evaluate(expression: &str) -> Result<f64> {
    if expression.len() > MAX_EXPRESSION_BYTES {
        return Err(invalid(format!(
            "the expression is longer than {MAX_EXPRESSION_BYTES} characters"
        )));
    }
    let tokens = tokenize(expression)?;
    if tokens.is_empty() {
        return Err(invalid("the expression is empty".into()));
    }
    let program = to_postfix(&tokens)?;
    run(&program)
}

/// Writes integers without a fraction and other numbers in their shortest
/// form.
pub fn format_number(value: f64) -> String {
    if value == 0.0 {
        return "0".into();
    }
    if value.fract() == 0.0 && value.abs() < 1e15 {
        return format!("{value:.0}");
    }
    format!("{value}")
}

fn invalid(message: String) -> Error {
    Error::InvalidInput(message)
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Token {
    Number(f64),
    Name(Function),
    Constant(f64),
    Op(char),
    Open,
    Close,
    Comma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Function {
    Sqrt,
    Abs,
    Ln,
    Log,
    Sin,
    Cos,
    Tan,
    Min,
    Max,
    Floor,
    Ceil,
    Round,
}

impl Function {
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "sqrt" => Self::Sqrt,
            "abs" => Self::Abs,
            "ln" => Self::Ln,
            "log" => Self::Log,
            "sin" => Self::Sin,
            "cos" => Self::Cos,
            "tan" => Self::Tan,
            "min" => Self::Min,
            "max" => Self::Max,
            "floor" => Self::Floor,
            "ceil" => Self::Ceil,
            "round" => Self::Round,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Sqrt => "sqrt",
            Self::Abs => "abs",
            Self::Ln => "ln",
            Self::Log => "log",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tan => "tan",
            Self::Min => "min",
            Self::Max => "max",
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::Round => "round",
        }
    }

    fn variadic(self) -> bool {
        matches!(self, Self::Min | Self::Max)
    }

    fn apply(self, args: &[f64]) -> Result<f64> {
        if self.variadic() {
            if args.is_empty() {
                return Err(invalid(format!("{} needs at least one argument", self.name())));
            }
        } else if args.len() != 1 {
            return Err(invalid(format!("{} takes exactly one argument", self.name())));
        }
        let x = args.first().copied().unwrap_or_default();
        let value = match self {
            Self::Sqrt if x < 0.0 => {
                return Err(invalid("the square root of a negative number is not real".into()));
            }
            Self::Ln | Self::Log if x <= 0.0 => {
                return Err(invalid("logarithms are only defined for positive numbers".into()));
            }
            Self::Sqrt => x.sqrt(),
            Self::Abs => x.abs(),
            Self::Ln => x.ln(),
            Self::Log => x.log10(),
            Self::Sin => x.sin(),
            Self::Cos => x.cos(),
            Self::Tan => x.tan(),
            Self::Floor => x.floor(),
            Self::Ceil => x.ceil(),
            Self::Round => x.round(),
            Self::Min => args.iter().copied().fold(f64::INFINITY, f64::min),
            Self::Max => args.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        };
        Ok(value)
    }
}

fn tokenize(text: &str) -> Result<Vec<Token>> {
    let bytes = text.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        match c {
            b' ' | b'\t' | b'\n' | b'\r' => i += 1,
            b'0'..=b'9' | b'.' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                // An exponent only when digits follow, so `2e` stays `2` and `e`.
                if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                    let mut j = i + 1;
                    if j < bytes.len() && matches!(bytes[j], b'+' | b'-') {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j].is_ascii_digit() {
                        while j < bytes.len() && bytes[j].is_ascii_digit() {
                            j += 1;
                        }
                        i = j;
                    }
                }
                let literal = &text[start..i];
                let value: f64 =
                    literal.parse().map_err(|_| invalid(format!("`{literal}` is not a number")))?;
                if !value.is_finite() {
                    return Err(invalid(format!("`{literal}` is too large")));
                }
                tokens.push(Token::Number(value));
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let name = text[start..i].to_ascii_lowercase();
                let token = match name.as_str() {
                    "pi" => Token::Constant(std::f64::consts::PI),
                    "e" => Token::Constant(std::f64::consts::E),
                    _ => Token::Name(Function::from_name(&name).ok_or_else(|| {
                        invalid(format!("unknown name `{}`", super::common::shorten(&name, 40)))
                    })?),
                };
                tokens.push(token);
            }
            b'+' | b'-' | b'*' | b'/' | b'%' | b'^' => {
                tokens.push(Token::Op(char::from(c)));
                i += 1;
            }
            b'(' => {
                tokens.push(Token::Open);
                i += 1;
            }
            b')' => {
                tokens.push(Token::Close);
                i += 1;
            }
            b',' => {
                tokens.push(Token::Comma);
                i += 1;
            }
            _ => {
                let shown = text[i..].chars().next().unwrap_or('?');
                return Err(invalid(format!("unexpected character `{shown}`")));
            }
        }
    }
    Ok(tokens)
}

/// A step of the postfix program.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Step {
    Push(f64),
    Binary(char),
    Negate,
    Call(Function, usize),
}

/// What waits on the operator stack.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Pending {
    Binary(char),
    Negate,
    /// An open parenthesis; for a call, the function and its argument count
    /// so far.
    Group(Option<(Function, usize)>),
}

fn precedence(op: Pending) -> u8 {
    match op {
        Pending::Binary('+' | '-') => 1,
        Pending::Binary('^') => 4,
        Pending::Binary(_) => 2,
        Pending::Negate => 3,
        Pending::Group(_) => 0,
    }
}

/// Shunting-yard: infix tokens to a postfix program, with explicit stacks.
fn to_postfix(tokens: &[Token]) -> Result<Vec<Step>> {
    let mut output = Vec::with_capacity(tokens.len());
    let mut stack: Vec<Pending> = Vec::new();
    let mut depth = 0usize;
    // Whether the next token must start an operand.
    let mut expect_operand = true;
    let mut index = 0;
    while index < tokens.len() {
        let token = tokens[index];
        match token {
            Token::Number(value) | Token::Constant(value) => {
                if !expect_operand {
                    return Err(invalid("a number cannot follow another operand".into()));
                }
                output.push(Step::Push(value));
                expect_operand = false;
            }
            Token::Name(function) => {
                if !expect_operand {
                    return Err(invalid("a function cannot follow an operand".into()));
                }
                if tokens.get(index + 1) != Some(&Token::Open) {
                    return Err(invalid(format!("`{}` must be followed by `(`", function.name())));
                }
                depth += 1;
                if depth > MAX_DEPTH {
                    return Err(invalid(format!("parentheses nest deeper than {MAX_DEPTH}")));
                }
                stack.push(Pending::Group(Some((function, 0))));
                index += 1;
            }
            Token::Open => {
                if !expect_operand {
                    return Err(invalid("`(` cannot follow an operand".into()));
                }
                depth += 1;
                if depth > MAX_DEPTH {
                    return Err(invalid(format!("parentheses nest deeper than {MAX_DEPTH}")));
                }
                stack.push(Pending::Group(None));
            }
            Token::Op(op) if expect_operand => match op {
                '-' => stack.push(Pending::Negate),
                '+' => {}
                _ => return Err(invalid(format!("`{op}` is missing its left operand"))),
            },
            Token::Op(op) => {
                let incoming = Pending::Binary(op);
                let right_associative = op == '^';
                while let Some(&top) = stack.last() {
                    let pops = !matches!(top, Pending::Group(_))
                        && (precedence(top) > precedence(incoming)
                            || (precedence(top) == precedence(incoming) && !right_associative));
                    if !pops {
                        break;
                    }
                    stack.pop();
                    output.push(step_of(top));
                }
                stack.push(incoming);
                expect_operand = true;
            }
            Token::Comma => {
                if expect_operand {
                    return Err(invalid("an argument is missing before `,`".into()));
                }
                pop_to_group(&mut stack, &mut output)?;
                match stack.last_mut() {
                    Some(Pending::Group(Some((_, count)))) => *count += 1,
                    _ => {
                        return Err(invalid(
                            "`,` is only allowed between function arguments".into(),
                        ));
                    }
                }
                expect_operand = true;
            }
            Token::Close => {
                let empty_call = expect_operand
                    && matches!(stack.last(), Some(Pending::Group(Some(_))))
                    && index > 0
                    && tokens[index - 1] == Token::Open;
                if expect_operand && !empty_call {
                    return Err(invalid("an operand is missing before `)`".into()));
                }
                pop_to_group(&mut stack, &mut output)?;
                match stack.pop() {
                    Some(Pending::Group(Some((function, count)))) => {
                        let count = if empty_call { 0 } else { count + 1 };
                        output.push(Step::Call(function, count));
                    }
                    Some(Pending::Group(None)) => {}
                    _ => return Err(invalid("`)` has no matching `(`".into())),
                }
                depth -= 1;
                expect_operand = false;
            }
        }
        index += 1;
    }
    if expect_operand {
        return Err(invalid("the expression ends without an operand".into()));
    }
    while let Some(top) = stack.pop() {
        if matches!(top, Pending::Group(_)) {
            return Err(invalid("`(` is never closed".into()));
        }
        output.push(step_of(top));
    }
    Ok(output)
}

fn pop_to_group(stack: &mut Vec<Pending>, output: &mut Vec<Step>) -> Result<()> {
    loop {
        match stack.last() {
            Some(Pending::Group(_)) => return Ok(()),
            Some(&top) => {
                stack.pop();
                output.push(step_of(top));
            }
            None => return Err(invalid("`)` or `,` has no matching `(`".into())),
        }
    }
}

fn step_of(pending: Pending) -> Step {
    match pending {
        Pending::Binary(op) => Step::Binary(op),
        // Groups never reach the output; negation is the only other kind.
        Pending::Negate | Pending::Group(_) => Step::Negate,
    }
}

fn run(program: &[Step]) -> Result<f64> {
    let malformed = || invalid("the expression is malformed".into());
    let mut values: Vec<f64> = Vec::new();
    for step in program {
        let value = match *step {
            Step::Push(value) => value,
            Step::Negate => -values.pop().ok_or_else(malformed)?,
            Step::Binary(op) => {
                let right = values.pop().ok_or_else(malformed)?;
                let left = values.pop().ok_or_else(malformed)?;
                binary(op, left, right)?
            }
            Step::Call(function, count) => {
                if count > values.len() {
                    return Err(malformed());
                }
                let args = values.split_off(values.len() - count);
                function.apply(&args)?
            }
        };
        if value.is_nan() {
            return Err(invalid("the result is not a real number".into()));
        }
        if value.is_infinite() {
            return Err(invalid("the result is too large (overflow)".into()));
        }
        values.push(value);
    }
    match values.as_slice() {
        [value] => Ok(*value),
        _ => Err(malformed()),
    }
}

fn binary(op: char, left: f64, right: f64) -> Result<f64> {
    Ok(match op {
        '+' => left + right,
        '-' => left - right,
        '*' => left * right,
        '/' | '%' if right == 0.0 => return Err(invalid("division by zero".into())),
        '/' => left / right,
        '%' => left % right,
        '^' => left.powf(right),
        _ => return Err(invalid(format!("unknown operator `{op}`"))),
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::float_cmp, clippy::panic)]

    use serde_json::json;

    use super::*;

    fn eval(text: &str) -> f64 {
        evaluate(text).unwrap_or_else(|e| panic!("{text}: {e}"))
    }

    fn fails(text: &str, needle: &str) {
        let error = evaluate(text).unwrap_err().to_string();
        assert!(error.contains(needle), "{text}: {error}");
    }

    #[test]
    fn arithmetic_and_precedence() {
        assert_eq!(eval("1 + 2 * 3"), 7.0);
        assert_eq!(eval("(1 + 2) * 3"), 9.0);
        assert_eq!(eval("10 - 4 - 3"), 3.0);
        assert_eq!(eval("100 / 10 / 5"), 2.0);
        assert_eq!(eval("7 % 4"), 3.0);
        assert_eq!(eval("-7 % 4"), -3.0);
        assert_eq!(eval("2 ^ 3 ^ 2"), 512.0);
        assert_eq!(eval("(2 ^ 3) ^ 2"), 64.0);
        assert_eq!(eval("2 * 3 ^ 2"), 18.0);
        assert_eq!(eval("1.5 * 4"), 6.0);
        assert_eq!(eval(".5 + .25"), 0.75);
        assert_eq!(eval("1e3 + 2.5E-1"), 1000.25);
        assert_eq!(eval("  42  "), 42.0);
    }

    #[test]
    fn unary_operators() {
        assert_eq!(eval("-3"), -3.0);
        assert_eq!(eval("+3"), 3.0);
        assert_eq!(eval("--3"), 3.0);
        assert_eq!(eval("-2 ^ 2"), -4.0);
        assert_eq!(eval("(-2) ^ 2"), 4.0);
        assert_eq!(eval("2 ^ -1"), 0.5);
        assert_eq!(eval("3 * -2"), -6.0);
        assert_eq!(eval("3 - -2"), 5.0);
        assert_eq!(eval("-(1 + 2) * 2"), -6.0);
    }

    #[test]
    fn constants_and_functions() {
        assert_eq!(eval("pi"), std::f64::consts::PI);
        assert_eq!(eval("e"), std::f64::consts::E);
        fails("2e", "another operand");
        assert_eq!(eval("sqrt(16)"), 4.0);
        assert_eq!(eval("abs(-3.5)"), 3.5);
        assert_eq!(eval("ln(e)"), 1.0);
        assert_eq!(eval("log(1000)"), 3.0);
        assert!(eval("sin(pi)").abs() < 1e-12);
        assert_eq!(eval("cos(0)"), 1.0);
        assert!((eval("tan(pi / 4)") - 1.0).abs() < 1e-12);
        assert_eq!(eval("min(3, 1, 2)"), 1.0);
        assert_eq!(eval("max(3, 1 + 9, 2)"), 10.0);
        assert_eq!(eval("max(5)"), 5.0);
        assert_eq!(eval("floor(2.7) + ceil(2.1) + round(2.5)"), 8.0);
        assert_eq!(eval("SQRT(4)"), 2.0);
        assert_eq!(eval("sqrt(max(4, 9)) * -min(1, 2)"), -3.0);
        assert_eq!(eval("round(-0.4)"), 0.0);
    }

    #[test]
    fn readable_errors() {
        fails("1 / 0", "division by zero");
        fails("1 % 0", "division by zero");
        fails("1 / (2 - 2)", "division by zero");
        fails("sqrt(-1)", "not real");
        fails("ln(0)", "positive");
        fails("log(-2)", "positive");
        fails("10 ^ 400", "overflow");
        fails("1e308 * 10", "overflow");
        fails("(-8) ^ (1/3)", "not a real number");
        fails("", "empty");
        fails("   ", "empty");
        fails("1 +", "without an operand");
        fails("* 2", "left operand");
        fails("2 3", "another operand");
        fails("2 (3)", "cannot follow");
        fails("(1 + 2", "never closed");
        fails("1 + 2)", "no matching");
        fails("()", "missing");
        fails("min()", "at least one");
        fails("sqrt(1, 2)", "exactly one");
        fails("sqrt()", "exactly one");
        fails("sqrt 4", "followed by `(`");
        fails("foo(1)", "unknown name `foo`");
        fails("x + 1", "unknown name");
        fails("1, 2", "no matching");
        fails("(1, 2)", "only allowed");
        fails("min(1,)", "missing before `)`");
        fails("min(,1)", "missing before `,`");
        fails("1 & 2", "unexpected character `&`");
        fails("1..2", "not a number");
        fails("2 ** 3", "left operand");
        fails("import os", "unknown name");
    }

    #[test]
    fn bounds_length_and_depth() {
        let long = format!("1{}", " + 1".repeat(MAX_EXPRESSION_BYTES / 4));
        fails(&long, "longer than");
        let ok = format!("{}1{}", "(".repeat(MAX_DEPTH), ")".repeat(MAX_DEPTH));
        assert_eq!(eval(&ok), 1.0);
        let deep = format!("{}1{}", "(".repeat(MAX_DEPTH + 1), ")".repeat(MAX_DEPTH + 1));
        fails(&deep, "nest deeper");
        let deep_calls = format!("{}1{}", "abs(".repeat(MAX_DEPTH + 1), ")".repeat(MAX_DEPTH + 1));
        fails(&deep_calls, "nest deeper");
        // Many unary minus signs do not nest and stay within the length.
        let minus = format!("{}1", "-".repeat(500));
        assert_eq!(eval(&minus), 1.0);
        // Sequential groups are fine: depth is the nesting, not the count.
        let flat = vec!["(1)"; 200].join("+");
        assert_eq!(eval(&flat), 200.0);
    }

    #[test]
    fn formats_numbers() {
        assert_eq!(format_number(98.0), "98");
        assert_eq!(format_number(-0.0), "0");
        assert_eq!(format_number(0.5), "0.5");
        assert_eq!(format_number(1e20), "100000000000000000000");
        assert_eq!(format_number(1.0 / 3.0), "0.3333333333333333");
    }

    #[tokio::test]
    async fn runs_as_a_tool() {
        let tool = Calculator::new();
        assert_eq!(tool.definition().name, "calculator");
        assert_eq!(tool.definition().parameters["type"], "object");
        assert_eq!(tool.call(json!({"input": "2 * (3 + 4) ^ 2"})).await.unwrap(), "98");
        let error = tool.call(json!({"input": "1/0"})).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)));
        assert!(tool.call(json!({"expression": "1"})).await.is_err());
        assert!(tool.call(json!({"input": 5})).await.is_err());
        assert!(Calculator::new().with_name("bad name").is_err());
        assert_eq!(Calculator::new().with_name("calc").unwrap().definition().name, "calc");
    }
}
