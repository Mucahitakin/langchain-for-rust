//! A port of the parts of Python's `argparse` the command line uses:
//! `parse_args` with subparsers, abbreviations, combined short flags,
//! mutually exclusive groups, types and choices, with argparse's messages,
//! and the usage line with its wrapping. The parser tree is
//! [`spec::P_MAIN`], generated from Python's `build_parser`.

pub mod spec;

use std::collections::{BTreeMap, HashSet};

use serde_json::Value;

/// What an action does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// `store`.
    Store,
    /// `store_const`.
    StoreConst,
    /// `store_true`.
    StoreTrue,
    /// `store_false`.
    StoreFalse,
    /// `append`.
    Append,
    /// The command line's own help screen action (`_ShowHelp`).
    ShowHelp,
    /// argparse's own `help`.
    Help,
    /// `version`.
    Version,
    /// Subcommands.
    SubParsers,
    /// `BooleanOptionalAction`.
    BooleanOptional,
}

/// How many arguments an action takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nargs {
    /// `None`: exactly one.
    One,
    /// `?`.
    Optional,
    /// `*`.
    ZeroOrMore,
    /// `+`.
    OneOrMore,
    /// `A...`: a subcommand and its arguments.
    Parser,
    /// `0`: a flag.
    Zero,
}

/// The `const` of an action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Const {
    /// A string.
    Str(&'static str),
    /// A boolean.
    Bool(bool),
}

/// The `default` of an action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Def {
    /// `argparse.SUPPRESS`: not set.
    Suppress,
    /// `None`.
    None,
    /// A string.
    Str(&'static str),
    /// A boolean.
    Bool(bool),
    /// An empty list.
    EmptyList,
}

/// The `type` of an action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    /// No conversion.
    Str,
    /// `int`.
    Int,
    /// Python's `positive_int`.
    PositiveInt,
    /// Python's `non_negative_int`.
    NonNegativeInt,
    /// Python's `shell_allow_list_arg`.
    ShellAllowList,
    /// Python's `program_arg`.
    ProgramArg,
}

/// One `add_argument`.
#[derive(Debug)]
pub struct ActionSpec {
    /// What it does.
    pub kind: Kind,
    /// Option strings; empty for a positional.
    pub opts: &'static [&'static str],
    /// Where the value goes.
    pub dest: &'static str,
    /// How many arguments.
    pub nargs: Nargs,
    /// `const`.
    pub konst: Option<Const>,
    /// `default`.
    pub default: Def,
    /// `type`.
    pub ty: Ty,
    /// `choices`.
    pub choices: &'static [&'static str],
    /// `required`.
    pub required: bool,
    /// `metavar`.
    pub metavar: Option<&'static str>,
    /// `help=argparse.SUPPRESS`.
    pub help_suppressed: bool,
    /// The subcommands of a [`Kind::SubParsers`] action.
    pub subparsers: &'static [SubSpec],
}

/// A subcommand.
#[derive(Debug)]
pub struct SubSpec {
    /// Its name.
    pub name: &'static str,
    /// Other names.
    pub aliases: &'static [&'static str],
    /// Its parser.
    pub parser: &'static ParserSpec,
}

/// One parser.
#[derive(Debug)]
pub struct ParserSpec {
    /// The subcommand path, `""` for the main parser.
    pub path: &'static str,
    /// Its actions in order.
    pub actions: &'static [ActionSpec],
    /// Mutually exclusive groups, as action indices.
    pub groups: &'static [&'static [usize]],
    /// The usage parts (`_get_actions_usage_parts`).
    pub usage_parts: &'static [&'static str],
    /// Where the positional usage parts start.
    pub usage_pos_start: usize,
}

/// Parsed values by `dest`, Python's `Namespace`.
pub type Values = BTreeMap<String, Value>;

/// Why parsing stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stop {
    /// `parser.error(message)`: usage and the message, exit code 2.
    Error {
        /// The parser that reports it.
        parser: &'static str,
        /// The message.
        message: String,
    },
    /// A help action of the parser at this path.
    Help {
        /// The parser path.
        parser: &'static str,
        /// argparse's own help rather than the command line's screen.
        argparse_help: bool,
    },
    /// `--version`.
    Version,
}

/// argparse's `_get_action_name`.
fn action_name(action: &ActionSpec) -> String {
    if !action.opts.is_empty() {
        action.opts.join("/")
    } else if let Some(metavar) = action.metavar {
        metavar.to_owned()
    } else {
        action.dest.to_owned()
    }
}

fn arg_error(action: Option<&ActionSpec>, message: impl Into<String>) -> String {
    let message = message.into();
    match action {
        Some(action) => format!("argument {}: {message}", action_name(action)),
        None => message,
    }
}

/// Python's `repr` of a string.
pub fn py_repr(value: &str) -> String {
    crate::paths::py_repr(value)
}

/// Python's `int(text)`.
pub fn py_int(text: &str) -> Option<i64> {
    let trimmed = text.trim();
    let (sign, digits) = match trimmed.strip_prefix('-') {
        Some(rest) => (-1, rest),
        None => (1, trimmed.strip_prefix('+').unwrap_or(trimmed)),
    };
    if digits.is_empty()
        || digits.starts_with('_')
        || digits.ends_with('_')
        || digits.contains("__")
        || !digits.chars().all(|c| c.is_ascii_digit() || c == '_')
    {
        return None;
    }
    digits.replace('_', "").parse::<i64>().ok().map(|n| sign * n)
}

fn convert(action: &ActionSpec, text: &str) -> Result<Value, String> {
    let fail = |message: String| Err(arg_error(Some(action), message));
    match action.ty {
        Ty::Str => Ok(Value::String(text.to_owned())),
        Ty::Int => match py_int(text) {
            Some(n) => Ok(Value::from(n)),
            None => fail(format!("invalid int value: {}", py_repr(text))),
        },
        Ty::PositiveInt | Ty::NonNegativeInt => {
            let Some(n) = py_int(text) else {
                return fail(format!("invalid int value: {}", py_repr(text)));
            };
            if action.ty == Ty::PositiveInt && n < 1 {
                return fail(format!("must be a positive integer (>= 1), got {n}"));
            }
            if action.ty == Ty::NonNegativeInt && n < 0 {
                return fail(format!("must be a non-negative integer (>= 0), got {n}"));
            }
            Ok(Value::from(n))
        }
        Ty::ShellAllowList => match crate::shell::shell_allow_list_arg(text) {
            Ok(_) => Ok(Value::String(text.to_owned())),
            Err(message) => fail(message),
        },
        Ty::ProgramArg => {
            let mut chars = text.chars();
            let valid = chars.next().is_some_and(|c| c.is_ascii_alphanumeric())
                && chars.all(|c| c.is_ascii_alphanumeric() || "._+-".contains(c));
            if valid {
                Ok(Value::String(text.to_owned()))
            } else {
                fail(format!("invalid command name: {}", py_repr(text)))
            }
        }
    }
}

fn check_choice(action: &ActionSpec, value: &Value, choices: &[&str]) -> Result<(), String> {
    if choices.is_empty() {
        return Ok(());
    }
    let text = match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    if choices.contains(&text.as_str()) {
        return Ok(());
    }
    let listed: Vec<String> = choices.iter().map(|c| py_repr(c)).collect();
    Err(arg_error(
        Some(action),
        format!("invalid choice: {} (choose from {})", py_repr(&text), listed.join(", ")),
    ))
}

fn subparser_names(action: &ActionSpec) -> Vec<&'static str> {
    action
        .subparsers
        .iter()
        .flat_map(|s| std::iter::once(s.name).chain(s.aliases.iter().copied()))
        .collect()
}

fn choices_of(action: &ActionSpec) -> Vec<&'static str> {
    if action.kind == Kind::SubParsers { subparser_names(action) } else { action.choices.to_vec() }
}

/// One element of an argument-pattern regex: a character set repeated.
#[derive(Clone, Copy)]
struct Rep {
    set: &'static str,
    min: usize,
    max: usize,
}

const fn rep(set: &'static str, min: usize, max: usize) -> Rep {
    Rep { set, min, max }
}

const MANY: usize = usize::MAX;

/// argparse's `_get_nargs_pattern` as repetitions.
fn nargs_pattern(action: &ActionSpec) -> Vec<Rep> {
    let option = !action.opts.is_empty();
    match (action.nargs, option) {
        (Nargs::One, true) => vec![rep("A", 1, 1)],
        (Nargs::One, false) => vec![rep("-", 0, MANY), rep("A", 1, 1), rep("-", 0, MANY)],
        (Nargs::Optional, true) => vec![rep("A", 0, 1)],
        (Nargs::Optional, false) => vec![rep("-", 0, MANY), rep("A", 0, 1), rep("-", 0, MANY)],
        (Nargs::ZeroOrMore, true) => vec![rep("A", 0, MANY)],
        (Nargs::ZeroOrMore, false) => vec![rep("-", 0, MANY), rep("A-", 0, MANY)],
        (Nargs::OneOrMore, true) => vec![rep("A", 1, 1), rep("A", 0, MANY)],
        (Nargs::OneOrMore, false) => vec![rep("-", 0, MANY), rep("A", 1, 1), rep("A-", 0, MANY)],
        (Nargs::Parser, true) => vec![rep("A", 1, 1), rep("AO", 0, MANY)],
        (Nargs::Parser, false) => vec![rep("-", 0, MANY), rep("A", 1, 1), rep("-AO", 0, MANY)],
        (Nargs::Zero, _) => vec![],
    }
}

/// Greedy backtracking match of groups of repetitions at the start of
/// `text`, as Python's `re.match`; returns each group's length.
fn match_groups(groups: &[Vec<Rep>], text: &[u8]) -> Option<Vec<usize>> {
    let flat: Vec<(usize, Rep)> =
        groups.iter().enumerate().flat_map(|(g, reps)| reps.iter().map(move |r| (g, *r))).collect();
    let mut lengths = vec![0; groups.len()];
    fn go(flat: &[(usize, Rep)], text: &[u8], pos: usize, lengths: &mut [usize]) -> bool {
        let Some(((group, rep), rest)) = flat.split_first() else { return true };
        let mut count = 0;
        while count < rep.max
            && pos + count < text.len()
            && rep.set.as_bytes().contains(&text[pos + count])
        {
            count += 1;
        }
        loop {
            if count < rep.min {
                return false;
            }
            lengths[*group] += count;
            if go(rest, text, pos + count, lengths) {
                return true;
            }
            lengths[*group] -= count;
            if count == 0 {
                return false;
            }
            count -= 1;
        }
    }
    go(&flat, text, 0, &mut lengths).then_some(lengths)
}

/// An option lookup result: the action (or none), the option string, the
/// separator and the explicit argument.
type OptionTuple = (Option<usize>, String, Option<String>, Option<String>);

struct Run<'a> {
    parser: &'static ParserSpec,
    ns: &'a mut Values,
    unrecognized: Vec<String>,
}

fn is_negative_number(arg: &str) -> bool {
    // `re.match(r"-\.?\d", arg)`
    let Some(rest) = arg.strip_prefix('-') else { return false };
    let rest = rest.strip_prefix('.').unwrap_or(rest);
    rest.starts_with(|c: char| c.is_ascii_digit())
}

impl Run<'_> {
    fn option_index(&self, option: &str) -> Option<usize> {
        self.parser.actions.iter().position(|a| a.opts.contains(&option))
    }

    fn all_options(&self) -> impl Iterator<Item = (&'static str, usize)> + '_ {
        self.parser
            .actions
            .iter()
            .enumerate()
            .flat_map(|(i, a)| a.opts.iter().map(move |o| (*o, i)))
    }

    /// `_parse_optional`.
    fn parse_optional(&self, arg: &str) -> Result<Option<Vec<OptionTuple>>, String> {
        if arg.is_empty() || !arg.starts_with('-') {
            return Ok(None);
        }
        if let Some(i) = self.option_index(arg) {
            return Ok(Some(vec![(Some(i), arg.to_owned(), None, None)]));
        }
        if arg.chars().count() == 1 {
            return Ok(None);
        }
        if let Some((option, explicit)) = arg.split_once('=')
            && let Some(i) = self.option_index(option)
        {
            return Ok(Some(vec![(
                Some(i),
                option.to_owned(),
                Some("=".into()),
                Some(explicit.to_owned()),
            )]));
        }
        let tuples = self.option_tuples(arg);
        if !tuples.is_empty() {
            return Ok(Some(tuples));
        }
        if is_negative_number(arg) {
            return Ok(None);
        }
        if arg.contains(' ') {
            return Ok(None);
        }
        Ok(Some(vec![(None, arg.to_owned(), None, None)]))
    }

    /// `_get_option_tuples`.
    fn option_tuples(&self, arg: &str) -> Vec<OptionTuple> {
        let mut result = Vec::new();
        let second_is_prefix = arg[1..].starts_with('-');
        let (prefix, sep, explicit) = match arg.split_once('=') {
            Some((p, e)) => (p, Some("=".to_owned()), Some(e.to_owned())),
            None => (arg, None, None),
        };
        if second_is_prefix {
            for (option, i) in self.all_options() {
                if option.starts_with(prefix) {
                    result.push((Some(i), option.to_owned(), sep.clone(), explicit.clone()));
                }
            }
        } else {
            let split = arg.char_indices().nth(2).map_or(arg.len(), |(i, _)| i);
            let (short_prefix, short_explicit) = arg.split_at(split);
            for (option, i) in self.all_options() {
                if option == short_prefix {
                    result.push((
                        Some(i),
                        option.to_owned(),
                        Some(String::new()),
                        Some(short_explicit.to_owned()),
                    ));
                } else if option.starts_with(prefix) {
                    result.push((Some(i), option.to_owned(), sep.clone(), explicit.clone()));
                }
            }
        }
        result
    }
}

/// `parse_args` of the main parser.
///
/// # Errors
///
/// A usage error, help, or the version.
pub fn parse_args(argv: &[String]) -> Result<Values, Stop> {
    let mut ns = Values::new();
    let extras = parse_known_args(&spec::P_MAIN, argv, &mut ns)?;
    if !extras.is_empty() {
        return Err(Stop::Error {
            parser: "",
            message: format!("unrecognized arguments: {}", extras.join(" ")),
        });
    }
    Ok(ns)
}

/// `parse_known_args` of a parser into `ns`.
///
/// # Errors
///
/// A usage error, help, or the version.
pub fn parse_known_args(
    parser: &'static ParserSpec,
    args: &[String],
    ns: &mut Values,
) -> Result<Vec<String>, Stop> {
    for action in parser.actions {
        if ns.contains_key(action.dest) {
            continue;
        }
        let value = match action.default {
            Def::Suppress => continue,
            Def::None => Value::Null,
            Def::Str(s) => Value::String(s.to_owned()),
            Def::Bool(b) => Value::Bool(b),
            Def::EmptyList => Value::Array(Vec::new()),
        };
        ns.insert(action.dest.to_owned(), value);
    }
    let mut run = Run { parser, ns, unrecognized: Vec::new() };
    let mut extras = run.parse(args).map_err(|e| match e {
        Failure::Stop(stop) => stop,
        Failure::Message(message) => Stop::Error { parser: parser.path, message },
    })?;
    extras.append(&mut run.unrecognized);
    Ok(extras)
}

enum Failure {
    Message(String),
    Stop(Stop),
}

impl From<String> for Failure {
    fn from(message: String) -> Self {
        Self::Message(message)
    }
}

impl Run<'_> {
    #[allow(clippy::too_many_lines)]
    fn parse(&mut self, args: &[String]) -> Result<Vec<String>, Failure> {
        let actions = self.parser.actions;
        let mut conflicts: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for group in self.parser.groups {
            for (i, a) in group.iter().enumerate() {
                let entry = conflicts.entry(*a).or_default();
                entry.extend(&group[..i]);
                entry.extend(&group[i + 1..]);
            }
        }
        let mut option_indices: BTreeMap<usize, Vec<OptionTuple>> = BTreeMap::new();
        let mut pattern = Vec::new();
        let mut after_dashes = false;
        for (i, arg) in args.iter().enumerate() {
            if after_dashes {
                pattern.push(b'A');
                continue;
            }
            if arg == "--" {
                pattern.push(b'-');
                after_dashes = true;
                continue;
            }
            match self.parse_optional(arg)? {
                None => pattern.push(b'A'),
                Some(tuples) => {
                    option_indices.insert(i, tuples);
                    pattern.push(b'O');
                }
            }
        }

        let mut seen: HashSet<usize> = HashSet::new();
        let mut seen_non_default: HashSet<usize> = HashSet::new();
        let mut extras: Vec<String> = Vec::new();
        let mut positionals: Vec<usize> =
            (0..actions.len()).filter(|i| actions[*i].opts.is_empty()).collect();

        let max_option = option_indices.keys().next_back().copied();
        let mut start = 0;
        if let Some(max_option) = max_option {
            while start <= max_option {
                let mut next = start;
                while next <= max_option && !option_indices.contains_key(&next) {
                    next += 1;
                }
                if start != next {
                    let end = self.consume_positionals(
                        args,
                        &pattern,
                        start,
                        &mut positionals,
                        &mut seen,
                        &mut seen_non_default,
                        &conflicts,
                    )?;
                    if end > start {
                        start = end;
                        continue;
                    }
                    start = end;
                }
                if !option_indices.contains_key(&start) {
                    extras.extend(args[start..next].iter().cloned());
                    start = next;
                }
                start = self.consume_optional(
                    args,
                    &pattern,
                    start,
                    &option_indices,
                    &mut extras,
                    &mut seen,
                    &mut seen_non_default,
                    &conflicts,
                )?;
            }
        }
        let stop = self.consume_positionals(
            args,
            &pattern,
            start,
            &mut positionals,
            &mut seen,
            &mut seen_non_default,
            &conflicts,
        )?;
        extras.extend(args[stop..].iter().cloned());

        let required: Vec<String> = (0..actions.len())
            .filter(|i| !seen.contains(i) && actions[*i].required)
            .map(|i| action_name(&actions[i]))
            .collect();
        if !required.is_empty() {
            return Err(Failure::Message(format!(
                "the following arguments are required: {}",
                required.join(", ")
            )));
        }
        Ok(extras)
    }

    #[allow(clippy::too_many_arguments)]
    fn consume_optional(
        &mut self,
        args: &[String],
        pattern: &[u8],
        start: usize,
        option_indices: &BTreeMap<usize, Vec<OptionTuple>>,
        extras: &mut Vec<String>,
        seen: &mut HashSet<usize>,
        seen_non_default: &mut HashSet<usize>,
        conflicts: &BTreeMap<usize, Vec<usize>>,
    ) -> Result<usize, Failure> {
        let tuples = &option_indices[&start];
        if tuples.len() > 1 {
            let names: Vec<&str> = tuples.iter().map(|t| t.1.as_str()).collect();
            return Err(Failure::Message(format!(
                "ambiguous option: {} could match {}",
                args[start],
                names.join(", ")
            )));
        }
        let (mut action, mut option, mut sep, mut explicit) = tuples[0].clone();
        let mut queue: Vec<(usize, Vec<String>, String)> = Vec::new();
        let stop;
        loop {
            let Some(index) = action else {
                extras.push(args[start].clone());
                return Ok(start + 1);
            };
            let spec = &self.parser.actions[index];
            if let Some(arg) = explicit.clone() {
                let count = match_one(spec, b"A")?;
                if count == 0 && !option[1..].starts_with('-') && !arg.is_empty() {
                    if sep.as_deref().is_some_and(|s| !s.is_empty()) || arg.starts_with('-') {
                        return Err(Failure::Message(arg_error(
                            Some(spec),
                            format!("ignored explicit argument {}", py_repr(&arg)),
                        )));
                    }
                    queue.push((index, Vec::new(), option.clone()));
                    let first = arg.chars().next().unwrap_or_default();
                    let next_option = format!("-{first}");
                    if let Some(next) = self.option_index(&next_option) {
                        action = Some(next);
                        option = next_option;
                        let rest = &arg[first.len_utf8()..];
                        if rest.is_empty() {
                            sep = None;
                            explicit = None;
                        } else if let Some(value) = rest.strip_prefix('=') {
                            sep = Some("=".into());
                            explicit = Some(value.to_owned());
                        } else {
                            sep = Some(String::new());
                            explicit = Some(rest.to_owned());
                        }
                    } else {
                        extras.push(format!("-{arg}"));
                        stop = start + 1;
                        break;
                    }
                } else if count == 1 {
                    stop = start + 1;
                    queue.push((index, vec![arg], option.clone()));
                    break;
                } else {
                    return Err(Failure::Message(arg_error(
                        Some(spec),
                        format!("ignored explicit argument {}", py_repr(&arg)),
                    )));
                }
            } else {
                let from = start + 1;
                let count = match_one(spec, &pattern[from..])?;
                stop = from + count;
                queue.push((index, args[from..stop].to_vec(), option.clone()));
                break;
            }
        }
        for (index, values, option) in queue {
            self.take_action(index, &values, Some(&option), seen, seen_non_default, conflicts)?;
        }
        Ok(stop)
    }

    #[allow(clippy::too_many_arguments)]
    fn consume_positionals(
        &mut self,
        args: &[String],
        pattern: &[u8],
        start: usize,
        positionals: &mut Vec<usize>,
        seen: &mut HashSet<usize>,
        seen_non_default: &mut HashSet<usize>,
        conflicts: &BTreeMap<usize, Vec<usize>>,
    ) -> Result<usize, Failure> {
        let selected = &pattern[start..];
        let mut counts = Vec::new();
        for n in (1..=positionals.len()).rev() {
            let groups: Vec<Vec<Rep>> =
                positionals[..n].iter().map(|i| nargs_pattern(&self.parser.actions[*i])).collect();
            if let Some(lengths) = match_groups(&groups, selected) {
                let end: usize = lengths.iter().sum();
                counts = lengths;
                if end < selected.len() && selected[end] == b'O' {
                    while counts.last() == Some(&0) {
                        counts.pop();
                    }
                }
                break;
            }
        }
        let mut index = start;
        for (position, count) in counts.iter().enumerate() {
            let action = positionals[position];
            let mut values: Vec<String> = args[index..index + count].to_vec();
            let spec = &self.parser.actions[action];
            if spec.nargs == Nargs::Parser {
                if pattern.get(index) == Some(&b'-') {
                    values.remove(0);
                }
            } else if pattern[index..index + count].contains(&b'-')
                && let Some(at) = values.iter().position(|v| v == "--")
            {
                values.remove(at);
            }
            index += count;
            self.take_action(action, &values, None, seen, seen_non_default, conflicts)?;
        }
        positionals.drain(..counts.len());
        Ok(index)
    }

    fn get_values(&self, spec: &ActionSpec, values: &[String]) -> Result<Value, Failure> {
        if values.is_empty() && spec.nargs == Nargs::Optional {
            let value = if spec.opts.is_empty() {
                match spec.default {
                    Def::Str(s) => Some(s),
                    _ => None,
                }
            } else {
                match spec.konst {
                    Some(Const::Str(s)) => Some(s),
                    _ => None,
                }
            };
            return match value {
                Some(text) => Ok(convert(spec, text)?),
                None => Ok(match (spec.opts.is_empty(), spec.default, spec.konst) {
                    (false, _, Some(Const::Bool(b))) | (true, Def::Bool(b), _) => Value::Bool(b),
                    _ => Value::Null,
                }),
            };
        }
        if values.is_empty() && spec.nargs == Nargs::ZeroOrMore && spec.opts.is_empty() {
            return Ok(match spec.default {
                Def::Str(s) => Value::String(s.to_owned()),
                _ => Value::Array(Vec::new()),
            });
        }
        if values.len() == 1 && matches!(spec.nargs, Nargs::One | Nargs::Optional) {
            let value = convert(spec, &values[0])?;
            check_choice(spec, &value, &choices_of(spec))?;
            return Ok(value);
        }
        if spec.nargs == Nargs::Parser {
            let converted: Vec<Value> =
                values.iter().map(|v| convert(spec, v)).collect::<Result<_, _>>()?;
            if let Some(first) = converted.first() {
                check_choice(spec, first, &choices_of(spec))?;
            }
            return Ok(Value::Array(converted));
        }
        let converted: Vec<Value> =
            values.iter().map(|v| convert(spec, v)).collect::<Result<_, _>>()?;
        for value in &converted {
            check_choice(spec, value, &choices_of(spec))?;
        }
        Ok(Value::Array(converted))
    }

    fn take_action(
        &mut self,
        index: usize,
        values: &[String],
        option: Option<&str>,
        seen: &mut HashSet<usize>,
        seen_non_default: &mut HashSet<usize>,
        conflicts: &BTreeMap<usize, Vec<usize>>,
    ) -> Result<(), Failure> {
        let spec = &self.parser.actions[index];
        seen.insert(index);
        let value = self.get_values(spec, values)?;
        if !spec.opts.is_empty() || !values.is_empty() {
            seen_non_default.insert(index);
            for other in conflicts.get(&index).into_iter().flatten() {
                if seen_non_default.contains(other) {
                    return Err(Failure::Message(arg_error(
                        Some(spec),
                        format!(
                            "not allowed with argument {}",
                            action_name(&self.parser.actions[*other])
                        ),
                    )));
                }
            }
        }
        let dest = spec.dest.to_owned();
        match spec.kind {
            Kind::Store => {
                self.ns.insert(dest, value);
            }
            Kind::StoreConst => {
                let value = match spec.konst {
                    Some(Const::Str(s)) => Value::String(s.to_owned()),
                    Some(Const::Bool(b)) => Value::Bool(b),
                    None => Value::Null,
                };
                self.ns.insert(dest, value);
            }
            Kind::StoreTrue => {
                self.ns.insert(dest, Value::Bool(true));
            }
            Kind::StoreFalse => {
                self.ns.insert(dest, Value::Bool(false));
            }
            Kind::BooleanOptional => {
                let negated = option.is_some_and(|o| o.starts_with("--no-"));
                self.ns.insert(dest, Value::Bool(!negated));
            }
            Kind::Append => {
                let mut items = match self.ns.get(&dest) {
                    Some(Value::Array(items)) => items.clone(),
                    _ => Vec::new(),
                };
                items.push(value);
                self.ns.insert(dest, Value::Array(items));
            }
            Kind::ShowHelp | Kind::Help => {
                return Err(Failure::Stop(Stop::Help {
                    parser: self.parser.path,
                    argparse_help: spec.kind == Kind::Help,
                }));
            }
            Kind::Version => return Err(Failure::Stop(Stop::Version)),
            Kind::SubParsers => {
                let Value::Array(items) = value else { return Ok(()) };
                let name = items.first().and_then(Value::as_str).unwrap_or_default().to_owned();
                self.ns.insert(dest, Value::String(name.clone()));
                let Some(sub) = spec
                    .subparsers
                    .iter()
                    .find(|s| s.name == name || s.aliases.contains(&name.as_str()))
                else {
                    return Ok(());
                };
                let rest: Vec<String> =
                    items[1..].iter().filter_map(|v| v.as_str().map(str::to_owned)).collect();
                let mut sub_ns = Values::new();
                let extras =
                    parse_known_args(sub.parser, &rest, &mut sub_ns).map_err(Failure::Stop)?;
                for (key, value) in sub_ns {
                    self.ns.insert(key, value);
                }
                self.unrecognized.extend(extras);
            }
        }
        Ok(())
    }
}

/// `_match_argument` for an optional.
fn match_one(spec: &ActionSpec, pattern: &[u8]) -> Result<usize, String> {
    match match_groups(&[nargs_pattern(spec)], pattern) {
        Some(lengths) => Ok(lengths[0]),
        None => {
            let message = match spec.nargs {
                Nargs::One => "expected one argument",
                Nargs::Optional => "expected at most one argument",
                _ => "expected at least one argument",
            };
            Err(arg_error(Some(spec), message))
        }
    }
}

/// Finds the parser at a path.
pub fn parser_at(path: &str) -> &'static ParserSpec {
    let mut parser = &spec::P_MAIN;
    for name in path.split_whitespace() {
        let next = parser
            .actions
            .iter()
            .filter(|a| a.kind == Kind::SubParsers)
            .flat_map(|a| a.subparsers.iter())
            .find(|s| s.name == name || s.aliases.contains(&name));
        match next {
            Some(sub) => parser = sub.parser,
            None => break,
        }
    }
    parser
}

/// The program name of a parser: `dcode agents reset`.
pub fn prog_of(prog: &str, parser: &ParserSpec) -> String {
    if parser.path.is_empty() { prog.to_owned() } else { format!("{prog} {}", parser.path) }
}

/// The usage text of a parser, argparse's `format_usage` (ending with a
/// newline). `width` is the terminal width less two.
pub fn format_usage(prog: &str, parser: &ParserSpec, width: usize) -> String {
    let prefix = "usage: ";
    let prog = prog_of(prog, parser);
    let parts = parser.usage_parts;
    let mut usage = std::iter::once(prog.as_str())
        .chain(parts.iter().copied())
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let text_width = width;
    let len = |s: &str| s.chars().count();
    if len(prefix) + len(&usage) > text_width {
        let opt_parts: Vec<&str> = parts[..parser.usage_pos_start.min(parts.len())].to_vec();
        let pos_parts: Vec<&str> = parts[parser.usage_pos_start.min(parts.len())..].to_vec();
        let get_lines = |parts: &[&str], indent: &str, prefix: Option<&str>| -> Vec<String> {
            let mut lines = Vec::new();
            let mut line: Vec<&str> = Vec::new();
            let indent_length = len(indent);
            let mut line_len = match prefix {
                Some(p) => len(p).saturating_sub(1),
                None => indent_length.saturating_sub(1),
            };
            for part in parts {
                let part_len = len(part);
                if line_len + 1 + part_len > text_width && !line.is_empty() {
                    lines.push(format!("{indent}{}", line.join(" ")));
                    line.clear();
                    line_len = indent_length.saturating_sub(1);
                }
                line.push(part);
                line_len += part_len + 1;
            }
            if !line.is_empty() {
                lines.push(format!("{indent}{}", line.join(" ")));
            }
            if prefix.is_some()
                && let Some(first) = lines.first_mut()
            {
                *first = first.chars().skip(indent_length).collect();
            }
            lines
        };
        let prog_len = len(&prog);
        #[allow(clippy::cast_precision_loss)]
        let short_prog = (len(prefix) + prog_len) as f64 <= 0.75 * text_width as f64;
        let lines = if short_prog {
            let indent = " ".repeat(len(prefix) + prog_len + 1);
            if !opt_parts.is_empty() {
                let mut first = vec![prog.as_str()];
                first.extend(&opt_parts);
                let mut lines = get_lines(&first, &indent, Some(prefix));
                lines.extend(get_lines(&pos_parts, &indent, None));
                lines
            } else if !pos_parts.is_empty() {
                let mut first = vec![prog.as_str()];
                first.extend(&pos_parts);
                get_lines(&first, &indent, Some(prefix))
            } else {
                vec![prog.clone()]
            }
        } else {
            let indent = " ".repeat(len(prefix));
            let all: Vec<&str> = opt_parts.iter().chain(pos_parts.iter()).copied().collect();
            let mut lines = get_lines(&all, &indent, None);
            if lines.len() > 1 {
                lines = get_lines(&opt_parts, &indent, None);
                lines.extend(get_lines(&pos_parts, &indent, None));
            }
            let mut with_prog = vec![prog.clone()];
            with_prog.extend(lines);
            with_prog
        };
        usage = lines.join("\n");
    }
    format!("{prefix}{usage}\n")
}

/// `parser.error(message)` output.
pub fn format_error(prog: &str, parser: &ParserSpec, message: &str, width: usize) -> String {
    format!("{}{}: error: {message}\n", format_usage(prog, parser, width), prog_of(prog, parser))
}
