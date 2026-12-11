//! The part of PyYAML's `yaml.dump(data, default_flow_style=False)` that
//! Mermaid frontmatter needs: block mappings with sorted keys, block
//! sequences, and scalars quoted as PyYAML quotes them.

use serde_json::Value;

use super::mermaid::python_float_repr;

/// PyYAML's `best_width`: scalars of a block are folded at spaces past
/// this column.
const BEST_WIDTH: usize = 80;

/// PyYAML's `yaml.dump(value, default_flow_style=False)`.
pub(crate) fn dump(value: &Value) -> String {
    let mut out = Emitter::default();
    match value {
        Value::Object(map) if !map.is_empty() => write_mapping(&mut out, map, 0),
        Value::Array(items) if !items.is_empty() => write_sequence(&mut out, items, 0),
        other => {
            out.scalar(other, 0);
            out.line_break();
        }
    }
    out.out
}

/// The state of PyYAML's `Emitter` that its scalar writers use.
struct Emitter {
    out: String,
    column: usize,
    whitespace: bool,
    indention: bool,
}

impl Default for Emitter {
    fn default() -> Self {
        Self { out: String::new(), column: 0, whitespace: true, indention: true }
    }
}

impl Emitter {
    fn write(&mut self, data: &str) {
        self.column += data.chars().count();
        self.out.push_str(data);
    }

    /// PyYAML's `write_indicator`.
    fn indicator(&mut self, indicator: &str, need_whitespace: bool) {
        if !self.whitespace && need_whitespace {
            self.write(" ");
        }
        self.write(indicator);
        self.whitespace = false;
        self.indention = false;
    }

    /// PyYAML's `write_line_break`.
    fn line_break(&mut self) {
        self.out.push('\n');
        self.column = 0;
        self.whitespace = true;
        self.indention = true;
    }

    /// PyYAML's `write_indent`.
    fn indent(&mut self, indent: usize) {
        if !self.indention || self.column > indent || (self.column == indent && !self.whitespace) {
            self.line_break();
        }
        if self.column < indent {
            self.whitespace = true;
            let spaces = " ".repeat(indent - self.column);
            self.write(&spaces);
        }
    }

    /// A scalar value, its continuation lines at `indent` (PyYAML's
    /// `expect_scalar` adds one indentation step to the block's).
    fn scalar(&mut self, value: &Value, indent: usize) {
        match value {
            Value::String(text) => match style(text, false) {
                Style::Plain => self.plain(text, indent),
                Style::Single => self.single_quoted(text, indent),
                Style::Double => self.double_quoted(text, indent),
            },
            other => {
                let text = scalar(other);
                self.plain(&text, indent);
            }
        }
    }

    /// A mapping key: a simple key, never split.
    fn key(&mut self, text: &str) {
        let quoted = match style(text, true) {
            Style::Plain => text.to_owned(),
            Style::Single => format!("'{}'", text.replace('\'', "''")),
            Style::Double => double_quoted(text),
        };
        self.write(&quoted);
        self.whitespace = false;
        self.indention = false;
    }

    /// PyYAML's `write_plain`.
    fn plain(&mut self, text: &str, indent: usize) {
        if text.is_empty() {
            return;
        }
        if !self.whitespace {
            self.write(" ");
        }
        self.whitespace = false;
        self.indention = false;
        let chars: Vec<char> = text.chars().collect();
        let (mut spaces, mut breaks) = (false, false);
        let mut start = 0;
        for end in 0..=chars.len() {
            let ch = chars.get(end).copied();
            if spaces {
                if ch != Some(' ') {
                    if start + 1 == end && self.column > BEST_WIDTH {
                        self.indent(indent);
                        self.whitespace = false;
                        self.indention = false;
                    } else {
                        let data: String = chars[start..end].iter().collect();
                        self.write(&data);
                    }
                    start = end;
                }
            } else if breaks {
                if !ch.is_some_and(is_break) {
                    self.breaks(&chars[start..end]);
                    self.indent(indent);
                    self.whitespace = false;
                    self.indention = false;
                    start = end;
                }
            } else if ch.is_none_or(|c| c == ' ' || is_break(c)) {
                let data: String = chars[start..end].iter().collect();
                self.write(&data);
                start = end;
            }
            if let Some(c) = ch {
                spaces = c == ' ';
                breaks = is_break(c);
            }
        }
    }

    /// The line breaks of a scalar, as PyYAML writes them.
    fn breaks(&mut self, breaks: &[char]) {
        if breaks.first() == Some(&'\n') {
            self.line_break();
        }
        for &br in breaks {
            if br == '\n' {
                self.line_break();
            } else {
                self.out.push(br);
                self.column = 0;
                self.whitespace = true;
                self.indention = true;
            }
        }
    }

    /// PyYAML's `write_single_quoted`.
    fn single_quoted(&mut self, text: &str, indent: usize) {
        self.indicator("'", true);
        let chars: Vec<char> = text.chars().collect();
        let (mut spaces, mut breaks) = (false, false);
        let mut start = 0;
        for end in 0..=chars.len() {
            let ch = chars.get(end).copied();
            if spaces {
                if ch != Some(' ') {
                    if start + 1 == end
                        && self.column > BEST_WIDTH
                        && start != 0
                        && end != chars.len()
                    {
                        self.indent(indent);
                    } else {
                        let data: String = chars[start..end].iter().collect();
                        self.write(&data);
                    }
                    start = end;
                }
            } else if breaks {
                if !ch.is_some_and(is_break) {
                    self.breaks(&chars[start..end]);
                    self.indent(indent);
                    start = end;
                }
            } else if ch.is_none_or(|c| c == ' ' || is_break(c) || c == '\'') && start < end {
                let data: String = chars[start..end].iter().collect();
                self.write(&data);
                start = end;
            }
            if ch == Some('\'') {
                self.write("''");
                start = end + 1;
            }
            if let Some(c) = ch {
                spaces = c == ' ';
                breaks = is_break(c);
            }
        }
        self.indicator("'", false);
    }

    /// PyYAML's `write_double_quoted`, with `allow_unicode=False`.
    fn double_quoted(&mut self, text: &str, indent: usize) {
        self.indicator("\"", true);
        let chars: Vec<char> = text.chars().collect();
        let mut start = 0;
        for end in 0..=chars.len() {
            let ch = chars.get(end).copied();
            if ch.is_none_or(|c| escape(c).is_some() || !(' '..='~').contains(&c)) {
                if start < end {
                    let data: String = chars[start..end].iter().collect();
                    self.write(&data);
                    start = end;
                }
                if let Some(c) = ch {
                    self.write(&escaped(c));
                    start = end + 1;
                }
            }
            if 0 < end
                && end + 1 < chars.len()
                && (ch == Some(' ') || start >= end)
                // Python's `column + (end - start) > best_width`, where
                // `start` is `end + 1` right after an escape.
                && self.column + end > BEST_WIDTH + start
            {
                let mut data: String = chars[start.min(end)..end].iter().collect();
                data.push('\\');
                if start < end {
                    start = end;
                }
                self.write(&data);
                self.indent(indent);
                self.whitespace = false;
                self.indention = false;
                if chars.get(start) == Some(&' ') {
                    self.write("\\");
                }
            }
        }
        self.indicator("\"", false);
    }
}

fn write_mapping(out: &mut Emitter, map: &serde_json::Map<String, Value>, level: usize) {
    let mut keys: Vec<&String> = map.keys().collect();
    keys.sort();
    for key in keys {
        out.indent(level);
        out.key(key);
        out.indicator(":", false);
        write_value(out, &map[key], level);
    }
}

fn write_sequence(out: &mut Emitter, items: &[Value], level: usize) {
    for item in items {
        out.indent(level);
        out.indicator("-", true);
        out.indention = true;
        match item {
            Value::Object(map) if !map.is_empty() => write_mapping(out, map, level + 2),
            Value::Array(items) if !items.is_empty() => write_sequence(out, items, level + 2),
            other => {
                out.scalar(other, level + 2);
                out.line_break();
            }
        }
    }
}

/// A value after `key:`.
fn write_value(out: &mut Emitter, value: &Value, level: usize) {
    match value {
        Value::Object(map) if !map.is_empty() => write_mapping(out, map, level + 2),
        // PyYAML does not indent a sequence inside a mapping.
        Value::Array(items) if !items.is_empty() => write_sequence(out, items, level),
        other => {
            out.scalar(other, level + 2);
            out.line_break();
        }
    }
}

/// A scalar that is not a string, as PyYAML represents it.
fn scalar(value: &Value) -> String {
    match value {
        Value::Null => "null".into(),
        Value::Bool(true) => "true".into(),
        Value::Bool(false) => "false".into(),
        Value::Number(number) => match number.as_f64() {
            Some(float) if number.is_f64() => float_scalar(float),
            _ => number.to_string(),
        },
        Value::String(text) => text.clone(),
        Value::Object(_) => "{}".into(),
        Value::Array(_) => "[]".into(),
    }
}

/// PyYAML's `represent_float`.
fn float_scalar(value: f64) -> String {
    if value.is_nan() {
        return ".nan".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { ".inf".into() } else { "-.inf".into() };
    }
    let repr = python_float_repr(value).to_lowercase();
    if !repr.contains('.') && repr.contains('e') { repr.replacen('e', ".0e", 1) } else { repr }
}

enum Style {
    Plain,
    Single,
    Double,
}

/// PyYAML's `choose_scalar_style` for a string.
fn style(text: &str, key: bool) -> Style {
    let analysis = analyze(text);
    if !resolves_to_other_type(text)
        && analysis.allow_block_plain
        && !(key && (text.is_empty() || analysis.multiline))
    {
        return Style::Plain;
    }
    if analysis.allow_single_quoted && !(key && analysis.multiline) {
        return Style::Single;
    }
    Style::Double
}

fn is_break(c: char) -> bool {
    matches!(c, '\n' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

fn is_whitespace(c: char) -> bool {
    matches!(c, '\0' | ' ' | '\t' | '\r') || is_break(c)
}

struct Analysis {
    multiline: bool,
    allow_block_plain: bool,
    allow_single_quoted: bool,
}

/// PyYAML's `Emitter.analyze_scalar`, for the block context and
/// `allow_unicode=False`.
fn analyze(text: &str) -> Analysis {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return Analysis { multiline: false, allow_block_plain: true, allow_single_quoted: true };
    }
    let mut block_indicators = false;
    let mut line_breaks = false;
    let mut special_characters = false;
    let (mut leading_space, mut leading_break) = (false, false);
    let (mut trailing_space, mut trailing_break) = (false, false);
    let (mut break_space, mut space_break) = (false, false);
    let (mut previous_space, mut previous_break) = (false, false);
    if text.starts_with("---") || text.starts_with("...") {
        block_indicators = true;
    }
    let mut preceded_by_whitespace = true;
    let mut followed_by_whitespace =
        chars.len() == 1 || chars.get(1).is_some_and(|c| is_whitespace(*c));
    for (index, &c) in chars.iter().enumerate() {
        if index == 0 {
            if "#,[]{}&*!|>'\"%@`".contains(c) {
                block_indicators = true;
            }
            if "?:".contains(c) && followed_by_whitespace {
                block_indicators = true;
            }
            if c == '-' && followed_by_whitespace {
                block_indicators = true;
            }
        } else {
            if c == ':' && followed_by_whitespace {
                block_indicators = true;
            }
            if c == '#' && preceded_by_whitespace {
                block_indicators = true;
            }
        }
        if is_break(c) {
            line_breaks = true;
        }
        if !(c == '\n' || (' '..='~').contains(&c)) {
            // Non-ASCII characters are special without `allow_unicode`.
            special_characters = true;
        }
        if c == ' ' {
            if index == 0 {
                leading_space = true;
            }
            if index == chars.len() - 1 {
                trailing_space = true;
            }
            if previous_break {
                break_space = true;
            }
            previous_space = true;
            previous_break = false;
        } else if is_break(c) {
            if index == 0 {
                leading_break = true;
            }
            if index == chars.len() - 1 {
                trailing_break = true;
            }
            if previous_space {
                space_break = true;
            }
            previous_space = false;
            previous_break = true;
        } else {
            previous_space = false;
            previous_break = false;
        }
        preceded_by_whitespace = is_whitespace(c);
        followed_by_whitespace =
            index + 2 >= chars.len() || chars.get(index + 2).is_some_and(|c| is_whitespace(*c));
    }
    let mut allow_block_plain = true;
    let mut allow_single_quoted = true;
    if leading_space || leading_break || trailing_space || trailing_break {
        allow_block_plain = false;
    }
    if break_space {
        allow_block_plain = false;
        allow_single_quoted = false;
    }
    if space_break || special_characters {
        allow_block_plain = false;
        allow_single_quoted = false;
    }
    if line_breaks || block_indicators {
        allow_block_plain = false;
    }
    Analysis { multiline: line_breaks, allow_block_plain, allow_single_quoted }
}

/// Whether PyYAML's resolver reads `text`, written plain, as something
/// other than a string: a bool, null, number, date, `=` or `<<`.
fn resolves_to_other_type(text: &str) -> bool {
    const WORDS: [&str; 22] = [
        "yes", "Yes", "YES", "no", "No", "NO", "true", "True", "TRUE", "false", "False", "FALSE",
        "on", "On", "ON", "off", "Off", "OFF", "~", "null", "Null", "NULL",
    ];
    text.is_empty()
        || WORDS.contains(&text)
        || text == "="
        || text == "<<"
        || is_int(text)
        || is_float(text)
        || is_timestamp(text)
}

fn strip_sign(text: &str) -> &str {
    text.strip_prefix(['-', '+']).unwrap_or(text)
}

fn all_of(text: &str, allowed: impl Fn(char) -> bool) -> bool {
    !text.is_empty() && text.chars().all(allowed)
}

/// `:[0-5]?[0-9]` groups of a sexagesimal number, after its first part.
fn sexagesimal_tail(groups: &[&str]) -> bool {
    !groups.is_empty()
        && groups.iter().all(|group| {
            let bytes = group.as_bytes();
            match bytes {
                [d] => d.is_ascii_digit(),
                [a, b] => (b'0'..=b'5').contains(a) && b.is_ascii_digit(),
                _ => false,
            }
        })
}

/// PyYAML's int resolver.
fn is_int(text: &str) -> bool {
    let body = strip_sign(text);
    if let Some(bits) = body.strip_prefix("0b") {
        return all_of(bits, |c| matches!(c, '0' | '1' | '_'));
    }
    if let Some(hex) = body.strip_prefix("0x") {
        return all_of(hex, |c| c.is_ascii_hexdigit() || c == '_');
    }
    if body == "0" {
        return true;
    }
    if let Some(octal) = body.strip_prefix('0') {
        return all_of(octal, |c| matches!(c, '0'..='7' | '_'));
    }
    let mut parts = body.split(':');
    let first = parts.next().unwrap_or_default();
    let rest: Vec<&str> = parts.collect();
    let decimal = first.starts_with(|c: char| ('1'..='9').contains(&c))
        && all_of(first, |c| c.is_ascii_digit() || c == '_');
    decimal && (rest.is_empty() || sexagesimal_tail(&rest))
}

/// PyYAML's float resolver.
fn is_float(text: &str) -> bool {
    let body = strip_sign(text);
    if matches!(body, ".inf" | ".Inf" | ".INF") {
        return true;
    }
    if matches!(text, ".nan" | ".NaN" | ".NAN") {
        return true;
    }
    let (number, exponent) = match body.find(['e', 'E']) {
        Some(at) => (&body[..at], Some(&body[at + 1..])),
        None => (body, None),
    };
    if let Some(exponent) = exponent {
        let ok = exponent.len() > 1
            && exponent.starts_with(['-', '+'])
            && exponent[1..].chars().all(|c| c.is_ascii_digit());
        if !ok {
            return false;
        }
    }
    let Some((whole, fraction)) = number.split_once('.') else { return false };
    let fraction_ok = fraction.chars().all(|c| c.is_ascii_digit() || c == '_');
    if whole.is_empty() {
        // `\.[0-9][0-9_]*`, unsigned.
        return body.len() == text.len()
            && fraction.starts_with(|c: char| c.is_ascii_digit())
            && fraction_ok;
    }
    if exponent.is_none() && whole.contains(':') {
        let mut parts = whole.split(':');
        let first = parts.next().unwrap_or_default();
        let rest: Vec<&str> = parts.collect();
        return first.starts_with(|c: char| c.is_ascii_digit())
            && all_of(first, |c| c.is_ascii_digit() || c == '_')
            && sexagesimal_tail(&rest)
            && fraction_ok;
    }
    whole.starts_with(|c: char| c.is_ascii_digit())
        && all_of(whole, |c| c.is_ascii_digit() || c == '_')
        && fraction_ok
}

/// PyYAML's timestamp resolver, for dates (`2002-12-14`) and date-times.
fn is_timestamp(text: &str) -> bool {
    let bytes = text.as_bytes();
    let date = bytes.len() >= 8
        && bytes[..4].iter().all(u8::is_ascii_digit)
        && bytes[4] == b'-'
        && text[5..]
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .is_some_and(|m| (1..=2).contains(&m.len()));
    if !date {
        return false;
    }
    let rest = &text[5..];
    let Some((month, rest)) = rest.split_once('-') else { return false };
    let day_len = rest.chars().take_while(char::is_ascii_digit).count();
    let exact_date = month.len() == 2 && day_len == 2 && rest.len() == 2;
    exact_date
        || ((1..=2).contains(&month.len())
            && (1..=2).contains(&day_len)
            && rest[day_len..].starts_with(['T', 't', ' ', '\t']))
}

/// PyYAML's `ESCAPE_REPLACEMENTS`.
fn escape(c: char) -> Option<&'static str> {
    Some(match c {
        '\0' => "0",
        '\u{07}' => "a",
        '\u{08}' => "b",
        '\t' => "t",
        '\n' => "n",
        '\u{0B}' => "v",
        '\u{0C}' => "f",
        '\r' => "r",
        '\u{1B}' => "e",
        '"' => "\"",
        '\\' => "\\",
        '\u{85}' => "N",
        '\u{A0}' => "_",
        '\u{2028}' => "L",
        '\u{2029}' => "P",
        _ => return None,
    })
}

/// A character of a double-quoted scalar, escaped as PyYAML escapes it.
fn escaped(c: char) -> String {
    if let Some(escape) = escape(c) {
        return format!("\\{escape}");
    }
    let code = u32::from(c);
    if code <= 0xFF {
        format!("\\x{code:02X}")
    } else if code <= 0xFFFF {
        format!("\\u{code:04X}")
    } else {
        format!("\\U{code:08X}")
    }
}

/// A double-quoted key, never split.
fn double_quoted(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        if escape(c).is_none() && (' '..='~').contains(&c) {
            out.push(c);
        } else {
            out.push_str(&escaped(c));
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use serde_json::json;

    use super::*;

    #[test]
    fn dumps_like_pyyaml() {
        let config = json!({
            "config": {
                "theme": "neutral",
                "look": "handDrawn",
                "themeVariables": {"primaryColor": "#e2e2e2"},
                "flowchart": {"curve": "linear"},
            }
        });
        assert_eq!(
            dump(&config),
            "config:\n  flowchart:\n    curve: linear\n  look: handDrawn\n  theme: neutral\n  \
             themeVariables:\n    primaryColor: '#e2e2e2'\n"
        );
        assert_eq!(
            dump(&json!({"a": [1, "yes", 1.5, null, true], "b": "", "c": "x: y", "d": "é"})),
            "a:\n- 1\n- 'yes'\n- 1.5\n- null\n- true\nb: ''\nc: 'x: y'\nd: \"\\xE9\"\n"
        );
        assert_eq!(
            dump(&json!({"n": 1e20, "s": "1.5", "t": "2002-12-14"})),
            "n: 1.0e+20\ns: '1.5'\nt: '2002-12-14'\n"
        );
    }
    /// `[value, yaml.dump(value, default_flow_style=False)]` pairs from
    /// PyYAML 6.0.3: long scalars folded at spaces past column 80 in the
    /// plain, single-quoted, and double-quoted styles.
    const FOLDED: &str = r###"[[{"config": {"title": "word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word", "flowchart": {"curve": "linear"}}}, "config:\n  flowchart:\n    curve: linear\n  title: word word word word word word word word word word word word word word word\n    word word word word word word word word word word word word word word word\n"], [{"a": "x: longer words here longer words here longer words here longer words here longer words here longer words here longer words here longer words here end"}, "a: 'x: longer words here longer words here longer words here longer words here longer\n  words here longer words here longer words here longer words here end'\n"], [{"b": "\u00e9 spaced words spaced words spaced words spaced words spaced words spaced words spaced words spaced words spaced words spaced words tail"}, "b: \"\\xE9 spaced words spaced words spaced words spaced words spaced words spaced words\\\n  \\ spaced words spaced words spaced words spaced words tail\"\n"], [{"c": ["item item item item item item item item item item item item item item item item item item item item item item item item item z", {"k": "deep deep deep deep deep deep deep deep deep deep deep deep deep deep deep deep deep deep deep deep deep deep deep deep deep deep deep deep deep deep y"}]}, "c:\n- item item item item item item item item item item item item item item item item\n  item item item item item item item item item z\n- k: deep deep deep deep deep deep deep deep deep deep deep deep deep deep deep deep\n    deep deep deep deep deep deep deep deep deep deep deep deep deep deep y\n"], [{"d": "multi\nline text with 'quote' w w w w w w w w w w w w w w w w w w w w w w w w w w w w w w w w w w w w w w w w "}, "d: 'multi\n\n  line text with ''quote'' w w w w w w w w w w w w w w w w w w w w w w w w w w w w\n  w w w w w w w w w w w w '\n"], [{"e": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa bbbbbbbbbb"}, "e: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n  bbbbbbbbbb\n"], [{"f": "\"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" x"}, "f: '\"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\"\n  \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" \"q\" x'\n"]]"###;

    #[test]
    fn folds_long_scalars_like_pyyaml() {
        let cases: Vec<(serde_json::Value, String)> = serde_json::from_str(FOLDED).unwrap();
        assert_eq!(cases.len(), 7);
        for (value, expected) in cases {
            assert_eq!(dump(&value), expected, "{value}");
        }
    }
}
