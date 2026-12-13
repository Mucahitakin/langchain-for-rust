//! The parts of Python's `str` the parser and the tree rely on.

/// `str.isspace()` for one character (also what `\s` matches in a Python
/// `str` pattern).
pub fn is_space(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n'
            | '\u{0b}'
            | '\u{0c}'
            | '\r'
            | '\u{1c}'..='\u{1f}'
            | ' '
            | '\u{85}'
            | '\u{a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
    )
}

/// `str.strip()`.
pub fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// `re.findall(r"\S+", s)`: the runs of non-space characters.
pub fn non_space_runs(s: &str) -> Vec<String> {
    s.split(is_space).filter(|run| !run.is_empty()).map(str::to_owned).collect()
}

/// `str.lower()`.
pub fn lower(s: &str) -> String {
    s.to_lowercase()
}

/// `s[n:]`, counting characters.
pub fn skip_chars(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((at, _)) => &s[at..],
        None => "",
    }
}

/// `int(s, base)` for base 10 or 16, as Python parses it: surrounding
/// whitespace, a sign, `0x` for base 16 and single underscores between
/// digits are accepted. `None` where Python raises `ValueError`. Values
/// past `i128` saturate, which is enough for the callers (anything above
/// U+10FFFF is out of range for them). Only ASCII digits are read; Python
/// would also read other Unicode decimal digits.
pub fn int(s: &str, base: u32) -> Option<i128> {
    let s = strip(s);
    let (negative, s) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let mut digits = s;
    let mut underscore_ok = false;
    if base == 16 && (digits.starts_with("0x") || digits.starts_with("0X")) {
        digits = &digits[2..];
        underscore_ok = true;
    }
    if digits.is_empty() {
        return None;
    }
    let mut value: i128 = 0;
    let mut previous_underscore = false;
    let mut any = false;
    for c in digits.chars() {
        if c == '_' {
            if previous_underscore || (!any && !underscore_ok) {
                return None;
            }
            previous_underscore = true;
            continue;
        }
        let digit = c.to_digit(base)?;
        value = value.saturating_mul(i128::from(base)).saturating_add(i128::from(digit));
        previous_underscore = false;
        any = true;
    }
    if previous_underscore || !any {
        return None;
    }
    Some(if negative { -value } else { value })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_like_python_int() {
        assert_eq!(int(" 12\n", 10), Some(12));
        assert_eq!(int("1_2", 10), Some(12));
        assert_eq!(int("1__2", 10), None);
        assert_eq!(int("_1", 10), None);
        assert_eq!(int("0x_1f", 16), Some(31));
        assert_eq!(int("1f", 16), Some(31));
        assert_eq!(int("-5", 10), Some(-5));
        assert_eq!(int("12a", 10), None);
        assert_eq!(int("", 10), None);
    }

    #[test]
    fn strips_python_whitespace() {
        assert_eq!(strip("\u{1c} a \u{3000}"), "a");
        assert_eq!(non_space_runs(" a\u{a0}b  c "), ["a", "b", "c"]);
        assert_eq!(skip_chars("DOCTYPEé x", 8), " x");
    }
}
