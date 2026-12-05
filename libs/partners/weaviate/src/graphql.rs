//! Safe pieces of GraphQL text.
//!
//! Weaviate's `Get` queries take their arguments inline, so every value the
//! store puts into a query goes through here: names are checked against the
//! GraphQL name grammar, strings are escaped so that only printable ASCII
//! remains, and numbers must be finite.

use langchain_core::{Error, Result};

/// Longest property or class name Weaviate accepts.
const MAX_NAME: usize = 231;

/// Checks a GraphQL name: `[_A-Za-z][_0-9A-Za-z]*`, at most 231 characters.
pub(crate) fn check_name(what: &str, name: &str) -> Result<()> {
    let mut bytes = name.bytes();
    let valid = name.len() <= MAX_NAME
        && bytes.next().is_some_and(|b| b == b'_' || b.is_ascii_alphabetic())
        && bytes.all(|b| b == b'_' || b.is_ascii_alphanumeric());
    if !valid {
        let shown: String = name.chars().take(64).collect();
        return Err(Error::InvalidInput(format!(
            "{what} must be a GraphQL name (a letter or `_`, then letters, digits or `_`, \
             at most {MAX_NAME} characters), got {shown:?}"
        )));
    }
    Ok(())
}

/// A GraphQL string literal holding `text`. Only printable ASCII appears
/// raw; quotes, backslashes, control characters and everything beyond
/// ASCII are written as escapes (`\uXXXX`, with surrogate pairs above the
/// Basic Multilingual Plane), so the literal cannot end early or smuggle in
/// syntax.
pub(crate) fn string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            ' '..='~' => out.push(c),
            _ => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
    out.push('"');
    out
}

/// A GraphQL number literal; NaN and infinities are refused.
pub(crate) fn number(value: f64) -> Result<String> {
    if !value.is_finite() {
        return Err(Error::InvalidInput("numbers in filters must be finite".into()));
    }
    Ok(format!("{value}"))
}

/// A GraphQL list of floats, for `nearVector`. The caller checked that all
/// values are finite.
pub(crate) fn vector(values: &[f32]) -> String {
    let items: Vec<String> = values.iter().map(|v| format!("{v}")).collect();
    format!("[{}]", items.join(","))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn escapes_strings_strictly() {
        assert_eq!(string("plain text"), r#""plain text""#);
        assert_eq!(string(r#"a"b\c"#), r#""a\"b\\c""#);
        assert_eq!(string("line\nbreak\t"), r#""line\u000abreak\u0009""#);
        // U+00E9 and U+1F600, which needs a surrogate pair.
        let bs = char::from(92_u8);
        let input: String =
            [char::from(0xe9_u8)].into_iter().chain(char::from_u32(0x1f600)).collect();
        assert_eq!(string(&input), format!("\"{bs}u00e9{bs}ud83d{bs}ude00\""));
        // An attempt to close the literal and add a clause stays inside it.
        let attack = r#"x"}) { Secret { key } } #"#;
        let literal = string(attack);
        assert!(literal.starts_with('"') && literal.ends_with('"'));
        let inner = &literal[1..literal.len() - 1];
        let mut escaped = false;
        for c in inner.chars() {
            assert!(escaped || c != '"', "unescaped quote in {literal}");
            escaped = !escaped && c == '\\';
        }
        assert!(literal.bytes().all(|b| (b' '..=b'~').contains(&b)));
    }

    #[test]
    fn checks_names_and_numbers() {
        for good in ["text", "_x", "Docs_2", "a"] {
            assert!(check_name("x", good).is_ok(), "{good}");
        }
        for bad in ["", "2x", "a-b", "a b", "a.b", "é", "a\"", "x){", &"a".repeat(232)] {
            assert!(check_name("x", bad).is_err(), "{bad}");
        }
        assert_eq!(number(2.5).unwrap(), "2.5");
        assert_eq!(number(-3.0).unwrap(), "-3");
        assert!(number(f64::NAN).is_err() && number(f64::INFINITY).is_err());
        assert_eq!(vector(&[1.0, -0.5, 1e-7]), "[1,-0.5,0.0000001]");
    }
}
