//! Reading a pipeline's `config.cfg` (the `confection`/thinc config format):
//! `[dotted.section]` headers, `key = value` lines whose values are JSON
//! (bare words are strings), indented continuation lines, `#`/`;` comment
//! lines and `${section.key}` or `${section:key}` references. A value that is a single
//! reference takes the referenced value; references inside a longer value
//! are substituted as text.

use serde_json::{Map, Value};

use langchain_core::Result;

use super::msgpack::config_error;

/// Parses `config.cfg` text into nested JSON objects.
pub(super) fn parse(text: &str) -> Result<Value> {
    // Raw (uninterpolated) values per section, in order.
    let mut sections: Vec<(String, Vec<(String, String)>)> = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }
        let indented = line.starts_with(' ') || line.starts_with('\t');
        if indented {
            if let Some((_, entries)) = sections.last_mut()
                && let Some((_, value)) = entries.last_mut()
            {
                value.push('\n');
                value.push_str(trimmed);
                continue;
            }
            return Err(config_error(format!("config: unexpected continuation line {line:?}")));
        }
        if let Some(name) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            sections.push((name.trim().to_owned(), Vec::new()));
            continue;
        }
        let Some((key, value)) = trimmed.split_once('=') else {
            return Err(config_error(format!("config: cannot parse line {line:?}")));
        };
        let Some((_, entries)) = sections.last_mut() else {
            return Err(config_error("config: value outside of a section"));
        };
        entries.push((key.trim().to_owned(), value.trim().to_owned()));
    }
    let raw: Vec<(String, String, String)> = sections
        .iter()
        .flat_map(|(s, entries)| {
            entries.iter().map(move |(k, v)| (s.clone(), k.clone(), v.clone()))
        })
        .collect();
    let mut root = Value::Object(Map::new());
    for (section, _) in &sections {
        ensure_section(&mut root, section)?;
    }
    for (section, key, value) in &raw {
        let resolved = resolve(value, &raw, 0)?;
        let target = ensure_section(&mut root, section)?;
        target.insert(key.clone(), resolved);
    }
    Ok(root)
}

fn ensure_section<'a>(root: &'a mut Value, section: &str) -> Result<&'a mut Map<String, Value>> {
    let mut node = root;
    for part in section.split('.') {
        let Value::Object(map) = node else {
            return Err(config_error(format!("config: section {section} conflicts with a value")));
        };
        node = map.entry(part.to_owned()).or_insert_with(|| Value::Object(Map::new()));
    }
    match node {
        Value::Object(map) => Ok(map),
        _ => Err(config_error(format!("config: section {section} conflicts with a value"))),
    }
}

fn lookup(reference: &str, raw: &[(String, String, String)], depth: usize) -> Result<Value> {
    let (section, key) = reference
        .split_once(':')
        .or_else(|| reference.rsplit_once('.'))
        .ok_or_else(|| config_error(format!("config: bad reference ${{{reference}}}")))?;
    let value = raw
        .iter()
        .find(|(s, k, _)| s == section && k == key)
        .map(|(_, _, v)| v)
        .ok_or_else(|| config_error(format!("config: unknown reference ${{{reference}}}")))?;
    resolve(value, raw, depth + 1)
}

fn resolve(value: &str, raw: &[(String, String, String)], depth: usize) -> Result<Value> {
    if depth > 32 {
        return Err(config_error("config: references nest too deeply"));
    }
    if let Some(inner) = value.strip_prefix("${").and_then(|v| v.strip_suffix('}'))
        && !inner.contains("${")
        && !inner.contains('}')
    {
        return lookup(inner, raw, depth);
    }
    let mut text = String::new();
    let mut rest = value;
    while let Some(start) = rest.find("${") {
        text.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let end = after
            .find('}')
            .ok_or_else(|| config_error(format!("config: unterminated reference in {value:?}")))?;
        match lookup(&after[..end], raw, depth)? {
            Value::String(s) => text.push_str(&s),
            other => text.push_str(&other.to_string()),
        }
        rest = &after[end + 1..];
    }
    text.push_str(rest);
    Ok(serde_json::from_str(&text).unwrap_or(Value::String(text)))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    #[test]
    fn references_take_both_notations() {
        let config =
            "[a.b]\nwidth = 96\n[c]\nx = ${a.b:width}\ny = ${a.b.width}\nz = w${a.b:width}";
        assert_eq!(parse(config).unwrap()["c"], json!({"x": 96, "y": 96, "z": "w96"}));
        assert!(parse("[c]\nx = ${a:b}").is_err());
    }
}
