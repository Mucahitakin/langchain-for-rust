//! The text of a response as `str()` of `exa_py`'s `SearchResponse` writes
//! it.

use std::fmt::Write as _;

use serde_json::Value;

/// `str(value)` in Python, for a value parsed from JSON.
pub(crate) fn py_str(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => "None".into(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => py_repr(other),
    }
}

/// `repr(value)` in Python, for a value parsed from JSON.
pub(crate) fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => repr_str(text),
        Value::Array(items) => {
            let items: Vec<String> = items.iter().map(py_repr).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Object(map) => {
            let entries: Vec<String> =
                map.iter().map(|(k, v)| format!("{}: {}", repr_str(k), py_repr(v))).collect();
            format!("{{{}}}", entries.join(", "))
        }
    }
}

/// Python's quoting of a string: single quotes unless the text has a single
/// quote and no double quote.
fn repr_str(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Whether Python would find the value true (`if value:`).
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::Bool(true)) => true,
    }
}

/// One result, as `str()` of `exa_py`'s `Result`.
fn format_result(result: &Value) -> String {
    let field = |name: &str| py_str(result.get(name));
    let mut text = String::new();
    for (label, name) in [
        ("Title", "title"),
        ("URL", "url"),
        ("ID", "id"),
        ("Score", "score"),
        ("Published Date", "publishedDate"),
        ("Author", "author"),
        ("Image", "image"),
        ("Favicon", "favicon"),
        ("Extras", "extras"),
        ("Subpages", "subpages"),
        ("Crawl Date", "crawlDate"),
        ("Snapshot At", "snapshotAt"),
    ] {
        let _ = writeln!(text, "{label}: {}", field(name));
    }
    if result.get("text").is_some_and(|t| !t.is_null()) {
        let _ = writeln!(text, "Text: {}", field("text"));
    }
    if result.get("summary").is_some_and(|s| !s.is_null()) {
        let _ = writeln!(text, "Summary: {}", field("summary"));
    }
    if truthy(result.get("highlights")) {
        let _ = writeln!(text, "Highlights: {}", field("highlights"));
    }
    if truthy(result.get("highlightScores")) {
        let _ = writeln!(text, "Highlight Scores: {}", field("highlightScores"));
    }
    text
}

/// A whole response, as `str()` of `exa_py`'s `SearchResponse`.
pub(crate) fn format_response(response: &Value) -> String {
    let results: Vec<String> = response
        .get("results")
        .and_then(Value::as_array)
        .map(|results| results.iter().map(format_result).collect())
        .unwrap_or_default();
    let mut text = results.join("\n\n");
    if truthy(response.get("context")) {
        let _ = write!(text, "\nContext: {}", py_str(response.get("context")));
    }
    if response.get("output").is_some_and(|o| !o.is_null()) {
        let _ = write!(text, "\nOutput: {}", py_str(response.get("output")));
    }
    if truthy(response.get("resolvedSearchType")) {
        let _ =
            write!(text, "\nResolved Search Type: {}", py_str(response.get("resolvedSearchType")));
    }
    if response.get("searchTime").is_some_and(|t| !t.is_null()) {
        let _ = write!(text, "\nSearch Time: {}ms", py_str(response.get("searchTime")));
    }
    if let Some(cost) = response.get("costDollars").filter(|c| truthy(Some(c))) {
        let _ = write!(text, "\nCostDollars: total={}", py_str(cost.get("total")));
        if truthy(cost.get("search")) {
            let _ = write!(text, "\n  - search: {}", py_str(cost.get("search")));
        }
        if truthy(cost.get("contents")) {
            let _ = write!(text, "\n  - contents: {}", py_str(cost.get("contents")));
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn writes_values_like_python() {
        assert_eq!(
            py_repr(&json!(["a'b", "c\"d'", "x\ny", null, true, 1.5])),
            r#"["a'b", 'c"d\'', 'x\ny', None, True, 1.5]"#
        );
        assert_eq!(py_repr(&json!({"k": {"n": 1}})), "{'k': {'n': 1}}");
        assert_eq!(py_str(Some(&json!("plain"))), "plain");
        assert_eq!(py_str(None), "None");
    }

    #[test]
    fn writes_responses_like_exa_py() {
        let response = json!({
            "results": [
                {"title": "T", "url": "https://a", "id": "https://a", "score": 0.5,
                 "publishedDate": "2024-01-01", "author": null, "text": "body",
                 "highlights": ["h"], "highlightScores": []},
                {"title": "U", "url": "https://b", "id": "b", "summary": "s"}
            ],
            "resolvedSearchType": "neural",
            "searchTime": 12,
            "costDollars": {"total": 0.005, "search": {"neural": 0.005}}
        });
        let expected = "Title: T\nURL: https://a\nID: https://a\nScore: 0.5\n\
            Published Date: 2024-01-01\nAuthor: None\nImage: None\nFavicon: None\nExtras: None\n\
            Subpages: None\nCrawl Date: None\nSnapshot At: None\nText: body\nHighlights: ['h']\n\
            \n\n\
            Title: U\nURL: https://b\nID: b\nScore: None\nPublished Date: None\nAuthor: None\n\
            Image: None\nFavicon: None\nExtras: None\nSubpages: None\nCrawl Date: None\n\
            Snapshot At: None\nSummary: s\n\
            \nResolved Search Type: neural\nSearch Time: 12ms\nCostDollars: total=0.005\n  \
            - search: {'neural': 0.005}";
        assert_eq!(format_response(&response), expected);
    }
}
