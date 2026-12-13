//! `langchain-soup` against Beautiful Soup 4.15 with `html.parser`
//! (`data/soup_reference.json`): the written document, the text and the
//! strings with their classes, for hand-written and random documents.

use langchain_soup::{ROOT, Soup, StringKind};
use serde_json::Value;

fn class_name(kind: StringKind) -> &'static str {
    match kind {
        StringKind::Text => "NavigableString",
        StringKind::Comment => "Comment",
        StringKind::Doctype => "Doctype",
        StringKind::CData => "CData",
        StringKind::ProcessingInstruction => "ProcessingInstruction",
        StringKind::Declaration => "Declaration",
        StringKind::Script => "Script",
        StringKind::Stylesheet => "Stylesheet",
        StringKind::Template => "TemplateString",
        StringKind::RubyText => "RubyTextString",
        StringKind::RubyParenthesis => "RubyParenthesisString",
    }
}

#[test]
fn matches_beautiful_soup() {
    let reference: Value =
        serde_json::from_str(include_str!("data/soup_reference.json")).unwrap_or(Value::Null);
    let cases = reference["cases"].as_array().cloned().unwrap_or_default();
    assert!(cases.len() > 1000);
    let mut failures = Vec::new();
    for case in &cases {
        let html = case["html"].as_str().unwrap_or_default();
        let soup = Soup::parse(html);
        let strings: Vec<Value> = soup
            .descendants(ROOT)
            .into_iter()
            .filter_map(|n| soup.string(n))
            .map(|(text, kind)| serde_json::json!([class_name(kind), text]))
            .collect();
        let got = serde_json::json!({
            "html": html,
            "decode": soup.decode(ROOT),
            "text": soup.get_text(ROOT, "", false),
            "stripped": soup.get_text(ROOT, "|", true),
            "strings": strings,
        });
        if &got != case {
            failures.push(format!("{html:?}\n  want {case}\n  got  {got}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} differ:\n{}",
        failures.len(),
        cases.len(),
        failures[..failures.len().min(6)].join("\n")
    );
}
