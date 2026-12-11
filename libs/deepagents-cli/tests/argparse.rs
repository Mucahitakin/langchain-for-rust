//! The argument parser against Python's: every case in
//! `fixtures/argparse.json` was parsed by Python's `build_parser` with
//! Python 3.14 (80 columns); the port must give the same namespace, the
//! same error output, or stop for help or the version.
#![allow(clippy::unwrap_used)]

use deepagents_cli::argparse::{Stop, format_error, parse_args, parser_at};
use serde_json::Value;

#[test]
fn parses_like_python_argparse() {
    let cases: Vec<Value> = serde_json::from_str(include_str!("fixtures/argparse.json")).unwrap();
    let mut failures = Vec::new();
    for case in &cases {
        let argv: Vec<String> = case["argv"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect();
        let code = case["code"].as_i64().unwrap();
        let got = parse_args(&argv);
        let ok = match (&got, code) {
            (Ok(ns), 0) => {
                let expected = case["ns"].as_object().cloned().unwrap_or_default();
                let actual: serde_json::Map<String, Value> = ns.clone().into_iter().collect();
                if expected == actual {
                    true
                } else {
                    failures.push(format!(
                        "{argv:?}: namespace\n  python: {expected:?}\n  rust:   {actual:?}"
                    ));
                    continue;
                }
            }
            (Err(Stop::Help { .. } | Stop::Version), 0) => case["ns"].is_null(),
            (Err(Stop::Error { parser, message }), 2) => {
                let text = format_error("dcode", parser_at(parser), message, 78);
                if text == case["err"].as_str().unwrap() {
                    true
                } else {
                    failures.push(format!(
                        "{argv:?}: error\n  python: {:?}\n  rust:   {text:?}",
                        case["err"]
                    ));
                    continue;
                }
            }
            _ => false,
        };
        if !ok {
            failures.push(format!("{argv:?}: python exit {code} {:?}, rust {got:?}", case["err"]));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} cases differ:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

#[test]
fn completion_scripts_match_python() {
    let cases: serde_json::Map<String, Value> =
        serde_json::from_str(include_str!("fixtures/completion.json")).unwrap();
    for (key, expected) in cases {
        let (shell, programs) = key.split_once(':').unwrap();
        let programs: Vec<String> = programs.split(',').map(str::to_owned).collect();
        let script = deepagents_cli::completion::render_script(shell, &programs).unwrap();
        assert_eq!(script, expected.as_str().unwrap(), "{key}");
    }
}
