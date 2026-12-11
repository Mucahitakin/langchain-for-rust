//! `PythonREPL`, `PythonREPLTool` and `PythonAstREPLTool` against a real
//! Python interpreter, skipped when none is installed.
#![allow(clippy::unwrap_used)]
#![cfg(feature = "python-repl")]

use std::time::Duration;

use langchain_community::tools::python_repl::{PythonAstREPLTool, PythonREPL, PythonREPLTool};
use langchain_core::Tool;
use serde_json::json;

/// The interpreter on `PATH`, if any (run isolated with `-I`).
fn python() -> Option<&'static str> {
    ["python3", "python"].into_iter().find(|p| {
        std::process::Command::new(p)
            .args(["-I", "-c", "import sys; assert sys.version_info >= (3, 9)"])
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

#[tokio::test]
async fn repl_keeps_state_captures_output_and_formats_errors() {
    let Some(program) = python() else {
        eprintln!("skipped: no Python interpreter on PATH");
        return;
    };
    let repl = PythonREPL::with_interpreter(program, ["-I"]);
    assert_eq!(repl.run("x = 41", None).await.unwrap(), "");
    assert_eq!(repl.run("print(x + 1)", None).await.unwrap(), "42\n");
    assert_eq!(repl.run("1/0", None).await.unwrap(), "ZeroDivisionError('division by zero')");
    assert_eq!(repl.run("```python\nprint('hi')\n```", None).await.unwrap(), "hi\n");
    // Each REPL has its own namespaces.
    let other = PythonREPL::with_interpreter(program, ["-I"]);
    assert_eq!(
        other.run("print(x)", None).await.unwrap(),
        "NameError(\"name 'x' is not defined\")"
    );
    // A `BaseException` reaches the caller.
    assert!(repl.run("raise SystemExit(3)", None).await.is_err());
    assert_eq!(repl.run("print(x)", None).await.unwrap(), "41\n");
}

#[tokio::test]
async fn repl_timeout_runs_in_a_separate_process() {
    let Some(program) = python() else {
        eprintln!("skipped: no Python interpreter on PATH");
        return;
    };
    let repl = PythonREPL::with_interpreter(program, ["-I"]);
    let slow =
        repl.run("import time\ntime.sleep(30)", Some(Duration::from_millis(1500))).await.unwrap();
    assert_eq!(slow, "Execution timed out");
    assert_eq!(repl.run("print(6 * 7)", Some(Duration::from_secs(60))).await.unwrap(), "42\n");
    // What the separate process defines is not kept.
    repl.run("y = 1", Some(Duration::from_secs(60))).await.unwrap();
    assert_eq!(repl.run("print(y)", None).await.unwrap(), "NameError(\"name 'y' is not defined\")");
}

#[tokio::test]
async fn ast_tool_evaluates_the_last_expression() {
    let Some(program) = python() else {
        eprintln!("skipped: no Python interpreter on PATH");
        return;
    };
    let tool = PythonAstREPLTool::with_interpreter(program, ["-I"]);
    assert_eq!(tool.definition().name, "python_repl_ast");
    let run = |q: &str| tool.call(json!({"query": q}));
    assert_eq!(run("x = 2\nx * 21").await.unwrap(), "42");
    assert_eq!(run("x").await.unwrap(), "2");
    assert_eq!(run("print('a')").await.unwrap(), "a\n");
    assert_eq!(run("'text'").await.unwrap(), "text");
    assert_eq!(run("[1, {'k': None}]").await.unwrap(), "[1, {\"k\": null}]");
    assert_eq!(run("y = 3").await.unwrap(), "");
    assert_eq!(run("1/0").await.unwrap(), "ZeroDivisionError: division by zero");
    assert_eq!(run("def f(:").await.unwrap().split(':').next(), Some("SyntaxError"));
    assert_eq!(run("```python\nx + y\n```").await.unwrap(), "5");
}

#[tokio::test]
async fn repl_tool_sanitizes_and_runs() {
    let Some(program) = python() else {
        eprintln!("skipped: no Python interpreter on PATH");
        return;
    };
    let tool = PythonREPLTool::with_repl(PythonREPL::with_interpreter(program, ["-I"]));
    assert_eq!(tool.definition().name, "Python_REPL");
    assert_eq!(tool.call(json!({"query": " python print(1 + 1)"})).await.unwrap(), "2\n");
}
