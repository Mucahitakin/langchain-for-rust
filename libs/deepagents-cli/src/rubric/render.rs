//! Headless lines for the rubric events of a run, Python's
//! `_process_rubric_event` in `client/non_interactive.py`.

use serde_json::Value;

use crate::glyphs::{ASCII_GLYPHS, Glyphs};

use super::args::py_strip;

/// Python's `Glyphs.hourglass`: `⏳` or `[~]`.
pub fn hourglass(glyphs: &Glyphs) -> &'static str {
    if *glyphs == ASCII_GLYPHS { "[~]" } else { "⏳" }
}

/// Python's `Glyphs.retry`: `↻` or `[R]`.
pub fn retry(glyphs: &Glyphs) -> &'static str {
    if *glyphs == ASCII_GLYPHS { "[R]" } else { "↻" }
}

/// Python's truthiness of a JSON value.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Python's `str()` of a JSON value.
fn py_str(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// The failed criteria, Python's loop over `data.get("criteria", [])`.
fn failed_criteria(data: &Value, glyphs: &Glyphs, lines: &mut Vec<String>) {
    let Some(Value::Array(criteria)) = data.get("criteria") else { return };
    for criterion in criteria {
        let Value::Object(map) = criterion else { continue };
        if map.get("passed").is_none_or(truthy) {
            continue;
        }
        let name = map.get("name").map_or_else(|| "criterion".to_owned(), py_str);
        let gap = map.get("gap").map_or_else(String::new, py_str);
        let gap = py_strip(&gap);
        let detail = if gap.is_empty() { String::new() } else { format!(" — {gap}") };
        lines.push(format!("  {} {name}{detail}", glyphs.error));
    }
}

/// The lines Python prints for a custom stream event of `RubricMiddleware`
/// (`rubric_evaluation_start` or `rubric_evaluation_end`), as plain text
/// joined by `\n`; `None` for other events and for an end event without a
/// result.
///
/// `show_iterations` is Python's `show_rubric_iterations`, true when
/// `--rubric-max-iterations` was given. The lines go to the console
/// (`stdout`, or `stderr` with `--quiet`), one `Io::status` each. Python
/// renders these events for every namespace.
///
/// To get the events, `run_turn` has to stream with `StreamMode::Custom` too
/// and call this for each `EventKind::Custom(value)`.
pub fn render_rubric_event(data: &Value, show_iterations: bool, glyphs: &Glyphs) -> Option<String> {
    let kind = data.get("type").and_then(Value::as_str)?;
    if kind == "rubric_evaluation_start" {
        // Python's `isinstance(iteration, int)`, which `bool` passes.
        let iteration = match data.get("iteration") {
            None => Some(0),
            Some(Value::Number(n)) => n.as_i64(),
            Some(Value::Bool(b)) => Some(i64::from(*b)),
            Some(_) => None,
        };
        let label = match iteration {
            Some(iteration) if show_iterations => format!(" (iteration {})", iteration + 1),
            _ => String::new(),
        };
        return Some(format!(
            "{} Checking acceptance criteria{label}{}",
            hourglass(glyphs),
            glyphs.ellipsis
        ));
    }
    if kind != "rubric_evaluation_end" {
        return None;
    }
    let explanation = match data.get("explanation") {
        Some(Value::String(text)) => py_strip(text).to_owned(),
        _ => String::new(),
    };
    let suffix = if explanation.is_empty() { String::new() } else { format!(": {explanation}") };
    let mut lines = Vec::new();
    match data.get("result") {
        None | Some(Value::Null) => return None,
        Some(Value::String(result)) if result == "satisfied" => {
            lines.push(format!("{} Acceptance criteria satisfied", glyphs.checkmark));
        }
        Some(Value::String(result)) if result == "needs_revision" => {
            lines.push(format!("{} Acceptance criteria not yet satisfied{suffix}", retry(glyphs)));
            failed_criteria(data, glyphs, &mut lines);
        }
        Some(Value::String(result)) if result == "max_iterations_reached" => {
            lines.push(format!(
                "{} Acceptance criteria not yet satisfied (iteration limit reached){suffix}",
                glyphs.warning
            ));
            failed_criteria(data, glyphs, &mut lines);
        }
        Some(Value::String(result)) if result == "failed" || result == "grader_error" => {
            let label = if result == "failed" {
                "Rubric is invalid or cannot be evaluated"
            } else {
                "Acceptance criteria check failed"
            };
            lines.push(format!("{} {label}{suffix}", glyphs.warning));
        }
        Some(_) => {
            lines.push(format!("{} Acceptance criteria check ended{suffix}", glyphs.warning));
        }
    }
    Some(lines.join("\n"))
}
