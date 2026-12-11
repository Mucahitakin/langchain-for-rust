//! Custom-stream events of the main agent (Python's `custom` branch of
//! `execute_task_textual`): subagent fan-out and rubric results.

use serde_json::Value;

use super::{App, Effect, Entry};

/// Python's `_format_rubric_event` of the Textual adapter.
pub fn format_rubric_event(data: &Value, ascii: bool) -> Option<String> {
    let (hourglass, retry, check, warning, ellipsis) = if ascii {
        ("[~]", "[R]", "[OK]", "[!]", "...")
    } else {
        ("⏳", "↻", "✓", "⚠", "…")
    };
    match data.get("type").and_then(Value::as_str) {
        Some("rubric_evaluation_start") => {
            let show = data.get("show_iteration") == Some(&Value::Bool(true));
            let label = match data.get("iteration").map_or(Some(0), Value::as_i64) {
                Some(iteration) if show => format!(" (iteration {})", iteration + 1),
                _ => String::new(),
            };
            Some(format!("{hourglass} Checking acceptance criteria{label}{ellipsis}"))
        }
        Some("rubric_evaluation_end") => {
            let result = data.get("result").filter(|r| !r.is_null())?;
            let unverified = data.get("unverified") == Some(&Value::Bool(true));
            let summary = if unverified {
                "Acceptance criteria could not be verified"
            } else {
                "Acceptance criteria not yet satisfied"
            };
            Some(match result.as_str() {
                Some("satisfied") => format!("{check} Acceptance criteria satisfied"),
                Some("needs_revision") => format!("{retry} {summary}"),
                Some("max_iterations_reached") => {
                    format!("{warning} {summary} (iteration limit reached)")
                }
                Some("failed") => format!("{warning} Rubric is invalid or cannot be evaluated"),
                Some("grader_error") => format!("{warning} Acceptance criteria check failed"),
                _ => format!("{warning} Acceptance criteria check ended"),
            })
        }
        _ => None,
    }
}

fn py_text(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(false)) => String::new(),
        Some(other) => crate::tui::text::py_str(other),
    }
}

/// Python's `_format_rubric_details`.
pub fn format_rubric_details(data: &Value, goal_active: bool) -> String {
    let result = data.get("result").and_then(Value::as_str);
    if data.get("result").is_none_or(Value::is_null) || result == Some("satisfied") {
        return String::new();
    }
    let mut sections = Vec::new();
    let explanation = py_text(data.get("explanation"));
    if !explanation.trim().is_empty() {
        sections.push(format!("Explanation\n{}", explanation.trim()));
    }
    let mut failing = Vec::new();
    let mut passing = Vec::new();
    for criterion in data.get("criteria").and_then(Value::as_array).into_iter().flatten() {
        if !criterion.is_object() {
            continue;
        }
        let name = {
            let n = py_text(criterion.get("name"));
            let n = n.trim().to_owned();
            if n.is_empty() { "Unnamed criterion".to_owned() } else { n }
        };
        match criterion.get("passed") {
            Some(Value::Bool(false)) => {
                failing.push((name, py_text(criterion.get("gap")).trim().to_owned()));
            }
            Some(Value::Bool(true)) => passing.push(name),
            _ => {}
        }
    }
    if !passing.is_empty() {
        let mut lines = vec!["Satisfied criteria".to_owned()];
        lines.extend(passing.iter().map(|n| format!("- {n}")));
        sections.push(lines.join("\n"));
    }
    if !failing.is_empty() {
        let mut lines = vec!["Unmet criteria".to_owned()];
        for (name, gap) in &failing {
            lines.push(if gap.is_empty() {
                format!("- {name}")
            } else {
                format!("- {name}\n  {gap}")
            });
        }
        sections.push(lines.join("\n"));
    }
    let unverified = data.get("unverified") == Some(&Value::Bool(true));
    let revision = matches!(result, Some("needs_revision" | "max_iterations_reached"));
    let next_step = if result == Some("max_iterations_reached") && goal_active {
        "The goal remains active. Continue with another prompt to resume or retry, use `/goal <objective>` to amend it, or `/goal clear` to clear it."
    } else if revision && unverified {
        "The grader could not account for every criterion, so the full rubric was not verified. Retry the check to re-verify the work."
    } else if revision {
        "Address every unmet criterion, then retry the check."
    } else if result == Some("failed") {
        "Review or replace the rubric before grading again."
    } else if result == Some("grader_error") {
        "Retry the check, or choose a different grader model."
    } else {
        "Review the grader details before continuing."
    };
    sections.push(format!("Next step\n{next_step}"));
    sections.join("\n\n")
}

impl App {
    /// A `custom` payload from the main agent.
    pub(super) fn on_custom(&mut self, data: &Value) -> Vec<Effect> {
        if self.on_cost_event(data, true) {
            return Vec::new();
        }
        if data.get("type").and_then(Value::as_str) == Some("model_attempt") {
            self.cache_attempt_event(data);
            return Vec::new();
        }
        if data.get("type").and_then(Value::as_str) == Some("model_retry") {
            self.model_retry_event(data);
            return Vec::new();
        }
        if data.get("type").and_then(Value::as_str) == Some("subagent") {
            let now = self.now;
            self.subagent_panel.on_event(data, now);
            return Vec::new();
        }
        if data.get("type").and_then(Value::as_str) == Some("rubric_evaluation_end") {
            self.record_goal_grade(data);
        }
        if let Some(summary) = format_rubric_event(data, self.glyphs.ascii) {
            let details =
                if data.get("type").and_then(Value::as_str) == Some("rubric_evaluation_end") {
                    format_rubric_details(data, self.active_goal.is_some())
                } else {
                    String::new()
                };
            if details.is_empty() {
                self.mount(Entry::App(summary));
            } else {
                self.mount(Entry::Rubric { summary, details, expanded: false });
            }
        }
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rubric_text_matches_python() {
        let start =
            json!({"type": "rubric_evaluation_start", "iteration": 1, "show_iteration": true});
        assert_eq!(
            format_rubric_event(&start, false).as_deref(),
            Some("⏳ Checking acceptance criteria (iteration 2)…")
        );
        let end = json!({
            "type": "rubric_evaluation_end",
            "result": "needs_revision",
            "explanation": " Missing tests ",
            "criteria": [
                {"name": "Builds", "passed": true},
                {"name": "Tested", "passed": false, "gap": "no tests"},
            ],
        });
        assert_eq!(
            format_rubric_event(&end, false).as_deref(),
            Some("↻ Acceptance criteria not yet satisfied")
        );
        assert_eq!(
            format_rubric_details(&end, false),
            "Explanation\nMissing tests\n\nSatisfied criteria\n- Builds\n\nUnmet criteria\n- Tested\n  no tests\n\nNext step\nAddress every unmet criterion, then retry the check."
        );
    }
}
