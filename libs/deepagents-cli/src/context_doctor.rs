//! Estimated context audit for `/context-doctor`, Python's
//! `context_doctor.py`.

use serde_json::{Map, Value, json};

use crate::mcp::McpServerInfo;
use crate::skills::load::ExtendedSkill;

/// One component in the audit, Python's `ContextDoctorRow`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextDoctorRow {
    /// The label.
    pub label: String,
    /// Estimated tokens; `None` when unavailable.
    pub tokens: Option<u64>,
    /// A detail after the count.
    pub detail: String,
}

/// The audit, Python's `ContextDoctorReport`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextDoctorReport {
    /// The rows.
    pub rows: Vec<ContextDoctorRow>,
    /// Their sum.
    pub injected_tokens: u64,
    /// The conversation's estimate.
    pub conversation_tokens: Option<u64>,
    /// The provider-reported context.
    pub provider_tokens: Option<u64>,
}

/// Python's `estimate_text_tokens`: four characters per token, rounded up.
pub fn estimate_text_tokens(text: &str) -> u64 {
    u64::try_from(text.chars().count().div_ceil(4)).unwrap_or(u64::MAX)
}

/// `json.dumps(value, separators=(",", ":"), sort_keys=True)`.
pub fn dumps_sorted(value: &Value) -> String {
    fn sorted(value: &Value) -> Value {
        match value {
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                let mut out = Map::new();
                for key in keys {
                    out.insert(key.clone(), sorted(&map[key]));
                }
                Value::Object(out)
            }
            Value::Array(items) => Value::Array(items.iter().map(sorted).collect()),
            other => other.clone(),
        }
    }
    crate::approvals::auto::context::json_dumps_ascii_compact(&sorted(value))
}

fn bounded(text: &str, ellipsis: &str) -> String {
    const LIMIT: usize = 160;
    if text.chars().count() <= LIMIT {
        return text.to_owned();
    }
    let keep = LIMIT.saturating_sub(ellipsis.chars().count());
    format!("{}{ellipsis}", text.chars().take(keep).collect::<String>())
}

fn skill_tokens(skill: &ExtendedSkill) -> u64 {
    estimate_text_tokens(&format!("{} {} {}", skill.name, skill.description, skill.path))
}

/// Python's `format_memory_prompt`: HTML comments stripped.
pub fn format_memory_prompt(contents: &[(String, String)], template: &str) -> String {
    let strip = |text: &str| -> String {
        let mut out = String::new();
        let mut rest = text;
        while let Some(start) = rest.find("<!--") {
            out.push_str(&rest[..start]);
            match rest[start + 4..].find("-->") {
                Some(end) => rest = &rest[start + 4 + end + 3..],
                None => {
                    out.push_str(&rest[start..]);
                    rest = "";
                }
            }
        }
        out.push_str(rest);
        out.trim_end().to_owned()
    };
    let sections: Vec<String> =
        contents.iter().map(|(path, text)| format!("{path}\n\n{}", strip(text))).collect();
    let body: Vec<&str> =
        sections.iter().filter(|s| !s.trim().is_empty()).map(String::as_str).collect();
    let body = body.join("\n\n");
    let body = if body.is_empty() { "(No memory loaded)".to_owned() } else { body };
    template.replace("{agent_memory}", &body)
}

/// Python's `format_skills_locations` over `(path, label)` sources.
pub fn format_skills_locations(sources: &[(String, String)]) -> String {
    let last = sources.len().saturating_sub(1);
    sources
        .iter()
        .enumerate()
        .map(|(i, (path, label))| {
            let suffix = if i == last { " (higher priority)" } else { "" };
            format!("**{label} Skills**: `{path}`{suffix}")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Python's `format_skills_prompt`.
pub fn format_skills_prompt(skills: &[ExtendedSkill], sources: &[(String, String)]) -> String {
    let mut lines = Vec::new();
    for skill in skills {
        let mut annotations = Vec::new();
        if let Some(license) = skill.license.as_deref().filter(|l| !l.is_empty()) {
            annotations.push(format!("License: {license}"));
        }
        if let Some(compat) = skill.compatibility.as_deref().filter(|c| !c.is_empty()) {
            annotations.push(format!("Compatibility: {compat}"));
        }
        let suffix = if annotations.is_empty() {
            String::new()
        } else {
            format!(" ({})", annotations.join(", "))
        };
        lines.push(format!("- **{}**: {}{suffix}", skill.name, skill.description));
        if !skill.allowed_tools.is_empty() {
            lines.push(format!("  -> Allowed tools: {}", skill.allowed_tools.join(", ")));
        }
        lines.push(format!("  -> Read `{}` for full instructions", skill.path));
    }
    let list =
        if lines.is_empty() { "(No skills available yet)".to_owned() } else { lines.join("\n") };
    deepagents::middleware::SKILLS_SYSTEM_PROMPT
        .replace("{skills_locations}", &format_skills_locations(sources))
        .replace("{skills_load_warnings}", "")
        .replace("{skills_list}", &list)
}

fn skills_detail(skills: &[ExtendedSkill]) -> String {
    let mut ranked: Vec<(&str, u64)> =
        skills.iter().map(|s| (s.name.as_str(), skill_tokens(s))).collect();
    // Python's stable `sorted(..., reverse=True)`.
    ranked.sort_by_key(|entry| std::cmp::Reverse(entry.1));
    ranked.truncate(5);
    if ranked.is_empty() {
        return String::new();
    }
    let parts: Vec<String> = ranked.iter().map(|(n, t)| format!("{n} ~{t}")).collect();
    format!("largest: {}", parts.join(", "))
}

fn mcp_row(server: &McpServerInfo, ellipsis: &str) -> ContextDoctorRow {
    if server.status != "ok" {
        let detail = server.error.clone().unwrap_or_else(|| server.status.replace('_', " "));
        return ContextDoctorRow {
            label: bounded(&format!("MCP: {}", server.name), ellipsis),
            tokens: Some(0),
            detail: bounded(&detail, ellipsis),
        };
    }
    let text: String = server
        .tools
        .iter()
        .map(|tool| {
            dumps_sorted(&json!({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool
                        .input_schema
                        .clone()
                        .filter(|s| !s.is_null() && s.as_object().is_none_or(|o| !o.is_empty()))
                        .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                },
            }))
        })
        .collect();
    let count = server.tools.len();
    let noun = if count == 1 { "tool" } else { "tools" };
    ContextDoctorRow {
        label: bounded(&format!("MCP: {} ({count} {noun})", server.name), ellipsis),
        tokens: Some(estimate_text_tokens(&text)),
        detail: String::new(),
    }
}

/// The inputs of [`build_context_doctor_report`].
pub struct DoctorInputs<'a> {
    /// The base system prompt.
    pub system_prompt: Option<&'a str>,
    /// The memory fragment.
    pub memory_prompt: Option<&'a str>,
    /// Memory files read.
    pub memory_files: usize,
    /// The skills index.
    pub skills_prompt: Option<&'a str>,
    /// The skills.
    pub skills: &'a [ExtendedSkill],
    /// Built-in tool schemas (`convert_to_openai_tool`); `None` unavailable.
    pub built_in_tools: Option<&'a [Option<Value>]>,
    /// The MCP servers.
    pub mcp_servers: &'a [McpServerInfo],
    /// The conversation estimate.
    pub conversation_tokens: Option<u64>,
    /// The provider-reported context.
    pub provider_tokens: Option<u64>,
    /// The glyph ellipsis.
    pub ellipsis: &'a str,
}

/// Python's `build_context_doctor_report`.
pub fn build_context_doctor_report(inputs: &DoctorInputs<'_>) -> ContextDoctorReport {
    const UNAVAILABLE: &str = "unavailable for custom or remote agent";
    let mut rows = vec![
        ContextDoctorRow {
            label: "System prompt (base)".into(),
            tokens: inputs.system_prompt.map(estimate_text_tokens),
            detail: if inputs.system_prompt.is_none() { UNAVAILABLE.into() } else { String::new() },
        },
        ContextDoctorRow {
            label: format!("AGENTS.md memory ({} files)", inputs.memory_files),
            tokens: inputs.memory_prompt.map(estimate_text_tokens),
            detail: if inputs.memory_prompt.is_none() { UNAVAILABLE.into() } else { String::new() },
        },
        ContextDoctorRow {
            label: format!("Skills index ({} loaded)", inputs.skills.len()),
            tokens: inputs.skills_prompt.map(estimate_text_tokens),
            detail: skills_detail(inputs.skills),
        },
    ];
    match inputs.built_in_tools {
        None => rows.push(ContextDoctorRow {
            label: "Built-in tool schemas".into(),
            tokens: None,
            detail: UNAVAILABLE.into(),
        }),
        Some(tools) => {
            let schemas: Vec<&Value> = tools.iter().flatten().collect();
            let text: String = schemas.iter().map(|s| dumps_sorted(s)).collect();
            let detail = if schemas.len() == tools.len() {
                "sent with every request".to_owned()
            } else {
                format!("{} of {} schemas available", schemas.len(), tools.len())
            };
            rows.push(ContextDoctorRow {
                label: format!("Built-in tool schemas ({} tools)", tools.len()),
                tokens: Some(estimate_text_tokens(&text)),
                detail,
            });
        }
    }
    rows.extend(inputs.mcp_servers.iter().map(|s| mcp_row(s, inputs.ellipsis)));
    let injected = rows.iter().map(|r| r.tokens.unwrap_or(0)).sum();
    ContextDoctorReport {
        rows,
        injected_tokens: injected,
        conversation_tokens: inputs.conversation_tokens,
        provider_tokens: inputs.provider_tokens,
    }
}

/// Python's `f"{n:,}"`.
fn thousands(n: i128) -> String {
    let digits = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    if n < 0 { format!("-{out}") } else { out }
}

fn pad_right(text: &str, width: usize) -> String {
    format!("{text:>width$}")
}

/// Python's `render_context_doctor_report`.
pub fn render_context_doctor_report(report: &ContextDoctorReport) -> String {
    let mut lines =
        vec!["Fresh-session context audit (estimated tokens)".to_owned(), String::new()];
    let width = report.rows.iter().map(|r| r.label.chars().count()).max().unwrap_or(0);
    let label = |text: &str| {
        let pad = width.saturating_sub(text.chars().count());
        format!("{text}{}", " ".repeat(pad))
    };
    for row in &report.rows {
        let value = row
            .tokens
            .map_or_else(|| "unavailable".to_owned(), |t| format!("~{}", thousands(i128::from(t))));
        let detail =
            if row.detail.is_empty() { String::new() } else { format!("  {}", row.detail) };
        lines.push(format!("{}  {}{detail}", label(&row.label), pad_right(&value, 11)));
    }
    lines.push(format!(
        "{}  ~{}",
        label("TOTAL injected before conversation"),
        pad_right(&thousands(i128::from(report.injected_tokens)), 10)
    ));
    if let Some(conversation) = report.conversation_tokens {
        lines.push(format!(
            "{}  ~{}",
            label("Conversation history"),
            pad_right(&thousands(i128::from(conversation)), 10)
        ));
    }
    if let Some(provider) = report.provider_tokens {
        let explained = i128::from(report.injected_tokens)
            + i128::from(report.conversation_tokens.unwrap_or(0));
        let remainder = i128::from(provider) - explained;
        let signed =
            if remainder < 0 { thousands(remainder) } else { format!("+{}", thousands(remainder)) };
        lines.push(format!(
            "{}  {}",
            label("Provider-reported context"),
            pad_right(&thousands(i128::from(provider)), 11)
        ));
        lines.push(format!(
            "{}  {}",
            label("Unattributed / estimation delta"),
            pad_right(&signed, 11)
        ));
    }
    lines.push(String::new());
    lines.push("Approximate: section counts use about four characters per token.".into());
    lines.push("Trim skills or disable an MCP server, then run /context-doctor again.".into());
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn report_renders_like_python() {
        let report = build_context_doctor_report(&DoctorInputs {
            system_prompt: Some("abcdefgh"),
            memory_prompt: None,
            memory_files: 0,
            skills_prompt: Some("x"),
            skills: &[],
            built_in_tools: Some(&[Some(json!({"b": 1, "a": "é"}))]),
            mcp_servers: &[],
            conversation_tokens: Some(1234),
            provider_tokens: Some(1000),
            ellipsis: "…",
        });
        let text = render_context_doctor_report(&report);
        assert!(text.contains("System prompt (base)                      ~2\n"), "{text}");
        assert!(text.contains("unavailable  unavailable for custom or remote agent"), "{text}");
        assert!(text.contains("Conversation history             ~     1,234"), "{text}");
        assert!(text.contains("TOTAL injected before conversation  ~         8"), "{text}");
        assert!(text.contains("Unattributed / estimation delta"), "{text}");
        assert_eq!(dumps_sorted(&json!({"b": 1, "a": "\u{e9}"})), "{\"a\":\"\\u00e9\",\"b\":1}");
        assert_eq!(thousands(-1234), "-1,234");
    }
}
