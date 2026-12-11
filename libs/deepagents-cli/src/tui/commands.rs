//! The slash commands, Python's `command_registry.py`, the `/help` text of
//! `app.py`, and the slash-command completion of
//! `tui/widgets/autocomplete.py`.

use crate::tui::diff::string_ratio;

/// A slash command, Python's `SlashCommand`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlashCommand {
    /// Name with its slash.
    pub name: &'static str,
    /// What it does.
    pub description: &'static str,
    /// Arguments shown after the name.
    pub argument_hint: &'static str,
    /// Other names.
    pub aliases: &'static [&'static str],
    /// Words the completion also matches.
    pub hidden_keywords: &'static str,
    /// Shown only with `DEEPAGENTS_CODE_EXPERIMENTAL`.
    pub experimental: bool,
}

const fn cmd(
    name: &'static str,
    description: &'static str,
    argument_hint: &'static str,
    aliases: &'static [&'static str],
    hidden_keywords: &'static str,
) -> SlashCommand {
    SlashCommand { name, description, argument_hint, aliases, hidden_keywords, experimental: false }
}

/// Python's `COMMANDS`, in order.
pub const COMMANDS: [SlashCommand; 46] = [
    cmd("/agents", "Browse and switch between available agents", "", &[], "switch profile persona"),
    cmd(
        "/auto",
        "Switch to Auto approval mode or manage its classifier model",
        "[model [<spec>|clear]]",
        &[],
        "approval mode classifier automatic auto-approve shift+tab model",
    ),
    cmd(
        "/manual",
        "Switch to Manual approval mode",
        "",
        &[],
        "approval mode approve prompt review shift+tab",
    ),
    cmd(
        "/yolo",
        "Switch to YOLO approval mode (no review)",
        "",
        &[],
        "approval mode unrestricted auto-approve dangerous shift+tab",
    ),
    cmd(
        "/auth",
        "Connect and manage provider and service credentials",
        "",
        &["/connect"],
        "key keys credential credentials login token api tracing langsmith",
    ),
    cmd(
        "/btw",
        "Ask a side question without changing the conversation",
        "[question]",
        &[],
        "aside question background",
    ),
    cmd("/clear", "Start a fresh thread", "", &[], "reset"),
    cmd("/copy", "Copy the latest assistant message to clipboard", "", &[], ""),
    cmd(
        "/context",
        "Show current context window usage",
        "",
        &[],
        "tokens window usage remaining offload compact",
    ),
    cmd(
        "/context-doctor",
        "Audit what a session injects and its estimated token cost",
        "",
        &[],
        "tokens prompt skills memory mcp schemas bloat",
    ),
    cmd("/cost", "Show estimated thread cost", "", &[], "price spend usage tokens dollars usd"),
    cmd("/force-clear", "Recover a stuck session with a fresh thread", "", &[], "reset interrupt"),
    cmd(
        "/goal",
        "Set and manage a persistent objective with acceptance criteria",
        "[<objective>|amend <feedback>|pause|resume|show|clear|model|max-iterations]",
        &[],
        "objective criteria acceptance amend pause resume rubric grader grading model iterations",
    ),
    cmd("/editor", "Open prompt in an external editor ($EDITOR)", "", &[], ""),
    cmd(
        "/effort",
        "Set reasoning effort for the current model",
        "[<level>|clear]",
        &[],
        "reasoning thinking level",
    ),
    cmd(
        "/mcp",
        "Manage MCP servers and authentication",
        "[login <server> | reconnect]",
        &[],
        "servers oauth authenticate reconnect disable enable",
    ),
    cmd(
        "/plugins",
        "Manage plugins",
        "",
        &[],
        "plugin marketplace skills mcp enable disable install",
    ),
    cmd(
        "/prompts",
        "Search and reuse a previous prompt",
        "",
        &[],
        "history clipboard recent recall submitted",
    ),
    cmd("/model", "Switch models or edit model settings", "", &[], ""),
    cmd(
        "/notifications",
        "Review notifications and configure warning settings",
        "",
        &[],
        "warnings alerts suppress startup yolo",
    ),
    cmd(
        "/offload",
        "Offload older messages or choose the summarization model",
        "[model [<spec>|clear]]",
        &["/compact"],
        "compact summary summarize model",
    ),
    cmd("/remember", "Save useful context to memory or skills", "[context]", &[], ""),
    cmd("/reload", "Reload environment and config", "", &[], "refresh plugin plugins marketplace"),
    cmd("/skill-creator", "Create or refine agent skills", "[task]", &[], ""),
    cmd("/rename", "Name this thread or generate a suggested name", "[name]", &[], "title name"),
    cmd(
        "/threads",
        "Browse and resume past threads",
        "[-r [ID]]",
        &["/resume"],
        "continue history sessions resume back previous",
    ),
    cmd("/trace", "Open this thread in LangSmith", "", &[], ""),
    cmd("/tokens", "Show token usage", "", &[], "cost"),
    SlashCommand {
        name: "/extensions",
        description: "List loaded Python extensions and their provenance",
        argument_hint: "",
        aliases: &[],
        hidden_keywords: "",
        experimental: true,
    },
    cmd(
        "/tools",
        "List the tools available to the agent",
        "",
        &[],
        "mcp functions capabilities builtin built-in",
    ),
    cmd(
        "/rubric",
        "Set explicit acceptance criteria for rubric grading",
        "[set|next|file|show|clear|model|max-iterations]",
        &["/criteria"],
        "criteria acceptance grader grading evaluation iterations",
    ),
    cmd("/restart", "Restart the agent server", "", &[], "respawn server reconnect connect"),
    cmd("/theme", "Change color theme", "", &[], "dark light color appearance"),
    cmd("/scrollbar", "Show or hide the chat scrollbar", "", &[], "scroll scroller bar vertical"),
    cmd(
        "/timestamps",
        "Show or hide message timestamps",
        "",
        &[],
        "time footer footers date dates",
    ),
    cmd(
        "/line-numbers",
        "Show or hide line numbers in file diffs",
        "",
        &[],
        "diff gutter numbers lines",
    ),
    cmd(
        "/update",
        "Check for and install updates",
        "[--deps] [--prerelease]",
        &[],
        "upgrade dependencies deps refresh",
    ),
    cmd(
        "/install",
        "Install an optional integration",
        "<extra> [--force]",
        &[],
        "extra extras add provider sandbox dependency",
    ),
    cmd(
        "/uninstall",
        "Remove an installed optional extra",
        "<extra>",
        &[],
        "extra extras remove delete provider sandbox dependency",
    ),
    cmd("/auto-update", "Turn automatic updates on or off", "", &[], ""),
    cmd("/changelog", "Open the changelog in a browser", "", &[], ""),
    cmd("/version", "Show version information", "", &["/about"], ""),
    cmd("/feedback", "Send feedback or report an issue", "", &[], ""),
    cmd("/docs", "Open the docs", "", &[], ""),
    cmd("/help", "Show help and available commands", "", &[], ""),
    cmd("/quit", "Exit app", "", &["/q"], "close leave"),
];

/// Python's `DOCS_URL`.
pub const DOCS_URL: &str = "https://docs.langchain.com/oss/python/deepagents/code";

/// Python's `get_slash_commands`.
pub fn slash_commands(experimental: bool) -> Vec<&'static SlashCommand> {
    COMMANDS.iter().filter(|c| experimental || !c.experimental).collect()
}

/// The command a name or alias stands for.
pub fn canonical(name: &str) -> Option<&'static SlashCommand> {
    let lower = name.to_lowercase();
    COMMANDS.iter().find(|c| c.name == lower || c.aliases.contains(&lower.as_str()))
}

/// Python's `editor_display_name` of `$VISUAL`/`$EDITOR`.
pub fn editor_display_name(editor: Option<&str>) -> Option<String> {
    let first = editor?.split_whitespace().next()?;
    let file = first.rsplit(['/', '\\']).next().unwrap_or(first);
    let name = match file.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem,
        _ => file,
    };
    let allowed = |c: char| c.is_ascii_alphanumeric() || "._+-".contains(c);
    if name.is_empty()
        || name.chars().count() > 20
        || !name.chars().any(|c| c.is_ascii_alphanumeric())
        || !name.chars().all(allowed)
    {
        return None;
    }
    Some(name.to_owned())
}

/// The `/help` body (shown dim italic, followed by [`DOCS_URL`]).
pub fn help_body(experimental: bool, newline_shortcut: &str, editor: Option<&str>) -> String {
    let names = slash_commands(experimental)
        .iter()
        .map(|c| format!("{} {}", c.name, c.argument_hint).trim_end().to_owned())
        .collect::<Vec<_>>()
        .join(", ");
    let editor_help = match editor_display_name(editor) {
        Some(name) => format!("Open prompt in {name}"),
        None => "Open prompt in external editor".to_owned(),
    };
    format!(
        "Commands: {names}, /skill:<name>\n\n\
         Interactive Features:\n  \
         Enter           Submit your message\n  \
         {newline_shortcut:<15} Insert newline\n  \
         Ctrl+G          {editor_help}\n  \
         Ctrl+R          Search and reuse submitted prompts\n                  \
         (press again for the full-screen view)\n  \
         Ctrl+N          Review pending notifications\n  \
         Ctrl+T          Toggle the subagent panel\n  \
         Ctrl+\\          Toggle the debug console\n  \
         Shift+Tab       Toggle auto-approve mode\n  \
         @filename       Auto-complete files and inject content\n  \
         @@query         Search recent conversations by title or ID\n  \
         /command        Slash commands (/help, /clear, /quit)\n  \
         !command        Run shell commands directly\n  \
         !!command       Run shell commands without adding command/output to model context\n\n\
         Docs: "
    )
}

/// Python's `SlashCommandController._score_command`.
pub fn score_command(search: &str, cmd: &str, desc: &str, keywords: &str) -> f64 {
    if search.is_empty() {
        return 0.0;
    }
    let name = cmd.trim_start_matches('/').to_lowercase();
    let lower_desc = desc.to_lowercase();
    if name.starts_with(search) {
        return 200.0;
    }
    if name.contains(search) {
        return 150.0;
    }
    let long_enough = search.chars().count() >= 2;
    if !keywords.is_empty() && long_enough {
        for kw in keywords.to_lowercase().split_whitespace() {
            if kw.starts_with(search) || kw.contains(search) {
                return 120.0;
            }
        }
    }
    if long_enough && let Some(idx) = lower_desc.find(search) {
        if idx == 0 || lower_desc[..idx].ends_with(' ') {
            return 110.0;
        }
        return 90.0;
    }
    let best = (string_ratio(search, &name) * 60.0).max(string_ratio(search, &lower_desc) * 30.0);
    if best >= 25.0 { best } else { 0.0 }
}

/// Python's `MAX_SUGGESTIONS`.
pub const MAX_SUGGESTIONS: usize = 10;

/// Suggestions for the text before the cursor, Python's
/// `SlashCommandController.on_text_changed`; `None` closes the popup.
pub fn suggestions(before_cursor: &str, experimental: bool) -> Option<Vec<&'static SlashCommand>> {
    let search = before_cursor.strip_prefix('/')?.to_lowercase();
    if search.contains(' ') {
        return None;
    }
    let commands = slash_commands(experimental);
    let selected: Vec<&SlashCommand> = if search.is_empty() {
        commands.into_iter().take(MAX_SUGGESTIONS).collect()
    } else {
        let mut scored: Vec<(f64, &SlashCommand)> = commands
            .into_iter()
            .filter_map(|entry| {
                let score = std::iter::once(entry.name)
                    .chain(entry.aliases.iter().copied())
                    .map(|name| {
                        score_command(&search, name, entry.description, entry.hidden_keywords)
                    })
                    .fold(0.0, f64::max);
                (score > 0.0).then_some((score, entry))
            })
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        scored.into_iter().take(MAX_SUGGESTIONS).map(|(_, e)| e).collect()
    };
    (!selected.is_empty()).then_some(selected)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn prefix_ranks_first() {
        let found = suggestions("/cl", false).unwrap();
        assert_eq!(found[0].name, "/clear");
        assert!(suggestions("/clear x", false).is_none());
        assert_eq!(suggestions("/", false).unwrap().len(), MAX_SUGGESTIONS);
    }

    #[test]
    fn aliases_resolve() {
        assert_eq!(canonical("/q").unwrap().name, "/quit");
        assert_eq!(canonical("/resume").unwrap().name, "/threads");
        assert!(canonical("/nope").is_none());
    }

    #[test]
    fn editor_names() {
        assert_eq!(editor_display_name(Some("/usr/bin/vim -f")).as_deref(), Some("vim"));
        assert_eq!(editor_display_name(Some("C:\\x\\code.exe --wait")).as_deref(), Some("code"));
        assert_eq!(editor_display_name(None), None);
    }
}
