//! `/tools`: Python's `_handle_tools_command`, `build_catalog_from_server_info`
//! and `_render_tool_catalog`.

use super::{App, Effect, Entry};
use crate::tools_cmd::{
    BUILT_IN_GROUP, ToolCatalog, ToolEntry, ToolGroup, UnavailableServer, split_mcp_server_info,
    unavailable_server_display,
};

/// Python's `escape_markdown` (`_markdown.py`): one line, with the inline
/// markdown characters escaped.
pub fn escape_markdown(text: &str) -> String {
    let normalized = text.replace("\r\n", " ").replace(['\r', '\n'], " ");
    let mut out = String::with_capacity(normalized.len());
    for c in normalized.chars() {
        if "\\&`*_[]<>|~".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Python's `_markdown_table`.
pub fn markdown_table(headers: &[&str], rows: &[(String, String)]) -> String {
    let mut lines = vec![
        format!(
            "| {} |",
            headers.iter().map(|h| escape_markdown(h)).collect::<Vec<_>>().join(" | ")
        ),
        format!("| {} |", headers.iter().map(|_| "---").collect::<Vec<_>>().join(" | ")),
    ];
    lines.extend(
        rows.iter().map(|(a, b)| format!("| {} | {} |", escape_markdown(a), escape_markdown(b))),
    );
    lines.join("\n")
}

/// Python's `build_catalog_from_server_info`.
pub fn build_catalog_from_server_info(
    built_in: Vec<ToolEntry>,
    server_info: &[crate::mcp::tools::McpServerInfo],
) -> ToolCatalog {
    let mut groups =
        vec![ToolGroup { label: BUILT_IN_GROUP.to_owned(), source: "built-in", tools: built_in }];
    let (mcp_groups, unavailable) = split_mcp_server_info(server_info);
    groups.extend(mcp_groups);
    ToolCatalog { groups, unavailable, mcp_error: None }
}

/// Python's `_render_tool_catalog`.
pub fn render_tool_catalog(catalog: &ToolCatalog) -> String {
    let total: usize = catalog.groups.iter().map(|g| g.tools.len()).sum();
    let noun = if total == 1 { "tool" } else { "tools" };
    let mut blocks = vec![format!("**{total} {noun} available**")];
    let mut has_mcp_tools = false;
    for group in &catalog.groups {
        if group.tools.is_empty() {
            continue;
        }
        let count =
            if group.source == "mcp" { format!(" ({})", group.tools.len()) } else { String::new() };
        blocks.push(format!("### {}{count}", escape_markdown(&group.label)));
        if group.source == "mcp" {
            has_mcp_tools = true;
            blocks.push(
                group
                    .tools
                    .iter()
                    .map(|t| format!("- {}", escape_markdown(&t.name)))
                    .collect::<Vec<_>>()
                    .join("\n"),
            );
        } else {
            let rows: Vec<(String, String)> =
                group.tools.iter().map(|t| (t.name.clone(), t.description.clone())).collect();
            blocks.push(markdown_table(&["Tool", "Description"], &rows));
        }
    }
    if has_mcp_tools {
        blocks.push("MCP tool descriptions are available in /mcp.".to_owned());
    }
    if !catalog.unavailable.is_empty() {
        let row = |server: &UnavailableServer| {
            let (label, detail) = unavailable_server_display(server);
            let status = if detail.is_empty() { label } else { format!("{label}: {detail}") };
            (server.name.clone(), status)
        };
        let rows: Vec<(String, String)> = catalog.unavailable.iter().map(row).collect();
        blocks.push("### Unavailable MCP servers".to_owned());
        blocks.push(markdown_table(&["Server", "Status"], &rows));
    }
    if let Some(error) = &catalog.mcp_error {
        blocks.push(escape_markdown(error));
    }
    blocks.join("\n\n")
}

impl App {
    /// `/tools`: the user message, then the built-in tools of the session.
    pub(super) fn tools_command(&mut self, command: &str) -> Vec<Effect> {
        self.mount(Entry::User { text: command.trim().to_owned(), cancelled: false });
        vec![Effect::ListTools]
    }

    /// The built-in tools were enumerated (`Err`: why not).
    pub(super) fn tools_listed(&mut self, built_in: Result<Vec<ToolEntry>, String>) -> Vec<Effect> {
        let (built_in, failed) = match built_in {
            Ok(tools) => (tools, None),
            Err(error) => {
                tracing::error!("Failed to enumerate built-in tools for /tools: {error}");
                (Vec::new(), Some("Could not enumerate built-in tools"))
            }
        };
        let catalog = build_catalog_from_server_info(built_in, &self.config.mcp_servers);
        let has_mcp_info =
            catalog.groups.iter().any(|g| g.source == "mcp") || !catalog.unavailable.is_empty();
        if let Some(reason) = failed {
            if !has_mcp_info {
                self.mount(Entry::App(format!(
                    "{reason}. The agent still has its built-in tools; they just cannot be listed \
                     here."
                )));
                return Vec::new();
            }
            self.mount(Entry::App(format!("{reason}; showing MCP information only.")));
        }
        self.mount(Entry::AppMarkdown(render_tool_catalog(&catalog)));
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalogs_render_like_python() {
        let catalog = ToolCatalog {
            groups: vec![
                ToolGroup {
                    label: BUILT_IN_GROUP.into(),
                    source: "built-in",
                    tools: vec![ToolEntry {
                        name: "ls".into(),
                        description: "List | files".into(),
                    }],
                },
                ToolGroup {
                    label: "git_hub".into(),
                    source: "mcp",
                    tools: vec![ToolEntry { name: "search".into(), description: String::new() }],
                },
            ],
            unavailable: vec![UnavailableServer {
                name: "off".into(),
                status: "disabled".into(),
                detail: String::new(),
            }],
            mcp_error: None,
        };
        assert_eq!(
            render_tool_catalog(&catalog),
            "**2 tools available**\n\n### Built-in\n\n| Tool | Description |\n| --- | --- |\n| ls | \
             List \\| files |\n\n### git\\_hub (1)\n\n- search\n\nMCP tool descriptions are \
             available in /mcp.\n\n### Unavailable MCP servers\n\n| Server | Status |\n| --- | \
             --- |\n| off | disabled by user |"
        );
    }
}
