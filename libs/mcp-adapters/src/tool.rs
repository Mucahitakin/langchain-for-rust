//! Tools of a server as agent tools.

use std::collections::BTreeSet;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result};
use serde_json::Value;

use crate::McpSession;
use crate::convert::{definition, sanitize_name};

/// Separator between the server name and the tool name, as in `server__tool`.
pub const PREFIX_SEPARATOR: &str = "__";

/// A tool of an MCP server. Calls go to the server over the session it was
/// loaded from, bounded by the session's limits.
///
/// It is a plain [`Tool`]; agents take it through `PlainTool`.
#[derive(Debug, Clone)]
pub struct McpTool {
    definition: ToolDefinition,
    remote_name: String,
    session: McpSession,
}

impl McpTool {
    /// The tool's name on the server, which may differ from the name the
    /// model sees.
    pub fn remote_name(&self) -> &str {
        &self.remote_name
    }

    /// The session calls go through.
    pub fn session(&self) -> &McpSession {
        &self.session
    }
}

#[async_trait]
impl Tool for McpTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        self.session.call_tool(&self.remote_name, args).await
    }
}

/// Loads the tools of a server.
///
/// Names are made safe for model providers (characters other than ASCII
/// letters, digits, `_` and `-` become `_`) and, with a `prefix`, become
/// `prefix__name`. Names longer than 64 characters, names that collide after
/// this, and oversized schemas are errors; descriptions are shortened to
/// [`McpLimits::max_description_bytes`](crate::McpLimits::max_description_bytes).
pub async fn load_mcp_tools(session: &McpSession, prefix: Option<&str>) -> Result<Vec<McpTool>> {
    load(session, prefix).await
}

pub(crate) async fn load(session: &McpSession, prefix: Option<&str>) -> Result<Vec<McpTool>> {
    let limits = *session.limits();
    let mut seen = BTreeSet::new();
    let mut tools = Vec::new();
    for remote in session.list_tools().await? {
        let local = sanitize_name(&remote.name);
        let name = match prefix {
            Some(prefix) => format!("{prefix}{PREFIX_SEPARATOR}{local}"),
            None => local,
        };
        if !seen.insert(name.clone()) {
            return Err(Error::InvalidInput(format!(
                "MCP server `{}` offers more than one tool named `{name}`",
                session.name()
            )));
        }
        tools.push(McpTool {
            definition: definition(name, &remote, &limits)?,
            remote_name: remote.name.into_owned(),
            session: session.clone(),
        });
    }
    Ok(tools)
}
