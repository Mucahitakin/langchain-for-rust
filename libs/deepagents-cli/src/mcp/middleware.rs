//! Agent middleware for MCP tools: Python's `mcp_tool_middleware`
//! (`mcp_middleware.py`) and `MCPProviderToolSearchMiddleware`
//! (`provider_tool_search.py`).

use std::collections::BTreeSet;
use std::sync::Mutex;
use std::time::Duration;

use async_trait::async_trait;
use langchain::agents::ToolOutput;
use langchain::agents::middleware::{
    Hooks, Middleware, ModelRequest, NextModel, NextTool, ProviderToolSearch, ToolRequest,
};
use langchain_core::{AiMessage, Result};
use serde_json::Value;

use super::config::py_g;
use super::tools::{MCP_MARKER, MCP_SERVER, McpAgentTool};
use crate::paths::py_repr;

/// Python's `mcp_tool_middleware(timeout_seconds)`: bounds every MCP tool
/// call and answers a timeout or a dead login with an error message.
#[derive(Debug, Clone)]
pub struct McpToolMiddleware {
    timeout_seconds: f64,
}

impl McpToolMiddleware {
    /// The middleware with this call deadline (Python's
    /// `resolve_mcp_tool_timeout()`, default 120 seconds).
    pub fn new(timeout_seconds: f64) -> Self {
        Self { timeout_seconds }
    }
}

#[async_trait]
impl Middleware for McpToolMiddleware {
    fn name(&self) -> String {
        "MCPToolMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_wrap_tool_call()
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        let Some(tool) = request.tool.clone() else { return next.run(request).await };
        let metadata = tool.metadata().cloned().unwrap_or_default();
        if !metadata.get(MCP_MARKER).is_some_and(|v| v == &Value::Bool(true)) {
            return next.run(request).await;
        }
        let server = metadata.get(MCP_SERVER).and_then(Value::as_str).unwrap_or("?").to_owned();
        let tool_name = request.call.name.clone();
        let deadline = Duration::from_secs_f64(self.timeout_seconds);
        match tokio::time::timeout(deadline, next.run(request)).await {
            Ok(Err(error)) => {
                let text = error.to_string();
                if text.contains("needs re-authentication. Run `/mcp login") {
                    tracing::warn!("MCP server {server:?} needs re-authentication: {text}");
                    let start = text.find("MCP server ").unwrap_or(0);
                    return Ok(ToolOutput::error(text[start..].to_owned()));
                }
                Err(error)
            }
            Ok(ok) => ok,
            Err(_) => {
                tracing::warn!(
                    "MCP tool call timed out: server={server:?} tool={tool_name:?} timeout={} \
                     seconds",
                    self.timeout_seconds
                );
                Ok(ToolOutput::error(format!(
                    "MCP tool call to server {}, tool {}, timed out after {} seconds. The \
                     operation may still be running server-side; retrying may duplicate work.",
                    py_repr(&server),
                    py_repr(&tool_name),
                    py_g(self.timeout_seconds)
                )))
            }
        }
    }
}

/// Python's `_supported_provider`, by provider and model name (the Rust
/// models do not expose their endpoint, so direct endpoints are assumed).
pub fn supported_provider(provider: &str, model_name: &str) -> Option<&'static str> {
    match provider {
        "openai" => {
            let name = model_name.strip_prefix("openai/").unwrap_or(model_name);
            [
                "gpt-5.4",
                "gpt-5.5",
                "gpt-6-astra",
                "gpt-6-sol",
                "gpt-6-luna",
                "gpt-6.1-sol",
                "gpt-6.2-astra",
                "gpt-6.2-sol",
            ]
            .contains(&name)
            .then_some("openai")
        }
        "anthropic" => {
            let name = model_name.strip_prefix("anthropic/").unwrap_or(model_name);
            let pattern = regex::Regex::new(
                r"^claude-(?:sonnet-4[.-][56]|opus-4[.-][5-8]|haiku-4[.-]5|(?:sonnet|opus|haiku)-5(?:[.-]5)?|(?:fable|mythos)-5(?:[.-]1)?)(?:-\d{8})?$",
            )
            .ok()?;
            pattern.is_match(name).then_some("anthropic")
        }
        _ => None,
    }
}

/// Python's `MCPProviderToolSearchMiddleware`: defers the MCP tools behind
/// the provider's tool search on models that have it, else leaves them eager
/// (warning once per model).
#[derive(Debug)]
pub struct McpProviderToolSearch {
    tools: BTreeSet<String>,
    warned: Mutex<BTreeSet<(String, String)>>,
}

impl McpProviderToolSearch {
    /// For these MCP tools.
    pub fn new(tools: &[McpAgentTool]) -> Self {
        use langchain_core::tools::Tool as _;
        Self {
            tools: tools.iter().map(|t| t.definition().name.clone()).collect(),
            warned: Mutex::new(BTreeSet::new()),
        }
    }
}

#[async_trait]
impl Middleware for McpProviderToolSearch {
    fn name(&self) -> String {
        "MCPProviderToolSearchMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        let eligible: Vec<String> = request
            .chat
            .tools
            .iter()
            .filter(|t| self.tools.contains(&t.name))
            .map(|t| t.name.clone())
            .collect();
        if eligible.is_empty() {
            return next.run(request).await;
        }
        let provider = request.model.provider().to_owned();
        let model = request.model.model_name().to_owned();
        if supported_provider(&provider, &model).is_none() {
            let key = (provider, model);
            let first = self
                .warned
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(key.clone());
            if first {
                tracing::warn!(
                    "Native MCP tool search is unavailable for {key:?}; using eager tools. Use \
                     supported models with OpenAI Responses or Anthropic Messages on a direct \
                     endpoint or LangSmith gateway."
                );
            }
            return next.run(request).await;
        }
        ProviderToolSearch::new(eligible).wrap_model_call(request, next).await
    }
}

/// Python's `models.provider_tool_search` switch:
/// `DEEPAGENTS_CODE_PROVIDER_TOOL_SEARCH`, then `[models].provider_tool_search`
/// of `config.toml`, default on.
pub fn provider_tool_search_enabled(env: &crate::env::Env, document: &Value) -> bool {
    if let Some(raw) = env.get("DEEPAGENTS_CODE_PROVIDER_TOOL_SEARCH") {
        match raw.trim().to_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => return true,
            "0" | "false" | "no" | "off" | "" => return false,
            _ => {}
        }
    }
    document
        .get("models")
        .and_then(|m| m.get("provider_tool_search"))
        .and_then(Value::as_bool)
        .unwrap_or(true)
}
