//! Letting the provider search the tools.

use std::collections::BTreeSet;

use async_trait::async_trait;
use langchain_core::{AiMessage, Error, Result};
use serde_json::{Value, json};

use super::{Middleware, ModelRequest, NextModel, provider};

/// Which search tool Anthropic models get.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum AnthropicToolSearch {
    /// Natural language search (`tool_search_tool_bm25`).
    #[default]
    Bm25,
    /// The model writes regular expressions (`tool_search_tool_regex`).
    Regex,
}

impl AnthropicToolSearch {
    fn tool(self) -> Value {
        match self {
            Self::Bm25 => {
                json!({"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"})
            }
            Self::Regex => {
                json!({"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"})
            }
        }
    }
}

/// Defers tools behind the provider's server-side tool search, so the model
/// does not get every tool schema up front and finds the ones it needs.
///
/// All tools are still sent; the searchable ones are marked `defer_loading`
/// and a search tool is added, through
/// [`ChatRequest::provider_options`](langchain_core::ChatRequest::provider_options).
/// Works with the `anthropic` provider (Claude Sonnet 4, Opus 4, Haiku 4.5 or
/// later) and the `openai` provider (models with tool search); any other
/// provider fails the call, as does a searchable name that is not a tool of
/// the request. A model of a supported provider that lacks tool search gets the
/// provider's own error. With no searchable tool in a request, it is sent
/// unchanged.
#[derive(Debug, Clone, Default)]
pub struct ProviderToolSearch {
    searchable: BTreeSet<String>,
    anthropic: AnthropicToolSearch,
}

impl ProviderToolSearch {
    /// Creates the middleware for the named tools.
    pub fn new(searchable: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self { searchable: searchable.into_iter().map(Into::into).collect(), ..Self::default() }
    }

    /// Chooses the search tool for Anthropic models; BM25 by default.
    #[must_use]
    pub fn with_anthropic_search(mut self, search: AnthropicToolSearch) -> Self {
        self.anthropic = search;
        self
    }
}

#[async_trait]
impl Middleware for ProviderToolSearch {
    fn name(&self) -> String {
        "ProviderToolSearchMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        let unknown: Vec<&str> = self
            .searchable
            .iter()
            .filter(|name| !request.chat.tools.iter().any(|tool| &tool.name == *name))
            .map(String::as_str)
            .collect();
        if !unknown.is_empty() {
            return Err(Error::Config(format!(
                "tool search names tools the model does not have: {}",
                unknown.join(", ")
            )));
        }
        let provider = request.model.provider().to_owned();
        let search = match provider.as_str() {
            "anthropic" => self.anthropic.tool(),
            "openai" => json!({"type": "tool_search"}),
            other => {
                return Err(Error::Config(format!(
                    "tool search needs a provider with server-side tool search, but got {other}"
                )));
            }
        };
        if self.searchable.is_empty() {
            return next.run(request).await;
        }
        let deferred = self.searchable.iter().map(|name| Value::String(name.clone()));
        provider::update(&mut request.chat, &provider, |options| {
            provider::push_all(options, "defer_loading", deferred);
            provider::push_all(options, "server_tools", [search]);
        });
        next.run(request).await
    }
}
