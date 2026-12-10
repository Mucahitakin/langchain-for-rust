//! Settings of the harness for particular models.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, LazyLock, PoisonError, RwLock};

use async_trait::async_trait;
use langchain::agents::ToolOutput;
use langchain::agents::middleware::{Middleware, ModelRequest, NextModel, NextTool, ToolRequest};
use langchain::{AiMessage, ChatModel, Error, Result};

/// Built-in middleware that a profile can leave out, by name.
pub const MIDDLEWARE_NAMES: [&str; 11] = [
    "filesystem",
    "subagents",
    "summarization",
    "patch_tool_calls",
    "offload",
    "memory",
    "skills",
    "todo_list",
    "anthropic_prompt_caching",
    "unsupported_content",
    "model_refusal",
];

/// Settings of the built-in `general-purpose` subagent. Unset fields keep the
/// default.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GeneralPurposeSubAgent {
    /// Whether it exists.
    pub enabled: Option<bool>,
    /// What the main agent is told about it.
    pub description: Option<String>,
    /// Its instructions.
    pub system_prompt: Option<String>,
}

/// Changes to the harness for a model or a provider, applied by
/// [`create_deep_agent`](crate::create_deep_agent) to every agent whose model
/// matches. Register one with [`register_harness_profile`].
#[derive(Clone, Default)]
pub struct HarnessProfile {
    /// Comes after your own instructions in the main agent and replaces the
    /// prompt of subagents, like Python's `base_system_prompt`.
    pub base_system_prompt: Option<String>,
    /// Comes after the base prompt of every agent, after a blank line.
    pub system_prompt_suffix: Option<String>,
    /// Tools the model is not offered, whoever adds them.
    pub excluded_tools: BTreeSet<String>,
    /// Built-in middleware left out; see [`MIDDLEWARE_NAMES`]. `filesystem`
    /// cannot be left out; exclude its tools instead.
    pub excluded_middleware: BTreeSet<String>,
    /// Settings of the `general-purpose` subagent.
    pub general_purpose_subagent: GeneralPurposeSubAgent,
    /// Middleware added after your own.
    pub extra_middleware: Vec<Arc<dyn Middleware>>,
}

impl HarnessProfile {
    /// Puts `other` over this one: its prompts and subagent settings win where
    /// set, exclusions are joined, and middleware is added.
    pub fn merge(&mut self, other: HarnessProfile) {
        if other.base_system_prompt.is_some() {
            self.base_system_prompt = other.base_system_prompt;
        }
        if other.system_prompt_suffix.is_some() {
            self.system_prompt_suffix = other.system_prompt_suffix;
        }
        self.excluded_tools.extend(other.excluded_tools);
        self.excluded_middleware.extend(other.excluded_middleware);
        let (mine, theirs) = (&mut self.general_purpose_subagent, other.general_purpose_subagent);
        mine.enabled = theirs.enabled.or(mine.enabled);
        mine.description = theirs.description.or(mine.description.take());
        mine.system_prompt = theirs.system_prompt.or(mine.system_prompt.take());
        self.extra_middleware.extend(other.extra_middleware);
    }

    /// Fails for unknown middleware names and for `filesystem`.
    pub fn check(&self) -> Result<()> {
        for name in &self.excluded_middleware {
            match normalize(name).as_str() {
                "filesystem" => {
                    return Err(Error::Config(
                        "the filesystem middleware cannot be excluded; exclude its tools instead"
                            .into(),
                    ));
                }
                known if MIDDLEWARE_NAMES.contains(&known) => {}
                _ => {
                    return Err(Error::Config(format!(
                        "unknown middleware `{name}`; known: {}",
                        MIDDLEWARE_NAMES.join(", ")
                    )));
                }
            }
        }
        Ok(())
    }

    /// Python's `_apply_profile_prompt`: `base_system_prompt` replaces
    /// `base`, and `system_prompt_suffix` follows after a blank line.
    pub(crate) fn apply_prompt(&self, base: &str) -> String {
        let prompt = self.base_system_prompt.as_deref().unwrap_or(base);
        match &self.system_prompt_suffix {
            Some(suffix) if prompt.is_empty() => suffix.clone(),
            Some(suffix) => format!("{prompt}\n\n{suffix}"),
            None => prompt.to_owned(),
        }
    }

    /// Whether a built-in middleware is left out.
    pub(crate) fn excludes(&self, name: &str) -> bool {
        self.excluded_middleware.iter().any(|excluded| normalize(excluded) == name)
    }
}

/// `SubAgentMiddleware`, `sub_agents`, and `subagents` name the same thing.
fn normalize(name: &str) -> String {
    let lower = name.to_ascii_lowercase().replace(['_', '-'], "");
    let lower = lower.strip_suffix("middleware").unwrap_or(&lower);
    let found = MIDDLEWARE_NAMES.iter().find(|known| known.replace('_', "") == lower);
    match (found, lower) {
        (Some(known), _) => (*known).to_owned(),
        (None, "subagent") => "subagents".to_owned(),
        (None, "todo" | "todos") => "todo_list".to_owned(),
        (None, other) => other.to_owned(),
    }
}

type Profiles = HashMap<String, HarnessProfile>;

static PROFILES: LazyLock<RwLock<Profiles>> = LazyLock::new(RwLock::default);

/// Registers a profile for a provider, such as `openai`, or for one model,
/// such as `openai:gpt-5`. Registering a key again merges the new profile
/// over the old one. Register before building agents.
pub fn register_harness_profile(key: impl Into<String>, profile: HarnessProfile) {
    let mut profiles = PROFILES.write().unwrap_or_else(PoisonError::into_inner);
    profiles.entry(key.into()).or_default().merge(profile);
}

/// The profile for a model: that of its provider, with that of the model
/// over it.
pub fn harness_profile_for(model: &dyn ChatModel) -> HarnessProfile {
    let profiles = PROFILES.read().unwrap_or_else(PoisonError::into_inner);
    let mut profile = HarnessProfile::default();
    let provider = model.provider();
    if let Some(found) = profiles.get(provider) {
        profile.merge(found.clone());
    }
    if let Some(found) = profiles.get(&format!("{provider}:{}", model.model_name())) {
        profile.merge(found.clone());
    }
    profile
}

/// Hides tools from the model and refuses calls of them.
pub(crate) struct ExcludedTools(pub(crate) BTreeSet<String>);

#[async_trait]
impl Middleware for ExcludedTools {
    fn hooks(&self) -> langchain::agents::middleware::Hooks {
        langchain::agents::middleware::Hooks::NONE.with_wrap_tool_call()
    }

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        request.chat.tools.retain(|tool| !self.0.contains(&tool.name));
        next.run(request).await
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        if self.0.contains(&request.call.name) {
            return Ok(ToolOutput::error(format!(
                "the tool `{}` is not available",
                request.call.name
            )));
        }
        next.run(request).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_forgiving() {
        assert_eq!(normalize("SubAgentMiddleware"), "subagents");
        assert_eq!(normalize("PatchToolCallsMiddleware"), "patch_tool_calls");
        assert_eq!(normalize("filesystem"), "filesystem");
    }
}
