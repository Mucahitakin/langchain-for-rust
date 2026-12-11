//! Settings of the harness and of model construction for particular models,
//! Python's `deepagents.profiles`.
//!
//! Profiles tailor Deep Agents to a provider or a model spec in two
//! independent phases:
//!
//! - [`ProviderProfile`]s shape how [`resolve_model`] builds a chat model from
//!   a `provider:model` string: the arguments given to
//!   [`init_chat_model`](langchain::chat_models::init_chat_model), checks run
//!   before, and arguments derived from the environment.
//! - [`HarnessProfile`]s (and their file-friendly form,
//!   [`HarnessProfileConfig`]) shape how
//!   [`create_deep_agent`](crate::create_deep_agent) assembles the agent once
//!   the model exists: prompt assembly, tool visibility, middleware, and the
//!   default subagent.
//!
//! Both live in registries keyed by `provider` or `provider:model`, where only
//! the first colon separates the provider from the model identifier.
//! Registering under a key that already has a profile merges the new one on
//! top. The built-in profiles of Python's `_builtin_profiles` are registered
//! the first time a registry is used; Python's third-party plugins found
//! through `importlib.metadata` entry points have no counterpart, as Rust has
//! no such discovery: register them with the `register_*` functions.

mod builtin;
mod excluded;
mod harness;
mod keys;
mod models;
mod nemotron;
mod provider;
mod registry;
mod tools;

pub use builtin::{
    CODEX_MODEL_SPECS, NEMOTRON_ULTRA_MODEL_SPECS, NVIDIA_APP_ORIGIN, NVIDIA_BILLING_ORIGIN_HEADER,
    OPENROUTER_ALLOW_AZURE_ENV, OPENROUTER_APP_TITLE, OPENROUTER_APP_URL, OPENROUTER_MIN_VERSION,
    check_openrouter_version, nvidia_attribution_kwargs, openrouter_attribution_kwargs,
};
pub use excluded::{
    REQUIRED_MIDDLEWARE_NAMES, apply_excluded_middleware, validate_excluded_middleware_config,
    verify_excluded_middleware_coverage,
};
pub use harness::{
    ExtraMiddlewareFactory, GeneralPurposeSubAgent, GeneralPurposeSubagentProfile, HarnessProfile,
    HarnessProfileConfig, MIDDLEWARE_NAMES, apply_profile_prompt, merge_profiles,
};
pub use keys::validate_profile_key;
pub use models::{
    get_model_identifier, get_model_provider, is_bedrock_model, is_bedrock_spec,
    model_matches_spec, resolve_model,
};
pub use nemotron::{
    ChatNvidiaMessageCompatibility, EntityResolutionGuard, FinalAnswerGuard, FollowupDiscipline,
    ModelRateLimitRetry, NemotronPolicyNudge, NemotronProgressBudget, NemotronReasoningTagCleanup,
    NemotronTextToolCallParser, NemotronToolCallShim, ReadFileContinuationNotice,
};
pub use provider::{
    InitKwargsFactory, PreInit, ProviderProfile, apply_provider_profile, get_provider_profile,
    merge_provider_profiles, register_provider_profile,
};
pub use registry::{
    get_harness_profile, harness_profile_for, harness_profile_for_model, register_harness_profile,
    register_harness_profile_config,
};
pub(crate) use tools::ExcludedTools;
pub use tools::{apply_tool_description_overrides, with_tool_descriptions};
