//! Code that runs around model and tool calls.

mod anthropic_pause_turn;
mod anthropic_prompt_caching;
mod anthropic_tools;
mod auto_mode;
mod base;
mod content_filter;
mod context_editing;
mod decorators;
mod dynamic_system_prompt;
mod file_search;
mod hitl_schema;
mod human_in_the_loop;
mod model_call_limit;
mod model_fallback;
mod model_refusal;
mod model_router;
#[cfg(feature = "openai")]
mod openai_moderation;
mod pii;
mod pii_redaction;
mod pii_stream;
mod provider;
mod provider_tool_search;
mod redaction;
mod retry;
mod safety_guard;
mod shell;
mod shell_policy;
mod summarization;
mod todo;
mod tokens;
mod tool_call_limit;
mod tool_emulator;
mod tool_error;
mod tool_selection;

pub use anthropic_pause_turn::AnthropicPauseTurn;
pub use anthropic_prompt_caching::{AnthropicPromptCaching, CacheTtl, UnsupportedModel};
pub use anthropic_tools::{
    BASH_TOOL_NAME, BASH_TOOL_TYPE, ClaudeBash, ClaudeFile, FilesystemClaudeMemory,
    FilesystemClaudeTextEditor, MEMORY_FILES_KEY, MEMORY_ROOT, MEMORY_SYSTEM_PROMPT,
    MEMORY_TOOL_NAME, MEMORY_TOOL_TYPE, StateClaudeMemory, StateClaudeTextEditor, StateFileSearch,
    TEXT_EDITOR_FILES_KEY, TEXT_EDITOR_TOOL_NAME, TEXT_EDITOR_TOOL_TYPE,
};
pub use auto_mode::{AUTO_MODE_INSTRUCTIONS, AutoMode, AutoModeFailure};
pub use base::{
    AsAny, ExtendedModelResponse, Hook, HookKind, Hooks, Jump, Middleware, ModelRequest,
    ModelResponse, NextModel, NextTool, StructuredResponse, ToolRequest, append_to_system_message,
    system_content_blocks,
};
pub(crate) use base::{Executed, Invalid};
pub use content_filter::ContentFilter;
pub use context_editing::{
    ClearToolUsesEdit, ContextEditing, DEFAULT_TOOL_PLACEHOLDER, TokenCountMethod,
};
pub use decorators::{
    FnMiddleware, IntoSystemMessage, after_agent, after_model, before_agent, before_model,
    dynamic_prompt, wrap_model_call, wrap_tool_call,
};
pub use dynamic_system_prompt::DynamicSystemPrompt;
pub use file_search::FileSearch;
pub use human_in_the_loop::{
    DEFAULT_DESCRIPTION_PREFIX, DEFAULT_EDIT_NOTICE, Description, DescriptionFn,
    EDITED_TOOL_CALLS_KEY, HumanInTheLoop, InterruptOn, InterruptOnConfig, WhenFn,
};
pub use model_call_limit::{ModelCallLimit, RUN_MODEL_CALL_COUNT_KEY, THREAD_MODEL_CALL_COUNT_KEY};
pub use model_fallback::{FallbackModel, FallbackOn, ModelFallback};
pub use model_refusal::ModelRefusal;
pub use model_router::{MODEL_ROUTE_KEY, ModelRouter};
#[cfg(feature = "openai")]
pub use openai_moderation::{ModerationExit, OpenAiModeration};
pub use pii::{Pii, PiiKind, PiiStrategy};
pub use pii_redaction::PiiRedaction;
pub use provider_tool_search::{AnthropicToolSearch, ProviderToolSearch};
pub use redaction::{
    PiiDetectionError, PiiDetector, PiiMatch, RedactionRule, RedactionStrategy, apply_strategy,
    detect_credit_card, detect_email, detect_ip, detect_mac_address, detect_url,
};
pub use retry::{ModelRetry, OnFailure, RetryOn, ToolRetry};
pub use safety_guard::SafetyGuard;
pub use shell::Shell;
pub use shell_policy::{
    CodexPlatform, CodexSandboxExecutionPolicy, DockerExecutionPolicy, ExecutionPolicy,
    HostExecutionPolicy,
};
pub use summarization::{
    Archive, ContextSize, DEFAULT_SUMMARY_PROMPT, Summarization, TokenCounter, TriggerClause,
    transcript,
};
pub use todo::{Todo, TodoList, TodoStatus};
pub use tokens::{estimate_text_tokens, estimate_tokens};
pub use tool_call_limit::{ExitBehavior, RUN_COUNT_KEY, THREAD_COUNT_KEY, ToolCallLimit};
pub use tool_emulator::ToolEmulator;
pub use tool_error::ToolError;
pub use tool_selection::{
    DEFAULT_TOOL_SELECTION_PROMPT, LlmToolSelector, OnParsingFailure, PickTools,
};
