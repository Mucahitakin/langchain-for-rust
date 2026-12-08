//! Code that runs around model and tool calls.

mod anthropic_pause_turn;
mod anthropic_prompt_caching;
mod anthropic_tools;
mod auto_mode;
mod base;
mod content_filter;
mod context_editing;
mod dynamic_system_prompt;
mod file_search;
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
pub use base::{Hook, Hooks, Jump, Middleware, ModelRequest, NextModel, NextTool, ToolRequest};
pub use content_filter::ContentFilter;
pub use context_editing::ContextEditing;
pub use dynamic_system_prompt::DynamicSystemPrompt;
pub use file_search::FileSearch;
pub use model_call_limit::ModelCallLimit;
pub use model_fallback::ModelFallback;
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
pub use retry::{ModelRetry, ToolRetry};
pub use safety_guard::SafetyGuard;
pub use shell::Shell;
pub use shell_policy::{
    CodexPlatform, CodexSandboxExecutionPolicy, DockerExecutionPolicy, ExecutionPolicy,
    HostExecutionPolicy,
};
pub use summarization::{Archive, Summarization, transcript};
pub use todo::{Todo, TodoList, TodoStatus};
pub use tokens::{estimate_text_tokens, estimate_tokens};
pub use tool_call_limit::ToolCallLimit;
pub use tool_emulator::ToolEmulator;
pub use tool_error::{ToolError, ToolErrorAction, ToolFailure};
pub use tool_selection::LlmToolSelector;
