//! Parts of a deep agent, usable in other agents too.

mod async_subagents;
mod blobs;
mod completion;
#[cfg(feature = "dynamic-subagents")]
mod dynamic;
mod files;
mod filesystem;
mod memory;
mod offload;
mod overflow_clip;
mod patch;
mod rubric;
mod skills;
pub(crate) mod subagents;
mod summarization;
mod unsupported;

pub use async_subagents::{AsyncStatus, AsyncSubAgents, AsyncTaskInfo, TaskEvent};
pub use completion::{Completion, CompletionCallback};
#[cfg(feature = "dynamic-subagents")]
pub use dynamic::DynamicSubAgents;
pub use filesystem::{FileTools, Filesystem};
pub use memory::{MEMORY_CONTENTS_KEY, MEMORY_SYSTEM_PROMPT, Memory, strip_html_comments};
pub use offload::Offload;
pub use patch::{PatchToolCalls, patch_tool_calls};
pub use rubric::{
    CriterionResult, RUBRIC_FEEDBACK_MARKER, RubricEvaluation, RubricInput, RubricMiddleware,
    RubricResult, RubricState, RubricStatus,
};
pub use skills::{Skill, Skills};
pub use subagents::{FORKED_CONTEXT_KEY, SubAgent, SubAgents};
pub use summarization::{
    ContextSize, DEFAULT_SUMMARY_PROMPT, SUMMARIZATION_EVENT_KEY, SUMMARIZATION_SESSION_ID_KEY,
    Summarization, SummarizationEvent,
};
pub use unsupported::{UnsupportedContent, replace_unsupported};

pub(crate) const FILE_TOOLS: [&str; 7] =
    ["ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep"];

/// LangChain's `add_notification_metadata`: marks a human or tool message as
/// added by the harness, not typed by the user, with
/// `additional_kwargs["lc_source"]` and, when given, `["lc_data"]`. An
/// earlier `lc_data` is removed first. Other messages are returned as they are.
pub(crate) fn add_notification_metadata(
    mut message: langchain::Message,
    source: &str,
    data: Option<serde_json::Value>,
) -> langchain::Message {
    let kwargs = match &mut message {
        langchain::Message::Human { additional_kwargs, .. } => additional_kwargs,
        langchain::Message::Tool(result) => &mut result.additional_kwargs,
        _ => return message,
    };
    kwargs.remove("lc_data");
    kwargs.insert("lc_source".into(), source.into());
    if let Some(data) = data {
        kwargs.insert("lc_data".into(), data);
    }
    message
}

/// The `lc_source` that [`add_notification_metadata`] set, LangChain's
/// `get_notification_metadata(message)["source"]`.
pub(crate) fn notification_source(message: &langchain::Message) -> Option<&str> {
    let kwargs = match message {
        langchain::Message::Human { additional_kwargs, .. } => additional_kwargs,
        langchain::Message::Tool(result) => &result.additional_kwargs,
        langchain::Message::System { additional_kwargs, .. } => additional_kwargs,
        langchain::Message::Ai(reply) => &reply.additional_kwargs,
        langchain::Message::Remove(_) => return None,
    };
    kwargs.get("lc_source")?.as_str()
}
