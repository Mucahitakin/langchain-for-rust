//! Parts of a deep agent, usable in other agents too.

mod agent_protocol;
mod async_subagents;
mod blobs;
mod compact;
mod completion;
#[cfg(feature = "dynamic-subagents")]
mod dynamic;
mod ffmpeg;
mod files;
mod filesystem;
#[cfg(feature = "fireworks")]
mod fireworks_caching;
mod memory;
mod offload;
mod overflow_clip;
mod patch;
mod pyyaml;
mod rubric;
mod skill_tools;
mod skills;
pub(crate) mod subagents;
mod summarization;
mod tool_disclosure;
mod unsupported;
mod video;

pub use agent_protocol::{
    AgentProtocol, ApiError, ApiResult, LangGraphClient, LocalDeployment, RunCreate, ThreadSearch,
    get_client, message_from_python, message_to_python, set_deployment,
};
pub use async_subagents::{
    ASYNC_TASKS_KEY, AsyncSubAgent, AsyncSubAgents, AsyncTask, ParentNotifier, TaskEvent,
};
pub use compact::{SummarizationTool, create_summarization_tool_middleware};
pub use completion::{Completion, CompletionCallback};
#[cfg(feature = "dynamic-subagents")]
pub use dynamic::DynamicSubAgents;
pub use ffmpeg::FfmpegDecoder;
pub use filesystem::{
    DELETE_TOOL_DESCRIPTION, EDIT_FILE_TOOL_DESCRIPTION, EXECUTE_TOOL_DESCRIPTION, FileTools,
    Filesystem, GLOB_TOOL_DESCRIPTION, LIST_FILES_TOOL_DESCRIPTION, WRITE_FILE_TOOL_DESCRIPTION,
    grep_tool_description, grep_tool_description_without_execute, read_file_tool_description,
    read_file_video_tool_description,
};
#[cfg(feature = "fireworks")]
pub use fireworks_caching::FireworksPromptCaching;
pub use memory::{MEMORY_CONTENTS_KEY, MEMORY_SYSTEM_PROMPT, Memory, strip_html_comments};
pub use offload::Offload;
pub use patch::{PatchToolCalls, patch_tool_calls};
pub use rubric::{
    CriterionResult, RUBRIC_GRADER_MESSAGE_SOURCE, RubricEvaluation, RubricInput, RubricMiddleware,
    RubricResult, RubricState, RubricStatus,
};
pub use skill_tools::{
    INCLUDE_TOOLS_KEY, SKILL_TOOLS_DISCLOSED_KEY, SkillToolResolver, disclosed_skill_tool_names,
};
pub use skills::{
    MAX_SKILL_COMPATIBILITY_LENGTH, MAX_SKILL_DESCRIPTION_LENGTH, MAX_SKILL_FILE_SIZE,
    MAX_SKILL_LOAD_WARNING_LENGTH, MAX_SKILL_NAME_LENGTH, MAX_SKILLS_LOAD_WARNINGS,
    PINNED_SKILLS_KEY, SKILLS_LOAD_ERRORS_KEY, SKILLS_SYSTEM_PROMPT, Skill, SkillSource, Skills,
    SkillsFormatter, parse_skill_metadata, validate_skill_name,
};
pub use subagents::{FORKED_CONTEXT_KEY, SubAgent, SubAgents};
pub use summarization::{
    ContextSize, DEFAULT_SUMMARY_PROMPT, ForcedCompaction, SUMMARIZATION_EVENT_KEY,
    SUMMARIZATION_SESSION_ID_KEY, Summarization, SummarizationDefaults, SummarizationEvent,
    SummarizeFn, SummaryTokenCounter, TriggerClause, summarization_defaults,
};
pub use unsupported::{UnsupportedContent, replace_unsupported};
pub use video::{
    MAX_VIDEO_DECODE_SECONDS, MAX_VIDEO_EMITTED_BYTES, MAX_VIDEO_FRAME_SIDE,
    MAX_VIDEO_OUTPUT_HEIGHT, MAX_VIDEO_OUTPUT_WIDTH, MAX_VIDEO_SAMPLED_FRAMES, VideoDecoder,
    VideoFrame, VideoWindow,
};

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
