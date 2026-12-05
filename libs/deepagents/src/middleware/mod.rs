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
mod patch;
mod rubric;
mod skills;
mod subagents;
mod unsupported;

pub use async_subagents::{AsyncStatus, AsyncSubAgents, AsyncTaskInfo, TaskEvent};
pub use completion::{Completion, CompletionCallback};
#[cfg(feature = "dynamic-subagents")]
pub use dynamic::DynamicSubAgents;
pub use filesystem::{FileTools, Filesystem};
pub use memory::Memory;
pub use offload::Offload;
pub use patch::{PatchToolCalls, patch_tool_calls};
pub use rubric::{
    CriterionResult, RUBRIC_FEEDBACK_MARKER, RubricEvaluation, RubricInput, RubricMiddleware,
    RubricResult, RubricState, RubricStatus,
};
pub use skills::{Skill, Skills};
pub use subagents::{SubAgent, SubAgents};
pub use unsupported::{UnsupportedContent, replace_unsupported};

pub(crate) const FILE_TOOLS: [&str; 7] =
    ["ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep"];
