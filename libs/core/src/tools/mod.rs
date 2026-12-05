//! Tools a model can call.
//!
//! Arguments come from the model and must be treated as untrusted input.

mod base;
mod function;
mod registry;

pub use base::{Tool, ToolDefinition};
pub use function::FnTool;
pub use registry::{ToolLimits, ToolRegistry, visible_error};
