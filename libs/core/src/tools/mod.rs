//! Tools a model can call.
//!
//! Arguments come from the model and must be treated as untrusted input.

mod base;
mod function;
mod registry;
mod runtime;

pub use base::{Tool, ToolDefinition, ToolResponseFormat};
pub use function::FnTool;
pub use registry::{ToolLimits, ToolRegistry, visible_error};
pub use runtime::{StreamWriter, ToolCommand, ToolRuntime};
