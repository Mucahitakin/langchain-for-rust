//! Chat model interface and adapters that make a model a runnable.

mod chat;
mod request;
mod runnable;

pub use chat::{ChatModel, ChunkStream, collect_stream};
pub use request::{ChatRequest, ToolChoice};
pub use runnable::{ModelRunnable, ModelText, StructuredModel};
