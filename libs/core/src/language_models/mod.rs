//! Chat and text model interfaces and adapters that make a model a runnable.

mod chat;
mod fake;
mod llms;
mod request;
mod runnable;

pub use chat::{ChatModel, ChunkStream, collect_stream};
pub use fake::{FakeListLlm, FakeStreamingListLlm};
pub use llms::{BaseLlm, Generation, GenerationStream, Llm, LlmResult, LlmRunnable};
pub use request::{ChatRequest, ToolChoice};
pub use runnable::{ModelRunnable, ModelText, StructuredModel};
