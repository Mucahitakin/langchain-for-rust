//! Chat and text model interfaces and adapters that make a model a runnable.

mod chat;
mod defaults;
mod fake;
mod fake_chat;
mod llm_string;
mod llms;
mod profile;
mod request;
mod run_id;
mod runnable;
mod structured;
#[cfg(feature = "tiktoken")]
mod tokens;

pub use chat::{ChatModel, ChunkStream, collect_stream};
pub use defaults::{DisableStreaming, WithDefaults};
pub use fake::{FakeListLlm, FakeStreamingListLlm};
pub use fake_chat::{
    FakeListChatModel, FakeMessagesListChatModel, FakeResponseChatModel, GenericFakeChatModel,
    ParrotFakeChatModel,
};
pub use llm_string::{SerializedModel, params_llm_string, python_float};
pub use llms::{BaseLlm, Generation, GenerationStream, Llm, LlmResult, LlmRunnable};
pub use profile::{
    CacheDetails, CacheMechanism, CachePolicy, ModelProfile, ModelProfileRegistry, ProfileCache,
    WithProfile,
};
pub use request::{ChatRequest, ToolChoice};
pub use run_id::{
    LC_AUTO_PREFIX, LC_ID_PREFIX, current_run_id, generation_message_id, invoke_chat_model,
    is_provider_message_id, needs_reply_id, run_id_or_new, stream_message_id, with_run_id,
};
pub use runnable::{ModelRunnable, ModelText, StructuredModel};
pub use structured::{
    LEAVE_STRICT_UNSET, StructuredOutput, StructuredOutputMethod, StructuredOutputOptions,
    StructuredOutputResult, StructuredOutputStyle, StructuredOutputWithRaw, StructuredSchema,
    StructuredToolChoice, set_additional_properties_false, with_structured_output,
};
#[cfg(feature = "tiktoken")]
pub use tokens::gpt2_num_tokens_from_messages;
