//! Shared code of the integrations that wrap `langchain-openai`.

/// Declares `pub struct $name(ChatOpenAi)` with `with_body_field` and
/// `with_header`. Constructors are written by each integration.
#[cfg(any(
    feature = "azure-ai",
    feature = "baseten",
    feature = "deepinfra",
    feature = "fireworks",
    feature = "huggingface",
    feature = "ibm",
    feature = "litellm",
    feature = "llamacpp",
    feature = "moonshot",
    feature = "novita",
    feature = "perplexity",
    feature = "together",
    feature = "writer"
))]
macro_rules! openai_chat_model {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Clone)]
        pub struct $name(langchain_openai::ChatOpenAi);

        impl $name {
            /// Sends a body field with every request, for server options this
            /// crate does not model. Fields the request sets itself (`model`,
            /// `messages`, `tools`, `max_tokens`, ...) are refused with
            /// [`Error::Config`](langchain_core::Error::Config).
            pub fn with_body_field(
                self,
                name: impl Into<String>,
                value: serde_json::Value,
            ) -> langchain_core::Result<Self> {
                self.0.with_body_field(name, value).map(Self)
            }

            /// Sends a header with every request. `name` must be lowercase
            /// ASCII letters, digits and `-`.
            pub fn with_header(self, name: &'static str, value: &str) -> langchain_core::Result<Self> {
                self.0.with_header(name, value).map(Self)
            }

            /// See [`ChatOpenAi::with_constructor_argument`](langchain_openai::ChatOpenAi::with_constructor_argument).
            #[must_use]
            pub fn with_constructor_argument(
                self,
                name: impl Into<String>,
                value: serde_json::Value,
            ) -> Self {
                Self(self.0.with_constructor_argument(name, value))
            }

            /// Replaces the model's
            /// [profile](langchain_core::ChatModel::profile), LangChain's
            /// `profile=` argument.
            #[must_use]
            pub fn with_profile(self, profile: langchain_core::language_models::ModelProfile) -> Self {
                Self(self.0.with_profile(profile))
            }
        }
    };
}

/// Implements `ChatModel` for a wrapper made by [`openai_chat_model`] by
/// delegating to the inner model. `media = f` replaces the inner
/// `supports_media` with `f(media_type)`. The integration has a method
/// `python_string(&self, call, settings)` for `llm_string`.
#[cfg(any(
    feature = "baseten",
    feature = "cerebras",
    feature = "litellm",
    feature = "azure-ai",
    feature = "nvidia",
    feature = "deepinfra",
    feature = "huggingface",
    feature = "ibm",
    feature = "llamacpp",
    feature = "moonshot",
    feature = "novita",
    feature = "together",
    feature = "writer"
))]
macro_rules! delegate_chat_model {
    ($name:ident) => {
        $crate::compat::delegate_chat_model!(@impl $name, |inner: &langchain_openai::ChatOpenAi, media_type: &str| {
            langchain_core::ChatModel::supports_media(inner, media_type)
        });
    };
    // `self.hooked_generate(request)` answers, and `self.prepare(request)`
    // adjusts streamed requests, for integrations that post-process.
    ($name:ident, hooks) => {
        #[async_trait::async_trait]
        impl langchain_core::ChatModel for $name {
            fn provider(&self) -> &str {
                langchain_core::ChatModel::provider(&self.0)
            }

            fn model_name(&self) -> &str {
                langchain_core::ChatModel::model_name(&self.0)
            }

            fn profile(&self) -> Option<langchain_core::language_models::ModelProfile> {
                langchain_core::ChatModel::profile(&self.0)
            }

            fn supports_native_structured_output(&self) -> bool {
                langchain_core::ChatModel::supports_native_structured_output(&self.0)
            }

            fn structured_output_style(
                &self,
                request: &langchain_core::ChatRequest,
            ) -> langchain_core::language_models::StructuredOutputStyle {
                langchain_core::ChatModel::structured_output_style(&self.0, request)
            }

            fn supports_media(&self, media_type: &str) -> bool {
                langchain_core::ChatModel::supports_media(&self.0, media_type)
            }

            fn llm_string(
                &self,
                call: &langchain_core::ChatRequest,
                settings: &langchain_core::ChatRequest,
            ) -> Option<String> {
                self.python_string(call, settings)
            }

            async fn generate(
                &self,
                request: &langchain_core::ChatRequest,
            ) -> langchain_core::Result<langchain_core::AiMessage> {
                self.hooked_generate(request).await
            }

            async fn stream(
                &self,
                request: &langchain_core::ChatRequest,
            ) -> langchain_core::Result<langchain_core::ChunkStream> {
                let request = self.prepare(request)?;
                langchain_core::ChatModel::stream(&self.0, &request).await
            }
        }
    };
    ($name:ident, media = $media:path) => {
        $crate::compat::delegate_chat_model!(@impl $name, |_inner: &langchain_openai::ChatOpenAi, media_type: &str| {
            $media(media_type)
        });
    };
    (@impl $name:ident, $media:expr) => {
        #[async_trait::async_trait]
        impl langchain_core::ChatModel for $name {
            fn provider(&self) -> &str {
                langchain_core::ChatModel::provider(&self.0)
            }

            fn model_name(&self) -> &str {
                langchain_core::ChatModel::model_name(&self.0)
            }

            fn profile(&self) -> Option<langchain_core::language_models::ModelProfile> {
                langchain_core::ChatModel::profile(&self.0)
            }

            fn supports_native_structured_output(&self) -> bool {
                langchain_core::ChatModel::supports_native_structured_output(&self.0)
            }

            fn structured_output_style(
                &self,
                request: &langchain_core::ChatRequest,
            ) -> langchain_core::language_models::StructuredOutputStyle {
                langchain_core::ChatModel::structured_output_style(&self.0, request)
            }

            fn supports_media(&self, media_type: &str) -> bool {
                let media = $media;
                media(&self.0, media_type)
            }

            fn llm_string(
                &self,
                call: &langchain_core::ChatRequest,
                settings: &langchain_core::ChatRequest,
            ) -> Option<String> {
                self.python_string(call, settings)
            }

            async fn generate(
                &self,
                request: &langchain_core::ChatRequest,
            ) -> langchain_core::Result<langchain_core::AiMessage> {
                langchain_core::ChatModel::generate(&self.0, request).await
            }

            async fn stream(
                &self,
                request: &langchain_core::ChatRequest,
            ) -> langchain_core::Result<langchain_core::ChunkStream> {
                langchain_core::ChatModel::stream(&self.0, request).await
            }
        }
    };
}

/// Declares `pub struct $name(OpenAiEmbeddings)` and implements `Embeddings`
/// for it. Constructors are written by each integration.
#[cfg(any(
    feature = "deepinfra",
    feature = "fireworks",
    feature = "llamacpp",
    feature = "together"
))]
macro_rules! openai_embeddings {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Clone)]
        pub struct $name(langchain_openai::OpenAiEmbeddings);

        #[async_trait::async_trait]
        impl langchain_core::Embeddings for $name {
            async fn embed_documents(
                &self,
                texts: &[String],
            ) -> langchain_core::Result<Vec<Vec<f32>>> {
                langchain_core::Embeddings::embed_documents(&self.0, texts).await
            }

            async fn embed_query(&self, text: &str) -> langchain_core::Result<Vec<f32>> {
                langchain_core::Embeddings::embed_query(&self.0, text).await
            }
        }
    };
}

#[cfg(any(
    feature = "azure-ai",
    feature = "baseten",
    feature = "deepinfra",
    feature = "fireworks",
    feature = "huggingface",
    feature = "ibm",
    feature = "litellm",
    feature = "llamacpp",
    feature = "moonshot",
    feature = "novita",
    feature = "perplexity",
    feature = "together",
    feature = "writer"
))]
pub(crate) use openai_chat_model;

/// The default profile of integrations whose LangChain class is not built on
/// `ChatOpenAI`, and so has no profile data: none.
#[cfg(any(feature = "deepinfra", feature = "ibm", feature = "llamacpp", feature = "writer"))]
pub(crate) fn no_profile(_model: &str) -> Option<langchain_core::language_models::ModelProfile> {
    None
}

#[cfg(any(
    feature = "baseten",
    feature = "cerebras",
    feature = "litellm",
    feature = "azure-ai",
    feature = "nvidia",
    feature = "deepinfra",
    feature = "huggingface",
    feature = "ibm",
    feature = "llamacpp",
    feature = "moonshot",
    feature = "novita",
    feature = "together",
    feature = "writer"
))]
pub(crate) use delegate_chat_model;

/// The `llm_string` of a class built on `BaseChatOpenAI` that is not
/// LangChain-serializable, with its `_llm_type`.
#[cfg(any(feature = "baseten", feature = "together"))]
pub(crate) fn base_chat_openai_string(
    model: &langchain_openai::ChatOpenAi,
    llm_type: &str,
    call: &langchain_core::ChatRequest,
    settings: &langchain_core::ChatRequest,
) -> Option<String> {
    use langchain_openai::llm_string::{Binding, process_env};

    let params = model
        .constructor_arguments(settings)?
        .base_chat_openai(&[], &process_env)?
        .base_chat_openai_params();
    let provider = langchain_core::ChatModel::provider(model);
    Binding::BASE_OPENAI.params(params, llm_type, call, provider)
}

/// `with_structured_output` of `ChatFireworks` and `ChatHuggingFace`
/// (`BaseChatModel`s): function calling by default with the schema's tool
/// named in `tool_choice` and no `parallel_tool_calls`; `strict` dropped;
/// JSON mode; JSON schema as `convert_to_json_schema(schema)`, sent with
/// [`Compatibility::json_object_schema`](langchain_openai::Compatibility::json_object_schema);
/// plain JSON parsers, without `BaseChatOpenAI`'s refusal checks.
#[cfg(any(feature = "fireworks", feature = "huggingface"))]
pub(crate) const JSON_OBJECT_SCHEMA_STYLE: langchain_core::language_models::StructuredOutputStyle =
    langchain_core::language_models::StructuredOutputStyle {
        parallel_tool_calls: None,
        strict_tools: false,
        strict_schema: false,
        openai_response_format: false,
        strict_rejected_with_json_mode: false,
        openai_refusals: false,
        ..langchain_core::language_models::StructuredOutputStyle::BASE_OPENAI
    };

#[cfg(any(
    feature = "deepinfra",
    feature = "fireworks",
    feature = "llamacpp",
    feature = "together"
))]
pub(crate) use openai_embeddings;
