//! Differences between servers that speak the Chat Completions dialect.

use std::borrow::Cow;

/// How a Chat Completions compatible server differs from OpenAI.
///
/// Start from [`Compatibility::openai`] and change only what the server needs:
///
/// ```
/// use langchain_openai::Compatibility;
///
/// let compat = Compatibility {
///     provider: "example",
///     legacy_max_tokens: true,
///     ..Compatibility::openai()
/// };
/// assert_eq!(compat.required_choice, "required");
/// ```
///
/// # Reasoning
///
/// When [`reasoning_field`](Self::reasoning_field) is set, the reasoning text
/// the server returns in that field becomes the first block of the reply: a
/// [`ContentBlock::Provider`](langchain_core::ContentBlock::Provider) named
/// after [`provider`](Self::provider), whose data is
/// `{"type": "reasoning", "reasoning": "<text>"}` (see [`reasoning_block`]).
/// While streaming, the reasoning is collected and arrives as one complete
/// block when the reply finishes, so text and tool calls stream as usual.
///
/// # Response fields
///
/// Top-level response fields named in
/// [`response_fields`](Self::response_fields), such as the `citations` of a
/// search-backed server, become the last block of the reply when the server
/// sends any of them: a
/// [`ContentBlock::Provider`](langchain_core::ContentBlock::Provider) named
/// after [`provider`](Self::provider), whose data is
/// `{"type": "response_fields", "fields": {"<name>": <value>, ...}}` (read it
/// with [`response_fields`]). While streaming, the latest value of each field
/// is kept and the block arrives when the reply finishes. The block is never
/// sent back to the server.
#[derive(Debug, Clone, Copy)]
pub struct Compatibility {
    /// Name reported by [`ChatModel::provider`](langchain_core::ChatModel::provider)
    /// and used in error messages.
    pub provider: &'static str,
    /// Sends the output cap as `max_tokens` instead of `max_completion_tokens`.
    pub legacy_max_tokens: bool,
    /// Sends `stream_options.include_usage` when streaming. Servers that report
    /// usage on their own may reject the unknown field.
    pub stream_usage_option: bool,
    /// Adds the tool name to `tool` messages.
    pub tool_message_names: bool,
    /// Sends the optional `name` of system, user and assistant messages, as
    /// LangChain's `ChatOpenAI` does. Servers whose LangChain integration
    /// leaves it out turn it off.
    pub message_names: bool,
    /// Rewrites tool call ids the server would reject, for example ids written
    /// by another provider. It must be deterministic, because the same id is
    /// rewritten in the assistant message and in the tool result that answers it.
    pub tool_call_ids: Option<fn(&str) -> Cow<'_, str>>,
    /// Value of `tool_choice` when a tool must be called
    /// ([`ToolChoice::Required`](langchain_core::language_models::ToolChoice::Required)).
    pub required_choice: &'static str,
    /// Whether the server is known to enforce a `json_schema` response format;
    /// reported by
    /// [`ChatModel::supports_native_structured_output`](langchain_core::ChatModel::supports_native_structured_output).
    pub native_structured_output: bool,
    /// Sends an output schema as a `json_schema` response format. When
    /// `false`, the server only has a JSON mode: the request asks for
    /// `{"type": "json_object"}` and starts with a system message that gives
    /// the schema (JSON modes usually require the prompt to mention JSON).
    pub json_schema: bool,
    /// Field of the reply message (and of stream deltas) that carries
    /// reasoning text, such as `reasoning_content` or `reasoning`.
    pub reasoning_field: Option<&'static str>,
    /// Sends the reasoning of earlier replies from this provider back in
    /// [`reasoning_field`](Self::reasoning_field) of the assistant messages.
    /// Some servers need it to continue a tool-calling turn.
    pub echo_reasoning: bool,
    /// Top-level response fields to keep in the reply; see
    /// [Response fields](#response-fields).
    pub response_fields: &'static [&'static str],
    /// Sends the `auto`, `none` and required tool choices as
    /// `tool_choice_option`, as IBM watsonx.ai's chat API wants; a choice of
    /// one named tool still goes in `tool_choice`.
    pub tool_choice_option: bool,
    /// Keys of a tool's [`extras`](langchain_core::Tool::extras) (passed in
    /// [`ChatRequest::tool_extras`](langchain_core::ChatRequest::tool_extras))
    /// sent at the top level of its tool object, as LangChain's
    /// `BaseChatOpenAI.bind_tools` does with `defer_loading` and `async`.
    /// Servers whose LangChain integration does not send any leave it empty.
    pub tool_extras: &'static [&'static str],
    /// How image, audio, video and file blocks are sent; see [`MediaFormat`].
    pub media: MediaFormat,
    /// MIME types reported by
    /// [`ChatModel::supports_media`](langchain_core::ChatModel::supports_media);
    /// `image/*` stands for an image given by URL.
    pub media_types: &'static [&'static str],
    /// Sends the content parts of a multimodal tool result as one string,
    /// their JSON as Python's `json.dumps` writes it, as `ChatDeepSeek` does.
    pub tool_content_as_json: bool,
    /// Copies `prompt_cache_breakpoint` from the extras of a data block to
    /// its content part, as `ChatOpenAI` (but not `ChatGroq`,
    /// `ChatMistralAI` or `ChatOpenRouter`) does.
    pub prompt_cache_breakpoints: bool,
}

/// How a server takes image, audio, video and file blocks in Chat Completions
/// messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MediaFormat {
    /// LangChain's `convert_to_openai_data_block`, as `ChatOpenAI`, `ChatGroq`
    /// and `ChatMistralAI` send them: images as `image_url` (a URL or a
    /// `data:` URL), base64 files as `file` with `file_data` and `filename`,
    /// file ids as `file` with `file_id`, and base64 audio as `input_audio`.
    /// File URLs, audio that is not base64, video and plain-text documents
    /// are an [`Error::InvalidInput`](langchain_core::Error::InvalidInput).
    OpenAi,
    /// `ChatOpenRouter`'s format: as [`OpenAi`](Self::OpenAi), except that video
    /// goes as `video_url` and a file as `file` whose `file_data` is its URL
    /// or a `data:` URL; file ids are an error.
    OpenRouter,
}

/// Images only: PNG, JPEG, GIF, WebP and URLs.
pub const IMAGE_MEDIA_TYPES: &[&str] =
    &["image/png", "image/jpeg", "image/gif", "image/webp", "image/*"];

/// What OpenAI's Chat Completions API takes: images, WAV and MP3 audio, and
/// PDF files.
pub const OPENAI_MEDIA_TYPES: &[&str] = &[
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
    "image/*",
    "audio/wav",
    "audio/mp3",
    "application/pdf",
];

/// Keys of tool extras that LangChain's `ChatOpenAI` sends with a tool.
pub const OPENAI_TOOL_EXTRAS: &[&str] = &["defer_loading", "async"];

impl Compatibility {
    /// OpenAI's own behavior.
    pub const fn openai() -> Self {
        Self {
            provider: "openai",
            legacy_max_tokens: false,
            stream_usage_option: true,
            tool_message_names: false,
            message_names: true,
            tool_call_ids: None,
            required_choice: "required",
            native_structured_output: true,
            json_schema: true,
            reasoning_field: None,
            echo_reasoning: false,
            response_fields: &[],
            tool_choice_option: false,
            tool_extras: OPENAI_TOOL_EXTRAS,
            media: MediaFormat::OpenAi,
            media_types: OPENAI_MEDIA_TYPES,
            tool_content_as_json: false,
            prompt_cache_breakpoints: true,
        }
    }

    pub(crate) fn tool_call_id<'a>(&self, id: &'a str) -> Cow<'a, str> {
        self.tool_call_ids.map_or(Cow::Borrowed(id), |rewrite| rewrite(id))
    }
}

impl Default for Compatibility {
    fn default() -> Self {
        Self::openai()
    }
}

/// Type tag of reasoning blocks in their provider data.
pub const REASONING: &str = "reasoning";

/// The block that holds reasoning text from `provider`; see
/// [`Compatibility`].
pub fn reasoning_block(provider: &str, text: impl Into<String>) -> langchain_core::ContentBlock {
    langchain_core::ContentBlock::Provider {
        provider: provider.to_owned(),
        data: serde_json::json!({"type": REASONING, "reasoning": text.into()}),
    }
}

/// Reasoning text of a block made by [`reasoning_block`] for `provider`.
pub fn reasoning_text<'a>(
    block: &'a langchain_core::ContentBlock,
    provider: &str,
) -> Option<&'a str> {
    match block {
        langchain_core::ContentBlock::Provider { provider: p, data }
            if p == provider && data.get("type").and_then(|t| t.as_str()) == Some(REASONING) =>
        {
            data.get("reasoning").and_then(|t| t.as_str())
        }
        _ => None,
    }
}

/// Type tag of response field blocks in their provider data.
pub const RESPONSE_FIELDS: &str = "response_fields";

/// The block that holds kept response fields from `provider`; see
/// [`Compatibility`].
pub(crate) fn response_fields_block(
    provider: &str,
    fields: serde_json::Map<String, serde_json::Value>,
) -> langchain_core::ContentBlock {
    langchain_core::ContentBlock::Provider {
        provider: provider.to_owned(),
        data: serde_json::json!({"type": RESPONSE_FIELDS, "fields": fields}),
    }
}

/// Response fields of the first response field block from `provider` in
/// `content`, such as the content of an [`AiMessage`](langchain_core::AiMessage);
/// see [`Compatibility::response_fields`].
pub fn response_fields<'a>(
    content: &'a [langchain_core::ContentBlock],
    provider: &str,
) -> Option<&'a serde_json::Map<String, serde_json::Value>> {
    content.iter().find_map(|block| match block {
        langchain_core::ContentBlock::Provider { provider: p, data }
            if p == provider
                && data.get("type").and_then(|t| t.as_str()) == Some(RESPONSE_FIELDS) =>
        {
            data.get("fields").and_then(|f| f.as_object())
        }
        _ => None,
    })
}

/// The fields of `source` that `compat` keeps, without nulls.
pub(crate) fn kept_fields(
    source: &mut serde_json::Map<String, serde_json::Value>,
    compat: &Compatibility,
) -> serde_json::Map<String, serde_json::Value> {
    compat
        .response_fields
        .iter()
        .filter_map(|name| {
            source
                .remove(*name)
                .filter(|value| !value.is_null())
                .map(|value| ((*name).to_owned(), value))
        })
        .collect()
}
