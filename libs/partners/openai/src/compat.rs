//! Differences between servers that speak the Chat Completions dialect.

use std::borrow::Cow;

use langchain_core::language_models::StructuredOutputStyle;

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
/// standard [`ContentBlock::Reasoning`](langchain_core::ContentBlock::Reasoning)
/// (see [`reasoning_block`]), as LangChain v1 shows it. While streaming, it
/// arrives as reasoning deltas of block 0.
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
    /// Value of `tool_choice` for Python's `"any"`
    /// ([`ToolChoice::Any`](langchain_core::language_models::ToolChoice::Any)):
    /// `"required"` for `BaseChatOpenAI`, which maps it so, and `"any"`
    /// where the integration passes the string on.
    pub any_choice: &'static str,
    /// Whether the server is known to enforce a `json_schema` response format;
    /// reported by
    /// [`ChatModel::supports_native_structured_output`](langchain_core::ChatModel::supports_native_structured_output).
    pub native_structured_output: bool,
    /// Sends an output schema as a `json_schema` response format. When
    /// `false`, the server only has a JSON mode: the request asks for
    /// `{"type": "json_object"}` and starts with a system message that gives
    /// the schema (JSON modes usually require the prompt to mention JSON).
    pub json_schema: bool,
    /// Sends an output schema as `{"type": "json_object", "schema": <schema>}`,
    /// as LangChain's `ChatFireworks` and `ChatHuggingFace` do with
    /// `method="json_schema"`. Takes precedence over
    /// [`json_schema`](Self::json_schema).
    pub json_object_schema: bool,
    /// Field of the reply message (and of stream deltas) that carries
    /// reasoning text, such as `reasoning_content` or `reasoning`.
    pub reasoning_field: Option<&'static str>,
    /// Sends the reasoning of earlier replies from this provider back in
    /// [`reasoning_field`](Self::reasoning_field) of the assistant messages.
    /// Some servers need it to continue a tool-calling turn.
    pub echo_reasoning: bool,
    /// Fields of the reply message (and of stream deltas) copied, when they
    /// hold non-empty text, into `additional_kwargs` under the same name, as
    /// integrations such as `ChatCerebras` (`reasoning`) and `ChatNVIDIA`
    /// (`reasoning_content`, `reasoning`) keep reasoning. Usually set
    /// instead of [`reasoning_field`](Self::reasoning_field).
    pub reasoning_kwargs: &'static [&'static str],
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
    /// Sends `image_url` as the URL string instead of `{"url": ...}`, as
    /// `ChatNVIDIA` does for `nv-vlm` models (`_nv_vlm_adjust_input`).
    pub image_url_string: bool,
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
    /// How `with_structured_output` works with this server, as its LangChain
    /// integration does it, reported by
    /// [`ChatModel::structured_output_style`](langchain_core::ChatModel::structured_output_style):
    /// `ChatOpenAI`'s
    /// [`OPENAI`](langchain_core::language_models::StructuredOutputStyle::OPENAI)
    /// by default; integrations built on `BaseChatOpenAI` without their own
    /// override use
    /// [`BASE_OPENAI`](langchain_core::language_models::StructuredOutputStyle::BASE_OPENAI).
    pub structured_output: StructuredOutputStyle,
    /// `strict` of a `json_schema` response format when the request leaves
    /// it unset ([`ChatRequest::output_schema_strict`](langchain_core::ChatRequest::output_schema_strict)
    /// is `None`): `true` for OpenAI, whose SDK makes a schema derived from
    /// a type strict, and `None` to leave it out, as `ChatGroq` and
    /// `ChatOpenRouter` do.
    pub schema_strict: Option<bool>,
    /// Sends a [`ContentBlock::Refusal`](langchain_core::ContentBlock::Refusal)
    /// with text in an assistant message as a `{"type": "refusal"}` content
    /// part, as `BaseChatOpenAI`'s `_convert_from_v1_to_chat_completions`
    /// does (the message's content becomes parts then). Refusals without
    /// text, and all refusals when `false`, are left out.
    pub refusal_parts: bool,
    /// The server reports the running usage total with every stream chunk,
    /// and chunks carry the difference from the previous report, as
    /// `ChatPerplexity` computes it with `subtract_usage`. `ChatOpenAI`
    /// takes each chunk's usage as it is.
    pub cumulative_stream_usage: bool,
    /// Sends a `json_schema` response format whose request leaves both
    /// [`output_schema_strict`](langchain_core::ChatRequest::output_schema_strict)
    /// and the description unset with `"description": null`, as
    /// `ChatWatsonx` sends a Pydantic class without a docstring
    /// (`schema.__doc__`; see
    /// [`StructuredOutputStyle::typed_plain_schema`](langchain_core::language_models::StructuredOutputStyle::typed_plain_schema)).
    pub null_schema_description: bool,
    /// Sends `"type": "function"` in the tool calls of assistant messages.
    /// `ChatMistralAI`'s `_format_tool_call_for_mistral` leaves it out.
    pub assistant_tool_call_type: bool,
    /// How the arguments of an assistant message's tool calls are written.
    pub tool_call_arguments: ToolCallArguments,
    /// An assistant message with tool calls goes with `"content": ""` (its
    /// text left out) instead of its text or `null`, as `ChatMistralAI`
    /// sends it ("Assistant message must have either content or tool_calls,
    /// but not both").
    pub empty_content_with_tool_calls: bool,
    /// Sends `"stream": false` when not streaming, as `ChatMistralAI`'s
    /// `completion_with_retry` does.
    pub explicit_stream_false: bool,
    /// Applies `BaseChatOpenAI`'s `stream_chunk_timeout` to streams: the
    /// opening of a stream (retries included) and the wait for each event
    /// are limited, by default to
    /// `LANGCHAIN_OPENAI_STREAM_CHUNK_TIMEOUT_S` or 120 seconds. For
    /// `ChatOpenAI` and its subclasses; off in [`openai`](Self::openai),
    /// which other integrations start from.
    pub stream_chunk_timeout: bool,
    /// Keeps the `tool_calls` of a reply (and of each stream delta) as the
    /// server sent them in `additional_kwargs["tool_calls"]`, and sends an
    /// assistant message's tool calls from there only, never from its tool
    /// call blocks, as `langchain_community`'s `convert_message_to_dict`
    /// and `ChatNVIDIA` do.
    pub raw_tool_calls: bool,
    /// Leaves out the `id` of an assistant message's tool call whose id is
    /// empty, as `_format_tool_call_for_mistral` does (`if _id := ...`).
    pub omit_empty_tool_call_ids: bool,
    /// Keys of an assistant message's `additional_kwargs` sent as fields of
    /// that message, such as `ChatMistralAI`'s `prefix`.
    pub assistant_kwargs: &'static [&'static str],
    /// Reads a message `content` that is a list of typed chunks, as
    /// `ChatMistralAI` does: `text` chunks as text, `thinking` chunks (lists
    /// of text chunks) as reasoning, `reference` chunks as text with a
    /// citation of their other fields, and others as non-standard blocks.
    /// An assistant message with reasoning or citations and no tool calls
    /// is sent back as such a list, `ChatMistralAI` sending the content it
    /// read (reasoning as `thinking` chunks, citations left out). When
    /// `false`, a list is an [`Error::Parse`](langchain_core::Error::Parse).
    pub typed_content_lists: bool,
}

/// How the arguments of earlier tool calls are written into an assistant
/// message, as each LangChain integration writes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToolCallArguments {
    /// `json.dumps(args, ensure_ascii=False)`: `", "` and `": "` separators,
    /// characters as they are. `ChatOpenAI` (and its subclasses), `ChatGroq`,
    /// `ChatMistralAI`, `ChatOpenRouter` and others.
    DumpsUnicode,
    /// `json.dumps(args)`: as [`DumpsUnicode`](Self::DumpsUnicode), with
    /// non-ASCII characters escaped.
    Dumps,
    /// Compact JSON, `separators=(",", ":")`.
    Compact,
    /// `str(args)`, the Python `repr` of the dict, as `ChatWriter` sends it.
    PythonStr,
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
            any_choice: "required",
            native_structured_output: true,
            json_schema: true,
            json_object_schema: false,
            reasoning_field: None,
            echo_reasoning: false,
            reasoning_kwargs: &[],
            response_fields: &[],
            tool_choice_option: false,
            tool_extras: OPENAI_TOOL_EXTRAS,
            media: MediaFormat::OpenAi,
            image_url_string: false,
            media_types: OPENAI_MEDIA_TYPES,
            tool_content_as_json: false,
            prompt_cache_breakpoints: true,
            structured_output: StructuredOutputStyle::OPENAI,
            schema_strict: Some(true),
            refusal_parts: true,
            cumulative_stream_usage: false,
            null_schema_description: false,
            assistant_tool_call_type: true,
            tool_call_arguments: ToolCallArguments::DumpsUnicode,
            empty_content_with_tool_calls: false,
            explicit_stream_false: false,
            stream_chunk_timeout: false,
            raw_tool_calls: false,
            omit_empty_tool_call_ids: false,
            assistant_kwargs: &[],
            typed_content_lists: false,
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

/// Type tag of reasoning blocks saved by earlier versions in their provider
/// data.
pub const REASONING: &str = "reasoning";

/// The block that holds reasoning text from `provider`: a standard
/// [`ContentBlock::Reasoning`](langchain_core::ContentBlock::Reasoning), as
/// LangChain v1 translates the `reasoning_content` of DeepSeek, Groq and
/// other servers; see [`Compatibility`]. The reply's
/// `response_metadata["model_provider"]` names the provider.
pub fn reasoning_block(provider: &str, text: impl Into<String>) -> langchain_core::ContentBlock {
    let _ = provider;
    langchain_core::ContentBlock::reasoning(text)
}

/// Reasoning text of a reasoning block. A provider block saved by earlier
/// versions counts only when it is from `provider`.
pub fn reasoning_text<'a>(
    block: &'a langchain_core::ContentBlock,
    provider: &str,
) -> Option<&'a str> {
    match block {
        langchain_core::ContentBlock::Reasoning(reasoning) => Some(&reasoning.reasoning),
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

/// LangChain's `_CHAT_FINISH_REASONS`.
const CHAT_FINISH_REASONS: [(&str, &str); 4] = [
    ("stop", "stop"),
    ("length", "length"),
    ("tool_calls", "tool_call"),
    ("content_filter", "content_filter"),
];

/// `normalized_finish_reason` of a Chat Completions `finish_reason`,
/// LangChain's `_chat_finish_reason_fields`: `None` without a finish
/// reason; `refusal` when the reply refused (OpenAI refuses with a normal
/// `stop`); `tool_call` for a `stop` with tool calls (a forced
/// `tool_choice` ends with `stop`); `other` for reasons it does not know.
pub(crate) fn chat_finish_reason_fields(
    finish_reason: Option<&str>,
    has_tool_calls: bool,
    refusal: bool,
) -> Option<&'static str> {
    let reason = finish_reason.filter(|r| !r.is_empty())?;
    let normalized = if refusal {
        "refusal"
    } else {
        CHAT_FINISH_REASONS.iter().find(|(k, _)| *k == reason).map_or("other", |(_, v)| v)
    };
    Some(if normalized == "stop" && has_tool_calls { "tool_call" } else { normalized })
}
