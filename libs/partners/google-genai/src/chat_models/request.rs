//! Request format. Text is borrowed, so building a request copies no prompt.

use std::borrow::Cow;

use langchain_core::language_models::{ChatRequest, ToolChoice};
use langchain_core::messages::DataContent;
use langchain_core::tools::ToolDefinition;
use langchain_core::{AiMessage, ContentBlock, Error, Message, Result, ToolMessage};
use serde::Serialize;
use serde_json::{Map, Value, json};

use super::GENERATED_ID_PREFIX;
use super::settings::{GeminiSettings, generation_config_wire, is_tts_model};

/// The body of a `generateContent` or `streamGenerateContent` request.
///
/// Serialize it as JSON. Text is borrowed from the [`ChatRequest`], so
/// building one copies no prompt.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WireRequest<'a> {
    contents: Vec<WireContent<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system_instruction: Option<SystemInstruction<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_config: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    safety_settings: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none", serialize_with = "generation_config_json")]
    generation_config: Option<GenerationConfig<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cached_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    labels: Option<Map<String, Value>>,
    /// The tool choice as LangChain names it, for its error message.
    #[serde(skip)]
    tool_choice_repr: Option<String>,
}

/// A tool: the function declarations, or a built-in tool such as
/// `{"googleSearch": {}}`.
#[derive(Serialize)]
#[serde(untagged)]
enum WireTool<'a> {
    Functions(WireTools<'a>),
    Builtin(Value),
}

#[derive(Serialize)]
struct SystemInstruction<'a> {
    parts: Vec<Part<'a>>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireTools<'a> {
    function_declarations: Vec<FunctionDeclaration<'a>>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct FunctionDeclaration<'a> {
    name: &'a str,
    description: &'a str,
    parameters_json_schema: &'a Value,
}

#[derive(Serialize, Default)]
#[serde(rename_all = "camelCase")]
struct GenerationConfig<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_config: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    stop_sequences: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    response_mime_type: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_json_schema: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    candidate_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frequency_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_modalities: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    speech_config: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    media_resolution: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_logprobs: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_timestamp: Option<bool>,
    /// The call's `generation_config` (camel-case keys), merged over the
    /// fields above when serialized; a `null` removes a field.
    #[serde(skip)]
    overrides: Map<String, Value>,
}

/// The generation config as `_prepare_params` builds it: the settings, then
/// the call's `generation_config` over them (`_merge_generation_config`),
/// then the structured output's MIME type and schema
/// (`_add_response_parameters`).
fn generation_config_json<S: serde::Serializer>(
    config: &Option<GenerationConfig<'_>>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    use serde::ser::Error as _;
    let Some(config) = config else { return serializer.serialize_none() };
    let mut json = serde_json::to_value(config).map_err(S::Error::custom)?;
    if let Value::Object(fields) = &mut json {
        for (key, value) in &config.overrides {
            if value.is_null() {
                fields.remove(key);
            } else {
                fields.insert(key.clone(), value.clone());
            }
        }
        if let Some(mime_type) = config.response_mime_type {
            fields.insert("responseMimeType".into(), mime_type.into());
        }
        if let Some(schema) = config.response_json_schema {
            fields.insert("responseJsonSchema".into(), schema.clone());
        }
    }
    json.serialize(serializer)
}

impl GenerationConfig<'_> {
    fn is_empty(&self) -> bool {
        self.thinking_config.is_none()
            && self.max_output_tokens.is_none()
            && self.temperature.is_none()
            && self.stop_sequences.is_empty()
            && self.response_mime_type.is_none()
            && self.response_json_schema.is_none()
            && self.candidate_count.is_none()
            && self.top_k.is_none()
            && self.top_p.is_none()
            && self.frequency_penalty.is_none()
            && self.presence_penalty.is_none()
            && self.response_modalities.is_none()
            && self.seed.is_none()
            && self.speech_config.is_none()
            && self.media_resolution.is_none()
            && self.response_logprobs.is_none()
            && self.logprobs.is_none()
            && self.audio_timestamp.is_none()
            && self.overrides.is_empty()
    }
}

#[derive(Serialize)]
struct WireContent<'a> {
    role: &'static str,
    parts: Vec<Part<'a>>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Part<'a> {
    Known(KnownPart<'a>),
    /// A part with the `thoughtSignature` the API wants back.
    Signed(SignedPart<'a>),
    /// A part of an earlier reply, sent back exactly as received.
    Raw(&'a Value),
}

/// A part and its thought signature (base64), the `Part` fields
/// `inline_data` / `file_data` with `thought_signature`.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SignedPart<'a> {
    #[serde(flatten)]
    part: KnownPart<'a>,
    thought_signature: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase", rename_all_fields = "camelCase")]
enum KnownPart<'a> {
    Text(&'a str),
    InlineData {
        #[serde(skip_serializing_if = "Option::is_none")]
        mime_type: Option<&'a str>,
        data: &'a str,
    },
    FileData {
        #[serde(skip_serializing_if = "Option::is_none")]
        mime_type: Option<&'a str>,
        file_uri: &'a str,
    },
    FunctionCall {
        name: &'a str,
        args: Cow<'a, Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<&'a str>,
    },
    ExecutableCode {
        language: Cow<'a, str>,
        code: Cow<'a, str>,
    },
    CodeExecutionResult {
        outcome: Cow<'a, str>,
        output: Cow<'a, str>,
    },
    FunctionResponse {
        name: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<&'a str>,
        response: Value,
    },
}

impl<'a> WireRequest<'a> {
    /// Builds the body. Raw reply parts are sent back only from provider
    /// blocks named `provider`, the name the replies were read with.
    ///
    /// Data blocks are sent as LangChain's `ChatGoogleGenerativeAI` sends
    /// them, or, when `provider` is not `google_genai`, as `ChatVertexAI`
    /// does (see the crate documentation).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] for a data block LangChain rejects too, such as
    /// one with no source.
    pub fn new(request: &'a ChatRequest, provider: &str) -> Result<Self> {
        Self::new_with_downloads(request, provider, None)
    }

    /// As [`new`](Self::new), with the bytes of the URLs `ChatGoogleGenerativeAI`
    /// downloads (`download_urls`): those URLs go as `inlineData`.
    pub fn new_with_downloads(
        request: &'a ChatRequest,
        provider: &str,
        downloads: Option<&'a Downloads>,
    ) -> Result<Self> {
        let system: Vec<_> = request
            .messages
            .iter()
            .filter_map(|message| match message {
                Message::System { content, .. } if !content.is_empty() => Some(text(content)),
                _ => None,
            })
            .collect();
        let declarations: Vec<_> = request
            .tools
            .iter()
            .map(|tool| FunctionDeclaration {
                name: &tool.name,
                description: &tool.description,
                parameters_json_schema: &tool.parameters,
            })
            .collect();
        let schema = request.output_schema.as_ref().map(|s| &s.schema);
        let config = GenerationConfig {
            max_output_tokens: request.max_tokens,
            temperature: request.temperature,
            stop_sequences: &request.stop,
            response_mime_type: schema.map(|_| "application/json"),
            response_json_schema: schema,
            ..GenerationConfig::default()
        };
        let has_config = !config.is_empty();
        Ok(Self {
            contents: contents(&request.messages, provider, downloads)?,
            system_instruction: (!system.is_empty()).then_some(SystemInstruction { parts: system }),
            tools: if declarations.is_empty() {
                Vec::new()
            } else {
                vec![WireTool::Functions(WireTools { function_declarations: declarations })]
            },
            tool_config: request
                .tool_choice
                .as_ref()
                .and_then(|choice| tool_config(choice, &request.tools)),
            tool_choice_repr: request.tool_choice.as_ref().map(choice_repr),
            safety_settings: None,
            generation_config: has_config.then_some(config),
            cached_content: None,
            labels: None,
        })
    }
}

impl WireRequest<'_> {
    /// Adds a `thinkingConfig` to the generation config, such as
    /// `{"thinkingLevel": "HIGH", "includeThoughts": true}`.
    #[must_use]
    pub fn with_thinking_config(mut self, thinking_config: Value) -> Self {
        self.generation_config.get_or_insert_with(GenerationConfig::default).thinking_config =
            Some(thinking_config);
        self
    }

    /// Adds the [`GeminiSettings`] (already merged with the call's provider
    /// options), as LangChain's `_prepare_request` does for `model`:
    /// sampling and output settings in the generation config, safety
    /// settings, built-in tools before the function declarations, labels,
    /// and cached content, which leaves out the tools, the tool config and
    /// the system instruction with a warning. A
    /// text-to-speech `model` gets audio output when none is set and the Kore voice
    /// on the Gemini API (not on Vertex AI, as `ChatVertexAI` does not), and
    /// `logprobs`, `audio_timestamp` and `labels` are for `vertex` only.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] for an invalid setting or built-in tool.
    pub fn with_settings(
        mut self,
        settings: &GeminiSettings,
        model: &str,
        vertex: bool,
    ) -> Result<Self> {
        settings.validate()?;
        if !vertex && (settings.logprobs.is_some() || settings.audio_timestamp.is_some()) {
            return Err(Error::InvalidInput(
                "`logprobs` and `audio_timestamp` are Vertex AI settings".into(),
            ));
        }
        let builtin = settings.builtin_tools_wire()?;
        if !builtin.is_empty() {
            let functions = std::mem::take(&mut self.tools);
            self.tools = builtin.into_iter().map(WireTool::Builtin).chain(functions).collect();
        }
        self.tool_config = self.merged_tool_config(settings, vertex)?;
        self.safety_settings = settings.safety_settings_wire();
        self.labels = settings.labels.clone().filter(|labels| !labels.is_empty());
        let mut config = self.generation_config.take().unwrap_or_default();
        // LangChain's `n` defaults to 1 and is always sent (both Gemini
        // classes; `ChatVertexAI` drops it when streaming, see
        // `without_candidate_count`).
        config.candidate_count = Some(settings.candidate_count.unwrap_or(1));
        config.top_k = settings.top_k;
        config.top_p = settings.top_p;
        config.frequency_penalty = settings.frequency_penalty;
        config.presence_penalty = settings.presence_penalty;
        config.seed = settings.seed;
        config.media_resolution = settings.media_resolution.clone();
        (config.response_logprobs, config.logprobs) = settings.logprobs_wire();
        config.audio_timestamp = settings.audio_timestamp;
        config.response_modalities =
            settings.response_modalities.clone().filter(|modalities| !modalities.is_empty());
        if !vertex && is_tts_model(model) {
            config.response_modalities.get_or_insert_with(|| vec!["AUDIO".into()]);
            // LangChain's `config.pop("voice_name", "Kore")` never finds the
            // key, so text-to-speech models always use the Kore voice.
            config.speech_config =
                Some(json!({"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}}));
        }
        // `ChatVertexAI` filters the call's keyword arguments to its
        // `_allowed_params`, which leaves `generation_config` out.
        if !vertex && let Some(overrides) = &settings.generation_config {
            config.overrides = generation_config_wire(overrides)?;
        }
        self.generation_config = (!config.is_empty()).then_some(config);
        if let Some(cache) = &settings.cached_content {
            let dropped: Vec<&str> = [
                ("tools", !self.tools.is_empty()),
                ("tool_config", self.tool_config.is_some()),
                ("system_instruction", self.system_instruction.is_some()),
            ]
            .into_iter()
            .filter_map(|(name, set)| set.then_some(name))
            .collect();
            if vertex {
                // `ChatVertexAI._request_from_cached_content`: one warning
                // per field.
                for (name, set) in [
                    ("system_instructions", self.system_instruction.is_some()),
                    ("tools", !self.tools.is_empty()),
                    ("tool_config", self.tool_config.is_some()),
                ] {
                    if set {
                        tracing::warn!(
                            "Using cached content. Parameter `{name}` will be ignored. "
                        );
                    }
                }
            } else if !dropped.is_empty() {
                tracing::warn!(
                    "`cached_content` is set, so {} will not be sent with the request. Gemini \
                     requires them to be stored in the cache instead; make sure the cache was \
                     created with them.",
                    dropped.join(", ")
                );
            }
            self.tools.clear();
            self.tool_config = None;
            self.system_instruction = None;
            self.cached_content = Some(cache.clone());
        }
        Ok(self)
    }

    /// The tool config from the tool choice and the settings' `tool_config`.
    ///
    /// On the Gemini API, as `_process_tool_config`: a tool choice and a
    /// `function_calling_config` together are an error; a tool choice with
    /// no function declarations leaves only the `tool_config`; otherwise the
    /// choice's `functionCallingConfig` with the `tool_config`'s
    /// `retrievalConfig`. On Vertex AI, as `_prepare_request_gemini`: the
    /// `tool_config` when given, else the tool choice.
    fn merged_tool_config(&self, settings: &GeminiSettings, vertex: bool) -> Result<Option<Value>> {
        let choice = self.tool_config.clone();
        let config = settings.tool_config_wire();
        if vertex {
            return Ok(config.or(choice));
        }
        let Some(choice) = choice else { return Ok(config) };
        // LangChain checks the conflict before the tools.
        if let Some(calling) = config.as_ref().and_then(|c| c.get("functionCallingConfig")) {
            return Err(Error::InvalidInput(format!(
                "Cannot specify both tool_choice and tool_config.function_calling_config. \
                 Received tool_choice={} and tool_config.function_calling_config={calling}",
                self.tool_choice_repr.as_deref().unwrap_or("None")
            )));
        }
        if self.tools.is_empty() {
            return Err(Error::InvalidInput(format!(
                "Received tool_choice={} but no formatted_tools=None. 'tool_choice' can only be \
                 specified if 'tools' is specified.",
                self.tool_choice_repr.as_deref().unwrap_or("None")
            )));
        }
        // With built-in tools only, LangChain sends no function calling config.
        let builtin_only = !self.tools.is_empty() && !self.has_function_declarations();
        let Some(config) = config else {
            return Ok((!builtin_only).then_some(choice));
        };
        if builtin_only {
            return Ok(Some(config));
        }
        let mut merged = Map::new();
        if let Some(calling) = choice.get("functionCallingConfig") {
            merged.insert("functionCallingConfig".into(), calling.clone());
        }
        if let Some(retrieval) = config.get("retrievalConfig") {
            merged.insert("retrievalConfig".into(), retrieval.clone());
        }
        Ok(Some(Value::Object(merged)))
    }

    fn has_function_declarations(&self) -> bool {
        self.tools.iter().any(|tool| matches!(tool, WireTool::Functions(_)))
    }

    /// Leaves out the sampling settings (`temperature`, `top_k`, `top_p`),
    /// for models that use fixed sampling defaults, with LangChain's warning
    /// naming those that were set.
    #[must_use]
    pub fn without_sampling(mut self, model: &str) -> Self {
        if let Some(config) = &mut self.generation_config {
            // A field the call's `generation_config` names counts as set,
            // even as `null` (`model_dump(exclude_unset=True)`).
            let set = |key: &str| config.overrides.contains_key(key);
            let ignored: Vec<&str> = [
                ("temperature", config.temperature.is_some() || set("temperature")),
                ("top_k", config.top_k.is_some() || set("topK")),
                ("top_p", config.top_p.is_some() || set("topP")),
            ]
            .into_iter()
            .filter_map(|(name, set)| set.then_some(name))
            .collect();
            if !ignored.is_empty() {
                tracing::warn!(
                    "Model '{model}' uses fixed sampling defaults; the sampling parameter(s) {} \
                     will be ignored.",
                    ignored.join(", ")
                );
            }
            config.temperature = None;
            config.top_k = None;
            config.top_p = None;
            for key in ["temperature", "topK", "topP"] {
                config.overrides.remove(key);
            }
            if config.is_empty() {
                self.generation_config = None;
            }
        }
        self
    }

    /// Leaves out `candidateCount`, as `ChatVertexAI._prepare_params` does
    /// for a streamed request.
    #[must_use]
    pub fn without_candidate_count(mut self) -> Self {
        if let Some(config) = &mut self.generation_config {
            config.candidate_count = None;
            if config.is_empty() {
                self.generation_config = None;
            }
        }
        self
    }

    /// Puts every tool into one, as `ChatVertexAI`'s `_format_to_gapic_tool`
    /// does: the function declarations and the built-in tools' fields in a
    /// single tool object.
    #[must_use]
    pub fn with_single_tool(mut self) -> Self {
        if self.tools.len() < 2 {
            return self;
        }
        let mut merged = Map::new();
        let mut declarations: Vec<Value> = Vec::new();
        for tool in std::mem::take(&mut self.tools) {
            let Ok(Value::Object(fields)) = serde_json::to_value(&tool) else { continue };
            for (key, value) in fields {
                match (key.as_str(), value) {
                    ("functionDeclarations", Value::Array(items)) => declarations.extend(items),
                    (_, value) => {
                        merged.insert(key, value);
                    }
                }
            }
        }
        if !declarations.is_empty() {
            merged.insert("functionDeclarations".into(), Value::Array(declarations));
        }
        self.tools = vec![WireTool::Builtin(Value::Object(merged))];
        self
    }

    /// Wraps the cached content name, for endpoints that need a full
    /// resource name, such as Vertex AI's
    /// `projects/{project}/locations/{location}/cachedContents/{name}`.
    #[must_use]
    pub fn map_cached_content(mut self, map: impl FnOnce(String) -> String) -> Self {
        self.cached_content = self.cached_content.map(map);
        self
    }

    /// Whether the last turn of the conversation is the model's, a prefill.
    pub fn ends_with_model_turn(&self) -> bool {
        self.contents.last().is_some_and(|content| content.role == "model")
    }
}

/// LangChain's `_tool_choice_to_tool_config`: `"any"` and `"required"`
/// allow every function by name.
fn tool_config(choice: &ToolChoice, tools: &[ToolDefinition]) -> Option<Value> {
    let config = match choice {
        ToolChoice::Auto => json!({"mode": "AUTO"}),
        ToolChoice::None => json!({"mode": "NONE"}),
        ToolChoice::Required | ToolChoice::Any => {
            let names: Vec<&str> = tools.iter().map(|tool| tool.name.as_str()).collect();
            json!({"mode": "ANY", "allowedFunctionNames": names})
        }
        ToolChoice::Tool(name) => json!({"mode": "ANY", "allowedFunctionNames": [name]}),
        _ => return None,
    };
    Some(json!({"functionCallingConfig": config}))
}

/// The tool choice as the string LangChain is given.
fn choice_repr(choice: &ToolChoice) -> String {
    match choice {
        ToolChoice::Auto => "'auto'".into(),
        ToolChoice::None => "'none'".into(),
        ToolChoice::Required => "'required'".into(),
        ToolChoice::Tool(name) => format!("'{name}'"),
        _ => "'any'".into(),
    }
}

/// System messages are left out; they go into `systemInstruction`.
fn contents<'a>(
    messages: &'a [Message],
    provider: &str,
    downloads: Option<&'a Downloads>,
) -> Result<Vec<WireContent<'a>>> {
    let mut out: Vec<WireContent<'_>> = Vec::with_capacity(messages.len());
    for message in messages {
        let (role, parts) = match message {
            Message::System { .. } => continue,
            Message::Human { content, .. } => {
                let mut parts = Vec::with_capacity(content.len());
                for block in content {
                    if let Some(part) = human_part(block, provider, downloads)? {
                        parts.push(part);
                    }
                }
                ("user", parts)
            }
            Message::Ai(reply) => ("model", model_parts(reply, provider)),
            Message::Tool(result) => ("user", tool_parts(result, provider, downloads)?),
            Message::Remove(_) => {
                return Err(Error::InvalidInput(
                    "a RemoveMessage cannot be sent to a chat model".into(),
                ));
            }
        };
        if parts.is_empty() {
            continue;
        }
        // The API expects roles to alternate, and parallel results to share one content.
        match out.last_mut() {
            Some(last) if last.role == role => last.parts.extend(parts),
            _ => out.push(WireContent { role, parts }),
        }
    }
    Ok(out)
}

fn text(text: &str) -> Part<'_> {
    Part::Known(KnownPart::Text(text))
}

fn human_part<'a>(
    block: &'a ContentBlock,
    provider: &str,
    downloads: Option<&'a Downloads>,
) -> Result<Option<Part<'a>>> {
    Ok(match block {
        // The API rejects empty text.
        ContentBlock::Text { text: t, .. } => (!t.is_empty()).then(|| text(t)),
        // A Chat Completions `{"type": "image_url"}` block, which
        // `ChatGoogleGenerativeAI` loads with `ImageBytesLoader.load_part`.
        ContentBlock::NonStandard { value, .. }
            if provider == crate::PROVIDER && is_image_url_block(value) =>
        {
            Some(image_url_part(value, provider, downloads)?)
        }
        // `ChatVertexAI`: `load_gapic_part(part["image_url"]["url"])`.
        ContentBlock::NonStandard { value, .. } if is_image_url_block(value) => {
            match value.get("image_url").and_then(|image| image.get("url")) {
                Some(Value::String(url)) => Some(vertex_load_part(url, provider, downloads)?),
                _ => {
                    return invalid(
                        provider,
                        &format!(
                            "Unrecognized message image format: {}",
                            langchain_core::utils::python::repr_value(value)
                        ),
                    );
                }
            }
        }
        _ => match block.data() {
            Some(data) => Some(data_part(block.type_name(), data, provider, downloads)?),
            None => None,
        },
    })
}

/// Hosts whose URLs Gemini fetches itself, LangChain's
/// `_PROVIDER_RESOLVED_HOSTS`.
const PROVIDER_RESOLVED_HOSTS: [&str; 3] =
    ["youtube.com", "youtu.be", "generativelanguage.googleapis.com"];

fn host(url: &str) -> Option<&str> {
    let rest = url.split_once("://")?.1;
    let authority = rest.split(['/', '?', '#']).next()?;
    let host = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    Some(host.split(':').next().unwrap_or(host))
}

/// A URL Gemini fetches itself, LangChain's `_provider_resolved_uri`.
fn provider_resolved(url: &str) -> bool {
    url.starts_with("gs://")
        || (url.starts_with("files/") && !std::path::Path::new(url).exists())
        || host(url).is_some_and(|host| {
            let host = host.to_ascii_lowercase();
            PROVIDER_RESOLVED_HOSTS
                .iter()
                .any(|h| host == *h || host.strip_suffix(h).is_some_and(|p| p.ends_with('.')))
        })
}

/// `ChatVertexAI`'s `ImageBytesLoader.load_gapic_part`: a `gs://` URI or
/// an HTTP(S) URL as `fileData` (an unknown URL type is
/// `application/octet-stream`), a `data:` URL as `inlineData` (a PDF as
/// such, else the image type its bytes show, else the URL's); local paths
/// and anything else are errors.
fn vertex_load_part<'a>(
    url: &'a str,
    provider: &str,
    downloads: Option<&'a Downloads>,
) -> Result<Part<'a>> {
    let file = |mime_type: Option<&'a str>| {
        Ok(Part::Known(KnownPart::FileData { mime_type, file_uri: url }))
    };
    if url.starts_with("gs://") {
        // The object's `contentType` from its GCS metadata
        // ([`vertex_gcs_uris`]); without it, the extension's type.
        return match downloads.and_then(|downloads| downloads.get(url)) {
            Some((_, content_type)) => file(content_type.as_deref()),
            None => file(guess_type(url)),
        };
    }
    if let Some(rest) = url.strip_prefix("data:") {
        // `re.search(r"data:\w+/\w{2,4};base64,(.*)", ...)`.
        let found = rest.split_once(";base64,").filter(|(mime, _)| {
            mime.split_once('/').is_some_and(|(kind, sub)| {
                let word = |c: char| c.is_alphanumeric() || c == '_';
                !kind.is_empty()
                    && kind.chars().all(word)
                    && (2..=4).contains(&sub.chars().count())
                    && sub.chars().all(word)
            })
        });
        let Some((_, data)) = found else {
            return invalid(
                provider,
                "Error in b64 encoded image. Must follow pattern: \
                 data:\\w+/\\w{2,4};base64,(.*)",
            );
        };
        let data = data.split('\n').next().unwrap_or_default();
        let mime = if url.starts_with("data:application/pdf;base64") {
            "application/pdf"
        } else {
            // `Image.from_bytes`: the format `PIL.Image.open` identifies.
            use base64::Engine as _;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(data)
                .map_err(|e| Error::InvalidInput(format!("{provider}: binascii.Error: {e}")))?;
            match pil_mime(&bytes) {
                Some(mime) => mime,
                None => {
                    return invalid(
                        provider,
                        "PIL.UnidentifiedImageError: cannot identify image file \
                         <_io.BytesIO object>",
                    );
                }
            }
        };
        return Ok(Part::Known(KnownPart::InlineData { mime_type: Some(mime), data }));
    }
    if is_url(url) {
        return file(Some(guess_type(url).unwrap_or("application/octet-stream")));
    }
    if std::path::Path::new(url).exists() {
        return invalid(
            provider,
            "Support for loading local files has been removed for security reasons. Please \
             pass in images as one of: Google Cloud Storage URI, b64 encoded image string \
             (data:image/...), or valid image url. ",
        );
    }
    invalid(
        provider,
        &format!(
            "Image string must be one of: Google Cloud Storage URI, b64 encoded image string \
             (data:image/...), or valid image url. Instead got '{url}'."
        ),
    )
}

/// The `PIL.Image.MIME` type of the format `PIL.Image.open` identifies from
/// the plugins' magic checks (`_accept`) of the formats with a MIME type:
/// PNG, JPEG, GIF, WebP, BMP / DIB, TIFF, ICO, JPEG 2000, PPM, ICNS, PCX,
/// PSD and AVIF.
fn pil_mime(bytes: &[u8]) -> Option<&'static str> {
    let at = |offset: usize, magic: &[u8]| bytes.get(offset..offset + magic.len()) == Some(magic);
    Some(if at(0, b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if at(0, b"\xff\xd8\xff") {
        "image/jpeg"
    } else if at(0, b"GIF87a") || at(0, b"GIF89a") {
        "image/gif"
    } else if at(0, b"RIFF")
        && at(8, b"WEBP")
        && (at(12, b"VP8 ") || at(12, b"VP8X") || at(12, b"VP8L"))
    {
        "image/webp"
    } else if at(0, b"BM") {
        "image/bmp"
    } else if at(0, b"MM\x00\x2a")
        || at(0, b"II\x2a\x00")
        || at(0, b"MM\x2a\x00")
        || at(0, b"II\x00\x2a")
        || at(0, b"MM\x00\x2b")
        || at(0, b"II\x2b\x00")
    {
        "image/tiff"
    } else if at(0, b"\x00\x00\x01\x00") {
        "image/x-icon"
    } else if at(0, b"\x00\x00\x00\x0cjP  \r\n\x87\n") || at(0, b"\xff\x4f\xff\x51") {
        "image/jp2"
    } else if bytes.len() >= 2 && bytes[0] == b'P' && b"0123456fy".contains(&bytes[1]) {
        "image/x-portable-anymap"
    } else if at(0, b"icns") {
        "image/icns"
    } else if at(0, b"\x0a") && bytes.get(1).is_some_and(|v| [0, 2, 3, 5].contains(v)) {
        "image/x-pcx"
    } else if at(0, b"8BPS") {
        "image/vnd.adobe.photoshop"
    } else if at(4, b"ftyp")
        && (at(8, b"avif") || at(8, b"avis") || at(8, b"mif1") || at(8, b"msf1"))
    {
        "image/avif"
    } else if bytes
        .get(..4)
        .and_then(|b| <[u8; 4]>::try_from(b).ok())
        .is_some_and(|b| [12, 40, 52, 56, 64, 108, 124].contains(&u32::from_le_bytes(b)))
    {
        // `BmpImagePlugin._dib_accept`: a bitmap without its file header.
        "image/bmp"
    } else {
        return None;
    })
}

/// The `gs://` URIs of the images `ChatVertexAI` loads with
/// `load_gapic_part` (image blocks and Chat Completions `image_url` blocks
/// of human messages), whose `contentType` it reads from GCS. Their types
/// go in [`Downloads`] as `(String::new(), content_type)` for
/// [`WireRequest::new_with_downloads`].
pub fn vertex_gcs_uris(messages: &[Message]) -> Vec<&str> {
    let mut uris = Vec::new();
    for message in messages {
        let Message::Human { content, .. } = message else { continue };
        for block in content {
            let url = match block {
                ContentBlock::Image(data) => data.url.as_deref(),
                ContentBlock::NonStandard { value, .. } if is_image_url_block(value) => {
                    value.get("image_url").and_then(|i| i.get("url")).and_then(Value::as_str)
                }
                _ => None,
            };
            if let Some(url) = url.filter(|u| u.starts_with("gs://"))
                && !uris.contains(&url)
            {
                uris.push(url);
            }
        }
    }
    uris
}

/// A Chat Completions image block, `{"type": "image_url", ...}`.
fn is_image_url_block(value: &Value) -> bool {
    value.get("type").and_then(Value::as_str) == Some("image_url")
}

/// The URL of a Chat Completions image block: `image_url` as a string, or
/// its `url`.
fn image_url_of<'a>(value: &'a Value, provider: &str) -> Result<&'a str> {
    match value.get("image_url") {
        Some(Value::String(url)) => Ok(url),
        Some(Value::Object(image)) => match image.get("url") {
            Some(Value::String(url)) => Ok(url),
            Some(_) => invalid(provider, "Media string must be a str."),
            None => invalid(
                provider,
                &format!(
                    "Unrecognized message image format: {}",
                    langchain_core::utils::python::repr_value(&value["image_url"])
                ),
            ),
        },
        Some(_) => invalid(provider, "Media string must be a str."),
        None => invalid(provider, "KeyError: 'image_url'"),
    }
}

/// `urlparse(url)` has a scheme and a netloc, `ImageBytesLoader._is_url`.
fn is_url(url: &str) -> bool {
    url.split_once("://").is_some_and(|(scheme, rest)| {
        scheme.starts_with(|c: char| c.is_ascii_alphabetic())
            && scheme.chars().all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c))
            && !rest.split(['/', '?', '#']).next().unwrap_or_default().is_empty()
    })
}

/// `ImageBytesLoader.load_part`: a `data:` URL as `inlineData`, a `gs://`
/// URI as `fileData`, an HTTP(S) URL downloaded ([`download_urls`]) and
/// inlined (as `fileData` without its bytes); local paths and anything else
/// are errors.
fn image_url_part<'a>(
    value: &'a Value,
    provider: &str,
    downloads: Option<&'a Downloads>,
) -> Result<Part<'a>> {
    use base64::Engine as _;
    let part = load_image_url(value, provider, downloads)?;
    // `extras["signature"]`, a base64 string, becomes the part's
    // `thought_signature` (bytes, sent as base64 again).
    let Some(Value::String(signature)) = value.get("extras").and_then(|e| e.get("signature"))
    else {
        return Ok(part);
    };
    let engine = base64::engine::general_purpose::STANDARD;
    let bytes = engine
        .decode(signature)
        .map_err(|e| Error::InvalidInput(format!("{provider}: binascii.Error: {e}")))?;
    Ok(match part {
        Part::Known(part) => {
            Part::Signed(SignedPart { part, thought_signature: engine.encode(bytes) })
        }
        other => other,
    })
}

/// `ImageBytesLoader.load_part` of an `image_url` block's URL.
fn load_image_url<'a>(
    value: &'a Value,
    provider: &str,
    downloads: Option<&'a Downloads>,
) -> Result<Part<'a>> {
    let url = image_url_of(value, provider)?;
    let inline = |data: &'a str, mime_type: Option<&'a str>| {
        Ok(Part::Known(KnownPart::InlineData { mime_type, data }))
    };
    if let Some(rest) = url.strip_prefix("data:") {
        // `re.search(r"data:([^;]+);base64,(.*)", ...)`.
        let found = rest
            .split_once(";base64,")
            .filter(|(mime, _)| !mime.is_empty() && !mime.contains(';'))
            .map(|(mime, data)| (mime, data.split('\n').next().unwrap_or_default()));
        let Some((mime, data)) = found else {
            let shown: String = url.chars().take(100).collect();
            return invalid(
                provider,
                &format!(
                    "Invalid base64 data URI format. Expected pattern: \
                     data:([^;]+);base64,(.*)\nExamples: data:image/jpeg;base64,... or \
                     data:application/pdf;base64,...\nGot: {shown}..."
                ),
            );
        };
        return inline(data, Some(mime).or_else(|| sniff_type(data)));
    }
    if url.starts_with("gs://") {
        return Ok(Part::Known(KnownPart::FileData { mime_type: guess_type(url), file_uri: url }));
    }
    if is_url(url) {
        if let Some((base64, sniffed)) = downloads.and_then(|downloads| downloads.get(url)) {
            return inline(base64, guess_type(url).or(sniffed.as_deref()));
        }
        return Ok(Part::Known(KnownPart::FileData { mime_type: guess_type(url), file_uri: url }));
    }
    if std::path::Path::new(url).exists() {
        return invalid(
            provider,
            "Loading from local files is no longer supported for security reasons. Please \
             specify media as Google Cloud Storage URI, base64 encoded data URI (e.g., \
             data:image/..., data:application/pdf;base64,...), or valid HTTP/HTTPS URL.",
        );
    }
    invalid(
        provider,
        &format!(
            "Media string must be one of: valid HTTP/HTTPS URL, base64 encoded data URI (e.g., \
             data:image/..., data:application/pdf;base64,...), or Google Cloud Storage URI \
             (gs://...). Instead got '{url}'."
        ),
    )
}

fn invalid<T>(provider: &str, message: &str) -> Result<T> {
    Err(Error::InvalidInput(format!("{provider}: {message}")))
}

/// An image, audio, video, file or plain-text block as a part.
///
/// For `google_genai`, as `ChatGoogleGenerativeAI` sends it: a file id, or a
/// URL Gemini fetches itself (`gs://`, YouTube, the Files API), goes as
/// `fileData`; base64 data as `inlineData`, its MIME type guessed from the
/// data when missing. Other URLs are downloaded, as LangChain does, and go
/// as `inlineData` (MIME type from the block, else the URL's extension,
/// else the bytes); without their bytes in `downloads` they go as
/// `fileData`. A `data:` URL is an error, as LangChain's `requests.get` of
/// it is (only Chat Completions `image_url` blocks take `data:` URLs).
///
/// For Vertex AI, as `ChatVertexAI` sends it: URLs as `fileData` (an image
/// `data:` URL as `inlineData`), base64 data as `inlineData`; a file id is an
/// error.
fn data_part<'a>(
    kind: &str,
    data: &'a DataContent,
    provider: &str,
    downloads: Option<&'a Downloads>,
) -> Result<Part<'a>> {
    let mime = data.mime_type.as_deref();
    let file = |file_uri: &'a str, mime_type: Option<&'a str>| {
        Ok(Part::Known(KnownPart::FileData { mime_type, file_uri }))
    };
    let inline = |data: &'a str, mime_type: Option<&'a str>| {
        Ok(Part::Known(KnownPart::InlineData { mime_type, data }))
    };
    if provider != crate::PROVIDER {
        // Vertex AI.
        if let Some(url) = &data.url {
            // An image URL goes through `convert_to_openai_image_block` and
            // `load_gapic_part`, as an `image_url` block does.
            if kind == "image" {
                return vertex_load_part(url, provider, downloads);
            }
            return file(url, mime.or_else(|| guess_type(url)));
        }
        if let Some(base64) = &data.base64 {
            return inline(base64, mime);
        }
        return invalid(provider, "source_type must be url or base64.");
    }
    if let Some(file_id) = &data.file_id {
        let mime =
            if kind == "file" { Some(mime.unwrap_or("application/octet-stream")) } else { mime };
        return file(file_id, mime);
    }
    if let Some(url) = &data.url {
        if provider_resolved(url) {
            return file(url, mime);
        }
        if url.starts_with("data:") {
            // `requests.get` of a `data:` URL raises `InvalidSchema`.
            return invalid(provider, &format!("No connection adapters were found for '{url}'"));
        }
        if let Some((base64, sniffed)) = downloads.and_then(|downloads| downloads.get(url.as_str()))
        {
            let mime = mime.or_else(|| guess_type(url)).or(sniffed.as_deref());
            return inline(base64, mime);
        }
        return file(url, mime.or_else(|| guess_type(url)));
    }
    if let Some(base64) = &data.base64 {
        return inline(base64, mime.or_else(|| sniff_type(base64)));
    }
    invalid(provider, "Data content block must contain 'url', 'base64', or 'data' field.")
}

/// Raw parts from an earlier reply carry thought signatures, which the API
/// needs back, so they win over the provider-neutral blocks.
fn model_parts<'a>(reply: &'a AiMessage, provider: &str) -> Vec<Part<'a>> {
    let replay: Vec<_> = reply
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Provider { provider: p, data } if p == provider => {
                data.get("parts")?.as_array()
            }
            _ => None,
        })
        .flatten()
        .map(Part::Raw)
        .collect();
    if !replay.is_empty() {
        return replay;
    }
    reply
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text: t, .. } => (!t.is_empty()).then(|| text(t)),
            ContentBlock::ToolCall(call) => Some(Part::Known(KnownPart::FunctionCall {
                name: &call.name,
                args: Cow::Borrowed(&call.args),
                id: wire_id(&call.id),
            })),
            // The arguments must be an object, so the broken text is wrapped in one.
            ContentBlock::InvalidToolCall { id, name, args, .. } => {
                Some(Part::Known(KnownPart::FunctionCall {
                    name,
                    args: Cow::Owned(json!({"INVALID_JSON": args})),
                    id: wire_id(id),
                }))
            }
            // Code execution, as LangChain's `_parse_chat_history` sends it
            // back; other server tools have no part to send.
            ContentBlock::ServerToolCall(call) if call.name == "code_interpreter" => {
                let field = |name: &str, default: &'static str| {
                    call.args
                        .get(name)
                        .and_then(Value::as_str)
                        .map_or(Cow::Borrowed(default), Cow::Borrowed)
                };
                Some(Part::Known(KnownPart::ExecutableCode {
                    language: field("language", "python"),
                    code: field("code", ""),
                }))
            }
            ContentBlock::ServerToolResult(result)
                if result
                    .extras
                    .get("block_type")
                    .is_none_or(|t| t.is_null() || t == "code_execution_result")
                    && result
                        .extras
                        .get("step_type")
                        .is_none_or(|t| t.is_null() || t == "code_execution_result") =>
            {
                let outcome = match result.extras.get("outcome") {
                    Some(Value::String(outcome)) => Cow::Borrowed(outcome.as_str()),
                    Some(Value::Number(n)) => Cow::Borrowed(match n.as_i64() {
                        Some(1) => "OUTCOME_OK",
                        Some(2) => "OUTCOME_FAILED",
                        _ => "OUTCOME_UNSPECIFIED",
                    }),
                    _ => Cow::Borrowed(match result.status {
                        langchain_core::messages::ServerToolStatus::Success => "OUTCOME_OK",
                        _ => "OUTCOME_FAILED",
                    }),
                };
                let output = match &result.output {
                    None => Cow::Borrowed(""),
                    Some(Value::String(text)) => Cow::Borrowed(text.as_str()),
                    Some(other) => Cow::Owned(other.to_string()),
                };
                Some(Part::Known(KnownPart::CodeExecutionResult { outcome, output }))
            }
            // Gemini has no refusal input part, so LangChain drops it.
            ContentBlock::Refusal(_) => None,
            _ => None,
        })
        .collect()
}

/// The parts of a tool result.
///
/// For `ChatGoogleGenerativeAI` (`_convert_tool_message_to_parts`), the
/// media of a multimodal result go into parts of their own before the
/// function response, which holds the other blocks. For `ChatVertexAI`
/// (`_parse_chat_history_gemini`), the function response holds the result
/// alone. Neither package reads the result's error status, so neither
/// does this.
fn tool_parts<'a>(
    result: &'a ToolMessage,
    provider: &str,
    downloads: Option<&'a Downloads>,
) -> Result<Vec<Part<'a>>> {
    if provider != crate::PROVIDER {
        return Ok(vec![function_response(result, vertex_response(result)?)]);
    }
    let mut parts = Vec::new();
    let response = if result.is_multimodal() {
        let mut other = Vec::new();
        for block in &result.content_blocks {
            match (block, block.data()) {
                (_, Some(data)) => {
                    parts.push(data_part(block.type_name(), data, provider, downloads)?);
                }
                // `is_openai_data_block`: an `image_url` with a string `url`.
                (ContentBlock::NonStandard { value, .. }, None)
                    if is_image_url_block(value) && value["image_url"]["url"].is_string() =>
                {
                    parts.push(image_url_part(value, provider, downloads)?);
                }
                (_, None) => other.push(block_value(block)?),
            }
        }
        let other = Value::Array(other);
        // A `$ref` anywhere: the blocks as `json.dumps` text.
        if contains_json_ref(&other) {
            Value::String(langchain_core::messages::python::python_json_dumps(&other))
        } else {
            other
        }
    } else {
        // `json.loads(content)`, else the text; text when it has a `$ref`,
        // which Gemini would resolve against the request's parts.
        match langchain_core::output_parsers::loads_strict(&result.content) {
            Ok(parsed) if !contains_json_ref(&parsed) => parsed,
            _ => Value::String(result.content.clone()),
        }
    };
    let response = match response {
        object if langchain_core::utils::python::is_dict(&object) => object,
        other => json!({"output": other}),
    };
    parts.push(function_response(result, response));
    Ok(parts)
}

/// `_contains_json_ref`: whether a `$ref` key is at any depth.
fn contains_json_ref(value: &Value) -> bool {
    match value {
        Value::Object(map) => map.contains_key("$ref") || map.values().any(contains_json_ref),
        Value::Array(items) => items.iter().any(contains_json_ref),
        _ => false,
    }
}

/// A block as the dict LangChain holds in a list `content`.
fn block_value(block: &ContentBlock) -> Result<Value> {
    serde_json::to_value(block).map_err(|e| Error::InvalidInput(e.to_string()))
}

/// `ChatVertexAI`'s response of a tool result: its JSON object, else
/// `{"content": text}`. Of a list, each item so; several are merged key by
/// key, their (text) values joined.
fn vertex_response(result: &ToolMessage) -> Result<Value> {
    // `_parse_content`.
    let parse = |value: Value| -> Value {
        match value {
            object @ Value::Object(_) => object,
            Value::String(text) => match langchain_core::output_parsers::loads_strict(&text) {
                Ok(object) if langchain_core::utils::python::is_dict(&object) => object,
                _ => json!({"content": text}),
            },
            other => json!({"content": other}),
        }
    };
    if !result.is_multimodal() {
        return Ok(parse(Value::String(result.content.clone())));
    }
    let mut parsed = Vec::new();
    for block in &result.content_blocks {
        parsed.push(parse(block_value(block)?));
    }
    match parsed.len() {
        0 => Ok(json!({"content": ""})),
        1 => Ok(parsed.swap_remove(0)),
        _ => {
            let mut merged: Map<String, Value> = Map::new();
            for piece in parsed {
                let Value::Object(piece) = piece else { continue };
                for (key, value) in piece {
                    let Value::String(text) = value else {
                        // `"".join(...)` of a value that is not a string.
                        return Err(Error::InvalidInput(format!(
                            "sequence item: expected str instance, got {value} for key {key:?}"
                        )));
                    };
                    match merged.get_mut(&key) {
                        Some(Value::String(joined)) => joined.push_str(&text),
                        _ => {
                            merged.insert(key, Value::String(text));
                        }
                    }
                }
            }
            tracing::warn!(
                "Expected content to be a str, got a list with > 1 element.Merging values together"
            );
            Ok(Value::Object(merged))
        }
    }
}

fn function_response<'a>(result: &'a ToolMessage, response: Value) -> Part<'a> {
    Part::Known(KnownPart::FunctionResponse {
        name: &result.name,
        id: wire_id(&result.tool_call_id),
        response,
    })
}

fn wire_id(id: &str) -> Option<&str> {
    (!id.is_empty() && !id.starts_with(GENERATED_ID_PREFIX)).then_some(id)
}

/// The MIME type of a file from its extension, as Python's
/// `mimetypes.guess_type` gives it for common media (and HEIC/HEIF images).
fn guess_type(url: &str) -> Option<&'static str> {
    let path = url.split(['?', '#']).next()?;
    let (_, extension) = path.rsplit_once('.')?;
    Some(match extension.to_ascii_lowercase().as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "heic" => "image/heic",
        "heif" => "image/heif",
        "pdf" => "application/pdf",
        "txt" => "text/plain",
        "html" | "htm" => "text/html",
        "csv" => "text/csv",
        "json" => "application/json",
        "mp3" => "audio/mpeg",
        "wav" => "audio/x-wav",
        "aac" => "audio/aac",
        "ogg" => "audio/ogg",
        "flac" => "audio/flac",
        "mp4" => "video/mp4",
        "mpeg" | "mpg" => "video/mpeg",
        "mov" => "video/quicktime",
        "webm" => "video/webm",
        "avi" => "video/x-msvideo",
        _ => return None,
    })
}

/// The MIME type of base64 data from its first bytes, as the `filetype`
/// package LangChain uses guesses it for common media.
fn sniff_type(base64: &str) -> Option<&'static str> {
    let head = decode_prefix(base64);
    let at = |offset: usize, magic: &[u8]| head.get(offset..offset + magic.len()) == Some(magic);
    Some(if at(0, b"\x89PNG") {
        "image/png"
    } else if at(0, b"\xff\xd8\xff") {
        "image/jpeg"
    } else if at(0, b"GIF8") {
        "image/gif"
    } else if at(0, b"RIFF") && at(8, b"WEBP") {
        "image/webp"
    } else if at(0, b"RIFF") && at(8, b"WAVE") {
        "audio/x-wav"
    } else if at(0, b"%PDF") {
        "application/pdf"
    } else if at(0, b"ID3") {
        "audio/mpeg"
    } else if at(0, b"OggS") {
        "audio/ogg"
    } else if at(0, b"fLaC") {
        "audio/x-flac"
    } else if at(4, b"ftyp") {
        "video/mp4"
    } else if at(0, b"\x1a\x45\xdf\xa3") {
        "video/webm"
    } else {
        return None;
    })
}

/// The first 12 bytes of base64 data (fewer if it is shorter or invalid).
fn decode_prefix(base64: &str) -> Vec<u8> {
    let value = |c: u8| match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    };
    let mut out = Vec::with_capacity(12);
    let mut bits: u32 = 0;
    let mut count = 0;
    for c in base64.bytes().take(16) {
        let Some(v) = value(c) else { break };
        bits = (bits << 6) | u32::from(v);
        count += 6;
        if count >= 8 {
            count -= 8;
            out.push(((bits >> count) & 0xff) as u8);
        }
    }
    out
}

/// The bytes of downloaded URLs, as base64, with the MIME type the bytes
/// show (`filetype.guess`), by URL.
pub type Downloads = std::collections::HashMap<String, (String, Option<String>)>;

/// Downloads the URLs of data blocks that `ChatGoogleGenerativeAI` fetches
/// itself (`ImageBytesLoader._bytes_from_url`): those of human and tool
/// messages that are not a file id, a `data:` URL, or a URL Gemini fetches
/// (`gs://`, `files/`, YouTube, the Files API), and the HTTP(S) URLs of
/// Chat Completions `image_url` blocks. They are fetched one by one, as
/// `requests.get` with `raise_for_status`.
pub async fn download_urls(
    messages: &[Message],
    config: &langchain_http::HttpConfig,
) -> Result<Downloads> {
    use base64::Engine as _;
    let mut downloads = Downloads::new();
    let blocks = messages.iter().flat_map(|message| match message {
        Message::Human { content, .. } => content.iter().collect::<Vec<_>>(),
        Message::Tool(result) if result.is_multimodal() => result.content_blocks.iter().collect(),
        _ => Vec::new(),
    });
    for block in blocks {
        if let ContentBlock::NonStandard { value, .. } = block
            && is_image_url_block(value)
        {
            let Ok(url) = image_url_of(value, crate::PROVIDER) else { continue };
            if url.starts_with("data:")
                || url.starts_with("gs://")
                || !is_url(url)
                || downloads.contains_key(url)
            {
                continue;
            }
            let bytes = langchain_http::download(url, config).await?;
            let base64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
            let sniffed = sniff_type(&base64).map(str::to_owned);
            downloads.insert(url.to_owned(), (base64, sniffed));
            continue;
        }
        let Some(data) = block.data() else { continue };
        let Some(url) = data.url.as_deref() else { continue };
        if data.file_id.is_some()
            || provider_resolved(url)
            || url.starts_with("data:")
            || downloads.contains_key(url)
        {
            continue;
        }
        let bytes = langchain_http::download(url, config).await?;
        let base64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
        let sniffed = sniff_type(&base64).map(str::to_owned);
        downloads.insert(url.to_owned(), (base64, sniffed));
    }
    Ok(downloads)
}
#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn vertex_tool_responses_are_langchain_payloads() {
        let text = |content: &str| ToolMessage::new("c", "t", content);
        assert_eq!(vertex_response(&text(r#"{"a": 1}"#)).unwrap(), json!({"a": 1}));
        assert_eq!(vertex_response(&text("2")).unwrap(), json!({"content": "2"}));
        // `json.loads` takes `NaN` too.
        assert_eq!(
            vertex_response(&text(r#"{"a": NaN}"#)).unwrap(),
            json!({"a": {"$python_float": "NaN"}})
        );
        assert_eq!(vertex_response(&text("NaN")).unwrap(), json!({"content": "NaN"}));
        assert_eq!(vertex_response(&text("hi")).unwrap(), json!({"content": "hi"}));
        // One block: its dict; several: merged key by key, values joined.
        let blocks = |texts: &[&str]| {
            text("").with_blocks(texts.iter().map(|t| ContentBlock::text(*t)).collect())
        };
        assert_eq!(vertex_response(&blocks(&["a"])).unwrap(), json!({"type": "text", "text": "a"}));
        assert_eq!(
            vertex_response(&blocks(&["a", "b"])).unwrap(),
            json!({"type": "texttext", "text": "ab"})
        );
        // Neither package reads the error status.
        let mut failed = text("boom");
        failed.is_error = true;
        assert_eq!(vertex_response(&failed).unwrap(), json!({"content": "boom"}));
    }
}
