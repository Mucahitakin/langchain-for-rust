//! Choosing a chat model by name, LangChain's `init_chat_model`: a fixed
//! model (`init_chat_model("openai:gpt-5")`), or a configurable one whose
//! model and parameters come from each request's `configurable` map.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::language_models::{
    ChatRequest, ChunkStream, DisableStreaming, ModelProfile, StructuredOutputStyle, WithDefaults,
    WithProfile,
};
use langchain_core::rate_limiters::{RateLimited, RateLimiter};
use langchain_core::utils::python::{repr_str, repr_value};
use langchain_core::{AiMessage, ChatModel, Error, Result, SecretString};
use langchain_http::HttpConfig;
use serde_json::{Map, Value};

/// A provider that [`init_chat_model`] can build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Provider {
    /// `openai`, key from `OPENAI_API_KEY`.
    OpenAi,
    /// `anthropic`, key from `ANTHROPIC_API_KEY`.
    Anthropic,
    /// `cohere`, key from `CO_API_KEY` or `COHERE_API_KEY`.
    Cohere,
    /// `ollama`, served on this machine.
    Ollama,
    /// `google_genai`, key from `GOOGLE_API_KEY` or `GEMINI_API_KEY`.
    GoogleGenAi,
    /// `google_vertexai`: Gemini on Vertex AI with Application Default
    /// Credentials (`GOOGLE_APPLICATION_CREDENTIALS`, the gcloud login, or
    /// the metadata server), the project from `GOOGLE_CLOUD_PROJECT` and the
    /// location from `GOOGLE_CLOUD_LOCATION` (default `us-central1`).
    GoogleVertexAi,
    /// `mistralai`, key from `MISTRAL_API_KEY`.
    MistralAi,
    /// `groq`, key from `GROQ_API_KEY`.
    Groq,
    /// `xai`, key from `XAI_API_KEY`.
    Xai,
    /// `deepseek`, key from `DEEPSEEK_API_KEY`.
    DeepSeek,
    /// `openrouter`, key from `OPENROUTER_API_KEY`.
    OpenRouter,
    /// `azure_openai`. The model name is the deployment name; the key comes
    /// from `AZURE_OPENAI_API_KEY`, the endpoint from `AZURE_OPENAI_ENDPOINT`
    /// (or `AZURE_OPENAI_API_INSTANCE_NAME`), and `AZURE_OPENAI_API_VERSION`
    /// selects the versioned API (the v1 API without it). Part of the
    /// `openai` feature.
    AzureOpenAi,
    /// `fireworks`, key from `FIREWORKS_API_KEY`. Part of `community`.
    Fireworks,
    /// `together`, key from `TOGETHER_API_KEY`. Part of `community`.
    Together,
    /// `perplexity`, key from `PERPLEXITY_API_KEY`. Part of `community`.
    Perplexity,
    /// `deepinfra`, token from `DEEPINFRA_API_TOKEN`. Part of `community`;
    /// not a LangChain `init_chat_model` provider.
    DeepInfra,
    /// `moonshot`, international API, key from `MOONSHOT_API_KEY`. Part of
    /// `community`; not a LangChain `init_chat_model` provider.
    Moonshot,
    /// `novita`, key from `NOVITA_API_KEY`. Part of `community`; not a
    /// LangChain `init_chat_model` provider.
    Novita,
    /// `baseten`, key from `BASETEN_API_KEY`. Part of `community`.
    Baseten,
    /// `llamacpp`: `llama-server` on this machine at port 8080, without a
    /// key. Part of `community`; not a LangChain `init_chat_model` provider.
    LlamaCpp,
    /// `huggingface`: Inference Providers, token from `HF_TOKEN` (or
    /// `HUGGINGFACEHUB_API_TOKEN`, `HUGGINGFACEHUB_API_KEY`). Model names may
    /// keep a `:provider` suffix. Part of `community`.
    HuggingFace,
    /// `ibm`: watsonx.ai at `url` (else `WATSONX_URL`) in `project_id` (else
    /// `WATSONX_PROJECT_ID`) or `space_id` (else `WATSONX_SPACE_ID`): an API key
    /// (`WATSONX_API_KEY`) or token (`WATSONX_TOKEN`) on IBM Cloud, and on
    /// Cloud Pak for Data a user with a password or API key. Part of `community`.
    Ibm,
    /// `writer`, key from `WRITER_API_KEY`. Part of `community`; not a
    /// LangChain `init_chat_model` provider.
    Writer,
    /// `replicate`, token from `REPLICATE_API_TOKEN`; the model is
    /// `owner/name` or `owner/name:version`. Part of `community`; not a
    /// LangChain `init_chat_model` provider.
    Replicate,
    /// `google_anthropic_vertex`: Claude on Vertex AI (`ChatAnthropicVertex`),
    /// with Application Default Credentials (or `credentials`), `project`
    /// and `location` as for `google_vertexai`. Feature
    /// `google-anthropic-vertex`.
    GoogleAnthropicVertex,
    /// `nvidia`: `ChatNVIDIA`, key from `NVIDIA_API_KEY`. Part of `community`.
    Nvidia,
    /// `litellm`: a LiteLLM proxy (`LITELLM_API_BASE`, key from
    /// `LITELLM_API_KEY`); the in-process `litellm` library of Python's
    /// `ChatLiteLLM` is not available. Part of `community`.
    LiteLlm,
    /// `bedrock_converse`: `ChatBedrockConverse`, with a Bedrock API key
    /// (`api_key` or `AWS_BEARER_TOKEN_BEDROCK`), explicit access keys, or
    /// botocore's default credential chain (`credentials_profile_name`).
    /// Feature `aws`.
    BedrockConverse,
    /// `bedrock`: `ChatBedrock` (InvokeModel), with the arguments of
    /// `bedrock_converse`. Feature `aws`.
    Bedrock,
}

/// Every provider, in the order of their keys.
const PROVIDERS: [Provider; 29] = [
    Provider::Anthropic,
    Provider::BedrockConverse,
    Provider::Bedrock,
    Provider::GoogleAnthropicVertex,
    Provider::Nvidia,
    Provider::LiteLlm,
    Provider::AzureOpenAi,
    Provider::Baseten,
    Provider::Cohere,
    Provider::DeepInfra,
    Provider::DeepSeek,
    Provider::Fireworks,
    Provider::GoogleGenAi,
    Provider::GoogleVertexAi,
    Provider::Groq,
    Provider::HuggingFace,
    Provider::Ibm,
    Provider::LlamaCpp,
    Provider::MistralAi,
    Provider::Moonshot,
    Provider::Novita,
    Provider::Ollama,
    Provider::OpenAi,
    Provider::OpenRouter,
    Provider::Perplexity,
    Provider::Replicate,
    Provider::Together,
    Provider::Writer,
    Provider::Xai,
];

/// Providers of LangChain's `_BUILTIN_PROVIDERS` without an integration in
/// this workspace.
const PYTHON_ONLY_PROVIDERS: [&str; 7] = [
    "anthropic_bedrock",
    "azure_ai",
    "bedrock_mantle_anthropic",
    "bedrock_mantle_openai",
    "langsmith",
    "meta",
    "upstage",
];

impl Provider {
    /// The provider's key, as in `"openai:gpt-5"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Anthropic => "anthropic",
            Self::Cohere => "cohere",
            Self::Ollama => "ollama",
            Self::GoogleGenAi => "google_genai",
            Self::GoogleVertexAi => "google_vertexai",
            Self::MistralAi => "mistralai",
            Self::Groq => "groq",
            Self::Xai => "xai",
            Self::DeepSeek => "deepseek",
            Self::OpenRouter => "openrouter",
            Self::AzureOpenAi => "azure_openai",
            Self::Fireworks => "fireworks",
            Self::Together => "together",
            Self::Perplexity => "perplexity",
            Self::DeepInfra => "deepinfra",
            Self::Moonshot => "moonshot",
            Self::Novita => "novita",
            Self::Baseten => "baseten",
            Self::LlamaCpp => "llamacpp",
            Self::HuggingFace => "huggingface",
            Self::Ibm => "ibm",
            Self::Writer => "writer",
            Self::Replicate => "replicate",
            Self::GoogleAnthropicVertex => "google_anthropic_vertex",
            Self::Nvidia => "nvidia",
            Self::LiteLlm => "litellm",
            Self::BedrockConverse => "bedrock_converse",
            Self::Bedrock => "bedrock",
        }
    }

    /// The provider with this key, after LangChain's normalization of an
    /// explicit `model_provider` (`-` becomes `_`, lowercase): `openai`,
    /// `google_genai`, `azure-openai`, ...
    pub fn parse(name: &str) -> Option<Self> {
        let name = name.replace('-', "_").to_lowercase();
        PROVIDERS.into_iter().find(|provider| provider.as_str() == name)
    }

    /// The provider LangChain infers from a model name, as `claude-…` is
    /// Anthropic; see [`infer_model_provider`].
    pub fn infer(model: &str) -> Option<Self> {
        infer_model_provider(model).and_then(Self::parse)
    }

    /// The feature that compiles this provider in.
    pub fn feature(self) -> &'static str {
        match self {
            Self::OpenAi | Self::AzureOpenAi => "openai",
            Self::Anthropic => "anthropic",
            Self::Cohere => "cohere",
            Self::Ollama => "ollama",
            Self::GoogleGenAi => "google-genai",
            Self::GoogleVertexAi => "google-vertexai",
            Self::MistralAi => "mistralai",
            Self::Groq => "groq",
            Self::Xai => "xai",
            Self::DeepSeek => "deepseek",
            Self::OpenRouter => "openrouter",
            Self::Fireworks
            | Self::Together
            | Self::Perplexity
            | Self::DeepInfra
            | Self::Moonshot
            | Self::Novita
            | Self::Baseten
            | Self::LlamaCpp
            | Self::HuggingFace
            | Self::Ibm
            | Self::Writer
            | Self::Replicate
            | Self::Nvidia
            | Self::LiteLlm => "community",
            Self::GoogleAnthropicVertex => "google-anthropic-vertex",
            Self::BedrockConverse | Self::Bedrock => "aws",
        }
    }
}

/// Whether `prefix` is a provider key LangChain splits `"prefix:model"` on:
/// one of [`Provider`]'s or of the providers this workspace lacks.
fn is_provider_key(prefix: &str) -> bool {
    PROVIDERS.iter().any(|p| p.as_str() == prefix) || PYTHON_ONLY_PROVIDERS.contains(&prefix)
}

/// Providers of this workspace that are not in LangChain's
/// `_BUILTIN_PROVIDERS`.
const RUST_ONLY_PROVIDERS: [Provider; 6] = [
    Provider::DeepInfra,
    Provider::LlamaCpp,
    Provider::Moonshot,
    Provider::Novita,
    Provider::Replicate,
    Provider::Writer,
];

/// The keys listed in errors: LangChain's `sorted(_BUILTIN_PROVIDERS)`, as
/// Python lists them (its `_BUILTIN_PROVIDERS` is in sorted order).
fn provider_keys() -> String {
    let mut keys: Vec<&str> = PROVIDERS
        .iter()
        .filter(|p| !RUST_ONLY_PROVIDERS.contains(p))
        .map(|p| p.as_str())
        .chain(PYTHON_ONLY_PROVIDERS)
        .collect();
    keys.sort_unstable();
    keys.join(", ")
}

/// LangChain's `_attempt_infer_model_provider`: the provider key of a bare
/// model name, from its prefix (case-insensitive). `gemini…` gives
/// `google_vertexai`, as in LangChain; `amazon.`, `anthropic.` and `meta.`
/// give `bedrock` and `solar…` gives `upstage`, which have no integration
/// here.
pub fn infer_model_provider(model: &str) -> Option<&'static str> {
    let model = model.to_lowercase();
    let starts = |prefixes: &[&str]| prefixes.iter().any(|p| model.starts_with(p));
    if starts(&["gpt-", "o1", "o3", "chatgpt", "text-davinci"]) {
        Some("openai")
    } else if starts(&["claude"]) {
        Some("anthropic")
    } else if starts(&["command"]) {
        Some("cohere")
    } else if starts(&["accounts/fireworks"]) {
        Some("fireworks")
    } else if starts(&["gemini"]) {
        Some("google_vertexai")
    } else if starts(&["amazon.", "anthropic.", "meta."]) {
        Some("bedrock")
    } else if starts(&["mistral", "mixtral"]) {
        Some("mistralai")
    } else if starts(&["deepseek"]) {
        Some("deepseek")
    } else if starts(&["grok"]) {
        Some("xai")
    } else if starts(&["sonar"]) {
        Some("perplexity")
    } else if starts(&["solar"]) {
        Some("upstage")
    } else {
        None
    }
}

/// LangChain's `_parse_model`: the model name and the provider key. Without
/// an explicit provider, `"provider:model"` is split when `provider` is a
/// provider key, and otherwise the provider is inferred from the name. The
/// key is normalized (`-` becomes `_`, lowercase).
pub fn parse_model(model: &str, model_provider: Option<&str>) -> Result<(String, String)> {
    let mut model = model.to_owned();
    let mut provider = model_provider.filter(|p| !p.is_empty()).map(str::to_owned);
    if provider.is_none()
        && let Some((prefix, rest)) = model.split_once(':')
        && is_provider_key(prefix)
    {
        provider = Some(prefix.to_owned());
        model = rest.to_owned();
    }
    let provider = match provider {
        Some(provider) => provider,
        None => infer_model_provider(&model)
            .inspect(|inferred| {
                if *inferred == "google_vertexai" {
                    // Python's `DeprecationWarning`, word for word.
                    tracing::warn!(
                        "Inferred `model_provider='google_vertexai'` from {}. This default will \
                         change to 'google_genai' in the next major release.To keep current \
                         behavior, pass `model_provider='google_vertexai'` (or use the prefix \
                         form, e.g. 'google_vertexai:{model}'); for AI Studio / Gemini API, use \
                         'google_genai' instead.",
                        repr_str(&model)
                    );
                }
            })
            .map(str::to_owned)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "Unable to infer model provider for model={}. Please specify 'model_provider' \
                 directly.\n\nSupported providers: {}\n\nFor help with specific providers, see: \
                 https://docs.langchain.com/oss/python/integrations/providers",
                    repr_str(&model),
                    provider_keys()
                ))
            })?,
    };
    Ok((model, provider.replace('-', "_").to_lowercase()))
}

/// The [`Provider`] of a key from [`parse_model`]: [`Error::Config`] for a
/// LangChain provider without an integration here, and
/// [`Error::InvalidInput`] for an unknown one.
fn resolve_provider(key: &str) -> Result<Provider> {
    if let Some(provider) = Provider::parse(key) {
        return Ok(provider);
    }
    if PYTHON_ONLY_PROVIDERS.contains(&key) {
        return Err(Error::Config(format!(
            "provider '{key}' has no Rust integration; supported model providers are: {}",
            provider_keys()
        )));
    }
    Err(Error::InvalidInput(format!(
        "Unsupported provider={}.\n\nSupported model providers are: {}",
        repr_str(key),
        provider_keys()
    )))
}

/// Splits `"provider:model"`, or infers the provider of a bare model name,
/// as [`parse_model`] does, and resolves the provider.
pub fn parse_model_name(name: &str) -> Result<(Provider, String)> {
    let (model, provider) = parse_model(name, None)?;
    Ok((resolve_provider(&provider)?, model))
}

/// Creates a chat model from `"provider:model"`, such as
/// `"anthropic:claude-sonnet-5-5"` or `"ollama:llama3"`. A bare model name
/// works when its provider can be inferred, as with `"gpt-5"`. For the
/// other arguments of LangChain's `init_chat_model`, use [`InitChatModel`].
///
/// Keys come from the provider's environment variable (see [`Provider`]).
/// The provider must be compiled in with its feature; otherwise this returns
/// [`Error::Config`] naming the feature.
pub fn init_chat_model(name: &str) -> Result<Arc<dyn ChatModel>> {
    InitChatModel::new(name).build()
}

/// [`init_chat_model`] with `profile=`: the model's
/// [profile](ChatModel::profile) is `profile` instead of its provider's data.
pub fn init_chat_model_with_profile(
    name: &str,
    profile: ModelProfile,
) -> Result<Arc<dyn ChatModel>> {
    InitChatModel::new(name).profile(profile).build()
}

/// Which parameters of a [`ConfigurableModel`] a request may set, LangChain's
/// `configurable_fields`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigurableFields {
    /// `"any"`: every parameter, including `api_key` and `base_url`.
    Any,
    /// These parameters, named without the config prefix, such as
    /// `["model", "model_provider", "temperature"]`.
    Fields(Vec<String>),
}

impl ConfigurableFields {
    fn allows(&self, name: &str) -> bool {
        match self {
            Self::Any => true,
            Self::Fields(fields) => fields.iter().any(|field| field == name),
        }
    }
}

/// LangChain's `init_chat_model` with its arguments. Parameters are kept as
/// JSON values, as LangChain's keyword arguments, so that a configurable
/// model can take them from a request's `configurable` map.
///
/// The standard parameters are `temperature`, `max_tokens`, `stop`,
/// `timeout` (seconds), `max_retries`, `api_key`, `base_url`,
/// `reasoning_effort`, `logprobs`, `top_logprobs`, `parallel_tool_calls`
/// and `disable_streaming`, also under the names and aliases the provider's
/// LangChain class gives them (`openai_api_key`, `request_timeout`, ...).
/// Other [`kwarg`](Self::kwarg)s are treated as the class's `build_extra`
/// treats them: a field the class sends in the request body (such as
/// `top_p`) is sent under its body name, `extra_body` is merged into the
/// body, `model_kwargs` is merged into the body with the arguments the class
/// does not declare (an argument also in `model_kwargs` is
/// `Found {name} supplied twice.`), and a declared field inside
/// `model_kwargs` is taken out of it or refused, as the class does. Other
/// declared arguments configure the class's client: those with an
/// equivalent here are applied (`organization` as the `OpenAI-Organization`
/// header, `azure_endpoint`, ...) and the others are refused. Only the
/// providers with OpenAI's API send body fields; the others refuse them.
#[derive(Clone, Default)]
pub struct InitChatModel {
    kwargs: Map<String, Value>,
    configurable_fields: Option<ConfigurableFields>,
    config_prefix: Option<String>,
    api_key: Option<SecretString>,
    rate_limiter: Option<Arc<dyn RateLimiter>>,
    profile: Option<ModelProfile>,
    #[cfg(feature = "google-vertexai")]
    google_credentials: Option<langchain_google_vertexai::GoogleCredentials>,
}

impl InitChatModel {
    /// For `model`, `"provider:model"` or a bare model name.
    pub fn new(model: impl Into<String>) -> Self {
        Self::default().kwarg("model", Value::String(model.into()))
    }

    /// Without a model: the model comes from each request, as with LangChain's
    /// `init_chat_model()` without arguments.
    pub fn configurable() -> Self {
        Self::default()
    }

    /// `model_provider=`, the provider key, such as `"openai"`.
    pub fn model_provider(self, provider: impl Into<String>) -> Self {
        self.kwarg("model_provider", Value::String(provider.into()))
    }

    /// `temperature=`.
    pub fn temperature(self, temperature: f32) -> Self {
        self.kwarg("temperature", Value::from(f64::from(temperature)))
    }

    /// `max_tokens=`.
    pub fn max_tokens(self, max_tokens: u32) -> Self {
        self.kwarg("max_tokens", Value::from(max_tokens))
    }

    /// `stop=`.
    pub fn stop(self, stop: Vec<String>) -> Self {
        self.kwarg("stop", Value::from(stop))
    }

    /// `timeout=`, the time each HTTP request may take.
    pub fn timeout(self, timeout: Duration) -> Self {
        self.kwarg("timeout", Value::from(timeout.as_secs_f64()))
    }

    /// `max_retries=`, retries after the first attempt.
    pub fn max_retries(self, max_retries: u32) -> Self {
        self.kwarg("max_retries", Value::from(max_retries))
    }

    /// `api_key=`, instead of the provider's environment variable.
    pub fn api_key(mut self, api_key: SecretString) -> Self {
        self.api_key = Some(api_key);
        self
    }

    /// `base_url=`, instead of the provider's endpoint.
    pub fn base_url(self, base_url: impl Into<String>) -> Self {
        self.kwarg("base_url", Value::String(base_url.into()))
    }

    /// `reasoning_effort=`.
    pub fn reasoning_effort(self, effort: impl Into<String>) -> Self {
        self.kwarg("reasoning_effort", Value::String(effort.into()))
    }

    /// `disable_streaming=`.
    pub fn disable_streaming(self, disable: DisableStreaming) -> Self {
        let value = match disable {
            DisableStreaming::No => Value::Bool(false),
            DisableStreaming::Yes => Value::Bool(true),
            DisableStreaming::ToolCalling => Value::String("tool_calling".into()),
        };
        self.kwarg("disable_streaming", value)
    }

    /// `rate_limiter=`, waited for before each request.
    pub fn rate_limiter(mut self, limiter: Arc<dyn RateLimiter>) -> Self {
        self.rate_limiter = Some(limiter);
        self
    }

    /// `credentials=` of `ChatVertexAI`, instead of Application Default
    /// Credentials.
    #[cfg(feature = "google-vertexai")]
    pub fn google_credentials(
        mut self,
        credentials: langchain_google_vertexai::GoogleCredentials,
    ) -> Self {
        self.google_credentials = Some(credentials);
        self
    }

    /// `profile=`, the model's [profile](ChatModel::profile) instead of its
    /// provider's data.
    pub fn profile(mut self, profile: ModelProfile) -> Self {
        self.profile = Some(profile);
        self
    }

    /// Any other keyword argument; see the type's documentation.
    pub fn kwarg(mut self, name: impl Into<String>, value: Value) -> Self {
        self.kwargs.insert(name.into(), value);
        self
    }

    /// `configurable_fields=`.
    pub fn configurable_fields(mut self, fields: ConfigurableFields) -> Self {
        self.configurable_fields = Some(fields);
        self
    }

    /// `config_prefix=`: configurable parameters are read from
    /// `"{prefix}_{param}"` keys.
    pub fn config_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.config_prefix = Some(prefix.into());
        self
    }

    /// The model. As in LangChain, it is a [`ConfigurableModel`] when there
    /// are configurable fields, which is when they are given or when no model
    /// is (then `model` and `model_provider` are configurable).
    pub fn build(self) -> Result<Arc<dyn ChatModel>> {
        match self.effective_fields() {
            None => Ok(build(&self.kwargs, self.api_key.as_ref(), &self.extras())?),
            Some(fields) => {
                let model = self.into_configurable(fields);
                Ok(Arc::new(model))
            }
        }
    }

    /// The model as a [`ConfigurableModel`], whatever the configurable fields
    /// (none when none are given and a model is).
    pub fn build_configurable(self) -> ConfigurableModel {
        let fields =
            self.effective_fields().unwrap_or_else(|| ConfigurableFields::Fields(Vec::new()));
        self.into_configurable(fields)
    }

    /// LangChain's rules: no model and no fields make `model` and
    /// `model_provider` configurable; an empty list is no fields.
    fn effective_fields(&self) -> Option<ConfigurableFields> {
        let fields = self
            .configurable_fields
            .clone()
            .filter(|f| !matches!(f, ConfigurableFields::Fields(list) if list.is_empty()));
        let has_model = self.kwargs.get("model").is_some_and(is_truthy);
        match fields {
            None if !has_model => {
                Some(ConfigurableFields::Fields(vec!["model".into(), "model_provider".into()]))
            }
            fields => fields,
        }
    }

    fn extras(&self) -> Extras {
        Extras {
            rate_limiter: self.rate_limiter.clone(),
            profile: self.profile.clone(),
            #[cfg(feature = "google-vertexai")]
            google_credentials: self.google_credentials.clone(),
        }
    }

    fn into_configurable(self, fields: ConfigurableFields) -> ConfigurableModel {
        let extras = self.extras();
        let prefix = self.config_prefix.unwrap_or_default();
        let config_prefix = if !prefix.is_empty() && !prefix.ends_with('_') {
            format!("{prefix}_")
        } else {
            prefix
        };
        let mut default_config = self.kwargs;
        default_config.retain(|_, value| !value.is_null());
        // Python: `if model: kwargs["model"] = model` and the same for
        // `model_provider`, so that a falsy one is left out.
        for name in ["model", "model_provider"] {
            if default_config.get(name).is_some_and(|value| !is_truthy(value)) {
                default_config.remove(name);
            }
        }
        ConfigurableModel {
            default_config,
            configurable_fields: fields,
            config_prefix,
            api_key: self.api_key,
            bound_configurable: Map::new(),
            extras,
        }
    }
}

/// The arguments that are not JSON values.
#[derive(Clone, Default)]
struct Extras {
    rate_limiter: Option<Arc<dyn RateLimiter>>,
    profile: Option<ModelProfile>,
    #[cfg(feature = "google-vertexai")]
    google_credentials: Option<langchain_google_vertexai::GoogleCredentials>,
}

/// A chat model chosen per request, LangChain's `_ConfigurableModel`: its
/// parameters are the defaults given to [`InitChatModel`], overridden by the
/// request's [`configurable`](ChatRequest::configurable) keys that start with
/// the config prefix (stripped) and name a configurable field. The model is
/// built for each request.
#[derive(Clone)]
pub struct ConfigurableModel {
    default_config: Map<String, Value>,
    configurable_fields: ConfigurableFields,
    config_prefix: String,
    api_key: Option<SecretString>,
    /// The `configurable` keys a [`with_config`](Self::with_config) did not
    /// use as parameters, Python's queued `with_config(config=remaining)`:
    /// given to the model with each request, under the request's own keys.
    bound_configurable: Map<String, Value>,
    extras: Extras,
}

impl ConfigurableModel {
    /// The parameters given when the model was made.
    pub fn default_config(&self) -> &Map<String, Value> {
        &self.default_config
    }

    /// The configurable fields.
    pub fn configurable_fields(&self) -> &ConfigurableFields {
        &self.configurable_fields
    }

    /// The config prefix, with its trailing `_`.
    pub fn config_prefix(&self) -> &str {
        &self.config_prefix
    }

    /// LangChain's `_model_params`: the parameters `configurable` sets.
    pub fn model_params(&self, configurable: &Map<String, Value>) -> Map<String, Value> {
        configurable
            .iter()
            .filter_map(|(key, value)| {
                let name = key.strip_prefix(self.config_prefix.as_str())?;
                self.configurable_fields.allows(name).then(|| (name.to_owned(), value.clone()))
            })
            .collect()
    }

    /// LangChain's `with_config(configurable=...)`: a model whose defaults
    /// include what `configurable` sets. The other keys are kept, as Python
    /// queues them as a `with_config` of the model it builds: each request
    /// gives them to the model, its own keys winning (see
    /// [`bound_configurable`](Self::bound_configurable)).
    #[must_use]
    pub fn with_config(&self, configurable: &Map<String, Value>) -> Self {
        let mut model = self.clone();
        let params = self.model_params(configurable);
        let remaining = configurable.iter().filter(|(key, _)| {
            let name = key.strip_prefix(self.config_prefix.as_str()).unwrap_or(key);
            !params.contains_key(name)
        });
        for (key, value) in remaining {
            model.bound_configurable.insert(key.clone(), value.clone());
        }
        model.default_config.extend(params);
        model
    }

    /// The `configurable` keys earlier [`with_config`](Self::with_config)
    /// calls kept for the model.
    pub fn bound_configurable(&self) -> &Map<String, Value> {
        &self.bound_configurable
    }

    /// The request the built model gets: Python's `merge_configs` of the
    /// queued `with_config` and the call's config, the call's keys winning.
    fn bound_request<'a>(&self, request: &'a ChatRequest) -> std::borrow::Cow<'a, ChatRequest> {
        if self.bound_configurable.is_empty() {
            return std::borrow::Cow::Borrowed(request);
        }
        let mut bound = request.clone();
        let mut configurable = self.bound_configurable.clone();
        configurable.extend(request.configurable.clone());
        bound.configurable = configurable;
        std::borrow::Cow::Owned(bound)
    }

    /// LangChain's `_model(config)`: the model for a request whose
    /// `configurable` map is this.
    pub fn resolve(&self, configurable: &Map<String, Value>) -> Result<Arc<dyn ChatModel>> {
        let mut params = self.default_config.clone();
        params.extend(self.model_params(configurable));
        build(&params, self.api_key.as_ref(), &self.extras)
    }

    fn default_model(&self) -> Option<Arc<dyn ChatModel>> {
        self.resolve(&Map::new()).ok()
    }
}

#[async_trait]
impl ChatModel for ConfigurableModel {
    /// The default model's provider key, or `""` without one.
    fn provider(&self) -> &str {
        let provider = self.default_config.get("model_provider").and_then(Value::as_str);
        match (provider, self.default_config.get("model").and_then(Value::as_str)) {
            (Some(provider), _) => match Provider::parse(provider) {
                Some(known) => known.as_str(),
                None => provider,
            },
            (None, Some(model)) => match model.split_once(':') {
                Some((prefix, _)) if is_provider_key(prefix) => prefix,
                _ => infer_model_provider(model).unwrap_or_default(),
            },
            (None, None) => "",
        }
    }

    /// The default model's name, or `""` without one.
    fn model_name(&self) -> &str {
        let model = self.default_config.get("model").and_then(Value::as_str).unwrap_or_default();
        let provider = self.default_config.get("model_provider").and_then(Value::as_str);
        match model.split_once(':') {
            Some((prefix, rest)) if provider.is_none() && is_provider_key(prefix) => rest,
            _ => model,
        }
    }

    fn profile(&self) -> Option<ModelProfile> {
        self.default_model().and_then(|model| model.profile())
    }

    fn supports_native_structured_output(&self) -> bool {
        self.default_model().is_some_and(|model| model.supports_native_structured_output())
    }

    fn structured_output_style(&self, request: &ChatRequest) -> StructuredOutputStyle {
        self.resolve(&request.configurable)
            .map(|model| model.structured_output_style(request))
            .unwrap_or_default()
    }

    /// The string of the model the request chooses.
    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        let mut configurable = settings.configurable.clone();
        configurable.extend(call.configurable.clone());
        self.resolve(&configurable).ok()?.llm_string(call, settings)
    }

    fn supports_media(&self, media_type: &str) -> bool {
        self.default_model().is_some_and(|model| model.supports_media(media_type))
    }

    /// Python's `_model(config).invoke(input, config=config)`: the model is
    /// chosen by the request's own `configurable` map.
    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let model = self.resolve(&request.configurable)?;
        model.generate(&self.bound_request(request)).await
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let model = self.resolve(&request.configurable)?;
        model.stream(&self.bound_request(request)).await
    }

    /// Python's `__getattr__`: the default model's count; without a
    /// default configuration, Python's `AttributeError`.
    async fn get_num_tokens_from_messages(
        &self,
        messages: &[langchain_core::Message],
        tools: Option<&[langchain_core::tools::ToolDefinition]>,
    ) -> Result<u64> {
        if self.default_config.is_empty() {
            return Err(langchain_core::Error::Value(
                "get_num_tokens_from_messages is not a BaseChatModel attribute.".into(),
            ));
        }
        let model = self.resolve(&Map::new())?;
        model.get_num_tokens_from_messages(messages, tools).await
    }
}

impl std::fmt::Debug for ConfigurableModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConfigurableModel")
            .field("default_config", &self.default_config)
            .field("configurable_fields", &self.configurable_fields)
            .field("config_prefix", &self.config_prefix)
            .finish_non_exhaustive()
    }
}

/// Python's truthiness of a JSON value.
fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// How the client reaches the provider.
#[derive(Default)]
pub(crate) struct Connection {
    pub(crate) api_key: Option<SecretString>,
    pub(crate) base_url: Option<String>,
    pub(crate) timeout: Option<Duration>,
    pub(crate) max_retries: Option<u32>,
}

impl Connection {
    #[allow(dead_code)]
    pub(crate) fn http(&self, base_url: &str) -> HttpConfig {
        let mut config = HttpConfig::new(self.base_url.as_deref().unwrap_or(base_url));
        if let Some(timeout) = self.timeout {
            config.timeout = timeout;
        }
        if let Some(max_retries) = self.max_retries {
            config.retry.max_retries = max_retries;
        }
        config
    }

    /// The `api_key`, or the first of `variables` that is set.
    #[allow(dead_code)]
    pub(crate) fn key(&self, variables: &[&str]) -> Result<SecretString> {
        if let Some(key) = &self.api_key {
            return Ok(key.clone());
        }
        variables.iter().find_map(|name| SecretString::from_env(name).ok()).ok_or_else(|| {
            Error::Config(format!("environment variable {} is not set", variables.join(" or ")))
        })
    }
}

/// The settings of one model, from LangChain's keyword arguments.
struct Settings {
    provider: Provider,
    model: String,
    connection: Connection,
    defaults: ChatRequest,
    disable_streaming: DisableStreaming,
    /// The request body fields, in Python's order: the fields of the class
    /// that `_default_params` sends, then `model_kwargs` (with the arguments
    /// `build_extra` moved there), then `extra_body`.
    body: Map<String, Value>,
    /// Other arguments the class declares, which configure its client
    /// rather than the request: [`connect`] takes those it can apply, and
    /// the rest are refused (see [`no_client`]).
    client: Map<String, Value>,
}

/// The parameters every model takes, under the names of
/// [`InitChatModel`]'s methods.
const STANDARD: [&str; 14] = [
    "model",
    "model_provider",
    "temperature",
    "max_tokens",
    "stop",
    "reasoning_effort",
    "logprobs",
    "top_logprobs",
    "parallel_tool_calls",
    "disable_streaming",
    "timeout",
    "api_key",
    "base_url",
    "max_retries",
];

/// When a body field of a class is sent, as its `_default_params` decides.
#[derive(Clone, Copy)]
enum When {
    /// Unless `None`.
    Set,
    /// Only when truthy (`if self.search_mode:`).
    Truthy,
    /// Only above one (`if self.n > 1:`).
    AboveOne,
}

impl When {
    fn sends(self, value: &Value) -> bool {
        match self {
            Self::Set => !value.is_null(),
            Self::Truthy => is_truthy(value),
            Self::AboveOne => value.as_f64().is_some_and(|n| n > 1.0),
        }
    }
}

/// What the LangChain class of a provider declares, for its `build_extra`.
struct ClassSpec {
    /// The class, for errors.
    class: &'static str,
    /// Its Pydantic fields and their aliases, besides those of
    /// `BaseChatModel` ([`BASE_CHAT_MODEL_FIELDS`]).
    fields: &'static [&'static [&'static str]],
    /// Its names of the standard parameters: `(field or alias, standard)`.
    aliases: &'static [(&'static str, &'static str)],
    /// Fields its `_default_params` sends: `(field, body field, when)`.
    body: &'static [(&'static str, &'static str, When)],
    /// Whether a declared field inside `model_kwargs` is an error, as in the
    /// partner packages' own `build_extra`, rather than moved out of it with
    /// a warning, as `langchain_core`'s `_build_model_kwargs` does.
    raise_declared: bool,
}

impl ClassSpec {
    /// Whether the class declares `name`, Python's
    /// `get_pydantic_field_names(cls)`.
    fn declares(&self, name: &str) -> bool {
        BASE_CHAT_MODEL_FIELDS.contains(&name)
            || self.fields.iter().any(|fields| fields.contains(&name))
    }
}

/// The fields of `BaseChatModel` and its bases.
const BASE_CHAT_MODEL_FIELDS: [&str; 12] = [
    "cache",
    "verbose",
    "callbacks",
    "tags",
    "metadata",
    "custom_get_token_ids",
    "rate_limiter",
    "disable_streaming",
    "require_finish_signal",
    "output_version",
    "profile",
    "name",
];

/// `BaseChatOpenAI`'s fields and aliases.
const BASE_CHAT_OPENAI_FIELDS: &[&str] = &[
    "client",
    "async_client",
    "root_client",
    "root_async_client",
    "model_name",
    "model",
    "temperature",
    "model_kwargs",
    "openai_api_key",
    "api_key",
    "openai_api_base",
    "base_url",
    "openai_organization",
    "organization",
    "openai_proxy",
    "request_timeout",
    "timeout",
    "stream_usage",
    "max_retries",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "logprobs",
    "top_logprobs",
    "logit_bias",
    "streaming",
    "n",
    "top_p",
    "max_tokens",
    "reasoning_effort",
    "reasoning",
    "verbosity",
    "tiktoken_model_name",
    "default_headers",
    "default_query",
    "http_client",
    "http_async_client",
    "http_socket_options",
    "stream_chunk_timeout",
    "stop",
    "stop_sequences",
    "extra_body",
    "include_response_headers",
    "disabled_params",
    "context_management",
    "include",
    "prompt_cache_options",
    "service_tier",
    "store",
    "truncation",
    "use_previous_response_id",
    "use_responses_api",
    "output_version",
];

/// `BaseChatOpenAI._default_params` besides the standard parameters.
const OPENAI_BODY: &[(&str, &str, When)] = &[
    ("presence_penalty", "presence_penalty", When::Set),
    ("frequency_penalty", "frequency_penalty", When::Set),
    ("seed", "seed", When::Set),
    ("top_p", "top_p", When::Set),
    ("logit_bias", "logit_bias", When::Set),
    ("n", "n", When::Set),
    ("reasoning", "reasoning", When::Set),
    ("verbosity", "verbosity", When::Set),
    ("context_management", "context_management", When::Set),
    ("include", "include", When::Set),
    ("prompt_cache_options", "prompt_cache_options", When::Set),
    ("service_tier", "service_tier", When::Set),
    ("truncation", "truncation", When::Set),
    ("store", "store", When::Set),
];

/// Client arguments of the OpenAI-compatible classes this workspace adds,
/// which have no LangChain counterpart: refused rather than sent.
const COMPATIBLE_CLIENT_FIELDS: &[&str] = &[
    "streaming",
    "stream_usage",
    "organization",
    "openai_organization",
    "default_headers",
    "default_query",
    "use_responses_api",
    "http_client",
    "http_async_client",
];

/// The class of each provider, as in LangChain's `_BUILTIN_PROVIDERS`.
#[allow(clippy::too_many_lines)]
fn class_spec(provider: Provider) -> ClassSpec {
    let openai = |class, fields, aliases| ClassSpec {
        class,
        fields,
        aliases,
        body: OPENAI_BODY,
        raise_declared: false,
    };
    match provider {
        Provider::OpenAi => openai(
            "ChatOpenAI",
            &[BASE_CHAT_OPENAI_FIELDS, &["max_completion_tokens"]],
            &[
                ("model_name", "model"),
                ("openai_api_key", "api_key"),
                ("openai_api_base", "base_url"),
                ("request_timeout", "timeout"),
                ("stop_sequences", "stop"),
                ("max_completion_tokens", "max_tokens"),
            ],
        ),
        Provider::AzureOpenAi => openai(
            "AzureChatOpenAI",
            &[
                BASE_CHAT_OPENAI_FIELDS,
                &[
                    "azure_endpoint",
                    "deployment_name",
                    "azure_deployment",
                    "openai_api_version",
                    "api_version",
                    "azure_ad_token",
                    "azure_ad_token_provider",
                    "azure_ad_async_token_provider",
                    "model_version",
                    "openai_api_type",
                    "validate_base_url",
                    "max_completion_tokens",
                ],
            ],
            &[
                ("model_name", "model"),
                ("openai_api_key", "api_key"),
                ("openai_api_base", "base_url"),
                ("request_timeout", "timeout"),
                ("stop_sequences", "stop"),
                ("max_completion_tokens", "max_tokens"),
            ],
        ),
        // `ChatXAI` gives `api_key` and `base_url` to its own fields.
        Provider::Xai => openai(
            "ChatXAI",
            &[BASE_CHAT_OPENAI_FIELDS, &["xai_api_key", "xai_api_base", "search_parameters"]],
            &[
                ("model_name", "model"),
                ("xai_api_key", "api_key"),
                ("xai_api_base", "base_url"),
                ("request_timeout", "timeout"),
                ("stop_sequences", "stop"),
            ],
        ),
        Provider::DeepSeek => openai(
            "ChatDeepSeek",
            &[BASE_CHAT_OPENAI_FIELDS, &["api_base"]],
            &[
                ("model_name", "model"),
                ("api_base", "base_url"),
                ("request_timeout", "timeout"),
                ("stop_sequences", "stop"),
            ],
        ),
        Provider::Together => openai(
            "ChatTogether",
            &[BASE_CHAT_OPENAI_FIELDS, &["together_api_key", "together_api_base"]],
            &[
                ("model_name", "model"),
                ("together_api_key", "api_key"),
                ("together_api_base", "base_url"),
                ("request_timeout", "timeout"),
                ("stop_sequences", "stop"),
            ],
        ),
        Provider::Groq => ClassSpec {
            class: "ChatGroq",
            fields: &[&[
                "client",
                "async_client",
                "model_name",
                "model",
                "temperature",
                "stop",
                "stop_sequences",
                "reasoning_format",
                "reasoning_effort",
                "model_kwargs",
                "groq_api_key",
                "api_key",
                "groq_api_base",
                "base_url",
                "groq_proxy",
                "request_timeout",
                "timeout",
                "max_retries",
                "streaming",
                "n",
                "max_tokens",
                "service_tier",
                "default_headers",
                "default_query",
                "http_client",
                "http_async_client",
            ]],
            aliases: &[
                ("model_name", "model"),
                ("groq_api_key", "api_key"),
                ("groq_api_base", "base_url"),
                ("request_timeout", "timeout"),
                ("stop_sequences", "stop"),
            ],
            body: &[
                ("n", "n", When::Set),
                ("reasoning_format", "reasoning_format", When::Set),
                ("service_tier", "service_tier", When::Set),
            ],
            raise_declared: true,
        },
        Provider::MistralAi => ClassSpec {
            class: "ChatMistralAI",
            fields: &[&[
                "client",
                "async_client",
                "mistral_api_key",
                "api_key",
                "endpoint",
                "base_url",
                "max_retries",
                "timeout",
                "max_concurrent_requests",
                "model",
                "model_name",
                "temperature",
                "max_tokens",
                "stop",
                "top_p",
                "random_seed",
                "safe_mode",
                "reasoning_effort",
                "streaming",
                "model_kwargs",
            ]],
            aliases: &[
                ("model_name", "model"),
                ("mistral_api_key", "api_key"),
                ("endpoint", "base_url"),
            ],
            body: &[
                ("top_p", "top_p", When::Set),
                ("random_seed", "random_seed", When::Set),
                ("safe_mode", "safe_prompt", When::Set),
            ],
            raise_declared: false,
        },
        Provider::OpenRouter => ClassSpec {
            class: "ChatOpenRouter",
            fields: &[&[
                "client",
                "openrouter_api_key",
                "api_key",
                "openrouter_api_base",
                "base_url",
                "app_url",
                "app_title",
                "app_categories",
                "request_timeout",
                "timeout",
                "max_retries",
                "model_name",
                "model",
                "temperature",
                "max_tokens",
                "max_completion_tokens",
                "top_p",
                "frequency_penalty",
                "presence_penalty",
                "seed",
                "stop",
                "stop_sequences",
                "n",
                "streaming",
                "stream_usage",
                "model_kwargs",
                "reasoning",
                "openrouter_provider",
                "route",
                "plugins",
                "default_headers",
                "session_id",
                "trace",
            ]],
            aliases: &[
                ("model_name", "model"),
                ("openrouter_api_key", "api_key"),
                ("openrouter_api_base", "base_url"),
                ("request_timeout", "timeout"),
                ("stop_sequences", "stop"),
                ("max_completion_tokens", "max_tokens"),
            ],
            body: &[
                ("top_p", "top_p", When::Set),
                ("frequency_penalty", "frequency_penalty", When::Set),
                ("presence_penalty", "presence_penalty", When::Set),
                ("seed", "seed", When::Set),
                ("n", "n", When::AboveOne),
                ("reasoning", "reasoning", When::Set),
                ("openrouter_provider", "provider", When::Set),
                ("route", "route", When::Set),
                ("plugins", "plugins", When::Set),
                ("session_id", "session_id", When::Truthy),
                ("trace", "trace", When::Set),
            ],
            raise_declared: true,
        },
        Provider::Fireworks => ClassSpec {
            class: "ChatFireworks",
            fields: &[&[
                "client",
                "async_client",
                "model_name",
                "model",
                "temperature",
                "stop",
                "stop_sequences",
                "model_kwargs",
                "fireworks_api_key",
                "api_key",
                "fireworks_api_base",
                "base_url",
                "request_timeout",
                "timeout",
                "streaming",
                "stream_usage",
                "n",
                "max_tokens",
                "max_retries",
                "service_tier",
                "reasoning_effort",
            ]],
            aliases: &[
                ("model_name", "model"),
                ("fireworks_api_key", "api_key"),
                ("fireworks_api_base", "base_url"),
                ("request_timeout", "timeout"),
                ("stop_sequences", "stop"),
            ],
            body: &[("n", "n", When::Set), ("service_tier", "service_tier", When::Set)],
            raise_declared: false,
        },
        Provider::Perplexity => ClassSpec {
            class: "ChatPerplexity",
            fields: &[&[
                "client",
                "async_client",
                "model",
                "temperature",
                "model_kwargs",
                "pplx_api_key",
                "api_key",
                "request_timeout",
                "timeout",
                "max_retries",
                "streaming",
                "max_tokens",
                "use_responses_api",
                "search_mode",
                "reasoning_effort",
                "language_preference",
                "search_domain_filter",
                "return_images",
                "return_related_questions",
                "search_recency_filter",
                "search_after_date_filter",
                "search_before_date_filter",
                "last_updated_after_filter",
                "last_updated_before_filter",
                "disable_search",
                "enable_search_classifier",
                "web_search_options",
                "media_response",
            ]],
            aliases: &[("pplx_api_key", "api_key"), ("request_timeout", "timeout")],
            body: &[
                ("search_mode", "search_mode", When::Truthy),
                ("language_preference", "language_preference", When::Truthy),
                ("search_domain_filter", "search_domain_filter", When::Truthy),
                ("return_images", "return_images", When::Truthy),
                ("return_related_questions", "return_related_questions", When::Truthy),
                ("search_recency_filter", "search_recency_filter", When::Truthy),
                ("search_after_date_filter", "search_after_date_filter", When::Truthy),
                ("search_before_date_filter", "search_before_date_filter", When::Truthy),
                ("last_updated_after_filter", "last_updated_after_filter", When::Truthy),
                ("last_updated_before_filter", "last_updated_before_filter", When::Truthy),
                ("disable_search", "disable_search", When::Truthy),
                ("enable_search_classifier", "enable_search_classifier", When::Truthy),
                ("web_search_options", "web_search_options", When::Truthy),
                // Sent through `extra_body`, which the client merges in.
                ("media_response", "media_response", When::Truthy),
            ],
            raise_declared: true,
        },
        // `ChatHuggingFace`, whose other arguments go to the endpoint.
        Provider::HuggingFace => ClassSpec {
            class: "ChatHuggingFace",
            fields: &[&[
                "llm",
                "tokenizer",
                "model_id",
                "temperature",
                "stop",
                "stop_sequences",
                "presence_penalty",
                "frequency_penalty",
                "seed",
                "logprobs",
                "top_logprobs",
                "logit_bias",
                "streaming",
                "stream_usage",
                "n",
                "top_p",
                "max_tokens",
                "model_kwargs",
            ]],
            aliases: &[("model_id", "model"), ("stop_sequences", "stop")],
            body: &[
                ("presence_penalty", "presence_penalty", When::Set),
                ("frequency_penalty", "frequency_penalty", When::Set),
                ("seed", "seed", When::Set),
                ("logit_bias", "logit_bias", When::Set),
                ("n", "n", When::Set),
                ("top_p", "top_p", When::Set),
            ],
            raise_declared: true,
        },
        Provider::Ibm => ClassSpec {
            class: "ChatWatsonx",
            fields: &[&[
                "model_id",
                "deployment_id",
                "project_id",
                "space_id",
                "url",
                "apikey",
                "api_key",
                "token",
                "password",
                "username",
                "instance_id",
                "version",
                "params",
                "verify",
                "validate_model",
                "streaming",
                "watsonx_model",
                "watsonx_client",
            ]],
            aliases: &[("model_id", "model"), ("apikey", "api_key")],
            body: &[],
            raise_declared: false,
        },
        Provider::DeepInfra
        | Provider::Moonshot
        | Provider::Novita
        | Provider::Baseten
        | Provider::LlamaCpp
        | Provider::Writer => ClassSpec {
            class: "this model",
            fields: &[COMPATIBLE_CLIENT_FIELDS],
            aliases: &[],
            body: &[],
            raise_declared: false,
        },
        // Models that send no extra body fields, whose arguments are only
        // the standard ones and those `connect` takes.
        Provider::Bedrock => ClassSpec {
            class: "ChatBedrock",
            fields: &[&[
                "client",
                "bedrock_client",
                "bedrock_api_key",
                "config",
                "provider_stop_sequence_key_name_map",
                "provider_stop_reason_key_map",
                "system_prompt_with_tools",
                "beta_use_converse_api",
                "region_name",
                "credentials_profile_name",
                "aws_access_key_id",
                "aws_secret_access_key",
                "aws_session_token",
                "endpoint_url",
                "provider",
                "base_model_id",
                "stop_sequences",
                "streaming",
                "guardrails",
                "service_tier",
                "request_metadata",
            ]],
            aliases: &[
                ("region", "region_name"),
                ("base_model", "base_model_id"),
                ("bedrock_api_key", "api_key"),
                ("stop", "stop_sequences"),
            ],
            body: &[],
            raise_declared: false,
        },
        Provider::BedrockConverse => ClassSpec {
            class: "ChatBedrockConverse",
            fields: &[&[
                "client",
                "bedrock_client",
                "system",
                "bedrock_api_key",
                "streaming",
                "default_headers",
                "config",
                "additional_model_response_field_paths",
                "supports_tool_choice_values",
                "output_config",
                "guard_last_turn_only",
                "raw_blocks",
                "region_name",
                "credentials_profile_name",
                "aws_access_key_id",
                "aws_secret_access_key",
                "aws_session_token",
                "endpoint_url",
                "provider",
                "base_model_id",
                "stop_sequences",
                "top_p",
                "additional_model_request_fields",
                "guardrail_config",
                "service_tier",
                "request_metadata",
                "performance_config",
            ]],
            aliases: &[
                ("region", "region_name"),
                ("base_model", "base_model_id"),
                ("stop", "stop_sequences"),
                ("guardrails", "guardrail_config"),
                ("bedrock_api_key", "api_key"),
            ],
            body: &[],
            raise_declared: false,
        },
        Provider::GoogleAnthropicVertex => ClassSpec {
            class: "ChatAnthropicVertex",
            fields: &[&["project", "location", "api_endpoint"]],
            aliases: &[],
            body: &[],
            raise_declared: false,
        },
        Provider::GoogleVertexAi => ClassSpec {
            class: "ChatVertexAI",
            fields: &[&["project", "location", "api_endpoint"]],
            aliases: &[],
            body: &[],
            raise_declared: false,
        },
        Provider::Anthropic
        | Provider::Cohere
        | Provider::Ollama
        | Provider::GoogleGenAi
        | Provider::Nvidia
        | Provider::LiteLlm
        | Provider::Replicate => ClassSpec {
            class: "this model",
            fields: &[],
            aliases: &[],
            body: &[],
            raise_declared: false,
        },
    }
}

fn invalid(name: &str, expected: &str, value: &Value) -> Error {
    Error::InvalidInput(format!("`{name}` must be {expected}, got {}", repr_value(value)))
}

/// Python's `build_extra` (`langchain_core.utils.utils._build_model_kwargs`
/// and the partner packages' copies): takes `model_kwargs` out of
/// `values`, fails with `Found {name} supplied twice.` when an argument is
/// also in it, and moves every argument the class does not know (`known`)
/// into it. A field the class declares (`declared`) found in it is an error
/// when `raise_declared`, and is otherwise moved back into `values`, both
/// with Python's message. Returns the fields to send in the body.
pub(crate) fn build_extra(
    values: &mut Map<String, Value>,
    known: impl Fn(&str) -> bool,
    declared: impl Fn(&str) -> bool,
    raise_declared: bool,
) -> Result<Map<String, Value>> {
    let mut extra = match values.get("model_kwargs") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(fields)) => fields.clone(),
        Some(other) => return Err(invalid("model_kwargs", "a dict", other)),
    };
    let names: Vec<String> = values.keys().cloned().collect();
    for name in names {
        if extra.contains_key(&name) {
            return Err(Error::InvalidInput(format!("Found {name} supplied twice.")));
        }
        if name != "model_kwargs" && !known(&name) {
            tracing::warn!(
                "WARNING! {name} is not default parameter.\n                {name} was \
                 transferred to model_kwargs.\n                Please confirm that {name} is \
                 what you intended."
            );
            if let Some(value) = values.remove(&name) {
                extra.insert(name, value);
            }
        }
    }
    values.remove("model_kwargs");
    let invalid: Vec<String> = extra.keys().filter(|name| declared(name)).cloned().collect();
    if !invalid.is_empty() {
        let names: Vec<String> = invalid.iter().map(|name| repr_str(name)).collect();
        let message = format!(
            "Parameters {{{}}} should be specified explicitly. Instead they were passed in as \
             part of `model_kwargs` parameter.",
            names.join(", ")
        );
        if raise_declared {
            return Err(Error::InvalidInput(message));
        }
        tracing::warn!("{message}");
        for name in invalid {
            if let Some(value) = extra.remove(&name) {
                values.insert(name, value);
            }
        }
    }
    Ok(extra)
}

/// `build_extra` of `ChatBedrock` and `ChatBedrockConverse`: `model_kwargs`
/// is taken out first, so the fields it holds stay in it and an argument
/// also in it is no error; the arguments the class does not declare go
/// before it (`{**values["model_kwargs"], **model_kwargs}`).
#[cfg(feature = "aws")]
fn bedrock_build_extra(
    values: &mut Map<String, Value>,
    provider: Provider,
    known: impl Fn(&str) -> bool,
) -> Result<Map<String, Value>> {
    let given = match values.remove("model_kwargs") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(fields)) => fields,
        Some(other) => return Err(invalid("model_kwargs", "a dict", &other)),
    };
    if provider == Provider::BedrockConverse && !given.is_empty() {
        tracing::warn!(
            "ChatBedrockConverse uses 'additional_model_request_fields' instead of \
             'model_kwargs'. Your parameters have been automatically converted."
        );
    }
    let mut extra = build_extra(values, known, |_| false, false)?;
    extra.extend(given);
    Ok(extra)
}

/// Arguments of a class that have the effect of leaving them out, accepted
/// without a setting of their own.
fn has_no_effect(name: &str, value: &Value) -> bool {
    match name {
        // Python's default; this crate calls `stream` only when asked.
        "streaming" | "use_responses_api" | "verbose" => value == &Value::Bool(false),
        // Usage is reported in streams wherever the server sends it.
        "stream_usage" => value == &Value::Bool(true),
        _ => false,
    }
}

/// Fails on the first class argument [`connect`] did not apply.
fn no_client(rest: &Map<String, Value>, provider: Provider) -> Result<()> {
    match rest.keys().next() {
        None => Ok(()),
        Some(name) => {
            let class = class_spec(provider).class;
            let hint = match name.as_str() {
                "rate_limiter" => "; use `InitChatModel::rate_limiter`",
                "profile" => "; use `InitChatModel::profile`",
                _ => "",
            };
            Err(Error::InvalidInput(format!(
                "`{name}` is an argument of {class} that init_chat_model cannot apply here{hint}"
            )))
        }
    }
}

fn settings(params: &Map<String, Value>, api_key: Option<&SecretString>) -> Result<Settings> {
    let given = |name: &str| -> Result<Option<String>> {
        match params.get(name) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(s)) => Ok(Some(s.clone())),
            Some(other) => Err(invalid(name, "a string", other)),
        }
    };
    let Some(model) = given("model")? else {
        return Err(Error::InvalidInput(
            "no model to use: pass `model`, or set it in the request's `configurable` map".into(),
        ));
    };
    let (model, provider) = parse_model(&model, given("model_provider")?.as_deref())?;
    let provider = resolve_provider(&provider)?;
    let spec = class_spec(provider);

    // Python's `creator_func(model=model, **kwargs)` and the class's
    // `build_extra`; `model_provider` is `init_chat_model`'s own.
    let mut values = params.clone();
    values.remove("model_provider");
    let known = |name: &str| STANDARD.contains(&name) || spec.declares(name);
    let model_kwargs = match provider {
        #[cfg(feature = "aws")]
        Provider::Bedrock | Provider::BedrockConverse => {
            bedrock_build_extra(&mut values, provider, known)?
        }
        _ => build_extra(&mut values, known, |name| spec.declares(name), spec.raise_declared)?,
    };
    for (alias, standard) in spec.aliases {
        if let Some(value) = values.remove(*alias) {
            if *standard == "model" {
                return Err(Error::InvalidInput(format!(
                    "`{alias}` names the model, which `model` already does"
                )));
            }
            if values.get(*standard).is_some_and(|value| !value.is_null()) {
                return Err(Error::InvalidInput(format!(
                    "`{alias}` and `{standard}` are the same argument of {}; pass one",
                    spec.class
                )));
            }
            values.insert((*standard).to_owned(), value);
        }
    }
    let params = &values;
    let text = |name: &str| -> Result<Option<String>> {
        match params.get(name) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(s)) => Ok(Some(s.clone())),
            Some(other) => Err(invalid(name, "a string", other)),
        }
    };
    let unsigned = |name: &str| -> Result<Option<u32>> {
        match params.get(name) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .map(Some)
                .ok_or_else(|| invalid(name, "a non-negative integer", value)),
        }
    };
    let flag = |name: &str| -> Result<Option<bool>> {
        match params.get(name) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Bool(b)) => Ok(Some(*b)),
            Some(other) => Err(invalid(name, "a boolean", other)),
        }
    };
    let temperature = match params.get("temperature") {
        None | Some(Value::Null) => None,
        Some(value) => {
            #[allow(clippy::cast_possible_truncation)]
            let temperature = value.as_f64().map(|t| t as f32);
            Some(temperature.ok_or_else(|| invalid("temperature", "a number", value))?)
        }
    };
    let max_tokens = unsigned("max_tokens")?;
    let stop = match params.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(stop)) => vec![stop.clone()],
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| item.as_str().map(str::to_owned))
            .collect::<Option<_>>()
            .ok_or_else(|| invalid("stop", "a string or a list of strings", &params["stop"]))?,
        Some(other) => return Err(invalid("stop", "a string or a list of strings", other)),
    };
    let defaults = ChatRequest {
        temperature,
        max_tokens,
        stop,
        reasoning_effort: text("reasoning_effort")?,
        logprobs: flag("logprobs")?,
        top_logprobs: unsigned("top_logprobs")?,
        parallel_tool_calls: flag("parallel_tool_calls")?,
        ..ChatRequest::default()
    };

    let disable_streaming = match params.get("disable_streaming") {
        None | Some(Value::Null) => DisableStreaming::No,
        Some(Value::Bool(disable)) => DisableStreaming::from(*disable),
        Some(Value::String(s)) if s == "tool_calling" => DisableStreaming::ToolCalling,
        Some(other) => {
            return Err(invalid("disable_streaming", "a boolean or 'tool_calling'", other));
        }
    };

    let timeout = match params.get("timeout") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_f64()
                .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
                .ok_or_else(|| invalid("timeout", "a non-negative number of seconds", value))?,
        ),
    };
    let api_key = match text("api_key")? {
        Some(key) => Some(SecretString::new(key)),
        None => api_key.cloned(),
    };
    let connection = Connection {
        api_key,
        base_url: text("base_url")?,
        timeout,
        max_retries: unsigned("max_retries")?,
    };

    // The other arguments the class declares: the body fields of its
    // `_default_params`, `extra_body`, and arguments of its client.
    let mut body = Map::new();
    let mut extra_body = Map::new();
    let mut client = Map::new();
    for (name, value) in params {
        if STANDARD.contains(&name.as_str()) || value.is_null() || has_no_effect(name, value) {
            continue;
        }
        if let Some((_, field, when)) = spec.body.iter().find(|(known, ..)| known == name) {
            if when.sends(value) {
                body.insert((*field).to_owned(), value.clone());
            }
        } else if name == "extra_body" {
            // Python's `extra_body`, merged into the request by the client.
            match value {
                Value::Object(fields) => extra_body.extend(fields.clone()),
                other => return Err(invalid("extra_body", "a dict", other)),
            }
        } else {
            client.insert(name.clone(), value.clone());
        }
    }
    body.extend(model_kwargs);
    body.extend(extra_body);
    Ok(Settings { provider, model, connection, defaults, disable_streaming, body, client })
}

/// LangChain's `_init_chat_model_helper`, with the standard parameters as
/// request defaults and the other arguments around the provider's model.
fn build(
    params: &Map<String, Value>,
    api_key: Option<&SecretString>,
    extras: &Extras,
) -> Result<Arc<dyn ChatModel>> {
    let settings = settings(params, api_key)?;
    let mut model = connect(&settings, extras)?;
    let defaults = &settings.defaults;
    let has_defaults = defaults.temperature.is_some()
        || defaults.max_tokens.is_some()
        || !defaults.stop.is_empty()
        || defaults.reasoning_effort.is_some()
        || defaults.logprobs.is_some()
        || defaults.top_logprobs.is_some()
        || defaults.parallel_tool_calls.is_some();
    if has_defaults || settings.disable_streaming != DisableStreaming::No {
        model = Arc::new(
            WithDefaults::new(model, settings.defaults)
                .with_disable_streaming(settings.disable_streaming),
        );
    }
    if let Some(limiter) = &extras.rate_limiter {
        model = Arc::new(RateLimited::new(Shared(model), limiter.clone()));
    }
    if let Some(profile) = &extras.profile {
        model = Arc::new(WithProfile::new(model, profile.clone()));
    }
    Ok(model)
}

/// `body` refused by a provider that cannot send extra body fields.
#[allow(dead_code)]
fn no_body(settings: &Settings) -> Result<()> {
    no_more(&settings.body, settings.provider.as_str())?;
    no_client(&settings.client, settings.provider)
}

/// Arguments left over refused.
pub(crate) fn no_more(rest: &Map<String, Value>, provider: &str) -> Result<()> {
    match rest.keys().next() {
        None => Ok(()),
        Some(_) => Err(Error::InvalidInput(format!(
            "Received unsupported arguments {} for provider '{provider}'",
            repr_value(&Value::Object(rest.clone()))
        ))),
    }
}

/// Removes the first of `names` (a field and its aliases) from `rest`: its
/// text, or an error if it is not text.
#[allow(dead_code)]
pub(crate) fn take_text(rest: &mut Map<String, Value>, names: &[&str]) -> Result<Option<String>> {
    let mut found = None;
    for name in names {
        match rest.remove(*name) {
            None | Some(Value::Null) => {}
            Some(Value::String(text)) => {
                found = found.or(Some(text));
            }
            Some(other) => return Err(invalid(name, "a string", &other)),
        }
    }
    Ok(found)
}

/// [`take_text`] for a non-negative integer.
#[allow(dead_code)]
pub(crate) fn take_u32(rest: &mut Map<String, Value>, names: &[&str]) -> Result<Option<u32>> {
    let mut found = None;
    for name in names {
        match rest.remove(*name) {
            None | Some(Value::Null) => {}
            Some(value) => {
                let number = value.as_u64().and_then(|n| u32::try_from(n).ok());
                let number =
                    number.ok_or_else(|| invalid(name, "a non-negative integer", &value))?;
                found = found.or(Some(number));
            }
        }
    }
    Ok(found)
}

/// Adds the body fields with `with_body_field`, for a class whose client
/// arguments have no equivalent here.
#[allow(dead_code)]
fn with_body<M>(
    model: M,
    settings: &Settings,
    add: impl Fn(M, String, Value) -> Result<M>,
) -> Result<M> {
    no_client(&settings.client, settings.provider)?;
    with_fields(model, &settings.body, add)
}

/// `organization` (`openai_organization`) of `BaseChatOpenAI`, sent as
/// its client sends it, in the `OpenAI-Organization` header.
#[cfg(feature = "openai")]
fn organization(client: &mut Map<String, Value>) -> Result<Option<String>> {
    take_text(client, &["organization", "openai_organization"])
}

/// Adds `fields` with `with_body_field`.
#[allow(dead_code)]
fn with_fields<M>(
    mut model: M,
    fields: &Map<String, Value>,
    add: impl Fn(M, String, Value) -> Result<M>,
) -> Result<M> {
    for (name, value) in fields {
        model = add(model, name.clone(), value.clone())?;
    }
    Ok(model)
}

/// The provider's model, before the request defaults.
#[allow(unreachable_code, unused_variables, clippy::too_many_lines)]
fn connect(settings: &Settings, extras: &Extras) -> Result<Arc<dyn ChatModel>> {
    let model = settings.model.clone();
    let conn = &settings.connection;
    match settings.provider {
        #[cfg(feature = "openai")]
        Provider::OpenAi => {
            use langchain_openai::ChatOpenAi;
            let key = conn.key(&["OPENAI_API_KEY"])?;
            let mut chat =
                ChatOpenAi::with_config(model, &key, conn.http("https://api.openai.com/v1"))?;
            let mut client = settings.client.clone();
            if let Some(organization) = organization(&mut client)? {
                chat = chat.with_header("openai-organization", &organization)?;
            }
            no_client(&client, settings.provider)?;
            let body = &settings.body;
            return Ok(Arc::new(with_fields(chat, body, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "openai")]
        Provider::AzureOpenAi => {
            let mut client = settings.client.clone();
            let deployment = ["azure_deployment", "deployment_name"];
            let mut chat = match conn.base_url.clone() {
                Some(base_url) => azure_base_url_chat(&mut client, conn, model, &base_url)?,
                None => {
                    let azure = azure_target(&mut client, conn, model, &deployment)?;
                    langchain_openai::AzureChatOpenAi::with_config(
                        azure.deployment,
                        azure.api,
                        &azure.credential,
                        azure.http,
                    )?
                }
            };
            if let Some(organization) = organization(&mut client)? {
                chat = chat.with_header("openai-organization", &organization)?;
            }
            no_client(&client, settings.provider)?;
            let body = &settings.body;
            return Ok(Arc::new(with_fields(chat, body, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "anthropic")]
        Provider::Anthropic => {
            no_body(settings)?;
            let key = conn.key(&["ANTHROPIC_API_KEY"])?;
            let http = conn.http("https://api.anthropic.com");
            return Ok(Arc::new(langchain_anthropic::ChatAnthropic::with_config(
                model, &key, http,
            )?));
        }
        #[cfg(feature = "cohere")]
        Provider::Cohere => {
            no_body(settings)?;
            let key = conn.key(&["CO_API_KEY", "COHERE_API_KEY"])?;
            let http = conn.http("https://api.cohere.com");
            return Ok(Arc::new(langchain_cohere::ChatCohere::with_config(model, &key, http)?));
        }
        #[cfg(feature = "ollama")]
        Provider::Ollama => {
            no_body(settings)?;
            if conn.api_key.is_some() {
                return Err(Error::InvalidInput("Ollama takes no `api_key`".into()));
            }
            let http = conn.http("http://localhost:11434");
            return Ok(Arc::new(langchain_ollama::ChatOllama::with_config(model, http)?));
        }
        #[cfg(feature = "google-genai")]
        Provider::GoogleGenAi => {
            use langchain_google_genai::ChatGoogleGenerativeAi;
            no_body(settings)?;
            let key = conn.key(&["GOOGLE_API_KEY", "GEMINI_API_KEY"])?;
            let http = conn.http("https://generativelanguage.googleapis.com/v1beta");
            return Ok(Arc::new(ChatGoogleGenerativeAi::with_config(model, &key, http)?));
        }
        #[cfg(feature = "google-vertexai")]
        Provider::GoogleVertexAi => {
            no_more(&settings.body, "google_vertexai")?;
            let mut rest = settings.client.clone();
            let target = vertex_target(&mut rest, conn, extras.google_credentials.clone())?;
            no_client(&rest, settings.provider)?;
            return Ok(Arc::new(langchain_google_vertexai::ChatVertexAi::with_config(
                model,
                &target.project,
                &target.location,
                &target.credentials,
                target.http,
            )?));
        }
        #[cfg(feature = "aws")]
        Provider::BedrockConverse => {
            let mut args = bedrock_args(
                settings,
                conn,
                &[
                    "top_p",
                    "additional_model_request_fields",
                    "guardrail_config",
                    "service_tier",
                    "request_metadata",
                    "performance_config",
                    "system",
                    "additional_model_response_field_paths",
                    "supports_tool_choice_values",
                    "output_config",
                    "guard_last_turn_only",
                    "raw_blocks",
                    "streaming",
                    "default_headers",
                ],
            )?;
            let mut chat = langchain_aws::ChatBedrockConverse::with_auth(
                model,
                &args.auth,
                args.region.as_deref(),
                args.config,
            )?;
            if let Some(provider) = args.provider {
                chat = chat.with_provider(provider);
            }
            if let Some(base) = args.base {
                chat = chat.with_base_model(base);
            }
            if let Some(stop) = args.stop {
                chat = chat.with_stop_sequences(stop);
            }
            if let Some(value) = args.extra.remove("top_p") {
                #[allow(clippy::cast_possible_truncation)]
                let top_p =
                    value.as_f64().ok_or_else(|| invalid("top_p", "a number", &value))? as f32;
                chat = chat.with_top_p(top_p);
            }
            // `build_extra`: `model_kwargs` and the arguments the class does
            // not declare, then `additional_model_request_fields`.
            let fields = match args.extra.remove("additional_model_request_fields") {
                Some(value) => object_arg("additional_model_request_fields", value)?,
                None => Map::new(),
            };
            if !args.body.is_empty() || !fields.is_empty() {
                let mut merged = std::mem::take(&mut args.body);
                merged.extend(fields);
                chat = chat.with_additional_model_request_fields(merged)?;
            }
            if let Some(value) = args.extra.remove("guardrail_config") {
                chat = chat.with_guardrails(value);
            }
            if let Some(value) = args.extra.remove("service_tier") {
                chat = chat.with_service_tier(service_tier_arg(&value, true)?);
            }
            if let Some(value) = args.extra.remove("request_metadata") {
                chat = chat.with_request_metadata(object_arg("request_metadata", value)?);
            }
            if let Some(value) = args.extra.remove("performance_config") {
                chat = chat.with_performance_config(value);
            }
            if let Some(value) = args.extra.remove("system") {
                // `system`: a list of strings or Bedrock system blocks.
                let system = match value {
                    Value::Array(items) => items,
                    other => return Err(invalid("system", "a list", &other)),
                };
                chat = chat.with_system(system);
            }
            if let Some(value) = args.extra.remove("additional_model_response_field_paths") {
                let paths = serde_json::from_value::<Vec<String>>(value.clone()).map_err(|_| {
                    invalid("additional_model_response_field_paths", "a list of strings", &value)
                })?;
                chat = chat.with_additional_model_response_field_paths(paths);
            }
            if let Some(value) = args.extra.remove("supports_tool_choice_values") {
                let values =
                    serde_json::from_value::<Vec<String>>(value.clone()).map_err(|_| {
                        invalid("supports_tool_choice_values", "a list of strings", &value)
                    })?;
                chat = chat.with_tool_choice_values(values);
            }
            if let Some(value) = args.extra.remove("output_config") {
                chat = chat.with_output_config(Value::Object(object_arg("output_config", value)?));
            }
            if let Some(value) = args.extra.remove("guard_last_turn_only") {
                let on = value
                    .as_bool()
                    .ok_or_else(|| invalid("guard_last_turn_only", "a boolean", &value))?;
                chat = chat.with_guard_last_turn_only(on);
            }
            if let Some(value) = args.extra.remove("raw_blocks") {
                let blocks = match value {
                    Value::Array(items) => items,
                    other => return Err(invalid("raw_blocks", "a list", &other)),
                };
                chat = chat.with_raw_blocks(blocks);
            }
            if let Some(value) = args.extra.remove("streaming") {
                let streaming =
                    value.as_bool().ok_or_else(|| invalid("streaming", "a boolean", &value))?;
                chat = chat.with_streaming_field(streaming);
            }
            if let Some(value) = args.extra.remove("default_headers") {
                chat = chat.with_default_headers(&object_arg("default_headers", value)?)?;
            }
            return Ok(Arc::new(chat));
        }
        #[cfg(feature = "aws")]
        Provider::Bedrock => {
            let mut args = bedrock_args(
                settings,
                conn,
                &[
                    "streaming",
                    "guardrails",
                    "service_tier",
                    "request_metadata",
                    "system_prompt_with_tools",
                    "beta_use_converse_api",
                    "provider_stop_sequence_key_name_map",
                    "provider_stop_reason_key_map",
                ],
            )?;
            let mut chat = langchain_aws::ChatBedrock::with_auth(
                model,
                &args.auth,
                args.region.as_deref(),
                args.config,
            )?;
            if let Some(provider) = args.provider {
                chat = chat.with_provider(provider);
            }
            if let Some(base) = args.base {
                chat = chat.with_base_model(base);
            }
            if let Some(stop) = args.stop {
                chat = chat.with_stop_sequences(stop);
            }
            // `build_extra`: `model_kwargs` with the arguments the class
            // does not declare.
            if !args.body.is_empty() {
                chat = chat.with_model_kwargs(std::mem::take(&mut args.body));
            }
            if let Some(value) = args.extra.remove("streaming") {
                let streaming =
                    value.as_bool().ok_or_else(|| invalid("streaming", "a boolean", &value))?;
                chat = chat.with_streaming(streaming);
            }
            if let Some(value) = args.extra.remove("guardrails") {
                // `_guardrails_enabled`: both keys are required, and
                // guardrails apply when both are truthy.
                let (Some(id), Some(version)) =
                    (value.get("guardrailIdentifier"), value.get("guardrailVersion"))
                else {
                    return Err(Error::InvalidInput(
                        "Guardrails must be a dictionary with 'guardrailIdentifier'  \
                         and 'guardrailVersion' keys."
                            .into(),
                    ));
                };
                let text = |v: &Value| v.as_str().map(str::to_owned).unwrap_or_default();
                let trace = value.get("trace").is_some_and(|t| {
                    !matches!(t, Value::Null | Value::Bool(false))
                        && t.as_str() != Some("")
                        && t.as_f64() != Some(0.0)
                });
                chat = chat.with_guardrails(&text(id), &text(version), trace)?;
            }
            if let Some(value) = args.extra.remove("service_tier") {
                chat = chat.with_service_tier(service_tier_arg(&value, false)?)?;
            }
            if let Some(value) = args.extra.remove("system_prompt_with_tools") {
                let prompt = value
                    .as_str()
                    .ok_or_else(|| invalid("system_prompt_with_tools", "a string", &value))?;
                chat = chat.with_system_prompt_with_tools(prompt);
            }
            if let Some(value) = args.extra.remove("beta_use_converse_api") {
                // `set_beta_use_converse_api` keeps a value that is given.
                let on = value
                    .as_bool()
                    .ok_or_else(|| invalid("beta_use_converse_api", "a boolean", &value))?;
                chat = chat.with_converse_api(on);
            }
            if let Some(value) = args.extra.remove("provider_stop_sequence_key_name_map") {
                chat = chat.with_stop_sequence_keys(object_arg(
                    "provider_stop_sequence_key_name_map",
                    value,
                )?);
            }
            if let Some(value) = args.extra.remove("provider_stop_reason_key_map") {
                // ChatBedrock reads it only where `_generate` streams a
                // provider other than Anthropic, which then fails before
                // the result it shapes is returned; it has no effect.
                object_arg("provider_stop_reason_key_map", value)?;
            }
            if let Some(value) = args.extra.remove("request_metadata") {
                chat = chat.with_request_metadata(object_arg("request_metadata", value)?)?;
            }
            return Ok(Arc::new(chat));
        }
        #[cfg(feature = "google-anthropic-vertex")]
        Provider::GoogleAnthropicVertex => {
            no_body(settings)?;
            let mut rest = settings.client.clone();
            let target = vertex_target(&mut rest, conn, extras.google_credentials.clone())?;
            no_client(&rest, settings.provider)?;
            return Ok(Arc::new(langchain_anthropic::ChatAnthropicVertex::with_config(
                model,
                &target.project,
                &target.location,
                Arc::new(target.credentials),
                target.http,
            )?));
        }
        #[cfg(feature = "mistralai")]
        Provider::MistralAi => {
            use langchain_mistralai::ChatMistralAi;
            let key = conn.key(&["MISTRAL_API_KEY"])?;
            let chat =
                ChatMistralAi::with_config(model, &key, conn.http("https://api.mistral.ai/v1"))?;
            return Ok(Arc::new(with_body(chat, settings, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "groq")]
        Provider::Groq => {
            use langchain_groq::ChatGroq;
            let key = conn.key(&["GROQ_API_KEY"])?;
            let http = conn.http("https://api.groq.com/openai/v1");
            let chat = ChatGroq::with_config(model, &key, http)?;
            return Ok(Arc::new(with_body(chat, settings, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "xai")]
        Provider::Xai => {
            use langchain_xai::ChatXai;
            let key = conn.key(&["XAI_API_KEY"])?;
            let chat = ChatXai::with_config(model, &key, conn.http("https://api.x.ai/v1"))?;
            let mut client = settings.client.clone();
            if client.remove("search_parameters").is_some_and(|value| is_truthy(&value)) {
                // Python's `DeprecationWarning`; the argument is ignored.
                tracing::warn!(
                    "search_parameters (Live Search) is deprecated by xAI and is ignored. Use \
                     `ChatXAI(model=\"...\").bind_tools([{{\"type\": \"web_search\"}}])` instead."
                );
            }
            no_client(&client, settings.provider)?;
            let body = &settings.body;
            return Ok(Arc::new(with_fields(chat, body, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "deepseek")]
        Provider::DeepSeek => {
            use langchain_deepseek::ChatDeepSeek;
            let key = conn.key(&["DEEPSEEK_API_KEY"])?;
            // The crate's default base, Python's `DEFAULT_API_BASE`: with it,
            // `strict` requests go to the beta endpoint as in `ChatDeepSeek`.
            let chat =
                ChatDeepSeek::with_config(model, &key, conn.http("https://api.deepseek.com/v1"))?;
            return Ok(Arc::new(with_body(chat, settings, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "openrouter")]
        Provider::OpenRouter => {
            use langchain_openrouter::ChatOpenRouter;
            let key = conn.key(&["OPENROUTER_API_KEY"])?;
            let http = conn.http("https://openrouter.ai/api/v1");
            let mut chat = ChatOpenRouter::with_config(model, &key, http)?;
            // Python sends them in the `HTTP-Referer` and `X-Title` headers.
            let mut client = settings.client.clone();
            let app_url = take_text(&mut client, &["app_url"])?.filter(|url| !url.is_empty());
            let app_title =
                take_text(&mut client, &["app_title"])?.filter(|title| !title.is_empty());
            if app_url.is_some() || app_title.is_some() {
                chat = chat.with_app(app_url.as_deref(), app_title.as_deref())?;
            }
            no_client(&client, settings.provider)?;
            let body = &settings.body;
            return Ok(Arc::new(with_fields(chat, body, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "community")]
        Provider::Fireworks => {
            use langchain_community::chat_models::ChatFireworks;
            let key = conn.key(&["FIREWORKS_API_KEY"])?;
            let http = conn.http("https://api.fireworks.ai/inference/v1");
            let chat = ChatFireworks::with_config(model, &key, http)?;
            return Ok(Arc::new(with_body(chat, settings, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "community")]
        Provider::Together => {
            use langchain_community::chat_models::ChatTogetherAi;
            let key = conn.key(&["TOGETHER_API_KEY"])?;
            let http = conn.http("https://api.together.xyz/v1");
            let chat = ChatTogetherAi::with_config(model, &key, http)?;
            return Ok(Arc::new(with_body(chat, settings, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "community")]
        Provider::Nvidia => {
            use langchain_community::chat_models::ChatNvidia;
            let key = conn.key(&["NVIDIA_API_KEY"])?;
            let base = std::env::var("NVIDIA_BASE_URL")
                .ok()
                .filter(|b| !b.trim().is_empty())
                .unwrap_or_else(|| "https://integrate.api.nvidia.com/v1".to_owned());
            let chat = ChatNvidia::with_config(model, &key, conn.http(base.trim_end_matches('/')))?;
            return Ok(Arc::new(with_body(chat, settings, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "community")]
        Provider::LiteLlm => {
            use langchain_community::chat_models::ChatLiteLLM;
            let key = conn.key(&["LITELLM_API_KEY"])?;
            let base = std::env::var("LITELLM_API_BASE")
                .ok()
                .filter(|b| !b.trim().is_empty())
                .unwrap_or_else(|| "http://localhost:4000".to_owned());
            let chat =
                ChatLiteLLM::with_config(model, &key, conn.http(base.trim_end_matches('/')))?;
            return Ok(Arc::new(with_body(chat, settings, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "community")]
        Provider::Perplexity => {
            use langchain_community::chat_models::ChatPerplexity;
            let key = conn.key(&["PERPLEXITY_API_KEY"])?;
            let http = conn.http("https://api.perplexity.ai");
            let chat = ChatPerplexity::with_config(model, &key, http)?;
            return Ok(Arc::new(with_body(chat, settings, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "community")]
        Provider::DeepInfra => {
            use langchain_community::chat_models::ChatDeepInfra;
            let key = conn.key(&["DEEPINFRA_API_TOKEN"])?;
            let http = conn.http("https://api.deepinfra.com/v1/openai");
            let chat = ChatDeepInfra::with_config(model, &key, http)?;
            return Ok(Arc::new(with_body(chat, settings, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "community")]
        Provider::Moonshot => {
            use langchain_community::chat_models::{ChatMoonshot, MoonshotRegion};
            let key = conn.key(&["MOONSHOT_API_KEY"])?;
            let http = conn.http(MoonshotRegion::International.base_url());
            let chat = ChatMoonshot::with_config(model, &key, http)?;
            return Ok(Arc::new(with_body(chat, settings, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "community")]
        Provider::Novita => {
            use langchain_community::chat_models::ChatNovitaAi;
            let key = conn.key(&["NOVITA_API_KEY"])?;
            let http = conn.http("https://api.novita.ai/openai");
            let chat = ChatNovitaAi::with_config(model, &key, http)?;
            return Ok(Arc::new(with_body(chat, settings, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "community")]
        Provider::Baseten => {
            use langchain_community::chat_models::ChatBaseten;
            let key = conn.key(&["BASETEN_API_KEY"])?;
            let http = conn.http("https://inference.baseten.co/v1");
            let chat = ChatBaseten::with_config(model, &key, http)?;
            return Ok(Arc::new(with_body(chat, settings, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "community")]
        Provider::LlamaCpp => {
            use langchain_community::chat_models::ChatLlamaCpp;
            let http = conn.http("http://localhost:8080/v1");
            let chat = ChatLlamaCpp::with_config(model, conn.api_key.as_ref(), http)?;
            return Ok(Arc::new(with_body(chat, settings, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "community")]
        Provider::HuggingFace => {
            use langchain_community::chat_models::ChatHuggingFace;
            let variables = ["HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "HUGGINGFACEHUB_API_KEY"];
            let key = conn.key(&variables)?;
            let http = conn.http("https://router.huggingface.co/v1");
            let chat = ChatHuggingFace::with_config(model, &key, http)?;
            return Ok(Arc::new(with_body(chat, settings, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "community")]
        Provider::Ibm => {
            use langchain_community::chat_models::{
                ChatWatsonx, WatsonxScope, service_url_from_env,
            };
            let mut rest = settings.client.clone();
            let url = match take_text(&mut rest, &["url"])? {
                Some(url) => url,
                None => service_url_from_env()?,
            };
            let project = take_text(&mut rest, &["project_id"])?;
            let space = take_text(&mut rest, &["space_id"])?;
            let scope = match (project, space) {
                (Some(project), _) => WatsonxScope::Project(project),
                (None, Some(space)) => WatsonxScope::Space(space),
                (None, None) => WatsonxScope::from_env()?,
            };
            // `apikey` is `api_key`'s field, given to the connection.
            let (auth, http) = watsonx_auth(&mut rest, conn, &url)?;
            no_client(&rest, settings.provider)?;
            let chat = ChatWatsonx::with_config(model, scope, &auth, http)?;
            let body = &settings.body;
            return Ok(Arc::new(with_fields(chat, body, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "community")]
        Provider::Writer => {
            use langchain_community::chat_models::ChatWriter;
            let key = conn.key(&["WRITER_API_KEY"])?;
            let chat =
                ChatWriter::with_config(model, &key, conn.http("https://api.writer.com/v1"))?;
            return Ok(Arc::new(with_body(chat, settings, |m, k, v| m.with_body_field(k, v))?));
        }
        #[cfg(feature = "community")]
        Provider::Replicate => {
            use langchain_community::chat_models::Replicate;
            no_body(settings)?;
            let key = conn.key(&["REPLICATE_API_TOKEN"])?;
            let http = conn.http("https://api.replicate.com/v1");
            return Ok(Arc::new(Replicate::with_config(model, &key, http)?));
        }
        #[allow(unreachable_patterns)]
        _ => {}
    }
    Err(Error::Config(format!(
        "the {:?} provider is not compiled in; enable the `{}` feature of langchain",
        settings.provider,
        settings.provider.feature()
    )))
}

/// The arguments `ChatBedrock` and `ChatBedrockConverse` share, as
/// `create_aws_client` reads them.
#[cfg(feature = "aws")]
struct BedrockArgs {
    auth: langchain_aws::BedrockAuth,
    region: Option<String>,
    config: Option<HttpConfig>,
    provider: Option<String>,
    base: Option<String>,
    stop: Option<Vec<String>>,
    /// The other arguments the class takes, by name.
    extra: Map<String, Value>,
    /// `model_kwargs` with the arguments the class does not declare.
    body: Map<String, Value>,
}

/// A dict argument.
#[cfg(feature = "aws")]
fn object_arg(name: &str, value: Value) -> Result<Map<String, Value>> {
    match value {
        Value::Object(map) => Ok(map),
        other => Err(invalid(name, "a dict", &other)),
    }
}

/// `service_tier`: `priority`, `default`, `flex` or `reserved`, and for
/// `ChatBedrockConverse` also `ultrafast`.
#[cfg(feature = "aws")]
fn service_tier_arg(value: &Value, converse: bool) -> Result<langchain_aws::converse::ServiceTier> {
    use langchain_aws::converse::ServiceTier;
    Ok(match value.as_str() {
        Some("priority") => ServiceTier::Priority,
        Some("default") => ServiceTier::Default,
        Some("flex") => ServiceTier::Flex,
        Some("reserved") => ServiceTier::Reserved,
        Some("ultrafast") if converse => ServiceTier::Ultrafast,
        _ => {
            let expected = if converse {
                "'priority', 'default', 'flex', 'reserved' or 'ultrafast'"
            } else {
                "'priority', 'default', 'flex' or 'reserved'"
            };
            return Err(invalid("service_tier", expected, value));
        }
    })
}

#[cfg(feature = "aws")]
fn bedrock_args(settings: &Settings, conn: &Connection, extra: &[&str]) -> Result<BedrockArgs> {
    use langchain_aws::{AwsCredentials, BedrockAuth};
    let mut rest = settings.client.clone();
    let region = take_text(&mut rest, &["region_name", "region"])?;
    let profile = take_text(&mut rest, &["credentials_profile_name"])?;
    let key_id = take_text(&mut rest, &["aws_access_key_id"])?;
    let secret = take_text(&mut rest, &["aws_secret_access_key"])?;
    let token = take_text(&mut rest, &["aws_session_token"])?;
    let endpoint = take_text(&mut rest, &["endpoint_url"])?;
    let provider = take_text(&mut rest, &["provider"])?;
    let base = take_text(&mut rest, &["base_model_id", "base_model"])?;
    let botocore = match rest.remove("config") {
        None | Some(Value::Null) => None,
        Some(value) => Some(object_arg("config", value)?),
    };
    let stop = match rest.remove("stop_sequences").or_else(|| rest.remove("stop")) {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            serde_json::from_value::<Vec<String>>(value.clone())
                .map_err(|_| invalid("stop_sequences", "a list of strings", &value))?,
        ),
    };
    let extra = extra
        .iter()
        .filter_map(|name| Some(((*name).to_owned(), rest.remove(*name)?)))
        .filter(|(_, value)| !value.is_null())
        .collect();
    no_client(&rest, settings.provider)?;
    // `create_aws_client`: an API key wins, then explicit keys,
    // then the default chain.
    let auth = match (&conn.api_key, key_id, secret) {
        (Some(key), _, _) => BedrockAuth::ApiKey(key.clone()),
        (None, Some(id), Some(secret)) => {
            let mut credentials = AwsCredentials::new(id, SecretString::new(secret));
            if let Some(token) = token {
                credentials = credentials.with_session_token(SecretString::new(token));
            }
            BedrockAuth::Credentials(credentials)
        }
        (None, None, None) if token.is_none() => match BedrockAuth::from_env()? {
            BedrockAuth::Chain { .. } => BedrockAuth::chain(profile),
            other => other,
        },
        _ => {
            return Err(Error::InvalidInput(
                "If any of aws_access_key_id, aws_secret_access_key, or \
                 aws_session_token are specified then both aws_access_key_id and \
                 aws_secret_access_key must be specified."
                    .into(),
            ));
        }
    };
    // `endpoint_url` (or `base_url`), else the runtime of the region,
    // with the connection's timeout and retries.
    // The region as the client resolves it; when there is none, the model
    // reports that itself.
    let region = langchain_aws::resolve_region(region.as_deref(), &auth).ok();
    let url = endpoint
        .or_else(|| conn.base_url.clone())
        .or_else(|| region.as_deref().map(langchain_aws::runtime_endpoint));
    let config = match url {
        Some(url) => Some(bedrock_http(&url, botocore.as_ref(), conn)?),
        None => None,
    };
    Ok(BedrockArgs {
        auth,
        region,
        config,
        provider,
        base,
        stop,
        extra,
        body: settings.body.clone(),
    })
}

/// The client settings of a Bedrock model (`_get_effective_config`):
/// botocore's defaults, then a `config` given as a dict of botocore
/// `Config` arguments (`connect_timeout`, `read_timeout` and `retries`),
/// then `timeout` (both timeouts) and `max_retries` (`retries.max_attempts`)
/// merged on top.
#[cfg(feature = "aws")]
fn bedrock_http(
    url: &str,
    botocore: Option<&Map<String, Value>>,
    conn: &Connection,
) -> Result<HttpConfig> {
    let mut config = langchain_aws::botocore_http_config(url);
    let seconds = |name: &str, value: &Value| -> Result<Duration> {
        value
            .as_f64()
            .filter(|s| s.is_finite() && *s >= 0.0)
            .map(Duration::from_secs_f64)
            .ok_or_else(|| invalid(name, "a number of seconds", value))
    };
    let attempts = |name: &str, value: &Value| -> Result<u32> {
        value
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| invalid(name, "a non-negative integer", value))
    };
    if let Some(botocore) = botocore {
        for (name, value) in botocore {
            match name.as_str() {
                _ if value.is_null() => {}
                "connect_timeout" => config.connect_timeout = seconds(name, value)?,
                "read_timeout" => {
                    let read = seconds(name, value)?;
                    config.timeout = read;
                    config.stream_idle_timeout = read;
                }
                "retries" => {
                    let Value::Object(retries) = value else {
                        return Err(invalid("retries", "a dict", value));
                    };
                    for (key, value) in retries {
                        match key.as_str() {
                            // Retries after the first attempt.
                            "max_attempts" => {
                                config.retry.max_retries = attempts("max_attempts", value)?;
                            }
                            // Attempts, the first included.
                            "total_max_attempts" => {
                                config.retry.max_retries =
                                    attempts("total_max_attempts", value)?.saturating_sub(1);
                            }
                            "mode" if value.as_str() == Some("legacy") => {}
                            other => {
                                return Err(Error::InvalidInput(format!(
                                    "`config`: retries `{other}` = {value} cannot be applied \
                                     here; the legacy retry mode is used"
                                )));
                            }
                        }
                    }
                }
                other => {
                    return Err(Error::InvalidInput(format!(
                        "`config`: botocore setting `{other}` cannot be applied here"
                    )));
                }
            }
        }
    }
    if let Some(timeout) = conn.timeout {
        config.timeout = timeout;
        config.connect_timeout = timeout;
        config.stream_idle_timeout = timeout;
    }
    if let Some(max_retries) = conn.max_retries {
        config.retry.max_retries = max_retries;
    }
    Ok(config)
}

/// Where an Azure OpenAI model is, from `AzureChatOpenAI`'s arguments.
#[cfg(feature = "openai")]
pub(crate) struct AzureTarget {
    pub(crate) deployment: String,
    pub(crate) api: langchain_openai::AzureApi,
    pub(crate) credential: langchain_openai::AzureCredential,
    pub(crate) http: HttpConfig,
}

/// `azure_endpoint` (else `AZURE_OPENAI_ENDPOINT`), the deployment under
/// the class's names of it, `deployment` (else the model name),
/// `api_version` (`openai_api_version`; else `AZURE_OPENAI_API_VERSION`, the
/// v1 API without it), and `api_key` (else `AZURE_OPENAI_API_KEY`) or
/// `azure_ad_token` (else `AZURE_OPENAI_AD_TOKEN`), taken from `rest`.
#[cfg(feature = "openai")]
pub(crate) fn azure_target(
    rest: &mut Map<String, Value>,
    conn: &Connection,
    model: String,
    deployment: &[&str],
) -> Result<AzureTarget> {
    use langchain_openai::{AzureApi, azure_endpoint_from_env};
    if conn.base_url.is_some() {
        return Err(Error::InvalidInput(
            "`base_url` is handled before `azure_target`; pass \
             `azure_endpoint`"
                .into(),
        ));
    }
    let endpoint = match take_text(rest, &["azure_endpoint"])? {
        Some(endpoint) => endpoint,
        None => azure_endpoint_from_env()?,
    };
    let deployment = take_text(rest, deployment)?.unwrap_or(model);
    let api = match take_text(rest, &["api_version", "openai_api_version"])? {
        Some(version) => AzureApi::Versioned(version),
        None => AzureApi::from_env(),
    };
    let credential = azure_credential(rest, conn)?;
    Ok(AzureTarget { deployment, api, credential, http: conn.http(&endpoint) })
}

/// `ChatWatsonx`'s credentials and `verify`, each argument else its
/// environment variable as in LangChain: see `WatsonxAuth::resolve`.
/// `instance_id` is ignored, as the `ibm-watsonx-ai` client ignores it.
/// Returns the sign-in and the connection settings of the model.
#[cfg(feature = "community")]
fn watsonx_auth(
    rest: &mut Map<String, Value>,
    conn: &Connection,
    url: &str,
) -> Result<(langchain_community::chat_models::WatsonxAuth, HttpConfig)> {
    use langchain_community::chat_models::{
        WatsonxAuth, WatsonxCredentials, WatsonxVerify, api_key_from_env,
    };
    let verify = match rest.remove("verify") {
        None | Some(Value::Null | Value::Bool(true)) => WatsonxVerify::Default,
        Some(Value::Bool(false)) => WatsonxVerify::Off,
        Some(Value::String(path)) => WatsonxVerify::CaBundle(path.into()),
        Some(other) => {
            return Err(Error::InvalidInput(format!(
                "`verify` must be a bool or the path of a CA bundle, not {other}"
            )));
        }
    };
    let env = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
    let given_token = take_text(rest, &["token"])?;
    let token_from_env = given_token.is_none() && env("WATSONX_TOKEN").is_some();
    let credentials = WatsonxCredentials {
        api_key: conn.api_key.clone().or_else(api_key_from_env),
        token: given_token.or_else(|| env("WATSONX_TOKEN")).map(SecretString::new),
        token_from_env,
        password: take_text(rest, &["password"])?
            .or_else(|| env("WATSONX_PASSWORD"))
            .map(SecretString::new),
        username: take_text(rest, &["username"])?.or_else(|| env("WATSONX_USERNAME")),
        version: take_text(rest, &["version"])?,
    };
    let _ = take_text(rest, &["instance_id"])?;
    let mut config = conn.http(url);
    verify.apply(&mut config)?;
    let auth = WatsonxAuth::resolve(url, credentials, config.clone())?;
    Ok((auth, config))
}

/// `api_key` (else `AZURE_OPENAI_API_KEY`) or `azure_ad_token` (else
/// `AZURE_OPENAI_AD_TOKEN`), taken from `rest`.
#[cfg(feature = "openai")]
fn azure_credential(
    rest: &mut Map<String, Value>,
    conn: &Connection,
) -> Result<langchain_openai::AzureCredential> {
    use langchain_openai::AzureCredential;
    let ad_token = take_text(rest, &["azure_ad_token"])?;
    Ok(match (&conn.api_key, ad_token) {
        (Some(key), _) => AzureCredential::ApiKey(key.clone()),
        (None, Some(token)) => AzureCredential::BearerToken(SecretString::new(token)),
        (None, None) => match SecretString::from_env("AZURE_OPENAI_API_KEY") {
            Ok(key) => AzureCredential::ApiKey(key),
            Err(error) => match SecretString::from_env("AZURE_OPENAI_AD_TOKEN") {
                Ok(token) => AzureCredential::BearerToken(token),
                Err(_) => return Err(error),
            },
        },
    })
}

/// `AzureChatOpenAI(base_url=...)`: `validate_environment`'s checks (the
/// URL must hold `/openai`, and no deployment may be named, unless
/// `validate_base_url=False`), then the OpenAI SDK's `AzureOpenAI`
/// client's (`base_url` and `azure_endpoint`, which defaults to
/// `AZURE_OPENAI_ENDPOINT`, are mutually exclusive; `api_version`, else
/// `OPENAI_API_VERSION`, is required).
#[cfg(feature = "openai")]
fn azure_base_url_chat(
    rest: &mut Map<String, Value>,
    conn: &Connection,
    model: String,
    base_url: &str,
) -> Result<langchain_openai::AzureChatOpenAi> {
    let validate = match rest.remove("validate_base_url") {
        None | Some(Value::Null) => true,
        Some(value) => is_truthy(&value),
    };
    let deployment = take_text(rest, &["azure_deployment", "deployment_name"])?;
    if validate {
        if !base_url.contains("/openai") {
            return Err(Error::Value(
                "As of openai>=1.0.0, Azure endpoints should be specified via the \
                 `azure_endpoint` param not `openai_api_base` (or alias `base_url`)."
                    .into(),
            ));
        }
        if deployment.is_some() {
            return Err(Error::Value(
                "As of openai>=1.0.0, if `azure_deployment` (or alias `deployment_name`) is \
                 specified then `base_url` (or alias `openai_api_base`) should not be. If \
                 specifying `azure_deployment`/`deployment_name` then use `azure_endpoint` \
                 instead of `base_url`.\n\nFor example, you could specify:\n\n\
                 azure_endpoint=\"https://xxx.openai.azure.com/\", \
                 azure_deployment=\"my-deployment\"\n\nOr you can equivalently specify:\n\n\
                 base_url=\"https://xxx.openai.azure.com/openai/deployments/my-deployment\""
                    .into(),
            ));
        }
    }
    let endpoint = match take_text(rest, &["azure_endpoint"])? {
        Some(endpoint) => Some(endpoint),
        None => std::env::var("AZURE_OPENAI_ENDPOINT").ok(),
    };
    let credential = azure_credential(rest, conn)?;
    if endpoint.is_some() {
        return Err(Error::Value("base_url and azure_endpoint are mutually exclusive".into()));
    }
    let version = match take_text(rest, &["api_version", "openai_api_version"])? {
        Some(version) => version,
        None => std::env::var("OPENAI_API_VERSION").map_err(|_| {
            Error::Value(
                "Must provide either the `api_version` argument or the `OPENAI_API_VERSION` \
                 environment variable"
                    .into(),
            )
        })?,
    };
    langchain_openai::AzureChatOpenAi::with_base_url(
        model,
        base_url,
        &version,
        &credential,
        conn.http(base_url),
    )
}

/// `AzureOpenAIEmbeddings(base_url=...)`: its `validate_environment`
/// checks (without `azure_endpoint` the URL must hold `/openai`, and no
/// deployment may be named, unless `validate_base_url=False`), then the
/// OpenAI SDK's (`base_url` and `azure_endpoint`, which defaults to
/// `AZURE_OPENAI_ENDPOINT`, are mutually exclusive). `api_version` defaults
/// to `OPENAI_API_VERSION`, else `2023-05-15`.
#[cfg(feature = "openai")]
pub(crate) fn azure_base_url_embeddings(
    rest: &mut Map<String, Value>,
    conn: &Connection,
    model: String,
    base_url: &str,
) -> Result<langchain_openai::AzureOpenAiEmbeddings> {
    let validate = match rest.remove("validate_base_url") {
        None | Some(Value::Null) => true,
        Some(value) => is_truthy(&value),
    };
    let deployment = take_text(rest, &["azure_deployment", "deployment"])?;
    let endpoint = match take_text(rest, &["azure_endpoint"])? {
        Some(endpoint) => Some(endpoint),
        None => std::env::var("AZURE_OPENAI_ENDPOINT").ok(),
    };
    if validate {
        if endpoint.is_none() && !base_url.contains("/openai") {
            return Err(Error::Value(
                "As of openai>=1.0.0, Azure endpoints should be specified via the \
                 `azure_endpoint` param not `openai_api_base` (or alias `base_url`). "
                    .into(),
            ));
        }
        if deployment.is_some() {
            return Err(Error::Value(
                "As of openai>=1.0.0, if `deployment` (or alias `azure_deployment`) is \
                 specified then `openai_api_base` (or alias `base_url`) should not be. \
                 Instead use `deployment` (or alias `azure_deployment`) and `azure_endpoint`."
                    .into(),
            ));
        }
    }
    let credential = azure_credential(rest, conn)?;
    if endpoint.is_some() {
        return Err(Error::Value("base_url and azure_endpoint are mutually exclusive".into()));
    }
    let version = match take_text(rest, &["api_version", "openai_api_version"])? {
        Some(version) => version,
        None => std::env::var("OPENAI_API_VERSION").unwrap_or_else(|_| "2023-05-15".into()),
    };
    langchain_openai::AzureOpenAiEmbeddings::with_base_url(
        model,
        base_url,
        &version,
        &credential,
        conn.http(base_url),
    )
}

/// Where a Vertex AI model is, from `ChatVertexAI`'s arguments.
#[cfg(feature = "google-vertexai")]
pub(crate) struct VertexTarget {
    pub(crate) project: String,
    pub(crate) location: String,
    pub(crate) credentials: langchain_google_vertexai::GoogleCredentials,
    pub(crate) http: HttpConfig,
}

/// `credentials` (else Application Default Credentials), `project` (else
/// `GOOGLE_CLOUD_PROJECT` or the credentials' project), `location` (else
/// `GOOGLE_CLOUD_LOCATION` or `us-central1`) and `base_url` (or the host
/// `api_endpoint`, else the location's endpoint).
#[cfg(feature = "google-vertexai")]
pub(crate) fn vertex_target(
    rest: &mut Map<String, Value>,
    conn: &Connection,
    credentials: Option<langchain_google_vertexai::GoogleCredentials>,
) -> Result<VertexTarget> {
    use langchain_google_vertexai::{
        GoogleCredentials, endpoint, location_from_env, project_from_env,
    };
    if conn.api_key.is_some() {
        return Err(Error::InvalidInput(
            "`api_key` is not supported for Vertex AI here; pass `credentials`".into(),
        ));
    }
    let credentials = match credentials {
        Some(credentials) => credentials,
        None => GoogleCredentials::application_default()?,
    };
    let project = match take_text(rest, &["project"])? {
        Some(project) => project,
        None => project_from_env(&credentials)?,
    };
    let location = take_text(rest, &["location"])?.unwrap_or_else(location_from_env);
    // `api_endpoint` is a host, as the Vertex AI SDK takes it.
    let base_url = match take_text(rest, &["api_endpoint"])? {
        Some(url) if url.contains("://") => url,
        Some(host) => format!("https://{}/v1", host.trim_end_matches('/')),
        None => endpoint(&location)?,
    };
    Ok(VertexTarget { project, location, credentials, http: conn.http(&base_url) })
}

/// A shared model as a sized [`ChatModel`], for [`RateLimited`].
struct Shared(Arc<dyn ChatModel>);

#[async_trait]
impl ChatModel for Shared {
    fn provider(&self) -> &str {
        self.0.provider()
    }

    fn model_name(&self) -> &str {
        self.0.model_name()
    }

    fn profile(&self) -> Option<ModelProfile> {
        self.0.profile()
    }

    fn supports_native_structured_output(&self) -> bool {
        self.0.supports_native_structured_output()
    }

    fn structured_output_style(&self, request: &ChatRequest) -> StructuredOutputStyle {
        self.0.structured_output_style(request)
    }

    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        self.0.llm_string(call, settings)
    }

    fn supports_media(&self, media_type: &str) -> bool {
        self.0.supports_media(media_type)
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        self.0.generate(request).await
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        self.0.stream(request).await
    }

    async fn get_num_tokens_from_messages(
        &self,
        messages: &[langchain_core::Message],
        tools: Option<&[langchain_core::tools::ToolDefinition]>,
    ) -> Result<u64> {
        self.0.get_num_tokens_from_messages(messages, tools).await
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn splits_known_prefixes_and_infers_like_langchain() {
        let parse = |m: &str| parse_model(m, None).unwrap();
        assert_eq!(parse("anthropic:claude-x"), ("claude-x".into(), "anthropic".into()));
        assert_eq!(parse("ollama:llama3:8b"), ("llama3:8b".into(), "ollama".into()));
        // Python-only providers split too.
        assert_eq!(parse("bedrock:m"), ("m".into(), "bedrock".into()));
        assert_eq!(parse("gpt-5"), ("gpt-5".into(), "openai".into()));
        assert_eq!(parse("o3-mini").1, "openai");
        assert_eq!(parse("Claude-Opus").1, "anthropic");
        assert_eq!(parse("command-r").1, "cohere");
        assert_eq!(parse("accounts/fireworks/models/x").1, "fireworks");
        assert_eq!(parse("gemini-2.5-flash").1, "google_vertexai");
        assert_eq!(parse("amazon.nova").1, "bedrock");
        assert_eq!(parse("mixtral-8x7b").1, "mistralai");
        assert_eq!(parse("deepseek-chat").1, "deepseek");
        assert_eq!(parse("grok-4").1, "xai");
        assert_eq!(parse("sonar-pro").1, "perplexity");
        assert_eq!(parse("solar-pro").1, "upstage");
        // An explicit provider is normalized and the name kept whole.
        let explicit = parse_model("openai:gpt-5", Some("Azure-OpenAI")).unwrap();
        assert_eq!(explicit, ("openai:gpt-5".into(), "azure_openai".into()));
        // A prefix that is not a key is not split; aliases are not keys.
        assert!(parse_model("llama3:8b", None).is_err());
        assert!(parse_model("google:gemini", None).is_err());
        assert!(parse_model("o4-mini", None).is_err());
    }

    #[test]
    fn errors_read_like_langchain() {
        let error = parse_model("llama3", None).unwrap_err();
        let text = error.to_string();
        assert!(
            text.contains("Unable to infer model provider for model='llama3'. Please specify"),
            "{text}"
        );
        // Python's `sorted(_BUILTIN_PROVIDERS)`: its providers without a Rust
        // integration included, this workspace's own ones left out.
        let python = "Supported providers: anthropic, anthropic_bedrock, azure_ai, azure_openai, \
                      baseten, bedrock, bedrock_converse, bedrock_mantle_anthropic, \
                      bedrock_mantle_openai, cohere, deepseek, fireworks, \
                      google_anthropic_vertex, google_genai, google_vertexai, groq, \
                      huggingface, ibm, langsmith, litellm, meta, mistralai, nvidia, ollama, \
                      openai, openrouter, perplexity, together, upstage, xai\n\n";
        assert!(text.contains(python), "{text}");
        let error = parse_model_name("x").unwrap_err().to_string();
        assert!(error.contains("model='x'"), "{error}");
        let error = resolve_provider("acme").unwrap_err().to_string();
        assert!(error.contains("Unsupported provider='acme'.\n\nSupported model providers"));
        assert!(error.ends_with("together, upstage, xai"), "{error}");
        let error = parse_model_name("upstage:m").unwrap_err();
        assert!(matches!(&error, Error::Config(m) if m.contains("'upstage' has no Rust")));
    }

    #[test]
    fn providers_have_python_keys() {
        for provider in PROVIDERS {
            assert_eq!(Provider::parse(provider.as_str()), Some(provider));
        }
        assert_eq!(Provider::parse("google-genai"), Some(Provider::GoogleGenAi));
        assert_eq!(Provider::parse("mistral"), None);
        assert_eq!(Provider::infer("claude-x"), Some(Provider::Anthropic));
        assert_eq!(Provider::infer("amazon.nova"), Some(Provider::Bedrock));
    }

    #[test]
    fn configurable_parameters_follow_the_prefix_and_fields() {
        let model = InitChatModel::configurable().config_prefix("foo").build_configurable();
        assert_eq!(model.config_prefix(), "foo_");
        let configurable: Map<String, Value> = serde_json::from_value(serde_json::json!({
            "foo_model": "gpt-5", "foo_temperature": 0.5, "model": "x", "foo_model_provider": "openai"
        }))
        .unwrap();
        let params = model.model_params(&configurable);
        assert_eq!(params.len(), 2);
        assert_eq!(params["model"], "gpt-5");
        let any = InitChatModel::new("gpt-5")
            .configurable_fields(ConfigurableFields::Any)
            .config_prefix("foo_")
            .build_configurable();
        assert_eq!(any.model_params(&configurable).len(), 3);
        let configured = any.with_config(&configurable);
        assert_eq!(configured.default_config()["temperature"], 0.5);
        assert_eq!(configured.default_config()["model"], "gpt-5");
        assert_eq!(any.model_name(), "gpt-5");
        assert_eq!(any.provider(), "openai");
        let prefixed = InitChatModel::new("anthropic:claude-x").build_configurable();
        assert_eq!((prefixed.provider(), prefixed.model_name()), ("anthropic", "claude-x"));
    }

    #[test]
    fn no_model_is_configurable_and_needs_one_per_request() {
        let model = InitChatModel::configurable().build().unwrap();
        assert_eq!(model.provider(), "");
        let fields = InitChatModel::configurable().build_configurable();
        assert_eq!(
            fields.configurable_fields(),
            &ConfigurableFields::Fields(vec!["model".into(), "model_provider".into()])
        );
        let error = fields.resolve(&Map::new()).err().unwrap();
        assert!(error.to_string().contains("no model to use"), "{error}");
    }

    #[test]
    fn standard_parameters_are_checked() {
        let bad = |name: &str, value: Value| {
            let params: Map<String, Value> =
                [("model".to_owned(), Value::from("gpt-5")), (name.to_owned(), value)]
                    .into_iter()
                    .collect();
            settings(&params, None).err().unwrap().to_string()
        };
        assert!(bad("temperature", Value::from("hot")).contains("`temperature` must be a number"));
        assert!(bad("max_tokens", Value::from(-1)).contains("non-negative integer"));
        assert!(bad("disable_streaming", Value::from("x")).contains("'tool_calling'"));
        assert!(bad("timeout", Value::from(-1.0)).contains("seconds"));
    }

    fn params(value: Value) -> Map<String, Value> {
        serde_json::from_value(value).unwrap()
    }

    fn error_of(value: Value) -> String {
        settings(&params(value), None).err().unwrap().to_string()
    }

    #[test]
    fn model_kwargs_and_unknown_arguments_are_flattened_into_the_body() {
        let settings = settings(
            &params(serde_json::json!({
                "model": "gpt-5",
                "foo": 1,
                "top_p": 0.5,
                "model_kwargs": {"top_k": 3},
                "extra_body": {"x": true},
            })),
            None,
        )
        .unwrap();
        let body = serde_json::json!({"foo": 1, "top_p": 0.5, "top_k": 3, "x": true});
        assert_eq!(Value::Object(settings.body), body);
        assert!(settings.client.is_empty());
    }

    #[test]
    fn an_argument_also_in_model_kwargs_is_supplied_twice() {
        let error = error_of(serde_json::json!({
            "model": "gpt-5", "foo": 1, "model_kwargs": {"foo": 2}
        }));
        assert_eq!(error, "invalid input: Found foo supplied twice.");
        let error = error_of(serde_json::json!({"model": "gpt-5", "model_kwargs": {"model": "x"}}));
        assert!(error.ends_with("Found model supplied twice."), "{error}");
        let error = error_of(serde_json::json!({"model": "gpt-5", "model_kwargs": 3}));
        assert!(error.contains("`model_kwargs` must be a dict"), "{error}");
    }

    #[test]
    fn declared_fields_in_model_kwargs_follow_the_class() {
        // `langchain_core`'s `_build_model_kwargs` moves them out.
        let moved = settings(
            &params(serde_json::json!({
                "model": "gpt-5", "model_kwargs": {"temperature": 0.5, "seed": 1}
            })),
            None,
        )
        .unwrap();
        assert_eq!(moved.defaults.temperature, Some(0.5));
        assert_eq!(Value::Object(moved.body), serde_json::json!({"seed": 1}));
        // `ChatGroq.build_extra` refuses them.
        let error = error_of(serde_json::json!({
            "model": "groq:llama", "model_kwargs": {"temperature": 0.5}
        }));
        assert!(
            error.ends_with(
                "Parameters {'temperature'} should be specified explicitly. Instead they were \
                 passed in as part of `model_kwargs` parameter."
            ),
            "{error}"
        );
    }

    #[test]
    fn constructor_fields_are_not_body_fields() {
        let settings = settings(
            &params(serde_json::json!({
                "model": "gpt-5",
                "streaming": false,
                "use_responses_api": false,
                "stream_usage": true,
                "organization": "org",
                "default_headers": {"x-a": "b"},
                "openai_api_key": "k",
                "request_timeout": 3,
                "max_completion_tokens": 9,
            })),
            None,
        )
        .unwrap();
        assert!(settings.body.is_empty(), "{:?}", settings.body);
        let mut client: Vec<&str> = settings.client.keys().map(String::as_str).collect();
        client.sort_unstable();
        assert_eq!(client, ["default_headers", "organization"]);
        assert_eq!(settings.connection.api_key.unwrap().expose(), "k");
        assert_eq!(settings.connection.timeout, Some(Duration::from_secs(3)));
        assert_eq!(settings.defaults.max_tokens, Some(9));
        let mut client = settings.client.clone();
        client.remove("organization");
        let error = no_client(&client, Provider::OpenAi).unwrap_err().to_string();
        assert!(
            error.contains("`default_headers` is an argument of ChatOpenAI that init_chat_model"),
            "{error}"
        );
        // A name and its alias are one argument.
        let error = error_of(serde_json::json!({
            "model": "gpt-5", "api_key": "a", "openai_api_key": "b"
        }));
        assert!(error.contains("`openai_api_key` and `api_key` are the same argument"), "{error}");
    }

    #[test]
    fn names_are_those_of_the_provider_class() {
        // `openai_api_key` is not a field of `ChatGroq`: it goes to
        // `model_kwargs`, as Python's `build_extra` moves it.
        let groq = settings(
            &params(serde_json::json!({"model": "groq:llama", "openai_api_key": "k"})),
            None,
        )
        .unwrap();
        assert!(groq.connection.api_key.is_none());
        assert_eq!(groq.body["openai_api_key"], "k");
        // Body fields under their body names, sent when the class sends them.
        let mistral =
            settings(&params(serde_json::json!({"model": "mistralai:m", "safe_mode": true})), None)
                .unwrap();
        assert_eq!(Value::Object(mistral.body), serde_json::json!({"safe_prompt": true}));
        let perplexity = settings(
            &params(serde_json::json!({
                "model": "sonar", "return_images": false, "search_mode": "web"
            })),
            None,
        )
        .unwrap();
        assert_eq!(Value::Object(perplexity.body), serde_json::json!({"search_mode": "web"}));
        let openrouter = settings(
            &params(serde_json::json!({
                "model": "openrouter:m", "n": 1, "openrouter_provider": {"order": ["a"]}
            })),
            None,
        )
        .unwrap();
        assert_eq!(
            Value::Object(openrouter.body),
            serde_json::json!({"provider": {"order": ["a"]}})
        );
    }

    #[test]
    fn falsy_models_are_left_out_of_the_defaults() {
        let model = InitChatModel::new("").model_provider("").build_configurable();
        assert!(model.default_config().is_empty(), "{:?}", model.default_config());
        assert_eq!(
            model.configurable_fields(),
            &ConfigurableFields::Fields(vec!["model".into(), "model_provider".into()])
        );
    }

    #[test]
    fn with_config_keeps_the_other_keys() {
        let model = InitChatModel::new("gpt-5")
            .configurable_fields(ConfigurableFields::Fields(vec!["temperature".into()]))
            .config_prefix("foo")
            .build_configurable();
        let configurable = params(serde_json::json!({
            "foo_temperature": 0.5, "foo_model": "gpt-4.1", "thread_id": "t"
        }));
        let configured = model.with_config(&configurable);
        assert_eq!(configured.default_config()["temperature"], 0.5);
        assert_eq!(configured.default_config()["model"], "gpt-5");
        let kept = serde_json::json!({"foo_model": "gpt-4.1", "thread_id": "t"});
        assert_eq!(Value::Object(configured.bound_configurable().clone()), kept);
        let request =
            ChatRequest::default().with_configurable(params(serde_json::json!({"thread_id": "u"})));
        let bound = configured.bound_request(&request);
        assert_eq!(bound.configurable["thread_id"], "u");
        assert_eq!(bound.configurable["foo_model"], "gpt-4.1");
    }

    #[cfg(feature = "community")]
    #[test]
    fn cloud_pak_credentials_are_checked_as_in_python() {
        let build = |kwargs: &[(&str, &str)]| {
            let mut init = InitChatModel::new("ibm:m")
                .api_key(SecretString::new("k"))
                .kwarg("project_id", "p".into());
            for (name, value) in kwargs {
                init = init.kwarg(*name, (*value).into());
            }
            init.build().err().map(|error| error.to_string())
        };
        // Any URL off IBM Cloud is Cloud Pak for Data: an API key needs a user.
        let error = build(&[("url", "https://cpd.example.com")]).unwrap();
        assert!(error.contains("Did not find username, please add an environment variable"));
        assert!(build(&[("url", "https://cpd.example.com"), ("username", "u")]).is_none());
        let error = build(&[("url", "http://cpd.example.com"), ("username", "u")]).unwrap();
        assert!(error.contains("`url` must start with `https://`."), "{error}");
        let error = build(&[("url", "https://cpd.example.com"), ("verify", "x")]).unwrap();
        assert!(error.contains("cannot read the CA bundle `x`"), "{error}");
        // IBM Cloud: the API key goes to IAM.
        assert!(build(&[("url", "https://us-south.ml.cloud.ibm.com")]).is_none());
    }

    #[cfg(not(feature = "openai"))]
    #[test]
    fn missing_feature_is_a_config_error() {
        let error = init_chat_model("openai:gpt-5").err().unwrap();
        assert!(matches!(error, Error::Config(ref m) if m.contains("`openai`")), "{error}");
    }

    #[cfg(not(feature = "community"))]
    #[test]
    fn missing_community_feature_is_a_config_error() {
        let error = init_chat_model("perplexity:sonar").err().unwrap();
        assert!(matches!(error, Error::Config(ref m) if m.contains("`community`")), "{error}");
    }

    #[cfg(feature = "community")]
    #[test]
    fn builds_llamacpp_without_keys() {
        let model = init_chat_model("llamacpp:local").unwrap();
        assert_eq!((model.provider(), model.model_name()), ("llamacpp", "local"));
    }

    #[cfg(feature = "ollama")]
    #[test]
    fn builds_ollama_without_keys() {
        let model = init_chat_model("ollama:llama3").unwrap();
        assert_eq!(model.provider(), "ollama");
        let error = InitChatModel::new("ollama:llama3").kwarg("top_k", 3.into()).build().err();
        assert!(error.unwrap().to_string().contains("Received unsupported arguments"));
    }
}
