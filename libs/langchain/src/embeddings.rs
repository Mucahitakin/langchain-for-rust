//! Choosing an embedding model by name, LangChain's `init_embeddings`, and
//! the core embeddings types (`langchain.embeddings` exports both).

use std::sync::Arc;
use std::time::Duration;

pub use langchain_core::embeddings::*;
use langchain_core::utils::python::{repr_str_list, repr_value};
use langchain_core::{Error, Result, SecretString};
use serde_json::{Map, Value};

use crate::chat_models::{Connection, build_extra, no_more, take_text, take_u32};

/// LangChain's embedding providers and their packages, in its order.
const PROVIDERS: [(&str, &str); 10] = [
    ("azure_ai", "langchain-azure-ai.embeddings"),
    ("azure_openai", "langchain-openai"),
    ("bedrock", "langchain-aws"),
    ("cohere", "langchain-cohere"),
    ("google_genai", "langchain-google-genai"),
    ("google_vertexai", "langchain-google-vertexai"),
    ("huggingface", "langchain-huggingface"),
    ("mistralai", "langchain-mistralai"),
    ("ollama", "langchain-ollama"),
    ("openai", "langchain-openai"),
];

/// Python's `dict_keys([...])` of the provider keys.
fn dict_keys() -> String {
    let keys: Vec<&str> = PROVIDERS.iter().map(|(key, _)| *key).collect();
    format!("dict_keys({})", repr_str_list(&keys))
}

fn unsupported(provider: &str) -> Error {
    let list: Vec<String> =
        PROVIDERS.iter().map(|(key, package)| format!("  - {key}: {package}")).collect();
    Error::InvalidInput(format!(
        "Provider '{provider}' is not supported.\nSupported providers and their required \
         packages:\n{}",
        list.join("\n")
    ))
}

/// LangChain's `_parse_model_string`: `"provider:model"`, the provider
/// lowercased and both parts trimmed.
fn parse_model_string(model_name: &str) -> Result<(String, String)> {
    let Some((provider, model)) = model_name.split_once(':') else {
        return Err(Error::InvalidInput(format!(
            "Invalid model format '{model_name}'.\nModel name must be in format \
             'provider:model-name'\nExample valid model strings:\n  - \
             openai:text-embedding-3-small\n  - bedrock:amazon.titan-embed-text-v1\n  - \
             cohere:embed-english-v3.0\nSupported providers: {}",
            dict_keys()
        )));
    };
    let provider = provider.to_lowercase().trim().to_owned();
    let model = model.trim().to_owned();
    if !PROVIDERS.iter().any(|(key, _)| *key == provider) {
        return Err(unsupported(&provider));
    }
    if model.is_empty() {
        return Err(Error::InvalidInput("Model name cannot be empty".into()));
    }
    Ok((provider, model))
}

/// LangChain's `_infer_model_and_provider`: the provider key and the model
/// name.
pub fn infer_model_and_provider(model: &str, provider: Option<&str>) -> Result<(String, String)> {
    if model.trim().is_empty() {
        return Err(Error::InvalidInput("Model name cannot be empty".into()));
    }
    let (provider, model) = match provider {
        None if model.contains(':') => {
            let (provider, model) = parse_model_string(model)?;
            (Some(provider), model)
        }
        provider => (provider.map(str::to_owned), model.to_owned()),
    };
    let Some(provider) = provider.filter(|p| !p.is_empty()) else {
        return Err(Error::InvalidInput(format!(
            "Must specify either:\n1. A model string in format 'provider:model-name'\n   \
             Example: 'openai:text-embedding-3-small'\n2. Or explicitly set provider from: {}",
            dict_keys()
        )));
    };
    if !PROVIDERS.iter().any(|(key, _)| *key == provider) {
        return Err(unsupported(&provider));
    }
    Ok((provider, model))
}

/// Creates an embedding model from `"provider:model"`, such as
/// `"openai:text-embedding-3-small"`, LangChain's `init_embeddings(model)`.
/// For the provider and other arguments, use [`InitEmbeddings`].
pub fn init_embeddings(model: &str) -> Result<Arc<dyn Embeddings>> {
    InitEmbeddings::new(model).build()
}

/// LangChain's `init_embeddings` with its arguments: `provider=` and the
/// keyword arguments of each embedding class, under its field names and
/// aliases. Besides the connection (`api_key`, `base_url`, `timeout`,
/// `max_retries`): `dimensions` (OpenAI, Azure OpenAI, Vertex AI),
/// `azure_endpoint`, `azure_deployment`, `api_version` and `azure_ad_token`
/// (Azure OpenAI), `truncate` (Cohere), `task_type` and
/// `output_dimensionality` (Google GenAI), and `project` and `location`
/// (Vertex AI). OpenAI and Azure OpenAI apply `OpenAIEmbeddings`'
/// `build_extra`: arguments the class does not declare are sent in the
/// request body with `model_kwargs`, an argument also in `model_kwargs` is
/// `Found {name} supplied twice.`, a declared field inside `model_kwargs`
/// is refused, and the class's other arguments (`chunk_size`,
/// `deployment`, `tiktoken_enabled`, ...) are refused unless they ask for
/// what the client here does anyway (`check_embedding_ctx_length=False`,
/// `skip_empty=False`, `show_progress_bar=False`, `tiktoken_enabled=True`).
/// Other providers refuse other arguments. `huggingface` (Python's local
/// `HuggingFaceEmbeddings`) has no Rust implementation and fails.
#[derive(Clone, Default)]
pub struct InitEmbeddings {
    model: String,
    provider: Option<String>,
    api_key: Option<SecretString>,
    kwargs: Map<String, Value>,
    #[cfg(feature = "google-vertexai")]
    google_credentials: Option<langchain_google_vertexai::GoogleCredentials>,
}

impl InitEmbeddings {
    /// For `model`, `"provider:model"` or a model name with
    /// [`provider`](Self::provider).
    pub fn new(model: impl Into<String>) -> Self {
        Self { model: model.into(), ..Self::default() }
    }

    /// `provider=`.
    #[must_use]
    pub fn provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = Some(provider.into());
        self
    }

    /// `api_key=`, instead of the provider's environment variable.
    #[must_use]
    pub fn api_key(mut self, api_key: SecretString) -> Self {
        self.api_key = Some(api_key);
        self
    }

    /// `base_url=`, instead of the provider's endpoint.
    #[must_use]
    pub fn base_url(self, base_url: impl Into<String>) -> Self {
        self.kwarg("base_url", Value::String(base_url.into()))
    }

    /// `timeout=`, the time each HTTP request may take.
    #[must_use]
    pub fn timeout(self, timeout: Duration) -> Self {
        self.kwarg("timeout", Value::from(timeout.as_secs_f64()))
    }

    /// `max_retries=`, retries after the first attempt.
    #[must_use]
    pub fn max_retries(self, max_retries: u32) -> Self {
        self.kwarg("max_retries", Value::from(max_retries))
    }

    /// Any other keyword argument.
    #[must_use]
    pub fn kwarg(mut self, name: impl Into<String>, value: Value) -> Self {
        self.kwargs.insert(name.into(), value);
        self
    }

    /// `credentials=` of `VertexAIEmbeddings`, instead of Application Default
    /// Credentials.
    #[cfg(feature = "google-vertexai")]
    #[must_use]
    pub fn google_credentials(
        mut self,
        credentials: langchain_google_vertexai::GoogleCredentials,
    ) -> Self {
        self.google_credentials = Some(credentials);
        self
    }

    /// The embedding model.
    pub fn build(self) -> Result<Arc<dyn Embeddings>> {
        if self.model.is_empty() {
            let keys: Vec<&str> = PROVIDERS.iter().map(|(key, _)| *key).collect();
            return Err(Error::InvalidInput(format!(
                "Must specify model name. Supported providers are: {}",
                keys.join(", ")
            )));
        }
        let (provider, model) = infer_model_and_provider(&self.model, self.provider.as_deref())?;
        let mut rest = self.kwargs.clone();
        // `OpenAIEmbeddings.build_extra`, on `cls(model=model, **kwargs)`.
        let body = match openai_fields(&provider) {
            Some(fields) => {
                rest.insert("model".into(), Value::String(model.clone()));
                let known = |name: &str| STANDARD.contains(&name) || fields.contains(&name);
                let body = build_extra(&mut rest, known, |name| fields.contains(&name), true)?;
                rest.remove("model");
                body
            }
            None => Map::new(),
        };
        rest.retain(|_, value| !value.is_null());
        let connection = connection(&mut rest, self.api_key.clone(), &provider)?;
        let built = create(&provider, model, &connection, &mut rest, body, &self)?;
        if let Some(name) = rest.keys().next().filter(|_| openai_fields(&provider).is_some()) {
            let class = if provider == "azure_openai" {
                "AzureOpenAIEmbeddings"
            } else {
                "OpenAIEmbeddings"
            };
            return Err(Error::InvalidInput(format!(
                "`{name}` is an argument of {class} that init_embeddings cannot apply here"
            )));
        }
        no_more(&rest, &provider)?;
        Ok(built)
    }
}

/// The connection parameters every embedding model takes, under the names
/// of [`InitEmbeddings`]'s methods.
const STANDARD: [&str; 4] = ["api_key", "base_url", "timeout", "max_retries"];

/// `OpenAIEmbeddings`' fields and aliases.
const OPENAI_EMBEDDINGS_FIELDS: &[&str] = &[
    "client",
    "async_client",
    "model",
    "dimensions",
    "deployment",
    "openai_api_version",
    "api_version",
    "openai_api_base",
    "base_url",
    "openai_api_type",
    "openai_proxy",
    "embedding_ctx_length",
    "openai_api_key",
    "api_key",
    "openai_organization",
    "organization",
    "allowed_special",
    "disallowed_special",
    "chunk_size",
    "max_retries",
    "request_timeout",
    "timeout",
    "headers",
    "tiktoken_enabled",
    "tiktoken_model_name",
    "show_progress_bar",
    "model_kwargs",
    "skip_empty",
    "default_headers",
    "default_query",
    "retry_min_seconds",
    "retry_max_seconds",
    "http_client",
    "http_async_client",
    "check_embedding_ctx_length",
];

/// `AzureOpenAIEmbeddings`' fields and aliases besides those of
/// `OpenAIEmbeddings`.
const AZURE_EMBEDDINGS_FIELDS: &[&str] = &[
    "azure_endpoint",
    "azure_deployment",
    "azure_ad_token",
    "azure_ad_token_provider",
    "azure_ad_async_token_provider",
    "validate_base_url",
];

/// The fields of the provider's class when it is `OpenAIEmbeddings` or
/// `AzureOpenAIEmbeddings`, whose `build_extra` sends other arguments in
/// the request body.
fn openai_fields(provider: &str) -> Option<Vec<&'static str>> {
    match provider {
        "openai" => Some(OPENAI_EMBEDDINGS_FIELDS.to_vec()),
        "azure_openai" => {
            Some(OPENAI_EMBEDDINGS_FIELDS.iter().chain(AZURE_EMBEDDINGS_FIELDS).copied().collect())
        }
        _ => None,
    }
}

/// Arguments of `OpenAIEmbeddings` whose value asks for what the client here
/// does anyway: no token-length splitting, empty inputs embedded, no
/// progress bar.
#[cfg(feature = "openai")]
fn drop_no_effect(rest: &mut Map<String, Value>) {
    for (name, value) in [
        ("check_embedding_ctx_length", false),
        ("skip_empty", false),
        ("show_progress_bar", false),
        ("tiktoken_enabled", true),
    ] {
        if rest.get(name) == Some(&Value::Bool(value)) {
            rest.remove(name);
        }
    }
}

/// The connection arguments, under the names (and Pydantic aliases) the
/// provider's class gives them, besides [`STANDARD`]: `openai_api_key`,
/// `openai_api_base` and `request_timeout` (OpenAI, Azure OpenAI),
/// `cohere_api_key` and `request_timeout` (Cohere), `google_api_key` (Google
/// GenAI), and `mistral_api_key` and `endpoint` (Mistral AI).
fn connection(
    rest: &mut Map<String, Value>,
    api_key: Option<SecretString>,
    provider: &str,
) -> Result<Connection> {
    let (key_names, url_names, timeout_names): (&[&str], &[&str], &[&str]) = match provider {
        "openai" | "azure_openai" => (
            &["api_key", "openai_api_key"],
            &["base_url", "openai_api_base"],
            &["timeout", "request_timeout"],
        ),
        "cohere" => {
            (&["api_key", "cohere_api_key"], &["base_url"], &["timeout", "request_timeout"])
        }
        "google_genai" => (&["api_key", "google_api_key"], &["base_url"], &["timeout"]),
        "mistralai" => (&["api_key", "mistral_api_key"], &["base_url", "endpoint"], &["timeout"]),
        _ => (&["api_key"], &["base_url"], &["timeout"]),
    };
    let api_key = match take_text(rest, key_names)? {
        Some(key) => Some(SecretString::new(key)),
        None => api_key,
    };
    let base_url = take_text(rest, url_names)?;
    let timeout = match take_number(rest, timeout_names)? {
        None => None,
        Some(seconds) => Some(Duration::try_from_secs_f64(seconds).map_err(|_| {
            Error::InvalidInput(format!(
                "`timeout` must be a non-negative number of seconds, got {seconds}"
            ))
        })?),
    };
    let max_retries = take_u32(rest, &["max_retries"])?;
    Ok(Connection { api_key, base_url, timeout, max_retries })
}

/// Removes the first of `names` from `rest`: its number.
fn take_number(rest: &mut Map<String, Value>, names: &[&str]) -> Result<Option<f64>> {
    let mut found = None;
    for name in names {
        if let Some(value) = rest.remove(*name).filter(|v| !v.is_null()) {
            let number = value.as_f64().ok_or_else(|| {
                Error::InvalidInput(format!(
                    "`{name}` must be a number, got {}",
                    repr_value(&value)
                ))
            })?;
            found = found.or(Some(number));
        }
    }
    Ok(found)
}

/// The provider's embedding model, with the arguments it takes removed from
/// `rest`.
#[allow(unreachable_code, unused_variables, clippy::too_many_lines)]
fn create(
    provider: &str,
    model: String,
    conn: &Connection,
    rest: &mut Map<String, Value>,
    body: Map<String, Value>,
    options: &InitEmbeddings,
) -> Result<Arc<dyn Embeddings>> {
    let feature = match provider {
        "openai" => {
            #[cfg(feature = "openai")]
            {
                let key = conn.key(&["OPENAI_API_KEY"])?;
                let http = conn.http("https://api.openai.com/v1");
                let mut embeddings =
                    langchain_openai::OpenAiEmbeddings::with_config(model, &key, http)?;
                if let Some(dimensions) = take_u32(rest, &["dimensions"])? {
                    embeddings = embeddings.with_dimensions(dimensions);
                }
                drop_no_effect(rest);
                for (name, value) in body {
                    embeddings = embeddings.with_body_field(name, value)?;
                }
                return Ok(Arc::new(embeddings));
            }
            "openai"
        }
        "azure_openai" => {
            #[cfg(feature = "openai")]
            {
                let mut embeddings = match conn.base_url.clone() {
                    Some(base_url) => {
                        crate::chat_models::azure_base_url_embeddings(rest, conn, model, &base_url)?
                    }
                    None => {
                        let azure = crate::chat_models::azure_target(
                            rest,
                            conn,
                            model,
                            &["azure_deployment", "deployment"],
                        )?;
                        langchain_openai::AzureOpenAiEmbeddings::with_config(
                            azure.deployment,
                            azure.api,
                            &azure.credential,
                            azure.http,
                        )?
                    }
                };
                if let Some(dimensions) = take_u32(rest, &["dimensions"])? {
                    embeddings = embeddings.with_dimensions(dimensions);
                }
                drop_no_effect(rest);
                for (name, value) in body {
                    embeddings = embeddings.with_body_field(name, value)?;
                }
                return Ok(Arc::new(embeddings));
            }
            "openai"
        }
        "cohere" => {
            #[cfg(feature = "cohere")]
            {
                use langchain_cohere::{CohereEmbeddings, Truncate};
                let key = conn.key(&["CO_API_KEY", "COHERE_API_KEY"])?;
                let http = conn.http("https://api.cohere.com");
                let mut embeddings = CohereEmbeddings::with_config(model, &key, http)?;
                if let Some(truncate) = take_text(rest, &["truncate"])? {
                    let truncate = match truncate.as_str() {
                        "NONE" => Truncate::None,
                        "START" => Truncate::Start,
                        "END" => Truncate::End,
                        other => {
                            return Err(Error::InvalidInput(format!(
                                "`truncate` must be 'NONE', 'START' or 'END', got '{other}'"
                            )));
                        }
                    };
                    embeddings = embeddings.with_truncate(truncate);
                }
                return Ok(Arc::new(embeddings));
            }
            "cohere"
        }
        "google_genai" => {
            #[cfg(feature = "google-genai")]
            {
                use langchain_google_genai::GoogleGenerativeAiEmbeddings;
                let key = conn.key(&["GOOGLE_API_KEY", "GEMINI_API_KEY"])?;
                let http = conn.http("https://generativelanguage.googleapis.com/v1beta");
                let mut embeddings = GoogleGenerativeAiEmbeddings::with_config(model, &key, http)?;
                if let Some(task_type) = take_text(rest, &["task_type"])? {
                    embeddings = embeddings.with_task_type(task_type_of(&task_type)?);
                }
                if let Some(dimensions) = take_u32(rest, &["output_dimensionality"])? {
                    embeddings = embeddings.with_dimensions(dimensions);
                }
                return Ok(Arc::new(embeddings));
            }
            "google-genai"
        }
        "google_vertexai" => {
            #[cfg(feature = "google-vertexai")]
            {
                use langchain_google_vertexai::VertexAiEmbeddings;
                let target = crate::chat_models::vertex_target(
                    rest,
                    conn,
                    options.google_credentials.clone(),
                )?;
                let mut embeddings = VertexAiEmbeddings::with_config(
                    model,
                    &target.project,
                    &target.location,
                    &target.credentials,
                    target.http,
                )?;
                if let Some(dimensions) = take_u32(rest, &["dimensions"])? {
                    embeddings = embeddings.with_dimensions(dimensions);
                }
                return Ok(Arc::new(embeddings));
            }
            "google-vertexai"
        }
        // Python's `HuggingFaceEmbeddings` runs the model on this machine
        // with sentence-transformers, which has no Rust implementation; the
        // Inference API is another class (`HuggingFaceEndpointEmbeddings`).
        "huggingface" => {
            return Err(no_integration("huggingface", "HuggingFaceEmbeddings"));
        }
        "mistralai" => {
            #[cfg(feature = "mistralai")]
            {
                let key = conn.key(&["MISTRAL_API_KEY"])?;
                let http = conn.http("https://api.mistral.ai/v1");
                return Ok(Arc::new(langchain_mistralai::MistralAiEmbeddings::with_config(
                    model, &key, http,
                )?));
            }
            "mistralai"
        }
        "ollama" => {
            #[cfg(feature = "ollama")]
            {
                if conn.api_key.is_some() {
                    return Err(Error::InvalidInput("Ollama takes no `api_key`".into()));
                }
                let http = conn.http("http://localhost:11434");
                return Ok(Arc::new(langchain_ollama::OllamaEmbeddings::with_config(model, http)?));
            }
            "ollama"
        }
        "azure_ai" => return Err(no_integration("azure_ai", "AzureAIOpenAIApiEmbeddingsModel")),
        "bedrock" => return Err(no_integration("bedrock", "BedrockEmbeddings")),
        other => {
            return Err(Error::Config(format!(
                "embedding provider '{other}' has no Rust integration"
            )));
        }
    };
    Err(Error::Config(format!(
        "the {provider} embeddings are not compiled in; enable the `{feature}` feature of \
         langchain"
    )))
}

/// The error for a provider whose class has no Rust implementation: Python's
/// `ImportError` when its package is missing (`Could not import {pkg}
/// python package. ...`), naming the class.
fn no_integration(provider: &str, class: &str) -> Error {
    let package = PROVIDERS
        .iter()
        .find(|(key, _)| *key == provider)
        .map_or(provider, |(_, package)| package.split('.').next().unwrap_or(package));
    Error::Config(format!(
        "Could not import {package} python package. Please install it with `pip install \
         {package}` ({class} of the embedding provider '{provider}' has no Rust implementation)"
    ))
}

/// A Gemini `task_type` name, such as `RETRIEVAL_QUERY`.
#[cfg(feature = "google-genai")]
fn task_type_of(name: &str) -> Result<langchain_google_genai::TaskType> {
    use langchain_google_genai::TaskType;
    Ok(match name.to_ascii_uppercase().as_str() {
        "RETRIEVAL_QUERY" => TaskType::RetrievalQuery,
        "RETRIEVAL_DOCUMENT" => TaskType::RetrievalDocument,
        "SEMANTIC_SIMILARITY" => TaskType::SemanticSimilarity,
        "CLASSIFICATION" => TaskType::Classification,
        "CLUSTERING" => TaskType::Clustering,
        "QUESTION_ANSWERING" => TaskType::QuestionAnswering,
        "FACT_VERIFICATION" => TaskType::FactVerification,
        "CODE_RETRIEVAL_QUERY" => TaskType::CodeRetrievalQuery,
        _ => return Err(Error::InvalidInput(format!("unknown `task_type` '{name}'"))),
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn parses_like_langchain() {
        assert_eq!(
            infer_model_and_provider("OpenAI: text-embedding-3-small ", None).unwrap(),
            ("openai".into(), "text-embedding-3-small".into())
        );
        assert_eq!(
            infer_model_and_provider("m:x", Some("ollama")).unwrap(),
            ("ollama".into(), "m:x".into())
        );
        let error = infer_model_and_provider("text-embedding-3-small", None).unwrap_err();
        assert!(
            error.to_string().contains(
                "2. Or explicitly set provider from: dict_keys(['azure_ai', 'azure_openai'"
            )
        );
        let error = infer_model_and_provider("acme:m", None).unwrap_err().to_string();
        assert!(error.contains("Provider 'acme' is not supported.\nSupported providers"));
        assert!(error.contains("  - azure_ai: langchain-azure-ai.embeddings\n"));
        let error = infer_model_and_provider("openai: ", None).unwrap_err();
        assert!(error.to_string().contains("Model name cannot be empty"));
        let error = InitEmbeddings::new("").build().err().unwrap().to_string();
        assert!(error.contains("Must specify model name. Supported providers are: azure_ai,"));
    }

    #[test]
    fn unsupported_arguments_and_python_only_providers_fail() {
        let error = InitEmbeddings::new("bedrock:amazon.titan").build().err().unwrap();
        assert!(matches!(error, Error::Config(ref m) if m.contains("'bedrock'")), "{error}");
        assert!(error.to_string().contains("Could not import langchain-aws python package."));
    }

    #[test]
    fn huggingface_needs_the_local_model() {
        // Python's `HuggingFaceEmbeddings` is local sentence-transformers, not
        // the remote Inference API.
        let error = InitEmbeddings::new("huggingface:sentence-transformers/all-mpnet-base-v2")
            .api_key(SecretString::new("k"))
            .build()
            .err()
            .unwrap();
        let text = error.to_string();
        assert!(matches!(error, Error::Config(_)), "{text}");
        assert!(
            text.contains(
                "Could not import langchain-huggingface python package. Please install it with \
                 `pip install langchain-huggingface`"
            ),
            "{text}"
        );
        assert!(text.contains("HuggingFaceEmbeddings"), "{text}");
    }

    #[cfg(feature = "openai")]
    #[test]
    fn openai_arguments_follow_build_extra() {
        let build = |kwargs: Value| {
            let mut init = InitEmbeddings::new("openai:m").api_key(SecretString::new("k"));
            for (name, value) in params(kwargs) {
                init = init.kwarg(name, value);
            }
            init.build().map(drop).err().map(|e| e.to_string())
        };
        let error = build(serde_json::json!({"user": "u", "model_kwargs": {"user": "v"}}));
        assert!(error.unwrap().ends_with("Found user supplied twice."));
        let error = build(serde_json::json!({"model_kwargs": {"model": "x"}}));
        assert!(error.unwrap().ends_with("Found model supplied twice."));
        // `OpenAIEmbeddings.build_extra` raises for a declared field.
        let error = build(serde_json::json!({"model_kwargs": {"chunk_size": 5}}));
        assert!(error.unwrap().contains("Parameters {'chunk_size'} should be specified"));
        // Constructor fields are not body fields.
        let error = build(serde_json::json!({"chunk_size": 5})).unwrap();
        assert!(
            error.contains("`chunk_size` is an argument of OpenAIEmbeddings that init_embeddings"),
            "{error}"
        );
        let error = build(serde_json::json!({"tiktoken_enabled": false})).unwrap();
        assert!(error.contains("`tiktoken_enabled`"), "{error}");
        // Values that ask for what this client does anyway are accepted.
        assert_eq!(
            build(serde_json::json!({
                "check_embedding_ctx_length": false, "skip_empty": false, "user": "u"
            })),
            None
        );
    }

    #[cfg(feature = "cohere")]
    #[test]
    fn connection_aliases_are_per_class() {
        // `openai_api_key` is not an argument of `CohereEmbeddings`.
        let error = InitEmbeddings::new("cohere:m")
            .kwarg("cohere_api_key", "k".into())
            .kwarg("openai_api_key", "k".into())
            .build()
            .err()
            .unwrap();
        assert!(error.to_string().contains("Received unsupported arguments {'openai_api_key'"));
        assert!(
            InitEmbeddings::new("cohere:m").kwarg("cohere_api_key", "k".into()).build().is_ok()
        );
    }

    #[cfg(feature = "openai")]
    fn params(value: Value) -> Map<String, Value> {
        serde_json::from_value(value).unwrap()
    }

    #[cfg(feature = "cohere")]
    #[test]
    fn unknown_arguments_fail() {
        let error = InitEmbeddings::new("cohere:m")
            .api_key(SecretString::new("k"))
            .kwarg("dimensions", 3.into())
            .build()
            .err()
            .unwrap();
        assert!(error.to_string().contains("Received unsupported arguments {'dimensions': 3}"));
    }

    #[cfg(feature = "ollama")]
    #[test]
    fn builds_ollama() {
        assert!(init_embeddings("ollama:nomic-embed-text").is_ok());
    }
}
