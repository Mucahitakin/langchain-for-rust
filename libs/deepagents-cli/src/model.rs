//! Choosing and creating the chat model, Python's `detect_provider` and
//! `create_model`.

use std::sync::Arc;

use langchain::chat_models::InitChatModel;
use langchain::language_models::ChatModel;

use crate::config::Config;
use crate::env::Env;

/// Providers mapped to the variable with their API key, Python's
/// `PROVIDER_API_KEY_ENV`.
pub const PROVIDER_API_KEY_ENV: [(&str, &str); 21] = [
    ("anthropic", "ANTHROPIC_API_KEY"),
    ("azure_openai", "AZURE_OPENAI_API_KEY"),
    ("baseten", "BASETEN_API_KEY"),
    ("cohere", "COHERE_API_KEY"),
    ("deepseek", "DEEPSEEK_API_KEY"),
    ("fireworks", "FIREWORKS_API_KEY"),
    ("google_anthropic_vertex", "GOOGLE_CLOUD_PROJECT"),
    ("google_genai", "GOOGLE_API_KEY"),
    ("google_vertexai", "GOOGLE_CLOUD_PROJECT"),
    ("groq", "GROQ_API_KEY"),
    ("huggingface", "HUGGINGFACEHUB_API_TOKEN"),
    ("ibm", "WATSONX_APIKEY"),
    ("litellm", "LITELLM_API_KEY"),
    ("meta", "MODEL_API_KEY"),
    ("mistralai", "MISTRAL_API_KEY"),
    ("nvidia", "NVIDIA_API_KEY"),
    ("openai", "OPENAI_API_KEY"),
    ("openrouter", "OPENROUTER_API_KEY"),
    ("perplexity", "PPLX_API_KEY"),
    ("together", "TOGETHER_API_KEY"),
    ("xai", "XAI_API_KEY"),
];

/// Providers that can sign in without their variable, Python's
/// `IMPLICIT_AUTH_PROVIDERS`.
pub(crate) const IMPLICIT_AUTH_PROVIDERS: [&str; 2] =
    ["google_anthropic_vertex", "google_vertexai"];

/// The variable with a provider's API key, Python's `get_credential_env_var`.
pub fn credential_env_var(provider: &str) -> Option<&'static str> {
    PROVIDER_API_KEY_ENV.iter().find(|(p, _)| *p == provider).map(|(_, var)| *var)
}

/// Python's `_is_bedrock_model_id`.
fn is_bedrock_model_id(model_lower: &str) -> bool {
    let mut name = model_lower;
    for region in ["us.", "eu.", "apac.", "us-gov."] {
        if let Some(rest) = name.strip_prefix(region) {
            name = rest;
            break;
        }
    }
    match name.split_once('.') {
        Some((vendor, _)) => !vendor.is_empty() && vendor.chars().all(char::is_alphanumeric),
        None => false,
    }
}

/// The provider of a bare model name, Python's `detect_provider`. `claude`
/// and `gemini` names use the credentials in `env` to choose Vertex AI.
pub fn detect_provider(model_name: &str, env: &Env) -> Option<&'static str> {
    let lower = model_name.to_lowercase();
    let starts = |prefixes: &[&str]| prefixes.iter().any(|p| lower.starts_with(p));
    if starts(&["gpt-", "o1", "o3", "o4", "chatgpt", "text-davinci"]) {
        return Some("openai");
    }
    if is_bedrock_model_id(&lower) {
        return Some("bedrock");
    }
    if starts(&["command"]) {
        return Some("cohere");
    }
    if starts(&["mistral", "mixtral"]) {
        return Some("mistralai");
    }
    if starts(&["deepseek"]) {
        return Some("deepseek");
    }
    if starts(&["grok"]) {
        return Some("xai");
    }
    if starts(&["sonar"]) {
        return Some("perplexity");
    }
    let has = |name: &str| env.resolve(name).is_some();
    let has_vertex = has("GOOGLE_CLOUD_PROJECT");
    if starts(&["claude"]) {
        return Some(if !has("ANTHROPIC_API_KEY") && has_vertex {
            "google_anthropic_vertex"
        } else {
            "anthropic"
        });
    }
    if starts(&["gemini"]) {
        return Some(if has_vertex && !has("GOOGLE_API_KEY") {
            "google_vertexai"
        } else {
            "google_genai"
        });
    }
    if starts(&["nemotron", "nvidia/"]) {
        return Some("nvidia");
    }
    if starts(&["accounts/fireworks/"]) {
        return Some("fireworks");
    }
    None
}

/// The model to use, Python's `_get_default_model_spec`.
///
/// # Errors
///
/// Python's `NoModelConfiguredError` message.
pub fn default_model_spec(config: &Config) -> Result<String, String> {
    config.default_model.clone().or_else(|| config.recent_model.clone()).ok_or_else(|| {
        "No model configured. Choose one with /model in an interactive session, pass --model \
         provider:model, or save one with --default-model provider:model."
            .into()
    })
}

/// A resolved model choice: the provider (empty when unknown) and the name.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelChoice {
    /// The provider, such as `anthropic`; empty when it could not be found.
    pub provider: String,
    /// The model name without the provider.
    pub model_name: String,
    /// The API key from `DEEPAGENTS_CODE_<VAR>` or `<VAR>`, if any.
    pub api_key: Option<String>,
    /// Constructor arguments: `config.toml` `params`, the endpoint, then
    /// `--model-params`.
    pub params: serde_json::Map<String, serde_json::Value>,
    /// Profile fields: `config.toml` `profile`, then `--profile-override`.
    pub profile_overrides: serde_json::Map<String, serde_json::Value>,
    /// The `[retries]` table of `config.toml`, Python's `_read_retry_config`.
    pub retry_config: crate::model_retry::RetryConfig,
    /// `--max-retries`, Python's `cli_max_retries`, carried to models
    /// resolved again.
    pub cli_max_retries: Option<u32>,
    /// The ChatGPT token store of an `openai_codex` model.
    pub codex_store: Option<std::path::PathBuf>,
}

impl ModelChoice {
    /// The model-node retry budget, Python's `model_retries`.
    pub fn retry_budget(&self) -> crate::model_retry::RetryBudget {
        crate::model_retry::RetryBudget::new(
            self.retry_config.clone(),
            self.cli_max_retries,
            &self.provider,
        )
    }
}

impl ModelChoice {
    /// `provider:model`, or the bare name without a provider.
    pub fn spec(&self) -> String {
        if self.provider.is_empty() {
            self.model_name.clone()
        } else {
            format!("{}:{}", self.provider, self.model_name)
        }
    }
}

/// Resolves a model spec as Python's `create_model` does before building the
/// model: `provider:model` or a bare name, the early credential check, and
/// the provider's `config.toml` settings.
///
/// # Errors
///
/// Python's `ModelConfigError` and `MissingCredentialsError` messages.
pub fn resolve_model(spec: &str, env: &Env, config: &Config) -> Result<ModelChoice, String> {
    let inferred = detect_provider(spec, env);
    let parsed = spec.split_once(':').filter(|(p, m)| !p.is_empty() && !m.is_empty());
    let configured = configured_providers(config);
    let (provider, model_name) = if let Some((provider, model)) =
        parsed.filter(|(p, _)| configured.iter().any(|c| c == p))
    {
        (provider.to_owned(), model.to_owned())
    } else if inferred == Some("bedrock") {
        ("bedrock".to_owned(), spec.to_owned())
    } else if let Some((provider, model)) = parsed {
        (provider.to_owned(), model.to_owned())
    } else if let Some((_, after)) = spec.split_once(':') {
        if after.is_empty() {
            return Err(format!(
                "Invalid model spec '{spec}': model name is required (e.g., \
                 'anthropic:claude-sonnet-4-5' or 'claude-sonnet-4-5')"
            ));
        }
        (detect_provider(after, env).unwrap_or_default().to_owned(), after.to_owned())
    } else {
        (inferred.unwrap_or_default().to_owned(), spec.to_owned())
    };
    if provider == "google_vertexai" && model_name.to_lowercase().starts_with("claude-") {
        return Err(format!(
            "Claude model '{model_name}' uses the Anthropic Messages API on Vertex AI. Use \
             'google_anthropic_vertex:{model_name}' instead of 'google_vertexai:{model_name}'."
        ));
    }
    let resolved_spec =
        if provider.is_empty() { spec.to_owned() } else { format!("{provider}:{model_name}") };
    require_model_allowed(config, &resolved_spec)?;
    let var = configured_credential_env_var(config, &provider);
    let api_key = var.as_deref().and_then(|var| env.resolve(var)).map(str::to_owned);
    let class_path = config_str(config, &provider, "class_path");
    if class_path.is_some() {
        return Err(format!(
            "Provider '{provider}' uses class_path = '{}', a Python class; the Rust build of dcode cannot \
             import Python classes. Remove class_path to use the provider through init_chat_model.",
            class_path.unwrap_or_default()
        ));
    }
    let codex_store = (provider == crate::auth::CODEX_PROVIDER)
        .then(|| crate::paths::Paths::resolve(env).ok())
        .flatten()
        .map(|paths| crate::openai_codex::default_store_path(&paths));
    // Python's early check: no variable to set, so `/auth` is named.
    if let Some(store) = &codex_store
        && !crate::openai_codex::auth_detail(store).0
    {
        return Err(crate::openai_codex::NOT_SIGNED_IN.into());
    }
    let requires_key = !provider.is_empty()
        && !IMPLICIT_AUTH_PROVIDERS.contains(&provider.as_str())
        && !NO_AUTH_REQUIRED_PROVIDERS.contains(&provider.as_str());
    if requires_key
        && let Some(var) = &var
        && api_key.is_none()
    {
        return Err(format!(
            "No credentials found for provider '{provider}'. Please set the {var} environment variable."
        ));
    }
    let mut params = layered(config, &provider, "params", &model_name);
    if !provider.is_empty()
        && let Some(url) = base_url(config, env, &provider)
    {
        params.insert("base_url".into(), serde_json::Value::String(url));
    }
    let profile_overrides = layered(config, &provider, "profile", &model_name);
    let retry_config = crate::model_retry::RetryConfig::from_document(&config.document);
    Ok(ModelChoice {
        provider,
        model_name,
        api_key,
        params,
        profile_overrides,
        retry_config,
        cli_max_retries: None,
        codex_store,
    })
}

/// Python's `ModelConfig.get_effective_kwargs`: the provider's and the
/// model's `params`, the resolved `base_url`, then `overrides`.
pub fn effective_kwargs(
    config: &Config,
    env: &Env,
    provider: &str,
    model_name: &str,
    overrides: &serde_json::Map<String, serde_json::Value>,
) -> serde_json::Map<String, serde_json::Value> {
    let mut result = layered(config, provider, "params", model_name);
    if let Some(url) = base_url(config, env, provider) {
        result.insert("base_url".into(), serde_json::Value::String(url));
    }
    result.extend(overrides.iter().map(|(k, v)| (k.clone(), v.clone())));
    result
}

/// Providers that need no key, Python's `NO_AUTH_REQUIRED_PROVIDERS`.
pub(crate) const NO_AUTH_REQUIRED_PROVIDERS: [&str; 1] = ["ollama"];

/// `[models].allowed` of `config.toml`, Python's `require_model_allowed`:
/// a spec is allowed verbatim or by a `provider:*` entry; a malformed list
/// blocks every model.
///
/// # Errors
///
/// Python's `ModelNotAllowedError` message.
pub fn require_model_allowed(config: &Config, spec: &str) -> Result<(), String> {
    let Some(value) = config.document.get("models").and_then(|m| m.get("allowed")) else {
        return Ok(());
    };
    let allowed: Vec<String> = match value.as_array() {
        Some(items) if items.iter().all(serde_json::Value::is_string) => {
            items.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect()
        }
        _ => Vec::new(),
    };
    let parsed = spec.trim().split_once(':').filter(|(p, m)| !p.is_empty() && !m.is_empty());
    if let Some((provider, _)) = parsed
        && (allowed.iter().any(|a| a == spec.trim())
            || allowed.iter().any(|a| *a == format!("{provider}:*")))
    {
        return Ok(());
    }
    let policy = "models.allowed from config.toml";
    let quoted = crate::paths::py_repr(spec);
    Err(if allowed.is_empty() {
        format!("Model {quoted} is blocked because {policy} allows no models.")
    } else if parsed.is_none() {
        format!(
            "Model {quoted} cannot be matched against {policy}; use a fully qualified provider:model spec."
        )
    } else {
        format!(
            "Model {quoted} is not included in {policy}. Allowed models: {}.",
            allowed.join(", ")
        )
    })
}

/// Creates a chat model, for the [`Cli`](crate::Cli).
pub type ModelFactory =
    Arc<dyn Fn(&ModelChoice) -> Result<Arc<dyn ChatModel>, String> + Send + Sync>;

/// Builds the model with `init_chat_model`, the default [`ModelFactory`],
/// and layers the profile overrides on its profile.
pub fn init_model_factory() -> ModelFactory {
    Arc::new(|choice: &ModelChoice| {
        if choice.provider == crate::auth::CODEX_PROVIDER {
            return codex_model(choice);
        }
        let mut init = InitChatModel::new(choice.model_name.clone());
        if !choice.provider.is_empty() {
            init = init.model_provider(choice.provider.clone());
        }
        if let Some(key) = &choice.api_key
            && choice.provider != "google_anthropic_vertex"
        {
            init = init.api_key(langchain::SecretString::new(key.clone()));
        }
        // Python's `create_model`: the model-node middleware owns the retry
        // budget, so the provider's own retry loop is forced off.
        for warning in &choice.retry_config.warnings {
            tracing::warn!("{warning}");
        }
        let mut params = choice.params.clone();
        crate::model_retry::disable_provider_retries(
            &choice.retry_config,
            &choice.provider,
            &mut params,
        );
        for (name, value) in params {
            init = init.kwarg(name, value);
        }
        let model = init.build().map_err(|e| {
            let spec = choice.spec();
            format!("Failed to initialize model '{spec}': {e}")
        })?;
        let model = apply_profile_overrides(model, &choice.profile_overrides)?;
        // Python's `_set_configured_model_metadata` with the process-wide
        // cost recorder: every model the CLI builds is recorded.
        Ok(crate::cost_tracking::record_model(model, &choice.model_name, &choice.provider))
    })
}

/// Python's `create_model` for `openai_codex`: `_ChatOpenAICodex` on the
/// token store, with the provider's params except `api_key` (the bearer
/// always comes from the token).
fn codex_model(choice: &ModelChoice) -> Result<Arc<dyn ChatModel>, String> {
    let Some(store) = &choice.codex_store else {
        return Err(crate::openai_codex::NOT_SIGNED_IN.into());
    };
    let mut model = crate::openai_codex::build_chat_model(&choice.model_name, store)?;
    let mut params = choice.params.clone();
    params.remove("api_key");
    crate::model_retry::disable_provider_retries(
        &choice.retry_config,
        &choice.provider,
        &mut params,
    );
    for (name, value) in params {
        model = model
            .with_body_field(&name, value)
            .map_err(|e| format!("Failed to initialize Codex model '{}': {e}", choice.spec()))?;
    }
    let model: Arc<dyn ChatModel> = Arc::new(model);
    let model = apply_profile_overrides(model, &choice.profile_overrides)?;
    Ok(crate::cost_tracking::record_model(model, &choice.model_name, &choice.provider))
}

/// Merges profile fields over the model's own profile, Python's
/// `_apply_profile_overrides`.
///
/// # Errors
///
/// When the merged profile is not a valid profile.
pub fn apply_profile_overrides(
    model: Arc<dyn ChatModel>,
    overrides: &serde_json::Map<String, serde_json::Value>,
) -> Result<Arc<dyn ChatModel>, String> {
    if overrides.is_empty() {
        return Ok(model);
    }
    let mut merged = match model.profile().map(serde_json::to_value) {
        Some(Ok(serde_json::Value::Object(map))) => map,
        _ => serde_json::Map::new(),
    };
    merged.extend(overrides.iter().map(|(k, v)| (k.clone(), v.clone())));
    let profile =
        langchain::language_models::ModelProfile::from_value(serde_json::Value::Object(merged))
            .map_err(|e| {
                format!("Could not apply profile overrides to model '{}': {e}", model.model_name())
            })?;
    Ok(Arc::new(langchain::language_models::WithProfile::new(model, profile)))
}

/// The context window from the model's profile, Python's `context_limit`.
pub fn context_limit(model: &dyn ChatModel) -> Option<u64> {
    model.profile()?.max_input_tokens
}
/// Base-URL variables a provider's SDK may read, Python's
/// `PROVIDER_BASE_URL_ENV`.
pub const PROVIDER_BASE_URL_ENV: [(&str, &[&str]); 18] = [
    ("anthropic", &["ANTHROPIC_BASE_URL", "ANTHROPIC_API_URL"]),
    ("azure_openai", &["AZURE_OPENAI_ENDPOINT"]),
    ("baseten", &["BASETEN_BASE_URL", "BASETEN_API_BASE"]),
    ("cohere", &["CO_API_URL"]),
    ("deepseek", &["DEEPSEEK_API_BASE"]),
    ("fireworks", &["FIREWORKS_BASE_URL", "FIREWORKS_API_BASE"]),
    ("google_genai", &["GOOGLE_GEMINI_BASE_URL"]),
    ("groq", &["GROQ_BASE_URL", "GROQ_API_BASE"]),
    ("huggingface", &["HF_INFERENCE_ENDPOINT"]),
    ("ibm", &["WATSONX_URL"]),
    ("meta", &["MODEL_API_BASE"]),
    ("mistralai", &["MISTRAL_BASE_URL"]),
    ("nvidia", &["NVIDIA_BASE_URL"]),
    ("openai", &["OPENAI_BASE_URL", "OPENAI_API_BASE"]),
    ("openrouter", &["OPENROUTER_API_BASE"]),
    ("perplexity", &["PERPLEXITY_BASE_URL"]),
    ("together", &["TOGETHER_API_BASE"]),
    ("xai", &["XAI_API_BASE"]),
];

/// The `[models.providers.<name>]` table of `config.toml`.
pub fn provider_config<'a>(
    config: &'a Config,
    provider: &str,
) -> Option<&'a serde_json::Map<String, serde_json::Value>> {
    config.document.get("models")?.get("providers")?.get(provider)?.as_object()
}

/// The names of `[models.providers]` in `config.toml`.
pub fn configured_providers(config: &Config) -> Vec<String> {
    config
        .document
        .get("models")
        .and_then(|m| m.get("providers"))
        .and_then(serde_json::Value::as_object)
        .map(|p| p.keys().cloned().collect())
        .unwrap_or_default()
}

/// The `base_url_env` names of configured providers, Python's
/// `_configured_base_url_env_keys` before the prefixing.
pub fn configured_base_url_envs(config: &Config) -> Vec<String> {
    configured_providers(config)
        .iter()
        .filter_map(|p| {
            provider_config(config, p)?.get("base_url_env")?.as_str().map(str::to_owned)
        })
        .filter(|s| !s.is_empty())
        .collect()
}

/// A string setting of a configured provider.
pub fn config_str<'a>(config: &'a Config, provider: &str, key: &str) -> Option<&'a str> {
    provider_config(config, provider)?.get(key)?.as_str().filter(|s| !s.is_empty())
}

/// The variable with a provider's API key, `config.toml` first, Python's
/// `get_credential_env_var`.
pub fn configured_credential_env_var(config: &Config, provider: &str) -> Option<String> {
    config_str(config, provider, "api_key_env")
        .map(str::to_owned)
        .or_else(|| credential_env_var(provider).map(str::to_owned))
}

/// A flat table with a model-keyed sub-table merged on top, Python's
/// `get_kwargs` and `get_profile_overrides`.
fn layered(
    config: &Config,
    provider: &str,
    key: &str,
    model_name: &str,
) -> serde_json::Map<String, serde_json::Value> {
    let Some(table) = provider_config(config, provider)
        .and_then(|p| p.get(key))
        .and_then(serde_json::Value::as_object)
    else {
        return serde_json::Map::new();
    };
    let mut result: serde_json::Map<String, serde_json::Value> =
        table.iter().filter(|(_, v)| !v.is_object()).map(|(k, v)| (k.clone(), v.clone())).collect();
    if let Some(overrides) = table.get(model_name).and_then(serde_json::Value::as_object) {
        result.extend(overrides.iter().map(|(k, v)| (k.clone(), v.clone())));
    }
    result
}

/// The endpoint of a provider, Python's `ModelConfig.get_base_url` (without
/// the `/auth` credential store).
pub fn base_url(config: &Config, env: &Env, provider: &str) -> Option<String> {
    if let Some(url) = config_str(config, provider, "base_url") {
        return Some(url.to_owned());
    }
    if let Some(var) = config_str(config, provider, "base_url_env") {
        return env.resolve(var).map(str::to_owned);
    }
    let vars = PROVIDER_BASE_URL_ENV
        .iter()
        .find(|(p, _)| *p == provider)
        .map(|(_, v)| *v)
        .unwrap_or_default();
    vars.iter().find_map(|var| env.resolve(var).map(str::to_owned))
}
