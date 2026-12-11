//! The data behind the `/auth` screens, Python's `tui/widgets/auth.py`
//! helpers and `auth_display.format_auth_badge`: display names, key pages,
//! the credential probe, and the manager's rows.

use crate::auth::{
    CODEX_PROVIDER, LANGSMITH_SERVICE, SERVICE_API_KEY_ENV, credential_env_var, load_credentials,
    resolution_label,
};
use crate::config::Config;
use crate::env::{ENV_PREFIX, Env};
use crate::model::{PROVIDER_API_KEY_ENV, PROVIDER_BASE_URL_ENV, config_str, configured_providers};
use crate::paths::Paths;

/// Python's `CONFIGURATION_DOCS_URL`.
pub const CONFIGURATION_DOCS_URL: &str =
    "https://docs.langchain.com/oss/python/deepagents/code/configuration";
/// Python's `PROVIDERS_DOCS_URL`.
pub const PROVIDERS_DOCS_URL: &str =
    "https://docs.langchain.com/oss/python/deepagents/code/providers#provider-reference";
/// Python's `LANGSMITH_US_ENDPOINT`.
pub const LANGSMITH_US_ENDPOINT: &str = "https://api.smith.langchain.com";
/// Python's `LANGSMITH_EU_ENDPOINT`.
pub const LANGSMITH_EU_ENDPOINT: &str = "https://eu.api.smith.langchain.com";

/// Python's `PROVIDER_DISPLAY_NAMES`.
const PROVIDER_DISPLAY_NAMES: [(&str, &str); 23] = [
    ("anthropic", "Anthropic"),
    ("azure_openai", "Azure OpenAI"),
    ("baseten", "Baseten"),
    ("cohere", "Cohere"),
    ("deepseek", "DeepSeek"),
    ("fireworks", "Fireworks"),
    ("google_anthropic_vertex", "Google Vertex AI (Anthropic)"),
    ("google_genai", "Google Gemini"),
    ("google_vertexai", "Google Vertex AI"),
    ("groq", "Groq"),
    ("huggingface", "Hugging Face"),
    ("ibm", "IBM watsonx"),
    ("langsmith", "LangSmith (tracing)"),
    ("litellm", "LiteLLM"),
    ("meta", "Meta"),
    ("mistralai", "Mistral AI"),
    ("nvidia", "NVIDIA"),
    ("openai", "OpenAI"),
    ("openai_codex", "OpenAI (Subscription login)"),
    ("openrouter", "OpenRouter"),
    ("perplexity", "Perplexity"),
    ("together", "Together AI"),
    ("xai", "xAI"),
];

/// Python's `PROVIDER_API_KEY_URLS`.
const PROVIDER_API_KEY_URLS: [(&str, &str); 20] = [
    ("anthropic", "https://platform.claude.com/login?returnTo=%2Fsettings%2Fkeys"),
    ("baseten", "https://docs.baseten.co/organization/api-keys"),
    ("cohere", "https://dashboard.cohere.com/welcome/login?redirect_uri=%2Fapi-keys"),
    ("deepseek", "https://platform.deepseek.com/api_keys"),
    ("fireworks", "https://app.fireworks.ai/settings/users/api-keys"),
    ("google_genai", "https://aistudio.google.com/api-keys"),
    ("groq", "https://console.groq.com/keys"),
    ("huggingface", "https://huggingface.co/login?next=%2Fsettings%2Ftokens"),
    ("ibm", "https://cloud.ibm.com/iam/apikeys"),
    ("langsmith", "https://smith.langchain.com/settings"),
    ("litellm", "https://docs.litellm.ai/docs/proxy/virtual_keys"),
    ("meta", "https://dev.meta.ai/api-keys/"),
    ("mistralai", "https://console.mistral.ai/api-keys"),
    ("nvidia", "https://build.nvidia.com/settings/api-keys"),
    ("openai", "https://platform.openai.com/api-keys"),
    ("openrouter", "https://openrouter.ai/workspaces/default/keys"),
    ("perplexity", "https://www.perplexity.ai/settings/api"),
    ("tavily", "https://app.tavily.com"),
    ("together", "https://api.together.ai/settings/api-keys"),
    ("xai", "https://console.x.ai/team/default/api-keys"),
];

/// Python's `_PROVIDER_DEPENDENCIES`: import module and install extra.
const PROVIDER_DEPENDENCIES: [(&str, &str, &str); 23] = [
    ("anthropic", "langchain_anthropic", "anthropic"),
    ("azure_openai", "langchain_openai", "openai"),
    ("baseten", "langchain_baseten", "baseten"),
    ("bedrock", "langchain_aws", "bedrock"),
    ("cohere", "langchain_cohere", "cohere"),
    ("deepseek", "langchain_deepseek", "deepseek"),
    ("fireworks", "langchain_fireworks", "fireworks"),
    ("google_anthropic_vertex", "langchain_google_vertexai", "vertex"),
    ("google_genai", "langchain_google_genai", "google-genai"),
    ("google_vertexai", "langchain_google_vertexai", "vertex"),
    ("groq", "langchain_groq", "groq"),
    ("huggingface", "langchain_huggingface", "huggingface"),
    ("ibm", "langchain_ibm", "ibm"),
    ("litellm", "langchain_litellm", "litellm"),
    ("meta", "langchain_meta", "meta"),
    ("mistralai", "langchain_mistralai", "mistralai"),
    ("nvidia", "langchain_nvidia_ai_endpoints", "nvidia"),
    ("ollama", "langchain_ollama", "ollama"),
    ("openai", "langchain_openai", "openai"),
    ("openrouter", "langchain_openrouter", "openrouter"),
    ("perplexity", "langchain_perplexity", "perplexity"),
    ("together", "langchain_together", "together"),
    ("xai", "langchain_xai", "xai"),
];

/// The integrations this build carries, Python's
/// `is_provider_package_installed` (see `auth::INSTALLED_PROVIDERS`).
pub fn is_provider_installed(provider: &str) -> bool {
    PROVIDER_DEPENDENCIES.iter().all(|(p, _, _)| *p != provider)
        || crate::auth::is_installed_provider(provider)
}

/// Python's `provider_install_extra`.
pub fn provider_install_extra(provider: &str) -> Option<&'static str> {
    PROVIDER_DEPENDENCIES.iter().find(|(p, _, _)| *p == provider).map(|(_, _, e)| *e)
}

/// Python's `provider_package_name`.
pub fn provider_package_name(provider: &str) -> Option<String> {
    PROVIDER_DEPENDENCIES
        .iter()
        .find(|(p, _, _)| *p == provider)
        .map(|(_, module, _)| module.replace('_', "-"))
}

/// Python's `str.title()` of `provider.replace("_", " ")`.
fn title_case(text: &str) -> String {
    let mut out = String::new();
    let mut start = true;
    for ch in text.chars() {
        if ch.is_alphabetic() {
            if start {
                out.extend(ch.to_uppercase());
            } else {
                out.extend(ch.to_lowercase());
            }
            start = false;
        } else {
            out.push(ch);
            start = true;
        }
    }
    out
}

/// Python's `provider_display_name`.
pub fn provider_display_name(provider: &str, config: &Config) -> String {
    if let Some(name) = config_str(config, provider, "display_name") {
        return name.to_owned();
    }
    PROVIDER_DISPLAY_NAMES
        .iter()
        .find(|(p, _)| *p == provider)
        .map_or_else(|| title_case(&provider.replace('_', " ")), |(_, n)| (*n).to_owned())
}

/// The install-confirm label, Python's `InstallProviderConfirmScreen._provider_label`
/// (built-in names only).
pub fn builtin_display_name(provider: &str) -> String {
    PROVIDER_DISPLAY_NAMES
        .iter()
        .find(|(p, _)| *p == provider)
        .map_or_else(|| title_case(&provider.replace('_', " ")), |(_, n)| (*n).to_owned())
}

/// Python's `is_service`.
pub fn is_service(provider: &str) -> bool {
    SERVICE_API_KEY_ENV.iter().any(|(s, _)| *s == provider)
}

/// Python's `is_http_url`.
pub fn is_http_url(value: &str) -> bool {
    let Some((scheme, rest)) = value.split_once("://") else { return false };
    if scheme != "http" && scheme != "https" {
        return false;
    }
    let netloc = rest.split(['/', '?', '#']).next().unwrap_or_default();
    !netloc.is_empty() && !netloc.chars().any(char::is_whitespace)
}

/// Python's `normalize_langsmith_endpoint`.
pub fn normalize_langsmith_endpoint(value: &str) -> String {
    let cleaned = value.trim();
    match cleaned.to_lowercase().as_str() {
        "" => String::new(),
        "us" => LANGSMITH_US_ENDPOINT.into(),
        "eu" => LANGSMITH_EU_ENDPOINT.into(),
        _ => cleaned.to_owned(),
    }
}

/// Python's `Region`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Region {
    /// United States (default).
    Us,
    /// Europe.
    Eu,
    /// Custom (self-hosted / proxy).
    Custom,
}

impl Region {
    /// Python's `_REGION_SPECS` order.
    pub const ALL: [Self; 3] = [Self::Us, Self::Eu, Self::Custom];

    /// The radio label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Us => "United States (default)",
            Self::Eu => "Europe",
            Self::Custom => "Custom (self-hosted / proxy)",
        }
    }

    /// Python's `_region_for_endpoint`.
    pub fn for_endpoint(base_url: &str) -> Self {
        if base_url.is_empty() || base_url == LANGSMITH_US_ENDPOINT {
            Self::Us
        } else if base_url == LANGSMITH_EU_ENDPOINT {
            Self::Eu
        } else {
            Self::Custom
        }
    }

    /// Python's `_ENDPOINT_BY_REGION` for the fixed regions.
    pub fn endpoint(self) -> &'static str {
        match self {
            Self::Eu => LANGSMITH_EU_ENDPOINT,
            Self::Us | Self::Custom => "",
        }
    }
}

/// Python's `ProviderAuthState` and source, as the store and environment
/// resolve them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthState {
    /// A stored key.
    Stored,
    /// A key from this (resolved) variable.
    Env(String),
    /// No key.
    Missing,
    /// No key needed, implicit or custom auth: the badge detail.
    Other(String),
    /// Python's `UNKNOWN`.
    Unknown,
    /// The ChatGPT sign-in of `openai_codex`: signed in (with the plan), or
    /// not.
    Codex {
        /// A token is stored.
        configured: bool,
        /// The plan of the status detail.
        plan: Option<String>,
    },
}

impl AuthState {
    /// From [`resolution_label`].
    pub fn of(paths: &Paths, config: &Config, env: &Env, provider: &str) -> Self {
        if provider == CODEX_PROVIDER {
            let store = crate::openai_codex::default_store_path(paths);
            let (configured, detail) = crate::openai_codex::auth_detail(&store);
            let plan = crate::openai_codex::plan_from_detail(&detail).map(str::to_owned);
            return Self::Codex { configured, plan: plan.filter(|_| configured) };
        }
        let label = resolution_label(paths, config, env, provider);
        match label.as_str() {
            "stored" => Self::Stored,
            "missing" => Self::Missing,
            "credentials unknown" => Self::Unknown,
            other => match other.strip_prefix("env: ") {
                Some(var) => Self::Env(var.to_owned()),
                None => Self::Other(other.to_owned()),
            },
        }
    }

    /// Python's `CONFIGURED`.
    pub fn configured(&self) -> bool {
        matches!(self, Self::Stored | Self::Env(_) | Self::Codex { configured: true, .. })
    }

    /// Python's `blocks_start`.
    pub fn blocks_start(&self) -> bool {
        matches!(self, Self::Missing | Self::Codex { configured: false, .. })
    }

    /// Python's `format_auth_badge` text.
    pub fn badge(&self) -> String {
        match self {
            Self::Stored => "[stored]".into(),
            Self::Env(var) => format!("[env set: {var}]"),
            Self::Missing => "[missing]".into(),
            Self::Other(detail) => format!("[{detail}]"),
            Self::Unknown => "[? credentials unknown]".into(),
            // `_format_codex_badge`.
            Self::Codex { configured: true, plan: Some(plan) } => format!("[chatgpt: {plan}]"),
            Self::Codex { configured: true, plan: None } => "[chatgpt]".into(),
            Self::Codex { configured: false, .. } => "[sign in to chatgpt]".into(),
        }
    }
}

/// One row of Python's `AuthManagerScreen`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthRow {
    /// The provider or service key.
    pub provider: String,
    /// Its display name.
    pub name: String,
    /// Its status; `None` for a provider not installed.
    pub state: Option<AuthState>,
    /// The extra that installs it, for a provider not installed.
    pub extra: Option<String>,
    /// A key is stored for it.
    pub stored: bool,
}

impl AuthRow {
    /// Python's `_action_for_provider`.
    pub fn action(&self) -> &'static str {
        if self.extra.is_some() {
            return "install";
        }
        if let Some(AuthState::Codex { configured, .. }) = &self.state {
            return if *configured { "manage" } else { "sign in" };
        }
        if self.stored || self.state == Some(AuthState::Stored) {
            return "replace/delete";
        }
        if self.state.as_ref().is_some_and(AuthState::configured) {
            return "replace";
        }
        "add"
    }
}

fn provider_enabled(config: &Config, provider: &str) -> bool {
    crate::model::provider_config(config, provider)
        .and_then(|c| c.get("enabled"))
        .and_then(serde_json::Value::as_bool)
        != Some(false)
}

/// Python's `_build_options_with_warning`.
pub fn manager_rows(paths: &Paths, config: &Config, env: &Env) -> (Vec<AuthRow>, Option<String>) {
    let (stored, warning) = match load_credentials(paths) {
        Ok(creds) => (creds.into_iter().map(|(p, _)| p).collect::<Vec<_>>(), None),
        Err(error) => {
            tracing::warn!("Failed to list stored credentials: {error}");
            (
                Vec::new(),
                Some(format!(
                    "Credential file is unreadable ({error}). Saving a key here will overwrite it."
                )),
            )
        }
    };
    let mut shown: Vec<String> = PROVIDER_API_KEY_ENV
        .iter()
        .map(|(p, _)| *p)
        .filter(|p| provider_enabled(config, p) && is_provider_installed(p))
        .map(str::to_owned)
        .collect();
    shown.extend(stored.iter().cloned());
    shown.extend(
        configured_providers(config)
            .into_iter()
            .filter(|p| config_str(config, p, "api_key_env").is_some()),
    );
    // `openai_codex` is shown whenever `openai` is, having no variable of
    // its own.
    if shown.iter().any(|p| p == "openai") && provider_enabled(config, CODEX_PROVIDER) {
        shown.push(CODEX_PROVIDER.to_owned());
    }
    shown.sort();
    shown.dedup();
    let extras: Vec<(String, String)> = PROVIDER_API_KEY_ENV
        .iter()
        .map(|(p, _)| *p)
        .filter(|p| !shown.iter().any(|s| s == p) && provider_enabled(config, p))
        .filter_map(|p| {
            let extra = provider_install_extra(p)?;
            (!is_provider_installed(p)).then(|| (p.to_owned(), extra.to_owned()))
        })
        .collect();
    let mut manageable: Vec<String> = shown.clone();
    for (service, _) in SERVICE_API_KEY_ENV {
        if !shown.iter().any(|s| s == service) && !extras.iter().any(|(p, _)| p == service) {
            manageable.push(service.to_owned());
        }
    }
    let mut rows: Vec<AuthRow> = manageable
        .into_iter()
        .map(|provider| AuthRow {
            name: provider_display_name(&provider, config),
            state: Some(AuthState::of(paths, config, env, &provider)),
            extra: None,
            stored: stored.contains(&provider),
            provider,
        })
        .collect();
    rows.sort_by(|a, b| {
        let rank = |r: &AuthRow| u8::from(!r.state.as_ref().is_some_and(AuthState::configured));
        (rank(a), &a.provider).cmp(&(rank(b), &b.provider))
    });
    let mut extras = extras;
    extras.sort();
    rows.extend(extras.into_iter().map(|(provider, extra)| AuthRow {
        name: provider_display_name(&provider, config),
        state: None,
        extra: Some(extra),
        stored: false,
        provider,
    }));
    (rows, warning)
}

/// What Python's `AuthPromptScreen._probe_credential_state` reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthProbe {
    /// The provider's display name.
    pub name: String,
    /// The provider's status.
    pub state: AuthState,
    /// Python's `active_env_var`: the variable the current key comes from.
    pub active_env_var: Option<String>,
    /// A key is stored.
    pub has_existing: bool,
    /// The stored endpoint.
    pub existing_base_url: String,
    /// The stored LangSmith project.
    pub existing_project: String,
    /// The store is unreadable.
    pub store_warning: Option<String>,
    /// Python's `_build_key_instructions`: text, the link label and URL,
    /// and the trailing notices.
    pub instructions: (String, String, String, Vec<String>),
    /// Python's `_build_base_url_hint`.
    pub base_url_hint: String,
    /// The LangSmith endpoint-precedence notice.
    pub endpoint_env_notice: Option<String>,
    /// `.env` of the profile, for display.
    pub dotenv_display: String,
}

/// Python's `resolved_env_var_name`.
fn resolved_env_var_name(env: &Env, canonical: &str) -> String {
    let prefixed = format!("{ENV_PREFIX}{canonical}");
    if !canonical.starts_with(ENV_PREFIX) && env.contains(&prefixed) {
        prefixed
    } else {
        canonical.to_owned()
    }
}

fn base_url_env_vars(config: &Config, provider: &str) -> Vec<String> {
    if let Some(var) = config_str(config, provider, "base_url_env") {
        return vec![var.to_owned()];
    }
    PROVIDER_BASE_URL_ENV
        .iter()
        .find(|(p, _)| *p == provider)
        .map(|(_, vars)| vars.iter().map(|v| (*v).to_owned()).collect())
        .unwrap_or_default()
}

/// Python's `_build_base_url_hint`.
fn base_url_hint(config: &Config, env: &Env, provider: &str) -> String {
    let vars = base_url_env_vars(config, provider);
    let order = vars
        .iter()
        .flat_map(|v| [format!("{ENV_PREFIX}{v}"), v.clone()])
        .collect::<Vec<_>>()
        .join(", then ");
    let surviving = vars
        .iter()
        .map(|v| format!("{ENV_PREFIX}{v}"))
        .find(|p| env.get(p).is_some_and(|v| !v.is_empty()));
    match surviving {
        Some(prefixed) if !order.is_empty() => format!(
            "Override the provider endpoint for this stored key. Leave blank to use \
             {prefixed}.\nEnv override order: {order}."
        ),
        _ if !vars.is_empty() && !order.is_empty() => format!(
            "Override the provider endpoint for this stored key. Leave blank to use the \
             provider default.\nEnv override order: {order}."
        ),
        _ => "Override the provider endpoint for this stored key. Leave blank to use the \
              provider default."
            .into(),
    }
}

/// Python's `_build_key_instructions`.
fn key_instructions(config: &Config, provider: &str) -> (String, String, String, Vec<String>) {
    let mut configured = config_str(config, provider, "api_key_url").map(str::to_owned);
    let mut notices = Vec::new();
    let mut rejected = false;
    if let Some(url) = &configured
        && !url.starts_with("http://")
        && !url.starts_with("https://")
    {
        tracing::warn!("Ignoring api_key_url for {provider}: unsupported URL scheme");
        configured = None;
        rejected = true;
    }
    let builtin = PROVIDER_API_KEY_URLS.iter().find(|(p, _)| *p == provider).map(|(_, u)| *u);
    let url =
        configured.clone().unwrap_or_else(|| builtin.unwrap_or(PROVIDERS_DOCS_URL).to_owned());
    let name = provider_display_name(provider, config);
    let label = if configured.is_some() || builtin.is_some() {
        format!("{name} key page")
    } else {
        format!("{name} setup docs")
    };
    let text = match provider {
        "azure_openai" => {
            "Find your key in your Azure OpenAI resource's Keys and Endpoint page, then paste \
             it below. "
                .to_owned()
        }
        "openai" => format!(
            "Sign in to {name}, create or copy an API key, then paste it below. Minimum \
             permissions needed: under Model capabilities, grant Write access to Responses \
             (/v1/responses). For older models, you may also need Request access to Chat \
             completions (/v1/chat/completions). "
        ),
        _ => format!("Sign in to {name}, create or copy an API key, then paste it below. "),
    };
    if provider == "anthropic" {
        notices.push(
            "Subscription plans (Claude Pro/Max, Claude Code) cannot be used for Anthropic calls \
             in dcode. Only a standard API key with pay-as-you-go billing works here."
                .into(),
        );
    }
    if rejected {
        notices.push(
            "Your configured api_key_url was ignored (unsupported URL scheme); showing the \
             default link instead."
                .into(),
        );
    }
    (text, label, url, notices)
}

/// Python's `AuthPromptScreen` probe and the text it composes from it.
pub fn probe(paths: &Paths, config: &Config, env: &Env, provider: &str) -> AuthProbe {
    let state = AuthState::of(paths, config, env, provider);
    let canonical = credential_env_var(config, provider);
    let scoped = canonical
        .as_deref()
        .map(|v| resolved_env_var_name(env, v))
        .filter(|c| c.starts_with(ENV_PREFIX) && env.get(c).is_some_and(|v| !v.is_empty()));
    let active_env_var = scoped.or_else(|| match &state {
        AuthState::Env(var) => Some(var.clone()),
        _ => None,
    });
    let (has_existing, base_url, project, store_warning) = match load_credentials(paths) {
        Ok(creds) => match creds.into_iter().find(|(p, _)| p == provider) {
            Some((_, c)) => {
                (true, c.base_url.unwrap_or_default(), c.project.unwrap_or_default(), None)
            }
            None => (false, String::new(), String::new(), None),
        },
        Err(error) => {
            tracing::warn!("Could not read stored credentials for {provider}: {error}");
            (
                false,
                String::new(),
                String::new(),
                Some(format!(
                    "Credential file is unreadable ({error}). Saving here will overwrite it."
                )),
            )
        }
    };
    let endpoint_env_notice = (provider == LANGSMITH_SERVICE
        && ["LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT"]
            .iter()
            .any(|v| env.get(v).is_some_and(|x| !x.is_empty())))
    .then(|| {
        "An endpoint is set in your environment (LANGSMITH_ENDPOINT/LANGCHAIN_ENDPOINT) and \
         takes precedence at startup; saving a region here applies your selection instead."
            .to_owned()
    });
    AuthProbe {
        name: provider_display_name(provider, config),
        state,
        active_env_var,
        has_existing,
        existing_base_url: base_url,
        existing_project: project,
        store_warning,
        instructions: key_instructions(config, provider),
        base_url_hint: base_url_hint(config, env, provider),
        endpoint_env_notice,
        dotenv_display: paths.display(&paths.root.join(".env")),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn helpers_follow_python() {
        assert_eq!(title_case("foo bar_baz"), "Foo Bar_Baz");
        assert!(is_http_url("https://x.example/a"));
        assert!(!is_http_url("ftp://x"));
        assert!(!is_http_url("https://exa mple.com"));
        assert_eq!(normalize_langsmith_endpoint(" EU "), LANGSMITH_EU_ENDPOINT);
        assert_eq!(Region::for_endpoint(LANGSMITH_US_ENDPOINT), Region::Us);
        assert_eq!(provider_package_name("nvidia").unwrap(), "langchain-nvidia-ai-endpoints");
        assert_eq!(AuthState::Env("X".into()).badge(), "[env set: X]");
    }
}
