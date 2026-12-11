//! The credential store and `dcode auth`, Python's `auth_store.py` and
//! `client/commands/auth.py`.

use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::config::Config;
use crate::env::{ENV_PREFIX, Env};
use crate::model::{PROVIDER_API_KEY_ENV, PROVIDER_BASE_URL_ENV, config_str, configured_providers};
use crate::paths::Paths;

const STORAGE_VERSION: i64 = 1;
/// The LangSmith tracing service, Python's `LANGSMITH_SERVICE`.
pub const LANGSMITH_SERVICE: &str = "langsmith";
/// The Tavily web search service, Python's `TAVILY_SERVICE`.
pub const TAVILY_SERVICE: &str = "tavily";
/// Non-model services and their key variables, Python's `SERVICE_API_KEY_ENV`.
pub const SERVICE_API_KEY_ENV: [(&str, &str); 2] =
    [(LANGSMITH_SERVICE, "LANGSMITH_API_KEY"), (TAVILY_SERVICE, "TAVILY_API_KEY")];
const SERVICE_FALLBACK_ENV: [(&str, &[&str]); 1] = [(LANGSMITH_SERVICE, &["LANGCHAIN_API_KEY"])];
/// ChatGPT-OAuth provider, Python's `CODEX_PROVIDER`.
pub const CODEX_PROVIDER: &str = "openai_codex";
/// The providers this build can create, Python's `get_available_models`
/// keys (the integrations compiled in).
const INSTALLED_PROVIDERS: [&str; 11] = [
    "anthropic",
    "cohere",
    "deepseek",
    "google_genai",
    "groq",
    "mistralai",
    "ollama",
    "openai",
    // ChatGPT OAuth through `langchain-openai`, installed with `openai`.
    "openai_codex",
    "openrouter",
    "xai",
];

/// Whether this build carries the provider's integration.
pub fn is_installed_provider(provider: &str) -> bool {
    INSTALLED_PROVIDERS.contains(&provider)
}

/// A stored API key, Python's `ApiKeyCredential`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Credential {
    /// The key.
    pub key: String,
    /// The endpoint paired with the key.
    pub base_url: Option<String>,
    /// The LangSmith project.
    pub project: Option<String>,
}

/// `auth.json`, Python's `auth_path`.
pub fn auth_path(paths: &Paths) -> PathBuf {
    paths.state_dir().join("auth.json")
}

fn read_raw(path: &Path) -> Result<Option<Map<String, Value>>, String> {
    let raw = match std::fs::read(path) {
        Ok(raw) => raw,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(format!(
                "Failed to read credential file {}: {e}. Check the file permissions on the parent directory.",
                path.display()
            ));
        }
    };
    let data: Value = String::from_utf8(raw)
        .map_err(|e| e.to_string())
        .and_then(|text| serde_json::from_str(&text).map_err(|e| e.to_string()))
        .map_err(|e| {
            format!(
                "Failed to parse credential file {}: {e}. Delete the file and re-add credentials via /auth if it is corrupt.",
                path.display()
            )
        })?;
    let Value::Object(data) = data else {
        return Err(format!(
            "Credential file {} is not a JSON object. Delete it and re-add credentials via /auth.",
            path.display()
        ));
    };
    if data.get("version").and_then(Value::as_i64) != Some(STORAGE_VERSION)
        || data.get("version").is_some_and(Value::is_boolean)
    {
        let version = data.get("version").map_or_else(|| "None".to_owned(), py_value_repr);
        return Err(format!(
            "Credential file {} has unsupported version {version} (expected {STORAGE_VERSION}). Delete it and \
             re-add credentials via /auth.",
            path.display()
        ));
    }
    Ok(Some(data))
}

fn py_value_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::String(s) => crate::paths::py_repr(s),
        other => other.to_string(),
    }
}

/// Python's `str()` of the `OSError` a `chmod` of `path` raised.
#[cfg(unix)]
fn chmod_error_text(error: &std::io::Error, path: &Path) -> String {
    let text = error.to_string();
    match error.raw_os_error() {
        Some(errno) => {
            let suffix = format!(" (os error {errno})");
            let text = text.strip_suffix(&suffix).unwrap_or(&text);
            format!(
                "[Errno {errno}] {text}: {}",
                crate::paths::py_repr(&path.display().to_string())
            )
        }
        None => text,
    }
}

/// Python's `_write_raw`: the chmod warnings the caller must surface.
fn write_raw(path: &Path, data: &Map<String, Value>) -> Result<Vec<String>, String> {
    let fail = |e: std::io::Error| {
        format!(
            "Failed to write credential file {}: {e}. Check available disk space and the permissions on the parent \
             directory.",
            path.display()
        )
    };
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut warnings: Vec<String> = Vec::new();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(fail)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Err(e) = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700))
            {
                warnings.push(format!(
                    "Could not set mode 0700 on {}: {}. Stored API keys may be readable by other \
                     local users.",
                    parent.display(),
                    chmod_error_text(&e, parent)
                ));
            }
        }
    }
    let tmp = path.with_extension("json.tmp");
    let _ = std::fs::remove_file(&tmp);
    let payload = serde_json::to_vec(data).map_err(|e| e.to_string())?;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let result = options
        .open(&tmp)
        .and_then(|mut file| file.write_all(&payload))
        .and_then(|()| std::fs::rename(&tmp, path));
    if let Err(e) = result {
        let _ = std::fs::remove_file(&tmp);
        return Err(fail(e));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(e) = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)) {
            warnings.push(format!(
                "Could not set mode 0600 on {}: {}. Stored API keys may be world-readable.",
                path.display(),
                chmod_error_text(&e, path)
            ));
        }
    }
    for warning in &warnings {
        tracing::warn!("{warning}");
    }
    Ok(warnings)
}

/// The stored credentials, Python's `load_credentials`.
///
/// # Errors
///
/// When the file exists but is corrupt.
pub fn load_credentials(paths: &Paths) -> Result<Vec<(String, Credential)>, String> {
    let Some(data) = read_raw(&auth_path(paths))? else { return Ok(Vec::new()) };
    let Some(Value::Object(creds)) = data.get("credentials") else { return Ok(Vec::new()) };
    let text = |entry: &Map<String, Value>, key: &str| {
        entry.get(key).and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_owned)
    };
    Ok(creds
        .iter()
        .filter_map(|(provider, entry)| {
            let entry = entry
                .as_object()
                .filter(|e| e.get("type").and_then(Value::as_str) == Some("api_key"))?;
            let key = text(entry, "key")?;
            Some((
                provider.clone(),
                Credential {
                    key,
                    base_url: text(entry, "base_url"),
                    project: text(entry, "project"),
                },
            ))
        })
        .collect())
}

fn stored(paths: &Paths, provider: &str) -> Result<Option<Credential>, String> {
    Ok(load_credentials(paths)?.into_iter().find(|(p, _)| p == provider).map(|(_, c)| c))
}

/// Stores a key, Python's `set_stored_key`; the chmod warnings to show
/// (Python's `WriteOutcome.warnings`).
///
/// # Errors
///
/// Python's `ValueError` and `RuntimeError` messages.
pub fn set_stored_key(
    paths: &Paths,
    provider: &str,
    key: &str,
    base_url: Option<&str>,
    project: Option<&str>,
) -> Result<Vec<String>, String> {
    if provider.is_empty() {
        return Err("Provider name cannot be empty".into());
    }
    let cleaned = key.trim();
    if cleaned.is_empty() {
        return Err("API key cannot be empty".into());
    }
    let path = auth_path(paths);
    let mut data = read_raw(&path)?.unwrap_or_default();
    let mut creds = match data.remove("credentials") {
        Some(Value::Object(creds)) => creds,
        _ => Map::new(),
    };
    let mut entry = json!({
        "type": "api_key",
        "key": cleaned,
        "added_at": chrono::Utc::now().format("%Y-%m-%dT%H:%M:%S+00:00").to_string(),
    });
    let base_url = base_url.map(str::trim).unwrap_or_default();
    if !base_url.is_empty() {
        entry["base_url"] = json!(base_url);
    }
    let project = project.map(str::trim).unwrap_or_default();
    if !project.is_empty() {
        if provider != LANGSMITH_SERVICE {
            return Err(format!(
                "project is only valid for the langsmith service, not {}",
                crate::paths::py_repr(provider)
            ));
        }
        entry["project"] = json!(project);
    }
    creds.insert(provider.to_owned(), entry);
    data.insert("version".into(), json!(STORAGE_VERSION));
    data.insert("credentials".into(), Value::Object(creds));
    write_raw(&path, &data)
}

/// Removes a key, Python's `delete_stored_key`: whether one was stored,
/// and the chmod warnings of the rewrite (Python's `DeleteOutcome`).
///
/// # Errors
///
/// When the store is corrupt or cannot be written.
pub fn delete_stored_key(paths: &Paths, provider: &str) -> Result<(bool, Vec<String>), String> {
    let path = auth_path(paths);
    let Some(mut data) = read_raw(&path)? else { return Ok((false, Vec::new())) };
    let Some(Value::Object(creds)) = data.get_mut("credentials") else {
        return Ok((false, Vec::new()));
    };
    if creds.remove(provider).is_none() {
        return Ok((false, Vec::new()));
    }
    data.insert("version".into(), json!(STORAGE_VERSION));
    let warnings = write_raw(&path, &data)?;
    Ok((true, warnings))
}

/// The key variable of a provider or service, Python's
/// `get_credential_env_var`.
pub fn credential_env_var(config: &Config, provider: &str) -> Option<String> {
    if let Some(var) = config_str(config, provider, "api_key_env") {
        return Some(var.to_owned());
    }
    SERVICE_API_KEY_ENV
        .iter()
        .chain(PROVIDER_API_KEY_ENV.iter())
        .find(|(p, _)| *p == provider)
        .map(|(_, v)| (*v).to_owned())
}

/// Copies every stored key (and its endpoint) into the environment
/// snapshot, Python's `apply_stored_credentials`: a stored key wins over the
/// shell's, and a key without an endpoint clears inherited base URLs.
pub fn apply_stored_credentials(paths: &Paths, config: &Config, env: &mut Env) {
    let Ok(creds) = load_credentials(paths) else { return };
    for (provider, credential) in creds {
        let Some(var) = credential_env_var(config, &provider) else { continue };
        let mut names: Vec<String> = PROVIDER_BASE_URL_ENV
            .iter()
            .find(|(p, _)| *p == provider)
            .map(|(_, v)| v.iter().map(|s| (*s).to_owned()).collect())
            .unwrap_or_default();
        if let Some(canonical) = config_str(config, &provider, "base_url_env") {
            names.insert(0, canonical.to_owned());
        }
        for (index, name) in names.iter().enumerate() {
            match (&credential.base_url, index) {
                (Some(url), 0) => env.set(name.clone(), url.clone()),
                _ => env.remove(name),
            }
        }
        env.set(var, credential.key.clone());
        if provider == LANGSMITH_SERVICE
            && let Some(project) = &credential.project
        {
            env.set("LANGSMITH_PROJECT", project.clone());
        }
    }
}

/// Where a provider's credentials resolve from, Python's `_resolution_label`
/// over `get_provider_auth_status` / `get_service_auth_status`.
pub fn resolution_label(paths: &Paths, config: &Config, env: &Env, provider: &str) -> String {
    if provider == CODEX_PROVIDER {
        // `_get_codex_auth_status`: `CONFIGURED` with the `STORED` source
        // when a token is stored.
        let store = crate::openai_codex::default_store_path(paths);
        let (configured, _) = crate::openai_codex::auth_detail(&store);
        return if configured { "stored".into() } else { "missing".into() };
    }
    let has_stored = stored(paths, provider).ok().flatten().is_some();
    let resolved_name = |canonical: &str| {
        let prefixed = format!("{ENV_PREFIX}{canonical}");
        if !canonical.starts_with(ENV_PREFIX) && env.contains(&prefixed) {
            prefixed
        } else {
            canonical.to_owned()
        }
    };
    let configured = |var: &str, fallbacks: &[&str]| -> Option<String> {
        if has_stored {
            return Some("stored".into());
        }
        std::iter::once(var)
            .chain(fallbacks.iter().copied())
            .find(|v| env.resolve(v).is_some_and(|value| !value.trim().is_empty()))
            .map(|v| format!("env: {}", resolved_name(v)))
    };
    if let Some((_, var)) = SERVICE_API_KEY_ENV.iter().find(|(s, _)| *s == provider) {
        let fallbacks = SERVICE_FALLBACK_ENV
            .iter()
            .find(|(s, _)| *s == provider)
            .map(|(_, f)| *f)
            .unwrap_or_default();
        return configured(var, fallbacks).unwrap_or_else(|| "missing".into());
    }
    if crate::model::provider_config(config, provider).is_some() {
        if let Some(var) = config_str(config, provider, "api_key_env") {
            return configured(var, &[]).unwrap_or_else(|| "missing".into());
        }
        if config_str(config, provider, "class_path").is_some() {
            return "custom auth".into();
        }
    }
    if let Some((_, var)) = PROVIDER_API_KEY_ENV.iter().find(|(p, _)| *p == provider) {
        if let Some(label) = configured(var, &[]) {
            return label;
        }
        if ["google_anthropic_vertex", "google_vertexai"].contains(&provider) {
            return "implicit auth".into();
        }
        return "missing".into();
    }
    if provider == "ollama" {
        let endpoint = crate::model::base_url(config, env, provider);
        let local = endpoint.as_deref().is_none_or(|url| {
            let host =
                url.split("://").nth(1).unwrap_or(url).split(['/', ':']).next().unwrap_or_default();
            matches!(host, "localhost" | "127.0.0.1" | "::1" | "[" | "0.0.0.0") || host.is_empty()
        });
        return if local { "local provider".into() } else { "remote endpoint".into() };
    }
    "credentials unknown".into()
}

/// The providers of `auth list`, Python's `_known_providers`, and the
/// corrupt-store warning.
pub fn known_providers(paths: &Paths, config: &Config) -> (Vec<String>, Option<String>) {
    let (stored, warning) = match load_credentials(paths) {
        Ok(creds) => (creds.into_iter().map(|(p, _)| p).collect::<Vec<_>>(), None),
        Err(e) => (Vec::new(), Some(e)),
    };
    let mut providers: Vec<String> = PROVIDER_API_KEY_ENV
        .iter()
        .map(|(p, _)| *p)
        .filter(|p| INSTALLED_PROVIDERS.contains(p))
        .chain(SERVICE_API_KEY_ENV.iter().map(|(s, _)| *s))
        // `openai_codex` when the OpenAI integration is installed.
        .chain(INSTALLED_PROVIDERS.contains(&"openai").then_some(CODEX_PROVIDER))
        .map(str::to_owned)
        .chain(stored)
        .chain(
            configured_providers(config)
                .into_iter()
                .filter(|p| config_str(config, p, "api_key_env").is_some()),
        )
        .collect();
    providers.sort();
    providers.dedup();
    (providers, warning)
}

/// Runs `dcode auth`, Python's `run_auth_command`.
#[allow(clippy::too_many_arguments)]
pub fn run_auth_command(
    command: &str,
    ns: &crate::args::Namespace,
    paths: &Paths,
    config: &Config,
    env: &Env,
    stdin: &crate::cli::Stdin,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    let rows = |providers: &[String], out: &mut dyn Write| {
        let width = providers.iter().map(|p| p.chars().count()).max().unwrap_or(0);
        for provider in providers {
            let label = resolution_label(paths, config, env, provider);
            let _ = writeln!(out, "{provider:<width$}  {label}");
        }
    };
    match command {
        "auth list" => {
            let (providers, warning) = known_providers(paths, config);
            if let Some(warning) = warning {
                let _ = writeln!(stderr, "Warning: {warning}");
            }
            if providers.is_empty() {
                let _ = writeln!(stdout, "No providers found.");
            } else {
                rows(&providers, stdout);
            }
            0
        }
        "auth status" => {
            let Some(provider) = ns.text("provider") else {
                let _ = writeln!(
                    stderr,
                    "Error: auth status requires a provider. Use `dcode auth list` to show all providers."
                );
                return 1;
            };
            if let Err(warning) = load_credentials(paths) {
                let _ = writeln!(stderr, "Warning: {warning}");
            }
            rows(&[provider.to_owned()], stdout);
            0
        }
        "auth set" => run_set(ns, paths, env, stdin, stdout, stderr),
        "auth remove" => {
            let provider = ns.text("provider").unwrap_or_default();
            if provider == CODEX_PROVIDER {
                let store = crate::openai_codex::default_store_path(paths);
                return match crate::openai_codex::logout(&store) {
                    Ok(true) => {
                        let _ = writeln!(stdout, "Removed stored credential for {provider}.");
                        0
                    }
                    Ok(false) => {
                        let _ = writeln!(stdout, "No stored credential for {provider}.");
                        0
                    }
                    Err(e) => {
                        let _ = writeln!(
                            stderr,
                            "Error: failed to remove stored credential for {provider}: {e}"
                        );
                        1
                    }
                };
            }
            match delete_stored_key(paths, provider) {
                Ok((true, warnings)) => {
                    // Python surfaces chmod warnings on the rewritten store.
                    for warning in warnings {
                        let _ = writeln!(stderr, "Warning: {warning}");
                    }
                    let _ = writeln!(stdout, "Removed stored credential for {provider}.");
                    0
                }
                Ok((false, _)) => {
                    let _ = writeln!(stdout, "No stored credential for {provider}.");
                    0
                }
                Err(e) => {
                    let _ = writeln!(stderr, "Error: {e}");
                    1
                }
            }
        }
        "auth path" => {
            let _ = writeln!(stdout, "{}", auth_path(paths).display());
            0
        }
        _ => 0,
    }
}

/// Python's `normalize_langsmith_endpoint`: the `us`/`eu` shorthands.
fn normalize_langsmith_endpoint(value: &str) -> String {
    let value = value.trim();
    match value.to_lowercase().as_str() {
        "us" => "https://api.smith.langchain.com".into(),
        "eu" => "https://eu.api.smith.langchain.com".into(),
        _ => value.to_owned(),
    }
}

/// Python's `is_http_url`: an `http`/`https` URL with a host without
/// whitespace (scheme compared case-insensitively, as `urlparse` lowercases it).
fn is_http_url(value: &str) -> bool {
    let Some((scheme, rest)) = value.split_once("://") else { return false };
    if !matches!(scheme.to_lowercase().as_str(), "http" | "https") {
        return false;
    }
    let netloc = rest.split(['/', '?', '#']).next().unwrap_or_default();
    !netloc.is_empty() && !netloc.chars().any(char::is_whitespace)
}

fn run_set(
    ns: &crate::args::Namespace,
    paths: &Paths,
    env: &Env,
    stdin: &crate::cli::Stdin,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    let provider = ns.text("provider").unwrap_or_default();
    let project = ns.text("project");
    let base_url = ns.text("base_url");
    let fail = |stderr: &mut dyn Write, message: &str| {
        let _ = writeln!(stderr, "Error: {message}");
        1
    };
    if provider == CODEX_PROVIDER {
        return fail(
            stderr,
            "openai_codex uses ChatGPT OAuth, not API keys. Run `/auth` and select openai_codex to sign in.",
        );
    }
    if project.is_some() && provider != LANGSMITH_SERVICE {
        return fail(stderr, &format!("--project is only valid for {LANGSMITH_SERVICE}."));
    }
    let base_url_override = base_url.map(|url| {
        if provider == LANGSMITH_SERVICE {
            normalize_langsmith_endpoint(url)
        } else {
            url.trim().to_owned()
        }
    });
    if let Some(url) = &base_url_override
        && !url.is_empty()
        && !is_http_url(url)
    {
        return fail(stderr, "--base-url must be an http(s) URL.");
    }
    let key = if let Some(var) = ns.text("from_env") {
        match env.get(var).filter(|k| !k.trim().is_empty()) {
            Some(key) => key.to_owned(),
            None => {
                return fail(
                    stderr,
                    &format!("environment variable {var} is not set or is empty."),
                );
            }
        }
    } else {
        match stdin {
            crate::cli::Stdin::Piped(text) if !text.trim().is_empty() => text.clone(),
            crate::cli::Stdin::Terminal => {
                return fail(
                    stderr,
                    &format!(
                        "refusing to read an API key from an interactive terminal.\nPipe the key via stdin (e.g. \
                         `echo $KEY | dcode auth set {provider}`) or use --from-env VAR."
                    ),
                );
            }
            _ => return fail(stderr, "no API key received on stdin."),
        }
    };
    let previous = match stored(paths, provider) {
        Ok(previous) => previous,
        Err(e) => return fail(stderr, &e),
    };
    let project =
        project.map(str::to_owned).or_else(|| previous.as_ref().and_then(|c| c.project.clone()));
    let base_url =
        if base_url.is_some() { base_url_override } else { previous.and_then(|c| c.base_url) };
    match set_stored_key(paths, provider, &key, base_url.as_deref(), project.as_deref()) {
        Ok(warnings) => {
            for warning in warnings {
                let _ = writeln!(stderr, "Warning: {warning}");
            }
            let _ = writeln!(stdout, "Stored credential for {provider}.");
            0
        }
        Err(e) => fail(stderr, &e),
    }
}
