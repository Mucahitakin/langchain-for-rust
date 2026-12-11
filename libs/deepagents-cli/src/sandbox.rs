//! Remote sandboxes for `--sandbox`, Python's `integrations/sandbox_registry.py`
//! and `integrations/sandbox_factory.py`, over the provider crates in
//! `libs/partners`.

use std::collections::BTreeMap;
use std::io::Write;
use std::sync::Arc;
use std::time::Duration;

use deepagents::Backend;
use deepagents::backends::SandboxBackend;
use serde_json::Value;

use crate::config::Config;
use crate::env::Env;
use crate::glyphs::Glyphs;

/// What the command line knows about a provider, Python's
/// `SandboxProviderMetadata`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Metadata {
    /// The provider name.
    pub name: String,
    /// The working directory inside the sandbox.
    pub working_dir: String,
    /// `--sandbox-id` can attach to an existing sandbox.
    pub supports_sandbox_id: bool,
    /// `--sandbox-snapshot-name` is honored.
    pub supports_snapshot_name: bool,
}

/// The built-in providers, Python's `BUILTIN_METADATA`:
/// `(name, working_dir, supports_sandbox_id, supports_snapshot_name)`.
pub const BUILTIN_METADATA: [(&str, &str, bool, bool); 7] = [
    ("agentcore", "/tmp", false, false),
    ("daytona", "/home/daytona", true, true),
    ("langsmith", "/root", true, true),
    ("modal", "/workspace", true, false),
    ("openshell", "/sandbox", true, false),
    ("runloop", "/home/user", true, true),
    ("vercel", "/vercel/sandbox", true, false),
];

/// Python's `SandboxRegistry` over `config.toml`'s `[sandboxes]`.
#[derive(Debug, Clone, Default)]
pub struct Registry {
    default: Option<String>,
    providers: BTreeMap<String, serde_json::Map<String, Value>>,
}

impl Registry {
    /// Reads `[sandboxes]` of the configuration.
    pub fn load(config: &Config) -> Self {
        let sandboxes = config.document.get("sandboxes").and_then(Value::as_object);
        let default = sandboxes
            .and_then(|s| s.get("default"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let providers = sandboxes
            .and_then(|s| s.get("providers"))
            .and_then(Value::as_object)
            .map(|p| {
                p.iter()
                    .filter_map(|(name, entry)| Some((name.clone(), entry.as_object()?.clone())))
                    .collect()
            })
            .unwrap_or_default();
        Self { default, providers }
    }

    /// `[sandboxes].default`.
    pub fn default_provider(&self) -> Option<&str> {
        self.default.as_deref()
    }

    /// Every provider name, sorted.
    pub fn available_providers(&self) -> Vec<String> {
        let mut names: Vec<String> = BUILTIN_METADATA
            .iter()
            .map(|(n, ..)| (*n).to_owned())
            .chain(self.providers.keys().cloned())
            .collect();
        names.sort();
        names.dedup();
        names
    }

    /// Whether a provider is known.
    pub fn is_available(&self, name: &str) -> bool {
        self.providers.contains_key(name) || BUILTIN_METADATA.iter().any(|(n, ..)| *n == name)
    }

    /// The metadata of a provider, config entries overriding built-ins.
    pub fn metadata(&self, name: &str) -> Option<Metadata> {
        let base =
            BUILTIN_METADATA.iter().find(|(n, ..)| *n == name).map(|(n, dir, id, snap)| Metadata {
                name: (*n).to_owned(),
                working_dir: (*dir).to_owned(),
                supports_sandbox_id: *id,
                supports_snapshot_name: *snap,
            });
        let Some(entry) = self.providers.get(name) else { return base };
        let flag =
            |key: &str, fallback: bool| entry.get(key).and_then(Value::as_bool).unwrap_or(fallback);
        Some(Metadata {
            name: name.to_owned(),
            working_dir: entry
                .get("working_dir")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .or_else(|| base.as_ref().map(|b| b.working_dir.clone()))
                .unwrap_or_else(|| "/workspace".into()),
            supports_sandbox_id: flag(
                "supports_sandbox_id",
                base.as_ref().is_none_or(|b| b.supports_sandbox_id),
            ),
            supports_snapshot_name: flag(
                "supports_snapshot_name",
                base.as_ref().is_some_and(|b| b.supports_snapshot_name),
            ),
        })
    }

    /// `class_path` of a configured provider: a Python class.
    fn class_path(&self, name: &str) -> Option<&str> {
        self.providers.get(name)?.get("class_path")?.as_str()
    }
}

/// Why a sandbox could not be started, by the Python exception the server
/// catches in `server_graph.py`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SandboxError {
    /// `ValueError`: missing credentials or unsupported options.
    Config(String),
    /// `NotImplementedError`.
    NotSupported,
    /// `ImportError`: a provider class that cannot be loaded.
    NotInstalled,
    /// Any other failure.
    Failed(String),
}

impl SandboxError {
    /// The startup error Python prints for a provider.
    pub fn message(&self, provider: &str) -> String {
        match self {
            Self::Config(message) => format!("Invalid sandbox configuration: {message}"),
            Self::NotSupported => format!("Sandbox type '{provider}' is not supported"),
            Self::NotInstalled => format!("Sandbox provider '{provider}' is not installed"),
            Self::Failed(message) => format!("Sandbox creation failed for '{provider}': {message}"),
        }
    }
}

/// A provider crate's error: configuration and input errors are Python's
/// `ValueError`.
fn classify(error: langchain_core::Error) -> SandboxError {
    match error {
        langchain_core::Error::Config(m) | langchain_core::Error::InvalidInput(m) => {
            SandboxError::Config(m)
        }
        other => SandboxError::Failed(other.to_string()),
    }
}

/// A provider instance able to delete what it created.
#[allow(clippy::large_enum_variant)]
enum Provider {
    Daytona(langchain_daytona::Daytona),
    Modal(langchain_modal::ModalProvider),
    Runloop(langchain_runloop::RunloopProvider),
    Vercel(langchain_vercel_sandbox::VercelProvider),
    AgentCore(langchain_agentcore_codeinterpreter::AgentCoreProvider),
    OpenShell(langchain_nvidia_openshell::OpenShellProvider),
}

/// A sandbox in use, Python's `create_sandbox` context.
pub struct Sandbox {
    /// The provider name.
    pub provider: String,
    /// The sandbox's identifier.
    pub id: String,
    /// The backend the agent uses.
    pub backend: Arc<dyn Backend>,
    owned: bool,
    instance: Provider,
}

impl std::fmt::Debug for Sandbox {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sandbox")
            .field("provider", &self.provider)
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

/// Python's `str.capitalize`.
fn capitalize(text: &str) -> String {
    let mut chars = text.chars();
    chars.next().map_or_else(String::new, |first| {
        first.to_uppercase().chain(chars.flat_map(char::to_lowercase)).collect()
    })
}

/// A variable lookup, as the provider crates take it.
type EnvLookup = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// A lookup over the environment snapshot (the providers apply the
/// `DEEPAGENTS_CODE_` prefixed overrides themselves).
fn lookup(env: &Env) -> EnvLookup {
    let env = env.clone();
    Arc::new(move |name: &str| env.get(name).map(str::to_owned))
}

fn resolved(env: &Env, name: &str) -> Option<String> {
    env.resolve(name).filter(|v| !v.is_empty()).map(str::to_owned)
}

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(180);

async fn create_provider(name: &str, env: &Env) -> Result<Provider, SandboxError> {
    let e = classify;
    Ok(match name {
        "daytona" => {
            let Some(key) = resolved(env, "DAYTONA_API_KEY") else {
                return Err(SandboxError::Config(
                    "No Daytona API key found. Set DAYTONA_API_KEY or DEEPAGENTS_CODE_DAYTONA_API_KEY.".into(),
                ));
            };
            let mut config =
                langchain_daytona::DaytonaConfig::new(langchain_core::SecretString::new(key));
            if let Some(url) = resolved(env, "DAYTONA_API_URL") {
                config.http.base_url = url;
            }
            Provider::Daytona(langchain_daytona::Daytona::new(config).map_err(e)?)
        }
        "runloop" => {
            let Some(key) = resolved(env, "RUNLOOP_API_KEY") else {
                return Err(SandboxError::Config(
                    "No Runloop API key found. Set RUNLOOP_API_KEY or DEEPAGENTS_CODE_RUNLOOP_API_KEY.".into(),
                ));
            };
            let snapshot = env.clone();
            Provider::Runloop(
                langchain_runloop::RunloopProvider::new(langchain_core::SecretString::new(key))
                    .map_err(e)?
                    .with_env_resolver(Arc::new(move |n: &str| resolved(&snapshot, n))),
            )
        }
        "modal" => Provider::Modal(
            langchain_modal::ModalProvider::with_env(lookup(env), lookup(env)).await.map_err(e)?,
        ),
        "vercel" => Provider::Vercel(
            langchain_vercel_sandbox::VercelProvider::with_env(lookup(env), lookup(env))
                .map_err(e)?,
        ),
        "agentcore" => Provider::AgentCore(
            langchain_agentcore_codeinterpreter::AgentCoreProvider::with_env(
                None,
                lookup(env),
                lookup(env),
            )
            .await
            .map_err(e)?,
        ),
        "openshell" => Provider::OpenShell(
            langchain_nvidia_openshell::OpenShellProvider::with_env(lookup(env)).map_err(e)?,
        ),
        "langsmith" => {
            let has_key = ["LANGSMITH_SANDBOX_API_KEY", "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"]
                .iter()
                .any(|name| resolved(env, name).is_some());
            if !has_key {
                return Err(SandboxError::Config(
                    "No LangSmith sandbox API key found. Set LANGSMITH_API_KEY, LANGCHAIN_API_KEY, or \
                     LANGSMITH_SANDBOX_API_KEY (or the DEEPAGENTS_CODE_-prefixed equivalents)."
                        .into(),
                ));
            }
            // LangSmith is out of scope for the Rust build: there is no port of
            // its sandbox SDK.
            return Err(SandboxError::NotInstalled);
        }
        other => return Err(SandboxError::Config(format!("Unknown sandbox provider: {other}"))),
    })
}

/// Python's `_DaytonaProvider._ensure_snapshot`: a snapshot by name,
/// built from `image` when it does not exist.
async fn daytona_ensure_snapshot(
    client: &langchain_daytona::Daytona,
    snapshot_name: &str,
    image: &str,
) -> Result<String, SandboxError> {
    let existing = client.get_snapshot(snapshot_name).await.map_err(|e| {
        SandboxError::Failed(format!("Failed to look up snapshot '{snapshot_name}': {e}"))
    })?;
    if let Some(existing) = existing {
        let state = existing.state.clone().unwrap_or_else(|| "None".into());
        if state == DAYTONA_SNAPSHOT_READY_STATE {
            return Ok(existing.name);
        }
        if state == "inactive" {
            return Err(SandboxError::Failed(format!(
                "Snapshot '{snapshot_name}' is inactive. Activate it with Daytona's snapshot.activate API before \
                 retrying."
            )));
        }
        return Err(SandboxError::Failed(format!(
            "Snapshot '{snapshot_name}' exists but is in state '{state}'. Wait for it to finish building, or \
             delete it to rebuild."
        )));
    }
    let built = client.create_snapshot(snapshot_name, image).await.map_err(|e| {
        SandboxError::Failed(format!("Failed to build snapshot '{snapshot_name}': {e}"))
    })?;
    let state = built.state.clone().unwrap_or_else(|| "None".into());
    if state != DAYTONA_SNAPSHOT_READY_STATE {
        return Err(SandboxError::Failed(format!(
            "Snapshot '{snapshot_name}' finished building in state '{state}' rather than \
             '{DAYTONA_SNAPSHOT_READY_STATE}'."
        )));
    }
    Ok(built.name)
}

/// Python's `_DAYTONA_DEFAULT_IMAGE`.
const DAYTONA_DEFAULT_IMAGE: &str = "python:3";
/// Python's `_DAYTONA_SNAPSHOT_READY_STATE`.
const DAYTONA_SNAPSHOT_READY_STATE: &str = "active";

/// Python's `_DaytonaProvider.get_or_create`: a new sandbox (from
/// `DAYTONA_SANDBOX_SNAPSHOT_ID` as is, or the snapshot named by the option or
/// `DAYTONA_SANDBOX_SNAPSHOT_NAME`, built when missing), polled until it
/// answers.
async fn daytona_create(
    client: &langchain_daytona::Daytona,
    env: &Env,
    sandbox_id: Option<&str>,
    snapshot: Option<&str>,
) -> Result<(String, Arc<dyn Backend>), SandboxError> {
    if sandbox_id.is_some_and(|id| !id.is_empty()) {
        return Err(SandboxError::NotSupported);
    }
    let snapshot_ref = match resolved(env, "DAYTONA_SANDBOX_SNAPSHOT_ID") {
        Some(id) => Some(id),
        None => match snapshot
            .map(str::to_owned)
            .or_else(|| resolved(env, "DAYTONA_SANDBOX_SNAPSHOT_NAME"))
        {
            Some(name) => {
                Some(daytona_ensure_snapshot(client, &name, DAYTONA_DEFAULT_IMAGE).await?)
            }
            None => None,
        },
    };
    let params = langchain_daytona::CreateSandboxParams {
        snapshot: snapshot_ref.clone(),
        ..Default::default()
    };
    let info = client.create(&params).await.map_err(|error| {
        SandboxError::Failed(format!(
            "Failed to create sandbox from snapshot '{}': {error}",
            snapshot_ref.as_deref().unwrap_or("None")
        ))
    })?;
    let backend =
        client.runner(&info).await.and_then(langchain_daytona::DaytonaRunner::into_backend);
    let backend = match backend {
        Ok(backend) => backend,
        Err(error) => {
            let _ = client.delete(&info.id).await;
            return Err(SandboxError::Failed(error.to_string()));
        }
    };
    let mut last_error = None;
    for _ in 0..DEFAULT_TIMEOUT.as_secs() / 2 {
        match backend.execute("echo ready", Some(Duration::from_secs(5))).await {
            Ok(result) if result.exit_code == Some(0) => return Ok((info.id, Arc::new(backend))),
            Ok(_) => {}
            Err(error) => last_error = Some(error.to_string()),
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
    let _ = client.delete(&info.id).await;
    let detail = last_error.map(|e| format!(" Last error: {e}")).unwrap_or_default();
    Err(SandboxError::Failed(format!(
        "Daytona sandbox failed to start within {} seconds.{detail}",
        DEFAULT_TIMEOUT.as_secs()
    )))
}

fn boxed<B: SandboxBackend + 'static>(backend: B) -> (String, Arc<dyn Backend>) {
    (backend.id().to_owned(), Arc::new(backend))
}

/// Starts or attaches to a sandbox, Python's `create_sandbox` (the status
/// lines go to `out`). A sandbox it creates is removed by [`Sandbox::close`].
///
/// # Errors
///
/// Python's messages for unsupported options, missing credentials and
/// failed starts or setup scripts.
#[allow(clippy::too_many_arguments)]
pub async fn create_sandbox(
    registry: &Registry,
    provider: &str,
    env: &Env,
    sandbox_id: Option<&str>,
    snapshot_name: Option<&str>,
    setup_script: Option<&str>,
    glyphs: &Glyphs,
    out: &mut (dyn Write + Send),
) -> Result<Sandbox, SandboxError> {
    let metadata = registry.metadata(provider);
    if let Some(snapshot) = snapshot_name {
        if !metadata.as_ref().is_some_and(|m| m.supports_snapshot_name) {
            return Err(SandboxError::Config(format!(
                "snapshot_name is not supported by provider {} (got snapshot_name={})",
                crate::paths::py_repr(provider),
                crate::paths::py_repr(snapshot)
            )));
        }
        if sandbox_id.is_some() {
            return Err(SandboxError::Config(
                "snapshot_name cannot be combined with sandbox_id; snapshots only apply when creating a fresh \
                 sandbox"
                    .into(),
            ));
        }
    }
    // A `class_path` names a Python class, which cannot be imported here:
    // Python's `ImportError` for a class that is not installed.
    if registry.class_path(provider).is_some() {
        return Err(SandboxError::NotInstalled);
    }
    if registry.providers.contains_key(provider)
        && !BUILTIN_METADATA.iter().any(|(n, ..)| *n == provider)
    {
        return Err(SandboxError::Config(format!(
            "Sandbox provider '{provider}' config is missing 'class_path'"
        )));
    }
    let instance = create_provider(provider, env).await?;
    let _ = writeln!(out, "Starting {provider} sandbox...");
    let e = classify;
    let (id, backend) = match &instance {
        Provider::Daytona(client) => daytona_create(client, env, sandbox_id, snapshot_name).await?,
        Provider::Runloop(p) => boxed(
            p.get_or_create(langchain_runloop::GetOrCreate {
                sandbox_id: sandbox_id.map(str::to_owned),
                snapshot: snapshot_name.map(str::to_owned),
                ..Default::default()
            })
            .await
            .map_err(e)?,
        ),
        Provider::Modal(p) => boxed(p.get_or_create(sandbox_id, DEFAULT_TIMEOUT).await.map_err(e)?),
        Provider::Vercel(p) => {
            boxed(p.get_or_create(sandbox_id, DEFAULT_TIMEOUT).await.map_err(e)?)
        }
        Provider::AgentCore(p) => boxed(p.get_or_create(sandbox_id).await.map_err(e)?),
        Provider::OpenShell(p) => {
            boxed(p.get_or_create(sandbox_id, DEFAULT_TIMEOUT).await.map_err(e)?)
        }
    };
    let sandbox = Sandbox {
        provider: provider.to_owned(),
        id,
        backend,
        owned: sandbox_id.is_none(),
        instance,
    };
    let _ = writeln!(
        out,
        "{} {} sandbox ready: {}",
        glyphs.checkmark,
        capitalize(provider),
        sandbox.id
    );
    if let Some(script) = setup_script
        && let Err(message) = sandbox.run_setup(script, env, glyphs, out).await
    {
        sandbox.close(glyphs, out).await;
        return Err(SandboxError::Failed(message));
    }
    Ok(sandbox)
}

/// Python's `string.Template.safe_substitute`: `$name`, `${name}` and `$$`;
/// unknown names stay as written.
pub fn safe_substitute(template: &str, env: &Env) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(at) = rest.find('$') {
        out.push_str(&rest[..at]);
        let after = &rest[at + 1..];
        if let Some(tail) = after.strip_prefix('$') {
            out.push('$');
            rest = tail;
            continue;
        }
        let is_start = |c: char| c == '_' || c.is_ascii_alphabetic();
        let ident_len = |s: &str| {
            if !s.starts_with(is_start) {
                return 0;
            }
            s.find(|c: char| !(c == '_' || c.is_ascii_alphanumeric())).unwrap_or(s.len())
        };
        if let Some(inner) = after.strip_prefix('{') {
            let len = ident_len(inner);
            if len > 0 && inner[len..].starts_with('}') {
                match env.get(&inner[..len]) {
                    Some(value) => out.push_str(value),
                    None => out.push_str(&rest[at..at + len + 3]),
                }
                rest = &inner[len + 1..];
                continue;
            }
        } else {
            let len = ident_len(after);
            if len > 0 {
                match env.get(&after[..len]) {
                    Some(value) => out.push_str(value),
                    None => out.push_str(&rest[at..at + len + 1]),
                }
                rest = &after[len..];
                continue;
            }
        }
        out.push('$');
        rest = after;
    }
    out.push_str(rest);
    out
}

/// Python's `shlex.quote`.
pub fn shlex_quote(text: &str) -> String {
    if text.is_empty() {
        return "''".into();
    }
    if text.chars().all(|c| c.is_ascii_alphanumeric() || "@%+=:,./-_".contains(c)) {
        return text.to_owned();
    }
    format!("'{}'", text.replace('\'', "'\"'\"'"))
}

impl Sandbox {
    /// The sandbox's command runner.
    fn runner(&self) -> Result<&dyn SandboxBackend, String> {
        self.backend.as_sandbox().ok_or_else(|| "the sandbox cannot run commands".to_owned())
    }

    /// Python's `_run_sandbox_setup`.
    async fn run_setup(
        &self,
        script: &str,
        env: &Env,
        glyphs: &Glyphs,
        out: &mut (dyn Write + Send),
    ) -> Result<(), String> {
        let path = std::path::Path::new(script);
        if !path.exists() {
            return Err(format!("Setup script not found: {script}"));
        }
        let _ = writeln!(out, "Running setup script: {script}...");
        let content = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let expanded = safe_substitute(&content, env);
        let result = self
            .runner()?
            .execute(&format!("bash -c {}", shlex_quote(&expanded)), None)
            .await
            .map_err(|e| e.to_string())?;
        let code = result.exit_code.unwrap_or(-1);
        if code != 0 {
            let _ = writeln!(out, "Setup script failed (exit {code}):");
            let _ = writeln!(out, "{}", result.output);
            return Err("Setup failed - aborting".into());
        }
        let _ = writeln!(out, "{} Setup complete", glyphs.checkmark);
        Ok(())
    }

    /// Removes a sandbox this run created, as Python's `create_sandbox`
    /// does on exit; an attached one is left running.
    pub async fn close(&self, glyphs: &Glyphs, out: &mut (dyn Write + Send)) {
        if !self.owned {
            return;
        }
        let (provider, id) = (&self.provider, &self.id);
        let _ = writeln!(out, "Terminating {provider} sandbox {id}...");
        let result = match &self.instance {
            Provider::Daytona(client) => client.delete(id).await,
            Provider::Runloop(p) => p.delete(id).await,
            Provider::Modal(p) => p.delete(id).await,
            Provider::Vercel(p) => p.delete(id).await,
            Provider::AgentCore(p) => {
                p.delete(id).await;
                Ok(())
            }
            Provider::OpenShell(p) => p.delete(id).await,
        };
        match result {
            Ok(()) => {
                let _ = writeln!(
                    out,
                    "{} {} sandbox {id} terminated",
                    glyphs.checkmark,
                    capitalize(provider)
                );
            }
            Err(error) => {
                let _ = writeln!(
                    out,
                    "{} Cleanup failed for {provider} sandbox {id}: {error}",
                    glyphs.warning
                );
            }
        }
    }
}
