//! `--auto-classifier-model` and classifier-backed Auto approval mode:
//! Python's flag handling in `main.py` (`parse_args` stripping, the
//! headless/sandbox and ACP rejections, the startup resolution of
//! `_start_server_and_get_agent` with `_auto_classifier_spec_problem` and
//! `_classifier_model_after_policy`), `resolve_auto_classifier_model_with_problem`,
//! `default_auto_classifier_model` and
//! `resolve_auto_classifier_model_for_provider` of `config.py`, and the Auto
//! wiring of `create_cli_agent`.
//!
//! An empty `--auto-classifier-model ""` means "review with the main agent
//! model" and overrides the environment and `config.toml`; it is carried as
//! [`INHERIT_CLASSIFIER_MODEL`].
//!
//! The classifier itself is LangChain's [`AutoMode`] middleware here
//! ([`auto_mode_middleware`]): each call of a gated tool is reviewed by the
//! classifier model before it runs and blocked when judged risky; a
//! classifier that fails, times out or cannot be built blocks the call
//! (fails closed), as Python's Auto denies gated actions then. Python's own
//! `AutoModeHITLMiddleware` (`auto_mode.py`: its policy prompt, batch
//! verdicts, deterministic fast paths, denial counters and fallback to a
//! person) is not part of this port.

use std::io::Write;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use langchain::agents::middleware::{AutoMode, AutoModeFailure};
use langchain::language_models::{ChatModel, ChatRequest, ModelProfile};
use langchain::messages::AiMessage;

use crate::config::Config;
pub use crate::configuration::INHERIT_CLASSIFIER_MODEL;
use crate::configuration::{
    AUTO_CLASSIFIER_TIMEOUT_SECONDS_DEFAULT, ProviderResult, PyValue, Resolver, USER_RANK,
    get_option, managed_decided, resolve_auto_classifier_timeout_with_source,
};
use crate::env::{ENV_PREFIX, Env};
use crate::model::{ModelFactory, detect_provider, require_model_allowed, resolve_model};
use crate::paths::py_repr;

/// Python's `_DEFAULT_AUTO_CLASSIFIER_MODELS`.
pub const DEFAULT_AUTO_CLASSIFIER_MODELS: [(&str, &str); 5] = [
    ("anthropic", "anthropic:claude-sonnet-5-5"),
    ("google_genai", "google_genai:gemini-3.8-flash"),
    ("google_vertexai", "google_vertexai:gemini-3.8-flash"),
    ("openai", "openai:gpt-5.6-luna"),
    ("openai_codex", "openai_codex:gpt-6-luna"),
];

/// What Python's interactive launch prints (to `stdout`, in yellow) when
/// the startup mode is Auto under a remote sandbox.
pub const AUTO_UNAVAILABLE_WITH_SANDBOX: &str = "Auto is unavailable with a sandbox. Using Manual.";

/// Python's `parse_args` normalization: the value stripped, an empty one
/// kept (it means "inherit the main agent model").
pub fn normalize_auto_classifier_flag(raw: Option<&str>) -> Option<String> {
    raw.map(|value| value.trim().to_owned())
}

/// Python's rejection of `--auto-classifier-model` outside the interactive
/// TUI: with `-n` (or piped stdin, `headless`) or a remote sandbox the flag
/// would do nothing. Writes Python's Rich error to `stderr`.
///
/// # Errors
///
/// Exit code 2.
pub fn check_auto_classifier_flag(
    flag: Option<&str>,
    headless: bool,
    sandbox: Option<&str>,
    stderr: &mut dyn Write,
    width: usize,
) -> Result<(), i32> {
    let remote = sandbox.is_some_and(|s| s != "none");
    if flag.is_none() || !(headless || remote) {
        return Ok(());
    }
    let because = if headless { "it runs headlessly" } else { "a sandbox is in use" };
    crate::config_cmd::console_print(
        stderr,
        &format!(
            "Error: --auto-classifier-model is only supported in the interactive TUI, where Auto \
             approval mode runs; {because}.\n  dcode --auto-classifier-model anthropic:claude-haiku-4-5"
        ),
        width,
    );
    Err(2)
}

/// Python's ACP rejection: the flag needs the Auto approval mode.
///
/// # Errors
///
/// Exit code 2.
pub fn check_auto_classifier_flag_acp(
    flag: Option<&str>,
    auto_mode: bool,
    stderr: &mut dyn Write,
) -> Result<(), i32> {
    if flag.is_some() && !auto_mode {
        let _ = writeln!(
            stderr,
            "Error: --auto-classifier-model requires Auto mode in ACP mode (--auto-approve or \
             [startup].mode = \"auto\")."
        );
        return Err(2);
    }
    Ok(())
}

/// Python's `default_auto_classifier_model`.
pub fn default_auto_classifier_model(provider: &str) -> Option<&'static str> {
    DEFAULT_AUTO_CLASSIFIER_MODELS.iter().find(|(p, _)| *p == provider).map(|(_, spec)| *spec)
}

/// Python's `blank_auto_classifier_env_name`: the first set variable of
/// the option decides; a blank one vetoes the configured classifier.
pub fn blank_auto_classifier_env_name(env: &Env) -> Option<String> {
    let option = get_option("models.auto_classifier")?;
    let mut names: Vec<String> = Vec::new();
    if let Some(var) = option.env_var {
        let prefixed = format!("{ENV_PREFIX}{var}");
        names.push(if !var.starts_with(ENV_PREFIX) && env.contains(&prefixed) {
            prefixed
        } else {
            var.to_owned()
        });
    }
    names.extend(option.fallback_env_vars.iter().map(|s| (*s).to_owned()));
    for name in names {
        let Some(raw) = env.get(&name) else { continue };
        return raw.trim().is_empty().then_some(name);
    }
    None
}

/// Python's `resolve_auto_classifier_model_with_problem`: `(spec, problem)`,
/// `spec` `None` for the main agent model, `problem` the warning when a
/// configured value was ignored.
pub fn resolve_auto_classifier_model_with_problem(
    resolver: &Resolver<'_>,
    env: &Env,
) -> (Option<String>, Option<String>) {
    let Some(option) = get_option("models.auto_classifier") else { return (None, None) };
    let resolved = resolver.get(option);
    resolver.emit_diagnostics(option, &resolved, true);
    let source = resolved.source();
    let usable = |value: &PyValue| {
        value.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned)
    };
    if managed_decided(&source) {
        if let Some(spec) = usable(&resolved.value) {
            return (Some(spec), None);
        }
        let problem = format!(
            "Ignoring blank {source} auto_classifier model; the Auto approval classifier will review \
             with the main agent model."
        );
        tracing::warn!("{problem}");
        return (None, Some(problem));
    }
    if let Some(blank) = blank_auto_classifier_env_name(env) {
        let shadowed = match resolved.tier_health.get(&USER_RANK) {
            Some(ProviderResult::Found(value)) => resolved
                .provider_status
                .get(&USER_RANK)
                .map(|status| (value.clone(), status.name.clone())),
            _ => None,
        };
        let overridden = match shadowed {
            Some((PyValue::Str(text), name)) if !text.trim().is_empty() => {
                format!(" (overriding {name} {})", py_repr(&text))
            }
            _ => String::new(),
        };
        let problem = format!(
            "Ignoring blank env ({blank}) auto_classifier model{overridden}; the Auto approval \
             classifier will review with the main agent model."
        );
        tracing::warn!("{problem}");
        return (None, Some(problem));
    }
    if let Some(spec) = usable(&resolved.value) {
        return (Some(spec), None);
    }
    if resolved.value.as_str().is_some() && source != "default" {
        let problem = format!(
            "Ignoring blank {source} auto_classifier model; the Auto approval classifier will review \
             with the main agent model."
        );
        tracing::warn!("{problem}");
        return (None, Some(problem));
    }
    if let Some(ProviderResult::Invalid(reason)) = resolved.tier_health.get(&USER_RANK) {
        let problem = format!(
            "{reason}; expected a provider:model string. The Auto approval classifier will review with \
             the main agent model."
        );
        tracing::warn!("{problem}");
        return (None, Some(problem));
    }
    (None, None)
}

/// Python's `ModelConfig.policy_error(spec, canonicalize=True)`: a bare
/// name is matched with its inferred provider; the message quotes `spec`.
pub fn classifier_policy_error(spec: &str, env: &Env, config: &Config) -> Option<String> {
    let error = require_model_allowed(config, spec).err()?;
    let canonical = match spec.split_once(':') {
        Some((p, m)) if !p.is_empty() && !m.is_empty() => None,
        _ => detect_provider(spec, env).map(|provider| format!("{provider}:{spec}")),
    };
    match canonical {
        Some(canonical) if require_model_allowed(config, &canonical).is_ok() => None,
        _ => Some(error),
    }
}

/// Python's `_auto_classifier_spec_problem`: a blocked model, an unknown
/// provider or a missing credential, as a one-line warning.
pub fn auto_classifier_spec_problem(spec: &str, env: &Env, config: &Config) -> Option<String> {
    if let Some(blocked) = classifier_policy_error(spec, env, config) {
        return Some(blocked);
    }
    let parsed = spec.split_once(':').filter(|(p, m)| !p.is_empty() && !m.is_empty());
    let provider = match parsed {
        Some((provider, _)) => Some(provider.to_owned()),
        None => detect_provider(spec, env).map(str::to_owned),
    };
    let Some(provider) = provider else {
        return Some(format!(
            "Auto classifier model {} has no recognizable provider; Auto will deny gated actions until \
             it is fixed. Use provider:model, e.g. anthropic:claude-haiku-4-5.",
            py_repr(spec)
        ));
    };
    let implicit = ["google_anthropic_vertex", "google_vertexai", "ollama"];
    if implicit.contains(&provider.as_str()) {
        return None;
    }
    let var = crate::model::configured_credential_env_var(config, &provider)?;
    if env.resolve(&var).is_some_and(|value| !value.trim().is_empty()) {
        return None;
    }
    Some(format!(
        "Auto classifier model {} has no credentials for provider {}; Auto will deny gated actions until \
         it is fixed. Set {var}.",
        py_repr(spec),
        py_repr(&provider)
    ))
}

/// Python's `_classifier_model_after_policy`: a policy-blocked spec becomes
/// [`INHERIT_CLASSIFIER_MODEL`].
pub fn classifier_model_after_policy(
    spec: Option<String>,
    env: &Env,
    config: &Config,
) -> Option<String> {
    match spec {
        Some(spec)
            if spec != INHERIT_CLASSIFIER_MODEL
                && classifier_policy_error(&spec, env, config).is_some() =>
        {
            Some(INHERIT_CLASSIFIER_MODEL.to_owned())
        }
        other => other,
    }
}

/// Python's launch-time resolution of the classifier model
/// (`_start_server_and_get_agent`): the flag (blank: inherit), otherwise the
/// configuration, otherwise the provider's default. A problem is printed as
/// Python's Rich `Warning: ...` on `stderr`, and a policy-blocked spec
/// falls back to inherit. `None` also means inherit.
pub fn resolve_startup_auto_classifier_model(
    flag: Option<&str>,
    provider: &str,
    resolver: &Resolver<'_>,
    env: &Env,
    config: &Config,
    stderr: &mut dyn Write,
    width: usize,
) -> Option<String> {
    let flag_model = flag.map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned);
    let mut problem = None;
    let mut resolved = if flag_model.is_some() {
        flag_model
    } else if flag.is_some() {
        Some(INHERIT_CLASSIFIER_MODEL.to_owned())
    } else {
        let (spec, found) = resolve_auto_classifier_model_with_problem(resolver, env);
        problem = found;
        if spec.is_none() && problem.is_none() {
            default_auto_classifier_model(provider).map(str::to_owned)
        } else {
            spec
        }
    };
    for warning in resolver.take_warnings() {
        let _ = writeln!(stderr, "{warning}");
    }
    if let Some(spec) = resolved.as_deref().filter(|s| *s != INHERIT_CLASSIFIER_MODEL) {
        problem = auto_classifier_spec_problem(spec, env, config);
    }
    if let Some(problem) = problem {
        crate::config_cmd::console_print(stderr, &format!("Warning: {problem}"), width);
        resolved = classifier_model_after_policy(resolved, env, config);
    }
    resolved
}

/// Python's `resolve_auto_classifier_model_for_provider`, for a session
/// model chosen after launch: the given classifier, otherwise the
/// configured one or the provider's default (inherit when configuration was
/// ignored or the default is blocked).
pub fn resolve_auto_classifier_model_for_provider(
    provider: &str,
    classifier_model: Option<&str>,
    resolver: &Resolver<'_>,
    env: &Env,
    config: &Config,
) -> Option<String> {
    if let Some(model) = classifier_model {
        return Some(model.to_owned());
    }
    let (configured, problem) = resolve_auto_classifier_model_with_problem(resolver, env);
    if problem.is_some() {
        return Some(INHERIT_CLASSIFIER_MODEL.to_owned());
    }
    let selected =
        configured.or_else(|| default_auto_classifier_model(provider).map(str::to_owned))?;
    if classifier_policy_error(&selected, env, config).is_some() {
        return Some(INHERIT_CLASSIFIER_MODEL.to_owned());
    }
    Some(selected)
}

/// Python's `model_policy.require_model_allowed` of `create_cli_agent` for
/// the classifier spec (the inherit sentinel and blanks pass).
///
/// # Errors
///
/// Python's `ModelNotAllowedError` message.
pub fn require_classifier_model_allowed(spec: Option<&str>, config: &Config) -> Result<(), String> {
    match spec.map(str::trim) {
        Some(spec) if !spec.is_empty() && spec != INHERIT_CLASSIFIER_MODEL => {
            require_model_allowed(config, spec)
        }
        _ => Ok(()),
    }
}

/// Python's guard of `create_cli_agent`: Auto is local only, and a sandbox
/// turns it off with a logged warning.
pub fn effective_auto_mode(auto_mode_enabled: bool, has_sandbox: bool) -> bool {
    if auto_mode_enabled && has_sandbox {
        tracing::warn!("Classifier-backed Auto is unavailable with a sandbox; using Manual HITL");
        return false;
    }
    auto_mode_enabled
}

/// Python's `resolve_auto_classifier_timeout()`: seconds one review may
/// take.
pub fn auto_classifier_timeout(resolver: &Resolver<'_>) -> f64 {
    let (seconds, _) = resolve_auto_classifier_timeout_with_source(resolver);
    let _ = resolver.take_warnings();
    seconds
}

/// Builds a model from a spec.
type Build = Arc<dyn Fn() -> Result<Arc<dyn ChatModel>, String> + Send + Sync>;

/// The classifier model, built at the first review as Python's
/// `classifier_model` spec is, and each review limited to the classifier
/// timeout. A model that cannot be built, or a review that fails or is
/// late, is an error, which [`auto_mode_middleware`] turns into a denial.
pub struct ClassifierModel {
    spec: Option<String>,
    main: Arc<dyn ChatModel>,
    build: Option<Build>,
    built: Mutex<Option<Arc<dyn ChatModel>>>,
    timeout: Duration,
}

impl ClassifierModel {
    /// The classifier for `spec` (`None` or [`INHERIT_CLASSIFIER_MODEL`] is
    /// the main agent model), built with the CLI's model resolution.
    pub fn new(
        spec: Option<&str>,
        main: Arc<dyn ChatModel>,
        env: Env,
        config: Config,
        factory: ModelFactory,
        timeout_seconds: f64,
    ) -> Self {
        let spec = spec
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != INHERIT_CLASSIFIER_MODEL)
            .map(str::to_owned);
        let build = spec.clone().map(|spec| {
            let build: Build = Arc::new(move || {
                let choice = resolve_model(&spec, &env, &config)?;
                factory(&choice)
            });
            build
        });
        Self::with_builder(spec, main, build, timeout_seconds)
    }

    /// A classifier built by `build` (`None`: the main model).
    pub fn with_builder(
        spec: Option<String>,
        main: Arc<dyn ChatModel>,
        build: Option<Build>,
        timeout_seconds: f64,
    ) -> Self {
        let timeout = Duration::try_from_secs_f64(timeout_seconds)
            .unwrap_or(Duration::from_secs_f64(AUTO_CLASSIFIER_TIMEOUT_SECONDS_DEFAULT));
        Self { spec, main, build, built: Mutex::new(None), timeout }
    }

    fn model(&self) -> langchain::Result<Arc<dyn ChatModel>> {
        let Some(build) = &self.build else { return Ok(Arc::clone(&self.main)) };
        let mut built = self.built.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(model) = &*built {
            return Ok(Arc::clone(model));
        }
        let model = build().map_err(|error| {
            langchain::Error::Config(format!(
                "Auto classifier model {} is unavailable: {error}",
                py_repr(self.spec.as_deref().unwrap_or_default())
            ))
        })?;
        *built = Some(Arc::clone(&model));
        Ok(model)
    }
}

#[async_trait]
impl ChatModel for ClassifierModel {
    fn provider(&self) -> &str {
        self.main.provider()
    }

    fn model_name(&self) -> &str {
        self.spec.as_deref().unwrap_or_else(|| self.main.model_name())
    }

    fn profile(&self) -> Option<ModelProfile> {
        self.main.profile()
    }

    fn supports_native_structured_output(&self) -> bool {
        self.model().is_ok_and(|model| model.supports_native_structured_output())
    }

    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        self.model().ok()?.llm_string(call, settings)
    }

    async fn generate(&self, request: &ChatRequest) -> langchain::Result<AiMessage> {
        let model = self.model()?;
        // Python's `aretry_model_call` inside the batch deadline, its sleeps
        // bounded by `_CLASSIFIER_RETRY_DELAY_FRACTION` of it.
        // Python's `invoke`: a context overflow with classifier history is
        // retried once with the policy and the current evidence only, and
        // later attempts keep the shortened conversation.
        let reduced: Mutex<Option<ChatRequest>> = Mutex::new(None);
        let invoke = || async {
            let current = reduced
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
                .unwrap_or_else(|| request.clone());
            match model.generate(&current).await {
                Err(error)
                    if current.messages.len() > 2 && is_classifier_context_overflow(&error) =>
                {
                    let mut shortened = current.clone();
                    let (first, last) = (current.messages.first(), current.messages.last());
                    shortened.messages = first.into_iter().chain(last).cloned().collect();
                    *reduced.lock().unwrap_or_else(PoisonError::into_inner) =
                        Some(shortened.clone());
                    model.generate(&shortened).await
                }
                other => other,
            }
        };
        let retried = crate::model_retry::aretry_model_call(
            model.as_ref(),
            invoke,
            Some(self.timeout.as_secs_f64() * CLASSIFIER_RETRY_DELAY_FRACTION),
        );
        match tokio::time::timeout(self.timeout, retried).await {
            Ok(reply) => reply,
            Err(_) => Err(langchain::Error::InvalidInput(format!(
                "Auto classifier did not answer within {}s",
                crate::configuration::float_repr(self.timeout.as_secs_f64())
            ))),
        }
    }
}

/// Python's `_is_classifier_context_overflow`: context limits, without
/// retrying unrelated provider failures.
pub fn is_classifier_context_overflow(error: &langchain::Error) -> bool {
    const MARKERS: [&str; 9] = [
        "context_length_exceeded",
        "contextwindowexceedederror",
        "maximum context length",
        "exceeds the context window",
        "exceeds the available context size",
        "context window exceeded",
        "context limit exceeded",
        "input tokens exceed the configured limit",
        "prompt is too long",
    ];
    if error.is_context_overflow() {
        return true;
    }
    let langchain::Error::Provider { status: Some(400 | 413 | 422), .. } = error else {
        return false;
    };
    let text = error.to_string().to_lowercase();
    MARKERS.iter().any(|marker| text.contains(marker))
}

/// Python's `_CLASSIFIER_RETRY_DELAY_FRACTION`.
const CLASSIFIER_RETRY_DELAY_FRACTION: f64 = 0.25;

/// Classifier review of the gated tools (Python's `interrupt_on` keys, such
/// as `execute`, `write_file`, `edit_file`, `task`), failing closed: in
/// Auto mode `create_cli_agent` adds this instead of approvals for them.
///
/// # Errors
///
/// When no tool is gated.
pub fn auto_mode_middleware<I, S>(
    classifier: Arc<dyn ChatModel>,
    gated_tools: I,
) -> Result<AutoMode, String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    AutoMode::new(classifier, gated_tools)
        .map(|auto| auto.on_failure(AutoModeFailure::Block))
        .map_err(|e| e.to_string())
}
