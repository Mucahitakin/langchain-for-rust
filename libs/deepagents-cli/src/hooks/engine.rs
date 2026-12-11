//! The compiled snapshot, the engine, the presenter and the transcript
//! paths, Python's `hooks.snapshot`, `hooks.engine`, `hooks.presenter`,
//! `hooks.transcript` (paths) and `hooks.runtime`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use regex::Regex;
use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

use super::config::{
    HooksSource, LegacyAdapter, LoadedHooksConfig, hex, load_hooks_config, resolve_path,
};
use super::models::{DomainEvent, HookDecision, HookDiagnostic, HookEvent, HookInvocation};
use super::reducer::{MatcherField, event_spec, reduce_hook_results};
use super::runner::{
    HandlerResult, Launch, MAX_HOOK_OUTPUT_BYTES, handler_environ, run_command_handler,
};
use super::tools::to_wire_call;
use super::wire::serialize_hook_input;

/// A compiled matcher.
#[derive(Debug, Clone)]
pub enum Matcher {
    /// An exact set of names.
    Exact(Vec<String>),
    /// A regular expression searched in the target.
    Pattern(fancy_regex::Regex),
}

/// One runnable handler, Python's `HookHandler`.
#[derive(Debug, Clone)]
pub struct HookHandler {
    /// `Event:group:index`.
    pub id: String,
    /// Event.
    pub event: HookEvent,
    /// Shell command with plugin variables resolved.
    pub command: String,
    /// Timeout.
    pub timeout: Option<f64>,
    /// Status message.
    pub status_message: Option<String>,
    /// Matcher, `None` for all.
    pub matcher: Option<Matcher>,
    /// Matcher text.
    pub matcher_text: Option<String>,
    /// Direct argv.
    pub argv: Option<Vec<String>>,
    /// `onError: deny`.
    pub on_error_deny: bool,
    /// Source.
    pub source: HooksSource,
    /// Legacy adapter.
    pub legacy: Option<LegacyAdapter>,
}

/// The immutable handlers of a session, Python's `HooksSnapshot`.
#[derive(Debug, Clone, Default)]
pub struct HooksSnapshot {
    /// Handlers per event.
    pub handlers: Vec<(HookEvent, Vec<HookHandler>)>,
    /// Snapshot id.
    pub snapshot_id: String,
    /// Load and compile diagnostics.
    pub diagnostics: Vec<HookDiagnostic>,
}

fn compile_matcher(value: Option<&str>) -> Result<Option<Matcher>, String> {
    let Some(value) = value.filter(|v| !v.is_empty() && *v != "*") else { return Ok(None) };
    let exact = Regex::new(r"^[\w\s,\-|]+$").map_err(|e| e.to_string())?;
    if exact.is_match(value) {
        let mut names: Vec<String> = Vec::new();
        for part in value.split(['|', ',']) {
            let part = part.trim();
            if !part.is_empty() && !names.iter().any(|n| n == part) {
                names.push(part.to_owned());
            }
        }
        return Ok(Some(Matcher::Exact(names)));
    }
    fancy_regex::Regex::new(value)
        .map(|r| Some(Matcher::Pattern(r)))
        .map_err(|e| format!("Invalid hook matcher {}: {e}", crate::paths::py_repr(value)))
}

impl HooksSnapshot {
    /// Python's `HooksSnapshot.from_config`.
    pub fn from_config(loaded: &LoadedHooksConfig) -> Self {
        let mut diagnostics = loaded.diagnostics.clone();
        let mut handlers = Vec::new();
        for (event, groups) in &loaded.groups {
            let matcher_field = event_spec(*event).matcher_field;
            let mut expanded = Vec::new();
            for (group_index, (source, group)) in groups.iter().enumerate() {
                let name = event.as_str();
                if matcher_field.is_none()
                    && !matches!(group.matcher.as_deref(), None | Some("" | "*"))
                {
                    let message = format!(
                        "Rejected hook group {name}:{group_index}: {name} does not support matchers"
                    );
                    tracing::warn!("{message}");
                    diagnostics.push(
                        HookDiagnostic::warning("unsupported_matcher", message).field("matcher"),
                    );
                    continue;
                }
                let matcher = match compile_matcher(group.matcher.as_deref()) {
                    Ok(m) => m,
                    Err(error) => {
                        let message = format!("Rejected hook group {name}:{group_index}: {error}");
                        tracing::warn!("{message}");
                        diagnostics.push(
                            HookDiagnostic::warning("invalid_matcher", message).field("matcher"),
                        );
                        continue;
                    }
                };
                for (handler_index, spec) in group.hooks.iter().enumerate() {
                    expanded.push(HookHandler {
                        id: format!("{name}:{group_index}:{handler_index}"),
                        event: *event,
                        command: source.resolve_variables(&spec.command, true),
                        timeout: spec.timeout,
                        status_message: spec.status_message.clone(),
                        matcher: matcher.clone(),
                        matcher_text: group.matcher.clone(),
                        argv: spec.argv.as_ref().map(|argv| {
                            argv.iter().map(|p| source.resolve_variables(p, false)).collect()
                        }),
                        on_error_deny: spec.on_error_deny,
                        source: source.clone(),
                        legacy: spec.legacy.clone(),
                    });
                }
            }
            handlers.push((*event, expanded));
        }
        Self { handlers, snapshot_id: loaded.snapshot_id.clone(), diagnostics }
    }

    /// The handlers of the invocation's event whose matcher matches,
    /// Python's `HooksSnapshot.match`.
    pub fn match_handlers(&self, invocation: &HookInvocation) -> Vec<&HookHandler> {
        let event = invocation.event.event();
        let field = event_spec(event).matcher_field;
        let target = match_target(&invocation.event, field);
        self.handlers
            .iter()
            .filter(|(e, _)| *e == event)
            .flat_map(|(_, handlers)| handlers)
            .filter(|handler| match (field, &handler.matcher) {
                (None, _) | (_, None) => true,
                (Some(_), Some(matcher)) => match &target {
                    None => false,
                    Some(target) => match matcher {
                        Matcher::Exact(names) => names.iter().any(|n| n == target),
                        Matcher::Pattern(pattern) => pattern.is_match(target).unwrap_or(false),
                    },
                },
            })
            .collect()
    }

    /// Events with at least one handler, Python's `configured_events`.
    pub fn configured_events(&self) -> Vec<HookEvent> {
        self.handlers.iter().filter(|(_, h)| !h.is_empty()).map(|(e, _)| *e).collect()
    }

    /// Whether `event` has handlers.
    pub fn has_handlers(&self, event: HookEvent) -> bool {
        self.configured_events().contains(&event)
    }
}

fn match_target(event: &DomainEvent, field: Option<MatcherField>) -> Option<String> {
    match (field?, event) {
        (
            MatcherField::ToolName,
            DomainEvent::PermissionRequest { call }
            | DomainEvent::PreToolUse { call }
            | DomainEvent::PostToolUse { call, .. }
            | DomainEvent::PostToolUseFailure { call, .. },
        ) => Some(to_wire_call(call).0),
        (MatcherField::NotificationType, DomainEvent::Notification { kind, .. }) => {
            Some(kind.wire().to_owned())
        }
        (MatcherField::Cause, DomainEvent::SessionStart { cause, .. }) => {
            Some(cause.as_str().to_owned())
        }
        (MatcherField::Cause, DomainEvent::SessionEnd { cause }) => Some(cause.as_str().to_owned()),
        (MatcherField::Trigger, DomainEvent::PreCompact { trigger, .. }) => {
            Some(trigger.as_str().to_owned())
        }
        (
            MatcherField::AgentName,
            DomainEvent::SubagentStart { agent } | DomainEvent::SubagentStop { agent, .. },
        ) => Some(agent.name.clone()),
        _ => None,
    }
}

/// One progress update, Python's `HookProgress`.
#[derive(Debug, Clone, PartialEq)]
pub struct HookProgress {
    /// Operation id.
    pub operation_id: String,
    /// Handler id.
    pub handler_id: String,
    /// Event.
    pub event: HookEvent,
    /// Whether it started (`true`) or finished.
    pub active: bool,
    /// The handler's `statusMessage`, stripped.
    pub message: String,
}

/// Notice severity, Python's `HookNoticeSeverity`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoticeSeverity {
    /// `information`.
    Information,
    /// `warning`.
    Warning,
    /// `error`.
    Error,
}

/// A notice sink.
pub type NoticeSink = Arc<dyn Fn(&str, NoticeSeverity) + Send + Sync>;
/// A status sink: the text to show, empty to clear.
pub type StatusSink = Arc<dyn Fn(&str) + Send + Sync>;
/// A terminal-sequence sink.
pub type TerminalSink = Arc<dyn Fn(&str) + Send + Sync>;

/// User-facing hook output, Python's `HookPresenter`.
#[derive(Clone, Default)]
pub struct HookPresenter {
    inner: Arc<Mutex<PresenterState>>,
}

#[derive(Default)]
struct PresenterState {
    notice: Option<NoticeSink>,
    status: Option<StatusSink>,
    terminal: Option<TerminalSink>,
    active: Vec<(String, String)>,
    ellipsis: Option<&'static str>,
}

impl std::fmt::Debug for HookPresenter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HookPresenter").finish_non_exhaustive()
    }
}

impl HookPresenter {
    /// Rebinds the sinks, Python's `attach`.
    pub fn attach(&self, notice: Option<NoticeSink>, status: Option<StatusSink>) {
        if let Ok(mut state) = self.inner.lock() {
            state.notice = notice;
            state.status = status;
        }
    }

    /// Where terminal sequences go; stdout when unset.
    pub fn set_terminal(&self, sink: Option<TerminalSink>) {
        if let Ok(mut state) = self.inner.lock() {
            state.terminal = sink;
        }
    }

    /// The ellipsis glyph of the status text (`…` by default).
    pub fn set_ellipsis(&self, ellipsis: &'static str) {
        if let Ok(mut state) = self.inner.lock() {
            state.ellipsis = Some(ellipsis);
        }
    }

    fn notify(&self, message: &str, severity: NoticeSeverity) -> bool {
        let sink = self.inner.lock().ok().and_then(|s| s.notice.clone());
        match sink {
            Some(sink) => {
                sink(message, severity);
                true
            }
            None => {
                tracing::warn!("Hook notice (no sink attached): {message}");
                false
            }
        }
    }

    /// Python's `present_decision`.
    pub fn present_decision(&self, decision: &HookDecision) {
        self.present_diagnostics(&decision.diagnostics);
        for notice in &decision.user_notices {
            self.notify(notice, NoticeSeverity::Information);
        }
        let terminal = self.inner.lock().ok().and_then(|s| s.terminal.clone());
        for sequence in &decision.terminal_sequences {
            match &terminal {
                Some(sink) => sink(sequence),
                None => {
                    use std::io::Write;
                    let mut out = std::io::stdout();
                    let _ = out.write_all(sequence.as_bytes());
                    let _ = out.flush();
                }
            }
        }
    }

    /// Python's `present_diagnostics`.
    pub fn present_diagnostics(&self, diagnostics: &[HookDiagnostic]) {
        let mut delivered: Vec<&HookDiagnostic> = Vec::new();
        for diagnostic in diagnostics {
            match diagnostic.severity.as_str() {
                "error" => {
                    tracing::error!("Hook diagnostic {}: {}", diagnostic.code, diagnostic.message)
                }
                "warning" => {
                    tracing::warn!("Hook diagnostic {}: {}", diagnostic.code, diagnostic.message)
                }
                _ => tracing::debug!("Hook diagnostic {}: {}", diagnostic.code, diagnostic.message),
            }
            if diagnostic.severity == "debug" || delivered.contains(&diagnostic) {
                continue;
            }
            let (word, severity) = if diagnostic.severity == "error" {
                ("error", NoticeSeverity::Error)
            } else {
                ("warning", NoticeSeverity::Warning)
            };
            if self.notify(&format!("Hook {word}: {}", diagnostic.message), severity) {
                delivered.push(diagnostic);
            }
        }
    }

    /// Python's `update_progress`.
    pub fn update_progress(&self, progress: &HookProgress) {
        let Ok(mut state) = self.inner.lock() else { return };
        if progress.active {
            let text = if progress.message.is_empty() {
                format!(
                    "Running {} hook{}",
                    progress.event.as_str(),
                    state.ellipsis.unwrap_or("\u{2026}")
                )
            } else {
                progress.message.clone()
            };
            state.active.retain(|(id, _)| *id != progress.operation_id);
            state.active.push((progress.operation_id.clone(), text));
        } else {
            state.active.retain(|(id, _)| *id != progress.operation_id);
        }
        let message = state.active.last().map(|(_, t)| t.clone()).unwrap_or_default();
        let sink = state.status.clone();
        drop(state);
        if let Some(sink) = sink {
            sink(&message);
        }
    }

    /// Python's `present_permission`.
    pub fn present_permission(
        &self,
        tool_name: Option<&str>,
        behavior: &str,
        reason: Option<&str>,
    ) {
        let target = tool_name.filter(|t| !t.is_empty()).unwrap_or("tool request");
        if behavior == "allow" {
            self.notify(
                &format!("PermissionRequest hook allowed {target}."),
                NoticeSeverity::Information,
            );
        } else if behavior == "deny" {
            let suffix = reason
                .filter(|r| !r.is_empty())
                .map_or_else(|| ".".to_owned(), |r| format!(": {r}"));
            self.notify(
                &format!("PermissionRequest hook denied {target}{suffix}"),
                NoticeSeverity::Warning,
            );
        }
    }
}

/// Python's `transcript._safe_component`.
pub fn safe_component(identifier: &str) -> String {
    let readable: String =
        identifier.nfkd().filter(char::is_ascii).collect::<String>().to_lowercase();
    let mut prefix = String::new();
    let mut dash = false;
    for c in readable.chars() {
        if c.is_ascii_lowercase() || c.is_ascii_digit() {
            prefix.push(c);
            dash = false;
        } else if !dash {
            prefix.push('-');
            dash = true;
        }
    }
    let prefix: String = prefix.trim_matches('-').chars().take(32).collect();
    let digest = hex(&Sha256::digest(identifier.as_bytes()));
    format!("{}--{digest}", if prefix.is_empty() { "id" } else { &prefix })
}

/// Transcript files handed to handlers, Python's `TranscriptStore` paths.
///
/// The records Python writes into them are not ported: the files exist
/// (created empty) so `transcript_path` always names a readable file.
#[derive(Debug, Clone)]
pub struct TranscriptStore {
    /// `~/.deepagents/transcripts`.
    pub root: PathBuf,
}

impl TranscriptStore {
    /// A store rooted at `root`.
    pub fn new(root: &Path) -> Self {
        Self { root: resolve_path(root) }
    }

    /// `{root}/{thread}.jsonl`.
    pub fn thread_path(&self, thread_id: &str) -> PathBuf {
        self.root.join(format!("{}.jsonl", safe_component(thread_id)))
    }

    /// `{root}/{thread}/agents/{agent}.jsonl`.
    pub fn agent_path(&self, thread_id: &str, agent_id: &str) -> PathBuf {
        self.root
            .join(safe_component(thread_id))
            .join("agents")
            .join(format!("{}.jsonl", safe_component(agent_id)))
    }

    /// Makes sure the file exists and returns its path.
    pub fn materialize(&self, thread_id: &str, agent_id: Option<&str>) -> PathBuf {
        let path = match agent_id {
            Some(agent) => self.agent_path(thread_id, agent),
            None => self.thread_path(thread_id),
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if !path.is_file() {
            let _ = std::fs::write(&path, b"");
        }
        path
    }
}

/// The loaded hooks of a session, Python's `HooksRuntime` with its
/// `HookEngine`.
#[derive(Debug, Clone)]
pub struct HooksRuntime {
    /// Snapshot.
    pub snapshot: Arc<HooksSnapshot>,
    /// Transcripts.
    pub transcripts: TranscriptStore,
    /// The user's working directory.
    pub cwd: PathBuf,
    /// Whether the workspace was trusted at load.
    pub workspace_trusted: bool,
    /// Whether project hooks were loaded.
    pub project_hooks_loaded: bool,
    /// Fingerprint of the loaded project file.
    pub project_hooks_fingerprint: Option<String>,
    /// Presenter.
    pub presenter: HookPresenter,
    /// Overrides every event's default timeout.
    pub default_timeout: Option<f64>,
    /// Output cap per stream.
    pub max_output_bytes: usize,
}

/// `cwd` resolved, and its project root (or `cwd`), Python's
/// `ProjectContext.from_user_cwd` + `project_root_for`.
pub fn project_root_for(cwd: &Path) -> (PathBuf, PathBuf) {
    let user_cwd = resolve_path(cwd);
    let root = crate::paths::find_project_root(&user_cwd).unwrap_or_else(|| user_cwd.clone());
    (user_cwd, root)
}

impl HooksRuntime {
    /// Python's `HooksRuntime.create` (without plugin discovery: pass
    /// plugin documents in `documents`).
    pub fn create(
        cwd: &Path,
        workspace_trusted: bool,
        profile_root: &Path,
        presenter: HookPresenter,
        documents: &[(HooksSource, serde_json::Value)],
        document_diagnostics: &[HookDiagnostic],
    ) -> Self {
        let (user_cwd, project_root) = project_root_for(cwd);
        let loaded = load_hooks_config(
            &project_root,
            workspace_trusted,
            profile_root,
            documents,
            document_diagnostics,
        );
        let snapshot = HooksSnapshot::from_config(&loaded);
        Self {
            snapshot: Arc::new(snapshot),
            transcripts: TranscriptStore::new(&profile_root.join("transcripts")),
            cwd: user_cwd,
            workspace_trusted,
            project_hooks_loaded: loaded.project_source_loaded,
            project_hooks_fingerprint: loaded.project_source_fingerprint,
            presenter,
            default_timeout: None,
            max_output_bytes: MAX_HOOK_OUTPUT_BYTES,
        }
    }

    /// Python's `HooksRuntime.invoke`: transcripts, matching handlers run
    /// concurrently, one reduced decision (not presented).
    ///
    /// # Errors
    ///
    /// When project hooks were loaded without workspace trust.
    pub async fn invoke(&self, invocation: &HookInvocation) -> Result<HookDecision, String> {
        if self.project_hooks_loaded && !self.workspace_trusted {
            return Err("Project hooks cannot execute before workspace trust is granted".into());
        }
        let context = &invocation.context;
        let transcript = self.transcripts.materialize(&context.thread_id, None);
        let agent_id = match &invocation.event {
            DomainEvent::SubagentStart { agent } | DomainEvent::SubagentStop { agent, .. } => {
                Some(agent.id.clone())
            }
            _ => context.agent.as_ref().map(|a| a.id.clone()),
        };
        let agent_path =
            agent_id.map(|id| self.transcripts.materialize(&context.thread_id, Some(&id)));
        Ok(self.run(invocation, &transcript, agent_path.as_deref()).await)
    }

    /// Python's `HookEngine.run`.
    pub async fn run(
        &self,
        invocation: &HookInvocation,
        transcript_path: &Path,
        agent_transcript_path: Option<&Path>,
    ) -> HookDecision {
        let handlers = self.snapshot.match_handlers(invocation);
        let payload = match serialize_hook_input(invocation, transcript_path, agent_transcript_path)
        {
            Ok(payload) => payload,
            Err(e) => {
                let diagnostic = HookDiagnostic::warning(
                    "projection_failed",
                    format!("Could not project hook invocation: {e}"),
                );
                return match handlers.iter().find(|h| h.on_error_deny) {
                    Some(handler) => {
                        let result = HandlerResult {
                            handler_id: handler.id.clone(),
                            diagnostics: vec![diagnostic],
                            deny_on_error: true,
                            ..HandlerResult::default()
                        };
                        reduce_hook_results(invocation, &[result], Vec::new())
                    }
                    None => reduce_hook_results(invocation, &[], vec![diagnostic]),
                };
            }
        };
        let event = invocation.event.event();
        let default_timeout =
            self.default_timeout.unwrap_or(event_spec(event).default_timeout_seconds);
        let operation = format!("{:x}", std::ptr::from_ref(invocation) as usize);
        let runs = handlers.iter().map(|handler| {
            let payload = &payload;
            let operation = &operation;
            async move {
                let message = handler.status_message.as_deref().unwrap_or("").trim().to_owned();
                let env = handler_environ(&handler.source);
                let progress = |active| HookProgress {
                    operation_id: format!("{operation}:{}", handler.id),
                    handler_id: handler.id.clone(),
                    event: handler.event,
                    active,
                    message: message.clone(),
                };
                self.presenter.update_progress(&progress(true));
                let launch = Launch {
                    id: &handler.id,
                    command: &handler.command,
                    argv: handler.argv.as_deref(),
                    timeout: handler.timeout,
                    legacy: handler.legacy.as_ref(),
                };
                let mut result = run_command_handler(
                    &launch,
                    payload,
                    &invocation.context.cwd,
                    default_timeout,
                    self.max_output_bytes,
                    &env,
                )
                .await;
                result.deny_on_error = handler.on_error_deny;
                self.presenter.update_progress(&progress(false));
                result
            }
        });
        let results = futures::future::join_all(runs).await;
        reduce_hook_results(invocation, &results, Vec::new())
    }

    /// Events with handlers.
    pub fn configured_events(&self) -> Vec<HookEvent> {
        self.snapshot.configured_events()
    }

    /// Python's `configured_server_events`: the server-owned events with
    /// handlers, by name, sorted.
    pub fn configured_server_events(&self) -> Vec<String> {
        let mut events: Vec<String> = self
            .configured_events()
            .into_iter()
            .filter(|event| event.server_owned())
            .map(|event| event.as_str().to_owned())
            .collect();
        events.sort();
        events.dedup();
        events
    }
}

/// Counts per key, for tests and callers that need Python's `Counter`.
pub fn count_ids<'a>(ids: impl Iterator<Item = &'a str>) -> BTreeMap<&'a str, usize> {
    let mut counts = BTreeMap::new();
    for id in ids {
        *counts.entry(id).or_insert(0) += 1;
    }
    counts
}
