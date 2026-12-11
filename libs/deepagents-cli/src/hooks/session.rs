//! Client-owned lifecycle events of a session, Python's
//! `deepagents_code.hooks.manager.HooksManager` and
//! `hooks.client_lifecycle.ClientHookService`.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use super::engine::{HookPresenter, HooksRuntime};
use super::models::{
    ApprovalMode, CompactTrigger, DomainEvent, HookContext, HookDecision, HookEvent,
    HookInvocation, NotificationKind, PermissionEffect, SessionEndCause, SessionStartCause,
    ToolCallData,
};
use super::trust::WorkspaceTrust;

/// Who is running, Python's `HookSessionIdentity`: shared with the
/// middleware, updated by the caller as the session goes on.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct HookSessionIdentity {
    /// Thread id.
    pub thread_id: String,
    /// Approval mode.
    pub approval_mode: ApprovalMode,
    /// Current prompt id.
    pub prompt_id: Option<String>,
}

/// A shared, updatable identity.
pub type SharedIdentity = Arc<Mutex<HookSessionIdentity>>;

/// A lifecycle result that may halt the caller, Python's `HookOutcome`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookOutcome {
    /// Whether to go on.
    pub ok: bool,
    /// Why not.
    pub stop_reason: Option<String>,
}

impl Default for HookOutcome {
    fn default() -> Self {
        Self { ok: true, stop_reason: None }
    }
}

/// `UserPromptSubmit` result, Python's `PromptOutcome`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptOutcome {
    /// Whether to go on.
    pub ok: bool,
    /// Why not.
    pub stop_reason: Option<String>,
    /// Context to add before the prompt as a system message (joined with
    /// a blank line).
    pub context: Vec<String>,
    /// Whether to drop the prompt itself.
    pub suppress_original_prompt: bool,
}

impl Default for PromptOutcome {
    fn default() -> Self {
        Self { ok: true, stop_reason: None, context: Vec::new(), suppress_original_prompt: false }
    }
}

/// A notification hook stopped processing, Python's `ClientHookStopError`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientHookStop(pub String);

impl std::fmt::Display for ClientHookStop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// The hooks of a session, Python's `HooksManager`.
#[derive(Debug, Clone)]
pub struct HooksManager {
    /// Swapped in place by [`reload`](Self::reload), so every clone sees it.
    runtime: Arc<std::sync::RwLock<Option<Arc<HooksRuntime>>>>,
    /// The trust and profile root the runtime loaded with, kept for reload.
    origin: Option<(WorkspaceTrust, std::path::PathBuf)>,
    identity: SharedIdentity,
    presenter: HookPresenter,
    pending_context: Arc<Mutex<HashMap<String, Vec<String>>>>,
}

impl HooksManager {
    /// A manager that runs nothing, Python's `HooksManager.inert`.
    pub fn inert() -> Self {
        Self {
            runtime: Arc::default(),
            origin: None,
            identity: SharedIdentity::default(),
            presenter: HookPresenter::default(),
            pending_context: Arc::default(),
        }
    }

    /// [`create`](Self::create) with the hooks of the enabled plugins,
    /// Python's `HooksManager.create` with `discover_plugin_hook_sources`.
    pub fn create_with_plugins(
        cwd: &Path,
        paths: &crate::paths::Paths,
        env: &crate::env::Env,
        identity: SharedIdentity,
        trust: &WorkspaceTrust,
    ) -> Self {
        let (documents, diagnostics) = plugin_hook_sources(cwd, paths, env);
        let mut manager =
            Self::create_from(cwd, &paths.root, identity, trust, &documents, &diagnostics);
        manager.origin = Some((trust.clone(), paths.root.clone()));
        manager
    }

    /// Python's `HooksManager.reload`: rebuilds the runtime for `cwd` with
    /// the launch trust, reusing `plugins` when discovered already. The
    /// presenter survives; pending `SessionStart` context is dropped.
    pub fn reload(
        &self,
        cwd: &Path,
        paths: &crate::paths::Paths,
        env: &crate::env::Env,
        plugins: Option<&crate::skills::plugins::PluginDiscoveryResult>,
    ) {
        let Some((trust, profile_root)) = &self.origin else { return };
        let (documents, diagnostics) = match plugins {
            Some(result) => plugin_hook_sources_from(cwd, result),
            None => plugin_hook_sources(cwd, paths, env),
        };
        let runtime =
            Self::load_runtime(cwd, profile_root, trust, &documents, &diagnostics, &self.presenter);
        runtime.presenter.present_diagnostics(&runtime.snapshot.diagnostics);
        if let Ok(mut slot) = self.runtime.write() {
            *slot = Some(Arc::new(runtime));
        }
        if let Ok(mut pending) = self.pending_context.lock() {
            pending.clear();
        }
    }

    fn current(&self) -> Option<Arc<HooksRuntime>> {
        self.runtime.read().ok().and_then(|r| r.clone())
    }

    /// Loads the hooks for `cwd` without plugin hooks; see
    /// [`create_with_plugins`](Self::create_with_plugins).
    pub fn create(
        cwd: &Path,
        profile_root: &Path,
        identity: SharedIdentity,
        trust: &WorkspaceTrust,
    ) -> Self {
        Self::create_from(cwd, profile_root, identity, trust, &[], &[])
    }

    /// Loads the hooks for `cwd`, Python's `HooksManager.create` +
    /// `_load_runtime`: project hooks only when `trust` allows them, and
    /// reloaded without them when the file changed since it was trusted.
    /// Load diagnostics are presented right away.
    fn create_from(
        cwd: &Path,
        profile_root: &Path,
        identity: SharedIdentity,
        trust: &WorkspaceTrust,
        documents: &[(crate::hooks::config::HooksSource, serde_json::Value)],
        diagnostics: &[crate::hooks::models::HookDiagnostic],
    ) -> Self {
        let presenter = HookPresenter::default();
        let runtime =
            Self::load_runtime(cwd, profile_root, trust, documents, diagnostics, &presenter);
        Self::from_runtime(runtime, identity)
    }

    fn load_runtime(
        cwd: &Path,
        profile_root: &Path,
        trust: &WorkspaceTrust,
        documents: &[(crate::hooks::config::HooksSource, serde_json::Value)],
        diagnostics: &[crate::hooks::models::HookDiagnostic],
        presenter: &HookPresenter,
    ) -> HooksRuntime {
        let mut runtime = HooksRuntime::create(
            cwd,
            trust.allows(cwd, None),
            profile_root,
            presenter.clone(),
            documents,
            diagnostics,
        );
        if runtime.project_hooks_loaded
            && (runtime.project_hooks_fingerprint.is_none()
                || !trust.allows(cwd, runtime.project_hooks_fingerprint.as_deref()))
        {
            tracing::warn!("Project hooks changed while loading; reloading without project hooks");
            runtime = HooksRuntime::create(
                cwd,
                false,
                profile_root,
                presenter.clone(),
                documents,
                diagnostics,
            );
        }
        runtime
    }

    /// A manager around a loaded runtime; presents its load diagnostics.
    pub fn from_runtime(runtime: HooksRuntime, identity: SharedIdentity) -> Self {
        let presenter = runtime.presenter.clone();
        presenter.present_diagnostics(&runtime.snapshot.diagnostics);
        Self {
            runtime: Arc::new(std::sync::RwLock::new(Some(Arc::new(runtime)))),
            origin: None,
            identity,
            presenter,
            pending_context: Arc::default(),
        }
    }

    /// The presenter, to attach output sinks (Python's `attach_output`).
    pub fn presenter(&self) -> &HookPresenter {
        &self.presenter
    }

    /// The runtime, for [`HooksMiddleware`](super::HooksMiddleware).
    pub fn runtime(&self) -> Option<Arc<HooksRuntime>> {
        self.current()
    }

    /// Python's `apply_graph_context`: the session's snapshot identity,
    /// server event gates and prompt id on a run context.
    pub fn apply_graph_context(&self, context: &mut crate::approvals::mode::CliContext) {
        let prompt_id = self.identity.lock().ok().and_then(|i| i.prompt_id.clone());
        super::context::apply_hooks_context(context, self.current().as_deref(), prompt_id);
    }

    /// The shared identity.
    pub fn identity(&self) -> SharedIdentity {
        Arc::clone(&self.identity)
    }

    /// Python's `has_handlers`.
    pub fn has_handlers(&self, event: HookEvent) -> bool {
        self.current().is_some_and(|r| r.snapshot.has_handlers(event))
    }

    fn context(&self, thread_id: Option<&str>) -> Result<(HookContext, Arc<HooksRuntime>), String> {
        let identity = self.identity.lock().map(|i| i.clone()).unwrap_or_default();
        let runtime = self.current().ok_or("no hooks runtime")?;
        let mut context =
            HookContext::new(thread_id.unwrap_or(&identity.thread_id), runtime.cwd.clone());
        context.approval_mode = identity.approval_mode;
        context.prompt_id = identity.prompt_id;
        Ok((context, runtime))
    }

    /// Runs and presents one client event, Python's
    /// `ClientHookService._invoke`.
    async fn invoke(
        &self,
        thread_id: Option<&str>,
        event: DomainEvent,
    ) -> Result<HookDecision, String> {
        let (context, runtime) = self.context(thread_id)?;
        let decision = runtime.invoke(&HookInvocation { context, event }).await?;
        self.presenter.present_decision(&decision);
        Ok(decision)
    }

    /// Python's `on_session_start`: context is kept for
    /// [`take_pending_context`](Self::take_pending_context).
    pub async fn on_session_start(
        &self,
        cause: SessionStartCause,
        model: Option<&str>,
    ) -> HookOutcome {
        if !self.has_handlers(HookEvent::SessionStart) {
            return HookOutcome::default();
        }
        let event = DomainEvent::SessionStart { cause, model: model.map(str::to_owned) };
        let decision = match self.invoke(None, event).await {
            Ok(d) => d,
            Err(e) => {
                tracing::warn!("SessionStart hook invocation failed: {e}");
                return HookOutcome::default();
            }
        };
        if !decision.context.is_empty() {
            let thread = self.identity.lock().map(|i| i.thread_id.clone()).unwrap_or_default();
            if let Ok(mut pending) = self.pending_context.lock() {
                pending.entry(thread).or_default().extend(decision.context.iter().cloned());
            }
        }
        if decision.continue_processing {
            return HookOutcome::default();
        }
        HookOutcome {
            ok: false,
            stop_reason: Some(
                decision
                    .stop_reason
                    .unwrap_or_else(|| "Session start was stopped by a hook.".into()),
            ),
        }
    }

    /// Python's `on_session_end`.
    pub async fn on_session_end(&self, cause: SessionEndCause, thread_id: Option<&str>) {
        let thread = thread_id.map(str::to_owned).unwrap_or_else(|| {
            self.identity.lock().map(|i| i.thread_id.clone()).unwrap_or_default()
        });
        if self.has_handlers(HookEvent::SessionEnd)
            && let Err(e) = self.invoke(Some(&thread), DomainEvent::SessionEnd { cause }).await
        {
            tracing::warn!("SessionEnd hook invocation failed: {e}");
        }
        if let Ok(mut pending) = self.pending_context.lock() {
            pending.remove(&thread);
        }
    }

    /// Python's `on_user_prompt`.
    pub async fn on_user_prompt(&self, prompt: &str) -> PromptOutcome {
        if !self.has_handlers(HookEvent::UserPromptSubmit) {
            return PromptOutcome::default();
        }
        let decision = match self
            .invoke(None, DomainEvent::UserPromptSubmit { prompt: prompt.to_owned() })
            .await
        {
            Ok(d) => d,
            Err(e) => {
                tracing::warn!("UserPromptSubmit hook invocation failed: {e}");
                return PromptOutcome::default();
            }
        };
        if !decision.continue_processing {
            return PromptOutcome {
                ok: false,
                stop_reason: Some(
                    decision
                        .stop_reason
                        .unwrap_or_else(|| "User prompt submission stopped by hook".into()),
                ),
                ..PromptOutcome::default()
            };
        }
        PromptOutcome {
            context: decision.context,
            suppress_original_prompt: decision.suppress_original_prompt,
            ..PromptOutcome::default()
        }
    }

    /// Python's `on_pre_compact`.
    pub async fn on_pre_compact(
        &self,
        trigger: CompactTrigger,
        custom_instructions: &str,
    ) -> HookOutcome {
        if !self.has_handlers(HookEvent::PreCompact) {
            return HookOutcome::default();
        }
        let event = DomainEvent::PreCompact {
            trigger,
            custom_instructions: custom_instructions.to_owned(),
        };
        match self.invoke(None, event).await {
            Ok(d) if !d.continue_processing => HookOutcome {
                ok: false,
                stop_reason: Some(
                    d.stop_reason.unwrap_or_else(|| "Compaction stopped by hook".into()),
                ),
            },
            Ok(_) => HookOutcome::default(),
            Err(e) => {
                tracing::warn!("PreCompact hook invocation failed: {e}");
                HookOutcome::default()
            }
        }
    }

    /// One call of Python's `on_permission_request`: `None` when no hook
    /// decided, else the effect to apply (allow / deny, with Python's
    /// `PermissionRequest hook ...` notice already presented).
    pub async fn on_permission_request(&self, call: &ToolCallData) -> Option<PermissionEffect> {
        if !self.has_handlers(HookEvent::PermissionRequest) {
            return None;
        }
        let decision =
            match self.invoke(None, DomainEvent::PermissionRequest { call: call.clone() }).await {
                Ok(d) => d,
                Err(e) => {
                    tracing::warn!("PermissionRequest hook invocation failed: {e}");
                    return None;
                }
            };
        let permission = if decision.continue_processing {
            decision.permission
        } else {
            PermissionEffect {
                behavior: "deny".into(),
                reason: Some(
                    decision.stop_reason.unwrap_or_else(|| "Permission stopped by hook".into()),
                ),
                interrupt: true,
            }
        };
        if !matches!(permission.behavior.as_str(), "allow" | "deny") {
            return None;
        }
        self.presenter.present_permission(
            Some(&call.name),
            &permission.behavior,
            permission.reason.as_deref(),
        );
        Some(permission)
    }

    /// Python's `notify`.
    ///
    /// # Errors
    ///
    /// When a handler stops processing ("Notification stopped by hook").
    pub async fn notify(
        &self,
        kind: NotificationKind,
        message: &str,
        title: Option<&str>,
    ) -> Result<(), ClientHookStop> {
        if !self.has_handlers(HookEvent::Notification) {
            return Ok(());
        }
        let event = DomainEvent::Notification {
            kind,
            message: message.to_owned(),
            title: title.map(str::to_owned),
        };
        match self.invoke(None, event).await {
            Ok(d) if !d.continue_processing => Err(ClientHookStop(
                d.stop_reason.unwrap_or_else(|| "Notification stopped by hook".into()),
            )),
            Ok(_) => Ok(()),
            Err(e) => {
                tracing::warn!("Notification hook invocation failed: {e}");
                Ok(())
            }
        }
    }

    /// Python's `take_pending_context`: SessionStart context, removed.
    pub fn take_pending_context(&self, thread_id: Option<&str>) -> Vec<String> {
        let thread = thread_id.map(str::to_owned).unwrap_or_else(|| {
            self.identity.lock().map(|i| i.thread_id.clone()).unwrap_or_default()
        });
        self.pending_context.lock().ok().and_then(|mut p| p.remove(&thread)).unwrap_or_default()
    }
}

/// Python's `discover_plugin_hook_sources`: the hook documents of the
/// enabled plugins, in declaration order, with collection diagnostics
/// (`plugin_hooks_failed`, or `config_read_failed` for a file that cannot
/// be read).
pub fn plugin_hook_sources(
    cwd: &std::path::Path,
    paths: &crate::paths::Paths,
    env: &crate::env::Env,
) -> (
    Vec<(crate::hooks::config::HooksSource, serde_json::Value)>,
    Vec<crate::hooks::models::HookDiagnostic>,
) {
    use crate::skills::plugins::PluginContext;
    use crate::skills::plugins::discovery::discover_plugins;
    let result = discover_plugins(&PluginContext { paths, env, cwd });
    plugin_hook_sources_from(cwd, &result)
}

/// [`plugin_hook_sources`] over plugins discovered already.
pub fn plugin_hook_sources_from(
    cwd: &std::path::Path,
    result: &crate::skills::plugins::PluginDiscoveryResult,
) -> (
    Vec<(crate::hooks::config::HooksSource, serde_json::Value)>,
    Vec<crate::hooks::models::HookDiagnostic>,
) {
    use crate::hooks::models::HookDiagnostic;
    let plugin_failed = |message: String, field: Option<String>| {
        tracing::warn!("{message}");
        let mut diagnostic = HookDiagnostic::warning("plugin_hooks_failed", message);
        diagnostic.field = field;
        diagnostic
    };
    let (_, project_dir) = crate::hooks::engine::project_root_for(cwd);
    let mut diagnostics: Vec<HookDiagnostic> = result
        .warnings
        .iter()
        .map(|w| plugin_failed(format!("Plugin discovery warning: {w}"), None))
        .collect();
    let mut documents = Vec::new();
    for plugin in &result.plugins {
        let mut found: Vec<(String, serde_json::Value)> = Vec::new();
        let mut own = Vec::new();
        for path in &plugin.inventory.hook_files {
            let (decoded, document, read, _) = crate::hooks::config::read_hooks_json(path);
            own.extend(read);
            if decoded {
                found.push((path.display().to_string(), document));
            }
        }
        if let Some(manifest) = &plugin.manifest
            && !manifest.inline_hooks.is_empty()
        {
            let location = crate::skills::plugins::manifest::find_manifest_path(&plugin.root)
                .unwrap_or_else(|| plugin.root.clone());
            found.push((
                location.display().to_string(),
                serde_json::Value::Object(manifest.inline_hooks.clone()),
            ));
        }
        if found.is_empty() {
            diagnostics.extend(own);
            continue;
        }
        if let Err(e) = std::fs::create_dir_all(&plugin.data_dir) {
            own.push(plugin_failed(
                format!(
                    "Could not create the data directory for plugin {}: {}",
                    plugin.plugin_id,
                    crate::skills::util::py_os_error(&e, &plugin.data_dir)
                ),
                Some(plugin.data_dir.display().to_string()),
            ));
        }
        let env = crate::skills::plugins::adapters::plugin_environment(
            &plugin.root,
            &plugin.data_dir,
            Some(&project_dir),
        );
        for (location, document) in found {
            documents.push((
                crate::hooks::config::HooksSource::Plugin {
                    location,
                    plugin_id: plugin.plugin_id.clone(),
                    env: env.clone(),
                },
                document,
            ));
        }
        diagnostics.extend(own);
    }
    (documents, diagnostics)
}
