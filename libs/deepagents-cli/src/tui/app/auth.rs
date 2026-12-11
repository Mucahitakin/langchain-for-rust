//! `/auth` and `/connect`, Python's `AuthManagerScreen`, `AuthPromptScreen`,
//! `DeleteCredentialConfirmScreen`, `InstallProviderConfirmScreen` and the
//! web-search `RestartPromptScreen` offer.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::{App, Background, Effect, Entry, Modal, Severity};
use crate::auth_ui::{AuthProbe, AuthRow, Region, is_http_url, normalize_langsmith_endpoint};

/// Where a key prompt was opened from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptOrigin {
    /// The `/auth` manager.
    Manager,
    /// A notification's "Enter API key" action (its registry key).
    Notification(String),
}

/// Python's `AuthManagerScreen`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthManager {
    /// The rows.
    pub rows: Vec<AuthRow>,
    /// The unreadable-store warning.
    pub warning: Option<String>,
    /// The highlighted row.
    pub index: usize,
    /// Python's `InstallProviderConfirmScreen`: provider and extra.
    pub install: Option<(String, String)>,
    /// Python's `CodexAuthScreen` or `CodexSignedInScreen` over the list.
    pub codex: Option<CodexScreen>,
}

/// The ChatGPT sign-in screens of `openai_codex`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodexScreen {
    /// Python's `CodexAuthScreen`: the browser sign-in in progress, with
    /// the authorize URL once known and whether a browser opened.
    SignIn {
        /// The authorize URL.
        url: Option<String>,
        /// A browser was opened.
        opened: bool,
        /// The "Browser URL" disclosure is open: collapsed at first,
        /// opened when no browser started; Enter or Space toggles it.
        expanded: bool,
    },
    /// Python's `CodexSignedInScreen`.
    SignedIn(crate::openai_codex::CodexAuthStatus),
}

impl CodexScreen {
    /// The status line of the sign-in screen.
    pub fn status_text(&self) -> String {
        match self {
            Self::SignIn { url: None, .. } => "Preparing OAuth flow...".into(),
            Self::SignIn { opened: true, .. } => "Waiting for you to finish signing in...".into(),
            Self::SignIn { opened: false, .. } => {
                "Could not launch a browser \u{2014} open this URL manually:".into()
            }
            Self::SignedIn(status) => match (&status.plan_type, &status.account_id) {
                (Some(plan), Some(account)) => {
                    format!("Signed in to ChatGPT ({plan}) as account {account}.")
                }
                (Some(plan), None) => format!("Signed in to ChatGPT ({plan})."),
                _ => "Signed in to ChatGPT.".into(),
            },
        }
    }
}

/// The ChatGPT sign-in's progress.
#[derive(Debug, Clone)]
pub enum CodexEvent {
    /// The authorize URL, and whether a browser was opened.
    Url {
        /// The URL.
        url: String,
        /// A browser opened.
        opened: bool,
    },
    /// The sign-in ended.
    Finished(
        Result<crate::openai_codex::CodexAuthStatus, langchain_openai::chatgpt_oauth::OAuthError>,
    ),
    /// The stored sign-in, for the signed-in screen.
    Status(crate::openai_codex::CodexAuthStatus),
    /// Signed out: whether a token was removed.
    LoggedOut(Result<bool, String>),
}

/// The focusable fields of the prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptField {
    /// The API key.
    Key,
    /// The LangSmith region.
    Region,
    /// The base URL.
    BaseUrl,
    /// The LangSmith project.
    Project,
}

/// Python's `AuthPromptScreen`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthPrompt {
    /// The provider or service.
    pub provider: String,
    /// The canonical key variable.
    pub env_var: Option<String>,
    /// The probed state.
    pub probe: AuthProbe,
    /// The key typed.
    pub key: String,
    /// The base URL field.
    pub base_url: String,
    /// The project field.
    pub project: String,
    /// The LangSmith region.
    pub region: Region,
    /// The focused field.
    pub focus: PromptField,
    /// Advanced settings are shown.
    pub advanced: bool,
    /// The error line.
    pub error: Option<String>,
    /// Python's `DeleteCredentialConfirmScreen` is open.
    pub confirm_delete: bool,
    /// Where it was opened from.
    pub origin: PromptOrigin,
}

impl AuthPrompt {
    fn new(
        provider: String,
        env_var: Option<String>,
        probe: AuthProbe,
        origin: PromptOrigin,
    ) -> Self {
        let advanced = !probe.existing_base_url.is_empty() || !probe.existing_project.is_empty();
        Self {
            region: Region::for_endpoint(&probe.existing_base_url),
            base_url: probe.existing_base_url.clone(),
            project: probe.existing_project.clone(),
            provider,
            env_var,
            probe,
            key: String::new(),
            focus: PromptField::Key,
            advanced,
            error: None,
            confirm_delete: false,
            origin,
        }
    }

    /// LangSmith carries a region and a project.
    pub fn is_langsmith(&self) -> bool {
        self.provider == crate::auth::LANGSMITH_SERVICE
    }

    /// The fields Tab visits, in order.
    fn fields(&self) -> Vec<PromptField> {
        let mut fields = vec![PromptField::Key];
        if self.advanced {
            if self.is_langsmith() {
                fields.push(PromptField::Region);
                if self.region == Region::Custom {
                    fields.push(PromptField::BaseUrl);
                }
                fields.push(PromptField::Project);
            } else {
                fields.push(PromptField::BaseUrl);
            }
        }
        fields
    }

    fn field_mut(&mut self) -> Option<&mut String> {
        match self.focus {
            PromptField::Key => Some(&mut self.key),
            PromptField::BaseUrl => Some(&mut self.base_url),
            PromptField::Project => Some(&mut self.project),
            PromptField::Region => None,
        }
    }

    /// Python's `_resolve_langsmith_endpoint`.
    fn langsmith_endpoint(&self) -> Result<String, String> {
        if self.region != Region::Custom {
            return Ok(self.region.endpoint().to_owned());
        }
        let raw = self.base_url.trim();
        if raw.is_empty() {
            return Err("Custom endpoint URL is required (or choose United States/Europe).".into());
        }
        let endpoint = normalize_langsmith_endpoint(raw);
        if !is_http_url(&endpoint) {
            return Err("Custom endpoint must be an http(s) URL.".into());
        }
        Ok(endpoint)
    }

    /// The help line.
    pub fn help(&self, glyphs: &crate::tui::glyphs::TuiGlyphs) -> String {
        let b = glyphs.bullet;
        let save = if self.probe.has_existing { "Enter replace" } else { "Enter save" };
        let mut parts =
            vec![format!("{save} {b} Esc cancel"), "F2 advanced".into(), "Ctrl+R reload".into()];
        if self.probe.has_existing {
            parts.push("Ctrl+D delete stored".into());
        }
        parts.join(&format!(" {b} "))
    }
}

impl App {
    /// `/auth` and `/connect`, Python's `_show_auth_manager`.
    pub(super) fn auth_command(&mut self) -> Vec<Effect> {
        vec![Effect::LoadAuthRows]
    }

    /// Python's `_enter_service_api_key`: the key prompt for a service,
    /// over the still-open notification center.
    pub(super) fn open_service_key_prompt(
        &mut self,
        service: &str,
        env_var: &str,
        key: String,
    ) -> Vec<Effect> {
        vec![Effect::ProbeAuth {
            provider: service.to_owned(),
            env_var: Some(env_var.to_owned()),
            origin: PromptOrigin::Notification(key),
        }]
    }

    fn manager(&mut self) -> Option<&mut AuthManager> {
        match &mut self.modal {
            Some(Modal::AuthManager(manager)) => Some(manager),
            _ => None,
        }
    }

    /// The auth results.
    pub(super) fn on_auth_background(&mut self, message: Background) -> Vec<Effect> {
        match message {
            Background::AuthRows { rows, warning } => {
                if let Some(manager) = self.manager() {
                    let index = manager.index.min(rows.len().saturating_sub(1));
                    manager.rows = rows;
                    manager.warning = warning;
                    manager.index = index;
                } else if self.modal.is_none() {
                    self.modal = Some(Modal::AuthManager(AuthManager {
                        rows,
                        warning,
                        index: 0,
                        install: None,
                        codex: None,
                    }));
                }
            }
            Background::Codex(event) => return self.on_codex_event(event),
            Background::AuthProbed { provider, env_var, origin, probe } => {
                self.auth_prompt = Some(AuthPrompt::new(provider, env_var, probe, origin));
            }
            Background::CredentialSaved { provider, result } => {
                let Some(prompt) = &mut self.auth_prompt else { return Vec::new() };
                if prompt.provider != provider {
                    return Vec::new();
                }
                let warnings = match result {
                    Ok(warnings) => warnings,
                    Err(error) => {
                        tracing::warn!("Failed to persist credential for {provider}: {error}");
                        prompt.error = Some(format!("Could not save credential: {error}"));
                        return Vec::new();
                    }
                };
                let name = prompt.probe.name.clone();
                // chmod failures are the outcome message: no success toast.
                for warning in &warnings {
                    self.notify(warning.clone(), Severity::Warning, 5);
                }
                if warnings.is_empty() {
                    self.notify(
                        format!("Successfully saved key for {name}."),
                        Severity::Information,
                        5,
                    );
                }
                return self.close_prompt(true, false);
            }
            Background::CredentialDeleted { provider, result } => {
                let Some(prompt) = &mut self.auth_prompt else { return Vec::new() };
                if prompt.provider != provider {
                    return Vec::new();
                }
                let name = prompt.probe.name.clone();
                match result {
                    Err(error) => {
                        tracing::warn!("Failed to delete credential for {provider}: {error}");
                        prompt.error = Some(format!("Could not delete credential: {error}"));
                        return Vec::new();
                    }
                    Ok((false, _)) => self.notify(
                        format!("No stored credential for {name} \u{2014} already removed."),
                        Severity::Information,
                        5,
                    ),
                    Ok((true, warnings)) => {
                        for warning in &warnings {
                            self.notify(warning.clone(), Severity::Warning, 5);
                        }
                        if warnings.is_empty() {
                            self.notify(
                                format!("Successfully removed key for {name}."),
                                Severity::Information,
                                5,
                            );
                        }
                    }
                }
                return self.close_prompt(false, true);
            }
            Background::AuthEnvReloaded { provider, was_blocking, result } => {
                let Some(prompt) = &mut self.auth_prompt else { return Vec::new() };
                if prompt.provider != provider {
                    return Vec::new();
                }
                match result {
                    Err(Some(blocked)) => self.notify(blocked, Severity::Error, 5),
                    Err(None) => self.notify(
                        "Could not reload configuration. Check your .env file and environment \
                         variables for syntax errors, then try again.",
                        Severity::Error,
                        5,
                    ),
                    Ok(probe) => {
                        if was_blocking && !probe.state.blocks_start() {
                            self.notify(
                                format!("Credentials detected for {provider}. Continuing."),
                                Severity::Information,
                                5,
                            );
                            return self.close_prompt(true, false);
                        }
                        prompt.probe = *probe;
                        prompt.focus = PromptField::Key;
                        let text = if was_blocking {
                            "No credentials detected. Set a key in a .env file, then press \
                             Ctrl+R. A variable exported in a separate shell needs a full \
                             relaunch to take effect."
                        } else {
                            "Environment reloaded."
                        };
                        self.notify(text, Severity::Information, 5);
                    }
                }
            }
            _ => {}
        }
        Vec::new()
    }

    /// Dismisses the prompt: Python's `_on_prompt_closed` (manager) or the
    /// in-place notification action's tail.
    fn close_prompt(&mut self, saved: bool, deleted: bool) -> Vec<Effect> {
        let Some(prompt) = self.auth_prompt.take() else { return Vec::new() };
        let tavily = prompt.provider == crate::auth::TAVILY_SERVICE;
        match prompt.origin {
            PromptOrigin::Manager => {
                if saved && tavily && !self.tavily_bound {
                    // Python's `_note_web_search_restart_if_needed`.
                    self.pending_web_search_restart = true;
                }
                if deleted && tavily {
                    self.pending_web_search_restart = false;
                }
                vec![Effect::LoadAuthRows]
            }
            PromptOrigin::Notification(key) => {
                if saved {
                    self.notices.remove(&key);
                    self.notify("Restart to apply your new key.", Severity::Information, 6);
                }
                self.refresh_open_center();
                if matches!(self.modal, Some(Modal::Notifications(_))) {
                    return vec![Effect::LoadSuppressedWarnings];
                }
                Vec::new()
            }
        }
    }

    /// The key prompt's keys.
    pub(super) fn auth_prompt_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let Some(prompt) = &mut self.auth_prompt else { return Vec::new() };
        if prompt.confirm_delete {
            match key.code {
                KeyCode::Enter => {
                    prompt.confirm_delete = false;
                    return vec![Effect::DeleteCredential { provider: prompt.provider.clone() }];
                }
                KeyCode::Esc => prompt.confirm_delete = false,
                _ => {}
            }
            return Vec::new();
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => return self.close_prompt(false, false),
            KeyCode::F(2) => {
                prompt.advanced = !prompt.advanced;
                if !prompt.advanced {
                    prompt.focus = PromptField::Key;
                }
            }
            KeyCode::Char('r') if ctrl => {
                return vec![Effect::ReloadAuthEnv {
                    provider: prompt.provider.clone(),
                    was_blocking: prompt.probe.state.blocks_start(),
                }];
            }
            KeyCode::Char('d') if ctrl => {
                if !prompt.probe.has_existing {
                    // Python's `self.app.exit()`.
                    self.exit = Some(0);
                    return vec![Effect::Quit];
                }
                prompt.confirm_delete = true;
            }
            KeyCode::Tab | KeyCode::BackTab => {
                let fields = prompt.fields();
                let at = fields.iter().position(|f| *f == prompt.focus).unwrap_or(0);
                let next = if key.code == KeyCode::Tab {
                    (at + 1) % fields.len()
                } else {
                    (at + fields.len() - 1) % fields.len()
                };
                prompt.focus = fields[next];
            }
            KeyCode::Up | KeyCode::Left if prompt.focus == PromptField::Region => {
                let at = Region::ALL.iter().position(|r| *r == prompt.region).unwrap_or(0);
                prompt.region = Region::ALL[(at + Region::ALL.len() - 1) % Region::ALL.len()];
            }
            KeyCode::Down | KeyCode::Right if prompt.focus == PromptField::Region => {
                let at = Region::ALL.iter().position(|r| *r == prompt.region).unwrap_or(0);
                prompt.region = Region::ALL[(at + 1) % Region::ALL.len()];
            }
            KeyCode::Enter if prompt.focus != PromptField::Region => return self.submit_prompt(),
            KeyCode::Backspace => {
                if let Some(field) = prompt.field_mut() {
                    field.pop();
                }
            }
            KeyCode::Char(c) if !ctrl => {
                if let Some(field) = prompt.field_mut() {
                    field.push(c);
                }
            }
            _ => {}
        }
        Vec::new()
    }

    /// Pasted text into the focused prompt field.
    pub(super) fn auth_prompt_paste(&mut self, text: &str) {
        if let Some(prompt) = &mut self.auth_prompt
            && let Some(field) = prompt.field_mut()
        {
            field.push_str(&text.replace(['\r', '\n'], ""));
        }
    }

    /// Python's `on_input_submitted`.
    fn submit_prompt(&mut self) -> Vec<Effect> {
        let Some(prompt) = &mut self.auth_prompt else { return Vec::new() };
        let cleaned = prompt.key.trim().to_owned();
        let (base_url, project) = if prompt.is_langsmith() {
            match prompt.langsmith_endpoint() {
                Ok(endpoint) => (endpoint, prompt.project.trim().to_owned()),
                Err(error) => {
                    prompt.error = Some(error);
                    return Vec::new();
                }
            }
        } else {
            let base_url = prompt.base_url.trim().to_owned();
            if !base_url.is_empty()
                && base_url != prompt.probe.existing_base_url
                && !is_http_url(&base_url)
            {
                prompt.error = Some("Base URL must be an http(s) URL.".into());
                return Vec::new();
            }
            (base_url, String::new())
        };
        if cleaned.is_empty() {
            prompt.error = Some("API key cannot be empty.".into());
            return Vec::new();
        }
        vec![Effect::SaveCredential {
            provider: prompt.provider.clone(),
            key: cleaned,
            base_url: Some(base_url).filter(|b| !b.is_empty()),
            project: Some(project).filter(|p| !p.is_empty()),
        }]
    }

    /// The manager's keys (and its install confirmation).
    /// The ChatGPT sign-in's progress, Python's `CodexAuthScreen` and
    /// `_on_codex_signed_in_closed`.
    fn on_codex_event(&mut self, event: CodexEvent) -> Vec<Effect> {
        let Some(manager) = self.manager() else { return Vec::new() };
        match event {
            CodexEvent::Url { url, opened } => {
                if let Some(CodexScreen::SignIn { expanded, .. }) = manager.codex {
                    let expanded = expanded || !opened;
                    manager.codex = Some(CodexScreen::SignIn { url: Some(url), opened, expanded });
                }
                Vec::new()
            }
            CodexEvent::Finished(result) => {
                if !matches!(manager.codex, Some(CodexScreen::SignIn { .. })) {
                    return Vec::new();
                }
                manager.codex = None;
                match result {
                    Ok(status) => {
                        let detail = match &status.plan_type {
                            Some(plan) => format!("Signed in to ChatGPT ({plan})."),
                            None => "Signed in to ChatGPT.".into(),
                        };
                        self.notify(detail, Severity::Information, 5);
                    }
                    Err(langchain_openai::chatgpt_oauth::OAuthError::Cancelled(_)) => {
                        self.notify("Sign-in cancelled.", Severity::Information, 5);
                    }
                    Err(error) => {
                        let detail = error.to_string();
                        let detail =
                            if detail.is_empty() { "Sign-in failed.".into() } else { detail };
                        tracing::warn!("ChatGPT OAuth sign-in failed: {detail}");
                        self.notify(format!("Sign-in failed: {detail}"), Severity::Error, 5);
                    }
                }
                vec![Effect::LoadAuthRows]
            }
            CodexEvent::Status(status) => {
                manager.codex = Some(CodexScreen::SignedIn(status));
                Vec::new()
            }
            CodexEvent::LoggedOut(result) => {
                manager.codex = None;
                match result {
                    Ok(true) => self.notify("Signed out of ChatGPT.", Severity::Information, 5),
                    Ok(false) => {}
                    Err(error) => {
                        self.notify(format!("Could not sign out: {error}"), Severity::Error, 5);
                    }
                }
                vec![Effect::LoadAuthRows]
            }
        }
    }

    /// Keys of the ChatGPT screens: Esc (or Ctrl+C) cancels the sign-in;
    /// on the signed-in screen S signs out, R signs in again, Esc closes.
    fn codex_screen_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let Some(manager) = self.manager() else { return Vec::new() };
        let ctrl_c =
            key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL);
        match &manager.codex {
            Some(CodexScreen::SignIn { .. })
                if matches!(key.code, KeyCode::Enter | KeyCode::Char(' ')) =>
            {
                if let Some(CodexScreen::SignIn { expanded, .. }) = &mut manager.codex {
                    *expanded = !*expanded;
                }
                Vec::new()
            }
            Some(CodexScreen::SignIn { .. }) if key.code == KeyCode::Esc || ctrl_c => {
                manager.codex = None;
                self.notify("Sign-in cancelled.", Severity::Information, 5);
                vec![Effect::CodexLoginCancel, Effect::LoadAuthRows]
            }
            Some(CodexScreen::SignedIn(_)) => match key.code {
                KeyCode::Char('s' | 'S') => vec![Effect::CodexLogout],
                KeyCode::Char('r' | 'R') => {
                    manager.codex =
                        Some(CodexScreen::SignIn { url: None, opened: false, expanded: false });
                    vec![Effect::CodexLogin]
                }
                KeyCode::Esc => {
                    manager.codex = None;
                    vec![Effect::LoadAuthRows]
                }
                _ => Vec::new(),
            },
            _ => Vec::new(),
        }
    }

    pub(super) fn auth_manager_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        if self.manager().is_some_and(|m| m.codex.is_some()) {
            return self.codex_screen_key(key);
        }
        let Some(manager) = self.manager() else { return Vec::new() };
        if let Some((_, extra)) = &manager.install {
            match key.code {
                KeyCode::Enter => {
                    // Python's `_install_provider_then_reopen_auth`.
                    let extra = extra.clone();
                    self.modal = None;
                    self.mount(Entry::App(format!("Installing extra '{extra}'...")));
                    return vec![Effect::Install { name: extra, package: false }];
                }
                KeyCode::Esc => manager.install = None,
                _ => {}
            }
            return Vec::new();
        }
        let count = manager.rows.len();
        match key.code {
            KeyCode::Up | KeyCode::BackTab if count > 0 => {
                manager.index = manager.index.saturating_sub(1);
            }
            KeyCode::Down | KeyCode::Tab if count > 0 => {
                manager.index = (manager.index + 1).min(count - 1);
            }
            KeyCode::Home if count > 0 => manager.index = 0,
            KeyCode::End if count > 0 => manager.index = count - 1,
            KeyCode::Esc => {
                self.modal = None;
                return self.offer_web_search_restart();
            }
            KeyCode::Enter => {
                let Some(row) = manager.rows.get(manager.index).cloned() else {
                    return Vec::new();
                };
                if let Some(extra) = row.extra {
                    manager.install = Some((row.provider, extra));
                    return Vec::new();
                }
                if row.provider == crate::auth::CODEX_PROVIDER {
                    // Python's `_open_codex_screen`: an OAuth browser flow,
                    // not a key prompt.
                    if row.state.as_ref().is_some_and(crate::auth_ui::AuthState::configured) {
                        return vec![Effect::CodexStatus];
                    }
                    manager.codex =
                        Some(CodexScreen::SignIn { url: None, opened: false, expanded: false });
                    return vec![Effect::CodexLogin];
                }
                return vec![Effect::ProbeAuth {
                    env_var: None,
                    provider: row.provider,
                    origin: PromptOrigin::Manager,
                }];
            }
            _ => {}
        }
        Vec::new()
    }

    /// Python's `_maybe_offer_deferred_web_search_restart` and
    /// `_offer_server_restart` for the Tavily key.
    fn offer_web_search_restart(&mut self) -> Vec<Effect> {
        if !std::mem::take(&mut self.pending_web_search_restart) || self.tavily_bound {
            return Vec::new();
        }
        if self.agent_running {
            self.mount(Entry::App(
                "Run `/restart` to enable web search once the current task finishes.".into(),
            ));
            return Vec::new();
        }
        self.modal = Some(Modal::RestartPrompt {
            label: "Tavily API key".into(),
            verb: "Saved".into(),
            body: "Restart the server to enable web search, or defer with `/restart`.".into(),
        });
        Vec::new()
    }

    /// Python's `RestartPromptScreen` keys.
    pub(super) fn restart_prompt_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        match key.code {
            KeyCode::Enter => {
                self.modal = None;
                self.tavily_bound = true;
                self.start_restart(false)
            }
            KeyCode::Esc => {
                self.modal = None;
                Vec::new()
            }
            _ => Vec::new(),
        }
    }
}
