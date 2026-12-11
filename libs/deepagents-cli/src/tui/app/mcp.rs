//! `/mcp`: Python's `MCPViewerScreen`, `MCPServerErrorScreen`,
//! `MCPLoginScreen`, the reconnect prompts of `mcp_reconnect.py`, and the
//! app's `_show_mcp_viewer`, `_handle_mcp_subcommand`,
//! `_toggle_mcp_server_disabled`, `_start_mcp_login` and reconnect flow.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::{App, Effect, Entry, Modal, Severity};
use crate::mcp::McpServerInfo;
use crate::paths::py_repr;

/// Python's `MCP_REENABLED_PENDING_ERROR`.
pub const MCP_REENABLED_PENDING_ERROR: &str = "Re-enabled \u{2014} press Ctrl+R to load.";
/// Python's `MCP_RECONNECT_KEY_LABEL`.
pub const MCP_RECONNECT_KEY_LABEL: &str = "Ctrl+R";
/// Python's `_INLINE_TEXT_LIMIT`.
pub const INLINE_TEXT_LIMIT: usize = 200;
/// Rows a page key moves.
const PAGE_ROWS: usize = 10;
/// Python's `set_timer(0.6, _deferred_dismiss)`.
const LOGIN_DISMISS_DELAY: Duration = Duration::from_millis(600);

/// Python's `sanitize_control_chars(..., max_length=...)`.
pub fn sanitize_inline(text: &str, max_length: usize) -> String {
    let cleaned = crate::approvals::hitl::sanitize_control_chars(text, false, true);
    if cleaned.chars().count() > max_length {
        let head: String = cleaned.chars().take(max_length.saturating_sub(1)).collect();
        return format!("{}\u{2026}", head.trim_end());
    }
    cleaned
}

/// Python's `_sort_servers_for_display`.
fn sort_servers_for_display(servers: &[McpServerInfo]) -> Vec<McpServerInfo> {
    let priority = |s: &McpServerInfo| match s.status.as_str() {
        "unauthenticated" => 0,
        "awaiting_reconnect" => 1,
        "untrusted" => 2,
        _ => 3,
    };
    let mut sorted = servers.to_vec();
    sorted.sort_by_key(priority);
    sorted
}

/// Python's `_can_start_login`.
pub fn can_start_login(server: &McpServerInfo) -> bool {
    server.needs_attention()
        || (server.status == "ok"
            && (server.transport == "http" || server.transport == "sse")
            && server.uses_oauth)
}

/// Python's `_visible_tools_for`: tool indexes, or `None` when the server
/// is filtered out.
fn visible_tools_for(server: &McpServerInfo, tokens: &[String]) -> Option<Vec<usize>> {
    let all = || (0..server.tools.len()).collect::<Vec<_>>();
    if tokens.is_empty() {
        return Some(all());
    }
    let name = server.name.to_lowercase();
    if tokens.iter().all(|t| name.contains(t.as_str())) {
        return Some(all());
    }
    let matching: Vec<usize> = server
        .tools
        .iter()
        .enumerate()
        .filter(|(_, tool)| {
            let text = format!("{} {}", tool.name, tool.description).to_lowercase();
            tokens.iter().all(|t| text.contains(t.as_str()))
        })
        .map(|(i, _)| i)
        .collect();
    (!matching.is_empty()).then_some(matching)
}

/// One row of the viewer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpRow {
    /// A server header: its index and the visible tool count.
    Header(usize, usize),
    /// A tool: the server and tool indexes.
    Tool(usize, usize),
}

/// Python's `MCPViewerScreen`.
#[derive(Debug, Clone, PartialEq)]
pub struct McpViewer {
    /// The servers, in display order.
    pub servers: Vec<McpServerInfo>,
    /// The filter text.
    pub query: String,
    /// The rows shown.
    pub rows: Vec<McpRow>,
    /// Expanded tools, by server and tool name.
    pub expanded: BTreeSet<(String, String)>,
    /// The highlighted row.
    pub selected: usize,
    /// A reconnect is pending (`Ctrl+R` applies it).
    pub pending_reconnect: bool,
    /// Python's `MCPServerErrorScreen` over the viewer.
    pub error: Option<McpServerInfo>,
}

impl McpViewer {
    fn new(servers: &[McpServerInfo], pending_reconnect: bool) -> Self {
        let mut viewer = Self {
            servers: sort_servers_for_display(servers),
            query: String::new(),
            rows: Vec::new(),
            expanded: BTreeSet::new(),
            selected: 0,
            pending_reconnect,
            error: None,
        };
        viewer.populate();
        viewer
    }

    /// Python's `_populate_scroll`.
    fn populate(&mut self) {
        let tokens: Vec<String> =
            self.query.to_lowercase().split_whitespace().map(str::to_owned).collect();
        self.rows.clear();
        for (index, server) in self.servers.iter().enumerate() {
            let Some(visible) = visible_tools_for(server, &tokens) else { continue };
            self.rows.push(McpRow::Header(index, visible.len()));
            self.rows.extend(visible.into_iter().map(|t| McpRow::Tool(index, t)));
        }
    }

    /// Whether filter tokens are active.
    pub fn filtering(&self) -> bool {
        !self.query.split_whitespace().collect::<Vec<_>>().is_empty()
    }

    /// The tool row is expanded.
    pub fn is_expanded(&self, server: usize, tool: usize) -> bool {
        let (Some(s), Some(t)) =
            (self.servers.get(server), self.servers.get(server).and_then(|s| s.tools.get(tool)))
        else {
            return false;
        };
        self.expanded.contains(&(s.name.clone(), t.name.clone()))
    }

    fn selected_server(&self) -> Option<&McpServerInfo> {
        match self.rows.get(self.selected) {
            Some(McpRow::Header(i, _)) => self.servers.get(*i),
            _ => None,
        }
    }

    /// Python's `_selected_enter_hint`.
    fn enter_hint(&self) -> Option<&'static str> {
        match self.rows.get(self.selected)? {
            McpRow::Tool(..) => Some("Enter expand/collapse"),
            McpRow::Header(i, _) => {
                let server = self.servers.get(*i)?;
                if server.status == "unauthenticated" {
                    Some("Enter log in")
                } else if can_start_login(server) {
                    Some("Enter re-auth")
                } else if server.status == "error" {
                    Some("Enter details")
                } else {
                    None
                }
            }
        }
    }

    /// Python's `_build_help_text`.
    pub fn help(&self, glyphs: &crate::tui::glyphs::TuiGlyphs) -> String {
        let mut parts = vec![
            format!("{}/{} navigate", glyphs.arrow_up, glyphs.arrow_down),
            "Tab/Shift+Tab servers".to_owned(),
        ];
        if let Some(hint) = self.enter_hint() {
            parts.push(hint.to_owned());
        }
        if matches!(self.rows.get(self.selected), Some(McpRow::Header(..))) {
            parts.push("F2 disable/enable".into());
        }
        parts.push("Ctrl+E expand all".into());
        if self.pending_reconnect {
            parts.push(format!("{MCP_RECONNECT_KEY_LABEL} reconnect"));
        }
        parts.extend(["type to filter".to_owned(), "Esc close".to_owned()]);
        parts.join(&format!(" {} ", glyphs.bullet))
    }

    /// Python's `_next_server_header`.
    fn next_header(&self, start: isize, step: isize) -> Option<usize> {
        let mut index = start + step;
        while index >= 0 && (index as usize) < self.rows.len() {
            if matches!(self.rows[index as usize], McpRow::Header(..)) {
                return Some(index as usize);
            }
            index += step;
        }
        None
    }

    /// Python's `refresh_server_info` with `select_server`.
    fn refresh(&mut self, servers: &[McpServerInfo], pending: bool, select: Option<&str>) {
        self.servers = sort_servers_for_display(servers);
        self.query.clear();
        self.expanded.clear();
        self.pending_reconnect = pending;
        self.selected = 0;
        self.populate();
        if let Some(name) = select
            && let Some(at) = self
                .rows
                .iter()
                .position(|r| matches!(r, McpRow::Header(i, _) if self.servers[*i].name == name))
        {
            self.selected = at;
        }
    }

    /// Python's `apply_server_disable_toggle`: in place, or a full refresh.
    fn apply_toggle(&mut self, servers: &[McpServerInfo], toggled: &str, pending: bool) {
        self.pending_reconnect = pending;
        let tokens: Vec<String> =
            self.query.to_lowercase().split_whitespace().map(str::to_owned).collect();
        let new_server = servers.iter().find(|s| s.name == toggled);
        let position = self.servers.iter().position(|s| s.name == toggled);
        let shown = position.is_some_and(|p| {
            self.rows.iter().any(|r| matches!(r, McpRow::Header(i, _) if *i == p))
        });
        let visible = new_server.and_then(|s| visible_tools_for(s, &tokens));
        match (new_server, position, visible) {
            (Some(server), Some(at), Some(_)) if shown => {
                self.servers[at] = server.clone();
                self.expanded.retain(|(s, _)| s != toggled);
                self.populate();
                if self.selected >= self.rows.len() {
                    self.selected = self.rows.len().saturating_sub(1);
                }
            }
            _ => {
                tracing::debug!("apply_server_disable_toggle fallback for '{toggled}'");
                self.refresh(servers, pending, Some(toggled));
            }
        }
    }
}

/// Which reconnect prompt is open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpReconnectPrompt {
    /// Python's `MCPReconnectPromptScreen` after a login.
    Login(String),
    /// Python's `MCPDisableReconnectPromptScreen`.
    Disable(Vec<String>),
    /// Python's `MCPReconnectForceConfirmScreen`.
    Force,
}

/// What the login task reports, Python's `MCPLoginScreen` calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpLoginEvent {
    /// Resolution failed before the screen opened.
    Failed(String),
    /// The server cannot log in (the whole error text).
    Rejected(String),
    /// The screen opens.
    Opened,
    /// `show_authorize_url`.
    AuthorizeUrl {
        /// The URL.
        url: String,
        /// The browser opened it.
        opened_in_browser: bool,
    },
    /// `request_callback_url`.
    Prompt(String),
    /// `show_device_code`.
    DeviceCode {
        /// Where to enter the code.
        verification_uri: String,
        /// The code.
        user_code: String,
        /// Seconds it lives.
        expires_in: i64,
    },
    /// `show_success`.
    Success(String),
    /// `show_notice`.
    Notice(String),
    /// The login ended: the formatted failure on error.
    Finished(Result<(), String>),
}

/// Python's `MCPLoginScreen`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpLogin {
    /// The server.
    pub server: String,
    /// The status text (`None` while the browser wait animates).
    pub status: String,
    /// The authorize URL.
    pub authorize_url: Option<String>,
    /// The browser opened it.
    pub opened_in_browser: bool,
    /// The manual URL is shown.
    pub url_expanded: bool,
    /// Waiting for the browser (the status animates).
    pub waiting: bool,
    /// The device-code link.
    pub device: Option<(String, String)>,
    /// The history lines.
    pub history: Vec<String>,
    /// The open input prompt.
    pub prompt: Option<String>,
    /// The input text.
    pub input: String,
    /// The help line.
    pub help: String,
    /// The outcome once done.
    pub done: Option<bool>,
    /// When the finished modal closes.
    pub close_at: Option<Instant>,
    /// What follows the close: the message and whether it is an error.
    pub follow_up: Option<(String, bool)>,
}

impl McpLogin {
    fn new(server: String, ellipsis: &str) -> Self {
        Self {
            status: format!("Starting OAuth login for {server}{ellipsis}"),
            server,
            authorize_url: None,
            opened_in_browser: false,
            url_expanded: false,
            waiting: false,
            device: None,
            history: Vec::new(),
            prompt: None,
            input: String::new(),
            help: "Esc to cancel".into(),
            done: None,
            close_at: None,
            follow_up: None,
        }
    }

    fn append_history(&mut self, line: String) {
        if self.history.last() != Some(&line) {
            self.history.push(line);
        }
    }

    /// Python's `_render_authorize_url` help line.
    fn sync_help(&mut self, glyphs: &crate::tui::glyphs::TuiGlyphs) {
        self.help = match (&self.authorize_url, self.opened_in_browser, self.url_expanded) {
            (Some(_), true, false) => {
                format!("Enter to show URL {} Esc to cancel", glyphs.separator)
            }
            (Some(_), true, true) => {
                format!("Enter to hide URL {} Esc to cancel", glyphs.separator)
            }
            _ => "Esc to cancel".into(),
        };
    }
}

impl App {
    fn mcp_pending_reconnect(&self) -> bool {
        self.mcp.pending_login_reconnect || !self.mcp.pending_disable.is_empty()
    }

    /// `/mcp` and `/mcp <subcommand>`.
    pub(super) fn mcp_command(&mut self, command: &str) -> Vec<Effect> {
        let args = command.trim()["/mcp".len()..].trim().to_owned();
        if args.is_empty() {
            return self.show_mcp_viewer();
        }
        self.mount(Entry::User { text: command.trim().to_owned(), cancelled: false });
        // Python's `_handle_mcp_subcommand`.
        let mut parts = args.splitn(2, char::is_whitespace);
        let subcommand = parts.next().unwrap_or_default().to_lowercase();
        let rest = parts.next().unwrap_or_default().trim().to_owned();
        match subcommand.as_str() {
            "login" => {
                let Some(server) = rest.split_whitespace().next() else {
                    self.mount(Entry::App("Usage: /mcp login <server>".into()));
                    return Vec::new();
                };
                self.start_mcp_login(server).1
            }
            "reconnect" => {
                let tokens: Vec<&str> = rest.split_whitespace().collect();
                let force = match tokens.as_slice() {
                    [] => false,
                    [token]
                        if matches!(token.to_lowercase().as_str(), "force" | "--force" | "-f") =>
                    {
                        true
                    }
                    _ => {
                        self.mount(Entry::App("Usage: /mcp reconnect [force]".into()));
                        return Vec::new();
                    }
                };
                self.mcp_reconnect_command(force)
            }
            _ => {
                self.mount(Entry::App(format!(
                    "Unknown `/mcp` subcommand: {}. Try `/mcp`, `/mcp login <server>`, or `/mcp \
                     reconnect`.",
                    py_repr(&subcommand)
                )));
                Vec::new()
            }
        }
    }

    /// Python's `_show_mcp_viewer`.
    pub(super) fn show_mcp_viewer(&mut self) -> Vec<Effect> {
        if self.modal.is_some() {
            return Vec::new();
        }
        let pending = self.mcp_pending_reconnect();
        self.modal = Some(Modal::Mcp(McpViewer::new(&self.config.mcp_servers, pending)));
        self.mcp.viewer_disable_toggled = false;
        Vec::new()
    }

    /// Python's `_handle_mcp_reconnect_command`.
    fn mcp_reconnect_command(&mut self, force: bool) -> Vec<Effect> {
        if self.mcp_pending_reconnect() {
            if self.agent_running {
                self.mcp.deferred_reconnect = Some("pending login".into());
                self.notify(
                    "The server will reconnect once the current task completes.",
                    Severity::Information,
                    8,
                );
                return Vec::new();
            }
            return self.restart_server_for_mcp_refresh();
        }
        if !force {
            self.mount(Entry::App(
                "No MCP login is queued in this session. If you logged in during an earlier run, \
                 relaunch dcode to pick up the token. Run `/mcp reconnect force` to restart \
                 anyway."
                    .into(),
            ));
            return Vec::new();
        }
        if self.modal.is_some() {
            self.notify(
                "Couldn't open the reconnect confirmation. Try again, or relaunch dcode to pick \
                 up the new MCP token.",
                Severity::Warning,
                5,
            );
            return Vec::new();
        }
        self.modal = Some(Modal::McpReconnect(McpReconnectPrompt::Force));
        Vec::new()
    }

    /// Python's `_restart_server_for_mcp_refresh`.
    fn restart_server_for_mcp_refresh(&mut self) -> Vec<Effect> {
        self.mcp.pending_login_reconnect = false;
        self.mcp.pending_disable.clear();
        self.mcp.optimistic_original.clear();
        self.start_restart(false)
    }

    /// Python's deferred `mcp_reconnect`, once the task completes.
    pub(super) fn apply_deferred_mcp(&mut self) -> Vec<Effect> {
        if self.mcp.deferred_reconnect.take().is_none() || !self.mcp_pending_reconnect() {
            return Vec::new();
        }
        self.restart_server_for_mcp_refresh()
    }

    /// Python's `_start_mcp_login`: whether the login started.
    fn start_mcp_login(&mut self, server: &str) -> (bool, Vec<Effect>) {
        if self.config.mcp_disabled {
            self.notify(
                "MCP is disabled in this session; nothing to log into.",
                Severity::Warning,
                5,
            );
            return (false, Vec::new());
        }
        if self.mcp.login.is_some() {
            return (true, Vec::new());
        }
        (true, vec![Effect::McpLogin { server: server.to_owned() }])
    }

    /// The viewer's keys (and its error screen's).
    pub(super) fn mcp_viewer_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let Some(Modal::Mcp(viewer)) = &mut self.modal else { return Vec::new() };
        if let Some(server) = &viewer.error {
            match key.code {
                KeyCode::Char('c') if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    let text = crate::approvals::hitl::sanitize_control_chars(
                        server.error.as_deref().unwrap_or("No error details were reported."),
                        true,
                        false,
                    );
                    self.notify("MCP error copied", Severity::Information, 2);
                    return vec![Effect::Copy(text)];
                }
                KeyCode::Esc => viewer.error = None,
                _ => {}
            }
            return Vec::new();
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let count = viewer.rows.len();
        match key.code {
            KeyCode::Up if count > 0 => {
                viewer.selected =
                    if viewer.selected == 0 { count - 1 } else { viewer.selected - 1 };
            }
            KeyCode::Down if count > 0 => {
                viewer.selected =
                    if viewer.selected + 1 >= count { 0 } else { viewer.selected + 1 };
            }
            KeyCode::BackTab => {
                let at = viewer.selected as isize;
                let target =
                    viewer.next_header(at, -1).or_else(|| viewer.next_header(count as isize, -1));
                if let Some(target) = target {
                    viewer.selected = target;
                }
            }
            KeyCode::Tab => {
                let at = viewer.selected as isize;
                let target = viewer.next_header(at, 1).or_else(|| viewer.next_header(-1, 1));
                if let Some(target) = target {
                    viewer.selected = target;
                }
            }
            KeyCode::PageUp if count > 0 => {
                viewer.selected = viewer.selected.saturating_sub(PAGE_ROWS)
            }
            KeyCode::PageDown if count > 0 => {
                viewer.selected = (viewer.selected + PAGE_ROWS).min(count - 1);
            }
            KeyCode::Enter => match viewer.rows.get(viewer.selected).copied() {
                Some(McpRow::Tool(s, t)) => {
                    let name =
                        (viewer.servers[s].name.clone(), viewer.servers[s].tools[t].name.clone());
                    if !viewer.expanded.remove(&name) {
                        viewer.expanded.insert(name);
                    }
                }
                Some(McpRow::Header(..)) => {
                    let Some(server) = viewer.selected_server().cloned() else { return Vec::new() };
                    if can_start_login(&server) {
                        return self.close_mcp_viewer(Some(server.name));
                    }
                    if server.status == "error" {
                        viewer.error = Some(server);
                    }
                }
                None => {}
            },
            KeyCode::Char('e') if ctrl => {
                let tools: Vec<(String, String)> = viewer
                    .rows
                    .iter()
                    .filter_map(|r| match r {
                        McpRow::Tool(s, t) => Some((
                            viewer.servers[*s].name.clone(),
                            viewer.servers[*s].tools[*t].name.clone(),
                        )),
                        McpRow::Header(..) => None,
                    })
                    .collect();
                if tools.is_empty() {
                    return Vec::new();
                }
                let any_collapsed = tools.iter().any(|t| !viewer.expanded.contains(t));
                for tool in tools {
                    if any_collapsed {
                        viewer.expanded.insert(tool);
                    } else {
                        viewer.expanded.remove(&tool);
                    }
                }
            }
            KeyCode::Char('r') if ctrl => {
                if !viewer.pending_reconnect {
                    return Vec::new();
                }
                // Python's `MCP_VIEWER_RECONNECT_REQUEST`.
                self.modal = None;
                if !self.mcp_pending_reconnect() {
                    return Vec::new();
                }
                return self.mcp_reconnect_command(false);
            }
            KeyCode::F(2) => {
                let Some(server) = viewer.selected_server().map(|s| s.name.clone()) else {
                    return Vec::new();
                };
                return self.toggle_mcp_server_disabled(&server);
            }
            KeyCode::Esc => {
                // Python's `on_close`: an atomic swap to the apply prompt.
                if self.mcp.viewer_disable_toggled && !self.mcp.pending_disable.is_empty() {
                    self.mcp.viewer_disable_toggled = false;
                    self.modal = Some(Modal::McpReconnect(McpReconnectPrompt::Disable(
                        self.mcp.pending_disable.iter().cloned().collect(),
                    )));
                    return Vec::new();
                }
                return self.close_mcp_viewer(None);
            }
            KeyCode::Backspace => {
                viewer.query.pop();
                viewer.expanded.clear();
                viewer.selected = 0;
                viewer.populate();
            }
            KeyCode::Char(c) if !ctrl => {
                viewer.query.push(c);
                viewer.expanded.clear();
                viewer.selected = 0;
                viewer.populate();
            }
            _ => {}
        }
        Vec::new()
    }

    /// Pasted text into the viewer's filter.
    pub(super) fn mcp_viewer_paste(&mut self, text: &str) {
        if let Some(Modal::Mcp(viewer)) = &mut self.modal
            && viewer.error.is_none()
        {
            viewer.query.push_str(&text.replace(['\r', '\n'], " "));
            viewer.expanded.clear();
            viewer.selected = 0;
            viewer.populate();
        }
    }

    /// The viewer's dismiss callback: a login, or the disable-reconnect
    /// fallback.
    fn close_mcp_viewer(&mut self, result: Option<String>) -> Vec<Effect> {
        self.modal = None;
        if let Some(server) = result {
            let (started, effects) = self.start_mcp_login(&server);
            if started {
                return effects;
            }
        }
        if self.mcp.viewer_disable_toggled && !self.mcp.pending_disable.is_empty() {
            self.mcp.viewer_disable_toggled = false;
            self.modal = Some(Modal::McpReconnect(McpReconnectPrompt::Disable(
                self.mcp.pending_disable.iter().cloned().collect(),
            )));
        }
        Vec::new()
    }

    /// Python's `_toggle_mcp_server_disabled`, before its config writes.
    fn toggle_mcp_server_disabled(&mut self, server: &str) -> Vec<Effect> {
        if server.is_empty() {
            return Vec::new();
        }
        if !self.config.mcp_servers.iter().any(|s| s.name == server) {
            tracing::warn!("Unknown server '{server}' in disable toggle; ignoring");
            self.notify(
                format!("MCP server {} is no longer configured.", py_repr(server)),
                Severity::Warning,
                5,
            );
            return Vec::new();
        }
        vec![Effect::ToggleMcpDisabled { server: server.to_owned() }]
    }

    /// The toggle's config write landed: Python's tail of
    /// `_toggle_mcp_server_disabled`.
    pub(super) fn on_mcp_disable_toggled(
        &mut self,
        server: String,
        disabled: bool,
        ok: bool,
        detail: Option<String>,
    ) -> Vec<Effect> {
        let name = py_repr(&server);
        if !ok {
            let message = match detail {
                Some(detail) => format!("Could not persist disabled state for {name}: {detail}"),
                None => format!("Could not persist disabled state for {name}."),
            };
            self.notify(message, Severity::Error, 5);
            return Vec::new();
        }
        if let Some(detail) = detail {
            self.notify(detail, Severity::Warning, 5);
            return Vec::new();
        }
        let had_original = self.mcp.optimistic_original.contains_key(&server);
        self.mcp.viewer_disable_toggled = true;
        self.apply_optimistic_disabled_state(&server, disabled);
        let message = if disabled {
            self.mcp.pending_disable.insert(server.clone());
            format!("MCP server {name} disabled. Run `/mcp reconnect` or press Ctrl+R to apply.")
        } else if had_original {
            self.mcp.pending_disable.remove(&server);
            format!("MCP server {name} enabled.")
        } else {
            self.mcp.pending_disable.insert(server.clone());
            format!("MCP server {name} enabled. Run `/mcp reconnect` or press Ctrl+R to apply.")
        };
        self.notify(message, Severity::Information, 5);
        let pending = self.mcp_pending_reconnect();
        let servers = self.config.mcp_servers.clone();
        if let Some(Modal::Mcp(viewer)) = &mut self.modal {
            viewer.apply_toggle(&servers, &server, pending);
        }
        Vec::new()
    }

    /// Python's `_apply_optimistic_disabled_state`.
    fn apply_optimistic_disabled_state(&mut self, server: &str, disabled: bool) {
        let pending_info = |entry: &McpServerInfo, error: &str, pending: bool| McpServerInfo {
            name: entry.name.clone(),
            transport: entry.transport.clone(),
            tools: Vec::new(),
            status: "disabled".into(),
            error: Some(error.to_owned()),
            pending_reconnect: pending,
            uses_oauth: false,
            duration_ms: None,
        };
        if self.config.mcp_servers.is_empty() {
            if disabled {
                let stub = McpServerInfo {
                    name: server.to_owned(),
                    transport: "unknown".into(),
                    tools: Vec::new(),
                    status: "disabled".into(),
                    error: None,
                    pending_reconnect: false,
                    uses_oauth: false,
                    duration_ms: None,
                };
                self.config.mcp_servers =
                    vec![pending_info(&stub, "Disabled by user (pending reconnect).", false)];
            }
            return;
        }
        let mut updated = Vec::new();
        for entry in std::mem::take(&mut self.config.mcp_servers) {
            if entry.name != server {
                updated.push(entry);
                continue;
            }
            if disabled {
                let replacement =
                    pending_info(&entry, "Disabled by user (pending reconnect).", false);
                if entry.status != "disabled" {
                    self.mcp.optimistic_original.insert(server.to_owned(), entry);
                }
                updated.push(replacement);
            } else if let Some(original) = self.mcp.optimistic_original.remove(server) {
                updated.push(original);
            } else {
                updated.push(pending_info(&entry, MCP_REENABLED_PENDING_ERROR, true));
            }
        }
        self.config.mcp_servers = updated;
    }

    /// Python's `_apply_optimistic_mcp_login_pending_state`.
    fn apply_optimistic_login_pending(&mut self, server: &str) {
        let mut matched = false;
        for entry in &mut self.config.mcp_servers {
            if entry.name == server {
                matched = true;
                *entry = McpServerInfo {
                    name: entry.name.clone(),
                    transport: entry.transport.clone(),
                    tools: Vec::new(),
                    status: "awaiting_reconnect".into(),
                    error: Some(
                        "Authenticated \u{2014} run `/mcp reconnect` to load tools.".into(),
                    ),
                    pending_reconnect: false,
                    uses_oauth: false,
                    duration_ms: None,
                };
            }
        }
        if !matched && !self.config.mcp_servers.is_empty() {
            tracing::warn!(
                "MCP login completed for unknown server '{server}'; pending state unchanged"
            );
        }
    }

    /// The reconnect prompts' keys.
    pub(super) fn mcp_reconnect_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let Some(Modal::McpReconnect(prompt)) = &self.modal else { return Vec::new() };
        let prompt = prompt.clone();
        let reconnect = match key.code {
            KeyCode::Enter => true,
            KeyCode::Esc => false,
            _ => return Vec::new(),
        };
        self.modal = None;
        match (prompt, reconnect) {
            (McpReconnectPrompt::Force, true) => self.restart_server_for_mcp_refresh(),
            (McpReconnectPrompt::Force, false) => Vec::new(),
            (McpReconnectPrompt::Disable(_), true) => {
                if !self.mcp_pending_reconnect() {
                    return Vec::new();
                }
                self.mcp_reconnect_command(false)
            }
            (McpReconnectPrompt::Disable(_), false) => {
                self.notify(
                    "MCP server changes are still pending. Run `/mcp reconnect` when ready to \
                     apply them.",
                    Severity::Information,
                    8,
                );
                Vec::new()
            }
            (McpReconnectPrompt::Login(server), true) => {
                let name = py_repr(&server);
                if self.agent_running {
                    self.mcp.pending_login_reconnect = true;
                    self.apply_optimistic_login_pending(&server);
                    self.mcp.deferred_reconnect = Some(server);
                    self.notify(
                        format!(
                            "Logged in to {name}. The server will reconnect once the current \
                             task completes."
                        ),
                        Severity::Information,
                        8,
                    );
                    return Vec::new();
                }
                self.restart_server_for_mcp_refresh()
            }
            (McpReconnectPrompt::Login(server), false) => {
                let name = py_repr(&server);
                self.mcp.pending_login_reconnect = true;
                self.apply_optimistic_login_pending(&server);
                self.notify(
                    format!("Logged in to {name}. Run `/mcp reconnect` when ready to load the new tools."),
                    Severity::Information,
                    8,
                );
                self.show_mcp_viewer()
            }
        }
    }

    /// The login task's reports.
    pub(super) fn on_mcp_login(&mut self, server: String, event: McpLoginEvent) -> Vec<Effect> {
        let glyphs = self.glyphs;
        if let McpLoginEvent::Failed(message) = event {
            self.mount(Entry::Error(format!("MCP login failed: {message}")));
            return Vec::new();
        }
        if let McpLoginEvent::Rejected(message) = event {
            self.mount(Entry::Error(message));
            return Vec::new();
        }
        if event == McpLoginEvent::Opened {
            self.mcp.login = Some(McpLogin::new(server, glyphs.ellipsis));
            return Vec::new();
        }
        let now = self.now;
        let Some(login) = &mut self.mcp.login else { return Vec::new() };
        if login.server != server || login.done.is_some() {
            return Vec::new();
        }
        match event {
            McpLoginEvent::AuthorizeUrl { url, opened_in_browser } => {
                login.authorize_url = Some(url);
                login.opened_in_browser = opened_in_browser;
                login.url_expanded = !opened_in_browser;
                login.waiting = opened_in_browser;
                if !opened_in_browser {
                    login.status =
                        format!("Open the authorization URL manually to connect {}.", login.server);
                }
                login.sync_help(&glyphs);
            }
            McpLoginEvent::Prompt(prompt) => {
                login.prompt = Some(prompt);
                login.input.clear();
            }
            McpLoginEvent::DeviceCode { verification_uri, user_code, expires_in } => {
                login.waiting = false;
                login.status =
                    format!("Visit the URL below and enter the code (expires in {expires_in}s):");
                login.append_history(format!(
                    "Device code: visit {verification_uri} and enter {user_code}"
                ));
                login.device = Some((verification_uri, user_code));
            }
            McpLoginEvent::Success(message) => {
                login.waiting = false;
                login.authorize_url = None;
                login.opened_in_browser = false;
                login.url_expanded = false;
                login.sync_help(&glyphs);
                login.status = message;
            }
            McpLoginEvent::Notice(message) => login.append_history(message),
            McpLoginEvent::Finished(result) => {
                let name = py_repr(&login.server);
                login.waiting = false;
                login.prompt = None;
                match result {
                    Ok(()) => {
                        login.done = Some(true);
                        login.authorize_url = None;
                        login.opened_in_browser = false;
                        login.url_expanded = false;
                        login.sync_help(&glyphs);
                        login.history.clear();
                        login.status =
                            format!("Logged in to {name}. Reconnect required to load new tools.");
                        login.follow_up = Some((format!("Logged in to {name}."), false));
                    }
                    Err(summary) => {
                        tracing::warn!("MCP login for {name} failed: {summary}");
                        login.done = Some(false);
                        let message = format!("Login failed: {summary}");
                        login.status = message.clone();
                        login.append_history(message);
                        login.follow_up =
                            Some((format!("MCP login for {name} failed: {summary}"), true));
                    }
                }
                login.close_at = Some(now + LOGIN_DISMISS_DELAY);
            }
            McpLoginEvent::Failed(_) | McpLoginEvent::Rejected(_) | McpLoginEvent::Opened => {}
        }
        Vec::new()
    }

    /// Closes a finished login modal once its delay passed; then Python's
    /// post-dismiss messages and the reconnect prompt.
    pub(super) fn due_mcp_login(&mut self) -> Vec<Effect> {
        let due = self.mcp.login.as_ref().and_then(|l| l.close_at).is_some_and(|at| self.now >= at);
        if !due {
            return Vec::new();
        }
        let Some(login) = self.mcp.login.take() else { return Vec::new() };
        let Some((message, error)) = login.follow_up else { return Vec::new() };
        if error {
            self.mount(Entry::Error(message));
            return Vec::new();
        }
        self.mount(Entry::App(message));
        // Python's `_prompt_mcp_reconnect`.
        if self.modal.is_some() {
            tracing::error!("Failed to mount MCP reconnect prompt for '{}'", login.server);
            self.modal = None;
        }
        self.modal = Some(Modal::McpReconnect(McpReconnectPrompt::Login(login.server)));
        Vec::new()
    }

    /// The login modal's keys.
    pub(super) fn mcp_login_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let glyphs = self.glyphs;
        let Some(login) = &mut self.mcp.login else { return Vec::new() };
        if login.done.is_some() {
            return Vec::new();
        }
        match key.code {
            KeyCode::Esc => {
                // Python's `action_cancel`: the worker reports the cancel.
                let name = py_repr(&login.server);
                self.mcp.login = None;
                self.mount(Entry::App(format!("MCP login for {name} cancelled.")));
                return vec![Effect::McpLoginCancel];
            }
            KeyCode::Enter if login.prompt.is_some() => {
                let text = std::mem::take(&mut login.input);
                login.prompt = None;
                return vec![Effect::McpLoginInput(text)];
            }
            KeyCode::Enter => {
                if login.authorize_url.is_some() && login.opened_in_browser {
                    login.url_expanded = !login.url_expanded;
                    login.sync_help(&glyphs);
                }
            }
            KeyCode::Backspace if login.prompt.is_some() => {
                login.input.pop();
            }
            KeyCode::Char(c)
                if login.prompt.is_some() && !key.modifiers.contains(KeyModifiers::CONTROL) =>
            {
                login.input.push(c);
            }
            _ => {}
        }
        Vec::new()
    }

    /// Pasted text into the login prompt.
    pub(super) fn mcp_login_paste(&mut self, text: &str) {
        if let Some(login) = &mut self.mcp.login
            && login.prompt.is_some()
        {
            login.input.push_str(&text.replace(['\r', '\n'], ""));
        }
    }
}

/// The `/mcp` session state of the app.
#[derive(Debug, Clone, Default)]
pub struct McpState {
    /// Python's `_pending_mcp_login_reconnect`.
    pub pending_login_reconnect: bool,
    /// Python's `_pending_mcp_disable_reconnect_servers`.
    pub pending_disable: BTreeSet<String>,
    /// Python's `_mcp_optimistic_original_server_info`.
    pub optimistic_original: std::collections::HashMap<String, McpServerInfo>,
    /// Python's `_mcp_viewer_disable_toggled`.
    pub viewer_disable_toggled: bool,
    /// Python's `MCPLoginScreen`.
    pub login: Option<McpLogin>,
    /// Python's deferred `mcp_reconnect`.
    pub deferred_reconnect: Option<String>,
}
