//! `/plugins`: Python's `PluginManagerScreen` and the app's
//! `_show_plugin_manager`, plus the session's plugin auto-update worker
//! (`_start_plugin_auto_update`).

use std::collections::{BTreeSet, HashMap};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::{App, Effect, Entry, Modal, Severity};
use crate::plugin_manager::{
    CopyGlyphs, ManagerState, MarketplaceRow, PluginRow, StyledLine, Tone,
    installed_plugin_details_content, marketplace_details_content, marketplace_label,
    marketplace_removal_content, plugin_details_content, plugin_prompt,
};
use crate::tui::input::InputMode;

/// Python's `_PLUGIN_RELOAD_REMINDER`.
pub const PLUGIN_RELOAD_REMINDER: &str = "Plugin changes are pending. Run /reload when ready.";
/// Python's `_PLUGIN_RELOAD_CHECK_FAILED`.
pub const PLUGIN_RELOAD_CHECK_FAILED: &str = "Couldn't check plugin state. Run /reload to be safe.";
/// Python's `_DIVIDER_FALLBACK_WIDTH`.
pub const DIVIDER_FALLBACK_WIDTH: usize = 72;

/// Python's `PluginTab`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PluginTab {
    /// "Plugins".
    Discover,
    /// "Installed".
    Installed,
    /// "Marketplaces".
    Marketplaces,
    /// "Errors".
    Errors,
    /// "Settings".
    Settings,
}

impl PluginTab {
    /// Python's `_tabs`.
    pub const ALL: [Self; 5] =
        [Self::Discover, Self::Installed, Self::Marketplaces, Self::Errors, Self::Settings];

    /// Python's `TAB_LABELS`.
    pub fn label(self) -> &'static str {
        match self {
            Self::Discover => "Plugins",
            Self::Installed => "Installed",
            Self::Marketplaces => "Marketplaces",
            Self::Errors => "Errors",
            Self::Settings => "Settings",
        }
    }

    fn index(self) -> usize {
        Self::ALL.iter().position(|t| *t == self).unwrap_or_default()
    }
}

/// Python's `PluginManagerView`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PluginView {
    /// The tab's list.
    List,
    /// The marketplace source input.
    AddMarketplace,
    /// An available plugin.
    PluginDetails,
    /// An installed plugin.
    InstalledDetails,
    /// A marketplace.
    MarketplaceDetails,
    /// The marketplace removal confirmation.
    ConfirmRemoveMarketplace,
}

/// Python's `PluginClosePhase`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClosePhase {
    /// Browsing.
    Browsing,
    /// The close check runs.
    Checking,
    /// "Reload plugins?".
    ReloadPrompt,
}

/// One option of the list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginOption {
    /// Python's option id.
    pub id: String,
    /// Not selectable.
    pub disabled: bool,
    /// The label lines.
    pub lines: Vec<StyledLine>,
}

impl PluginOption {
    fn new(id: impl Into<String>, lines: Vec<StyledLine>) -> Self {
        Self { id: id.into(), disabled: false, lines }
    }

    fn text(id: impl Into<String>, text: impl Into<String>) -> Self {
        Self::new(id, vec![vec![(text.into(), Tone::Plain)]])
    }

    fn disabled(mut self) -> Self {
        self.disabled = true;
        self
    }
}

/// A plugin operation the runtime performs off the UI thread.
#[derive(Debug, Clone, PartialEq)]
pub enum PluginOp {
    /// The open: baseline snapshot, then the state.
    Open,
    /// Python's `_refresh_state`.
    Refresh {
        /// Python's `clear_search`.
        clear_search: bool,
    },
    /// Python's `_inspect_plugin`.
    Inspect(PluginRow),
    /// Python's `install_plugin`.
    Install(PluginRow),
    /// Python's `reinstall_plugin`.
    Reinstall(PluginRow),
    /// Python's `set_installed_plugin_enabled` (the flip).
    ToggleEnabled(PluginRow),
    /// Python's `update_plugins([id])`.
    Update(PluginRow),
    /// Python's `uninstall_plugin`.
    Uninstall(PluginRow),
    /// Python's `remove_marketplace`.
    RemoveMarketplace(MarketplaceRow),
    /// Python's `add_marketplace_source`.
    AddMarketplace(String),
    /// Python's `_save_toml_field("plugins", "auto_update", ...)`.
    SaveAutoUpdate(bool),
    /// Python's `_check_plugin_manager_changes`.
    CloseCheck,
    /// Python's `_auto_update_plugins`.
    AutoUpdate,
}

/// What a plugin operation reports.
#[derive(Debug, Clone, PartialEq)]
pub enum PluginEvent {
    /// The state (and the auto-update setting with its source).
    Loaded {
        /// The rows.
        state: Box<ManagerState>,
        /// Python's `plugin_auto_update_setting`.
        auto_update: (bool, String),
        /// The search query was cleared.
        clear_search: bool,
    },
    /// An inspection ended.
    Inspected {
        /// The plugin.
        plugin_id: String,
        /// The inspected row or the error.
        result: Result<Box<PluginRow>, String>,
    },
    /// A mutation ended: the row's operation and its error.
    Done {
        /// The operation.
        op: Box<PluginOp>,
        /// `Ok(detail)`: for an install, whether an MCP login is needed;
        /// for a removal, whether it was removed; for an update, the
        /// message; for an added marketplace, `name (n plugin(s))`.
        result: Result<String, String>,
    },
    /// The close check: whether a reload is needed (`None`: unknown).
    CloseChecked(Option<bool>),
    /// The auto-update worker's toasts.
    AutoUpdated(Vec<String>),
}

/// Python's `PluginManagerScreen`.
#[derive(Debug, Clone, PartialEq)]
pub struct PluginManager {
    /// The tab.
    pub tab: PluginTab,
    /// The view.
    pub mode: PluginView,
    /// The close sequence.
    pub close_phase: ClosePhase,
    /// The rows.
    pub state: ManagerState,
    /// The status line.
    pub status: Option<String>,
    /// The error line.
    pub error: Option<String>,
    /// The plugin of a details view.
    pub selected_plugin: Option<PluginRow>,
    /// Inspected previews.
    pub previews: HashMap<String, PluginRow>,
    /// Plugins being inspected.
    pub inspecting: BTreeSet<String>,
    /// The marketplace of a details view.
    pub selected_marketplace: Option<MarketplaceRow>,
    /// An add is in flight.
    pub adding_marketplace: bool,
    /// The search text.
    pub search_query: String,
    /// The search input has focus.
    pub search_focused: bool,
    /// The marketplace source input.
    pub source_input: String,
    /// Python's `_auto_update_enabled`.
    pub auto_update_enabled: bool,
    /// Python's `_auto_update_source`.
    pub auto_update_source: String,
    /// The highlighted option.
    pub highlighted: Option<usize>,
    /// The option list's width, for dividers.
    pub divider_width: usize,
}

impl PluginManager {
    fn new() -> Self {
        Self {
            tab: PluginTab::Discover,
            mode: PluginView::List,
            close_phase: ClosePhase::Browsing,
            state: ManagerState::default(),
            status: Some("Loading plugins...".into()),
            error: None,
            selected_plugin: None,
            previews: HashMap::new(),
            inspecting: BTreeSet::new(),
            selected_marketplace: None,
            adding_marketplace: false,
            search_query: String::new(),
            search_focused: false,
            source_input: String::new(),
            auto_update_enabled: false,
            auto_update_source: "default".into(),
            highlighted: None,
            divider_width: DIVIDER_FALLBACK_WIDTH,
        }
    }

    /// Python's `_details_mode_active`.
    pub fn details_mode_active(&self) -> bool {
        matches!(
            self.mode,
            PluginView::PluginDetails
                | PluginView::InstalledDetails
                | PluginView::MarketplaceDetails
                | PluginView::ConfirmRemoveMarketplace
        )
    }

    /// Python's `_search_available`.
    pub fn search_available(&self) -> bool {
        if self.mode != PluginView::List {
            return false;
        }
        match self.tab {
            PluginTab::Discover => {
                !self.state.marketplaces.is_empty() && !self.state.available_plugins.is_empty()
            }
            PluginTab::Installed => !self.state.installed_plugins.is_empty(),
            _ => false,
        }
    }

    /// Python's `_filtered_plugins`.
    fn filtered(&self, rows: &[PluginRow]) -> Vec<PluginRow> {
        let query = self.search_query.trim().to_lowercase();
        if query.is_empty() {
            return rows.to_vec();
        }
        rows.iter()
            .filter(|r| {
                r.plugin_id.to_lowercase().contains(&query)
                    || r.label().to_lowercase().contains(&query)
                    || r.description.to_lowercase().contains(&query)
            })
            .cloned()
            .collect()
    }

    /// Python's `_plugin_options`.
    fn plugin_options(rows: &[PluginRow], action: &str, g: CopyGlyphs) -> Vec<PluginOption> {
        let mut options = Vec::new();
        for (index, row) in rows.iter().enumerate() {
            if index > 0 {
                options.push(PluginOption::text(format!("spacer:{index}"), " ").disabled());
            }
            options.push(PluginOption::new(
                format!("{action}:{}", row.plugin_id),
                plugin_prompt(row, None, g),
            ));
        }
        options
    }

    /// Python's `_current_options` or `_active_details_options`: what the
    /// option list shows.
    pub fn options(&self, g: CopyGlyphs, box_horizontal: &str) -> Vec<PluginOption> {
        if self.details_mode_active() {
            return self.details_options(box_horizontal);
        }
        match self.tab {
            PluginTab::Discover => {
                if self.state.marketplaces.is_empty() {
                    return vec![
                        PluginOption::text(
                            "empty",
                            "No marketplaces installed. Add one to discover plugins.",
                        )
                        .disabled(),
                        PluginOption::text("add-marketplace", "+ Add marketplace"),
                    ];
                }
                if self.state.available_plugins.is_empty() {
                    return vec![PluginOption::text(
                        "empty",
                        "All available plugins are installed.",
                    )];
                }
                let rows = self.filtered(&self.state.available_plugins);
                if rows.is_empty() {
                    return vec![
                        PluginOption::text("empty", "No plugins match your search.").disabled(),
                    ];
                }
                Self::plugin_options(&rows, "detail", g)
            }
            PluginTab::Installed => {
                if self.state.installed_plugins.is_empty() {
                    return vec![PluginOption::text("empty", "No plugins installed.")];
                }
                let rows = self.filtered(&self.state.installed_plugins);
                if rows.is_empty() {
                    return vec![
                        PluginOption::text("empty", "No installed plugins match your search.")
                            .disabled(),
                    ];
                }
                Self::plugin_options(&rows, "installed", g)
            }
            PluginTab::Marketplaces => {
                let mut options = vec![PluginOption::text("add-marketplace", "+ Add marketplace")];
                if !self.state.marketplaces.is_empty() {
                    options.push(
                        PluginOption::new(
                            "marketplace-divider",
                            vec![vec![(box_horizontal.repeat(self.divider_width), Tone::Dim)]],
                        )
                        .disabled(),
                    );
                }
                for (index, row) in self.state.marketplaces.iter().enumerate() {
                    if index > 0 {
                        options.push(
                            PluginOption::text(format!("marketplace-spacer:{index}"), " ")
                                .disabled(),
                        );
                    }
                    options.push(PluginOption::new(
                        format!("marketplace:{}", row.name),
                        vec![marketplace_label(row, g)],
                    ));
                }
                options
            }
            PluginTab::Settings => {
                let label = if self.auto_update_enabled { "enabled" } else { "disabled" };
                let env_override = self.auto_update_source.starts_with("env (");
                let suffix = if env_override { " (set by environment)" } else { "" };
                let option = PluginOption::text(
                    "action:toggle-auto-update",
                    format!("Auto-update plugins: {label}{suffix}"),
                );
                vec![if env_override { option.disabled() } else { option }]
            }
            PluginTab::Errors => {
                if self.state.errors.is_empty() {
                    return vec![PluginOption::text("empty", "No plugin errors.")];
                }
                self.state.errors.iter().map(|e| PluginOption::text("empty", e.clone())).collect()
            }
        }
    }

    /// Python's `_active_details_options`.
    fn details_options(&self, box_horizontal: &str) -> Vec<PluginOption> {
        let back = |label: &str| PluginOption::text("details-back", label);
        match self.mode {
            PluginView::PluginDetails => {
                let row = self.selected_plugin.as_ref();
                let uninspected = row.is_some_and(|r| r.skill_count.is_none());
                let inspecting = row.is_some_and(|r| self.inspecting.contains(&r.plugin_id));
                let mut options = Vec::new();
                if uninspected && !inspecting {
                    options.push(PluginOption::text(
                        "action:inspect",
                        "Inspect contents (downloads source)",
                    ));
                }
                let install = PluginOption::text("action:install", "Install");
                options.push(if inspecting { install.disabled() } else { install });
                options.push(back("Back to plugin list"));
                options
            }
            PluginView::InstalledDetails if self.selected_plugin.is_some() => {
                let Some(row) = &self.selected_plugin else { return Vec::new() };
                let mut options = Vec::new();
                if row.needs_repair {
                    options.push(PluginOption::new(
                        "action:reinstall",
                        vec![vec![("Reinstall plugin".into(), Tone::Bold)]],
                    ));
                }
                if let Some(version) = &row.available_version {
                    options
                        .push(PluginOption::text("action:update", format!("Update to {version}")));
                }
                options.push(PluginOption::text(
                    "action:toggle-enabled",
                    if row.enabled { "Disable plugin" } else { "Enable plugin" },
                ));
                options.push(PluginOption::new(
                    "action:uninstall",
                    vec![vec![("Uninstall".into(), Tone::Bold)]],
                ));
                options.push(
                    PluginOption::new(
                        "details-divider",
                        vec![vec![(box_horizontal.repeat(self.divider_width), Tone::Dim)]],
                    )
                    .disabled(),
                );
                options.push(back("Back to plugin list"));
                options
            }
            PluginView::MarketplaceDetails if self.selected_marketplace.is_some() => vec![
                PluginOption::new(
                    "action:remove-marketplace",
                    vec![vec![("Remove marketplace".into(), Tone::Bold)]],
                ),
                back("Back to marketplace list"),
            ],
            PluginView::ConfirmRemoveMarketplace => {
                let Some(row) = &self.selected_marketplace else {
                    return vec![back("Back to plugin list")];
                };
                let label =
                    if row.installed_count == 1 { "installed plugin" } else { "installed plugins" };
                vec![
                    PluginOption::new(
                        "action:confirm-remove-marketplace",
                        vec![vec![(
                            format!("Remove marketplace and {} {label}", row.installed_count),
                            Tone::Bold,
                        )]],
                    ),
                    PluginOption::text("details-back", "Cancel"),
                ]
            }
            _ => vec![back("Back to plugin list")],
        }
    }

    /// The status area: details copy, or the status line.
    pub fn status_content(&self, g: CopyGlyphs, bullet: &str) -> Vec<StyledLine> {
        match (self.mode, &self.selected_plugin, &self.selected_marketplace) {
            (PluginView::PluginDetails, Some(row), _) => {
                plugin_details_content(row, self.inspecting.contains(&row.plugin_id))
            }
            (PluginView::InstalledDetails, Some(row), _) => {
                installed_plugin_details_content(row, g)
            }
            (PluginView::MarketplaceDetails, _, Some(row)) => marketplace_details_content(row),
            (PluginView::ConfirmRemoveMarketplace, _, Some(row)) => {
                marketplace_removal_content(row)
            }
            (PluginView::AddMarketplace, ..) if self.status.is_none() => format!(
                "Enter marketplace source:\n\nExamples:\n  {bullet} owner/repo (GitHub)\n  \
                 {bullet} git@github.com:owner/repo.git (SSH)\n  {bullet} \
                 https://example.com/marketplace.json\n  {bullet} ./path/to/marketplace"
            )
            .split('\n')
            .map(|l| vec![(l.to_owned(), Tone::Plain)])
            .collect(),
            _ => self
                .status
                .as_deref()
                .unwrap_or_default()
                .split('\n')
                .filter(|_| self.status.is_some())
                .map(|l| vec![(l.to_owned(), Tone::Plain)])
                .collect(),
        }
    }

    /// Python's help line for the current view.
    pub fn help(&self, glyphs: &crate::tui::glyphs::TuiGlyphs) -> String {
        let b = glyphs.bullet;
        let (up, down) = (glyphs.arrow_up, glyphs.arrow_down);
        if self.close_phase == ClosePhase::ReloadPrompt {
            return "Enter to reload, Esc for later".into();
        }
        if self.mode == PluginView::AddMarketplace {
            return format!("Enter to add {b} Esc to cancel");
        }
        if self.details_mode_active() {
            return format!("{up}/{down} select {b} Enter choose {b} Esc back");
        }
        match self.tab {
            PluginTab::Marketplaces => format!(
                "{up}/{down} select {b} Enter add/view {b} Left/Right or Tab/Shift+Tab tabs {b} \
                 Esc close"
            ),
            PluginTab::Discover | PluginTab::Installed => {
                let action = if self.tab == PluginTab::Installed {
                    "view"
                } else if self.state.marketplaces.is_empty() {
                    "add marketplace"
                } else {
                    "install"
                };
                let search =
                    if self.search_available() { format!("/ search {b} ") } else { String::new() };
                format!(
                    "{up}/{down} select {b} Enter {action} {b} {search}Left/Right or \
                     Tab/Shift+Tab tabs {b} Esc close"
                )
            }
            _ => format!("Left/Right or Tab/Shift+Tab tabs {b} Esc close"),
        }
    }

    /// Python's `_nearest_enabled_index`.
    fn nearest_enabled(options: &[PluginOption], candidate: usize) -> Option<usize> {
        if options.is_empty() {
            return None;
        }
        if !options.get(candidate)?.disabled {
            return Some(candidate);
        }
        (candidate + 1..options.len())
            .find(|i| !options[*i].disabled)
            .or_else(|| (0..candidate).rev().find(|i| !options[*i].disabled))
    }

    /// Python's `_refresh_view` highlight bookkeeping (for the options as
    /// they are now, keyed by the previous highlighted id in details).
    fn rehighlight(&mut self, g: CopyGlyphs, previous_id: Option<String>) {
        let options = self.options(g, "-");
        if options.is_empty() {
            self.highlighted = None;
            return;
        }
        let candidate = if self.details_mode_active() {
            previous_id.and_then(|id| options.iter().position(|o| o.id == id)).unwrap_or(0)
        } else {
            self.highlighted.map_or(0, |h| h.min(options.len() - 1))
        };
        self.highlighted = Self::nearest_enabled(&options, candidate);
    }
}

fn copy_glyphs(glyphs: &crate::tui::glyphs::TuiGlyphs) -> CopyGlyphs {
    CopyGlyphs {
        checkmark: glyphs.checkmark,
        separator: glyphs.separator,
        bullet: glyphs.bullet,
        error: glyphs.error,
    }
}

impl App {
    fn plugin_manager(&mut self) -> Option<&mut PluginManager> {
        match &mut self.modal {
            Some(Modal::Plugins(manager)) => Some(manager),
            _ => None,
        }
    }

    /// `/plugins`: Python's `_show_plugin_manager`.
    pub(super) fn plugins_command(&mut self, command: &str) -> Vec<Effect> {
        self.mount(Entry::User { text: command.trim().to_owned(), cancelled: false });
        if self.modal.is_some() {
            return Vec::new();
        }
        self.modal = Some(Modal::Plugins(Box::new(PluginManager::new())));
        vec![Effect::Plugins(PluginOp::Open)]
    }

    /// Re-runs the highlight after the view changed.
    fn refresh_plugin_view(&mut self) {
        let g = copy_glyphs(&self.glyphs);
        if let Some(manager) = self.plugin_manager() {
            let previous = manager
                .highlighted
                .and_then(|h| manager.options(g, "-").get(h).map(|o| o.id.clone()));
            manager.rehighlight(g, previous);
        }
    }

    /// Applies a view change, then re-highlights (Python's `_refresh_view`).
    fn with_plugin_manager(&mut self, change: impl FnOnce(&mut PluginManager)) {
        let g = copy_glyphs(&self.glyphs);
        let Some(manager) = self.plugin_manager() else { return };
        let previous =
            manager.highlighted.and_then(|h| manager.options(g, "-").get(h).map(|o| o.id.clone()));
        change(manager);
        manager.rehighlight(g, previous);
    }

    /// The manager's keys.
    pub(super) fn plugins_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let g = copy_glyphs(&self.glyphs);
        let frames = self.glyphs.spinner_frames;
        let spinner = frames[self.frame % frames.len()];
        let Some(manager) = self.plugin_manager() else { return Vec::new() };
        match manager.close_phase {
            ClosePhase::Checking => return Vec::new(),
            ClosePhase::ReloadPrompt => {
                return match key.code {
                    KeyCode::Enter => self.close_plugin_manager(Some("reload")),
                    KeyCode::Esc => self.close_plugin_manager(Some("later")),
                    _ => Vec::new(),
                };
            }
            ClosePhase::Browsing => {}
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        if manager.mode == PluginView::AddMarketplace {
            match key.code {
                KeyCode::Esc => {
                    if !manager.adding_marketplace {
                        manager.mode = PluginView::List;
                        manager.error = None;
                        self.refresh_plugin_view();
                    }
                }
                KeyCode::Enter => {
                    if manager.adding_marketplace {
                        return Vec::new();
                    }
                    let source = manager.source_input.trim().to_owned();
                    if source.is_empty() {
                        manager.error = Some("Please enter a marketplace source.".into());
                        return Vec::new();
                    }
                    manager.adding_marketplace = true;
                    manager.error = None;
                    manager.status = Some(format!("{spinner} Adding marketplace..."));
                    return vec![Effect::Plugins(PluginOp::AddMarketplace(source))];
                }
                KeyCode::Backspace if !manager.adding_marketplace => {
                    manager.source_input.pop();
                }
                KeyCode::Char(c) if !ctrl && !manager.adding_marketplace => {
                    manager.source_input.push(c);
                }
                _ => {}
            }
            return Vec::new();
        }
        let options = manager.options(g, "-");
        let step = |manager: &mut PluginManager, forward: bool| {
            // Textual's `OptionList` cursor: the next enabled option, wrapping.
            let enabled: Vec<usize> =
                (0..options.len()).filter(|i| !options[*i].disabled).collect();
            if enabled.is_empty() {
                return;
            }
            manager.highlighted = Some(
                match manager.highlighted.and_then(|h| enabled.iter().position(|i| *i == h)) {
                    Some(at) if forward => enabled[(at + 1) % enabled.len()],
                    Some(at) => enabled[(at + enabled.len() - 1) % enabled.len()],
                    None if forward => enabled[0],
                    None => enabled[enabled.len() - 1],
                },
            );
        };
        match key.code {
            KeyCode::Esc => return self.plugins_cancel(),
            KeyCode::Up => step(manager, false),
            KeyCode::Down => step(manager, true),
            KeyCode::Tab | KeyCode::BackTab | KeyCode::Left | KeyCode::Right => {
                let forward = matches!(key.code, KeyCode::Tab | KeyCode::Right);
                let arrow = matches!(key.code, KeyCode::Left | KeyCode::Right);
                // Python's `check_action`: arrows stay in a non-empty input.
                if arrow && manager.search_focused && !manager.search_query.is_empty() {
                    return Vec::new();
                }
                if manager.details_mode_active() {
                    step(manager, forward);
                    return Vec::new();
                }
                if manager.mode != PluginView::List {
                    return Vec::new();
                }
                let index = manager.tab.index();
                let len = PluginTab::ALL.len();
                let next = PluginTab::ALL
                    [if forward { (index + 1) % len } else { (index + len - 1) % len }];
                self.select_plugin_tab(next);
            }
            KeyCode::Char('/')
                if !ctrl && manager.search_available() && !manager.search_focused =>
            {
                manager.search_focused = true;
            }
            KeyCode::Enter if manager.search_focused => {
                // Python's `on_input_submitted` for the search box.
                let Some(option) = manager.highlighted.and_then(|h| options.get(h)) else {
                    return Vec::new();
                };
                if !(option.id.starts_with("detail:") || option.id.starts_with("installed:")) {
                    return Vec::new();
                }
                let id = option.id.clone();
                manager.search_focused = false;
                return self.plugin_option_selected(&id);
            }
            KeyCode::Enter => {
                let Some(option) = manager.highlighted.and_then(|h| options.get(h)) else {
                    return Vec::new();
                };
                if option.disabled {
                    return Vec::new();
                }
                let id = option.id.clone();
                return self.plugin_option_selected(&id);
            }
            KeyCode::Backspace if manager.search_focused => {
                manager.search_query.pop();
                self.refresh_plugin_view();
            }
            KeyCode::Char(c) if !ctrl && manager.search_focused => {
                manager.search_query.push(c);
                self.refresh_plugin_view();
            }
            KeyCode::Char(c) if !ctrl && c.is_alphabetic() && manager.search_available() => {
                // Python's `on_key`: a letter starts the search.
                manager.search_query.push(c);
                manager.search_focused = true;
                self.refresh_plugin_view();
            }
            _ => {}
        }
        Vec::new()
    }

    /// Pasted text into the manager's inputs.
    pub(super) fn plugins_paste(&mut self, text: &str) {
        let clean = text.replace(['\r', '\n'], "");
        let Some(manager) = self.plugin_manager() else { return };
        if manager.mode == PluginView::AddMarketplace && !manager.adding_marketplace {
            manager.source_input.push_str(&clean);
        } else if manager.search_focused {
            manager.search_query.push_str(&clean);
            self.refresh_plugin_view();
        }
    }

    /// Python's `_select_tab`.
    fn select_plugin_tab(&mut self, tab: PluginTab) {
        self.with_plugin_manager(|m| {
            if m.close_phase != ClosePhase::Browsing || m.mode == PluginView::AddMarketplace {
                return;
            }
            if m.details_mode_active() {
                m.mode = PluginView::List;
                m.selected_plugin = None;
                m.selected_marketplace = None;
            }
            if tab != m.tab {
                m.search_query.clear();
                m.search_focused = false;
            }
            m.tab = tab;
            m.error = None;
        });
    }

    /// Python's `action_cancel`.
    fn plugins_cancel(&mut self) -> Vec<Effect> {
        let Some(m) = self.plugin_manager() else { return Vec::new() };
        if m.adding_marketplace || m.close_phase == ClosePhase::Checking {
            return Vec::new();
        }
        if m.search_focused {
            if m.search_query.is_empty() {
                m.search_focused = false;
            } else {
                m.search_query.clear();
                self.refresh_plugin_view();
            }
            return Vec::new();
        }
        if m.details_mode_active() {
            let confirm = m.mode == PluginView::ConfirmRemoveMarketplace;
            self.with_plugin_manager(|m| {
                if confirm {
                    m.mode = PluginView::MarketplaceDetails;
                } else {
                    m.mode = PluginView::List;
                    m.selected_plugin = None;
                    m.selected_marketplace = None;
                }
                m.error = None;
            });
            return Vec::new();
        }
        m.close_phase = ClosePhase::Checking;
        vec![Effect::Plugins(PluginOp::CloseCheck)]
    }

    /// Python's `on_option_list_option_selected`.
    fn plugin_option_selected(&mut self, id: &str) -> Vec<Effect> {
        let offline = self.config.offline;
        let Some(m) = self.plugin_manager() else { return Vec::new() };
        if m.close_phase != ClosePhase::Browsing || id == "empty" {
            return Vec::new();
        }
        if id == "add-marketplace" {
            self.with_plugin_manager(|m| {
                m.mode = PluginView::AddMarketplace;
                m.status = None;
                m.error = None;
                m.source_input.clear();
                m.search_focused = false;
            });
            return Vec::new();
        }
        if let Some(name) = id.strip_prefix("marketplace:") {
            let Some(row) = m.state.marketplaces.iter().find(|r| r.name == name).cloned() else {
                return Vec::new();
            };
            self.with_plugin_manager(|m| {
                m.selected_marketplace = Some(row);
                m.selected_plugin = None;
                m.mode = PluginView::MarketplaceDetails;
                m.status = None;
                m.error = None;
            });
            return Vec::new();
        }
        if let Some(plugin_id) = id.strip_prefix("detail:") {
            let Some(row) = find_available(m, plugin_id) else { return Vec::new() };
            let mut effects = Vec::new();
            self.with_plugin_manager(|m| {
                m.selected_plugin = Some(row.clone());
                m.mode = PluginView::PluginDetails;
                m.error = None;
                if row.skill_count.is_none() && !offline {
                    effects = start_inspection(m, &row);
                }
            });
            return effects;
        }
        if let Some(plugin_id) = id.strip_prefix("installed:") {
            let Some(row) =
                m.state.installed_plugins.iter().find(|r| r.plugin_id == plugin_id).cloned()
            else {
                return Vec::new();
            };
            self.with_plugin_manager(|m| {
                m.selected_plugin = Some(row);
                m.mode = PluginView::InstalledDetails;
                m.error = None;
                m.status = None;
            });
            return Vec::new();
        }
        let selected = m.selected_plugin.clone();
        match id {
            "action:toggle-auto-update" => {
                vec![Effect::Plugins(PluginOp::SaveAutoUpdate(!m.auto_update_enabled))]
            }
            "action:inspect" => match selected {
                Some(row) => start_inspection(m, &row),
                None => Vec::new(),
            },
            "action:install" => match selected {
                Some(row) if !m.inspecting.contains(&row.plugin_id) => {
                    vec![Effect::Plugins(PluginOp::Install(row))]
                }
                _ => Vec::new(),
            },
            "action:reinstall" => selected
                .map_or_else(Vec::new, |row| vec![Effect::Plugins(PluginOp::Reinstall(row))]),
            "action:toggle-enabled" => selected
                .map_or_else(Vec::new, |row| vec![Effect::Plugins(PluginOp::ToggleEnabled(row))]),
            "action:uninstall" => selected
                .map_or_else(Vec::new, |row| vec![Effect::Plugins(PluginOp::Uninstall(row))]),
            "action:update" => {
                let Some(row) = selected else { return Vec::new() };
                m.status = Some(format!("Updating {}...", row.label()));
                m.error = None;
                vec![Effect::Plugins(PluginOp::Update(row))]
            }
            "action:remove-marketplace" => {
                self.with_plugin_manager(|m| {
                    m.mode = PluginView::ConfirmRemoveMarketplace;
                    m.error = None;
                });
                Vec::new()
            }
            "action:confirm-remove-marketplace" => {
                let Some(row) = m.selected_marketplace.clone() else { return Vec::new() };
                m.status = Some(format!("Removing marketplace {}...", row.name));
                m.error = None;
                vec![Effect::Plugins(PluginOp::RemoveMarketplace(row))]
            }
            "details-back" => {
                self.with_plugin_manager(|m| {
                    m.mode = if m.mode == PluginView::ConfirmRemoveMarketplace {
                        PluginView::MarketplaceDetails
                    } else {
                        PluginView::List
                    };
                    m.selected_plugin = None;
                    if m.mode == PluginView::List {
                        m.selected_marketplace = None;
                    }
                });
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    /// Python's dismiss callbacks: `reload`, `later` or `check_failed`.
    fn close_plugin_manager(&mut self, action: Option<&str>) -> Vec<Effect> {
        if matches!(self.modal, Some(Modal::Plugins(_))) {
            self.modal = None;
        }
        match action {
            Some("reload") => self.submit("/reload".into(), InputMode::Command),
            Some("later") => {
                self.mount(Entry::App(PLUGIN_RELOAD_REMINDER.into()));
                Vec::new()
            }
            Some("check_failed") => {
                self.mount(Entry::App(PLUGIN_RELOAD_CHECK_FAILED.into()));
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    /// The plugin operations' reports.
    pub(super) fn on_plugin_event(&mut self, event: PluginEvent) -> Vec<Effect> {
        if let PluginEvent::AutoUpdated(messages) = event {
            for message in messages {
                self.notify(message, Severity::Information, 10);
            }
            return Vec::new();
        }
        if self.plugin_manager().is_none() {
            return Vec::new();
        }
        match event {
            PluginEvent::Loaded { state, auto_update, clear_search } => {
                self.with_plugin_manager(|m| {
                    if clear_search {
                        m.search_query.clear();
                        m.previews.clear();
                    }
                    m.state = *state;
                    (m.auto_update_enabled, m.auto_update_source) = auto_update;
                    if let Some(selected) = &m.selected_plugin {
                        let id = selected.plugin_id.clone();
                        m.selected_plugin = m
                            .state
                            .installed_plugins
                            .iter()
                            .find(|r| r.plugin_id == id)
                            .cloned()
                            .or_else(|| find_available(m, &id));
                    }
                    if let Some(selected) = &m.selected_marketplace {
                        let name = selected.name.clone();
                        m.selected_marketplace =
                            m.state.marketplaces.iter().find(|r| r.name == name).cloned();
                    }
                    if m.status.as_deref() == Some("Loading plugins...") {
                        m.status = None;
                    }
                });
                Vec::new()
            }
            PluginEvent::Inspected { plugin_id, result } => {
                self.with_plugin_manager(|m| {
                    m.inspecting.remove(&plugin_id);
                    let error = match result {
                        Ok(row) => {
                            m.previews.insert(plugin_id.clone(), *row);
                            None
                        }
                        Err(error) => {
                            tracing::debug!("{error}");
                            Some(error)
                        }
                    };
                    if m.close_phase == ClosePhase::Browsing
                        && m.mode == PluginView::PluginDetails
                        && m.selected_plugin.as_ref().is_some_and(|r| r.plugin_id == plugin_id)
                    {
                        if let Some(preview) = m.previews.get(&plugin_id) {
                            m.selected_plugin = Some(preview.clone());
                        }
                        m.error = error;
                    }
                });
                Vec::new()
            }
            PluginEvent::Done { op, result } => self.on_plugin_done(*op, result),
            PluginEvent::CloseChecked(required) => {
                let Some(m) = self.plugin_manager() else { return Vec::new() };
                match required {
                    None => self.close_plugin_manager(Some("check_failed")),
                    Some(false) => self.close_plugin_manager(None),
                    Some(true) => {
                        m.close_phase = ClosePhase::ReloadPrompt;
                        Vec::new()
                    }
                }
            }
            PluginEvent::AutoUpdated(_) => Vec::new(),
        }
    }

    /// A mutation's tail: Python's status/error copy, then the refresh.
    fn on_plugin_done(&mut self, op: PluginOp, result: Result<String, String>) -> Vec<Effect> {
        let refresh = vec![Effect::Plugins(PluginOp::Refresh { clear_search: true })];
        let mut toast = None;
        let mut auto_update_enabled = false;
        let mut effects = Vec::new();
        self.with_plugin_manager(|m| {
            let fail = |m: &mut PluginManager, error: String| {
                m.error = Some(error);
                m.status = None;
            };
            match (op, result) {
                (PluginOp::Install(row), Ok(needs_login)) => {
                    let label = row.label();
                    toast = Some(format!("Installed {label}"));
                    m.mode = PluginView::List;
                    m.tab = PluginTab::Installed;
                    m.selected_plugin = None;
                    let mut status = format!("Installed {label}. Run /reload to activate.");
                    if needs_login == "true" {
                        status.push_str(&format!(" After reload, sign in to {label} via /mcp."));
                    }
                    m.status = Some(status);
                    m.error = None;
                    effects.clone_from(&refresh);
                }
                (PluginOp::Install(_), Err(error)) => fail(m, error),
                (PluginOp::Reinstall(row), Ok(_)) => {
                    let label = row.label();
                    let hint = if row.enabled { " Run /reload to activate." } else { "" };
                    toast = Some(format!("Reinstalled {label}"));
                    m.mode = PluginView::List;
                    m.tab = PluginTab::Installed;
                    m.selected_plugin = None;
                    m.status = Some(format!("Reinstalled {label}.{hint}"));
                    m.error = None;
                    effects.clone_from(&refresh);
                }
                (PluginOp::Reinstall(_), Err(error)) => {
                    fail(m, format!("Could not reinstall plugin: {error}"));
                }
                (PluginOp::ToggleEnabled(row), Ok(_)) => {
                    let label = row.label();
                    m.status = Some(if row.enabled {
                        format!("Disabled {label}. Run /reload to unload.")
                    } else {
                        m.tab = PluginTab::Installed;
                        format!("Enabled {label}. Run /reload to activate.")
                    });
                    m.mode = PluginView::List;
                    m.selected_plugin = None;
                    m.error = None;
                    effects.clone_from(&refresh);
                }
                (PluginOp::ToggleEnabled(_), Err(error)) => {
                    fail(m, format!("Could not update plugin state: {error}"));
                }
                (PluginOp::Update(_), Ok(message)) => {
                    m.mode = PluginView::List;
                    m.selected_plugin = None;
                    m.status = Some(message);
                    effects.clone_from(&refresh);
                }
                (PluginOp::Update(_), Err(error)) => fail(m, error),
                (PluginOp::Uninstall(row), Ok(_)) => {
                    m.mode = PluginView::List;
                    m.selected_plugin = None;
                    let hint = if row.enabled { " Run /reload to unload." } else { "" };
                    m.status = Some(format!("Uninstalled {}.{hint}", row.label()));
                    m.error = None;
                    effects.clone_from(&refresh);
                }
                (PluginOp::Uninstall(_), Err(error)) => {
                    fail(m, format!("Could not uninstall plugin: {error}"));
                }
                (PluginOp::RemoveMarketplace(row), Ok(removed)) => {
                    if removed == "false" {
                        m.status = None;
                        m.error =
                            Some(format!("Marketplace {} is no longer configured.", row.name));
                    } else {
                        let label = if row.installed_count == 1 { "plugin" } else { "plugins" };
                        m.mode = PluginView::List;
                        m.tab = PluginTab::Marketplaces;
                        m.selected_marketplace = None;
                        m.status = Some(format!(
                            "Removed marketplace {} and uninstalled {} {label}.",
                            row.name, row.installed_count
                        ));
                        m.error = None;
                    }
                    effects.clone_from(&refresh);
                }
                (PluginOp::RemoveMarketplace(_), Err(error)) => {
                    m.status = None;
                    m.error = Some(format!("Could not remove marketplace: {error}"));
                }
                (PluginOp::AddMarketplace(_), Ok(summary)) => {
                    m.mode = PluginView::List;
                    m.tab = PluginTab::Discover;
                    m.status = Some(format!("Added marketplace {summary}."));
                    m.error = None;
                    m.adding_marketplace = false;
                    effects.clone_from(&refresh);
                }
                (PluginOp::AddMarketplace(_), Err(error)) => {
                    m.adding_marketplace = false;
                    m.status = None;
                    m.error = Some(format!("Could not add marketplace: {error}"));
                }
                (PluginOp::SaveAutoUpdate(enabled), Ok(_)) => {
                    m.auto_update_enabled = enabled;
                    m.auto_update_source = "config.toml".into();
                    m.status = Some(format!(
                        "Plugin auto-updates {}.",
                        if enabled { "enabled" } else { "disabled" }
                    ));
                    m.error = None;
                    auto_update_enabled = enabled;
                }
                (PluginOp::SaveAutoUpdate(_), Err(_)) => {
                    m.error = Some("Could not save the plugin auto-update setting.".into());
                    m.status = None;
                }
                _ => {}
            }
        });
        if let Some(toast) = toast {
            self.notify(toast, Severity::Information, 5);
        }
        // Python's `on_auto_update_enabled`, wired only once the worker ran.
        if auto_update_enabled && self.plugin_auto_update_started {
            effects.push(Effect::Plugins(PluginOp::AutoUpdate));
        }
        effects
    }

    /// Python's first-send `_start_plugin_auto_update`.
    pub(super) fn maybe_start_plugin_auto_update(&mut self) -> Option<Effect> {
        if self.plugin_auto_update_started {
            return None;
        }
        self.plugin_auto_update_started = true;
        Some(Effect::Plugins(PluginOp::AutoUpdate))
    }
}

/// Python's `_find_available_plugin`.
fn find_available(m: &PluginManager, plugin_id: &str) -> Option<PluginRow> {
    m.state
        .available_plugins
        .iter()
        .find(|r| r.plugin_id == plugin_id)
        .map(|r| m.previews.get(plugin_id).cloned().unwrap_or_else(|| r.clone()))
}

/// Python's `_start_plugin_inspection`.
fn start_inspection(m: &mut PluginManager, row: &PluginRow) -> Vec<Effect> {
    if !m.inspecting.insert(row.plugin_id.clone()) {
        return Vec::new();
    }
    m.error = None;
    vec![Effect::Plugins(PluginOp::Inspect(row.clone()))]
}

/// Python's `_auto_update_plugins` toasts for a check result.
pub fn auto_update_messages(
    result: &crate::skills::plugins::PluginUpdateResult,
    arrow: &str,
) -> Vec<String> {
    let mut messages = Vec::new();
    if !result.updated.is_empty() {
        let names: Vec<&str> = result
            .updated
            .iter()
            .map(|u| u.plugin_id.rsplit_once('@').map_or(u.plugin_id.as_str(), |(n, _)| n))
            .collect();
        let noun = if names.len() == 1 { "Plugin" } else { "Plugins" };
        let display =
            if names.len() > 2 { format!("{} plugins", names.len()) } else { names.join(" and ") };
        messages.push(format!("{noun} updated: {display}. Run /reload to apply."));
    }
    if !result.newly_available.is_empty() {
        messages.push(crate::skills::plugins::discovery::available_updates_message(
            &result.newly_available,
            arrow,
        ));
    }
    messages
}
