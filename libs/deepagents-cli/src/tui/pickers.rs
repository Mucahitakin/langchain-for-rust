//! The thread and model pickers, Python's `ThreadSelectorScreen`
//! (`tui/widgets/thread_selector.py`) and `ModelSelectorScreen`
//! (`tui/widgets/model_selector.py`).

use chrono::Local;
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph, Widget, Wrap};

use crate::threads::{ThreadInfo, format_path, format_relative_timestamp, format_timestamp};
use crate::tui::glyphs::TuiGlyphs;
use crate::tui::input::Editor;
use crate::tui::text::{truncate_cells, width};
use crate::tui::theme;

/// What a picker key did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PickerOutcome {
    /// Nothing for the app.
    None,
    /// Close the picker.
    Close,
    /// Resume this thread.
    Thread(String),
    /// Delete this thread.
    DeleteThread(String),
    /// Copy this text.
    Copy(String),
    /// Switch to this model.
    Model(String),
    /// Save (or clear) the default model.
    DefaultModel(Option<String>),
}

const COLUMNS: [(&str, &str, Option<usize>); 9] = [
    ("thread_id", "Thread ID", Some(10)),
    ("thread_name", "Name", None),
    ("agent_name", "Agent", Some(12)),
    ("messages", "# msg", Some(8)),
    ("created_at", "Created", None),
    ("updated_at", "Updated", None),
    ("git_branch", "Branch", Some(16)),
    ("cwd", "Location", None),
    ("initial_prompt", "Prompt", None),
];
const DEFAULT_VISIBLE: [&str; 5] =
    ["thread_name", "messages", "created_at", "updated_at", "initial_prompt"];

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Python's `ThreadSelectorScreen`.
#[derive(Debug)]
pub struct ThreadPicker {
    current: String,
    cwd: String,
    threads: Option<Vec<ThreadInfo>>,
    /// The search text.
    pub filter: Editor,
    selected: usize,
    /// The thread awaiting delete confirmation.
    pub confirm_delete: Option<String>,
    /// Only threads of the working directory.
    pub scope_cwd: bool,
    /// Sort by update time (else creation).
    pub sort_by_updated: bool,
    relative_time: bool,
    glyphs: TuiGlyphs,
}

impl ThreadPicker {
    /// A picker; `cached` shows while the list loads.
    pub fn new(current: String, cwd: String, cached: Vec<ThreadInfo>, glyphs: TuiGlyphs) -> Self {
        Self {
            current,
            cwd,
            threads: (!cached.is_empty()).then_some(cached),
            filter: Editor::default(),
            selected: 0,
            confirm_delete: None,
            scope_cwd: true,
            sort_by_updated: true,
            relative_time: true,
            glyphs,
        }
    }

    /// The loaded threads.
    pub fn set_threads(&mut self, threads: Vec<ThreadInfo>) {
        self.threads = Some(threads);
        let current = self.current.clone();
        if let Some(index) = self.filtered().iter().position(|t| t.thread_id == current) {
            self.selected = index;
        }
        self.clamp();
    }

    /// Drops a deleted thread.
    pub fn remove(&mut self, id: &str) {
        if let Some(threads) = &mut self.threads {
            threads.retain(|t| t.thread_id != id);
        }
        self.confirm_delete = None;
        self.clamp();
    }

    fn clamp(&mut self) {
        let n = self.filtered().len();
        if self.selected >= n {
            self.selected = n.saturating_sub(1);
        }
    }

    fn search_text(thread: &ThreadInfo) -> String {
        let cwd = thread.cwd.clone().unwrap_or_default();
        let text = [
            thread.thread_name.clone().unwrap_or_default(),
            thread.thread_id.clone(),
            thread.agent_name.clone().unwrap_or_default(),
            thread.git_branch.clone().unwrap_or_default(),
            cwd.clone(),
            thread.initial_prompt.clone().unwrap_or_default(),
        ]
        .join(" ");
        text.to_lowercase()
    }

    fn is_subsequence(needle: &str, hay: &str) -> bool {
        let mut chars = hay.chars();
        needle.chars().all(|c| chars.any(|h| h == c))
    }

    /// Threads shown, Python's `_compute_filtered`.
    pub fn filtered(&self) -> Vec<&ThreadInfo> {
        let Some(threads) = &self.threads else { return Vec::new() };
        let key = |t: &ThreadInfo| {
            if self.sort_by_updated {
                t.updated_at.clone().unwrap_or_default()
            } else {
                t.created_at.clone().unwrap_or_default()
            }
        };
        let mut list: Vec<&ThreadInfo> = threads
            .iter()
            .filter(|t| !self.scope_cwd || t.cwd.as_deref() == Some(self.cwd.as_str()))
            .collect();
        let query = self.filter.text().to_lowercase();
        let tokens: Vec<&str> = query.split_whitespace().collect();
        if !tokens.is_empty() {
            list.retain(|t| {
                let text = Self::search_text(t);
                tokens.iter().all(|token| Self::is_subsequence(token, &text))
            });
        }
        list.sort_by_key(|t| std::cmp::Reverse(key(t)));
        list
    }

    /// The highlighted thread.
    pub fn selected_id(&self) -> Option<String> {
        self.filtered().get(self.selected).map(|t| t.thread_id.clone())
    }

    /// Handles a key.
    pub fn on_key(&mut self, key: KeyEvent) -> PickerOutcome {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        if let Some(id) = self.confirm_delete.clone() {
            if key.code == KeyCode::Enter {
                return PickerOutcome::DeleteThread(id);
            }
            return PickerOutcome::None;
        }
        let n = self.filtered().len();
        match key.code {
            KeyCode::Up => self.selected = self.selected.saturating_sub(1),
            KeyCode::Down => {
                if self.selected + 1 < n {
                    self.selected += 1;
                }
            }
            KeyCode::PageUp => self.selected = self.selected.saturating_sub(10),
            KeyCode::PageDown => self.selected = (self.selected + 10).min(n.saturating_sub(1)),
            KeyCode::Enter => {
                return match self.selected_id() {
                    Some(id) => PickerOutcome::Thread(id),
                    None => PickerOutcome::None,
                };
            }
            KeyCode::Char('d') if ctrl => {
                if let Some(id) = self.selected_id() {
                    self.confirm_delete = Some(id);
                }
            }
            KeyCode::Tab => {
                self.scope_cwd = !self.scope_cwd;
                self.selected = 0;
            }
            KeyCode::BackTab => self.sort_by_updated = !self.sort_by_updated,
            KeyCode::Backspace => {
                self.filter.backspace();
                self.selected = 0;
            }
            KeyCode::Left => self.filter.left(),
            KeyCode::Right => self.filter.right(),
            KeyCode::Char(c) if !ctrl => {
                self.filter.insert(&c.to_string());
                self.selected = 0;
            }
            _ => {}
        }
        PickerOutcome::None
    }

    fn column_value(&self, thread: &ThreadInfo, key: &str) -> String {
        let fmt = |iso: Option<&str>| {
            if self.relative_time {
                format_relative_timestamp(iso, Local::now())
            } else {
                format_timestamp(iso)
            }
        };
        match key {
            "thread_id" => thread.thread_id.replace('-', ""),
            "thread_name" => collapse_whitespace(thread.thread_name.as_deref().unwrap_or_default()),
            "agent_name" => thread.agent_name.clone().unwrap_or_else(|| "(unknown)".into()),
            "messages" => thread.message_count.to_string(),
            "created_at" => fmt(thread.created_at.as_deref()),
            "updated_at" => fmt(thread.updated_at.as_deref()),
            "git_branch" => thread.git_branch.clone().unwrap_or_default(),
            "cwd" => format_path(thread.cwd.as_deref(), dirs_home().as_deref()),
            "initial_prompt" => {
                collapse_whitespace(thread.initial_prompt.as_deref().unwrap_or_default())
            }
            _ => String::new(),
        }
    }

    /// Python's `_build_help_text`.
    pub fn help_text(&self) -> String {
        let g = &self.glyphs;
        format!(
            "{}/{} navigate {b} Enter select {b} Tab/Shift+Tab focus options {b} Ctrl+C copy ID {b} Ctrl+D delete {b} Esc cancel",
            g.arrow_up,
            g.arrow_down,
            b = g.bullet
        )
    }

    /// Draws the picker over `area`.
    pub fn render(&self, area: Rect, buf: &mut Buffer) {
        let area = centered(area, 0.9, 0.85);
        Clear.render(area, buf);
        let block = Block::default()
            .borders(Borders::ALL)
            .border_type(if self.glyphs.ascii { BorderType::Plain } else { BorderType::Rounded })
            .border_style(theme::fg(theme::primary()))
            .title(Span::styled(
                format!(" Select Thread (current: {}) ", self.current),
                theme::bold(),
            ));
        let inner = block.inner(area);
        block.render(area, buf);
        let w = usize::from(inner.width);
        let mut lines: Vec<Line<'static>> = Vec::new();
        let filter = self.filter.text();
        lines.push(if filter.is_empty() {
            Line::styled("Type to search threads...", theme::dim())
        } else {
            Line::from(format!("{filter}▏"))
        });
        let scope = if self.scope_cwd { "Current directory" } else { "All directories" };
        let sort = if self.sort_by_updated { "Updated At" } else { "Created At" };
        lines.push(Line::styled(
            format!("Show threads from: {scope}   Sort: {sort}   Show agent: All agents"),
            theme::dim(),
        ));
        lines.push(Line::from(""));
        let filtered = self.filtered();
        let visible: Vec<(&str, &str, Option<usize>)> =
            COLUMNS.iter().copied().filter(|(k, _, _)| DEFAULT_VISIBLE.contains(k)).collect();
        // Natural widths of the flexible columns, the last one takes the rest.
        let mut widths: Vec<usize> = visible
            .iter()
            .map(|(key, label, fixed)| {
                fixed.unwrap_or_else(|| {
                    filtered
                        .iter()
                        .map(|t| width(&self.column_value(t, key)))
                        .chain(std::iter::once(width(label)))
                        .max()
                        .unwrap_or(0)
                        .min(40)
                })
            })
            .collect();
        let used: usize = widths.iter().sum::<usize>() + 2 * widths.len() + 2;
        if let Some(last) = widths.last_mut() {
            *last = (*last + w.saturating_sub(used)).max(6);
        }
        let row = |cells: Vec<String>, style: Style, cursor: &str| -> Line<'static> {
            let mut text = format!("{cursor:<2}");
            for (cell, width_) in cells.iter().zip(&widths) {
                let cell = truncate_cells(cell, *width_, self.glyphs.ellipsis);
                let pad = width_.saturating_sub(width(&cell));
                text.push_str(&cell);
                text.push_str(&" ".repeat(pad + 2));
            }
            Line::styled(truncate_cells(text.trim_end(), w, ""), style)
        };
        lines.push(row(
            visible.iter().map(|(_, l, _)| (*l).to_owned()).collect(),
            theme::bold(),
            "",
        ));
        let body_height = usize::from(inner.height).saturating_sub(lines.len() + 3);
        if self.threads.is_none() {
            lines.push(Line::styled("Loading threads...", theme::dim()));
        } else if filtered.is_empty() {
            let text = if self.filter.text().is_empty() {
                "No threads found"
            } else {
                "No matching threads loaded"
            };
            lines.push(Line::styled(text, theme::dim()));
        } else {
            let start = self.selected.saturating_sub(body_height.saturating_sub(1));
            for (i, thread) in filtered.iter().enumerate().skip(start).take(body_height) {
                let selected = i == self.selected;
                let style = if selected {
                    Style::default()
                        .bg(theme::primary())
                        .fg(ratatui::style::Color::Black)
                        .add_modifier(Modifier::BOLD)
                } else if thread.thread_id == self.current {
                    theme::fg(theme::primary())
                } else {
                    Style::default()
                };
                let cells = visible.iter().map(|(k, _, _)| self.column_value(thread, k)).collect();
                lines.push(row(cells, style, if selected { self.glyphs.cursor } else { "" }));
            }
        }
        let help_y = inner.y + inner.height.saturating_sub(2);
        Paragraph::new(lines).render(Rect { height: inner.height.saturating_sub(2), ..inner }, buf);
        let help = match &self.confirm_delete {
            Some(id) => Line::from(vec![
                Span::styled(
                    format!("Delete thread {id}? "),
                    theme::fg(theme::error()).add_modifier(Modifier::BOLD),
                ),
                Span::styled("Enter to confirm, Esc to cancel", theme::dim()),
            ]),
            None => Line::styled(self.help_text(), theme::dim()),
        };
        Paragraph::new(help)
            .wrap(Wrap { trim: true })
            .render(Rect { y: help_y, height: 2, ..inner }, buf);
    }
}

fn dirs_home() -> Option<std::path::PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(std::path::PathBuf::from)
}

/// A rectangle of the given share of `area`, centered.
pub fn centered(area: Rect, w: f32, h: f32) -> Rect {
    // Rounding display sizes; the values are small.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
    let (width, height) = ((f32::from(area.width) * w) as u16, (f32::from(area.height) * h) as u16);
    let width = width.max(20).min(area.width);
    let height = height.max(8).min(area.height);
    Rect {
        x: area.x + (area.width - width) / 2,
        y: area.y + (area.height - height) / 2,
        width,
        height,
    }
}

/// Python's `_RECOMMENDED_MODELS`.
pub const RECOMMENDED_MODELS: &[(&str, &str)] = &[
    ("anthropic:claude-fable-5-2", "Claude Fable 5.2"),
    ("anthropic:claude-opus-5-5", "Claude Opus 5.5"),
    ("anthropic:claude-sonnet-5-5", "Claude Sonnet 5.5"),
    ("baseten:deepseek-ai/DeepSeek-V4.1-Flash-1017", "DeepSeek V4.1 Flash 1017"),
    ("baseten:meta-models/muse-spark-open", "Muse Spark Open"),
    ("baseten:moonshotai/Kimi-K3.1-Pro", "Kimi K3.1 Pro"),
    ("baseten:nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B", "Nemotron 3.5 Super VL 120B A12B"),
    ("baseten:zai-org/GLM-5.3", "GLM 5.3"),
    ("baseten:zai-org/GLM-5.3-Flash", "GLM 5.3 Flash"),
    ("fireworks:accounts/fireworks/models/deepseek-v4p1-flash-1017", "DeepSeek V4.1 Flash 1017"),
    ("fireworks:accounts/fireworks/models/glm-5p3", "GLM 5.3"),
    ("fireworks:accounts/fireworks/models/glm-5p3-flash", "GLM 5.3 Flash"),
    ("fireworks:accounts/fireworks/models/kimi-k3p1-pro", "Kimi K3.1 Pro"),
    ("fireworks:accounts/fireworks/models/minimax-m3p1-flash", "MiniMax M3.1 Flash"),
    ("fireworks:accounts/fireworks/models/muse-spark-open", "Muse Spark Open"),
    ("fireworks:accounts/fireworks/models/qwen3p8-max", "Qwen 3.8 Max"),
    ("google_genai:gemini-4-carbon", "Gemini 4 Carbon"),
    ("google_genai:gemini-4-hydrogen", "Gemini 4 Hydrogen"),
    ("google_genai:gemini-4-neon", "Gemini 4 Neon"),
    ("meta:muse-spark-1.3", "Muse Spark 1.3"),
    ("ollama:deepseek-v4-pro:0813-cloud", "DeepSeek V4 Pro 0813"),
    ("ollama:deepseek-v4.1-flash:1017-cloud", "DeepSeek V4.1 Flash 1017"),
    ("ollama:glm-5.3-flash:cloud", "GLM 5.3 Flash"),
    ("ollama:glm-5.3:cloud", "GLM 5.3"),
    ("ollama:minimax-m3.1-flash:cloud", "MiniMax M3.1 Flash"),
    ("ollama:mistral-large-4:cloud", "Mistral Large 4"),
    ("ollama:muse-spark-open:cloud", "Muse Spark Open"),
    ("openai:gpt-6-astra", "GPT-6 Astra"),
    ("openai:gpt-6-luna", "GPT-6 Luna"),
    ("openai:gpt-6.1-sol", "GPT-6.1 Sol"),
    ("openai:gpt-6.1-terra", "GPT-6.1 Terra"),
    ("openai:gpt-6.2-astra", "GPT-6.2 Astra"),
    ("openai:gpt-6.2-sol", "GPT-6.2 Sol"),
    ("openai_codex:gpt-6-astra", "GPT-6 Astra"),
    ("openai_codex:gpt-6-luna", "GPT-6 Luna"),
    ("openai_codex:gpt-6.1-sol", "GPT-6.1 Sol"),
    ("openai_codex:gpt-6.1-terra", "GPT-6.1 Terra"),
    ("openai_codex:gpt-6.2-astra", "GPT-6.2 Astra"),
    ("openai_codex:gpt-6.2-sol", "GPT-6.2 Sol"),
    ("openrouter:anthropic/claude-fable-5.2", "Claude Fable 5.2"),
    ("openrouter:anthropic/claude-opus-5.5", "Claude Opus 5.5"),
    ("openrouter:anthropic/claude-sonnet-5.5", "Claude Sonnet 5.5"),
    ("openrouter:deepseek/deepseek-v4-pro-0813", "DeepSeek V4 Pro 0813"),
    ("openrouter:deepseek/deepseek-v4.1-flash-1017", "DeepSeek V4.1 Flash 1017"),
    ("openrouter:google/gemini-4-carbon", "Gemini 4 Carbon"),
    ("openrouter:google/gemini-4-hydrogen", "Gemini 4 Hydrogen"),
    ("openrouter:google/gemini-4-neon", "Gemini 4 Neon"),
    ("openrouter:meta/muse-spark-open", "Muse Spark Open"),
    ("openrouter:minimax/minimax-m3.1-flash", "MiniMax M3.1 Flash"),
    ("openrouter:mistralai/mistral-large-4-0", "Mistral Large 4"),
    ("openrouter:nvidia/nemotron-3-ultra-550b-a55b", "Nemotron 3 Ultra 550B A55B"),
    ("openrouter:qwen/qwen3.8-max-0902", "Qwen 3.8 Max"),
    ("openrouter:z-ai/glm-5.3", "GLM 5.3"),
    ("openrouter:z-ai/glm-5.3-flash", "GLM 5.3 Flash"),
    ("xai:grok-4.7", "Grok 4.7"),
];

#[derive(Debug, Clone, PartialEq, Eq)]
enum ModelRow {
    Header(String),
    Model { spec: String, provider: String, recent: bool },
}

/// Python's `ModelSelectorScreen`.
#[derive(Debug)]
pub struct ModelPicker {
    current: String,
    /// The default model.
    pub default_spec: Option<String>,
    /// The filter text.
    pub filter: Editor,
    selected: usize,
    show_specs: bool,
    recommended_only: bool,
    glyphs: TuiGlyphs,
    /// A title replacing "Select Model".
    pub title: Option<String>,
    /// The Ctrl+S footer hint (Python's `DefaultModelScope.hint`); empty
    /// for a picker without a default scope, where Ctrl+S does nothing.
    pub default_hint: &'static str,
    /// Python's `description`, shown below the title.
    pub description: Option<String>,
}

fn display_name(spec: &str) -> Option<&'static str> {
    RECOMMENDED_MODELS.iter().find(|(s, _)| *s == spec).map(|(_, n)| *n)
}

impl ModelPicker {
    /// A picker for the current model.
    pub fn new(
        provider: &str,
        model: &str,
        default_spec: Option<String>,
        glyphs: TuiGlyphs,
    ) -> Self {
        let mut picker = Self {
            current: format!("{provider}:{model}"),
            default_spec,
            filter: Editor::default(),
            selected: 0,
            show_specs: false,
            recommended_only: true,
            glyphs,
            title: None,
            default_hint: "set default",
            description: None,
        };
        let current = picker.current.clone();
        if let Some(index) = picker.models().iter().position(|(spec, _)| *spec == current) {
            picker.selected = index;
        }
        picker
    }

    fn rows(&self) -> Vec<ModelRow> {
        let query = self.filter.text().to_lowercase();
        let matches = |spec: &str| {
            query.is_empty()
                || spec.to_lowercase().contains(&query)
                || display_name(spec).is_some_and(|n| n.to_lowercase().contains(&query))
        };
        let mut rows = Vec::new();
        let current_provider = self.current.split_once(':').map_or("", |(p, _)| p).to_owned();
        if matches(&self.current) {
            rows.push(ModelRow::Header("Recent".into()));
            rows.push(ModelRow::Model {
                spec: self.current.clone(),
                provider: current_provider,
                recent: true,
            });
        }
        let mut provider = String::new();
        for (spec, _) in RECOMMENDED_MODELS {
            if *spec == self.current || !matches(spec) {
                continue;
            }
            let p = spec.split_once(':').map_or("", |(p, _)| p);
            if p != provider {
                provider = p.to_owned();
                rows.push(ModelRow::Header(provider.clone()));
            }
            rows.push(ModelRow::Model {
                spec: (*spec).to_owned(),
                provider: provider.clone(),
                recent: false,
            });
        }
        rows
    }

    fn models(&self) -> Vec<(String, String)> {
        self.rows()
            .into_iter()
            .filter_map(|r| match r {
                ModelRow::Model { spec, provider, .. } => Some((spec, provider)),
                ModelRow::Header(_) => None,
            })
            .collect()
    }

    /// Python's `_help_text`.
    pub fn help_text(&self) -> String {
        let g = &self.glyphs;
        let names = if self.show_specs { "Ctrl+N names" } else { "Ctrl+N IDs" };
        let rec = if self.recommended_only { "Ctrl+R all models" } else { "Ctrl+R recommended" };
        [
            format!("{}/{} navigate", g.arrow_up, g.arrow_down),
            "Tab autocomplete".into(),
            "Enter select".into(),
            format!("Ctrl+S {}", self.default_hint),
            rec.into(),
            names.into(),
            "Esc close".into(),
        ]
        .into_iter()
        .filter(|part| part != "Ctrl+S ")
        .collect::<Vec<_>>()
        .join(&format!(" {} ", g.bullet))
    }

    /// Handles a key.
    pub fn on_key(&mut self, key: KeyEvent) -> PickerOutcome {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let models = self.models();
        match key.code {
            KeyCode::Up => self.selected = self.selected.saturating_sub(1),
            KeyCode::Down => {
                if self.selected + 1 < models.len() {
                    self.selected += 1;
                }
            }
            KeyCode::Enter => {
                let typed = self.filter.text().trim().to_owned();
                if let Some((spec, _)) = models.get(self.selected) {
                    return PickerOutcome::Model(spec.clone());
                }
                if !typed.is_empty() {
                    return PickerOutcome::Model(typed);
                }
            }
            KeyCode::Tab => {
                if let Some((spec, _)) = models.get(self.selected) {
                    self.filter.set_text(spec);
                    self.selected = 0;
                }
            }
            KeyCode::Char('s') if ctrl && !self.default_hint.is_empty() => {
                if let Some((spec, _)) = models.get(self.selected) {
                    if self.default_spec.as_deref() == Some(spec) {
                        return PickerOutcome::DefaultModel(None);
                    }
                    return PickerOutcome::DefaultModel(Some(spec.clone()));
                }
            }
            KeyCode::Char('r') if ctrl => self.recommended_only = !self.recommended_only,
            KeyCode::Char('n') if ctrl => self.show_specs = !self.show_specs,
            KeyCode::Backspace => {
                self.filter.backspace();
                self.selected = 0;
            }
            KeyCode::Left => self.filter.left(),
            KeyCode::Right => self.filter.right(),
            KeyCode::Char(c) if !ctrl => {
                self.filter.insert(&c.to_string());
                self.selected = 0;
            }
            _ => {}
        }
        PickerOutcome::None
    }

    /// Draws the picker over `area`.
    pub fn render(&self, area: Rect, buf: &mut Buffer) {
        let area = centered(area, 0.8, 0.8);
        Clear.render(area, buf);
        let block = Block::default()
            .borders(Borders::ALL)
            .border_type(if self.glyphs.ascii { BorderType::Plain } else { BorderType::Rounded })
            .border_style(theme::fg(theme::primary()))
            .title(Span::styled(
                match &self.title {
                    Some(title) => format!(" {title} (current: {}) ", self.current),
                    None => format!(" Select Model (current: {}) ", self.current),
                },
                theme::bold(),
            ));
        let inner = block.inner(area);
        block.render(area, buf);
        let mut lines: Vec<Line<'static>> = Vec::new();
        if let Some(description) = &self.description {
            lines.push(Line::styled(description.clone(), theme::dim()));
            lines.push(Line::from(""));
        }
        let filter = self.filter.text();
        lines.push(if filter.is_empty() {
            Line::styled("Type to filter or enter provider:model...", theme::dim())
        } else {
            Line::from(format!("{filter}▏"))
        });
        lines.push(Line::from(""));
        let rows = self.rows();
        let mut flat = 0;
        let mut body: Vec<(Line<'static>, bool)> = Vec::new();
        for row in rows {
            match row {
                ModelRow::Header(label) => body.push((Line::styled(label, theme::bold()), false)),
                ModelRow::Model { spec, provider, recent } => {
                    let selected = flat == self.selected;
                    flat += 1;
                    let cursor =
                        if selected { format!("{} ", self.glyphs.cursor) } else { "  ".into() };
                    let name = if self.show_specs { None } else { display_name(&spec) };
                    let display = name.map_or_else(|| spec.clone(), str::to_owned);
                    let is_default = self.default_spec.as_deref() == Some(spec.as_str());
                    let spec_style = if is_default && !selected {
                        theme::fg(theme::primary()).add_modifier(Modifier::BOLD)
                    } else if is_default {
                        theme::bold()
                    } else {
                        Style::default()
                    };
                    let mut spans = vec![Span::raw(cursor), Span::styled(display, spec_style)];
                    if name.is_some() && recent {
                        spans.push(Span::styled(format!(" ({provider})"), theme::dim()));
                    }
                    if spec == self.current {
                        spans.push(Span::styled(" (current)", theme::dim()));
                    }
                    if is_default {
                        spans.push(Span::styled(
                            " (default)",
                            spec_style.add_modifier(Modifier::BOLD),
                        ));
                    }
                    let mut line = Line::from(spans);
                    if selected {
                        line = line.style(Style::default().bg(theme::panel()));
                    }
                    body.push((line, selected));
                }
            }
        }
        let height = usize::from(inner.height).saturating_sub(lines.len() + 2);
        let selected_line = body.iter().position(|(_, s)| *s).unwrap_or(0);
        let start = selected_line.saturating_sub(height.saturating_sub(1));
        lines.extend(body.into_iter().skip(start).take(height).map(|(l, _)| l));
        Paragraph::new(lines).render(Rect { height: inner.height.saturating_sub(2), ..inner }, buf);
        let help_y = inner.y + inner.height.saturating_sub(2);
        Paragraph::new(Line::styled(self.help_text(), theme::dim()))
            .wrap(Wrap { trim: true })
            .render(Rect { y: help_y, height: 2, ..inner }, buf);
    }
}
