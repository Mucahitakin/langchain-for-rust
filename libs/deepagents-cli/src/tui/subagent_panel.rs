//! Python's `SubagentPanel` (`tui/widgets/subagent_panel.py`): the live
//! fan-out of subagents dispatched by `task()` inside one `js_eval` call,
//! fed by `{"type": "subagent"}` custom-stream events.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use ratatui::style::Style;
use ratatui::text::{Line, Span};
use serde_json::Value;

use crate::approvals::hitl::sanitize_control_chars;
use crate::tui::glyphs::TuiGlyphs;
use crate::tui::text::format_duration;
use crate::tui::theme;

const MODEL_COL: usize = 16;
const TIMING_COL: usize = 6;
const STATUS_COL: usize = 5;
const MIN_TASK_COL: usize = 16;
const SCROLLBAR_RESERVE: usize = 2;
const MIN_BODY_HEIGHT: usize = 3;
const MAX_BODY_HEIGHT: usize = 12;
const LABEL_FALLBACK_MAX_CHARS: usize = 60;
/// Width of the phases column.
const PHASES_COL: usize = 24;

/// Python's `_sanitize`.
fn sanitize(text: &str, max_chars: usize) -> String {
    let cleaned = sanitize_control_chars(text, false, true);
    if cleaned.chars().count() > max_chars {
        let kept: String = cleaned.chars().take(max_chars.saturating_sub(1)).collect();
        return format!("{}…", kept.trim_end());
    }
    cleaned
}

/// Python's `_format_timing`.
fn format_timing(seconds: f64) -> String {
    if seconds < 60.0 { format!("{seconds:.1}s") } else { format_duration(seconds) }
}

/// A subagent's state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubagentStatus {
    /// Running.
    Running,
    /// Finished.
    Done,
    /// Failed.
    Error,
    /// Still running when the turn ended.
    Cancelled,
}

/// Python's `_SubagentRecord`.
#[derive(Debug, Clone)]
pub struct SubagentRecord {
    /// The label: `type: description`.
    pub label: String,
    /// The state.
    pub status: SubagentStatus,
    started: Instant,
    duration_ms: Option<u64>,
    replayed: bool,
    /// The error of a failed subagent.
    pub error: Option<String>,
}

impl SubagentRecord {
    fn elapsed_seconds(&self, now: Instant) -> f64 {
        match self.duration_ms {
            Some(ms) => ms as f64 / 1000.0,
            None => now.saturating_duration_since(self.started).as_secs_f64(),
        }
    }
}

/// Python's `_Phase`: the subagents of one `js_eval` call.
#[derive(Debug, Clone)]
pub struct Phase {
    eval_id: String,
    index: usize,
    records: HashMap<String, SubagentRecord>,
    order: Vec<String>,
}

impl Phase {
    fn counts(&self) -> (usize, usize) {
        let done = self.records.values().filter(|r| r.status != SubagentStatus::Running).count();
        (done, self.records.len())
    }

    fn any(&self, status: SubagentStatus) -> bool {
        self.records.values().any(|r| r.status == status)
    }

    fn all_terminal(&self) -> bool {
        !self.records.is_empty() && !self.any(SubagentStatus::Running)
    }

    fn elapsed_seconds(&self, now: Instant) -> f64 {
        let Some(earliest) = self.records.values().map(|r| r.started).min() else { return 0.0 };
        if self.all_terminal() {
            let latest = self
                .records
                .values()
                .map(|r| {
                    r.started.saturating_duration_since(earliest).as_secs_f64()
                        + r.elapsed_seconds(now)
                })
                .fold(0.0, f64::max);
            return latest.max(0.0);
        }
        now.saturating_duration_since(earliest).as_secs_f64()
    }
}

/// The panel.
#[derive(Debug, Clone, Default)]
pub struct SubagentPanel {
    phases: HashMap<String, Phase>,
    phase_order: Vec<String>,
    active_eval_id: Option<String>,
    selected_eval_id: Option<String>,
    model_label: Option<String>,
    /// The body is shown.
    pub expanded: bool,
    visible: bool,
}

impl SubagentPanel {
    /// The panel shows (it has had a subagent this turn).
    pub fn visible(&self) -> bool {
        self.visible
    }

    fn active_phase(&self) -> Option<&Phase> {
        self.phases.get(self.active_eval_id.as_deref().unwrap_or_default())
    }

    fn displayed_phase(&self) -> Option<&Phase> {
        self.selected_eval_id
            .as_ref()
            .and_then(|id| self.phases.get(id))
            .or_else(|| self.active_phase())
    }

    fn any_running(&self) -> bool {
        self.phases.values().any(|p| p.any(SubagentStatus::Running))
    }

    /// Python's `on_subagent_event`.
    pub fn on_event(&mut self, event: &Value, now: Instant) {
        let Some(sub_id) = event.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
            return;
        };
        let eval_key = event.get("eval_id").and_then(Value::as_str).unwrap_or_default().to_owned();
        match event.get("phase").and_then(Value::as_str) {
            Some("start") => self.handle_start(sub_id, eval_key, event, now),
            Some(outcome @ ("complete" | "error")) => {
                self.handle_finish(sub_id, eval_key, outcome == "complete", event, now);
            }
            _ => {}
        }
    }

    fn ensure_phase(&mut self, eval_key: &str) -> &mut Phase {
        let order = &mut self.phase_order;
        self.phases.entry(eval_key.to_owned()).or_insert_with(|| {
            order.push(eval_key.to_owned());
            Phase {
                eval_id: eval_key.to_owned(),
                index: order.len(),
                records: HashMap::new(),
                order: Vec::new(),
            }
        })
    }

    /// Python's `_row_label`.
    fn row_label(event: &Value) -> String {
        let sub_type = match event.get("subagent_type") {
            Some(Value::String(s)) => s.clone(),
            Some(other) => crate::tui::text::py_str(other),
            None => "subagent".into(),
        };
        let label = match event.get("label").and_then(Value::as_str).filter(|l| !l.is_empty()) {
            Some(label) => label.to_owned(),
            None => {
                let description = event.get("description").and_then(Value::as_str).unwrap_or("");
                description
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(LABEL_FALLBACK_MAX_CHARS)
                    .collect()
            }
        };
        format!("{sub_type}: {label}")
    }

    fn add(&mut self, eval_key: String, sub_id: &str, event: &Value, now: Instant) {
        let record = SubagentRecord {
            label: sanitize(&Self::row_label(event), 200),
            status: SubagentStatus::Running,
            started: now,
            duration_ms: None,
            replayed: false,
            error: None,
        };
        let phase = self.ensure_phase(&eval_key);
        if !phase.records.contains_key(sub_id) {
            phase.order.push(sub_id.to_owned());
        }
        phase.records.insert(sub_id.to_owned(), record);
        self.active_eval_id = Some(eval_key);
        self.visible = true;
    }

    fn handle_start(&mut self, sub_id: &str, eval_key: String, event: &Value, now: Instant) {
        let phase = self.ensure_phase(&eval_key);
        if let Some(record) = phase.records.get_mut(sub_id) {
            record.replayed = true;
            self.active_eval_id = Some(eval_key);
            return;
        }
        if !self.any_running() {
            self.expanded = true;
        }
        self.add(eval_key, sub_id, event, now);
    }

    fn handle_finish(
        &mut self,
        sub_id: &str,
        eval_key: String,
        complete: bool,
        event: &Value,
        now: Instant,
    ) {
        if !self.phases.values().any(|p| p.records.contains_key(sub_id)) {
            if complete {
                return;
            }
            // Python's `_adopt_orphan_finish`.
            self.add(eval_key, sub_id, event, now);
        }
        let Some(record) = self.phases.values_mut().find_map(|p| p.records.get_mut(sub_id)) else {
            return;
        };
        if record.status != SubagentStatus::Running {
            return;
        }
        record.status = if complete { SubagentStatus::Done } else { SubagentStatus::Error };
        let duration = event.get("duration_ms").and_then(Value::as_f64);
        record.duration_ms = Some(match duration {
            Some(ms) if !record.replayed => ms as u64,
            _ => (record.elapsed_seconds(now) * 1000.0) as u64,
        });
        if !complete {
            record.error = event.get("error").and_then(Value::as_str).map(|e| sanitize(e, 120));
        }
        if !self.any_running() {
            self.expanded = false;
        }
    }

    /// Python's `toggle` (Ctrl+T).
    pub fn toggle(&mut self) {
        self.expanded = !self.expanded;
    }

    /// Python's `_move_selection` (Up/Down with several phases).
    pub fn move_selection(&mut self, delta: isize) {
        if self.phase_order.len() <= 1 {
            return;
        }
        let current = self
            .displayed_phase()
            .map_or_else(|| self.phase_order[0].clone(), |p| p.eval_id.clone());
        let index = self.phase_order.iter().position(|k| *k == current).unwrap_or(0);
        let new_index = index.saturating_add_signed(delta).min(self.phase_order.len() - 1);
        self.selected_eval_id = Some(self.phase_order[new_index].clone());
    }

    /// Python's `prepare_turn` / `reset`.
    pub fn reset(&mut self, model_label: Option<&str>) {
        *self =
            Self { model_label: model_label.map(|m| sanitize(m, MODEL_COL)), ..Self::default() };
    }

    /// Python's `finalize_running`: running subagents become cancelled.
    pub fn finalize_running(&mut self, now: Instant) {
        let mut changed = false;
        for record in self.phases.values_mut().flat_map(|p| p.records.values_mut()) {
            if record.status == SubagentStatus::Running {
                record.status = SubagentStatus::Cancelled;
                if record.duration_ms.is_none() {
                    record.duration_ms = Some((record.elapsed_seconds(now) * 1000.0) as u64);
                }
                changed = true;
            }
        }
        if changed {
            self.expanded = false;
        }
    }

    fn turn_counts(&self) -> (usize, usize, usize, usize) {
        let (mut done, mut total, mut failed, mut cancelled) = (0, 0, 0, 0);
        for record in self.phases.values().flat_map(|p| p.records.values()) {
            total += 1;
            if record.status != SubagentStatus::Running {
                done += 1;
            }
            match record.status {
                SubagentStatus::Error => failed += 1,
                SubagentStatus::Cancelled => cancelled += 1,
                _ => {}
            }
        }
        (done, total, failed, cancelled)
    }

    fn body_height(&self) -> usize {
        let max_rows = self.phases.values().map(|p| p.records.len()).max().unwrap_or(0);
        if self.phases.is_empty() {
            return MIN_BODY_HEIGHT;
        }
        (1 + max_rows).max(1 + self.phases.len()).clamp(MIN_BODY_HEIGHT, MAX_BODY_HEIGHT)
    }

    /// The panel's rows at `width`: the header, then the body when expanded.
    pub fn lines(
        &self,
        glyphs: &TuiGlyphs,
        width: usize,
        now: Instant,
        frame: usize,
    ) -> Vec<Line<'static>> {
        if !self.visible {
            return Vec::new();
        }
        let (expanded_mark, collapsed_mark) =
            if glyphs.ascii { ("v", ">") } else { ("▾", "▸") };
        let spinner = glyphs
            .spinner_frames
            .get(frame % glyphs.spinner_frames.len().max(1))
            .copied()
            .unwrap_or("");
        let caret = if self.expanded { expanded_mark } else { collapsed_mark };
        let (done, total, failed, cancelled) = self.turn_counts();
        let (icon, tint) = if self.any_running() || total == 0 {
            (spinner, theme::warning())
        } else if failed > 0 {
            (glyphs.error, theme::error())
        } else if cancelled > 0 {
            (glyphs.circle_empty, theme::muted())
        } else {
            (glyphs.checkmark, theme::success())
        };
        let sep = glyphs.separator;
        let mut header =
            vec![Span::styled(format!("{caret} {icon}  dynamic subagents"), theme::fg(tint))];
        if total > 0 {
            let mut meta = format!("   {done}/{total} done");
            let count = self.phase_order.len();
            if count > 0 {
                meta.push_str(&format!(
                    "  {sep}  {count} {}",
                    if count == 1 { "phase" } else { "phases" }
                ));
            }
            header.push(Span::styled(meta, theme::fg(theme::muted())));
            if failed > 0 {
                header.push(Span::styled(
                    format!("  {sep}  {failed} failed"),
                    theme::fg(theme::error()),
                ));
            }
            if cancelled > 0 {
                header.push(Span::styled(
                    format!("  {sep}  {cancelled} cancelled"),
                    theme::fg(theme::muted()),
                ));
            }
        }
        let hint =
            if self.expanded { "click or Ctrl+T to collapse" } else { "click or Ctrl+T to expand" };
        let used: usize = header.iter().map(Span::width).sum();
        let pad = width.saturating_sub(used + hint.chars().count());
        header.push(Span::raw(" ".repeat(pad.max(2))));
        header.push(Span::styled(hint, theme::fg(theme::muted())));
        let mut lines = vec![Line::from(header)];
        if !self.expanded {
            return lines;
        }
        // Phases column.
        let displayed = self.displayed_phase().map(|p| p.eval_id.clone());
        let mut phases: Vec<Line<'static>> = Vec::new();
        if !self.phase_order.is_empty() {
            phases.push(Line::styled("Phases", theme::fg(theme::muted())));
            for key in &self.phase_order {
                let Some(phase) = self.phases.get(key) else { continue };
                let (d, t) = phase.counts();
                let mark = if phase.all_terminal() {
                    if phase.any(SubagentStatus::Error) {
                        glyphs.error
                    } else if phase.any(SubagentStatus::Cancelled) {
                        glyphs.circle_empty
                    } else {
                        glyphs.checkmark
                    }
                } else if Some(&phase.eval_id) == self.active_eval_id.as_ref() {
                    collapsed_mark
                } else {
                    glyphs.bullet
                };
                let selected = displayed.as_ref() == Some(key);
                let caret = if selected { glyphs.cursor } else { " " };
                let tint = if selected { theme::primary() } else { theme::muted() };
                phases.push(Line::styled(
                    format!(
                        "{caret} {mark} {} {d}/{t} {sep} {}",
                        phase.index,
                        format_timing(phase.elapsed_seconds(now))
                    ),
                    theme::fg(tint),
                ));
            }
        }
        // Agents column.
        let agents_width = width.saturating_sub(if phases.is_empty() { 0 } else { PHASES_COL });
        let agents_w = agents_width.saturating_sub(SCROLLBAR_RESERVE).max(MIN_TASK_COL);
        let task_col =
            agents_w.saturating_sub(STATUS_COL + MODEL_COL + 2 + TIMING_COL).max(MIN_TASK_COL);
        let right = |model: &str, timing: &str| {
            let model: String = model.chars().take(MODEL_COL).collect();
            let timing: String = timing.chars().take(TIMING_COL).collect();
            format!("{model:<MODEL_COL$}  {timing:>TIMING_COL$}")
        };
        let mut agents: Vec<Line<'static>> = Vec::new();
        if let Some(phase) = self.displayed_phase().filter(|p| !p.order.is_empty()) {
            agents.push(Line::styled(
                format!(
                    "{}{:<task_col$}{}",
                    " ".repeat(STATUS_COL),
                    "TASK",
                    right("MODEL", "TIME")
                ),
                theme::fg(theme::muted()),
            ));
            for id in &phase.order {
                let Some(record) = phase.records.get(id) else { continue };
                let (icon, tint) = match record.status {
                    SubagentStatus::Running => (spinner, theme::warning()),
                    SubagentStatus::Done => (glyphs.checkmark, theme::success()),
                    SubagentStatus::Cancelled => (glyphs.circle_empty, theme::muted()),
                    SubagentStatus::Error => (glyphs.error, theme::error()),
                };
                let label = match (&record.status, &record.error) {
                    (SubagentStatus::Error, Some(error)) => format!("{} - {error}", record.label),
                    _ => record.label.clone(),
                };
                let task = sanitize(&label, task_col.saturating_sub(1));
                let timing = format_timing(record.elapsed_seconds(now));
                agents.push(Line::from(vec![
                    Span::styled(format!("  {icon}  "), theme::fg(tint)),
                    Span::styled(format!("{task:<task_col$}"), theme::fg(theme::foreground())),
                    Span::styled(
                        right(self.model_label.as_deref().unwrap_or(""), &timing),
                        theme::fg(theme::muted()),
                    ),
                ]));
            }
        }
        let height = self.body_height();
        for row in 0..height {
            let mut spans: Vec<Span<'static>> = Vec::new();
            if !phases.is_empty() {
                let cell = phases.get(row).cloned().unwrap_or_default();
                let style = cell.style;
                let text: String = cell.spans.iter().map(|s| s.content.as_ref()).collect();
                let text: String = text.chars().take(PHASES_COL - 1).collect();
                spans.push(Span::styled(format!("{text:<PHASES_COL$}"), style));
            }
            if let Some(line) = agents.get(row) {
                let style = line.style;
                spans.extend(line.spans.iter().cloned().map(|s| s.patch_style(style)));
            }
            lines.push(Line::from(spans).style(Style::default()));
        }
        lines
    }
}

/// Spinner frame for `now` (Python's 0.1 s tick).
pub fn frame_at(start: Instant, now: Instant) -> usize {
    (now.saturating_duration_since(start).as_millis() / Duration::from_millis(100).as_millis())
        as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn tracks_phases_and_outcomes() {
        let now = Instant::now();
        let mut panel = SubagentPanel::default();
        panel.on_event(&json!({"type": "subagent", "phase": "start", "id": "a", "eval_id": "e1", "subagent_type": "general", "description": "look   around"}), now);
        assert!(panel.visible() && panel.expanded);
        panel.on_event(&json!({"type": "subagent", "phase": "error", "id": "b", "eval_id": "e1", "error": "boom"}), now);
        panel.on_event(
            &json!({"type": "subagent", "phase": "complete", "id": "a", "duration_ms": 1500}),
            now,
        );
        assert!(!panel.expanded);
        assert_eq!(panel.turn_counts(), (2, 2, 1, 0));
        panel.toggle();
        let text: Vec<String> = panel
            .lines(&crate::tui::glyphs::UNICODE, 100, now, 0)
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect();
        assert!(text[0].contains("2/2 done") && text[0].contains("1 failed"), "{text:?}");
        assert!(
            text.iter().any(|l| l.contains("general: look around") && l.contains("1.5s")),
            "{text:?}"
        );
        assert!(text.iter().any(|l| l.contains("subagent: - boom")), "{text:?}");
    }
}
