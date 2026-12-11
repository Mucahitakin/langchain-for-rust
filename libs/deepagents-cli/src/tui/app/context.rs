//! `/context`: Python's `ContextUsageScreen`.

use crossterm::event::{KeyCode, KeyEvent};
use ratatui::style::Modifier;
use ratatui::text::{Line, Span};

use super::{App, Effect, Modal};
use crate::tui::text::format_token_count;
use crate::tui::theme;

/// What the `/context` modal shows, Python's `_ContextUsage`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextUsage {
    /// Provider-reported context tokens.
    pub total: Option<u64>,
    /// Estimated conversation tokens.
    pub conversation: Option<u64>,
    /// Context window.
    pub limit: Option<u64>,
    /// `provider:model`.
    pub model: String,
    /// The counts are estimates.
    pub approximate: bool,
}

impl ContextUsage {
    /// The modal body for an inner `width`.
    pub fn lines(&self, width: usize, ascii: bool, bullet: &str) -> Vec<Line<'static>> {
        let heavy = if ascii { "=" } else { "\u{2501}" };
        let usage = self.total.unwrap_or_else(|| self.conversation.unwrap_or(0));
        let maximum = self.limit.map_or_else(|| "unavailable".to_owned(), format_token_count);
        let prefix = if self.approximate || self.total.is_none() { "~" } else { "" };
        let mut right = format!("{prefix}{} / {maximum}", format_token_count(usage));
        if let (Some(total), Some(limit)) = (self.total, self.limit) {
            right.push_str(&format!("  {:.1}%", total as f64 / limit as f64 * 100.0));
        }
        let left_len = "Context".len() + 3 + self.model.chars().count();
        let gap = width.saturating_sub(left_len + right.chars().count()).max(1);
        let header = Line::from(vec![
            Span::styled("Context", theme::fg(theme::primary()).add_modifier(Modifier::BOLD)),
            Span::styled(format!(" {bullet} "), theme::fg(theme::muted())),
            Span::raw(self.model.clone()),
            Span::raw(" ".repeat(gap)),
            Span::styled(right, theme::fg(theme::muted())),
        ]);
        let mut categories: Vec<(&str, u64, ratatui::style::Color)> = Vec::new();
        match self.total {
            None => {
                if let Some(conversation) = self.conversation.filter(|c| *c > 0) {
                    categories.push(("Conversation estimate", conversation, theme::primary()));
                }
            }
            Some(total) if total > 0 => match self.conversation {
                None => categories.push(("Used context", total, theme::secondary())),
                Some(conversation) => {
                    let conversation = conversation.min(total);
                    let overhead = total - conversation;
                    if overhead > 0 {
                        categories.push(("System prompt + tools", overhead, theme::warning()));
                    }
                    if conversation > 0 {
                        categories.push(("Conversation", conversation, theme::primary()));
                    }
                }
            },
            Some(_) => {}
        }
        if let (Some(total), Some(limit)) = (self.total, self.limit) {
            categories.push(("Free space", limit.saturating_sub(total), theme::muted()));
        }
        let sum: u64 = categories.iter().map(|(_, t, _)| *t).sum();
        let scale = self.limit.unwrap_or(0).max(sum).max(1) as f64;
        let bar_width = width.max(1) as f64;
        let mut used = 0u64;
        let mut segments = Vec::new();
        for (_, tokens, color) in &categories {
            let end = ((used + tokens) as f64).min(scale) / scale * bar_width;
            let start = (used as f64).min(scale) / scale * bar_width;
            let count = (end.round() - start.round()).max(0.0) as usize;
            segments.push(Span::styled(heavy.repeat(count), theme::fg(*color)));
            used += tokens;
        }
        let mut lines = vec![header, Line::from(segments)];
        let marker = heavy.repeat(2);
        for (label, tokens, color) in &categories {
            let percent = *tokens as f64 / scale * 100.0;
            let value = format!("{}  {bullet}  {percent:.1}%", format_token_count(*tokens));
            let item_len = marker.chars().count() + 1 + label.len();
            let gap = width.saturating_sub(item_len + value.chars().count()).max(1);
            lines.push(Line::from(vec![
                Span::styled(marker.clone(), theme::fg(*color)),
                Span::raw(format!(" {label}")),
                Span::raw(" ".repeat(gap)),
                Span::styled(value, theme::fg(theme::muted())),
            ]));
        }
        if categories.is_empty() {
            lines.push(Line::styled("No context usage reported yet.", theme::fg(theme::muted())));
        } else if self.total.is_none() {
            lines.push(Line::styled("Total usage unavailable.", theme::fg(theme::muted())));
        }
        lines
    }
}

impl App {
    /// `/context`: read the thread's usage first.
    pub(super) fn context_command(&mut self) -> Vec<Effect> {
        vec![Effect::ContextUsage]
    }

    /// Python's `/context` branch once the counts arrived.
    pub(super) fn on_context_usage(
        &mut self,
        context: Option<u64>,
        conversation: Option<u64>,
    ) -> Vec<Effect> {
        let mut context = context;
        let mut conversation = conversation;
        if context.is_none() && !self.tokens_approximate {
            context = Some(self.tokens).filter(|t| *t > 0);
        }
        let approximate = context.is_none() && (conversation.unwrap_or(0) > 0 || self.tokens > 0);
        if approximate {
            conversation = Some(conversation.filter(|c| *c > 0).unwrap_or(self.tokens));
        } else if context.is_none() {
            context = Some(0);
        }
        let model = if self.provider.is_empty() {
            self.model.clone()
        } else {
            format!("{}:{}", self.provider, self.model)
        };
        self.modal = Some(Modal::Context(ContextUsage {
            total: context,
            conversation,
            limit: self.context_limit.filter(|l| *l > 0),
            model: if model.is_empty() { "Unknown model".into() } else { model },
            approximate,
        }));
        Vec::new()
    }

    /// Esc closes the modal.
    pub(super) fn context_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        if key.code == KeyCode::Esc {
            self.modal = None;
        }
        Vec::new()
    }
}
