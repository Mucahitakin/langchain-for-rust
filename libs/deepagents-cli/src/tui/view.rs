//! Drawing the app, the layout and widgets of Python's Textual screens:
//! the transcript (`tui/widgets/messages.py`), the approval menu
//! (`approval.py`, `tool_widgets.py`), the diff rows (`diff.py`), the
//! loading line (`loading.py`), the chat input (`chat_input.py`) and the
//! status bar (`status.py`).

use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::layout::{Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph, Widget};

use crate::tui::app::{
    App, Approval, ApprovalMode, Entry, GOAL_REVIEW_LABELS, GoalReviewInput, GoalReviewState,
    Modal, Severity, ToolRow, ToolStatus, command_of, is_command_too_long, truncate_command,
};
use crate::tui::diff::{DiffStats, RowKind, count_diff_change_lines, parse_rows};
use crate::tui::files::{
    ApprovalBody, CREDENTIAL_NOTICE, DOTENV_NOTICE, is_dotenv_file_path, is_sensitive_file_path,
    redact_dotenv_content, redact_dotenv_line,
};
use crate::tui::glyphs::TuiGlyphs;
use crate::tui::input::InputMode;
use crate::tui::markdown;
use crate::tui::text::{
    char_len, compact_tokens, detect_dangerous_unicode, format_duration,
    render_with_unicode_markers, strip_dangerous_unicode, summarize_issues, take_chars,
    truncate_cells, width, wrap_line, wrap_lines,
};
use crate::tui::theme;
use crate::tui::tool_display::{
    ALWAYS_PREVIEW_TOOLS, COLLAPSE_OUTPUT_BY_DEFAULT, OutputContext, PREVIEW_CHARS, PREVIEW_LINES,
    format_output, format_tool_display, inline_args,
};

fn border_span(g: &TuiGlyphs, color: Color) -> Span<'static> {
    Span::styled(format!("{} ", g.border_left), theme::fg(color))
}

/// Lines with a colored left border, Textual's `border-left: wide`.
fn bordered(
    lines: Vec<Line<'static>>,
    g: &TuiGlyphs,
    color: Color,
    width_: usize,
) -> Vec<Line<'static>> {
    let border = border_span(g, color);
    let inner = width_.saturating_sub(2).max(1);
    let mut out = Vec::new();
    for line in lines {
        for wrapped in wrap_line(&line, inner, &[]) {
            let mut spans = vec![border.clone()];
            spans.extend(wrapped.spans);
            out.push(Line::from(spans).style(wrapped.style));
        }
    }
    out
}

fn welcome(app: &App, w: usize) -> Vec<Line<'static>> {
    let g = &app.glyphs;
    let c = &app.config;
    let mut first = vec![
        Span::styled(
            format!("{} ", g.cursor),
            theme::fg(theme::primary()).add_modifier(Modifier::BOLD),
        ),
        Span::styled("dcode", theme::bold()),
    ];
    if !c.hide_version {
        first.push(Span::styled(format!("  v{}", c.version), theme::dim()));
    }
    if c.debug {
        first.push(Span::styled(" (debug enabled)", theme::fg(theme::warning())));
    }
    if c.experimental {
        first.push(Span::styled(" (experimental)", theme::fg(theme::secondary())));
    }
    let mut body = vec![Line::from(first)];
    let accent = theme::fg(theme::primary());
    let mut rows: Vec<Line<'static>> = Vec::new();
    if c.show_model && !app.model.is_empty() {
        let value = if app.provider.is_empty() {
            app.model.clone()
        } else {
            format!("{}:{}", app.provider, app.model)
        };
        rows.push(Line::from(vec![
            Span::styled("model:     ", theme::dim()),
            Span::styled(value, accent),
        ]));
    }
    if c.show_cwd {
        rows.push(Line::from(vec![
            Span::styled("directory: ", theme::dim()),
            Span::styled(home_prefixed(&c.cwd.to_string_lossy(), c.home.as_deref()), accent),
        ]));
    }
    if c.debug {
        rows.push(Line::from(vec![
            Span::styled("thread:    ", theme::dim()),
            Span::styled(app.thread_id.clone(), theme::dim()),
        ]));
    }
    if !rows.is_empty() {
        body.push(Line::from(""));
        body.extend(rows);
    }
    let inner = w.saturating_sub(6).max(1);
    let wrapped = wrap_lines(&body, inner, &[]);
    let (tl, tr, bl, br, h, v) = if g.ascii {
        ("+", "+", "+", "+", "-", "|")
    } else {
        ("┌", "┐", "└", "┘", "─", "│")
    };
    let border = theme::fg(theme::primary());
    let mut out = vec![Line::styled(format!("{tl}{}{tr}", h.repeat(w.saturating_sub(2))), border)];
    for line in wrapped {
        let pad = inner.saturating_sub(line.width());
        let mut spans = vec![Span::styled(v.to_owned(), border), Span::raw("  ")];
        spans.extend(line.spans);
        spans.push(Span::raw(" ".repeat(pad + 2)));
        spans.push(Span::styled(v.to_owned(), border));
        out.push(Line::from(spans));
    }
    out.push(Line::styled(format!("{bl}{}{br}", h.repeat(w.saturating_sub(2))), border));
    out
}

/// Python's `_home_prefixed` / `_home_relative`.
pub fn home_prefixed(path: &str, home: Option<&std::path::Path>) -> String {
    if let Some(home) = home {
        let home = home.to_string_lossy();
        if path == home {
            return "~".into();
        }
        for sep in ['/', '\\'] {
            if let Some(rest) = path.strip_prefix(&format!("{home}{sep}")) {
                return format!("~{sep}{rest}");
            }
        }
    }
    path.to_owned()
}

fn user_message(text: &str, cancelled: bool, g: &TuiGlyphs, w: usize) -> Vec<Line<'static>> {
    let (prefix, color, body) = match crate::tui::input::detect_mode_prefix(text) {
        Some((p, mode)) => {
            let color = match mode {
                InputMode::Shell => theme::error(),
                InputMode::ShellIncognito => theme::incognito(),
                _ => theme::secondary(),
            };
            (format!("{} ", mode.glyph()), color, text[p.len()..].to_owned())
        }
        None => ("> ".to_owned(), theme::primary(), text.to_owned()),
    };
    let mut lines = vec![Line::from("")];
    for (i, part) in body.split('\n').enumerate() {
        let lead = if i == 0 {
            Span::styled(prefix.clone(), theme::fg(color).add_modifier(Modifier::BOLD))
        } else {
            Span::raw("  ")
        };
        lines.push(Line::from(vec![lead, Span::raw(part.to_owned())]));
    }
    lines.push(Line::from(""));
    let mut out = bordered(lines, g, color, w);
    if cancelled {
        out = out.into_iter().map(|l| l.style(theme::dim())).collect();
    }
    out
}

fn status_style(status: ToolStatus) -> Color {
    match status {
        ToolStatus::Success => theme::success(),
        ToolStatus::Error => theme::error(),
        ToolStatus::Rejected | ToolStatus::Skipped => theme::warning(),
        _ => theme::warning(),
    }
}

/// Python's `_has_expandable_output`.
fn has_expandable(row: &ToolRow, ctx: &OutputContext<'_>) -> bool {
    let output = row.output.trim();
    if output.is_empty() || is_no_result(row) {
        return false;
    }
    if COLLAPSE_OUTPUT_BY_DEFAULT.contains(&row.name.as_str()) && row.status != ToolStatus::Error {
        return format_output(ctx, output, false).has_text();
    }
    if row.name == "edit_file" && row.status == ToolStatus::Success {
        return true;
    }
    if ALWAYS_PREVIEW_TOOLS.contains(&row.name.as_str()) {
        return format_output(ctx, output, true).truncation.is_some();
    }
    if output.split('\n').count() > PREVIEW_LINES || char_len(output) > PREVIEW_CHARS {
        return format_output(ctx, output, true).truncation.is_some();
    }
    false
}

fn is_no_result(row: &ToolRow) -> bool {
    match row.name.as_str() {
        "grep" => row.output.trim() == "No matches found",
        "glob" => row.output.trim() == "No files found",
        _ => false,
    }
}

fn tool_row(app: &App, row: &ToolRow, w: usize) -> Vec<Line<'static>> {
    let g = &app.glyphs;
    let cwd = &app.config.cwd;
    let mut lines = Vec::new();
    let header = format_tool_display(&row.name, &row.args, cwd, g);
    lines.push(Line::styled(header, theme::fg(theme::warning()).add_modifier(Modifier::BOLD)));
    if let Some(args) = inline_args(&row.name, &row.args) {
        lines.push(Line::styled(args, theme::dim()));
    }
    let ctx = OutputContext {
        tool: &row.name,
        args: &row.args,
        success: row.status == ToolStatus::Success,
        cwd,
        glyphs: g,
    };
    let full = format_output(&ctx, &row.output, false);
    let mut status_line: Option<Line<'static>> = None;
    let mut timed_line: Option<Line<'static>> = None;
    match row.status {
        ToolStatus::Running => {
            let frames = g.spinner_frames;
            let frame = frames[app.frame % frames.len()];
            let elapsed = row.started.map_or(0, |s| app.now.duration_since(s).as_secs());
            let suffix = if elapsed >= 10 {
                // Whole seconds of a display timer.
                #[allow(clippy::cast_precision_loss)]
                let secs = elapsed as f64;
                format!(" ({})", format_duration(secs))
            } else {
                String::new()
            };
            status_line = Some(Line::styled(
                format!("{frame} Running...{suffix}"),
                theme::fg(theme::warning()),
            ));
        }
        ToolStatus::Success => {
            if let Some(duration) = row.duration {
                timed_line =
                    Some(Line::styled(format!("Took {}", format_duration(duration)), theme::dim()));
            } else if !full.has_text() && !row.superseded {
                status_line = Some(Line::styled(
                    format!("{} Success!", g.checkmark),
                    theme::fg(theme::success()),
                ));
            }
        }
        ToolStatus::Error => {
            status_line =
                Some(Line::styled(format!("{} Error", g.error), theme::fg(theme::error())));
        }
        ToolStatus::Rejected => {
            status_line =
                Some(Line::styled(format!("{} Rejected", g.error), theme::fg(theme::warning())));
        }
        ToolStatus::Skipped => status_line = Some(Line::styled("- Skipped", theme::dim())),
        ToolStatus::Pending => {}
    }
    if let Some(line) = status_line {
        lines.push(line);
    }
    if let Some(reason) = &row.reject_reason {
        lines.push(Line::styled(
            format!("Reason: {reason}"),
            theme::dim().add_modifier(Modifier::ITALIC),
        ));
    }
    let hint_style = theme::dim().add_modifier(Modifier::ITALIC);
    let gutter = |body: Vec<Line<'static>>| -> Vec<Line<'static>> {
        body.into_iter()
            .enumerate()
            .map(|(i, l)| {
                let lead = if i == 0 {
                    format!("{} ", g.output_prefix)
                } else {
                    " ".repeat(width(g.output_prefix) + 1)
                };
                let mut spans = vec![Span::styled(lead, theme::dim())];
                spans.extend(l.spans);
                Line::from(spans).style(l.style)
            })
            .collect()
    };
    if !row.output.is_empty() && full.has_text() {
        if row.expanded {
            let mut body = full.lines.clone();
            if row.name == "read_file" {
                let mut detail =
                    vec![Line::styled("Arguments", theme::bold().add_modifier(Modifier::DIM))];
                for (k, v) in &row.args {
                    detail.push(Line::from(format!("{k}: {}", crate::tui::text::py_str(v))));
                }
                detail.push(Line::from(""));
                detail.extend(body);
                body = detail;
            }
            lines.extend(gutter(body));
            if has_expandable(row, &ctx) {
                lines.push(Line::styled("click or Ctrl+O to collapse", hint_style));
            }
        } else if !is_no_result(row)
            && (COLLAPSE_OUTPUT_BY_DEFAULT.contains(&row.name.as_str())
                || (row.name == "edit_file" && row.status == ToolStatus::Success))
        {
            lines.push(Line::styled(
                format!("{} click or Ctrl+O to expand", g.ellipsis),
                hint_style,
            ));
        } else {
            let stripped = row.output.trim();
            let needs =
                stripped.split('\n').count() > PREVIEW_LINES || char_len(stripped) > PREVIEW_CHARS;
            let preview = needs || ALWAYS_PREVIEW_TOOLS.contains(&row.name.as_str());
            let result = format_output(&ctx, &row.output, preview);
            lines.extend(gutter(result.lines));
            if let Some(t) = result.truncation {
                lines.push(Line::styled(
                    format!("{} {t} — click or Ctrl+O to expand", g.ellipsis),
                    hint_style,
                ));
            }
        }
    }
    if let Some(line) = timed_line {
        lines.push(line);
    }
    let color = match row.status {
        ToolStatus::Running | ToolStatus::Pending => theme::warning(),
        other => status_style(other),
    };
    bordered(lines, g, color, w)
}

/// The rows of a unified diff, Python's `_compose_diff_content`.
pub fn diff_rows(
    diff: &[String],
    max_rows: Option<usize>,
    show_numbers: bool,
    g: &TuiGlyphs,
) -> Vec<Line<'static>> {
    if diff.is_empty() {
        return vec![Line::styled("No changes detected", theme::dim())];
    }
    let mut rows = parse_rows(diff);
    let total = rows.len();
    if let Some(max) = max_rows {
        rows.truncate(max);
    }
    let hidden = total - rows.len();
    let digits = rows.iter().filter_map(|r| r.number).max().unwrap_or(0).to_string().len().max(2);
    let mut out = Vec::new();
    for row in &rows {
        match row.kind {
            RowKind::Separator => {
                out.push(Line::styled(
                    g.hunk_break.to_owned(),
                    theme::fg(theme::primary()).add_modifier(Modifier::BOLD),
                ));
                continue;
            }
            RowKind::Truncated => {
                out.push(Line::styled("... diff truncated", theme::dim()));
                continue;
            }
            RowKind::Note => {
                out.push(Line::styled(row.text.clone(), theme::dim()));
                continue;
            }
            _ => {}
        }
        let (marker, style, gutter_style) = match row.kind {
            RowKind::Added => (
                "+",
                Style::default().fg(theme::success()).bg(theme::added_bg()),
                theme::fg(theme::success()),
            ),
            RowKind::Removed => (
                "-",
                Style::default().fg(theme::error()).bg(theme::removed_bg()),
                theme::fg(theme::error()),
            ),
            _ => (" ", Style::default(), theme::dim()),
        };
        let mut spans = Vec::new();
        if show_numbers && let Some(n) = row.number {
            spans.push(Span::styled(format!("{n:>digits$}"), gutter_style));
            spans.push(Span::raw(" "));
        }
        spans.push(Span::styled(marker.to_owned(), style.add_modifier(Modifier::BOLD)));
        spans.push(Span::styled(" ".to_owned(), style));
        spans.push(Span::styled(row.text.replace('\t', "        "), style));
        out.push(Line::from(spans));
    }
    if hidden > 0 {
        out.push(Line::from(""));
        out.push(Line::styled(format!("... ({hidden} more lines)"), theme::dim()));
    }
    out
}

/// Python's `format_diff_stats`.
fn stats_spans(stats: DiffStats) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    if stats.additions > 0 {
        spans.push(Span::styled(format!("+{}", stats.additions), theme::fg(theme::success())));
    }
    if stats.deletions > 0 {
        if !spans.is_empty() {
            spans.push(Span::raw(" "));
        }
        spans.push(Span::styled(format!("-{}", stats.deletions), theme::fg(theme::error())));
    }
    spans
}

fn diff_entry(app: &App, diff: &crate::tui::files::FileDiff, w: usize) -> Vec<Line<'static>> {
    let g = &app.glyphs;
    let verb = match diff.tool.as_str() {
        "write_file" => "Wrote",
        "edit_file" => "Edited",
        "delete" => "Deleted",
        _ => "",
    };
    let mut header = Vec::new();
    if !verb.is_empty() {
        header.push(Span::styled(format!("{verb} "), theme::bold()));
    }
    header.push(Span::styled(diff.display_path.clone(), theme::dim()));
    let mut lines = Vec::new();
    if is_sensitive_file_path(&diff.display_path) {
        lines.push(Line::from(header));
        lines.push(Line::styled("Diff hidden — file may contain credentials", theme::dim()));
        return bordered(lines, g, theme::panel(), w);
    }
    if diff.stats.additions > 0 || diff.stats.deletions > 0 {
        header.push(Span::raw("  "));
        header.extend(stats_spans(diff.stats));
    } else if diff.diff.is_none() {
        header.push(Span::styled("  no changes", theme::dim()));
    }
    lines.push(Line::from(header));
    if let Some(body) = &diff.diff {
        lines.extend(diff_rows(body, Some(100), diff.show_numbers, g));
    }
    bordered(lines, g, theme::panel(), w)
}

fn file_header(path: &str, stats: DiffStats) -> Vec<Line<'static>> {
    let mut spans = vec![
        Span::styled("File:", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
        Span::raw(format!(" {path}  ")),
    ];
    spans.extend(stats_spans(stats));
    vec![Line::from(spans), Line::from("")]
}

/// `numbers` is Python's `_show_diff_line_numbers` of the approval widget.
fn approval_body(
    body: &ApprovalBody,
    g: &TuiGlyphs,
    w: usize,
    numbers: bool,
) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    match body {
        ApprovalBody::Generic(rows) => {
            for (key, value) in rows {
                let n = char_len(value);
                let value = if n > 200 {
                    format!("{}... ({} more chars)", take_chars(value, 200), n - 200)
                } else {
                    value.clone()
                };
                lines.push(Line::from(format!("{key}: {value}")));
            }
        }
        ApprovalBody::Write { file_path, content, extension } => {
            let total = content.split('\n').count();
            let additions = if content.is_empty() { 0 } else { total };
            if is_dotenv_file_path(file_path) {
                let redacted = redact_dotenv_content(content);
                let shown: Vec<&str> = redacted.split('\n').collect();
                lines.extend(file_header(file_path, DiffStats { additions, deletions: 0 }));
                lines.push(Line::styled(DOTENV_NOTICE, theme::dim()));
                for line in shown.iter().take(30) {
                    lines.push(Line::from((*line).to_owned()));
                }
                if shown.len() > 30 {
                    lines.push(Line::from(format!("... ({} more lines)", shown.len() - 30)));
                }
            } else if is_sensitive_file_path(file_path) {
                lines.extend(file_header(file_path, DiffStats::default()));
                lines.push(Line::styled(CREDENTIAL_NOTICE, theme::dim()));
            } else {
                lines.extend(file_header(file_path, DiffStats { additions, deletions: 0 }));
                let shown: Vec<&str> = content.split('\n').collect();
                let mut text = shown.iter().take(30).copied().collect::<Vec<_>>().join("\n");
                if total > 30 {
                    text.push_str(&format!("\n... ({} more lines)", total - 30));
                }
                lines.extend(markdown::render(
                    &format!("```{extension}\n{text}\n```"),
                    w,
                    g.bullet,
                ));
            }
        }
        ApprovalBody::Edit {
            file_path,
            diff_lines,
            old_string,
            new_string,
            stats,
            show_numbers,
        } => {
            let stats = stats.unwrap_or_else(|| {
                if diff_lines.is_empty() {
                    DiffStats {
                        additions: if new_string.is_empty() {
                            0
                        } else {
                            new_string.matches('\n').count() + 1
                        },
                        deletions: if old_string.is_empty() {
                            0
                        } else {
                            old_string.matches('\n').count() + 1
                        },
                    }
                } else {
                    count_diff_change_lines(diff_lines)
                }
            });
            lines.extend(file_header(file_path, stats));
            let dotenv = is_dotenv_file_path(file_path);
            let (mut diff_lines, mut old_string, mut new_string) =
                (diff_lines.clone(), old_string.clone(), new_string.clone());
            if dotenv {
                diff_lines = diff_lines
                    .iter()
                    .enumerate()
                    .map(|(i, l)| {
                        if (i < 2 && (l.starts_with("--- ") || l.starts_with("+++ ")))
                            || l.starts_with("@@")
                            || l.starts_with('\\')
                        {
                            l.clone()
                        } else if l.starts_with(['+', '-', ' ']) {
                            format!("{}{}", &l[..1], redact_dotenv_line(&l[1..]))
                        } else {
                            redact_dotenv_line(l)
                        }
                    })
                    .collect();
                old_string = redact_dotenv_content(&old_string);
                new_string = redact_dotenv_content(&new_string);
                lines.push(Line::styled(DOTENV_NOTICE, theme::dim()));
            }
            if !dotenv && is_sensitive_file_path(file_path) {
                lines.push(Line::styled(CREDENTIAL_NOTICE, theme::dim()));
            } else if diff_lines.is_empty() && old_string.is_empty() && new_string.is_empty() {
                lines.push(Line::from("No changes to display"));
            } else if !diff_lines.is_empty() {
                lines.extend(diff_rows(&diff_lines, Some(50), *show_numbers && numbers, g));
            } else {
                let block = |text: &str, sign: &str, style: Style| -> Vec<Line<'static>> {
                    let parts: Vec<&str> = text.split('\n').collect();
                    let mut out: Vec<Line<'static>> = parts
                        .iter()
                        .take(20)
                        .map(|l| Line::styled(format!("{sign} {l}"), style))
                        .collect();
                    if parts.len() > 20 {
                        out.push(Line::styled(
                            format!("... ({} more lines)", parts.len() - 20),
                            theme::dim(),
                        ));
                    }
                    out
                };
                if !old_string.is_empty() {
                    lines.push(Line::styled(
                        "Removing:",
                        theme::fg(theme::error()).add_modifier(Modifier::BOLD),
                    ));
                    lines.extend(block(
                        &old_string,
                        "-",
                        Style::default().fg(theme::error()).bg(theme::removed_bg()),
                    ));
                    lines.push(Line::from(""));
                }
                if !new_string.is_empty() {
                    lines.push(Line::styled(
                        "Adding:",
                        theme::fg(theme::success()).add_modifier(Modifier::BOLD),
                    ));
                    lines.extend(block(
                        &new_string,
                        "+",
                        Style::default().fg(theme::success()).bg(theme::added_bg()),
                    ));
                }
            }
        }
    }
    lines
}

/// Python's `ApprovalMenu._compose_help_text`.
pub fn approval_help(approval: &Approval, g: &TuiGlyphs) -> String {
    let b = g.bullet;
    if approval.reason.is_some() {
        return format!("Enter submit {b} Esc cancel {b} leave blank to reject without a reason");
    }
    let mut text = format!(
        "{}/{} navigate {b} Enter select {b} {} quick keys {b} Tab reject with feedback {b} Esc reject",
        g.arrow_up,
        g.arrow_down,
        if approval.show_auto_option { "y/a/n" } else { "y/n" }
    );
    if approval.has_expandable_command() {
        text.push_str(&format!(" {b} e expand"));
    }
    text
}

/// Python's `GoalReviewMenu`.
/// Python's `AskUserMenu`.
fn ask_user_menu(
    app: &App,
    menu: &crate::tui::ask_user::AskUserMenu,
    w: usize,
) -> Vec<Line<'static>> {
    use crate::tui::ask_user::{QuestionState, QuestionType};
    let g = &app.glyphs;
    let inner = w.saturating_sub(4).max(10);
    let mut lines = vec![
        Line::styled(menu.title(g), theme::fg(theme::primary()).add_modifier(Modifier::BOLD)),
        Line::from(""),
    ];
    let input_lines = |editor: &crate::tui::input::Editor, focused: bool| -> Vec<Line<'static>> {
        let style = if focused { theme::fg(theme::primary()) } else { theme::dim() };
        editor
            .text()
            .split('\n')
            .map(|part| Line::styled(format!("  {} {part}", g.border_left), style))
            .collect()
    };
    for (index, q) in menu.questions.iter().enumerate() {
        let active = index == menu.current;
        let mut block = markdown::render(&menu.question_markdown(index), inner, g.bullet);
        if !active {
            block = block.into_iter().map(|line| line.patch_style(theme::dim())).collect();
        }
        lines.extend(block);
        let on_choices = active && !q.in_input;
        let option_style = |row: usize| {
            if on_choices && row == q.cursor {
                theme::fg(theme::primary()).add_modifier(Modifier::BOLD)
            } else {
                Style::default()
            }
        };
        match q.kind {
            QuestionType::Text => lines.extend(input_lines(&q.text_input, active)),
            QuestionType::MultipleChoice => {
                for (row, label) in q
                    .choices
                    .iter()
                    .map(String::as_str)
                    .chain(std::iter::once(crate::tui::ask_user::OTHER_CHOICE_LABEL))
                    .enumerate()
                {
                    let marker = if row == q.cursor { g.cursor } else { g.bullet };
                    lines.push(Line::styled(format!("{marker} {label}"), option_style(row)));
                }
                if q.other_selected {
                    lines.extend(input_lines(&q.other_input, active && q.in_input));
                }
            }
            QuestionType::MultiSelect => {
                for (row, label) in q.choices.iter().enumerate() {
                    let marker = if row == q.cursor { g.cursor } else { " " };
                    let boxed = if q.checked[row] { g.checkbox_checked } else { g.checkbox_empty };
                    lines
                        .push(Line::styled(format!("{marker} {boxed} {label}"), option_style(row)));
                }
                for (slot, entry) in q.others.iter().enumerate() {
                    let row = q.choices.len() + slot;
                    let marker = if row == q.cursor { g.cursor } else { " " };
                    if entry.checked {
                        let text = entry.input.text().replace('\n', " ");
                        let style = if active && q.in_input && row == q.cursor {
                            theme::fg(theme::primary())
                        } else {
                            option_style(row)
                        };
                        lines.push(Line::styled(
                            format!("{marker} {} {text}", g.checkbox_checked),
                            style,
                        ));
                    } else {
                        lines.push(Line::styled(
                            format!(
                                "{marker} {} {}",
                                g.checkbox_empty,
                                QuestionState::other_label(slot)
                            ),
                            option_style(row),
                        ));
                    }
                }
            }
        }
        lines.push(Line::from(""));
    }
    lines.push(Line::styled(
        menu.help(
            g,
            &app.config.newline_shortcut,
            crate::tui::commands::editor_display_name(app.config.editor.as_deref()).as_deref(),
        ),
        theme::dim(),
    ));
    let wrapped = wrap_lines(&lines, inner, &[]);
    boxed(wrapped, w, theme::primary(), g)
}

fn goal_review_menu(app: &App, review: &GoalReviewState, w: usize) -> Vec<Line<'static>> {
    let g = &app.glyphs;
    let inner = w.saturating_sub(4).max(10);
    let amendment = review.proposal.kind == "amend";
    let title = if amendment { "Review goal amendment" } else { "Review goal criteria" };
    let mut lines = vec![Line::styled(
        format!("{} {title}", g.cursor),
        theme::fg(theme::primary()).add_modifier(Modifier::BOLD),
    )];
    let source = if amendment {
        format!(
            "**Proposed objective**\n\n{}\n\n**Proposed criteria**\n\n{}",
            review.proposal.objective, review.proposal.criteria
        )
    } else {
        format!("**Proposed criteria**\n\n{}", review.proposal.criteria)
    };
    lines.extend(markdown::render(&source, inner, g.bullet));
    for (i, label) in GOAL_REVIEW_LABELS.iter().enumerate() {
        let selected = i == review.selected;
        let cursor = if selected { format!("{} ", g.cursor) } else { "  ".into() };
        let highlighted = selected && matches!(review.input, GoalReviewInput::Options);
        let style = if highlighted {
            theme::fg(theme::primary()).add_modifier(Modifier::BOLD)
        } else {
            Style::default()
        };
        lines.push(Line::styled(format!("{cursor}{}. {label}", i + 1), style));
    }
    if let GoalReviewInput::Edit(editor) | GoalReviewInput::Reject(editor) = &review.input {
        for part in editor.text().split('\n') {
            lines.push(Line::from(format!("{} {part}", g.border_left)));
        }
    }
    lines.push(Line::styled(app.goal_review_help(), theme::dim()));
    let wrapped = wrap_lines(&lines, inner, &[]);
    boxed(wrapped, w, theme::primary(), g)
}

fn approval_menu(app: &App, approval: &Approval, w: usize) -> Vec<Line<'static>> {
    let g = &app.glyphs;
    let inner = w.saturating_sub(4).max(10);
    let mut lines: Vec<Line<'static>> = Vec::new();
    let title = if approval.requests.len() == 1 {
        format!(">>> {} Requires Approval <<<", approval.requests[0].0)
    } else {
        format!(">>> {} Tool Calls Require Approval <<<", approval.requests.len())
    };
    lines.push(Line::styled(title, theme::fg(theme::warning()).add_modifier(Modifier::BOLD)));
    if !approval.warnings.is_empty() {
        lines.push(Line::from(vec![
            Span::styled("Warning:", Style::default().fg(Color::Yellow)),
            Span::raw(" Potentially deceptive text"),
        ]));
        for warning in approval.warnings.iter().take(3) {
            lines.push(Line::styled(format!("- {warning}"), theme::dim()));
        }
        if approval.warnings.len() > 3 {
            lines.push(Line::styled(
                format!("- +{} more warning(s)", approval.warnings.len() - 3),
                theme::dim(),
            ));
        }
    }
    if approval.is_minimal() && approval.requests.len() == 1 {
        let (_, args, description) = &approval.requests[0];
        let raw = command_of(args);
        let command = strip_dangerous_unicode(&raw);
        let issues = detect_dangerous_unicode(&raw);
        let too_long = is_command_too_long(&command);
        let shown = if approval.expanded || !too_long {
            command.clone()
        } else {
            truncate_command(&command, g.ellipsis)
        };
        let mut first = true;
        let parts: Vec<&str> = shown.split('\n').collect();
        let last = parts.len() - 1;
        for (i, part) in parts.iter().enumerate() {
            let mut spans = vec![Span::styled((*part).to_owned(), theme::bold())];
            if i == last && !approval.expanded && too_long {
                spans.push(Span::styled(" (press 'e' to expand)", theme::dim()));
            }
            lines.push(Line::from(spans));
            first = false;
        }
        let _ = first;
        if !issues.is_empty() {
            let mut marked = render_with_unicode_markers(&raw);
            if !approval.expanded && char_len(&marked) > 220 {
                marked = format!("{}{}", take_chars(&marked, 220), g.ellipsis);
            }
            lines.push(Line::from(vec![
                Span::styled("Warning:", Style::default().fg(Color::Yellow)),
                Span::raw(format!(" hidden chars detected ({})", summarize_issues(&issues))),
            ]));
            lines.push(Line::styled(format!("raw: {marked}"), theme::dim()));
        }
        if let Some(description) = description {
            let details: Vec<&str> =
                description.lines().filter(|l| !l.starts_with("Execute Command:")).collect();
            let details = details.join("\n");
            let details = details.trim();
            if !details.is_empty() {
                for line in details.split('\n') {
                    lines.push(Line::styled(line.to_owned(), theme::dim()));
                }
            }
        }
    }
    if !approval.is_minimal() {
        let many = approval.requests.len() > 1;
        for (i, ((name, _, description), body)) in
            approval.requests.iter().zip(&approval.bodies).enumerate()
        {
            if many {
                lines.push(Line::styled(format!("{}. {name}", i + 1), theme::bold()));
            }
            if let Some(description) = description.as_ref().filter(|d| !d.is_empty()) {
                for line in description.split('\n') {
                    lines.push(Line::styled(line.to_owned(), theme::dim()));
                }
            }
            lines.extend(approval_body(body, g, inner, app.show_diff_line_numbers));
        }
        lines.push(Line::styled(g.box_horizontal.repeat(40), theme::dim()));
    }
    for (i, label) in approval.options().iter().enumerate() {
        let selected = i == approval.selected;
        let cursor = if selected { format!("{} ", g.cursor) } else { "  ".into() };
        let style = if selected {
            theme::fg(theme::primary()).add_modifier(Modifier::BOLD)
        } else {
            Style::default()
        };
        lines.push(Line::styled(format!("{cursor}{}. {label}", i + 1), style));
    }
    if let Some(reason) = &approval.reason {
        let text = reason.text();
        lines.push(if text.is_empty() {
            Line::styled("Reason (Enter to submit, Esc to cancel)", theme::dim())
        } else {
            Line::from(text)
        });
    }
    lines.push(Line::styled(approval_help(approval, g), theme::dim()));
    let wrapped = wrap_lines(&lines, inner, &[]);
    boxed(wrapped, w, theme::warning(), g)
}

fn boxed(lines: Vec<Line<'static>>, w: usize, color: Color, g: &TuiGlyphs) -> Vec<Line<'static>> {
    let (tl, tr, bl, br, h, v) = if g.ascii {
        ("+", "+", "+", "+", "-", "|")
    } else {
        ("┌", "┐", "└", "┘", "─", "│")
    };
    let border = theme::fg(color);
    let inner = w.saturating_sub(4);
    let mut out = vec![Line::styled(format!("{tl}{}{tr}", h.repeat(w.saturating_sub(2))), border)];
    for line in lines {
        let pad = inner.saturating_sub(line.width());
        let style = line.style;
        let mut spans = vec![Span::styled(v.to_owned(), border), Span::raw(" ")];
        spans.extend(line.spans.into_iter().map(|s| Span::styled(s.content, style.patch(s.style))));
        spans.push(Span::raw(" ".repeat(pad + 1)));
        spans.push(Span::styled(v.to_owned(), border));
        out.push(Line::from(spans));
    }
    out.push(Line::styled(format!("{bl}{}{br}", h.repeat(w.saturating_sub(2))), border));
    out
}

fn entry_lines(app: &App, entry: &Entry, w: usize) -> Vec<Line<'static>> {
    let g = &app.glyphs;
    match entry {
        Entry::Welcome => welcome(app, w),
        Entry::User { text, cancelled } => user_message(text, *cancelled, g, w),
        Entry::Rubric { summary, details, expanded } => {
            // Python's `RubricResultMessage`: a warning bar, the verdict, the
            // details on demand.
            let bar = Span::styled(format!("{} ", g.border_left), theme::fg(theme::warning()));
            let mut lines =
                vec![Line::from(vec![bar.clone(), Span::styled(summary.clone(), theme::dim())])];
            if *expanded {
                for raw in details.split('\n') {
                    for line in crate::tui::text::wrap_line(
                        &Line::raw(raw.to_owned()),
                        w.saturating_sub(2).max(1),
                        &[],
                    ) {
                        let mut spans = vec![bar.clone()];
                        spans.extend(line.spans.into_iter().map(|s| s.patch_style(theme::dim())));
                        lines.push(Line::from(spans));
                    }
                }
            }
            let action = if *expanded { "hide" } else { "show" };
            lines.push(Line::from(vec![
                bar,
                Span::styled(
                    format!("click or Ctrl+O to {action} details"),
                    theme::dim().add_modifier(Modifier::ITALIC),
                ),
            ]));
            lines
        }
        Entry::Skill { name, args, description, body, expanded } => {
            // Python's `SkillMessage`: header, description, request, then
            // the body (a hint when it is longer than the preview).
            let mut lines = vec![Line::styled(
                format!("/ skill:{name}"),
                theme::fg(theme::skill()).add_modifier(Modifier::BOLD),
            )];
            if !description.is_empty() {
                lines.push(Line::styled(description.clone(), theme::dim()));
            }
            if !args.is_empty() {
                lines.push(Line::from(vec![
                    Span::styled("User request: ", theme::bold()),
                    Span::raw(args.clone()),
                ]));
            }
            let body = body.trim();
            if !body.is_empty() {
                let total = body.split('\n').count();
                let truncated = total > 4 || body.chars().count() > 300;
                if !truncated || *expanded {
                    lines.extend(markdown::render(body, w.saturating_sub(2).max(1), g.bullet));
                }
                if truncated {
                    let hint = if *expanded {
                        "click or Ctrl+O to collapse".to_owned()
                    } else {
                        format!(
                            "{} {} more lines — click or Ctrl+O to expand",
                            g.ellipsis,
                            total.saturating_sub(4)
                        )
                    };
                    lines.push(Line::styled(hint, theme::dim().add_modifier(Modifier::ITALIC)));
                }
            }
            lines
        }
        Entry::Assistant { text, .. } => {
            let inner = w.saturating_sub(2).max(1);
            markdown::render(text, inner, g.bullet)
                .into_iter()
                .map(|l| {
                    let mut spans = vec![Span::raw(" ")];
                    spans.extend(l.spans);
                    Line::from(spans).style(l.style)
                })
                .collect()
        }
        Entry::Reasoning { text, expanded } => {
            let muted = theme::fg(theme::muted());
            let mut lines = vec![Line::styled(" Reasoning", muted.add_modifier(Modifier::BOLD))];
            if *expanded {
                for line in wrap_lines(
                    &text.trim().split('\n').map(|l| Line::from(l.to_owned())).collect::<Vec<_>>(),
                    w.saturating_sub(3),
                    &[],
                ) {
                    let mut spans = vec![Span::raw("  ")];
                    spans.extend(line.spans.into_iter().map(|s| Span::styled(s.content, muted)));
                    lines.push(Line::from(spans));
                }
            }
            let verb = if *expanded { "collapse" } else { "expand" };
            lines.push(Line::styled(
                format!(" click or Ctrl+O to {verb} reasoning"),
                muted.add_modifier(Modifier::ITALIC),
            ));
            lines
        }
        Entry::Tool(row) => {
            if row.superseded {
                Vec::new()
            } else {
                tool_row(app, row, w)
            }
        }
        Entry::Diff(diff) => diff_entry(app, diff, w),
        Entry::App(text) => text
            .split('\n')
            .flat_map(|l| {
                wrap_line(
                    &Line::styled(
                        format!(" {l}"),
                        theme::fg(theme::muted()).add_modifier(Modifier::ITALIC),
                    ),
                    w,
                    &[Span::raw(" ")],
                )
            })
            .collect(),
        Entry::AppMarkdown(text) => {
            let style = theme::fg(theme::muted()).add_modifier(Modifier::ITALIC);
            markdown::render(text, w.saturating_sub(2).max(1), g.bullet)
                .into_iter()
                .map(|l| {
                    let mut spans = vec![Span::raw(" ")];
                    spans.extend(l.spans.into_iter().map(|s| {
                        let patched = style.patch(s.style);
                        Span::styled(s.content, patched)
                    }));
                    Line::from(spans).style(l.style)
                })
                .collect()
        }
        Entry::Help(body) => {
            let style = theme::dim().add_modifier(Modifier::ITALIC);
            let mut lines: Vec<Line<'static>> =
                body.split('\n').map(|l| Line::styled(format!(" {l}"), style)).collect();
            if let Some(last) = lines.last_mut() {
                last.spans.push(Span::styled(
                    crate::tui::commands::DOCS_URL,
                    style.add_modifier(Modifier::UNDERLINED),
                ));
            }
            wrap_lines(&lines, w, &[Span::raw(" ")])
        }
        Entry::Error(text) => {
            let mut lines = vec![Line::from("")];
            for (i, l) in text.split('\n').enumerate() {
                if i == 0 {
                    lines.push(Line::from(vec![
                        Span::styled("Error: ", theme::bold()),
                        Span::raw(l.to_owned()),
                    ]));
                } else {
                    lines.push(Line::from(l.to_owned()));
                }
            }
            lines.push(Line::from(""));
            bordered(lines, g, theme::error(), w)
        }
    }
}

/// Lines of the whole chat area: transcript, approval, loading, queue.
pub fn transcript(app: &App, w: usize) -> Vec<Line<'static>> {
    transcript_with_hits(app, w).0
}

/// What a click on a transcript line acts on (Python's widget `on_click`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hit {
    /// A transcript entry: tool output or reasoning expands or collapses.
    Entry(usize),
    /// An approval option.
    Approval(usize),
    /// A goal review option.
    Goal(usize),
}

/// Lines with the option row `labels` (`"{n}. {label}"`) tagged.
fn tag_options(
    lines: &[Line<'static>],
    labels: &[String],
    make: fn(usize) -> Hit,
) -> Vec<Option<Hit>> {
    lines
        .iter()
        .map(|line| {
            let text = crate::tui::text::line_text(line);
            let text = text.trim_matches(|c: char| c == '│' || c == '|' || c.is_whitespace());
            labels.iter().position(|label| text.ends_with(label.as_str())).map(make)
        })
        .collect()
}

/// [`transcript`] with what each line belongs to.
pub fn transcript_with_hits(app: &App, w: usize) -> (Vec<Line<'static>>, Vec<Option<Hit>>) {
    let mut out: Vec<Line<'static>> = Vec::new();
    let mut hits: Vec<Option<Hit>> = Vec::new();
    for (index, entry) in app.entries.iter().enumerate() {
        let lines = entry_lines(app, entry, w);
        if lines.is_empty() {
            continue;
        }
        // Python's timestamp footer sits in the message's bottom margin
        // (`margin: -1 0 1 0`).
        let footer = app.timestamp_footer(index);
        let extra = if footer.is_some() { 2 } else { 1 };
        hits.extend(std::iter::repeat_n(Some(Hit::Entry(index)), lines.len() + extra));
        out.extend(lines);
        if let Some(footer) = footer {
            out.push(Line::styled(footer, theme::dim()));
        }
        out.push(Line::from(""));
    }
    if let Some(approval) = &app.approval {
        let lines = approval_menu(app, approval, w);
        let labels: Vec<String> =
            approval.options().iter().enumerate().map(|(i, l)| format!("{}. {l}", i + 1)).collect();
        hits.extend(tag_options(&lines, &labels, Hit::Approval));
        hits.push(None);
        out.extend(lines);
        out.push(Line::from(""));
    }
    if let Some(menu) = &app.ask_user {
        let lines = ask_user_menu(app, menu, w);
        hits.extend(std::iter::repeat_n(None, lines.len() + 1));
        out.extend(lines);
        out.push(Line::from(""));
    }
    if let Some(review) = &app.goal_review {
        let lines = goal_review_menu(app, review, w);
        let labels: Vec<String> =
            GOAL_REVIEW_LABELS.iter().enumerate().map(|(i, l)| format!("{}. {l}", i + 1)).collect();
        hits.extend(tag_options(&lines, &labels, Hit::Goal));
        hits.push(None);
        out.extend(lines);
        out.push(Line::from(""));
    }
    if app.agent_running {
        let g = &app.glyphs;
        let line = match (app.approval.is_some(), app.paused_at) {
            (true, Some(paused)) => {
                // Whole seconds of a display timer.
                #[allow(clippy::cast_precision_loss)]
                let secs = paused as f64;
                Line::from(vec![
                    Span::styled(g.pause.to_owned(), theme::dim()),
                    Span::styled(" Awaiting decision... ", theme::fg(theme::warning())),
                    Span::styled(format!("(paused at {})", format_duration(secs)), theme::dim()),
                ])
            }
            _ => {
                let frames = g.spinner_frames;
                // Whole seconds of a display timer.
                #[allow(clippy::cast_precision_loss)]
                let secs = app.elapsed_secs() as f64;
                Line::from(vec![
                    Span::styled(
                        frames[app.frame % frames.len()].to_owned(),
                        theme::fg(theme::warning()),
                    ),
                    Span::styled(
                        format!(" {}... ", app.spinner_status.as_deref().unwrap_or("Thinking")),
                        theme::fg(theme::warning()),
                    ),
                    Span::styled(
                        format!("({}, esc to interrupt)", format_duration(secs)),
                        theme::dim(),
                    ),
                ])
            }
        };
        out.push(line);
        out.push(Line::from(""));
    }
    for queued in &app.queued {
        let lines = vec![Line::styled(format!("> {queued}"), theme::fg(theme::muted()))];
        out.extend(bordered(lines, &app.glyphs, theme::panel(), w));
        out.push(Line::from(""));
    }
    hits.resize(out.len(), None);
    (out, hits)
}

/// Python's `ChatInput` lines with the prompt glyph.
fn input_lines(app: &App, w: usize) -> (Vec<Line<'static>>, (usize, usize)) {
    let mode = app.editor.mode;
    let color = match mode {
        InputMode::Normal => theme::primary(),
        InputMode::Shell => theme::error(),
        InputMode::ShellIncognito => theme::incognito(),
        InputMode::Command => theme::secondary(),
    };
    let text = app.editor.text();
    let (row, col) = app.editor.cursor_location();
    let inner = w.saturating_sub(2).max(1);
    let mut lines = Vec::new();
    let mut cursor = (0, 0);
    let mut y = 0;
    for (i, part) in text.split('\n').enumerate() {
        let lead = if i == 0 {
            Span::styled(
                format!("{} ", mode.glyph()),
                theme::fg(color).add_modifier(Modifier::BOLD),
            )
        } else {
            Span::raw("  ")
        };
        let mut spans = vec![lead, Span::raw(part.to_owned())];
        // Python's `_update_argument_hint`: ghost text after `/command `.
        if i == 0
            && mode == InputMode::Command
            && text.ends_with(' ')
            && text.matches(' ').count() == 1
            && let Some(hint) = app.argument_hint(&text[..text.len() - 1])
        {
            spans.push(Span::styled(hint, theme::dim()));
        }
        let line = Line::from(spans);
        let wrapped = wrap_line(&line, inner, &[Span::raw("  ")]);
        if i == row {
            let prefix: String = part.chars().take(col).collect();
            let x = 2 + width(&prefix);
            let room = inner.saturating_sub(2).max(1);
            let (dy, dx) = if x < inner { (0, x) } else { ((x - 2) / room, 2 + (x - 2) % room) };
            cursor = (y + dy, dx);
        }
        y += wrapped.len();
        lines.extend(wrapped);
    }
    (lines, cursor)
}

/// Python's `ModelLabel.render` ladder: the model and its effort suffix,
/// truncated from the left to `budget` cells.
pub fn model_label(
    provider: &str,
    model: &str,
    effort: &str,
    budget: usize,
    ellipsis: &str,
) -> (String, String) {
    if model.is_empty() || budget == 0 {
        return (String::new(), String::new());
    }
    let full = if provider.is_empty() { model.to_owned() } else { format!("{provider}:{model}") };
    let with =
        |text: &str| if effort.is_empty() { width(text) } else { width(text) + 1 + width(effort) };
    if with(&full) <= budget {
        return (full, effort.to_owned());
    }
    if with(model) <= budget {
        return (model.to_owned(), effort.to_owned());
    }
    let tail = |text: &str, cells: usize| -> String {
        let chars: Vec<char> = text.chars().collect();
        let mut used = 0;
        let mut start = chars.len();
        while start > 0 {
            let w = width(&chars[start - 1].to_string());
            if used + w > cells {
                break;
            }
            used += w;
            start -= 1;
        }
        chars[start..].iter().collect()
    };
    let suffix = if effort.is_empty() { 0 } else { 1 + width(effort) };
    if suffix > 0 && budget > suffix + width(ellipsis) {
        let model_width = budget - suffix;
        return (
            format!("{ellipsis}{}", tail(model, model_width - width(ellipsis))),
            effort.to_owned(),
        );
    }
    if width(model) <= budget {
        return (model.to_owned(), String::new());
    }
    if budget > width(ellipsis) {
        return (format!("{ellipsis}{}", tail(model, budget - width(ellipsis))), String::new());
    }
    (ellipsis.chars().take(budget).collect(), String::new())
}

fn status_bar(app: &App, area: Rect, buf: &mut Buffer) {
    let g = &app.glyphs;
    let w = usize::from(area.width);
    let mut left: Vec<Span<'static>> = Vec::new();
    match app.editor.mode {
        InputMode::Shell => {
            left.push(Span::styled(" SHELL ", Style::default().bg(theme::error()).fg(Color::White)))
        }
        InputMode::ShellIncognito => left.push(Span::styled(
            " SHELL ",
            Style::default().bg(theme::incognito()).fg(Color::Black),
        )),
        InputMode::Command => left
            .push(Span::styled(" CMD ", Style::default().bg(theme::secondary()).fg(Color::White))),
        InputMode::Normal => {}
    }
    let badge = match app.approval_mode {
        ApprovalMode::Yolo => {
            Style::default().bg(theme::error()).fg(Color::White).add_modifier(Modifier::BOLD)
        }
        ApprovalMode::Auto => Style::default().bg(theme::success()).fg(Color::Black),
        ApprovalMode::Manual => Style::default().bg(theme::warning()).fg(Color::Black),
    };
    left.push(Span::styled(format!(" {} ", app.approval_mode.badge()), badge));
    left.push(Span::raw(" "));
    // Python's `#status-message` slot (hooks take priority).
    if let Some(message) = app.hook_status() {
        left.push(Span::styled(
            format!("{} ", truncate_cells(message, w * 30 / 100, g.ellipsis)),
            theme::fg(theme::muted()),
        ));
    }
    if w >= 70 && !app.config.hide_cwd {
        let cwd = home_prefixed(&app.config.cwd.to_string_lossy(), app.config.home.as_deref());
        left.push(Span::styled(
            format!("{} ", truncate_cells(&cwd, w * 45 / 100, g.ellipsis)),
            theme::fg(theme::muted()),
        ));
    }
    if let Some(branch) = app.config.branch.as_ref().filter(|_| !app.config.hide_branch) {
        left.push(Span::styled(format!("{} {branch}", g.git_branch), theme::fg(theme::muted())));
    }
    // Python's `#rubric-display` (`_sync_status_rubric`).
    let rubric = app.goal_status_label();
    if !rubric.is_empty() {
        left.push(Span::styled(
            format!("  {rubric}"),
            theme::fg(theme::success()).add_modifier(Modifier::BOLD),
        ));
    }
    let (model, effort) =
        model_label(&app.provider, &app.model, &app.effort_label, w * 40 / 100, g.ellipsis);
    let label_w = width(&model) + if effort.is_empty() { 0 } else { 1 + width(&effort) };
    let left_w: usize = left.iter().map(Span::width).sum();
    let gap = w.saturating_sub(left_w + label_w).max(1);
    left.push(Span::raw(" ".repeat(gap)));
    left.push(Span::styled(model, theme::fg(theme::primary())));
    if !effort.is_empty() {
        left.push(Span::raw(" "));
        left.push(Span::styled(effort, theme::fg(theme::primary())));
    }
    Paragraph::new(Line::from(left)).render(Rect { height: 1, ..area }, buf);

    let mut second: Vec<Span<'static>> = Vec::new();
    if !app.queued.is_empty() {
        let n = app.queued.len();
        let label = if n == 1 { "message" } else { "messages" };
        second.push(Span::styled(
            format!("{n} {label} queued "),
            theme::fg(theme::warning()).add_modifier(Modifier::BOLD),
        ));
    }
    let muted = theme::fg(theme::muted());
    second.extend(cache_segment(app));
    let suffix = if app.tokens_approximate { "+" } else { "" };
    let mut right = vec![Span::styled("Context:", muted), Span::raw(" ")];
    match app.context_percent() {
        Some(pct) => {
            let color = if pct > 80.0 {
                theme::error()
            } else if pct > 60.0 {
                theme::warning()
            } else {
                theme::muted()
            };
            right.push(Span::styled(format!("{pct:.0}%"), theme::fg(color)));
        }
        None => right.push(Span::raw(if app.tokens == 0 { "0%" } else { "--" })),
    }
    right.push(Span::raw(" / "));
    right.push(Span::styled("Tokens:", muted));
    right.push(Span::raw(format!(" {}{suffix}", compact_tokens(app.tokens))));
    // Python's `_cost_segment`, the last metric dropped when space runs out.
    let mut cost = vec![
        Span::raw(format!(" {} ", g.bullet)),
        Span::raw(crate::session_stats::format_cost(app.displayed_cost_usd())),
    ];
    if app.cost_is_partial() {
        cost.push(Span::styled(format!(" {}", g.warning), theme::fg(theme::warning())));
    }
    let fits =
        second.iter().chain(right.iter()).chain(cost.iter()).map(Span::width).sum::<usize>() <= w;
    if fits {
        right.extend(cost);
    }
    let used: usize = second.iter().chain(right.iter()).map(Span::width).sum();
    second.push(Span::raw(" ".repeat(w.saturating_sub(used))));
    second.extend(right);
    Paragraph::new(Line::from(second)).render(Rect { y: area.y + 1, height: 1, ..area }, buf);
}

/// Python's `StatusBar._cache_segment` (the whole segment in the error
/// color once the cache expired).
fn cache_segment(app: &App) -> Vec<Span<'static>> {
    let Some((reads, writes, inputs)) = app.cache_display_tokens() else { return Vec::new() };
    let bullet = app.glyphs.bullet;
    let timing = app.cache_timing_segment();
    let expired = app.cache_expired();
    let muted = theme::fg(theme::muted());
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut hit_rate: Option<Span<'static>> = None;
    if inputs > 0 {
        #[allow(clippy::cast_precision_loss)]
        let percent = reads.min(inputs) as f64 / inputs as f64 * 100.0;
        let color = if percent < 60.0 {
            theme::error()
        } else if percent < 90.0 {
            theme::warning()
        } else {
            theme::muted()
        };
        hit_rate = Some(Span::styled(format!("{percent:.0}% hit"), theme::fg(color)));
    } else if reads == 0 && writes == 0 {
        if timing.is_empty() {
            return Vec::new();
        }
        spans.push(Span::styled("Cache", muted));
        spans.push(Span::raw(" "));
        spans.push(Span::raw(timing.clone()));
    }
    if spans.is_empty() {
        spans.push(Span::styled("Cache", muted));
        spans.push(Span::raw(" "));
        if let Some(hit) = hit_rate {
            spans.push(hit);
            spans.push(Span::raw(format!(" {bullet} ")));
        }
        #[allow(clippy::cast_sign_loss)]
        let details = format!(
            "{} read / {} write",
            compact_tokens(reads as u64),
            compact_tokens(writes as u64)
        );
        spans.push(Span::raw(details));
        if !timing.is_empty() {
            spans.push(Span::raw(format!(" {bullet} ")));
            spans.push(Span::raw(timing));
        }
    }
    if expired {
        spans = spans.into_iter().map(|s| s.style(theme::fg(theme::error()))).collect();
    }
    spans.push(Span::raw(" "));
    spans
}

/// Python's `ColdCacheWarningScreen`: the copy, the action rows (the
/// cursor on the highlighted one) and the help, in a warning-colored box.
fn cold_cache_modal(
    app: &App,
    modal: &crate::tui::app::ColdCacheModal,
    area: Rect,
    buf: &mut Buffer,
) {
    let g = app.glyphs;
    let mut body: Vec<Line<'static>> = Vec::new();
    for (index, paragraph) in modal.paragraphs().into_iter().enumerate() {
        if index > 0 {
            body.push(Line::from(""));
        }
        body.push(Line::from(paragraph));
    }
    body.push(Line::from(""));
    for (index, (_, label)) in modal.choices().into_iter().enumerate() {
        if index == modal.selected {
            body.push(Line::styled(
                format!("{} {label}", g.cursor),
                theme::fg(theme::primary()).add_modifier(Modifier::BOLD),
            ));
        } else {
            body.push(Line::from(format!("  {label}")));
        }
    }
    let help = modal.help(g.arrow_up, g.arrow_down, g.bullet).join("\n");
    // Wrapped up front so the box is sized for the wrapped copy.
    let inner_width = usize::from(area.width.min(72).saturating_sub(4)).max(1);
    let body = wrap_lines(&body, inner_width, &[]);
    modal_panel_bordered(
        area,
        buf,
        crate::tui::app::ColdCacheModal::TITLE,
        body,
        &help,
        g,
        72,
        theme::fg(theme::warning()),
    );
}

fn toasts(app: &App, area: Rect, buf: &mut Buffer) {
    let mut y = area.y + 1;
    for toast in app.toasts.iter().rev().take(4) {
        let color = match toast.severity {
            Severity::Information => theme::primary(),
            Severity::Warning => theme::warning(),
            Severity::Error => theme::error(),
        };
        let max = usize::from(area.width).saturating_sub(4).min(50);
        let mut source: Vec<Line<'static>> = Vec::new();
        if let Some(title) = &toast.title {
            source.push(Line::styled(title.clone(), theme::bold()));
        }
        source.extend(toast.text.split('\n').map(|l| Line::from(l.to_owned())));
        let lines: Vec<Line<'static>> =
            source.iter().flat_map(|l| wrap_line(l, max.max(1), &[])).collect();
        let inner_w = lines.iter().map(Line::width).max().unwrap_or(0);
        let w = u16::try_from(inner_w + 4).unwrap_or(area.width).min(area.width);
        let h = u16::try_from(lines.len() + 2).unwrap_or(3);
        if y + h > area.y + area.height {
            break;
        }
        let rect = Rect { x: area.x + area.width.saturating_sub(w + 1), y, width: w, height: h };
        Clear.render(rect, buf);
        let block = Block::default()
            .borders(Borders::ALL)
            .border_type(if app.glyphs.ascii { BorderType::Plain } else { BorderType::Rounded })
            .border_style(theme::fg(color));
        let inner = block.inner(rect);
        block.render(rect, buf);
        Paragraph::new(lines)
            .render(Rect { x: inner.x + 1, width: inner.width.saturating_sub(1), ..inner }, buf);
        y += h;
    }
}

/// The screen below Python's optional header bar.
fn below_header(app: &App, screen: Rect) -> Rect {
    let header_h = u16::from(app.header_visible()).min(screen.height);
    // Python's `#cache-expired-banner` row under the header.
    let banner_h = u16::from(app.cache_expiry_banner().is_some()).min(screen.height - header_h);
    let top = header_h + banner_h;
    Rect { y: screen.y + top, height: screen.height - top, ..screen }
}

/// Python's `#cache-expired-banner`: one centered row on the error color.
fn cache_expiry_banner(app: &App, screen: Rect, buf: &mut Buffer) {
    let Some(text) = app.cache_expiry_banner() else { return };
    let header_h = u16::from(app.header_visible()).min(screen.height);
    if screen.height <= header_h {
        return;
    }
    let area = Rect { y: screen.y + header_h, height: 1, ..screen };
    let style = Style::default().bg(theme::error()).fg(Color::White);
    buf.set_style(area, style);
    Paragraph::new(Line::styled(text, style))
        .alignment(ratatui::layout::Alignment::Center)
        .render(area, buf);
}

/// Python's `_StaticHeader` (Textual's `Header`): one row on the panel
/// color with `title — sub_title` centered between equal gutters, the
/// subtitle dimmed.
fn header_bar(app: &App, area: Rect, buf: &mut Buffer) {
    let style = Style::default().bg(theme::panel()).fg(theme::foreground());
    buf.set_style(area, style);
    let mut spans = vec![Span::styled(app.header.title.clone(), style)];
    if !app.header.sub_title.is_empty() {
        let dim = style.add_modifier(Modifier::DIM);
        spans.push(Span::styled(" \u{2014} ", dim));
        spans.push(Span::styled(app.header.sub_title.clone(), dim));
    }
    // Textual's 8-cell icon and clock gutters.
    let gutter = 8.min(area.width / 2);
    let inner = Rect { x: area.x + gutter, width: area.width - 2 * gutter, ..area };
    Paragraph::new(Line::from(spans))
        .alignment(ratatui::layout::Alignment::Center)
        .render(inner, buf);
}

/// Height of the transcript area of `area`, as [`draw`] lays it out.
fn chat_height(app: &App, area: Rect) -> u16 {
    let (input, _) = input_lines(app, usize::from(area.width));
    let input_h = u16::try_from(input.len().min(8) + 2).unwrap_or(3);
    let completion_h = match (&app.completion, &app.file_completion) {
        _ if app.prompt_search.is_some() => u16::try_from(
            app.prompt_search.as_ref().map_or(0, |s| s.lines(&app.glyphs, None).len()),
        )
        .unwrap_or(0),
        (Some((items, _)), _) => u16::try_from(items.len()).unwrap_or(0),
        (None, Some((rows, _))) => u16::try_from(rows.len()).unwrap_or(0),
        (None, None) => 0,
    };
    let panel_h = u16::try_from(panel_lines(app, area).len()).unwrap_or(0);
    area.height.saturating_sub(input_h + completion_h + panel_h + 2.min(area.height))
}

/// The subagent panel's rows (Python docks it above the composer).
fn panel_lines(app: &App, area: Rect) -> Vec<Line<'static>> {
    let frame =
        app.run_started.map_or(0, |start| crate::tui::subagent_panel::frame_at(start, app.now));
    app.subagent_panel.lines(&app.glyphs, usize::from(area.width), app.now, frame)
}

/// The transcript width: one column less for the scrollbar, which Python
/// hides in ASCII mode.
fn chat_width(app: &App, w: usize) -> usize {
    if app.show_scrollbar && !app.glyphs.ascii { w.saturating_sub(1).max(1) } else { w }
}

/// What a click at `(x, y)` of a screen `area` hits.
pub fn hit_test(app: &App, area: Rect, _x: u16, y: u16) -> Option<Hit> {
    if app.modal.is_some() {
        return None;
    }
    let area = below_header(app, area);
    let chat_h = chat_height(app, area);
    if y < area.y || y >= area.y + chat_h {
        return None;
    }
    let (lines, hits) = transcript_with_hits(app, chat_width(app, usize::from(area.width)));
    let height = usize::from(chat_h);
    let total = lines.len();
    let scroll = app.scroll.min(total.saturating_sub(height));
    let start = total.saturating_sub(height + scroll);
    hits.get(start + usize::from(y - area.y)).copied().flatten()
}

/// Draws the whole screen.
pub fn draw(frame: &mut Frame<'_>, app: &App) {
    let screen = frame.area();
    if app.header_visible() && screen.height > 0 {
        header_bar(app, Rect { height: 1, ..screen }, frame.buffer_mut());
    }
    cache_expiry_banner(app, screen, frame.buffer_mut());
    let area = below_header(app, screen);
    let w = usize::from(area.width);
    let (input, cursor) = input_lines(app, w);
    let input_h = u16::try_from(input.len().min(8) + 2).unwrap_or(3);
    let completion: Vec<Line<'static>> = match &app.completion {
        _ if app.prompt_search.is_some() => {
            app.prompt_search.as_ref().map_or_else(Vec::new, |s| s.lines(&app.glyphs, None))
        }
        Some((items, selected)) => items
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let line = Line::from(vec![
                    Span::styled(format!(" {}", c.name.trim_start_matches('/')), theme::bold()),
                    Span::styled(
                        format!("  {}", c.description),
                        if i == *selected { Style::default() } else { theme::dim() },
                    ),
                ]);
                if i == *selected {
                    line.style(
                        Style::default()
                            .bg(theme::primary())
                            .fg(Color::Black)
                            .add_modifier(Modifier::BOLD),
                    )
                } else {
                    line
                }
            })
            .collect(),
        None => match &app.file_completion {
            Some((rows, selected)) => rows
                .iter()
                .enumerate()
                .map(|(i, (label, hint))| {
                    let line = Line::from(vec![
                        Span::styled(format!(" {label}"), theme::bold()),
                        Span::styled(
                            format!("  {hint}"),
                            if i == *selected { Style::default() } else { theme::dim() },
                        ),
                    ]);
                    if i == *selected {
                        line.style(
                            Style::default()
                                .bg(theme::primary())
                                .fg(Color::Black)
                                .add_modifier(Modifier::BOLD),
                        )
                    } else {
                        line
                    }
                })
                .collect(),
            None => Vec::new(),
        },
    };
    let completion_h = u16::try_from(completion.len()).unwrap_or(0);
    let status_h = 2.min(area.height);
    let panel = panel_lines(app, area);
    let panel_h = u16::try_from(panel.len()).unwrap_or(0);
    let fixed = input_h + completion_h + status_h + panel_h;
    let chat_h = area.height.saturating_sub(fixed);
    let chat = Rect { height: chat_h, ..area };
    let panel_rect = Rect {
        y: area.y + chat_h,
        height: panel_h.min(area.height.saturating_sub(chat_h)),
        ..area
    };
    if panel_h > 0 {
        frame.render_widget(Paragraph::new(panel), panel_rect);
    }
    let input_rect = Rect {
        y: area.y + chat_h + panel_rect.height,
        height: input_h.min(area.height.saturating_sub(chat_h + panel_rect.height)),
        ..area
    };
    let completion_rect =
        Rect { y: input_rect.y + input_rect.height, height: completion_h, ..area };
    let status_rect =
        Rect { y: area.y + area.height.saturating_sub(status_h), height: status_h, ..area };

    let chat_w = chat_width(app, w);
    let lines = transcript(app, chat_w);
    let total = lines.len();
    let height = usize::from(chat_h);
    let max_scroll = total.saturating_sub(height);
    let scroll = app.scroll.min(max_scroll);
    let start = total.saturating_sub(height + scroll);
    let visible: Vec<Line<'static>> = lines.into_iter().skip(start).take(height).collect();
    frame.render_widget(Paragraph::new(visible), chat);
    if chat_w < w && max_scroll > 0 {
        // Python's `/scrollbar`: a one-column vertical scrollbar.
        let mut state = ratatui::widgets::ScrollbarState::new(max_scroll).position(start);
        frame.render_stateful_widget(
            ratatui::widgets::Scrollbar::new(ratatui::widgets::ScrollbarOrientation::VerticalRight)
                .begin_symbol(None)
                .end_symbol(None),
            chat,
            &mut state,
        );
    }

    let color = match app.editor.mode {
        InputMode::Normal => theme::primary(),
        InputMode::Shell => theme::error(),
        InputMode::ShellIncognito => theme::incognito(),
        InputMode::Command => theme::secondary(),
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(if app.glyphs.ascii { BorderType::Plain } else { BorderType::Rounded })
        .border_style(theme::fg(if app.approval.is_some() { theme::muted() } else { color }));
    let inner = block.inner(input_rect);
    frame.render_widget(block, input_rect);
    let visible_rows = usize::from(inner.height);
    let input_start = cursor.0.saturating_sub(visible_rows.saturating_sub(1));
    let shown: Vec<Line<'static>> =
        input.into_iter().skip(input_start).take(visible_rows).collect();
    frame.render_widget(Paragraph::new(shown), inner);
    if app.modal.is_none() && app.approval.is_none() {
        let x = inner.x + u16::try_from(cursor.1).unwrap_or(0).min(inner.width.saturating_sub(1));
        let y = inner.y
            + u16::try_from(cursor.0 - input_start)
                .unwrap_or(0)
                .min(inner.height.saturating_sub(1));
        frame.set_cursor_position(Position { x, y });
    }
    if completion_h > 0 {
        frame.render_widget(Paragraph::new(completion), completion_rect);
    }
    status_bar(app, status_rect, frame.buffer_mut());
    toasts(app, chat, frame.buffer_mut());
    match &app.modal {
        Some(Modal::Threads(picker)) => picker.render(area, frame.buffer_mut()),
        Some(Modal::Models(picker))
        | Some(Modal::ClassifierModels(picker))
        | Some(Modal::GraderModels(picker, _))
        | Some(Modal::SummaryModels(picker)) => picker.render(area, frame.buffer_mut()),
        Some(Modal::YoloNotice) => {
            let sep = app.glyphs.separator;
            let help =
                format!("Enter to enable YOLO {sep} m for Manual {sep} Esc to keep current mode");
            let body = crate::tui::approval_state::yolo_notice_body();
            notice(area, frame.buffer_mut(), "YOLO mode", &body, &help, app.glyphs);
        }
        Some(Modal::DebugConsole(console)) => {
            debug_console(area, frame.buffer_mut(), app, console);
        }
        Some(Modal::PromptClipboard(search)) => {
            prompt_clipboard(area, frame.buffer_mut(), search, app.glyphs);
        }
        Some(Modal::SkillTrust { skill, directory, .. }) => {
            let body = format!(
                "Skill **{skill}** resolves to **{directory}**, outside your trusted skill directories. Allowing reads instructions from there and remembers this location for future sessions."
            );
            notice(
                area,
                frame.buffer_mut(),
                "Allow skill from outside trusted directories?",
                &body,
                "Enter to allow, Esc to deny",
                app.glyphs,
            );
        }
        Some(Modal::ThreadName(editor)) => {
            let mut body = vec![Line::from(format!("{}\u{2502}", editor.input.text()))];
            if !editor.error.is_empty() {
                body.push(Line::styled(editor.error.clone(), theme::fg(theme::error())));
            }
            modal_panel(
                area,
                frame.buffer_mut(),
                "Rename thread",
                body,
                "Enter save / Esc cancel",
                app.glyphs,
                60,
            );
        }
        Some(Modal::Btw(screen)) => {
            btw_screen(area, frame.buffer_mut(), app, screen);
        }
        Some(Modal::CostBreakdown) => {
            let g = app.glyphs;
            let inner_w = usize::from(area.width.min(86).saturating_sub(4)).max(1);
            let body = markdown::render(
                &crate::approvals::hitl::sanitize_control_chars(
                    &app.format_cost_modal(),
                    true,
                    false,
                ),
                inner_w,
                g.bullet,
            );
            let help = format!("c copy {} Esc close", g.separator);
            modal_panel(area, frame.buffer_mut(), "Cost & Token Breakdown", body, &help, g, 86);
        }
        Some(Modal::ResumeBlocked(reason, index)) => {
            let g = app.glyphs;
            let text = format!("{reason}\n\nChoose what to do next.");
            let lines: Vec<Line<'static>> =
                text.lines().map(|l| Line::from(l.to_owned())).collect();
            let wrap = usize::from(area.width.min(72).saturating_sub(4)).max(1);
            let mut body = crate::tui::text::wrap_lines(&lines, wrap, &[]);
            body.push(Line::default());
            for (row, label) in ["Start a new session", "Exit"].into_iter().enumerate() {
                let cursor = if row == *index { g.cursor } else { " " };
                let line = Line::from(format!("{cursor} {label}"));
                body.push(if row == *index {
                    line.style(theme::fg(theme::primary()))
                } else {
                    line
                });
            }
            let help = format!(
                "{}/{}: navigate {s} Enter: select {s} Esc: exit",
                g.arrow_up,
                g.arrow_down,
                s = g.separator
            );
            modal_panel(area, frame.buffer_mut(), "Thread can't be resumed", body, &help, g, 72);
        }
        Some(Modal::CwdSwitch { target, settings_change, .. }) => {
            let g = app.glyphs;
            let settings_note = if *settings_change {
                "\n\nSwitching will also reload project-specific config like .env, MCP, skills, \
                 and AGENTS.md."
            } else {
                ""
            };
            let text = format!(
                "This thread was last used from:\n  {}\n\nYou're currently in:\n  {}\n\nSwitch \
                 if you want local context, project instructions, skills, MCP config, and env \
                 files to match the original directory. Stay here if you intentionally want to \
                 continue this thread against the current directory.{settings_note}",
                target.display(),
                app.config.cwd.display()
            );
            let lines: Vec<Line<'static>> =
                text.lines().map(|l| Line::from(l.to_owned())).collect();
            let wrap = usize::from(area.width.min(72).saturating_sub(4)).max(1);
            let body = crate::tui::text::wrap_lines(&lines, wrap, &[]);
            let help =
                format!("Enter: switch {s} Esc: stay in cwd {s} A: don't switch", s = g.separator);
            modal_panel(
                area,
                frame.buffer_mut(),
                "Switch to the thread's original directory?",
                body,
                &help,
                g,
                72,
            );
        }
        Some(Modal::Notifications(center)) => {
            let g = app.glyphs;
            let width = usize::from(area.width.min(72).saturating_sub(4)).max(1);
            if let Some((entry, index)) = &center.detail {
                let mut body: Vec<Line<'static>> = Vec::new();
                if !entry.body.is_empty() {
                    for line in entry.body.split('\n') {
                        body.push(Line::styled(line.to_owned(), theme::fg(theme::muted())));
                    }
                    body.push(Line::default());
                }
                for (i, action) in entry.actions.iter().enumerate() {
                    let cursor = if i == *index { g.cursor } else { " " };
                    let mut style = if action.primary { theme::bold() } else { Style::default() };
                    if i == *index {
                        style = style.add_modifier(Modifier::REVERSED);
                    }
                    body.push(Line::styled(format!(" {cursor} {}", action.label), style));
                }
                let body = crate::tui::text::wrap_lines(&body, width.min(64), &[]);
                let help = crate::tui::app::NotificationCenter::detail_help(&g);
                modal_panel(area, frame.buffer_mut(), &entry.title, body, &help, g, 68);
            } else {
                let mut body: Vec<Line<'static>> = Vec::new();
                let section = theme::fg(theme::muted()).add_modifier(Modifier::BOLD);
                body.push(Line::styled("Pending", section));
                if center.notifications.is_empty() {
                    body.push(Line::styled(
                        " No pending notifications.",
                        theme::fg(theme::muted()).add_modifier(Modifier::ITALIC),
                    ));
                }
                for (i, notification) in center.notifications.iter().enumerate() {
                    let selected = i == center.selected;
                    let cursor = if selected { g.cursor } else { " " };
                    let mut style = theme::bold();
                    if selected {
                        style = style.add_modifier(Modifier::REVERSED);
                    }
                    body.push(Line::styled(format!(" {cursor} {}", notification.title), style));
                }
                body.push(Line::default());
                body.push(Line::styled("Preferences", section));
                let on_settings = center.selected == center.notifications.len();
                let marker = if center.expanded {
                    g.disclosure_expanded
                } else if on_settings {
                    g.cursor
                } else {
                    " "
                };
                let mut style = theme::bold();
                if on_settings && !center.expanded {
                    style = style.add_modifier(Modifier::REVERSED);
                }
                body.push(Line::styled(format!(" {marker} Notification settings"), style));
                if center.expanded {
                    let suppressed = center.suppressed.clone().unwrap_or_default();
                    for (i, (key, label)) in
                        crate::notifications::WARNING_TOGGLES.iter().enumerate()
                    {
                        let shown = !suppressed.contains(*key);
                        let mark = if shown { g.checkbox_checked } else { g.checkbox_empty };
                        let mut style = Style::default();
                        if i == center.checkbox {
                            style = style.add_modifier(Modifier::REVERSED);
                        }
                        body.push(Line::styled(format!("   {mark} {label}"), style));
                    }
                }
                let body = crate::tui::text::wrap_lines(&body, width, &[]);
                let help = center.help(&g);
                modal_panel(area, frame.buffer_mut(), "Notifications", body, &help, g, 72);
            }
        }
        Some(Modal::RestartPrompt { label, verb, body }) => {
            let g = app.glyphs;
            let lines = vec![Line::from(body.clone())];
            let width = usize::from(area.width.min(60).saturating_sub(4)).max(1);
            let lines = crate::tui::text::wrap_lines(&lines, width, &[]);
            modal_panel(
                area,
                frame.buffer_mut(),
                &format!("{} {verb} {label}", g.checkmark),
                lines,
                "Enter to restart, Esc to defer",
                g,
                60,
            );
        }
        Some(Modal::Mcp(viewer)) => mcp_viewer(app, viewer, area, frame.buffer_mut()),
        Some(Modal::Plugins(manager)) => plugin_manager(app, manager, area, frame.buffer_mut()),
        Some(Modal::McpReconnect(prompt)) => {
            use crate::tui::app::McpReconnectPrompt;
            let g = app.glyphs;
            let (title, body, help) = match prompt {
                McpReconnectPrompt::Login(server) => (
                    format!("{} Connected to {server}", g.checkmark),
                    "Reconnect to load new tools.".to_owned(),
                    "Enter to reconnect, Esc to defer",
                ),
                McpReconnectPrompt::Disable(names) => (
                    "Apply MCP server changes?".to_owned(),
                    format!("Reconnect to apply the changes to {}.", names.join(", ")),
                    "Enter to reconnect, Esc to defer",
                ),
                McpReconnectPrompt::Force => (
                    "Force reconnect?".to_owned(),
                    "No MCP login is queued. Restart will drop the current session and reload \
                     all servers."
                        .to_owned(),
                    "Enter to restart, Esc to cancel",
                ),
            };
            let width = usize::from(area.width.min(60).saturating_sub(4)).max(1);
            let lines = crate::tui::text::wrap_lines(&[Line::from(body)], width, &[]);
            modal_panel(area, frame.buffer_mut(), &title, lines, help, g, 60);
        }
        Some(Modal::UpdateAvailable(modal)) => {
            let g = app.glyphs;
            let width = usize::from(area.width.min(68).saturating_sub(4)).max(1);
            let muted = theme::fg(theme::muted());
            let mut body: Vec<Line<'static>> = Vec::new();
            if !modal.entry.body.is_empty() {
                for line in modal.entry.body.lines() {
                    body.push(Line::styled(line.to_owned(), muted));
                }
                body.push(Line::default());
            }
            let mut body = crate::tui::text::wrap_lines(&body, width, &[]);
            let row = |selected: bool, text: String, style: Style| -> Line<'static> {
                let cursor = if selected { g.cursor } else { " " };
                let mut line = Line::styled(format!("{cursor} {text}"), style);
                if selected {
                    line = line.style(style.add_modifier(Modifier::REVERSED));
                }
                line
            };
            body.push(row(modal.selected == 0, "View changelog".into(), muted));
            body.push(Line::default());
            for (i, action) in modal.entry.actions.iter().enumerate() {
                let style = if action.primary { theme::bold() } else { Style::default() };
                body.push(row(modal.selected == i + 1, action.label.clone(), style));
            }
            let b = g.bullet;
            let help = format!(
                "{}/{} or Tab/Shift+Tab navigate {b} Enter select {b} Esc close",
                g.arrow_up, g.arrow_down
            );
            modal_panel(area, frame.buffer_mut(), &modal.entry.title, body, &help, g, 68);
        }
        Some(Modal::AuthManager(manager)) => {
            let g = app.glyphs;
            let width = usize::from(area.width.min(80).saturating_sub(4)).max(1);
            if let Some(codex) = &manager.codex {
                // Python's `CodexAuthScreen` and `CodexSignedInScreen`.
                let (title, body, help) = match codex {
                    crate::tui::app::CodexScreen::SignIn { url, expanded, .. } => {
                        let mut body = vec![
                            Line::from(
                                "Authorize Deep Agents to call ChatGPT Codex models on your \
                                 behalf. We will open your default browser to openai.com to sign \
                                 in.",
                            ),
                            Line::default(),
                            Line::from(codex.status_text()),
                        ];
                        // Python's collapsed "Browser URL" `Collapsible`.
                        body.push(Line::default());
                        let symbol =
                            if *expanded { g.disclosure_expanded } else { g.disclosure_collapsed };
                        body.push(Line::styled(format!("{symbol} Browser URL"), theme::dim()));
                        if *expanded && let Some(url) = url {
                            body.push(Line::styled(
                                url.clone(),
                                theme::fg(theme::primary()).add_modifier(Modifier::UNDERLINED),
                            ));
                        }
                        let help =
                            format!("Esc cancel {} a browser window will open shortly", g.bullet);
                        ("Sign in with ChatGPT", body, help)
                    }
                    crate::tui::app::CodexScreen::SignedIn(_) => {
                        let help =
                            format!("S sign out {b} R sign in again {b} Esc close", b = g.bullet);
                        ("ChatGPT sign-in", vec![Line::from(codex.status_text())], help)
                    }
                };
                let body = crate::tui::text::wrap_lines(&body, width.min(76), &[]);
                modal_panel(area, frame.buffer_mut(), title, body, &help, g, 80);
            } else if let Some((provider, extra)) = &manager.install {
                let label = crate::auth_ui::builtin_display_name(provider);
                let package = crate::auth_ui::provider_package_name(provider)
                    .unwrap_or_else(|| extra.clone());
                let body = vec![Line::from(format!(
                    "To add a key for {label}, dcode needs to install the {package} \
                     integration. This will add the provider package to your dcode environment."
                ))];
                let body = crate::tui::text::wrap_lines(&body, width.min(64), &[]);
                modal_panel(
                    area,
                    frame.buffer_mut(),
                    &format!("Install {label} support?"),
                    body,
                    "Enter to install, Esc to cancel",
                    g,
                    68,
                );
            } else {
                let mut body: Vec<Line<'static>> = vec![Line::from(format!(
                    "Lists installed model providers, services like web search, and any \
                     providers you've configured in {}. Greyed-out providers aren't installed \
                     yet \u{2014} select one to install it. Docs",
                    app.config.config_display
                ))];
                if let Some(warning) = &manager.warning {
                    body.push(Line::default());
                    body.push(Line::styled(warning.clone(), theme::fg(theme::error())));
                }
                body.push(Line::default());
                let mut body = crate::tui::text::wrap_lines(&body, width, &[]);
                for (i, row) in manager.rows.iter().enumerate() {
                    let selected = i == manager.index;
                    let cursor = if selected { g.cursor } else { " " };
                    let mut line = match &row.state {
                        None => Line::from(vec![
                            Span::styled(format!("{cursor} {}", row.name), theme::dim()),
                            Span::raw("  "),
                            Span::styled("[not installed]", theme::dim()),
                        ]),
                        Some(state) => {
                            let style = match state {
                                crate::auth_ui::AuthState::Stored => {
                                    theme::fg(theme::success()).add_modifier(Modifier::BOLD)
                                }
                                crate::auth_ui::AuthState::Missing
                                | crate::auth_ui::AuthState::Codex { configured: false, .. } => {
                                    theme::fg(theme::warning()).add_modifier(Modifier::BOLD)
                                }
                                crate::auth_ui::AuthState::Codex { configured: true, .. } => {
                                    theme::fg(theme::success()).add_modifier(Modifier::BOLD)
                                }
                                _ => theme::fg(theme::muted()),
                            };
                            Line::from(vec![
                                Span::raw(format!("{cursor} {}", row.name)),
                                Span::raw("  "),
                                Span::styled(state.badge(), style),
                            ])
                        }
                    };
                    if selected {
                        line = line.style(Style::default().add_modifier(Modifier::REVERSED));
                    }
                    body.push(line);
                }
                let action = manager.rows.get(manager.index).map_or("select", |r| r.action());
                let b = g.bullet;
                let help = format!(
                    "{}/{} or Tab/Shift+Tab navigate {b} Enter {action} {b} Esc close",
                    g.arrow_up, g.arrow_down
                );
                modal_panel(area, frame.buffer_mut(), "Manage API keys", body, &help, g, 80);
            }
        }
        Some(Modal::ThreadAgentSwitch { thread, agent }) => {
            let g = app.glyphs;
            let body = vec![
                Line::from(format!(
                    "Thread {thread} belongs to agent {agent}, but {} is active.",
                    app.config.assistant_id
                )),
                Line::default(),
                Line::from(format!(
                    "Switch to {agent} and resume this thread? The local agent server will \
                     restart. Your saved default agent will not change."
                )),
            ];
            let wrap = usize::from(area.width.min(64).saturating_sub(4)).max(1);
            let body = crate::tui::text::wrap_lines(&body, wrap, &[]);
            let help = format!("Enter: switch and resume {} Esc: cancel", g.separator);
            modal_panel(area, frame.buffer_mut(), "Switch agents to resume?", body, &help, g, 64);
        }
        Some(Modal::Agents(picker)) => {
            let g = app.glyphs;
            let mut body: Vec<Line<'static>> = Vec::new();
            let help = if picker.names.is_empty() {
                body.push(Line::styled(
                    format!(
                        "No agents found in {}.\nRun dcode with -a <name> to create one.",
                        app.config.agents_root_display()
                    ),
                    theme::fg(theme::muted()),
                ));
                format!("{} Esc close", g.bullet)
            } else {
                body.push(Line::styled(
                    "Switching restarts the agent and starts a new thread.",
                    theme::fg(theme::muted()),
                ));
                body.push(Line::default());
                for (index, name) in picker.names.iter().enumerate() {
                    let row = picker.row(name, &app.config.assistant_id);
                    body.push(if index == picker.index {
                        Line::styled(
                            row,
                            theme::fg(theme::primary()).add_modifier(Modifier::REVERSED),
                        )
                    } else {
                        Line::from(row)
                    });
                }
                format!(
                    "{}/{} or Tab/Shift+Tab navigate {b} Enter select\nCtrl+S set default {b} \
                     Esc cancel",
                    g.arrow_up,
                    g.arrow_down,
                    b = g.bullet
                )
            };
            let help = match &picker.notice {
                Some((notice, _)) => notice.clone(),
                None => help,
            };
            modal_panel(area, frame.buffer_mut(), "Select Agent", body, &help, g, 60);
        }
        Some(Modal::Theme(picker)) => {
            let g = app.glyphs;
            let rows = app.theme_rows(picker);
            let body: Vec<Line<'static>> = rows
                .into_iter()
                .enumerate()
                .map(|(index, row)| {
                    if index == picker.index {
                        Line::styled(
                            row,
                            theme::fg(theme::primary()).add_modifier(Modifier::REVERSED),
                        )
                    } else {
                        Line::from(row)
                    }
                })
                .collect();
            let help = format!(
                "{}/{} or Tab/Shift+Tab navigate {b} Enter select {b} Esc cancel\nN \
                 labels/keys  {b}  T set for this terminal",
                g.arrow_up,
                g.arrow_down,
                b = g.bullet
            );
            modal_panel(area, frame.buffer_mut(), "Select Theme", body, &help, g, 60);
        }
        Some(Modal::InstallPackage(package)) => {
            let body = vec![Line::from(vec![
                Span::raw("Installing "),
                Span::styled(package.clone(), theme::bold().add_modifier(Modifier::UNDERLINED)),
                Span::raw(" runs third-party code in the dcode environment."),
            ])];
            modal_panel(
                area,
                frame.buffer_mut(),
                "Install package?",
                body,
                "Enter to install, Esc to cancel",
                app.glyphs,
                64,
            );
        }
        Some(Modal::Context(usage)) => {
            let g = app.glyphs;
            let inner_w =
                usize::from(area.width.saturating_mul(94) / 100).min(120).saturating_sub(6);
            let body = usage.lines(inner_w.max(1), g.ascii, g.bullet);
            let width = u16::try_from(inner_w + 6).unwrap_or(120);
            modal_panel(area, frame.buffer_mut(), "", body, "Esc to close", g, width);
        }
        Some(Modal::ColdCache(modal)) => cold_cache_modal(app, modal, area, frame.buffer_mut()),
        Some(Modal::CostWarning { cost_usd, threshold }) => {
            let body = vec![Line::from(format!(
                "Estimated session cost is {}, above the configured {} threshold. Consider \
                 /offload to reduce context usage or /clear to start a new thread.",
                crate::session_stats::format_cost(*cost_usd),
                crate::session_stats::format_cost(*threshold)
            ))];
            modal_panel(
                area,
                frame.buffer_mut(),
                "Session cost warning",
                body,
                "Enter or Esc: dismiss",
                app.glyphs,
                60,
            );
        }
        Some(Modal::Effort(selector)) => {
            let g = app.glyphs;
            let mut body = vec![
                Line::styled(selector.subtitle(), theme::dim())
                    .alignment(ratatui::layout::Alignment::Center),
                Line::from(""),
            ];
            for (index, effort) in selector.efforts.iter().enumerate() {
                let (label, suffix) = selector.label(effort);
                let style = if index == selector.selected {
                    theme::fg(theme::primary()).add_modifier(Modifier::REVERSED)
                } else {
                    ratatui::style::Style::default()
                };
                body.push(Line::from(vec![
                    Span::styled(label, style),
                    Span::styled(suffix, theme::dim()),
                ]));
            }
            let help = format!(
                "{}/{} or Tab/Shift+Tab navigate {b} Enter select {b} Esc cancel",
                g.arrow_up,
                g.arrow_down,
                b = g.bullet
            );
            modal_panel(area, frame.buffer_mut(), "Select Reasoning Effort", body, &help, g, 54);
        }
        Some(Modal::AutoNotice { .. }) => {
            let help = format!("Enter switch to Auto {} Esc cancel", app.glyphs.separator);
            notice(
                area,
                frame.buffer_mut(),
                "Auto mode",
                &app.auto_notice_body(),
                &help,
                app.glyphs,
            );
        }
        None => {}
    }
    if let Some(prompt) = &app.auth_prompt {
        auth_prompt(app, prompt, area, frame.buffer_mut());
    }
    if let Some(login) = &app.mcp.login {
        mcp_login(app, login, area, frame.buffer_mut());
    }
    if let Some(progress) = app.update_progress.as_ref().filter(|p| p.visible) {
        update_progress(app, progress, area, frame.buffer_mut());
    }
}

/// Python's `YoloModeNoticeScreen` / `AutoModeNoticeScreen`: a centered box
/// of width 72 with a title, a Markdown body and an italic help row.
/// A centered box with a title, body lines (the newest kept when they do
/// not fit) and an italic help row.
fn modal_panel(
    area: Rect,
    buf: &mut Buffer,
    title: &str,
    body: Vec<Line<'static>>,
    help: &str,
    glyphs: TuiGlyphs,
    max_width: u16,
) {
    let border = theme::fg(theme::primary());
    modal_panel_bordered(area, buf, title, body, help, glyphs, max_width, border);
}

#[allow(clippy::too_many_arguments)]
fn modal_panel_bordered(
    area: Rect,
    buf: &mut Buffer,
    title: &str,
    body: Vec<Line<'static>>,
    help: &str,
    glyphs: TuiGlyphs,
    max_width: u16,
    border: Style,
) {
    let width = area.width.min(max_width);
    let mut lines = if title.is_empty() {
        Vec::new()
    } else {
        vec![Line::styled(title.to_owned(), theme::bold()), Line::from("")]
    };
    let room = usize::from(area.height).saturating_sub(6);
    let skip = body.len().saturating_sub(room);
    lines.extend(body.into_iter().skip(skip));
    lines.push(Line::from(""));
    // The help row wraps like Textual's `Static` when it overflows.
    let help_width = usize::from(width.saturating_sub(4)).max(1);
    let help_style = theme::dim().add_modifier(Modifier::ITALIC);
    let help_lines: Vec<Line<'static>> =
        help.split('\n').map(|row| Line::styled(row.to_owned(), help_style)).collect();
    for line in wrap_lines(&help_lines, help_width, &[]) {
        lines.push(line.alignment(ratatui::layout::Alignment::Center));
    }
    let height = u16::try_from(lines.len() + 2).unwrap_or(u16::MAX).min(area.height);
    let rect = Rect {
        x: area.x + (area.width - width) / 2,
        y: area.y + (area.height - height) / 2,
        width,
        height,
    };
    Clear.render(rect, buf);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(if glyphs.ascii { BorderType::Plain } else { BorderType::Rounded })
        .border_style(border)
        .padding(ratatui::widgets::Padding::horizontal(1));
    let inner = block.inner(rect);
    block.render(rect, buf);
    Paragraph::new(lines).wrap(ratatui::widgets::Wrap { trim: false }).render(inner, buf);
}

/// Python's `BtwScreen`: description, exchanges, spinner, editor and help.
fn btw_screen(area: Rect, buf: &mut Buffer, app: &App, screen: &crate::tui::app::BtwScreen) {
    let g = app.glyphs;
    let width = area.width.min(100);
    let inner_w = usize::from(width.saturating_sub(4)).max(1);
    let mut body = vec![Line::styled(
        "Ask a quick question without interrupting your conversation.".to_owned(),
        theme::dim(),
    )];
    for (index, exchange) in screen.exchanges.iter().enumerate() {
        body.push(Line::from(""));
        body.push(Line::styled(format!("> {}", exchange.question), theme::bold()));
        if !exchange.answer.is_empty() {
            body.extend(markdown::render(&exchange.answer, inner_w, g.bullet));
        }
        if let Some(error) = &exchange.error {
            body.push(Line::styled(error.clone(), theme::fg(theme::error())));
        }
        let last = index + 1 == screen.exchanges.len();
        if last && screen.pending && exchange.answer.is_empty() {
            let frames = g.spinner_frames;
            body.push(Line::styled(
                format!("{} Thinking...", frames[app.frame % frames.len()]),
                theme::dim(),
            ));
        }
    }
    body.push(Line::from(""));
    let text = screen.input.text();
    if text.is_empty() {
        body.push(Line::styled(format!("\u{2502}{}", screen.placeholder()), theme::dim()));
    } else {
        for line in format!("{text}\u{2502}").lines() {
            body.push(Line::from(line.to_owned()));
        }
    }
    let help = screen.help(g.bullet, &app.config.newline_shortcut);
    modal_panel(area, buf, "/btw", body, &help, g, 100);
}

/// Python's `DebugConsoleScreen`: snapshot, level filter, log tail and help.
fn debug_console(area: Rect, buf: &mut Buffer, app: &App, console: &crate::tui::app::DebugConsole) {
    let glyphs = app.glyphs;
    let width = area.width.saturating_sub(4).max(1);
    let height = area.height.saturating_sub(2).max(1);
    let rect = Rect { x: area.x + (area.width - width) / 2, y: area.y + 1, width, height };
    Clear.render(rect, buf);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(if glyphs.ascii { BorderType::Plain } else { BorderType::Rounded })
        .border_style(theme::fg(theme::primary()))
        .padding(ratatui::widgets::Padding::horizontal(1));
    let inner = block.inner(rect);
    block.render(rect, buf);
    let snapshot = app.debug_snapshot();
    let label_w = snapshot.iter().map(|(l, _)| l.chars().count()).max().unwrap_or(0);
    let mut lines = vec![Line::styled("Debug Console", theme::bold()), Line::from("")];
    for (label, value) in snapshot {
        lines.push(Line::from(vec![
            Span::styled(format!("{label:<label_w$}  "), theme::dim()),
            Span::raw(value),
        ]));
    }
    lines.push(Line::from(""));
    let options = crate::tui::app::filter_options();
    let current = options.get(console.filter).map_or("All", |(label, _)| label);
    lines.push(Line::from(vec![
        Span::styled("Level ", theme::dim()),
        Span::styled(format!("< {current} >"), theme::bold()),
    ]));
    lines.push(Line::from(""));
    let help_rows = 1;
    let room = usize::from(inner.height).saturating_sub(lines.len() + help_rows);
    let records = app.debug_records(console);
    let shown: Vec<Line<'static>> = records
        .iter()
        .enumerate()
        .map(|(i, record)| {
            let level_style = match record.level.as_str() {
                "INFO" => theme::fg(Color::Cyan),
                "WARNING" => theme::fg(Color::Yellow),
                "ERROR" => theme::fg(Color::Red),
                "CRITICAL" => theme::fg(Color::Red).add_modifier(Modifier::BOLD),
                _ => theme::dim(),
            };
            let line = Line::from(vec![
                Span::styled(record.timestamp.clone(), theme::dim()),
                Span::raw(" "),
                Span::styled(format!("{:<8}", record.level), level_style),
                Span::raw(" "),
                Span::styled(record.logger.clone(), theme::dim()),
                Span::raw(" "),
                Span::raw(record.message.replace('\n', " ")),
            ]);
            if console.selected == Some(i) {
                line.style(Style::default().add_modifier(Modifier::REVERSED))
            } else {
                line
            }
        })
        .collect();
    // The tail, or the window around the selection.
    let end = console.selected.map_or(shown.len(), |i| (i + 1).max(room).min(shown.len()));
    let start = end.saturating_sub(room);
    lines.extend(shown[start..end].iter().cloned());
    while lines.len() + help_rows < usize::from(inner.height) {
        lines.push(Line::from(""));
    }
    let sep = glyphs.separator;
    lines.push(Line::styled(
        format!("Esc close {sep} Ctrl+X clear {sep} c copy visible logs {sep} Enter copy line"),
        theme::dim().add_modifier(Modifier::ITALIC),
    ));
    Paragraph::new(lines).render(inner, buf);
}

/// Python's `PromptClipboardScreen`: filter, rows, preview and help.
fn prompt_clipboard(
    area: Rect,
    buf: &mut Buffer,
    search: &crate::tui::prompt_search::PromptSearch,
    glyphs: TuiGlyphs,
) {
    use crate::tui::prompt_search::prompt_title;
    let width = area.width.saturating_sub(4).min(100);
    let height = area.height.saturating_sub(2).min(30);
    let rect = Rect {
        x: area.x + (area.width - width) / 2,
        y: area.y + (area.height - height) / 2,
        width,
        height,
    };
    Clear.render(rect, buf);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(if glyphs.ascii { BorderType::Plain } else { BorderType::Rounded })
        .border_style(theme::fg(theme::primary()))
        .padding(ratatui::widgets::Padding::horizontal(1));
    let inner = block.inner(rect);
    block.render(rect, buf);
    let filtered = search.filtered();
    let query = search.query.text();
    let mut lines = vec![
        Line::styled("Prompt Clipboard", theme::bold()),
        if query.is_empty() {
            Line::styled("Search submitted prompts", theme::dim())
        } else {
            Line::raw(query)
        },
        Line::from(""),
    ];
    let inner_h = usize::from(inner.height);
    // Rows get half the room; the preview and help the rest.
    let rows = inner_h.saturating_sub(8).max(1) / 2;
    if filtered.is_empty() {
        let message = if search.prompts.is_empty() {
            "No prompts yet. Submitted prompts appear here."
        } else {
            "No matching prompts."
        };
        lines.push(Line::styled(message, theme::dim()));
    } else {
        let start = search.index.saturating_sub(rows - 1).min(filtered.len().saturating_sub(rows));
        for (i, prompt) in filtered.iter().enumerate().skip(start).take(rows) {
            let line = Line::styled(prompt_title(prompt), theme::bold());
            lines.push(if i == search.index {
                line.style(
                    Style::default()
                        .bg(theme::primary())
                        .fg(Color::Black)
                        .add_modifier(Modifier::BOLD),
                )
            } else {
                line
            });
        }
    }
    lines.push(Line::from(""));
    lines.push(Line::styled("Preview", theme::dim()));
    let help_rows = 2;
    let room = inner_h.saturating_sub(lines.len() + help_rows);
    if let Some(prompt) = filtered.get(search.index) {
        let w = usize::from(inner.width).max(1);
        let preview: Vec<Line<'static>> = prompt
            .split('\n')
            .flat_map(|l| crate::tui::text::wrap_line(&Line::raw(l.to_owned()), w, &[]))
            .take(room)
            .collect();
        lines.extend(preview);
    }
    while lines.len() + help_rows < inner_h {
        lines.push(Line::from(""));
    }
    let sep = format!("  {}  ", glyphs.bullet);
    lines.push(Line::from(""));
    lines.push(Line::styled(
        [
            format!("{}/{} navigate", glyphs.arrow_up, glyphs.arrow_down),
            "Tab/Enter insert".to_owned(),
            "Ctrl+C copy".to_owned(),
            "Esc cancel".to_owned(),
        ]
        .join(&sep),
        theme::dim(),
    ));
    Paragraph::new(lines).render(inner, buf);
}

fn notice(area: Rect, buf: &mut Buffer, title: &str, body: &str, help: &str, glyphs: TuiGlyphs) {
    let width = area.width.min(72);
    let inner_w = usize::from(width.saturating_sub(4)).max(1);
    let mut lines = vec![Line::styled(title.to_owned(), theme::bold()), Line::from("")];
    lines.extend(markdown::render(body, inner_w, glyphs.bullet));
    lines.push(Line::from(""));
    lines.push(
        Line::styled(help.to_owned(), theme::dim().add_modifier(Modifier::ITALIC))
            .alignment(ratatui::layout::Alignment::Center),
    );
    let height = u16::try_from(lines.len() + 2).unwrap_or(u16::MAX).min(area.height);
    let rect = Rect {
        x: area.x + (area.width - width) / 2,
        y: area.y + (area.height - height) / 2,
        width,
        height,
    };
    Clear.render(rect, buf);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(if glyphs.ascii { BorderType::Plain } else { BorderType::Rounded })
        .border_style(theme::fg(theme::warning()))
        .padding(ratatui::widgets::Padding::horizontal(1));
    let inner = block.inner(rect);
    block.render(rect, buf);
    Paragraph::new(lines).render(inner, buf);
}

/// Python's `AuthPromptScreen` (and its `DeleteCredentialConfirmScreen`).
fn auth_prompt(app: &App, prompt: &crate::tui::app::AuthPrompt, area: Rect, buf: &mut Buffer) {
    use crate::tui::app::PromptField;
    let g = app.glyphs;
    let probe = &prompt.probe;
    if prompt.confirm_delete {
        modal_panel(
            area,
            buf,
            "",
            vec![Line::from(format!("Delete stored API key for {}?", prompt.provider))],
            "Enter to confirm, Esc to cancel",
            g,
            60,
        );
        return;
    }
    let width = usize::from(area.width.min(72).saturating_sub(4)).max(1);
    let muted = theme::fg(theme::muted());
    let mut body: Vec<Line<'static>> = Vec::new();
    let env_from = matches!(probe.state, crate::auth_ui::AuthState::Env(_));
    if let Some(var) = &probe.active_env_var {
        let scoped = var.starts_with(crate::env::ENV_PREFIX);
        let color = if scoped { theme::warning() } else { theme::success() };
        body.push(Line::from(vec![
            Span::styled("Current key is set from environment variable ", theme::fg(color)),
            Span::styled(var.clone(), theme::fg(color).add_modifier(Modifier::BOLD)),
            Span::styled(".", theme::fg(color)),
        ]));
        let note = if scoped {
            format!(
                "This scoped env var takes priority. A saved key will be used only when {var} is \
                 unset."
            )
        } else {
            "Paste a key below to use a different key for dcode.".to_owned()
        };
        body.push(Line::styled(note, muted.add_modifier(Modifier::ITALIC)));
        body.push(Line::default());
    }
    let (text, label, url, notices) = &probe.instructions;
    body.push(Line::from(vec![
        Span::raw(text.clone()),
        Span::styled(label.clone(), theme::fg(theme::primary()).add_modifier(Modifier::UNDERLINED)),
    ]));
    let _ = url;
    for notice in notices {
        body.push(Line::styled(notice.clone(), muted.add_modifier(Modifier::ITALIC)));
    }
    body.push(Line::default());
    if let Some(warning) = &probe.store_warning {
        body.push(Line::styled(warning.clone(), theme::fg(theme::error())));
        body.push(Line::default());
    }
    let field = |value: &str, placeholder: &str, focused: bool, secret: bool| -> Line<'static> {
        let border = if focused { theme::fg(theme::primary()) } else { muted };
        let content = if value.is_empty() {
            Span::styled(placeholder.to_owned(), muted)
        } else if secret {
            Span::raw("\u{2022}".repeat(value.chars().count()))
        } else {
            Span::raw(value.to_owned())
        };
        Line::from(vec![Span::styled(if focused { "\u{258c} " } else { "  " }, border), content])
    };
    let placeholder = if probe.has_existing {
        "Paste a new key to replace the stored one"
    } else {
        "Paste your API key"
    };
    body.push(field(&prompt.key, placeholder, prompt.focus == PromptField::Key, true));
    body.push(Line::default());
    if prompt.is_langsmith() {
        body.push(Line::from(
            "dcode stores the above key locally and turns on LangSmith tracing. To pause tracing \
             without removing the key, set DEEPAGENTS_CODE_LANGSMITH_TRACING=false.",
        ));
        body.push(Line::default());
    } else if !crate::auth_ui::is_service(&prompt.provider) {
        body.push(Line::styled(
            format!(
                "dcode stores the above key locally and uses it when you select {} models.",
                probe.name
            ),
            muted,
        ));
        body.push(Line::default());
    }
    let marker = if prompt.advanced { g.disclosure_expanded } else { g.disclosure_collapsed };
    body.push(Line::styled(format!("{marker} Advanced (F2)"), muted));
    if prompt.advanced
        && let Some(var) = &prompt.env_var
    {
        body.push(Line::styled(
            format!(
                "Environment variables: DEEPAGENTS_CODE_{var} (dcode only, highest priority) \
                     or {var} (shared, lowest priority). Put either in the project .env or {}; \
                     press Ctrl+R in this dialog to reload. New shell exports require restarting \
                     the app. Configuration docs.",
                probe.dotenv_display
            ),
            muted,
        ));
    }
    if prompt.is_langsmith() {
        if let Some(notice) = &probe.endpoint_env_notice {
            body.push(Line::styled(notice.clone(), muted));
        }
        if prompt.advanced {
            body.push(Line::styled("LangSmith region", theme::bold()));
            for region in crate::auth_ui::Region::ALL {
                let mark = if region == prompt.region { g.circle_filled } else { g.circle_empty };
                let mut style = Style::default();
                if prompt.focus == PromptField::Region && region == prompt.region {
                    style = style.add_modifier(Modifier::REVERSED);
                }
                body.push(Line::styled(format!("  {mark} {}", region.label()), style));
            }
            if prompt.region == crate::auth_ui::Region::Custom {
                body.push(field(
                    &prompt.base_url,
                    "https://my-langsmith.example.com",
                    prompt.focus == PromptField::BaseUrl,
                    false,
                ));
                body.push(Line::styled(
                    "Point tracing at a self-hosted or proxied LangSmith. Sets LANGSMITH_ENDPOINT; \
                     must be an http(s) URL.",
                    muted,
                ));
            }
            body.push(Line::styled("Project name", theme::bold()));
            body.push(field(
                &prompt.project,
                "LANGSMITH_PROJECT (default: deepagents-code)",
                prompt.focus == PromptField::Project,
                false,
            ));
            body.push(Line::styled(
                "Route agent traces to this LangSmith project. Leave blank to use the default \
                 deepagents-code.",
                muted,
            ));
        }
    } else if prompt.advanced {
        body.push(Line::styled("Base URL override", theme::bold()));
        body.push(field(&prompt.base_url, "Base URL", prompt.focus == PromptField::BaseUrl, false));
        body.push(Line::styled(probe.base_url_hint.clone(), muted));
    }
    if let Some(error) = &prompt.error {
        body.push(Line::styled(error.clone(), theme::fg(theme::error())));
    }
    let body = crate::tui::text::wrap_lines(&body, width, &[]);
    let prefix = match &probe.active_env_var {
        Some(var) if var.starts_with(crate::env::ENV_PREFIX) => format!("{} ", g.warning),
        _ if env_from => format!("{} ", g.checkmark),
        _ => String::new(),
    };
    let title = if probe.has_existing {
        format!("{prefix}Replace key for {} (stored)", probe.name)
    } else if env_from {
        format!("{prefix}Replace key for {}", probe.name)
    } else {
        format!("{prefix}API key for {}", probe.name)
    };
    modal_panel(area, buf, &title, body, &prompt.help(&g), g, 72);
}

/// Python's `UpdateProgressScreen`.
fn update_progress(
    app: &App,
    progress: &crate::tui::app::UpdateProgress,
    area: Rect,
    buf: &mut Buffer,
) {
    let g = app.glyphs;
    let width = usize::from(area.width.min(78).saturating_sub(4)).max(1);
    let muted = theme::fg(theme::muted());
    let glyph = match progress.done_glyph {
        Some(glyph) => glyph.to_owned(),
        None if progress.done => g.checkmark.to_owned(),
        None => {
            let frames = g.spinner_frames;
            frames[app.frame % frames.len().max(1)].to_owned()
        }
    };
    let mut body: Vec<Line<'static>> = vec![Line::from(vec![
        Span::styled(format!("{glyph} "), theme::fg(theme::primary())),
        Span::raw(progress.status.clone()),
    ])];
    if progress.details_visible {
        body.push(Line::default());
        body.push(Line::styled(format!("Running command: {}", progress.command), muted));
        body.push(Line::default());
        let shown = progress.tail.len().saturating_sub(10);
        for line in progress.tail.iter().skip(shown) {
            body.push(Line::styled(line.clone(), muted));
        }
        for _ in progress.tail.len().min(10)..10 {
            body.push(Line::default());
        }
        body.push(Line::default());
        body.push(Line::styled(format!("Log: {}", progress.log_path.display()), muted));
    }
    let body = crate::tui::text::wrap_lines(&body, width, &[]);
    modal_panel(area, buf, "Updating dcode", body, &progress.help(&g), g, 78);
}

/// Python's `_format_duration`.
fn mcp_duration(ms: u64) -> String {
    if ms < 1000 { format!("{ms} ms") } else { format!("{:.1} s", ms as f64 / 1000.0) }
}

/// Python's `_render_server_header`.
fn mcp_server_header(
    server: &crate::mcp::McpServerInfo,
    visible: usize,
    g: TuiGlyphs,
    selected: bool,
) -> Line<'static> {
    let (glyph, color) = match server.status.as_str() {
        "ok" => (g.checkmark, theme::success()),
        "unauthenticated" | "untrusted" => (g.warning, theme::warning()),
        "awaiting_reconnect" => (g.circle_empty, theme::warning()),
        "disabled" => (g.pause, theme::muted()),
        _ => (g.error, theme::error()),
    };
    let dim = if selected { Style::default() } else { theme::dim() };
    let indicator = Style::default().fg(color);
    let mut spans = vec![
        Span::styled(format!("{glyph} "), indicator),
        Span::styled(server.name.clone(), theme::bold()),
    ];
    if server.name.starts_with("plugin__") {
        spans.push(Span::styled(" (plugin)", dim));
    }
    let b = g.bullet;
    let transport = Span::styled(format!(" {}", server.transport), dim);
    let inline = |text: &Option<String>| {
        crate::tui::app::sanitize_inline(
            text.as_deref().unwrap_or_default(),
            crate::tui::app::INLINE_TEXT_LIMIT,
        )
    };
    match server.status.as_str() {
        "ok" => {
            let label = if visible == 1 { "tool" } else { "tools" };
            let mut summary = format!(" {} {b} {visible} {label}", server.transport);
            if let Some(ms) = server.duration_ms {
                summary.push_str(&format!(" {b} {}", mcp_duration(ms)));
            }
            spans.push(Span::styled(summary, dim));
        }
        "unauthenticated" => {
            spans.push(transport);
            spans.push(Span::styled(format!(" {b} {}", server.status), indicator));
        }
        "awaiting_reconnect" => {
            spans.push(transport);
            spans.push(Span::styled(format!(" {b} ready to load"), indicator));
            spans.push(Span::styled(" \u{2014} Ctrl+R to load tools", dim));
        }
        "disabled" | "untrusted" => {
            spans.push(transport);
            let label = if server.status == "disabled" { "disabled" } else { "needs approval" };
            spans.push(Span::styled(format!(" {b} {label}"), indicator));
            let error = inline(&server.error);
            if !error.is_empty() {
                spans.push(Span::styled(format!(" \u{2014} {error}"), dim));
            }
        }
        _ => {
            spans.push(transport);
            spans.push(Span::styled(format!(" {b} {}", server.status), indicator));
            if let Some(ms) = server.duration_ms {
                spans.push(Span::styled(format!(" {b} after {}", mcp_duration(ms)), dim));
            }
        }
    }
    Line::from(spans)
}

/// Python's `MCPToolItem` label: one line collapsed, several expanded.
fn mcp_tool_lines(
    tool: &crate::mcp::McpToolInfo,
    expanded: bool,
    selected: bool,
    width: usize,
) -> Vec<Line<'static>> {
    let desc_style = if selected { Style::default() } else { theme::dim() };
    let name = tool.name.clone();
    let description = tool.description.clone();
    if !expanded {
        if description.is_empty() {
            return vec![Line::from(format!("  {name}"))];
        }
        let prefix = 2 + char_len(&name) + 1;
        let avail = width.saturating_sub(prefix + 1);
        let text = if avail > 0 && char_len(&description) > avail {
            let cut = avail.saturating_sub(" (...)".len());
            format!("{} (...)", take_chars(&description, cut))
        } else {
            description
        };
        return vec![Line::from(vec![
            Span::raw(format!("  {name} ")),
            Span::styled(text, desc_style),
        ])];
    }
    let mut lines = vec![Line::from(vec![Span::raw("  "), Span::styled(name, theme::bold())])];
    if !description.is_empty() {
        for (i, part) in description.split('\n').enumerate() {
            let indent = if i == 0 { "    " } else { "" };
            lines.push(Line::styled(format!("{indent}{part}"), desc_style));
        }
    }
    let schema = tool.input_schema.as_ref().and_then(serde_json::Value::as_object);
    let properties = schema
        .and_then(|s| s.get("properties"))
        .and_then(serde_json::Value::as_object)
        .filter(|p| !p.is_empty());
    if let (Some(schema), Some(properties)) = (schema, properties) {
        let required: Vec<String> = schema
            .get("required")
            .and_then(serde_json::Value::as_array)
            .map(|r| {
                r.iter().map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_owned)).collect()
            })
            .unwrap_or_default();
        lines.push(Line::styled("    Parameters:".to_owned(), desc_style));
        for (prop, prop_schema) in properties {
            let ptype = match prop_schema.get("type") {
                None | Some(serde_json::Value::Null) => "any".to_owned(),
                Some(serde_json::Value::Array(items)) => {
                    let parts: Vec<String> = items
                        .iter()
                        .filter(|t| !matches!(t, serde_json::Value::Null))
                        .filter(|t| t.as_str() != Some("") && t.as_bool() != Some(false))
                        .map(|t| t.as_str().map_or_else(|| t.to_string(), str::to_owned))
                        .collect();
                    if parts.is_empty() { "any".to_owned() } else { parts.join("|") }
                }
                Some(serde_json::Value::String(text)) if text.is_empty() => "any".to_owned(),
                Some(serde_json::Value::String(text)) => text.clone(),
                Some(other) => other.to_string(),
            };
            let star = if required.iter().any(|r| r == prop) { " *" } else { "" };
            let safe: String = take_chars(&prop.replace(['\n', '\r'], " "), 80);
            lines.push(Line::styled(format!("      {safe}: {ptype}{star}"), desc_style));
        }
    }
    lines
}

/// Python's `MCPViewerScreen` and its `MCPServerErrorScreen`.
fn mcp_viewer(app: &App, viewer: &crate::tui::app::McpViewer, area: Rect, buf: &mut Buffer) {
    use crate::tui::app::McpRow;
    let g = app.glyphs;
    if let Some(server) = &viewer.error {
        let width = usize::from(area.width.min(80).saturating_sub(4)).max(1);
        let error = crate::approvals::hitl::sanitize_control_chars(
            server.error.as_deref().unwrap_or("No error details were reported."),
            true,
            false,
        );
        let lines: Vec<Line<'static>> = error.lines().map(|l| Line::from(l.to_owned())).collect();
        let lines = wrap_lines(&lines, width, &[]);
        let title = format!(
            "MCP Server Error: {}",
            crate::tui::app::sanitize_inline(&server.name, crate::tui::app::INLINE_TEXT_LIMIT)
        );
        modal_panel(
            area,
            buf,
            &title,
            lines,
            &format!("c copy error {} Esc close", g.bullet),
            g,
            80,
        );
        return;
    }
    let max_width = area.width.min(100).min((u32::from(area.width) * 9 / 10) as u16).max(20);
    let inner = usize::from(max_width.saturating_sub(4)).max(1);
    let servers = &app.config.mcp_servers;
    let total_tools: usize = servers.iter().map(|s| s.tools.len()).sum();
    let title = if servers.is_empty() {
        "MCP Servers".to_owned()
    } else {
        format!(
            "MCP Servers ({} {}, {total_tools} {})",
            servers.len(),
            if servers.len() == 1 { "server" } else { "servers" },
            if total_tools == 1 { "tool" } else { "tools" }
        )
    };
    let mut head: Vec<Line<'static>> = Vec::new();
    if !viewer.servers.is_empty() {
        let filter = if viewer.query.is_empty() {
            Line::styled("Filter servers and tools...".to_owned(), theme::dim())
        } else {
            Line::from(format!("{}{}", viewer.query, g.cursor))
        };
        head.push(filter);
        head.push(Line::default());
    }
    let mut rows: Vec<Line<'static>> = Vec::new();
    let mut selected_at = (0, 0);
    if viewer.servers.is_empty() {
        let text = "No MCP servers configured.";
        rows.push(Line::styled(text.to_owned(), theme::dim()));
    } else if viewer.rows.is_empty() {
        let text = if viewer.filtering() { "No matching tools." } else { "No tools available." };
        rows.push(Line::styled(text.to_owned(), theme::dim()));
    }
    for (index, row) in viewer.rows.iter().enumerate() {
        let selected = index == viewer.selected;
        let start = rows.len();
        let lines = match row {
            McpRow::Header(s, visible) => {
                vec![mcp_server_header(&viewer.servers[*s], *visible, g, selected)]
            }
            McpRow::Tool(s, t) => mcp_tool_lines(
                &viewer.servers[*s].tools[*t],
                viewer.is_expanded(*s, *t),
                selected,
                inner,
            ),
        };
        let mut lines = wrap_lines(&lines, inner, &[]);
        if selected {
            for line in &mut lines {
                *line = line.clone().style(Style::default().add_modifier(Modifier::REVERSED));
            }
        }
        rows.extend(lines);
        if selected {
            selected_at = (start, rows.len());
        }
    }
    // Keep the selected row in view.
    let room = usize::from(area.height).saturating_sub(8 + head.len()).max(1);
    let skip = if rows.len() <= room || selected_at.1 <= room {
        0
    } else {
        (selected_at.1 - room).min(rows.len() - room)
    };
    let mut body = head;
    body.extend(rows.into_iter().skip(skip).take(room));
    modal_panel(area, buf, &title, body, &viewer.help(&g), g, max_width);
}

/// Python's `MCPLoginScreen`.
fn mcp_login(app: &App, login: &crate::tui::app::McpLogin, area: Rect, buf: &mut Buffer) {
    let g = app.glyphs;
    let width = usize::from(area.width.min(80).saturating_sub(4)).max(1);
    let status = if login.waiting {
        let frames = g.spinner_frames;
        format!(
            "We opened your browser to connect {}.\nComplete authorization there to \
             continue.\n\nStatus: {} Waiting{}",
            login.server,
            frames[app.frame % frames.len()],
            g.ellipsis
        )
    } else {
        login.status.clone()
    };
    let mut body: Vec<Line<'static>> = status.lines().map(|l| Line::from(l.to_owned())).collect();
    if let Some((uri, code)) = &login.device {
        body.push(Line::from(vec![
            Span::styled("Verification URL: ", theme::bold()),
            Span::styled(uri.clone(), Style::default().add_modifier(Modifier::UNDERLINED)),
        ]));
        body.push(Line::from(vec![
            Span::styled("User code: ", theme::bold()),
            Span::styled(code.clone(), theme::bold()),
        ]));
    } else if let Some(url) = &login.authorize_url {
        if login.opened_in_browser && !login.url_expanded {
            body.push(Line::styled(
                format!("Having trouble? Show manual authorization URL {}", g.cursor),
                theme::dim(),
            ));
        } else {
            let prefix = if login.opened_in_browser {
                format!("Having trouble? Hide manual authorization URL {}", g.arrow_down)
            } else {
                "Authorization URL:".to_owned()
            };
            body.push(Line::styled(prefix, theme::bold()));
            body.push(Line::styled(
                url.clone(),
                Style::default().add_modifier(Modifier::UNDERLINED),
            ));
        }
    }
    if !login.history.is_empty() {
        body.push(Line::default());
        body.extend(login.history.iter().map(|h| Line::styled(h.clone(), theme::dim())));
    }
    if let Some(prompt) = &login.prompt {
        body.push(Line::default());
        body.push(Line::from(prompt.clone()));
        body.push(Line::from(format!("{}{}", login.input, g.cursor)));
    }
    let body = wrap_lines(&body, width, &[]);
    let title = match login.done {
        Some(true) => format!("MCP login: {} {}", login.server, g.checkmark),
        Some(false) => format!("MCP login: {} {}", login.server, g.error),
        None => format!("MCP login: {}", login.server),
    };
    modal_panel(area, buf, &title, body, &login.help, g, 80);
}

/// A manager copy tone as a style.
fn tone_style(tone: crate::plugin_manager::Tone) -> Style {
    use crate::plugin_manager::Tone;
    match tone {
        Tone::Plain => Style::default(),
        Tone::Dim => theme::dim(),
        Tone::Bold => theme::bold(),
        Tone::BoldError => theme::bold().fg(theme::error()),
        Tone::BoldWarning => theme::bold().fg(theme::warning()),
        Tone::Warning => theme::fg(theme::warning()),
        Tone::Success => theme::fg(theme::success()),
        Tone::Error => theme::fg(theme::error()),
    }
}

fn styled_line(line: &crate::plugin_manager::StyledLine) -> Line<'static> {
    Line::from(
        line.iter()
            .map(|(text, tone)| Span::styled(text.clone(), tone_style(*tone)))
            .collect::<Vec<_>>(),
    )
}

/// Python's `PluginManagerScreen`: title, tabs, divider, status, error,
/// search, options, source input and help in a bordered box.
fn plugin_manager(
    app: &App,
    manager: &crate::tui::app::PluginManager,
    area: Rect,
    buf: &mut Buffer,
) {
    use crate::tui::app::{ClosePhase, PluginTab, PluginView};
    let g = app.glyphs;
    let copy = crate::plugin_manager::CopyGlyphs {
        checkmark: g.checkmark,
        separator: g.separator,
        bullet: g.bullet,
        error: g.error,
    };
    if manager.close_phase == ClosePhase::ReloadPrompt {
        let width = usize::from(area.width.min(64).saturating_sub(4)).max(1);
        let body = wrap_lines(
            &[Line::from("Reload to apply changes to plugin skills and MCP tools.")],
            width,
            &[],
        );
        modal_panel(area, buf, "Reload plugins?", body, &manager.help(&g), g, 64);
        return;
    }
    let width = area.width.min(88).min((u32::from(area.width) * 94 / 100) as u16).max(20);
    let height = (u32::from(area.height) * 9 / 10).max(24).min(u32::from(area.height)) as u16;
    let rect = Rect {
        x: area.x + (area.width - width) / 2,
        y: area.y + (area.height - height) / 2,
        width,
        height,
    };
    Clear.render(rect, buf);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Plain)
        .border_style(theme::fg(theme::primary()));
    let inner = block.inner(rect);
    block.render(rect, buf);
    let inner = Rect {
        x: inner.x + 2,
        y: inner.y + 1,
        width: inner.width.saturating_sub(4),
        height: inner.height.saturating_sub(2),
    };
    let text_width = usize::from(inner.width).max(1);
    let mut top: Vec<Line<'static>> = Vec::new();
    let adding = manager.mode == PluginView::AddMarketplace;
    let title = if adding { "Add Marketplace" } else { "Plugins" };
    top.push(
        Line::styled(title.to_owned(), theme::bold().fg(theme::primary()))
            .alignment(ratatui::layout::Alignment::Center),
    );
    top.push(Line::default());
    if !adding {
        let column = text_width / PluginTab::ALL.len();
        let mut spans = Vec::new();
        for tab in PluginTab::ALL {
            let active = tab == manager.tab;
            let label = if active {
                format!("> {} <", tab.label())
            } else {
                format!("  {}  ", tab.label())
            };
            let pad = column.saturating_sub(crate::tui::text::width(&label));
            let text = format!("{}{label}{}", " ".repeat(pad / 2), " ".repeat(pad - pad / 2));
            let style = if active { Style::default() } else { theme::fg(theme::muted()) };
            spans.push(Span::styled(text, style));
        }
        top.push(Line::from(spans));
        let rule = if g.ascii { "-" } else { "\u{2501}" };
        top.push(Line::styled(rule.repeat(text_width), theme::fg(theme::muted())));
        top.push(Line::default());
    }
    let mut status = manager.status_content(copy, g.bullet);
    if manager.adding_marketplace {
        // Python's `_tick_marketplace_spinner`.
        let frames = g.spinner_frames;
        let frame = frames[app.frame % frames.len()];
        status = vec![vec![(
            format!("{frame} Adding marketplace..."),
            crate::plugin_manager::Tone::Plain,
        )]];
    }
    if !status.is_empty() {
        let lines: Vec<Line<'static>> =
            status.iter().map(|l| styled_line(l).patch_style(theme::fg(theme::muted()))).collect();
        top.extend(wrap_lines(&lines, text_width, &[]));
        top.push(Line::default());
    }
    if let Some(error) = &manager.error {
        top.extend(wrap_lines(
            &[Line::styled(error.clone(), theme::fg(theme::error()))],
            text_width,
            &[],
        ));
        top.push(Line::default());
    }
    let field = |text: &str, placeholder: &str, focused: bool| -> Vec<Line<'static>> {
        let border = if focused { theme::fg(theme::primary()) } else { theme::fg(theme::muted()) };
        let inside = text_width.saturating_sub(4);
        let content = if text.is_empty() {
            Span::styled(format!("{placeholder:<inside$}"), theme::dim())
        } else {
            let shown = if focused { format!("{text}{}", g.cursor) } else { text.to_owned() };
            Span::raw(format!("{shown:<inside$}"))
        };
        let h = if g.ascii { "-" } else { "\u{2500}" };
        let (tl, tr, bl, br, v) = if g.ascii {
            ("+", "+", "+", "+", "|")
        } else {
            ("\u{250c}", "\u{2510}", "\u{2514}", "\u{2518}", "\u{2502}")
        };
        vec![
            Line::styled(format!("{tl}{}{tr}", h.repeat(text_width.saturating_sub(2))), border),
            Line::from(vec![
                Span::styled(format!("{v} "), border),
                content,
                Span::styled(format!(" {v}"), border),
            ]),
            Line::styled(format!("{bl}{}{br}", h.repeat(text_width.saturating_sub(2))), border),
        ]
    };
    let mut list: Vec<Line<'static>> = Vec::new();
    let mut selected = (0, 0);
    if adding {
        top.extend(field(&manager.source_input, "", !manager.adding_marketplace));
    } else {
        if manager.search_available() {
            top.extend(field(&manager.search_query, "Search plugins...", manager.search_focused));
            top.push(Line::default());
        }
        let divider = g.box_horizontal.repeat(text_width);
        for (index, option) in manager.options(copy, g.box_horizontal).iter().enumerate() {
            let start = list.len();
            let lines: Vec<Line<'static>> = if option.id.ends_with("-divider") {
                vec![Line::styled(divider.clone(), theme::dim())]
            } else {
                option.lines.iter().map(styled_line).collect()
            };
            let mut lines = wrap_lines(&lines, text_width, &[]);
            if manager.highlighted == Some(index) {
                for line in &mut lines {
                    *line = line.clone().style(Style::default().add_modifier(Modifier::REVERSED));
                }
            } else if option.disabled && option.id == "empty" {
                for line in &mut lines {
                    *line = line.clone().patch_style(theme::dim());
                }
            }
            list.extend(lines);
            if manager.highlighted == Some(index) {
                selected = (start, list.len());
            }
        }
    }
    let help = wrap_lines(
        &[Line::styled(manager.help(&g), theme::dim().add_modifier(Modifier::ITALIC))],
        text_width,
        &[],
    );
    let rows = usize::from(inner.height);
    let room = rows.saturating_sub(top.len() + help.len() + 1);
    let skip = if list.len() <= room || selected.1 <= room { 0 } else { selected.1 - room };
    let mut lines = top;
    lines.extend(list.into_iter().skip(skip).take(room));
    while lines.len() + help.len() < rows {
        lines.push(Line::default());
    }
    lines.truncate(rows.saturating_sub(help.len()));
    lines.extend(help.into_iter().map(|l| l.alignment(ratatui::layout::Alignment::Center)));
    Paragraph::new(lines).render(inner, buf);
}
