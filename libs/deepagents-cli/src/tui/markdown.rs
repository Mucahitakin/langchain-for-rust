//! Markdown of assistant messages, standing in for Textual's `Markdown`
//! widget (Python's `FinalMarkdown`): headings, emphasis, inline code,
//! fenced code (folded, not cropped), lists, quotes, rules and tables.

use pulldown_cmark::{CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

use crate::tui::text::{width as text_width, wrap_line};
use crate::tui::theme;

struct Renderer {
    width: usize,
    out: Vec<Line<'static>>,
    spans: Vec<Span<'static>>,
    styles: Vec<Style>,
    /// Indentation of the current block (quotes, lists).
    indent: Vec<Span<'static>>,
    /// List counters; `None` for bullets.
    lists: Vec<Option<u64>>,
    /// The next paragraph text starts a list item with this marker.
    item_marker: Option<String>,
    in_code: bool,
    code: String,
    code_lang: String,
    table_row: Vec<String>,
    table: Vec<Vec<String>>,
    cell: String,
    in_table: bool,
    bullet: &'static str,
}

/// Colors of each character of `code` by line, from the syntax of the
/// fence's language (Pygments' lexer lookup by alias or extension); plain
/// text when it is unknown.
fn highlight(code: &str, lang: &str) -> Vec<Vec<(char, Option<Color>)>> {
    use std::sync::OnceLock;
    use syntect::easy::HighlightLines;
    use syntect::highlighting::ThemeSet;
    use syntect::parsing::SyntaxSet;
    static SYNTAXES: OnceLock<SyntaxSet> = OnceLock::new();
    static THEMES: OnceLock<ThemeSet> = OnceLock::new();
    let plain = || code.split('\n').map(|l| l.chars().map(|c| (c, None)).collect()).collect();
    if lang.is_empty() {
        return plain();
    }
    let syntaxes = SYNTAXES.get_or_init(SyntaxSet::load_defaults_newlines);
    let Some(syntax) = syntaxes
        .find_syntax_by_token(lang)
        .or_else(|| syntaxes.find_syntax_by_extension(lang))
        .filter(|s| s.name != "Plain Text")
    else {
        return plain();
    };
    let themes = THEMES.get_or_init(ThemeSet::load_defaults);
    let Some(theme) = themes.themes.get("base16-ocean.dark") else { return plain() };
    let mut lines = HighlightLines::new(syntax, theme);
    let mut out = Vec::new();
    for line in code.split('\n') {
        let with_newline = format!("{line}\n");
        let Ok(ranges) = lines.highlight_line(&with_newline, syntaxes) else { return plain() };
        let mut chars = Vec::new();
        for (style, text) in ranges {
            let fg = style.foreground;
            let color = Color::Rgb(fg.r, fg.g, fg.b);
            chars.extend(text.chars().filter(|c| *c != '\n').map(|c| (c, Some(color))));
        }
        out.push(chars);
    }
    out
}

impl Renderer {
    fn style(&self) -> Style {
        self.styles.iter().fold(Style::default(), |acc, s| acc.patch(*s))
    }

    fn blank(&mut self) {
        if self.out.last().is_some_and(|l| !l.spans.is_empty() || l.width() > 0) {
            self.out.push(Line::from(""));
        }
    }

    fn flush(&mut self) {
        if self.spans.is_empty() && self.item_marker.is_none() {
            return;
        }
        let mut first: Vec<Span<'static>> = self.indent.clone();
        let mut cont = self.indent.clone();
        if let Some(marker) = self.item_marker.take() {
            let w = text_width(&marker);
            first.push(Span::styled(marker, theme::fg(theme::primary())));
            cont.push(Span::raw(" ".repeat(w)));
        }
        first.append(&mut self.spans);
        // Hard breaks were kept as `\n` inside spans.
        let mut logical: Vec<Vec<Span<'static>>> = vec![Vec::new()];
        for span in first {
            let mut parts = span.content.split('\n').peekable();
            while let Some(part) = parts.next() {
                if let Some(cur) = logical.last_mut()
                    && !part.is_empty()
                {
                    cur.push(Span::styled(part.to_owned(), span.style));
                }
                if parts.peek().is_some() {
                    logical.push(cont.clone());
                }
            }
        }
        for spans in logical {
            self.out.extend(wrap_line(&Line::from(spans), self.width, &cont));
        }
    }

    fn push_text(&mut self, text: &str) {
        if self.in_table {
            self.cell.push_str(text);
            return;
        }
        if self.in_code {
            self.code.push_str(text);
            return;
        }
        let style = self.style();
        self.spans.push(Span::styled(text.to_owned(), style));
    }

    fn code_block(&mut self) {
        let code = std::mem::take(&mut self.code);
        let code = code.strip_suffix('\n').unwrap_or(&code);
        let base = Style::default().bg(theme::panel());
        let inner = self.width.saturating_sub(2 + text_width_of(&self.indent)).max(1);
        let colored = highlight(code, &self.code_lang);
        for line in colored {
            let mut chars: Vec<(char, Option<Color>)> = line;
            if chars.is_empty() {
                chars.push((' ', None));
            }
            // Fold long lines instead of cropping them, as Python does.
            let mut start = 0;
            while start < chars.len() {
                let mut end = start;
                let mut used = 0;
                while end < chars.len() {
                    let w = unicode_width::UnicodeWidthChar::width(chars[end].0).unwrap_or(0);
                    if used + w > inner {
                        break;
                    }
                    used += w;
                    end += 1;
                }
                if end == start {
                    end = start + 1;
                }
                let mut spans = self.indent.clone();
                spans.push(Span::styled(" ", base));
                let mut run = String::new();
                let mut run_color = chars[start].1;
                for &(c, color) in &chars[start..end] {
                    if color != run_color && !run.is_empty() {
                        let style = run_color.map_or(base, |fg| base.fg(fg));
                        spans.push(Span::styled(std::mem::take(&mut run), style));
                    }
                    run_color = color;
                    run.push(c);
                }
                if !run.is_empty() {
                    let style = run_color.map_or(base, |fg| base.fg(fg));
                    spans.push(Span::styled(run, style));
                }
                spans.push(Span::styled(
                    format!("{} ", " ".repeat(inner.saturating_sub(used))),
                    base,
                ));
                self.out.push(Line::from(spans));
                start = end;
            }
        }
    }

    fn table_block(&mut self) {
        let rows = std::mem::take(&mut self.table);
        let cols = rows.iter().map(Vec::len).max().unwrap_or(0);
        let mut widths = vec![0; cols];
        for row in &rows {
            for (i, cell) in row.iter().enumerate() {
                widths[i] = widths[i].max(text_width(cell));
            }
        }
        for (r, row) in rows.iter().enumerate() {
            let mut spans = self.indent.clone();
            for (i, w) in widths.iter().enumerate() {
                let cell = row.get(i).cloned().unwrap_or_default();
                let pad = w.saturating_sub(text_width(&cell));
                let style = if r == 0 { theme::bold() } else { Style::default() };
                if i > 0 {
                    spans.push(Span::styled(" │ ", theme::dim()));
                }
                spans.push(Span::styled(format!("{cell}{}", " ".repeat(pad)), style));
            }
            self.out.extend(wrap_line(&Line::from(spans), self.width, &self.indent));
            if r == 0 {
                let rule = widths.iter().map(|w| "─".repeat(*w)).collect::<Vec<_>>().join("─┼─");
                let mut spans = self.indent.clone();
                spans.push(Span::styled(rule, theme::dim()));
                self.out.push(Line::from(spans));
            }
        }
    }
}

fn text_width_of(spans: &[Span<'_>]) -> usize {
    spans.iter().map(Span::width).sum()
}

/// Renders markdown to lines at most `width` cells wide.
pub fn render(source: &str, width: usize, bullet: &'static str) -> Vec<Line<'static>> {
    let mut r = Renderer {
        width: width.max(4),
        out: Vec::new(),
        spans: Vec::new(),
        styles: Vec::new(),
        indent: Vec::new(),
        lists: Vec::new(),
        item_marker: None,
        in_code: false,
        code: String::new(),
        code_lang: String::new(),
        table_row: Vec::new(),
        table: Vec::new(),
        cell: String::new(),
        in_table: false,
        bullet,
    };
    let options =
        Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    for event in Parser::new_ext(source, options) {
        match event {
            Event::Start(tag) => match tag {
                Tag::Paragraph => {
                    if r.item_marker.is_none() && r.lists.is_empty() {
                        r.blank();
                    }
                }
                Tag::Heading { level, .. } => {
                    r.blank();
                    let style = match level {
                        HeadingLevel::H1 => theme::fg(theme::primary())
                            .add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
                        HeadingLevel::H2 => {
                            theme::fg(theme::primary()).add_modifier(Modifier::BOLD)
                        }
                        _ => theme::bold(),
                    };
                    r.styles.push(style);
                }
                Tag::BlockQuote(_) => {
                    r.flush();
                    r.blank();
                    r.indent.push(Span::styled("▌ ", theme::fg(theme::muted())));
                }
                Tag::CodeBlock(kind) => {
                    r.flush();
                    r.blank();
                    r.in_code = true;
                    r.code.clear();
                    r.code_lang = match kind {
                        CodeBlockKind::Fenced(info) => {
                            info.split_whitespace().next().unwrap_or_default().to_owned()
                        }
                        CodeBlockKind::Indented => String::new(),
                    };
                }
                Tag::List(start) => {
                    r.flush();
                    if r.lists.is_empty() {
                        r.blank();
                    } else {
                        // A nested list indents under its parent item.
                        r.indent.push(Span::raw("  "));
                    }
                    r.lists.push(start);
                }
                Tag::Item => {
                    r.flush();
                    let marker = match r.lists.last_mut() {
                        Some(Some(n)) => {
                            let m = format!("{n}. ");
                            *n += 1;
                            m
                        }
                        _ => format!("{} ", r.bullet),
                    };
                    r.item_marker = Some(marker);
                }
                Tag::Emphasis => r.styles.push(theme::italic()),
                Tag::Strong => r.styles.push(theme::bold()),
                Tag::Strikethrough => {
                    r.styles.push(Style::default().add_modifier(Modifier::CROSSED_OUT))
                }
                Tag::Link { .. } => {
                    r.styles.push(theme::fg(theme::primary()).add_modifier(Modifier::UNDERLINED))
                }
                Tag::Table(_) => {
                    r.flush();
                    r.blank();
                    r.in_table = true;
                }
                Tag::TableHead | Tag::TableRow => r.table_row.clear(),
                Tag::TableCell => r.cell.clear(),
                _ => {}
            },
            Event::End(tag) => match tag {
                TagEnd::Paragraph => r.flush(),
                TagEnd::Heading(_) => {
                    r.flush();
                    r.styles.pop();
                }
                TagEnd::BlockQuote(_) => {
                    r.flush();
                    r.indent.pop();
                }
                TagEnd::CodeBlock => {
                    r.in_code = false;
                    r.code_block();
                }
                TagEnd::List(_) => {
                    r.flush();
                    r.lists.pop();
                    if !r.lists.is_empty() {
                        r.indent.pop();
                    }
                }
                TagEnd::Item => r.flush(),
                TagEnd::Emphasis | TagEnd::Strong | TagEnd::Strikethrough | TagEnd::Link => {
                    r.styles.pop();
                }
                TagEnd::TableCell => {
                    let cell = std::mem::take(&mut r.cell);
                    r.table_row.push(cell.trim().to_owned());
                }
                TagEnd::TableHead | TagEnd::TableRow => {
                    let row = std::mem::take(&mut r.table_row);
                    r.table.push(row);
                }
                TagEnd::Table => {
                    r.in_table = false;
                    r.table_block();
                }
                _ => {}
            },
            Event::Text(text) => r.push_text(&text),
            Event::Code(code) => {
                if r.in_table {
                    r.cell.push_str(&code);
                } else {
                    let style = r.style().patch(theme::fg(theme::warning())).bg(theme::panel());
                    r.spans.push(Span::styled(code.to_string(), style));
                }
            }
            Event::SoftBreak => r.push_text(" "),
            Event::HardBreak => r.push_text("\n"),
            Event::Rule => {
                r.flush();
                r.blank();
                let w = r.width.saturating_sub(text_width_of(&r.indent));
                r.out.push(Line::styled("─".repeat(w), theme::dim()));
            }
            Event::TaskListMarker(done) => {
                let mark = if done { "[x] " } else { "[ ] " };
                r.push_text(mark);
            }
            Event::Html(html) | Event::InlineHtml(html) => r.push_text(&html),
            _ => {}
        }
    }
    r.flush();
    while r.out.first().is_some_and(|l| l.width() == 0) {
        r.out.remove(0);
    }
    while r.out.last().is_some_and(|l| l.width() == 0) {
        r.out.pop();
    }
    r.out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::tui::text::line_text;

    #[test]
    fn renders_blocks() {
        let lines =
            render("# Title\n\nSome *text* here.\n\n- one\n- two\n\n```\ncode\n```", 40, "•");
        let texts: Vec<String> = lines.iter().map(line_text).collect();
        assert_eq!(texts[0], "Title");
        assert!(texts.contains(&"Some text here.".to_owned()));
        assert!(texts.contains(&"• one".to_owned()));
        assert!(texts.iter().any(|t| t.starts_with(" code")));
    }

    #[test]
    fn fenced_code_is_highlighted() {
        let lines = render("```rust\nfn main() {}\n```", 40, "•");
        let code =
            lines.iter().find(|l| l.spans.iter().any(|s| s.content.contains("main"))).unwrap();
        let colors: std::collections::HashSet<_> =
            code.spans.iter().filter_map(|s| s.style.fg).collect();
        assert!(colors.len() > 1, "{code:?}");
        let plain = render("```\nfn main() {}\n```", 40, "•");
        let code =
            plain.iter().find(|l| l.spans.iter().any(|s| s.content.contains("main"))).unwrap();
        assert!(code.spans.iter().all(|s| s.style.fg.is_none()));
    }
}
