//! docling-core 2.110.0's `MarkdownDocSerializer` with the parameters
//! `DoclingDocument.export_to_markdown()` passes by default, except for
//! the image placeholder, which is a parameter (`langchain-docling` passes
//! `image_placeholder=""`).
//!
//! With those parameters there are no page breaks, no text wrapping, no
//! layout caption placement, pictures are written as the placeholder, and
//! the legacy `annotations` are never read (loading moves them to `meta`).

use std::collections::{HashMap, HashSet};

use langchain_core::{Error, Result};

use super::document::{
    ALL_LAYERS, Doc, Formatting, GroupKind, Hyperlink, Kind, Layer, MetaValue, TableData, TextSub,
};
use super::pyfmt;
use super::tabulate::{self, Align};

/// `DOCUMENT_TOKENS_EXPORT_LABELS`.
const EXPORT_LABELS: &[&str] = &[
    "title",
    "document_index",
    "section_header",
    "paragraph",
    "table",
    "picture",
    "formula",
    "checkbox_unselected",
    "checkbox_selected",
    "text",
    "list_item",
    "code",
    "reference",
    "page_header",
    "page_footer",
    "key_value_region",
    "empty_value",
    "field_region",
    "field_item",
    "field_key",
    "field_value",
    "field_heading",
    "field_hint",
    "marker",
    "handwritten_text",
    "track",
    "footnote",
    "caption",
    "form",
];

/// The layers exported by default (`DEFAULT_CONTENT_LAYERS`).
const LAYERS: &[Layer] = &[Layer::Body];

/// The list indent (`MarkdownParams.indent`).
const INDENT: usize = 4;

/// URI schemes kept as live links (`SAFE_HYPERLINK_SCHEMES`).
const SAFE_SCHEMES: &[&str] = &["http", "https", "ftp", "ftps", "sftp", "mailto", "tel", "file"];

/// A `SerializationResult`: text and the document items it came from.
#[derive(Debug, Clone, Default)]
struct SerRes {
    text: String,
    spans: Vec<usize>,
}

/// Flags passed down to nested serialization (`in_table_cell`,
/// `_nested_in_table`).
#[derive(Debug, Clone, Copy, Default)]
struct Flags {
    in_table_cell: bool,
    nested_in_table: bool,
}

/// `doc.export_to_markdown(image_placeholder=...)` with the other
/// parameters at their defaults.
pub(crate) fn export_to_markdown(doc: &Doc, image_placeholder: &str) -> Result<String> {
    let ser = Serializer::new(doc, image_placeholder)?;
    Ok(ser.serialize(None, 0, false, &mut HashSet::new(), Flags::default())?.text)
}

/// `TableItem.export_to_markdown(doc)` of a table holding `data` alone in a
/// new document, as the meta serializer renders a tabular chart.
fn chart_table_markdown(data: &TableData) -> Result<String> {
    let mut rows = Vec::new();
    for row in data.grid() {
        let mut out = Vec::new();
        for cell in row {
            if cell.rich_ref.is_some() {
                return Err(Error::Parse("a chart table cell refers to a missing item".into()));
            }
            out.push(cell_markdown(&cell.text));
        }
        rows.push(out);
    }
    Ok(render_table(data, &rows))
}

/// Newlines and pipes escaped in a table cell.
fn cell_markdown(text: &str) -> String {
    text.replace('\n', " ").replace('|', "&#124;")
}

/// `_flatten_header_rows`.
fn flatten_header_rows(header_rows: &[Vec<String>], num_cols: usize) -> Vec<String> {
    (0..num_cols)
        .map(|col| {
            let mut parts: Vec<&str> = Vec::new();
            for row in header_rows {
                let text = row.get(col).map_or("", String::as_str);
                if !text.is_empty() && parts.last() != Some(&text) {
                    parts.push(text);
                }
            }
            parts.join(" - ")
        })
        .collect()
}

/// The rendered rows of a table as a GitHub table (the row part of
/// `MarkdownTableSerializer.serialize`).
fn render_table(data: &TableData, rows: &[Vec<String>]) -> String {
    let Some(first) = rows.first() else { return String::new() };
    let grid = data.grid();
    let mut num_headers = data.count_column_header_rows(&grid);
    if num_headers == 0
        && !grid.is_empty()
        && !grid.iter().skip(1).flatten().any(|c| c.column_header)
    {
        num_headers = 1;
    }
    let num_headers = num_headers.min(rows.len());
    let header = flatten_header_rows(&rows[..num_headers], first.len());
    let body = &rows[num_headers..];
    let colalign: Vec<Align> = if body.is_empty() {
        Vec::new()
    } else {
        (0..first.len())
            .map(|col| {
                let values: Vec<&str> =
                    body.iter().map(|r| r.get(col).map_or("", String::as_str)).collect();
                if tabulate::column_is_numeric(&values) { Align::Right } else { Align::Left }
            })
            .collect()
    };
    tabulate::tabulate_github(body, &header, (!colalign.is_empty()).then_some(colalign.as_slice()))
}

/// The length of the longest run of backticks in `text`.
fn longest_backtick_run(text: &str) -> usize {
    text.split(|c| c != '`').map(str::len).max().unwrap_or(0)
}

/// `_code_span`.
fn code_span(text: &str) -> String {
    let ticks = "`".repeat(longest_backtick_run(text) + 1);
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n").replace('\n', " ");
    let needs_space_padding = normalized.starts_with(' ')
        && normalized.ends_with(' ')
        && !normalized.trim_matches(' ').is_empty();
    let pad =
        if text.starts_with('`') || text.ends_with('`') || needs_space_padding { " " } else { "" };
    format!("{ticks}{pad}{text}{pad}{ticks}")
}

/// `_code_block`.
fn code_block(text: &str, lang: &str) -> String {
    let fence = "`".repeat((longest_backtick_run(text) + 1).max(3));
    format!("{fence}{lang}\n{text}\n{fence}")
}

/// `_md_line_breaks`.
fn md_line_breaks(text: &str) -> String {
    text.split("\n\n").map(|p| p.replace('\n', "  \n")).collect::<Vec<_>>().join("\n\n")
}

/// Escapes underscores not preceded by a backslash (`(?<!\\)_`).
fn escape_bare_underscores(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev = None;
    for c in text.chars() {
        if c == '_' && prev != Some('\\') {
            out.push_str("\\_");
        } else {
            out.push(c);
        }
        prev = Some(c);
    }
    out
}

/// The end of a match of `!\[.*?\]\((.*?)\)` starting at `start`, if any.
fn image_link_end(text: &str, start: usize) -> Option<usize> {
    let rest = text[start..].strip_prefix("![")?;
    let line = &rest[..rest.find('\n').unwrap_or(rest.len())];
    let close = line.find("](")?;
    let after = &line[close + 2..];
    let paren = after.find(')')?;
    Some(start + 2 + close + 2 + paren + 1)
}

/// `MarkdownDocSerializer._escape_underscores`: underscores are escaped
/// except inside image links.
fn escape_underscores(text: &str) -> String {
    let mut parts = String::with_capacity(text.len());
    let mut last_end = 0;
    let mut i = 0;
    while i < text.len() {
        if let Some(end) = image_link_end(text, i) {
            parts.push_str(&escape_bare_underscores(&text[last_end..i]));
            parts.push_str(&text[i..end]);
            last_end = end;
            i = end;
            continue;
        }
        i += text[i..].chars().next().map_or(1, char::len_utf8);
    }
    if last_end < text.len() {
        parts.push_str(&escape_bare_underscores(&text[last_end..]));
    }
    parts
}

/// `is_safe_hyperlink`.
fn is_safe_hyperlink(uri: &str) -> bool {
    let cleaned: String = uri.chars().filter(|c| !matches!(c, '\t' | '\r' | '\n')).collect();
    let cleaned = cleaned.trim_start_matches(|c: char| c <= ' ');
    let mut chars = cleaned.char_indices();
    match chars.next() {
        Some((_, c)) if c.is_ascii_alphabetic() => {}
        _ => return true,
    }
    let end = cleaned
        .char_indices()
        .skip(1)
        .find(|(_, c)| !(c.is_ascii_alphanumeric() || matches!(c, '+' | '.' | '-')))
        .map_or(cleaned.len(), |(i, _)| i);
    if !cleaned[end..].starts_with(':') {
        return true;
    }
    let scheme = cleaned[..end].to_ascii_lowercase();
    scheme.len() == 1 || SAFE_SCHEMES.contains(&scheme.as_str())
}

/// `markdown_link_destination`.
fn markdown_link_destination(uri: &str) -> String {
    let chars: Vec<char> = uri.chars().collect();
    let mut out = String::with_capacity(uri.len());
    for (i, c) in chars.iter().enumerate() {
        match *c {
            '&' => {
                // `&(?=#?\w+;)` starts an entity
                let mut j = i + 1;
                if chars.get(j) == Some(&'#') {
                    j += 1;
                }
                let word_start = j;
                while chars.get(j).is_some_and(|c| c.is_alphanumeric() || *c == '_') {
                    j += 1;
                }
                if j > word_start && chars.get(j) == Some(&';') {
                    out.push_str("&amp;");
                } else {
                    out.push('&');
                }
            }
            c if c <= ' ' || matches!(c, '\u{7f}' | '(' | ')' | '<' | '>' | '"' | '\\') => {
                out.push_str(&format!("%{:02X}", u32::from(c)));
            }
            c => out.push(c),
        }
    }
    out
}

/// `MarkdownDocSerializer.post_process`.
fn post_process(
    text: &str,
    formatting: Option<&Formatting>,
    hyperlink: Option<&Hyperlink>,
    escape_html: bool,
    escape_us: bool,
) -> String {
    let mut res = if escape_us { escape_underscores(text) } else { text.to_owned() };
    if escape_html {
        res = pyfmt::html_escape(&res);
    }
    // DocSerializer.post_process, hoisting the edge whitespace
    let core = pyfmt::strip(&res);
    if core.is_empty() {
        return res;
    }
    let lead = &res[..res.len() - pyfmt::lstrip(&res).len()];
    let trail = &res[pyfmt::rstrip(&res).len()..];
    let mut out = core.to_owned();
    if let Some(f) = formatting {
        if f.bold {
            out = format!("**{out}**");
        }
        if f.italic {
            out = format!("*{out}*");
        }
        // underline, subscript and superscript have no Markdown syntax
        // (`formatting_fallback_mode` NONE drops them)
        if f.strikethrough {
            out = format!("~~{out}~~");
        }
    }
    if let Some(link) = hyperlink
        && is_safe_hyperlink(link.uri())
    {
        out = format!("[{out}]({})", markdown_link_destination(link.uri()));
    }
    format!("{lead}{out}{trail}")
}

struct Serializer<'a> {
    doc: &'a Doc,
    image_placeholder: &'a str,
    excluded: HashSet<String>,
    captions: HashSet<String>,
    footnotes: HashSet<String>,
    satellite_descendants: HashSet<String>,
}

impl<'a> Serializer<'a> {
    fn new(doc: &'a Doc, image_placeholder: &'a str) -> Result<Self> {
        let mut excluded = HashSet::new();
        for (idx, _) in doc.iterate_items(None, true, true, LAYERS)? {
            let node = &doc.nodes[idx];
            if let Some(label) = &node.label
                && (!EXPORT_LABELS.contains(&label.as_str()) || !LAYERS.contains(&node.layer))
            {
                excluded.insert(node.self_ref.clone());
            }
        }
        for &table in doc.collection("tables") {
            let node = &doc.nodes[table];
            if excluded.contains(&node.self_ref) || !LAYERS.contains(&node.layer) {
                excluded.insert(node.self_ref.clone());
                if let Kind::Table(data) = &node.kind {
                    for cell in &data.cells {
                        if let Some(r) = &cell.rich_ref {
                            let root = doc.resolve(r)?;
                            for (n, _) in doc.iterate_items(Some(root), true, true, ALL_LAYERS)? {
                                excluded.insert(doc.nodes[n].self_ref.clone());
                            }
                        }
                    }
                }
            }
        }
        let mut captions = HashSet::new();
        let mut footnotes = HashSet::new();
        for (idx, _) in doc.iterate_items(None, true, true, ALL_LAYERS)? {
            if let Some(f) = &doc.nodes[idx].floating {
                captions.extend(f.captions.iter().cloned());
                footnotes.extend(f.footnotes.iter().cloned());
            }
        }
        let mut satellite_descendants = HashSet::new();
        for cref in &captions {
            let root = doc.resolve(cref)?;
            for (n, _) in doc.iterate_items(Some(root), true, true, ALL_LAYERS)? {
                if doc.nodes[n].self_ref != *cref {
                    satellite_descendants.insert(doc.nodes[n].self_ref.clone());
                }
            }
        }
        Ok(Self { doc, image_placeholder, excluded, captions, footnotes, satellite_descendants })
    }

    fn self_ref(&self, idx: usize) -> &str {
        &self.doc.nodes[idx].self_ref
    }

    fn is_doc_item(&self, idx: usize) -> bool {
        self.doc.nodes[idx].label.is_some()
    }

    fn is_excluded(&self, idx: usize) -> bool {
        self.excluded.contains(self.self_ref(idx))
    }

    /// `create_ser_result(text, span_source=item)`.
    fn leaf(&self, text: String, idx: usize) -> SerRes {
        SerRes { text, spans: if self.is_doc_item(idx) { vec![idx] } else { Vec::new() } }
    }

    /// `create_ser_result(text, span_source=results)`.
    fn combine(&self, text: String, results: &[SerRes]) -> SerRes {
        let mut seen = HashSet::new();
        let mut spans = Vec::new();
        for r in results {
            for s in &r.spans {
                if seen.insert(self.self_ref(*s)) {
                    spans.push(*s);
                }
            }
        }
        SerRes { text, spans }
    }

    fn join_nonempty(parts: &[SerRes], sep: &str) -> String {
        parts
            .iter()
            .filter(|p| !p.text.is_empty())
            .map(|p| p.text.as_str())
            .collect::<Vec<_>>()
            .join(sep)
    }

    /// `DocSerializer._skip_in_walk`.
    fn skip_in_walk(&self, node: usize, root: Option<usize>) -> bool {
        let nested = &self.satellite_descendants;
        nested.contains(self.self_ref(node))
            && root.is_none_or(|r| {
                !nested.contains(self.self_ref(r)) && !self.captions.contains(self.self_ref(r))
            })
    }

    /// `DocSerializer.get_parts`.
    fn get_parts(
        &self,
        root: Option<usize>,
        list_level: usize,
        inline: bool,
        visited: &mut HashSet<String>,
        flags: Flags,
    ) -> Result<Vec<SerRes>> {
        let mut parts = Vec::new();
        for (node, _) in self.doc.iterate_items(root, true, false, LAYERS)? {
            if visited.contains(self.self_ref(node)) || self.skip_in_walk(node, root) {
                continue;
            }
            visited.insert(self.self_ref(node).to_owned());
            let part = self.serialize(Some(node), list_level, inline, visited, flags)?;
            if !part.text.is_empty() {
                parts.push(part);
            }
        }
        Ok(parts)
    }

    /// `MarkdownDocSerializer.serialize` (`DocSerializer.serialize` with
    /// `delim="\n\n"`).
    fn serialize(
        &self,
        item: Option<usize>,
        list_level: usize,
        inline: bool,
        visited: &mut HashSet<String>,
        flags: Flags,
    ) -> Result<SerRes> {
        let doc = self.doc;
        let idx = item.unwrap_or(doc.body);
        let node = &doc.nodes[idx];
        let mut parts = Vec::new();
        if idx == doc.body {
            let mut body_meta = None;
            if node.meta.is_some() {
                let candidate = self.serialize_meta(idx)?;
                if !candidate.text.is_empty() {
                    body_meta = Some(candidate);
                }
            }
            if visited.contains(&node.self_ref) {
                return Ok(SerRes::default());
            }
            visited.insert(node.self_ref.clone());
            let subparts = self.get_parts(None, 0, false, &mut HashSet::new(), flags)?;
            let part = self.combine(Self::join_nonempty(&subparts, "\n\n"), &subparts);
            if !part.text.is_empty() {
                parts.push(part);
            }
            parts.extend(body_meta);
            return Ok(self.combine(Self::join_nonempty(&parts, "\n\n"), &parts));
        }
        visited.insert(node.self_ref.clone());
        let mut meta_part = None;
        if node.meta.is_some() {
            let candidate = self.serialize_meta(idx)?;
            if !candidate.text.is_empty() {
                meta_part = Some(candidate);
            }
        }
        let part = match &node.kind {
            Kind::Group(GroupKind::List) => {
                self.serialize_list(idx, list_level, inline, visited, flags)?
            }
            Kind::Group(GroupKind::Inline) => {
                self.serialize_inline(idx, list_level, visited, flags)?
            }
            Kind::Text(_) => {
                if self.captions.contains(&node.self_ref) || self.footnotes.contains(&node.self_ref)
                {
                    return Ok(SerRes::default());
                }
                if self.is_excluded(idx) {
                    SerRes::default()
                } else {
                    self.serialize_text(idx, inline, visited, flags)?
                }
            }
            Kind::Table(data) => self.serialize_table(idx, data, visited, flags)?,
            Kind::Picture => self.serialize_picture(idx, visited, flags)?,
            Kind::KeyValue if !self.is_excluded(idx) => {
                self.leaf("<!-- missing-key-value-item -->".into(), idx)
            }
            Kind::Form if !self.is_excluded(idx) => {
                self.leaf("<!-- missing-form-item -->".into(), idx)
            }
            Kind::KeyValue | Kind::Form | Kind::FieldRegion | Kind::FieldItem => SerRes::default(),
            Kind::Group(GroupKind::Plain) | Kind::Track => {
                self.serialize_fallback(idx, visited, flags)?
            }
        };
        parts.push(part);
        parts.extend(meta_part);
        Ok(self.combine(Self::join_nonempty(&parts, "\n\n"), &parts))
    }

    /// `DocSerializer.serialize_meta` with `MarkdownMetaSerializer`.
    fn serialize_meta(&self, idx: usize) -> Result<SerRes> {
        let node = &self.doc.nodes[idx];
        if self.is_excluded(idx) {
            return Ok(self.leaf(String::new(), idx));
        }
        let mut texts = Vec::new();
        for (_, value) in node.meta.iter().flat_map(|m| m.fields.iter()) {
            let txt = match value {
                MetaValue::Text(t) | MetaValue::Molecule(t) | MetaValue::Model(t) => t.clone(),
                MetaValue::Values(v) => v.join(", "),
                MetaValue::Classification(c) => {
                    pyfmt::capitalize(&c.replace("__", "_").replace('_', " "))
                }
                MetaValue::TabularChart(data) => {
                    pyfmt::strip(&chart_table_markdown(data)?).to_owned()
                }
                MetaValue::Extra(v) => {
                    if pyfmt::json_falsy(v) {
                        String::new()
                    } else {
                        pyfmt::str_json(v)
                    }
                }
            };
            if !txt.is_empty() {
                texts.push(txt);
            }
        }
        Ok(self.leaf(texts.join("\n\n"), idx))
    }

    /// `DocSerializer.serialize_captions`.
    fn serialize_captions(
        &self,
        idx: usize,
        visited: &mut HashSet<String>,
        flags: Flags,
    ) -> Result<SerRes> {
        let mut results = Vec::new();
        let captions =
            self.doc.nodes[idx].floating.as_ref().map(|f| f.captions.clone()).unwrap_or_default();
        for cref in captions {
            let cap = self.doc.resolve(&cref)?;
            let node = &self.doc.nodes[cap];
            let Some(text) = node.text() else { continue };
            if !LAYERS.contains(&node.layer) || self.is_excluded(cap) {
                continue;
            }
            let mut parts = vec![self.leaf(post_process(&text.text, None, None, true, true), cap)];
            parts.extend(self.get_parts(Some(cap), 0, true, visited, flags)?);
            results.push(self.combine(Self::join_nonempty(&parts, " "), &parts));
        }
        let text = results.iter().map(|r| r.text.as_str()).collect::<Vec<_>>().join(" ");
        Ok(self.combine(text, &results))
    }

    /// `MarkdownDocSerializer.serialize_footnotes`.
    fn serialize_footnotes(&self, idx: usize) -> Result<SerRes> {
        let mut results = Vec::new();
        let footnotes =
            self.doc.nodes[idx].floating.as_ref().map(|f| f.footnotes.clone()).unwrap_or_default();
        for fref in footnotes {
            let it = self.doc.resolve(&fref)?;
            if let Some(text) = self.doc.nodes[it].text()
                && !self.is_excluded(it)
            {
                results.push(self.leaf(text.text.clone(), it));
            }
        }
        let text = results.iter().map(|r| r.text.as_str()).collect::<Vec<_>>().join("\n\n");
        Ok(self.combine(post_process(&text, None, None, true, true), &results))
    }

    /// `MarkdownTextSerializer._inline_content_group`.
    fn inline_content_group(&self, idx: usize) -> Result<Option<usize>> {
        let node = &self.doc.nodes[idx];
        let Some(t) = node.text() else { return Ok(None) };
        let is_list_item = matches!(t.sub, TextSub::ListItem { .. });
        if is_list_item && t.text.is_empty() && !node.children.is_empty() {
            let first = self.doc.resolve(&node.children[0])?;
            return Ok(self.doc.nodes[first].is_group(GroupKind::Inline).then_some(first));
        }
        // get_inline_content_group
        if !t.text.is_empty() || node.children.is_empty() {
            return Ok(None);
        }
        if node.children.len() > 1 && !matches!(t.sub, TextSub::Title | TextSub::Section { .. }) {
            return Ok(None);
        }
        let first = self.doc.resolve(&node.children[0])?;
        Ok(self.doc.nodes[first].is_group(GroupKind::Inline).then_some(first))
    }

    /// `MarkdownTextSerializer.serialize`.
    fn serialize_text(
        &self,
        idx: usize,
        inline: bool,
        visited: &mut HashSet<String>,
        flags: Flags,
    ) -> Result<SerRes> {
        let doc = self.doc;
        let node = &doc.nodes[idx];
        let Some(item) = node.text() else { return Ok(SerRes::default()) };
        let is_heading = matches!(item.sub, TextSub::Title | TextSub::Section { .. });
        let is_list_item = matches!(item.sub, TextSub::ListItem { .. });
        let mut res_parts: Vec<SerRes> = Vec::new();
        let (mut escape_html, mut escape_us) = (true, true);
        let mut content_indent = String::new();

        let child_group = self.inline_content_group(idx)?;
        let (mut text, mut processing_pending) = match child_group {
            Some(group) => {
                let mut text = self.serialize(Some(group), 0, false, visited, flags)?.text;
                if is_heading {
                    text = text.replace("  \n", "\n").replace('\n', " ");
                }
                (text, false)
            }
            None => (item.text.clone(), true),
        };

        let label = node.label.as_deref().unwrap_or_default();
        if matches!(item.sub, TextSub::Plain)
            && (label == "checkbox_selected" || label == "checkbox_unselected")
        {
            let check = if label == "checkbox_selected" { "[x]" } else { "[ ]" };
            text = if text.chars().next().is_some_and(pyfmt::is_space) {
                format!("- {check}{text}")
            } else {
                format!("- {check} {text}")
            };
        }
        if (is_list_item || is_heading) && child_group.is_none() {
            text = if is_heading { text.replace('\n', " ") } else { md_line_breaks(&text) };
            text =
                post_process(&text, item.formatting.as_ref(), item.hyperlink.as_ref(), true, true);
            processing_pending = false;
        }
        let text_part = match &item.sub {
            TextSub::ListItem { .. } => self.list_item_text(idx, &text, &mut content_indent)?,
            TextSub::Title | TextSub::Section { .. } if flags.in_table_cell => text.clone(),
            TextSub::Title => format!("# {text}"),
            TextSub::Section { level } => {
                let hashes = usize::try_from((level + 1).min(6)).unwrap_or(6);
                format!("{} {text}", "#".repeat(hashes))
            }
            TextSub::Code { language } => {
                let bt = inline || item.hyperlink.is_some();
                let lang =
                    if language == "unknown" { String::new() } else { language.to_lowercase() };
                escape_html = false;
                escape_us = false;
                if bt { code_span(&text) } else { code_block(&text, &lang) }
            }
            TextSub::Formula => {
                escape_html = false;
                escape_us = false;
                if !text.is_empty() {
                    if inline { format!("${text}$") } else { format!("$${text}$$") }
                } else if !item.orig.is_empty() {
                    "<!-- formula-not-decoded -->".into()
                } else {
                    String::new()
                }
            }
            _ => md_line_breaks(&text),
        };
        if !text_part.is_empty() {
            res_parts.push(self.leaf(text_part.clone(), idx));
        }
        if is_list_item {
            let all_handled = {
                let mut all = true;
                for c in &node.children {
                    if !(visited.contains(c)
                        || doc.nodes[doc.resolve(c)?].is_group(GroupKind::List))
                    {
                        all = false;
                        break;
                    }
                }
                all
            };
            if !all_handled {
                let mut parts = self.get_parts(Some(idx), 0, false, visited, flags)?;
                for part in &mut parts {
                    part.text = pyfmt::indent(&part.text, &content_indent);
                }
                res_parts.extend(parts);
            }
        }
        if node.floating.is_some() {
            let ftn = self.serialize_footnotes(idx)?;
            if !ftn.text.is_empty() {
                res_parts.push(ftn);
            }
            // captions of the text serializer walk with a new visited set
            let cap = self.serialize_captions(idx, &mut HashSet::new(), flags)?;
            if !cap.text.is_empty() {
                res_parts.push(cap);
            }
        }
        let texts: Vec<&str> = res_parts.iter().map(|r| r.text.as_str()).collect();
        let sep = if inline { " " } else { "\n\n" };
        let mut text = if is_list_item && texts.len() > 1 {
            let first_sep =
                if !text_part.is_empty() && child_group.is_none() && item.text.is_empty() {
                    "\n"
                } else {
                    sep
                };
            format!("{}{first_sep}{}\n", texts[0], texts[1..].join(sep))
        } else {
            texts.join(sep)
        };
        if processing_pending {
            text = post_process(
                &text,
                item.formatting.as_ref(),
                item.hyperlink.as_ref(),
                escape_html,
                escape_us,
            );
        }
        Ok(self.combine(text, &res_parts))
    }

    /// The marker and text of a list item; sets the content indent.
    fn list_item_text(
        &self,
        idx: usize,
        text: &str,
        content_indent: &mut String,
    ) -> Result<String> {
        let doc = self.doc;
        let node = &doc.nodes[idx];
        let marker = match node.text().map(|t| &t.sub) {
            Some(TextSub::ListItem { marker, .. }) => marker.as_str(),
            _ => "-",
        };
        let mut pieces: Vec<String> = Vec::new();
        let case_auto = marker.chars().any(pyfmt::is_alnum);
        // re.fullmatch(r"\d+\.", marker)
        let is_numbered = marker.strip_suffix('.').is_some_and(|digits| {
            !digits.is_empty() && digits.chars().all(pyfmt::is_decimal_digit)
        });
        let case_already_valid = matches!(marker, "-" | "*" | "+") || is_numbered;
        if !case_already_valid {
            let mut md_marker = "-".to_owned();
            if let Some(parent) = &node.parent {
                let list = doc.resolve(parent)?;
                if doc.nodes[list].is_group(GroupKind::List)
                    && doc.first_item_is_enumerated(list)?
                    && marker.is_empty()
                {
                    let mut pos: i64 = -1;
                    for (i, child) in doc.nodes[list].children.iter().enumerate() {
                        if doc.resolve(child)? == idx {
                            pos = i64::try_from(i).unwrap_or(i64::MAX);
                            break;
                        }
                    }
                    md_marker = format!("{}.", pos + 1);
                }
            }
            pieces.push(md_marker);
        }
        if !marker.is_empty() && (case_auto || case_already_valid) {
            pieces.push(marker.to_owned());
        }
        pieces.push(text.to_owned());
        if pieces.len() > 1 {
            *content_indent = " ".repeat(pieces[0].chars().count() + 1);
        }
        Ok(pieces.join(" "))
    }

    /// `MarkdownListSerializer.serialize`.
    fn serialize_list(
        &self,
        idx: usize,
        list_level: usize,
        inline: bool,
        visited: &mut HashSet<String>,
        flags: Flags,
    ) -> Result<SerRes> {
        let doc = self.doc;
        let parts = self.get_parts(Some(idx), list_level + 1, inline, visited, flags)?;
        let mut my_parts: Vec<SerRes> = Vec::new();
        for p in parts {
            let mut merged = false;
            if !my_parts.is_empty()
                && !p.text.is_empty()
                && let Some(parent) = p.spans.first().and_then(|s| doc.nodes[*s].parent.as_ref())
            {
                {
                    let group = doc.resolve(parent)?;
                    if doc.nodes[group].is_group(GroupKind::Inline) {
                        let host = match &doc.nodes[group].parent {
                            Some(h) => Some(doc.resolve(h)?),
                            None => None,
                        };
                        let sep_host = match host.and_then(|h| doc.nodes[h].text()) {
                            Some(t) if !t.text.is_empty() => " ",
                            _ => "",
                        };
                        if let Some(last) = my_parts.last_mut() {
                            last.text = format!("{}{sep_host}{}", last.text, p.text);
                            last.spans.extend(p.spans.iter().copied());
                        }
                        merged = true;
                    }
                }
            }
            if !merged {
                my_parts.push(p);
            }
        }
        let indent_str = " ".repeat(list_level * INDENT);
        let mut texts = Vec::with_capacity(my_parts.len());
        let mut item_seen = false;
        for c in &my_parts {
            let sublist = self.sublist_child_of_part(c, idx)?;
            if let (Some(sublist), false) = (sublist, item_seen) {
                let marker = self.orphan_sublist_marker(sublist, idx)?;
                let (first, rest) = match c.text.split_once('\n') {
                    Some((f, r)) => (f, Some(r)),
                    None => (c.text.as_str(), None),
                };
                let gap_n = INDENT.saturating_sub(marker.chars().count()).clamp(1, 4);
                let mut t =
                    format!("{indent_str}{marker}{}{}", " ".repeat(gap_n), pyfmt::lstrip(first));
                if let Some(rest) = rest {
                    t.push('\n');
                    t.push_str(rest);
                }
                texts.push(t);
            } else if c.text.starts_with(' ') {
                texts.push(c.text.clone());
            } else {
                texts.push(pyfmt::indent(&c.text, &indent_str));
            }
            item_seen = true;
        }
        let text = texts.join("\n");
        Ok(self.combine(text.trim_end_matches('\n').to_owned(), &my_parts))
    }

    /// `MarkdownListSerializer._sublist_child_of_part`.
    fn sublist_child_of_part(&self, part: &SerRes, list: usize) -> Result<Option<usize>> {
        let doc = self.doc;
        let Some(mut node) = part.spans.first().copied() else { return Ok(None) };
        for _ in 0..=doc.nodes.len() {
            let Some(parent) = &doc.nodes[node].parent else { return Ok(None) };
            let parent = doc.resolve(parent)?;
            if doc.nodes[parent].self_ref == doc.nodes[list].self_ref {
                return Ok(doc.nodes[node].is_group(GroupKind::List).then_some(node));
            }
            node = parent;
        }
        Err(Error::Parse("invalid DoclingDocument: a cycle of parents".into()))
    }

    /// `MarkdownListSerializer._orphan_sublist_marker`.
    fn orphan_sublist_marker(&self, sublist: usize, list: usize) -> Result<String> {
        let doc = self.doc;
        if doc.first_item_is_enumerated(list)? {
            for (pos, child) in doc.nodes[list].children.iter().enumerate() {
                if *child == doc.nodes[sublist].self_ref {
                    return Ok(format!("{}.", pos + 1));
                }
            }
        }
        Ok("-".into())
    }

    /// `MarkdownInlineSerializer.serialize`.
    fn serialize_inline(
        &self,
        idx: usize,
        list_level: usize,
        visited: &mut HashSet<String>,
        flags: Flags,
    ) -> Result<SerRes> {
        let parts = self.get_parts(Some(idx), list_level, true, visited, flags)?;
        Ok(self.combine(Self::join_nonempty(&parts, ""), &parts))
    }

    /// `_mark_subtree_visited`.
    fn mark_subtree_visited(
        &self,
        idx: usize,
        visited: &mut HashSet<String>,
        depth: usize,
    ) -> Result<()> {
        if depth > 1000 {
            return Err(Error::Parse(
                "invalid DoclingDocument: maximum recursion depth exceeded".into(),
            ));
        }
        visited.insert(self.self_ref(idx).to_owned());
        for child in &self.doc.nodes[idx].children {
            self.mark_subtree_visited(self.doc.resolve(child)?, visited, depth + 1)?;
        }
        Ok(())
    }

    /// `_collect_subtree_text`.
    fn collect_subtree_text(&self, idx: usize, depth: usize) -> Result<String> {
        if depth > 1000 {
            return Err(Error::Parse(
                "invalid DoclingDocument: maximum recursion depth exceeded".into(),
            ));
        }
        let node = &self.doc.nodes[idx];
        let mut parts = Vec::new();
        if let Kind::Table(data) = &node.kind {
            if self.is_excluded(idx) {
                return Ok(String::new());
            }
            let mut seen = HashSet::new();
            for row in data.grid() {
                for cell in row {
                    let text = match &cell.rich_ref {
                        Some(r) => {
                            if !seen.insert((cell.start_row, cell.start_col)) {
                                continue;
                            }
                            self.collect_subtree_text(self.doc.resolve(r)?, depth + 1)?
                        }
                        None => cell.text.clone(),
                    };
                    if !text.is_empty() {
                        parts.push(text);
                    }
                }
            }
            return Ok(parts.join(" "));
        }
        if let Some(t) = node.text()
            && !self.is_excluded(idx)
            && !t.text.is_empty()
        {
            parts.push(t.text.clone());
        }
        for child in &node.children {
            let text = self.collect_subtree_text(self.doc.resolve(child)?, depth + 1)?;
            if !text.is_empty() {
                parts.push(text);
            }
        }
        Ok(parts.join(if node.is_group(GroupKind::Inline) { "" } else { " " }))
    }

    /// `MarkdownTableSerializer.serialize`.
    fn serialize_table(
        &self,
        idx: usize,
        data: &TableData,
        visited: &mut HashSet<String>,
        flags: Flags,
    ) -> Result<SerRes> {
        if flags.nested_in_table {
            self.mark_subtree_visited(idx, visited, 0)?;
            return Ok(self.leaf(self.collect_subtree_text(idx, 0)?, idx));
        }
        let mut res_parts = Vec::new();
        let cap = self.serialize_captions(idx, visited, flags)?;
        if !cap.text.is_empty() {
            res_parts.push(cap);
        }
        if !self.is_excluded(idx) {
            let mut rich_texts: HashMap<(i64, i64), String> = HashMap::new();
            let mut rows = Vec::new();
            for row in data.grid() {
                let mut rendered = Vec::with_capacity(row.len());
                for cell in row {
                    let text = match &cell.rich_ref {
                        Some(r) => {
                            let key = (cell.start_row, cell.start_col);
                            if let Some(text) = rich_texts.get(&key) {
                                text.clone()
                            } else {
                                let item = self.doc.resolve(r)?;
                                let inner = Flags { in_table_cell: true, nested_in_table: true };
                                let text =
                                    self.serialize(Some(item), 0, false, visited, inner)?.text;
                                rich_texts.insert(key, text.clone());
                                text
                            }
                        }
                        None => cell.text.clone(),
                    };
                    rendered.push(cell_markdown(&text));
                }
                rows.push(rendered);
            }
            let table_text = render_table(data, &rows);
            if !table_text.is_empty() {
                res_parts.push(self.leaf(table_text, idx));
            }
        }
        let ftn = self.serialize_footnotes(idx)?;
        if !ftn.text.is_empty() {
            res_parts.push(ftn);
        }
        let text = res_parts.iter().map(|r| r.text.as_str()).collect::<Vec<_>>().join("\n\n");
        Ok(self.combine(text, &res_parts))
    }

    /// `MarkdownPictureSerializer.serialize`.
    fn serialize_picture(
        &self,
        idx: usize,
        visited: &mut HashSet<String>,
        flags: Flags,
    ) -> Result<SerRes> {
        let mut res_parts = Vec::new();
        let cap = self.serialize_captions(idx, visited, flags)?;
        if !cap.text.is_empty() {
            res_parts.push(cap);
        }
        if !self.is_excluded(idx) && !self.image_placeholder.is_empty() {
            res_parts.push(self.leaf(self.image_placeholder.to_owned(), idx));
        }
        let ftn = self.serialize_footnotes(idx)?;
        if !ftn.text.is_empty() {
            res_parts.push(ftn);
        }
        Ok(self.combine(Self::join_nonempty(&res_parts, "\n\n"), &res_parts))
    }

    /// `MarkdownFallbackSerializer.serialize` for groups and tracks.
    fn serialize_fallback(
        &self,
        idx: usize,
        visited: &mut HashSet<String>,
        flags: Flags,
    ) -> Result<SerRes> {
        let node = &self.doc.nodes[idx];
        let mut parts = self.get_parts(Some(idx), 0, false, visited, flags)?;
        if matches!(node.kind, Kind::Track) {
            if node.floating.as_ref().is_some_and(|f| f.has_image) && !self.is_excluded(idx) {
                parts.insert(0, self.leaf(self.image_placeholder.to_owned(), idx));
            }
            let cap = self.serialize_captions(idx, visited, flags)?;
            if !cap.text.is_empty() {
                parts.insert(0, cap);
            }
        }
        Ok(self.combine(Self::join_nonempty(&parts, "\n\n"), &parts))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use crate::document_loaders::docling::document::Script;

    #[test]
    fn escaping_matches_python() {
        assert_eq!(escape_underscores("a_b ![x_y](p_q.png) c\\_d"), "a\\_b ![x_y](p_q.png) c\\_d");
        assert_eq!(
            markdown_link_destination("http://a.b/x y(1)&amp;z&q"),
            "http://a.b/x%20y%281%29&amp;amp;z&q"
        );
        assert!(!is_safe_hyperlink(" javascript:alert(1)"));
        assert!(is_safe_hyperlink("C:/x"));
        assert!(is_safe_hyperlink("docs/a.md"));
        assert_eq!(code_span("a`b"), "``a`b``");
        assert_eq!(code_span("`a"), "`` `a ``");
        assert_eq!(code_block("x", "python"), "```python\nx\n```");
    }

    #[test]
    fn post_process_hoists_whitespace() {
        let bold = Formatting {
            bold: true,
            italic: false,
            underline: false,
            strikethrough: false,
            script: Script::Baseline,
        };
        assert_eq!(post_process(" a_b ", Some(&bold), None, true, true), " **a\\_b** ");
        assert_eq!(post_process("  ", Some(&bold), None, true, true), "  ");
    }
}
