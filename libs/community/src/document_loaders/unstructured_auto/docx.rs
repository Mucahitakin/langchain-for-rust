//! `partition_docx` on the document model of python-docx 1.2.0.

use std::collections::{HashMap, HashSet};
use std::io::Cursor;

use langchain_core::{Error, Result};
use serde_json::{Map, Value, json};

use super::super::unstructured_elements::{
    Element, clean_bullets, env_limit, is_bulleted_text, is_email_address,
    is_possible_narrative_text, is_us_city_state_zip, py_int, py_split_join, py_strip,
};
use super::docx_labels::{Labels, Styles, py_float, style_reference};
use super::dom::{self, Child, Document};
use super::html_table::{collapse, htmlify};
use super::opc::{
    Flavour, Package, Target, attribute_error, key_error, missing_attribute, value_error,
};

const HEADER: &str = "application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml";
const FOOTER: &str = "application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml";
const MAIN: &str =
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml";
const NUMBERING: &str =
    "application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml";
const SETTINGS: &str =
    "application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml";
const STYLES: &str = "application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml";
const PARSED: &[&str] = &[
    HEADER,
    FOOTER,
    MAIN,
    NUMBERING,
    SETTINGS,
    STYLES,
    "application/vnd.openxmlformats-officedocument.wordprocessingml.comments+xml",
    "application/vnd.openxmlformats-package.core-properties+xml",
];

/// `STYLE_TO_ELEMENT_MAPPING`
fn style_category(name: &str) -> Option<&'static str> {
    Some(match name {
        "Heading 1" | "Heading 2" | "Heading 3" | "Heading 4" | "Heading 5" | "Heading 6"
        | "Heading 7" | "Heading 8" | "Heading 9" | "Subtitle" | "TOCHeading" | "Title" => "Title",
        "List" | "List 2" | "List 3" | "List Bullet" | "List Bullet 2" | "List Bullet 3"
        | "List Continue" | "List Continue 2" | "List Continue 3" | "List Number"
        | "List Number 2" | "List Number 3" | "List Paragraph" => "ListItem",
        "Caption" | "Intense Quote" | "Macro Text" | "No Spacing" | "Quote" => "UncategorizedText",
        _ => return None,
    })
}

fn is_wrapper(tag: &str) -> bool {
    matches!(
        tag,
        "w:sdt"
            | "w:ins"
            | "w:moveTo"
            | "w:customXml"
            | "w:smartTag"
            | "w:fldSimple"
            | "w:dir"
            | "w:bdo"
    )
}

/// What takes the place of a wrapper, `None` for a table of contents, which
/// stays.
fn wrapped(document: &mut Document, wrapper: usize) -> Option<Vec<Child>> {
    let content = if document.tag(wrapper) == "w:sdt" {
        if let Some(properties) = document.child(wrapper, "w:sdtPr") {
            if let Some(flag) = document.child(properties, "w:showingPlcHdr") {
                let off = matches!(document.attribute(flag, "w:val"), Some("0" | "false" | "off"));
                if !off {
                    return Some(Vec::new());
                }
            }
            let gallery = document.path(properties, &["w:docPartObj", "w:docPartGallery"]);
            if gallery.and_then(|g| document.attribute(g, "w:val")) == Some("Table of Contents") {
                return None;
            }
        }
        match document.child(wrapper, "w:sdtContent") {
            Some(content) => content,
            None => return Some(Vec::new()),
        }
    } else {
        wrapper
    };
    let children = std::mem::take(&mut document.0[content].children);
    Some(children.into_iter().filter(|c| !matches!(c, Child::Text(_))).collect())
}

/// `_unwrap_nested_content`: insertions, content controls and the like are
/// replaced by what they contain.
fn unwrap_nested(document: &mut Document, id: usize) {
    fn place(document: &mut Document, child: Child, parent: usize, out: &mut Vec<Child>) {
        if let Child::Element(id) = child {
            if is_wrapper(document.tag(id))
                && let Some(children) = wrapped(document, id)
            {
                for child in children {
                    place(document, child, parent, out);
                }
                return;
            }
            unwrap_nested(document, id);
            document.0[id].parent = Some(parent);
        }
        out.push(child);
    }
    let children = std::mem::take(&mut document.0[id].children);
    let mut out = Vec::with_capacity(children.len());
    for child in children {
        place(document, child, id, &mut out);
    }
    document.0[id].children = out;
}

/// `CT_R.text`
fn run_text(document: &Document, run: usize) -> String {
    let mut out = String::new();
    for id in document.children(run) {
        match document.tag(id) {
            "w:t" => out.push_str(&document.text(id)),
            "w:tab" | "w:ptab" => out.push('\t'),
            "w:noBreakHyphen" => out.push('-'),
            "w:cr" => out.push('\n'),
            "w:br" if document.attribute(id, "w:type").is_none_or(|t| t == "textWrapping") => {
                out.push('\n');
            }
            _ => {}
        }
    }
    out
}

/// The text of a run or of the runs of a hyperlink, else nothing.
fn inline_text(document: &Document, id: usize) -> String {
    match document.tag(id) {
        "w:r" => run_text(document, id),
        "w:hyperlink" => document
            .children(id)
            .filter(|run| document.tag(*run) == "w:r")
            .map(|run| run_text(document, run))
            .collect(),
        _ => String::new(),
    }
}

/// `paragraph.text`
fn paragraph_text(document: &Document, paragraph: usize) -> String {
    document.children(paragraph).map(|id| inline_text(document, id)).collect()
}

/// The first `wp:inline` in a `w:drawing` below a run.
fn first_inline(document: &Document, id: usize, drawing: bool) -> Option<usize> {
    document.children(id).find_map(|child| match document.tag(child) {
        "wp:inline" if drawing => Some(child),
        tag => first_inline(document, child, drawing || tag == "w:drawing"),
    })
}

/// `_paragraph_text`: with the text boxes of inline drawings.
fn full_paragraph_text(document: &Document, paragraph: usize) -> String {
    let mut out = String::new();
    for id in document.children(paragraph) {
        out.push_str(&inline_text(document, id));
        if document.tag(id) == "w:r"
            && let Some(inline) = first_inline(document, id, false)
        {
            for run in document.descendants(inline) {
                if document.tag(run) == "w:r" {
                    out.push_str(&run_text(document, run));
                }
            }
        }
    }
    out
}

/// `ST_OnOff` of an element with a `w:val`, which is on without it.
fn is_on(document: &Document, id: usize) -> Result<bool> {
    match document.attribute(id, "w:val") {
        None | Some("1" | "true" | "on") => Ok(true),
        Some("0" | "false" | "off") => Ok(false),
        Some(other) => Err(Error::InvalidInput(format!(
            "InvalidXmlError: value must be one of '1', '0', 'true', 'false', 'on', or 'off', got \
             '{other}'"
        ))),
    }
}

/// `_iter_paragraph_emphasis`: the bold and italic runs.
fn emphasis(document: &Document, paragraph: usize) -> Result<Vec<(String, &'static str)>> {
    let mut out = Vec::new();
    for run in tagged(document, paragraph, &["w:r"]) {
        let text = run_text(document, run);
        let text = py_strip(&text);
        if text.is_empty() {
            continue;
        }
        for (name, tag) in [("w:b", "b"), ("w:i", "i")] {
            if let Some(flag) = document.path(run, &["w:rPr", name])
                && is_on(document, flag)?
            {
                out.push((text.to_owned(), tag));
            }
        }
    }
    Ok(out)
}

fn set_emphasis(metadata: &mut Map<String, Value>, emphasis: &[(String, &'static str)]) {
    if !emphasis.is_empty() {
        let texts: Vec<&str> = emphasis.iter().map(|(text, _)| text.as_str()).collect();
        let tags: Vec<&str> = emphasis.iter().map(|(_, tag)| *tag).collect();
        metadata.insert("emphasized_text_contents".into(), json!(texts));
        metadata.insert("emphasized_text_tags".into(), json!(tags));
    }
}

/// Whether a cell continues the one above it.
fn is_continued(document: &Document, cell: usize) -> bool {
    document.path(cell, &["w:tcPr", "w:vMerge"]).is_some_and(|merge| {
        document.attribute(merge, "w:val").is_none_or(|value| value == "continue")
    })
}

/// The children of an element with one of the tags.
fn tagged(document: &Document, id: usize, tags: &[&str]) -> Vec<usize> {
    document.children(id).filter(|child| tags.contains(&document.tag(*child))).collect()
}

/// `_iter_table_texts`
fn table_texts(document: &Document, table: usize, out: &mut Vec<String>) {
    for row in tagged(document, table, &["w:tr"]) {
        for cell in tagged(document, row, &["w:tc"]) {
            if is_continued(document, cell) {
                continue;
            }
            for block in tagged(document, cell, &["w:p", "w:tbl"]) {
                if document.tag(block) == "w:tbl" {
                    table_texts(document, block, out);
                } else {
                    let text = paragraph_text(document, block);
                    let text = py_strip(&text);
                    if !text.is_empty() {
                        out.push(text.to_owned());
                    }
                }
            }
        }
    }
}

/// The columns a row leaves out before and after its cells, and each cell
/// with its span.
struct Row {
    before: i64,
    after: i64,
    cells: Vec<(usize, i64)>,
}

fn table_rows(document: &Document, table: usize) -> Result<Vec<Row>> {
    let number = |id: usize, path: &[&str], default: i64| {
        let Some(id) = document.path(id, path) else { return Ok(default) };
        let value = document.attribute(id, "w:val");
        py_int(value.ok_or_else(|| missing_attribute("w:val", document.tag(id)))?)
    };
    tagged(document, table, &["w:tr"])
        .into_iter()
        .map(|row| {
            Ok(Row {
                cells: tagged(document, row, &["w:tc"])
                    .into_iter()
                    .map(|cell| Ok((cell, number(cell, &["w:tcPr", "w:gridSpan"], 1)?.max(1))))
                    .collect::<Result<_>>()?,
                before: number(row, &["w:trPr", "w:gridBefore"], 0)?,
                after: number(row, &["w:trPr", "w:gridAfter"], 0)?,
            })
        })
        .collect()
}

/// `cell_text`: the text of a cell with that of its tables, on one line.
fn cell_text(document: &Document, cell: usize, texts: &mut HashMap<usize, String>) -> String {
    if let Some(text) = texts.get(&cell) {
        return text.clone();
    }
    let mut parts = Vec::new();
    for block in tagged(document, cell, &["w:p", "w:tbl"]) {
        if document.tag(block) == "w:p" {
            parts.push(paragraph_text(document, block));
            continue;
        }
        for row in tagged(document, block, &["w:tr"]) {
            for cell in tagged(document, row, &["w:tc"]) {
                if !is_continued(document, cell) {
                    parts.push(cell_text(document, cell, texts));
                }
            }
        }
    }
    let text = py_split_join(&parts.join(" "));
    texts.insert(cell, text.clone());
    text
}

/// `_convert_table_to_html`
fn table_html(document: &Document, table: usize, remaining: &mut i64) -> Option<String> {
    let rows = match table_rows(document, table) {
        Ok(rows) => rows,
        Err(error) => {
            tracing::warn!(
                "Omitting text_as_html for a DOCX table with invalid layout-grid values: {error}"
            );
            return None;
        }
    };
    let cells = rows.iter().fold(0_i64, |sum, row| {
        let spans = row.cells.iter().fold(0_i64, |sum, (_, span)| sum.saturating_add(*span));
        sum.saturating_add(row.before.max(0)).saturating_add(spans).saturating_add(row.after.max(0))
    });
    if cells > *remaining {
        tracing::warn!(
            "Omitting text_as_html for a DOCX table spanning {cells} layout-grid cells: the \
             document's tables exceed DOCX_TABLE_MAX_CELLS."
        );
        return None;
    }
    *remaining -= cells;
    let mut texts = HashMap::new();
    let mut origins: HashMap<i64, usize> = HashMap::new();
    // -- the cell at every position, `None` where there is none --
    let mut grid: Vec<Vec<Option<usize>>> = Vec::with_capacity(rows.len());
    for row in &rows {
        let blank = |count: i64| (0..count).map(|_| None);
        let mut line: Vec<Option<usize>> = blank(row.before).collect();
        let mut offset = row.before;
        let mut covered: HashSet<i64> = HashSet::new();
        for (cell, span) in &row.cells {
            let columns = offset..offset + span;
            covered.extend(columns.clone());
            offset += span;
            let origin = if is_continued(document, *cell) {
                let Some(origin) = origins.get(&columns.start).copied() else {
                    for column in columns {
                        origins.remove(&column);
                    }
                    line.extend(blank(*span));
                    continue;
                };
                origin
            } else {
                *cell
            };
            origins.extend(columns.map(|column| (column, origin)));
            cell_text(document, origin, &mut texts);
            line.extend((0..*span).map(|_| Some(origin)));
        }
        origins.retain(|column, _| covered.contains(column));
        line.extend(blank(row.after));
        grid.push(line);
    }
    // -- a position without a cell is merged with no other --
    let mut free = document.0.len();
    let matrix: Vec<Vec<(&str, usize)>> = grid
        .iter()
        .map(|line| {
            line.iter()
                .map(|cell| {
                    if let Some(cell) = cell {
                        return (texts.get(cell).map_or("", String::as_str), *cell);
                    }
                    free += 1;
                    ("", free)
                })
                .collect()
        })
        .collect();
    Some(htmlify(&collapse(&matrix)))
}

/// A `w:lastRenderedPageBreak` with its run and the hyperlink around that.
#[derive(Clone, Copy)]
struct PageBreak {
    id: usize,
    run: usize,
    hyperlink: Option<usize>,
}

/// The first of the rendered page breaks of a paragraph.
fn first_page_break(document: &Document, paragraph: usize) -> Option<PageBreak> {
    let in_run = |run: usize, hyperlink: Option<usize>| {
        let id = document.child(run, "w:lastRenderedPageBreak")?;
        Some(PageBreak { id, run, hyperlink })
    };
    document.children(paragraph).find_map(|id| match document.tag(id) {
        "w:r" => in_run(id, None),
        "w:hyperlink" => {
            tagged(document, id, &["w:r"]).into_iter().find_map(|run| in_run(run, Some(id)))
        }
        _ => None,
    })
}

fn is_run_content(tag: &str) -> bool {
    matches!(tag, "w:br" | "w:cr" | "w:drawing" | "w:noBreakHyphen" | "w:ptab" | "w:t" | "w:tab")
}

/// A copy of an element with other children.
fn copy(document: &mut Document, id: usize, children: impl IntoIterator<Item = usize>) -> usize {
    let element = &document.0[id];
    let element = dom::Element {
        tag: element.tag.clone(),
        attributes: element.attributes.clone(),
        children: children.into_iter().map(Child::Element).collect(),
        parent: element.parent,
    };
    document.0.push(element);
    document.0.len() - 1
}

/// The children of an element before and after one of them.
fn around(document: &Document, parent: usize, id: usize) -> (Vec<usize>, Vec<usize>) {
    let mut before: Vec<usize> = document.children(parent).collect();
    let at = before.iter().position(|child| *child == id).unwrap_or(0);
    let after = before.split_off((at + 1).min(before.len()));
    before.pop();
    (before, after)
}

/// The parts of a paragraph before and after its first page break, `None`
/// for one without content.
fn split_paragraph(
    document: &mut Document,
    paragraph: usize,
    PageBreak { id, run, hyperlink }: PageBreak,
) -> (Option<usize>, Option<usize>) {
    let (before, after) = around(document, paragraph, hyperlink.unwrap_or(run));
    let (run_before, run_after) = around(document, run, id);
    let has_content =
        |document: &Document, ids: &[usize]| ids.iter().any(|i| is_run_content(document.tag(*i)));
    let runs = tagged(document, paragraph, &["w:r"]);
    let precedes =
        hyperlink.is_none() && runs.first() == Some(&run) && !has_content(document, &run_before);
    // -- any break that ends the last run counts, not only the first one --
    let follows = hyperlink.is_none()
        && runs.last().is_some_and(|run| {
            let inner: Vec<usize> = document.children(*run).collect();
            let last = inner.iter().rposition(|id| document.tag(*id) == "w:lastRenderedPageBreak");
            last.is_some_and(|i| !has_content(document, &inner[i + 1..]))
        });
    let only = |document: &Document, ids: &[usize], tag: &str| -> Vec<usize> {
        ids.iter().copied().filter(|id| document.tag(*id) == tag).collect()
    };
    let following = (!follows).then(|| {
        let mut children = only(document, &before, "w:pPr");
        if hyperlink.is_none() {
            let mut inner = only(document, &run_before, "w:rPr");
            inner.extend_from_slice(&run_after);
            children.push(copy(document, run, inner));
        }
        children.extend_from_slice(&after);
        copy(document, paragraph, children)
    });
    let preceding = (!precedes).then(|| {
        let mut children = before;
        children.push(if let Some(hyperlink) = hyperlink {
            // -- the whole hyperlink is on the page before the break --
            let (first, rest) = around(document, hyperlink, run);
            let inner = copy(document, run, run_before.into_iter().chain(run_after));
            copy(document, hyperlink, first.into_iter().chain([inner]).chain(rest))
        } else {
            copy(document, run, run_before)
        });
        copy(document, paragraph, children)
    });
    (preceding, following)
}

/// A part of a paragraph.
enum Item {
    Paragraph(usize),
    PageBreak,
}

fn paragraph_items(document: &mut Document, paragraph: usize) -> Vec<Item> {
    let mut out = Vec::new();
    let mut current = paragraph;
    while let Some(found) = first_page_break(document, current) {
        let (preceding, following) = split_paragraph(document, current, found);
        out.extend(preceding.map(Item::Paragraph));
        out.push(Item::PageBreak);
        match following {
            Some(following) => current = following,
            None => return out,
        }
    }
    out.push(Item::Paragraph(current));
    out
}

/// Characters `isdigit` takes and `int` does not.
fn is_digit_only(c: char) -> bool {
    matches!(c, '\u{b2}' | '\u{b3}' | '\u{b9}' | '\u{2070}' | '\u{2074}'..='\u{2079}'
        | '\u{2080}'..='\u{2089}' | '\u{2460}'..='\u{2468}' | '\u{2474}'..='\u{247c}'
        | '\u{2488}'..='\u{2490}' | '\u{24ea}' | '\u{24f5}'..='\u{24fd}' | '\u{24ff}'
        | '\u{2776}'..='\u{277e}' | '\u{2780}'..='\u{2788}' | '\u{278a}'..='\u{2792}')
}

/// `_parse_category_depth_by_style_name`
fn style_name_depth(name: &str) -> Result<i64> {
    if name == "Subtitle" {
        return Ok(1);
    }
    if !name.starts_with("Heading") && !name.starts_with("List") {
        return Ok(0);
    }
    let words = py_split_join(name);
    let last = words.rsplit(' ').next().unwrap_or_default();
    let is_digit = |c: char| is_digit_only(c) || py_int(&c.to_string()).is_ok();
    if last.is_empty() || !last.chars().all(is_digit) {
        return Ok(0);
    }
    Ok(py_int(last)?.saturating_sub(1))
}

struct Partitioner<'a> {
    package: &'a Package,
    main: usize,
    document: Document,
    styles: Styles<'a>,
    labels: Labels<'a>,
    cells_remaining: i64,
    literal_numbering: bool,
    has_page_numbers: bool,
    page: i64,
    elements: Vec<Element>,
}

impl Partitioner<'_> {
    fn page_number(&self, metadata: &mut Map<String, Value>) {
        if self.has_page_numbers {
            metadata.insert("page_number".into(), Value::from(self.page));
        }
    }

    fn page_break(&mut self) {
        self.page += 1;
        self.elements.push(Element::new("PageBreak", ""));
    }

    /// The `w:val` of an element of the properties of a paragraph.
    fn property(&self, paragraph: usize, path: &[&str]) -> Option<&str> {
        let properties = self.document.child(paragraph, "w:pPr")?;
        self.document.attribute(self.document.path(properties, path)?, "w:val")
    }

    /// `_style_name`
    fn style_name(&mut self, paragraph: usize) -> Result<String> {
        let reference = style_reference(&self.document, paragraph)?;
        let name = match self.styles.of_paragraph(reference)? {
            Some(style) => self.styles.name(style)?,
            None => None,
        };
        Ok(name.filter(|name| !name.is_empty()).unwrap_or_else(|| "Normal".into()))
    }

    fn style_type(&mut self, paragraph: usize) -> Result<Option<&'static str>> {
        Ok(style_category(&self.style_name(paragraph)?))
    }

    fn has_outline_level(&mut self, paragraph: usize) -> Result<bool> {
        if let Some(level) = self.property(paragraph, &["w:outlineLvl"]) {
            return Ok(is_heading_level(level));
        }
        let reference = style_reference(&self.document, paragraph)?;
        let Some(style) = self.styles.of_paragraph(reference)? else { return Ok(false) };
        self.styles.has_outline_level(style)
    }

    fn is_numbered_heading(&mut self, paragraph: usize) -> Result<bool> {
        let styled = self.document.path(paragraph, &["w:pPr", "w:pStyle"]).is_some();
        Ok((styled && self.style_type(paragraph)? == Some("Title"))
            || self.has_outline_level(paragraph)?)
    }

    fn has_style_numbering(&mut self, paragraph: usize) -> bool {
        self.labels.has_style_numbering(&self.document, &mut self.styles, paragraph)
    }

    fn is_numbered_heading_in_list_style(&mut self, paragraph: usize) -> Result<bool> {
        let own =
            self.property(paragraph, &["w:numPr", "w:numId"]).map(|id| !matches!(id, "" | "0"));
        let numbered = own.unwrap_or_else(|| self.has_style_numbering(paragraph));
        Ok(numbered && self.is_numbered_heading(paragraph)?)
    }

    fn is_list_item(&mut self, paragraph: usize) -> Result<bool> {
        if is_bulleted_text(&paragraph_text(&self.document, paragraph)) {
            return Ok(true);
        }
        // -- `'<w:numPr>' in paragraph._p.xml` --
        let numbered = self.literal_numbering
            && self.document.descendants(paragraph).into_iter().any(|id| {
                let element = &self.document.0[id];
                element.tag == "w:numPr"
                    && element.attributes.is_empty()
                    && !element.children.is_empty()
            });
        if numbered {
            return Ok(!self.is_numbered_heading(paragraph)?);
        }
        if !self.has_style_numbering(paragraph)
            || self.style_type(paragraph)?.is_some_and(|category| category != "ListItem")
        {
            return Ok(false);
        }
        Ok(!self.has_outline_level(paragraph)?)
    }

    /// `_parse_category_depth_by_style`
    fn category_depth(&self, paragraph: usize, style: &str) -> Result<i64> {
        let depth = style_name_depth(style)?;
        if style_category(style) == Some("Title") && (depth > 0 || style.starts_with("Heading")) {
            return Ok(depth);
        }
        if let Some(level) = self.property(paragraph, &["w:numPr", "w:ilvl"]) {
            let level = py_float(level)?;
            if !level.is_finite() {
                return Err(value_error("cannot convert float to integer"));
            }
            #[allow(clippy::cast_possible_truncation)]
            return Ok(level.round_ties_even() as i64);
        }
        Ok(depth.max(0))
    }

    /// `_paragraph_metadata`
    fn paragraph_metadata(&mut self, paragraph: usize) -> Result<Map<String, Value>> {
        let style = self.style_name(paragraph)?;
        let depth = self.category_depth(paragraph, &style)?;
        let mut metadata = Map::new();
        metadata.insert("category_depth".into(), Value::from(depth));
        set_emphasis(&mut metadata, &emphasis(&self.document, paragraph)?);
        let (mut texts, mut urls, mut links) = (Vec::new(), Vec::new(), Vec::new());
        let mut offset = 0;
        for id in tagged(&self.document, paragraph, &["w:r", "w:hyperlink"]) {
            let text = inline_text(&self.document, id);
            let start = offset;
            offset += text.chars().count();
            if self.document.tag(id) == "w:r" {
                continue;
            }
            let attribute = |name| self.document.attribute(id, name).filter(|v| !v.is_empty());
            let Some(relationship) = attribute("r:id") else { continue };
            let mut url = self.package.target_reference(self.main, relationship)?;
            if url.is_empty() || text.is_empty() {
                continue;
            }
            if let Some(anchor) = attribute("w:anchor") {
                url = format!("{url}#{anchor}");
            }
            links.push(json!({"text": text, "url": url, "start_index": start}));
            texts.push(text);
            urls.push(url);
        }
        if !links.is_empty() {
            metadata.insert("link_texts".into(), json!(texts));
            metadata.insert("link_urls".into(), json!(urls));
            metadata.insert("links".into(), Value::Array(links));
        }
        self.page_number(&mut metadata);
        metadata.insert("style_name".into(), Value::from(style));
        Ok(metadata)
    }

    /// `_classify_paragraph_to_element`
    fn classify(&mut self, paragraph: usize, label: &str) -> Result<()> {
        let text = full_paragraph_text(&self.document, paragraph);
        if py_strip(&text).is_empty() {
            return Ok(());
        }
        let mut metadata = self.paragraph_metadata(paragraph)?;
        let (category, text) = if self.is_list_item(paragraph)? {
            let text = py_strip(&clean_bullets(&text)).to_owned();
            if text.is_empty() {
                return Ok(());
            }
            ("ListItem", text)
        } else {
            let mut category = self.style_type(paragraph)?;
            if category == Some("ListItem") && self.is_numbered_heading_in_list_style(paragraph)? {
                category = None;
            }
            let category = match category {
                Some(category) => category,
                None => text_category(&paragraph_text(&self.document, paragraph))?,
            };
            (category, text)
        };
        let text = if label.is_empty() {
            text
        } else {
            // -- the label moves the links --
            let shift = label.chars().count() as u64 + 1;
            if let Some(Value::Array(links)) = metadata.get_mut("links") {
                for link in links {
                    let start = link["start_index"].as_u64().unwrap_or(0);
                    link["start_index"] = Value::from(start + shift);
                }
            }
            format!("{label} {text}")
        };
        let mut element = Element::new(category, text);
        element.metadata = metadata;
        self.elements.push(element);
        Ok(())
    }

    /// `_iter_paragraph_elements`
    fn paragraph(&mut self, paragraph: usize) -> Result<()> {
        let mut label = self.labels.label(&self.document, &mut self.styles, paragraph);
        for item in paragraph_items(&mut self.document, paragraph) {
            match item {
                Item::Paragraph(part) => {
                    self.classify(part, &label)?;
                    if !py_strip(&full_paragraph_text(&self.document, part)).is_empty() {
                        label.clear();
                    }
                }
                Item::PageBreak => self.page_break(),
            }
        }
        Ok(())
    }

    /// `_advance_table_numbering` and `_table_emphasis`, for which only the
    /// paragraphs in the cells of the table itself count.
    fn walk_table(&mut self, table: usize, nested: bool, out: &mut Vec<(String, &'static str)>) {
        for row in tagged(&self.document, table, &["w:tr"]) {
            for cell in tagged(&self.document, row, &["w:tc"]) {
                if is_continued(&self.document, cell) {
                    continue;
                }
                for block in tagged(&self.document, cell, &["w:p", "w:tbl"]) {
                    if self.document.tag(block) == "w:tbl" {
                        self.walk_table(block, true, out);
                        continue;
                    }
                    self.labels.label(&self.document, &mut self.styles, block);
                    if nested {
                        continue;
                    }
                    match emphasis(&self.document, block) {
                        Ok(found) => out.extend(found),
                        Err(error) => tracing::warn!(
                            "Skipping emphasis of a DOCX table paragraph due to: {error}"
                        ),
                    }
                }
            }
        }
    }

    /// `_iter_table_element`
    fn table(&mut self, table: usize) {
        let mut found = Vec::new();
        self.walk_table(table, false, &mut found);
        let html = table_html(&self.document, table, &mut self.cells_remaining);
        let mut texts = Vec::new();
        table_texts(&self.document, table, &mut texts);
        let mut element = Element::new("Table", texts.join(" "));
        if let Some(html) = html {
            element.metadata.insert("text_as_html".into(), Value::from(html));
        }
        self.page_number(&mut element.metadata);
        set_emphasis(&mut element.metadata, &found);
        self.elements.push(element);
    }

    /// `_header_footer_text`
    fn header_text(&self, id: &str, content_type: &str) -> Result<String> {
        let relationship = self.package.parts[self.main].relationship(id);
        let Some(Target::Part(part)) = relationship.map(|r| &r.target) else {
            tracing::warn!("Skipping a header/footer with an unresolved relationship id '{id}'");
            return Ok(String::new());
        };
        let part = &self.package.parts[*part];
        let document = part
            .xml
            .as_ref()
            .filter(|document| {
                part.content_type == content_type && matches!(document.tag(0), "w:hdr" | "w:ftr")
            })
            .ok_or_else(|| attribute_error("'Part' object has no attribute 'element'"))?;
        let mut out = Vec::new();
        for block in tagged(document, 0, &["w:p", "w:tbl"]) {
            let text = if document.tag(block) == "w:p" {
                py_strip(&paragraph_text(document, block)).to_owned()
            } else {
                let mut texts = Vec::new();
                table_texts(document, block, &mut texts);
                texts.join(" ")
            };
            if !text.is_empty() {
                out.push(text);
            }
        }
        Ok(out.join("\n"))
    }

    /// `_iter_section_headers` and `_iter_section_footers`
    fn headers(&mut self, section: usize, footers: bool) -> Result<()> {
        let (tag, category, content_type) = if footers {
            ("w:footerReference", "Footer", FOOTER)
        } else {
            ("w:headerReference", "Header", HEADER)
        };
        for (kind, name) in [("default", "primary"), ("first", "first_page"), ("even", "even_page")]
        {
            let used = match kind {
                "first" => match self.document.child(section, "w:titlePg") {
                    Some(flag) => is_on(&self.document, flag)?,
                    None => false,
                },
                "even" => self.even_and_odd_headers()?,
                _ => true,
            };
            let reference = tagged(&self.document, section, &[tag])
                .into_iter()
                .find(|id| self.document.attribute(*id, "w:type") == Some(kind));
            let Some(reference) = reference.filter(|_| used) else { continue };
            let id = self
                .document
                .attribute(reference, "r:id")
                .ok_or_else(|| missing_attribute("r:id", tag))?;
            let text = self.header_text(id, content_type)?;
            if !text.is_empty() {
                let mut element = Element::new(category, text);
                element.metadata.insert("header_footer_type".into(), Value::from(name));
                element.metadata.insert("category_depth".into(), Value::from(0));
                self.elements.push(element);
            }
        }
        Ok(())
    }

    /// `document.settings.odd_and_even_pages_header_footer`
    fn even_and_odd_headers(&self) -> Result<bool> {
        let relationships = &self.package.parts[self.main].relationships;
        let Some(settings) = self.package.related_by(relationships, "settings")? else {
            return Ok(false);
        };
        let part = &self.package.parts[settings];
        let document = part
            .xml
            .as_ref()
            .filter(|_| part.content_type == SETTINGS)
            .ok_or_else(|| attribute_error("'Part' object has no attribute 'settings'"))?;
        document.child(0, "w:evenAndOddHeaders").map_or(Ok(false), |flag| is_on(document, flag))
    }

    /// `_iter_section_page_breaks` and the headers.
    fn section_start(&mut self, index: usize, section: usize) -> Result<()> {
        let kind = self.document.child(section, "w:type");
        let odd = self.page % 2 == 1;
        match kind.and_then(|kind| self.document.attribute(kind, "w:val")) {
            // -- a page number is even on an even page: Python breaks there --
            Some("evenPage") if !odd => self.page_break(),
            Some("oddPage") if index > 0 && odd => self.page_break(),
            None | Some("evenPage" | "oddPage" | "continuous" | "nextColumn" | "nextPage") => {}
            Some(other) => {
                return Err(value_error(format!(
                    "WD_SECTION_START has no XML mapping for '{other}'"
                )));
            }
        }
        self.headers(section, false)
    }

    fn run(&mut self) -> Result<()> {
        let body = self.document.child(0, "w:body");
        let body = body.filter(|_| self.document.tag(0) == "w:document").ok_or_else(|| {
            attribute_error("'NoneType' object has no attribute 'inner_content_elements'")
        })?;
        let mut sections = Vec::new();
        for id in self.document.children(body) {
            match self.document.tag(id) {
                "w:p" => {
                    for properties in tagged(&self.document, id, &["w:pPr"]) {
                        sections.extend(tagged(&self.document, properties, &["w:sectPr"]));
                    }
                }
                "w:sectPr" => sections.push(id),
                _ => {}
            }
        }
        let mut current = 0;
        if let Some(section) = sections.first() {
            self.section_start(0, *section)?;
        }
        for block in tagged(&self.document, body, &["w:p", "w:tbl"]) {
            if self.document.tag(block) == "w:tbl" {
                self.table(block);
                continue;
            }
            self.paragraph(block)?;
            let Some(section) = sections.get(current).copied() else { continue };
            if self.document.path(block, &["w:pPr", "w:sectPr"]) == Some(section) {
                self.headers(section, true)?;
                current += 1;
                let Some(next) = sections.get(current) else { return Ok(()) };
                self.section_start(current, *next)?;
            }
        }
        if let Some(section) = sections.get(current) {
            self.headers(*section, true)?;
        }
        Ok(())
    }
}

/// `_parse_paragraph_text_for_element_type`
fn text_category(text: &str) -> Result<&'static str> {
    let text = py_strip(text);
    Ok(if text.chars().count() < 2 {
        "UncategorizedText"
    } else if is_us_city_state_zip(text) {
        "Address"
    } else if is_email_address(text) {
        "EmailAddress"
    } else if is_possible_narrative_text(text)? {
        "NarrativeText"
    } else {
        "UncategorizedText"
    })
}

/// `_is_heading_outline_level`
pub(super) fn is_heading_level(value: &str) -> bool {
    py_int(value).is_ok_and(|level| (0..=8).contains(&level))
}

/// `_document_contains_pagebreaks`
fn has_page_breaks(document: &Document) -> bool {
    let Some(body) = document.child(0, "w:body") else { return false };
    document.children(body).any(|block| match document.tag(block) {
        "w:p" => first_page_break(document, block).is_some(),
        "w:tbl" => tagged(document, block, &["w:tr"])
            .into_iter()
            .flat_map(|row| tagged(document, row, &["w:tc"]))
            .flat_map(|cell| tagged(document, cell, &["w:p"]))
            .any(|paragraph| first_page_break(document, paragraph).is_some()),
        _ => false,
    })
}

/// `partition_docx`
pub(super) fn partition_docx(data: &[u8]) -> Result<Vec<Element>> {
    if zip::ZipArchive::new(Cursor::new(data)).is_err() {
        return Err(value_error("not a ZIP archive (so not a DOCX file)"));
    }
    let mut package = Package::open(data, Flavour { drop_missing: false, parsed: PARSED })?;
    let main = package.main_part()?;
    if package.parts[main].content_type != MAIN {
        return Err(value_error(format!(
            "file is not a Word file, content type is '{}'",
            package.parts[main].content_type
        )));
    }
    for part in &mut package.parts {
        if matches!(part.content_type.as_str(), MAIN | HEADER | FOOTER)
            && let Some(document) = &mut part.xml
        {
            unwrap_nested(document, 0);
        }
    }
    let document = package.parts[main].xml.take().ok_or_else(|| key_error("'document'"))?;
    let cells_remaining = env_limit("DOCX_TABLE_MAX_CELLS", 5_000_000)?;
    let relationships = &package.parts[main].relationships;
    let xml = |part: usize, content_type: &str| {
        let part = &package.parts[part];
        part.xml.as_ref().filter(|_| part.content_type == content_type)
    };
    // -- several numbering parts, or one of another type, are as good as none --
    let numbering = package.related_by(relationships, "numbering").ok().flatten();
    let styles = package.related_by(relationships, "styles");
    let mut partitioner = Partitioner {
        has_page_numbers: has_page_breaks(&document),
        literal_numbering: package.parts[main].literal_numbering,
        styles: Styles::new(styles.map(|part| part.map(|part| xml(part, STYLES)))),
        labels: Labels::new(numbering.and_then(|part| xml(part, NUMBERING))),
        package: &package,
        main,
        document,
        cells_remaining,
        page: 1,
        elements: Vec::new(),
    };
    partitioner.run()?;
    Ok(partitioner.elements)
}

#[cfg(test)]
mod tests {
    use super::super::opc::build::{package, relationships};
    use super::*;

    fn word(tag: &str, body: &str) -> String {
        format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<w:{tag} \
             xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\" \
             xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" \
             xmlns:wp=\"http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing\"\
             >{body}</w:{tag}>"
        )
    }

    fn document(body: &str) -> Vec<u8> {
        let style = |id: &str, name: &str, more: &str| {
            format!(
                "<w:style w:type=\"paragraph\" w:styleId=\"{id}\"><w:name w:val=\"{name}\"/>{more}\
                 </w:style>"
            )
        };
        let styles = [
            "<w:style w:type=\"paragraph\" w:default=\"1\" w:styleId=\"Normal\"><w:name \
             w:val=\"Normal\"/></w:style>",
            &style("Heading2", "heading 2", "<w:pPr><w:outlineLvl w:val=\"1\"/></w:pPr>"),
            &style("Clause", "Clause", "<w:basedOn w:val=\"Steps\"/>"),
            &style("Steps", "Steps", "<w:pPr><w:numPr><w:numId w:val=\"2\"/></w:numPr></w:pPr>"),
        ]
        .concat();
        let level = |n: usize, format: &str, text: &str, more: &str| {
            format!(
                "<w:lvl w:ilvl=\"{n}\"><w:start w:val=\"1\"/><w:numFmt w:val=\"{format}\"/>{more}\
                 <w:lvlText w:val=\"{text}\"/></w:lvl>"
            )
        };
        let numbering = [
            "<w:abstractNum w:abstractNumId=\"0\">",
            &level(0, "decimal", "%1.", ""),
            &level(1, "lowerLetter", "%1.%2)", ""),
            "</w:abstractNum><w:abstractNum w:abstractNumId=\"1\">",
            &level(0, "upperRoman", "Article %1", "<w:pStyle w:val=\"Steps\"/>"),
            "</w:abstractNum><w:num w:numId=\"1\"><w:abstractNumId w:val=\"0\"/></w:num>\
             <w:num w:numId=\"2\"><w:abstractNumId w:val=\"1\"/></w:num>\
             <w:num w:numId=\"3\"><w:abstractNumId w:val=\"0\"/><w:lvlOverride w:ilvl=\"0\">\
             <w:startOverride w:val=\"7\"/></w:lvlOverride></w:num>",
        ]
        .concat();
        package(
            "word/document.xml",
            &[
                ("word/document.xml", MAIN, word("document", &format!("<w:body>{body}</w:body>"))),
                (
                    "word/_rels/document.xml.rels",
                    "",
                    relationships(&[
                        ("rId1", "styles", "styles.xml"),
                        ("rId2", "numbering", "/word/numbering.xml"),
                        ("rId3", "header", "header1.xml"),
                        ("rId4", "hyperlink", "https://example.com/a"),
                    ]),
                ),
                ("word/styles.xml", STYLES, word("styles", &styles)),
                ("word/numbering.xml", NUMBERING, word("numbering", &numbering)),
                (
                    "word/header1.xml",
                    HEADER,
                    word(
                        "hdr",
                        "<w:p><w:r><w:t> Head </w:t></w:r></w:p><w:p/><w:p><w:r><w:t>er\
                                 </w:t></w:r></w:p>",
                    ),
                ),
            ],
        )
    }

    fn paragraph(properties: &str, text: &str) -> String {
        format!("<w:p><w:pPr>{properties}</w:pPr><w:r><w:t>{text}</w:t></w:r></w:p>")
    }

    fn summary(elements: &[Element]) -> Vec<(&str, &str)> {
        elements.iter().map(|e| (e.category, e.text.as_str())).collect()
    }

    #[test]
    fn partitions_paragraphs_lists_and_headers() {
        let list = |id: u8, level: u8| {
            format!("<w:numPr><w:ilvl w:val=\"{level}\"/><w:numId w:val=\"{id}\"/></w:numPr>")
        };
        let style = |id: &str| format!("<w:pStyle w:val=\"{id}\"/>");
        let body = [
            paragraph(&style("Heading2"), "Terms"),
            paragraph(&list(1, 0), "one"),
            paragraph(&list(1, 1), "deep"),
            paragraph(&list(1, 1), "deeper"),
            paragraph(&list(1, 0), "two"),
            paragraph(&list(3, 0), "seven"),
            paragraph(&style("Clause"), "clause"),
            paragraph(&style("Steps"), "next"),
            paragraph("", "\u{2022} bullet"),
            paragraph("", "Doylestown, PA 18901"),
            paragraph("", "me@example.com"),
            "<w:p><w:sdt><w:sdtPr><w:showingPlcHdr/></w:sdtPr><w:sdtContent><w:r><w:t>Click here\
             </w:t></w:r></w:sdtContent></w:sdt><w:ins><w:r><w:rPr><w:b/><w:i w:val=\"0\"/></w:rPr>\
             <w:t>bold</w:t></w:r></w:ins><w:r><w:tab/></w:r><w:hyperlink r:id=\"rId4\" \
             w:anchor=\"x\"><w:r><w:t>link</w:t></w:r></w:hyperlink></w:p>"
                .to_owned(),
            "<w:sectPr><w:headerReference w:type=\"default\" r:id=\"rId3\"/><w:headerReference \
             w:type=\"first\" r:id=\"rId3\"/></w:sectPr>"
                .to_owned(),
        ]
        .concat();
        let elements = partition_docx(&document(&body)).unwrap();
        assert_eq!(
            summary(&elements),
            [
                ("Header", "Head\ner"),
                ("Title", "Terms"),
                ("ListItem", "1. one"),
                ("ListItem", "1.a) deep"),
                ("ListItem", "1.b) deeper"),
                ("ListItem", "2. two"),
                ("ListItem", "7. seven"),
                ("ListItem", "Article I clause"),
                ("ListItem", "Article II next"),
                ("ListItem", "bullet"),
                ("Address", "Doylestown, PA 18901"),
                ("EmailAddress", "me@example.com"),
                ("UncategorizedText", "bold\tlink"),
            ]
        );
        assert_eq!(elements[1].metadata["category_depth"], 1);
        assert_eq!(elements[1].metadata["style_name"], "Heading 2");
        assert_eq!(elements[3].metadata["category_depth"], 1);
        let last = &elements[12].metadata;
        assert_eq!(last["emphasized_text_contents"], json!(["bold"]));
        assert_eq!(last["emphasized_text_tags"], json!(["b"]));
        assert_eq!(
            last["links"],
            json!([{"text": "link", "url": "https://example.com/a#x", "start_index": 5}])
        );
        assert!(!last.contains_key("page_number"));
    }

    #[test]
    fn splits_paragraphs_at_rendered_page_breaks() {
        let body = "<w:p><w:pPr><w:numPr><w:numId w:val=\"1\"/></w:numPr></w:pPr><w:r>\
                    <w:t>before</w:t><w:lastRenderedPageBreak/><w:t>after</w:t></w:r>\
                    <w:r><w:t> all</w:t></w:r></w:p>\
                    <w:p><w:r><w:lastRenderedPageBreak/><w:t>start</w:t></w:r></w:p>\
                    <w:p><w:r><w:t>x1</w:t></w:r><w:hyperlink r:id=\"rId4\"><w:r>\
                    <w:lastRenderedPageBreak/><w:t>in</w:t></w:r></w:hyperlink>\
                    <w:r><w:t>x2</w:t></w:r></w:p>";
        let elements = partition_docx(&document(body)).unwrap();
        assert_eq!(
            summary(&elements),
            [
                ("ListItem", "1. before"),
                ("PageBreak", ""),
                ("ListItem", "after all"),
                ("PageBreak", ""),
                ("UncategorizedText", "start"),
                ("UncategorizedText", "x1in"),
                ("PageBreak", ""),
                ("UncategorizedText", "x2"),
            ]
        );
        let pages: Vec<_> = elements.iter().map(|e| e.metadata.get("page_number")).collect();
        let page = |n: i64| Some(Value::from(n));
        let pages: Vec<Option<Value>> = pages.into_iter().map(Option::<&Value>::cloned).collect();
        assert_eq!(pages, [page(1), None, page(2), None, page(3), page(3), None, page(4)]);
    }

    #[test]
    fn merges_table_cells() {
        let cell = |properties: &str, text: &str| {
            format!("<w:tc><w:tcPr>{properties}</w:tcPr>{}</w:tc>", paragraph("", text))
        };
        let body = format!(
            "<w:tbl><w:tr>{}{}</w:tr><w:tr>{}{}{}</w:tr><w:tr><w:trPr><w:gridBefore \
             w:val=\"1\"/></w:trPr>{}</w:tr></w:tbl>",
            cell("<w:vMerge w:val=\"restart\"/>", "a &amp; b"),
            cell("<w:gridSpan w:val=\"2\"/>", "wide"),
            cell("<w:vMerge/>", "hidden"),
            cell("", " c "),
            cell("", ""),
            cell("<w:gridSpan w:val=\"2\"/>", "end's"),
        );
        let elements = partition_docx(&document(&body)).unwrap();
        assert_eq!(summary(&elements), [("Table", "a & b wide c end's")]);
        assert_eq!(
            elements[0].metadata["text_as_html"],
            "<table><tr><td rowspan=\"2\">a &amp; b</td><td colspan=\"2\">wide</td></tr>\
             <tr><td>c</td><td/></tr><tr><td/><td colspan=\"2\">end&#x27;s</td></tr></table>"
        );
        let bad =
            document("<w:p><w:hyperlink r:id=\"none\"><w:r><w:t>x</w:t></w:r></w:hyperlink></w:p>");
        assert!(partition_docx(&bad).unwrap_err().to_string().contains("KeyError"));
        assert!(partition_docx(b"PK no").is_err());
    }
}
