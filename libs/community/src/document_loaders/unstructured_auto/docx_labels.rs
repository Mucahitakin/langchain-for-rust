//! The paragraph styles of a Word document and the labels of its numbered
//! lists (`_ListLabels` of `partition_docx`).

use std::collections::{HashMap, HashSet};

use langchain_core::{Error, Result};

use super::super::unstructured_elements::{py_int, py_strip};
use super::docx::is_heading_level;
use super::dom::Document;
use super::opc::{attribute_error, key_error, missing_attribute, value_error};

/// The `Normal` style of the template python-docx uses for a document
/// without styles.
const TEMPLATE: usize = usize::MAX;
const MAX_LEVEL: i64 = 8;
const MAX_NUMBER: i64 = 32767;

const ROMAN_NUMERALS: [(&str, i64); 13] = [
    ("M", 1000),
    ("CM", 900),
    ("D", 500),
    ("CD", 400),
    ("C", 100),
    ("XC", 90),
    ("L", 50),
    ("XL", 40),
    ("X", 10),
    ("IX", 9),
    ("V", 5),
    ("IV", 4),
    ("I", 1),
];

/// `float(str)`
pub(super) fn py_float(value: &str) -> Result<f64> {
    let text = py_strip(value);
    let bytes = text.as_bytes();
    // -- an underscore stands between two digits --
    let grouped = bytes.iter().enumerate().all(|(i, b)| {
        *b != b'_'
            || (i > 0
                && bytes[i - 1].is_ascii_digit()
                && bytes.get(i + 1).is_some_and(u8::is_ascii_digit))
    });
    text.replace('_', "")
        .parse()
        .ok()
        .filter(|_| grouped)
        .ok_or_else(|| value_error(format!("could not convert string to float: '{value}'")))
}

/// `paragraph._p.style`
pub(super) fn style_reference(document: &Document, paragraph: usize) -> Result<Option<&str>> {
    let Some(style) = document.path(paragraph, &["w:pPr", "w:pStyle"]) else { return Ok(None) };
    let value = document.attribute(style, "w:val");
    value.map(Some).ok_or_else(|| missing_attribute("w:val", "w:pStyle"))
}

/// The `w:val` of a child.
fn child_value<'a>(document: &'a Document, id: usize, tag: &str) -> Option<&'a str> {
    document.attribute(document.child(id, tag)?, "w:val")
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Paragraph,
    Character,
    Table,
    Numbering,
}

/// `document.part.styles`
pub(super) struct Styles<'a> {
    /// The styles, `None` for those of the template.
    document: Result<Option<&'a Document>>,
    cache: HashMap<Option<String>, Option<usize>>,
}

impl<'a> Styles<'a> {
    /// Of the styles part: an error when there are several, `None` without
    /// one, and `Some(None)` when it is none python-docx takes for one.
    pub(super) fn new(part: Result<Option<Option<&'a Document>>>) -> Self {
        let document = match part {
            Ok(None) => Ok(None),
            Ok(Some(Some(document))) => Ok(Some(document)),
            Ok(Some(None)) => Err(attribute_error("'Part' object has no attribute 'styles'")),
            Err(error) => Err(error),
        };
        Self { document, cache: HashMap::new() }
    }

    fn document(&self) -> Result<Option<&'a Document>> {
        match &self.document {
            Ok(document) => Ok(*document),
            Err(error) => Err(Error::InvalidInput(error.to_string())),
        }
    }

    fn kind(document: &Document, style: usize) -> Result<Option<Kind>> {
        Ok(match document.attribute(style, "w:type") {
            None => None,
            Some("paragraph") => Some(Kind::Paragraph),
            Some("character") => Some(Kind::Character),
            Some("table") => Some(Kind::Table),
            Some("numbering") => Some(Kind::Numbering),
            Some(other) => {
                return Err(value_error(format!("WD_STYLE_TYPE has no XML mapping for '{other}'")));
            }
        })
    }

    /// `CT_Styles.get_by_id`
    fn by_id(document: &Document, id: &str) -> Result<Option<usize>> {
        if id.contains('"') {
            return Err(Error::InvalidInput("XPathEvalError: Invalid predicate".into()));
        }
        Ok(document.children(0).find(|style| {
            document.tag(*style) == "w:style" && document.attribute(*style, "w:styleId") == Some(id)
        }))
    }

    /// `paragraph.style`: the style with the id, or else the default one.
    pub(super) fn of_paragraph(&mut self, reference: Option<&str>) -> Result<Option<usize>> {
        let Some(document) = self.document()? else { return Ok(Some(TEMPLATE)) };
        let key = reference.map(str::to_owned);
        if let Some(style) = self.cache.get(&key) {
            return Ok(*style);
        }
        let mut style = match reference.filter(|id| !id.is_empty()) {
            Some(id) => Self::by_id(document, id)?,
            None => None,
        };
        if let Some(id) = style
            && Self::kind(document, id)? != Some(Kind::Paragraph)
        {
            style = None;
        }
        if style.is_none() {
            for id in document.children(0).filter(|id| document.tag(*id) == "w:style") {
                if Self::kind(document, id)? != Some(Kind::Paragraph) {
                    continue;
                }
                match document.attribute(id, "w:default") {
                    Some("1" | "true" | "on") => style = Some(id),
                    None | Some("0" | "false" | "off") => {}
                    Some(other) => {
                        return Err(Error::InvalidInput(format!(
                            "InvalidXmlError: value must be one of '1', '0', 'true', 'false', \
                             'on', or 'off', got '{other}'"
                        )));
                    }
                }
            }
        }
        self.cache.insert(key, style);
        Ok(style)
    }

    /// `style.name`
    pub(super) fn name(&self, style: usize) -> Result<Option<String>> {
        let document = match self.document()? {
            Some(document) if style != TEMPLATE => document,
            _ => return Ok(Some("Normal".into())),
        };
        let Some(name) = document.child(style, "w:name") else { return Ok(None) };
        let name = document
            .attribute(name, "w:val")
            .ok_or_else(|| missing_attribute("w:val", "w:name"))?;
        Ok(Some(match name {
            "caption" => "Caption".into(),
            "footer" => "Footer".into(),
            "header" => "Header".into(),
            _ => match name.strip_prefix("heading ") {
                Some(level @ ("1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9")) => {
                    format!("Heading {level}")
                }
                _ => name.to_owned(),
            },
        }))
    }

    /// The style and those it is based on, each once, as long as `visit`
    /// returns `None`.
    fn walk<T>(
        &self,
        style: usize,
        mut visit: impl FnMut(&'a Document, usize) -> Result<Option<T>>,
    ) -> Result<Option<T>> {
        let Some(document) = self.document()?.filter(|_| style != TEMPLATE) else {
            return Ok(None);
        };
        let mut seen = HashSet::new();
        let mut next = Some(style);
        while let Some(style) = next {
            if !seen.insert(document.attribute(style, "w:styleId")) {
                break;
            }
            if let Some(found) = visit(document, style)? {
                return Ok(Some(found));
            }
            // -- a numbering style has no `base_style` --
            let base = document
                .child(style, "w:basedOn")
                .filter(|_| !matches!(Self::kind(document, style), Ok(Some(Kind::Numbering))));
            next = match base {
                None => None,
                Some(base) => {
                    let id = document
                        .attribute(base, "w:val")
                        .ok_or_else(|| missing_attribute("w:val", "w:basedOn"))?;
                    let base = Self::by_id(document, id)?;
                    if let Some(base) = base
                        && Self::kind(document, base)?.is_none()
                    {
                        return Err(key_error("None"));
                    }
                    base
                }
            };
        }
        Ok(None)
    }

    /// `_style_has_outline_level`
    pub(super) fn has_outline_level(&self, style: usize) -> Result<bool> {
        let found = self.walk(style, |document, style| {
            let level = document.path(style, &["w:pPr", "w:outlineLvl"]);
            Ok(level.and_then(|level| document.attribute(level, "w:val")).map(is_heading_level))
        })?;
        Ok(found.unwrap_or(false))
    }
}

/// The number and the level of a `w:numPr`.
type Numbering = (Option<String>, Option<i64>);

fn numbering(document: &Document, id: usize) -> Result<Numbering> {
    let Some(properties) = document.path(id, &["w:pPr", "w:numPr"]) else {
        return Ok((None, None));
    };
    let level = match child_value(document, properties, "w:ilvl") {
        None => None,
        Some(level) => {
            let level = py_float(level)?;
            if !level.is_finite() {
                return Err(value_error("cannot convert float to integer"));
            }
            #[allow(clippy::cast_possible_truncation)]
            Some(level as i64)
        }
    };
    Ok((child_value(document, properties, "w:numId").map(str::to_owned), level))
}

/// The number and level of a style, with the id of the style that has it.
type StyleNumbering = (Option<String>, Option<i64>, Option<String>);

/// The counters of the lists of a document.
pub(super) struct Labels<'a> {
    document: Option<&'a Document>,
    numbers: HashMap<&'a str, usize>,
    abstracts: HashMap<&'a str, usize>,
    counters: HashMap<String, [Option<i64>; 9]>,
    restarted: HashSet<(String, i64)>,
    styles: HashMap<Option<String>, StyleNumbering>,
}

impl<'a> Labels<'a> {
    pub(super) fn new(document: Option<&'a Document>) -> Self {
        let mut labels = Self {
            document,
            numbers: HashMap::new(),
            abstracts: HashMap::new(),
            counters: HashMap::new(),
            restarted: HashSet::new(),
            styles: HashMap::new(),
        };
        let Some(document) = document else { return labels };
        for id in document.children(0) {
            let (map, key) = match document.tag(id) {
                "w:num" => (&mut labels.numbers, "w:numId"),
                "w:abstractNum" => (&mut labels.abstracts, "w:abstractNumId"),
                _ => continue,
            };
            if let Some(key) = document.attribute(id, key) {
                map.entry(key).or_insert(id);
            }
        }
        labels
    }

    /// `has_style_numbering`
    pub(super) fn has_style_numbering(
        &mut self,
        document: &Document,
        styles: &mut Styles<'_>,
        paragraph: usize,
    ) -> bool {
        self.style_numbering(document, styles, paragraph)
            .is_ok_and(|(number, _, _)| number.is_some_and(|number| number != "0"))
    }

    /// `_style_num_pr`
    fn style_numbering(
        &mut self,
        document: &Document,
        styles: &mut Styles<'_>,
        paragraph: usize,
    ) -> Result<StyleNumbering> {
        let reference = style_reference(document, paragraph)?;
        let key = reference.map(str::to_owned);
        if let Some(found) = self.styles.get(&key) {
            return Ok(found.clone());
        }
        let mut found: StyleNumbering = (None, None, None);
        if let Some(style) = styles.of_paragraph(reference)? {
            styles.walk(style, |document, style| {
                let (number, level) = numbering(document, style)?;
                if found.0.is_none() && number.is_some() {
                    found.0 = number;
                    found.2 = document.attribute(style, "w:styleId").map(str::to_owned);
                }
                found.1 = found.1.or(level);
                Ok(None::<()>)
            })?;
        }
        self.styles.insert(key, found.clone());
        Ok(found)
    }

    /// `label`: counts the paragraph and gives the label in front of it.
    pub(super) fn label(
        &mut self,
        document: &Document,
        styles: &mut Styles<'_>,
        paragraph: usize,
    ) -> String {
        let Some(list) = self.document else { return String::new() };
        if is_section_break_mark(document, paragraph) {
            return String::new();
        }
        self.render(list, document, styles, paragraph).unwrap_or_else(|error| {
            tracing::warn!("Could not resolve list numbering for a paragraph: {error}");
            String::new()
        })
    }

    /// `_render_label`
    fn render(
        &mut self,
        list: &Document,
        document: &Document,
        styles: &mut Styles<'_>,
        paragraph: usize,
    ) -> Result<String> {
        let (own_number, own_level) = numbering(document, paragraph)?;
        let (style_number, style_level, style) =
            self.style_numbering(document, styles, paragraph)?;
        let style = style.filter(|_| own_number.is_none());
        let level = own_level.or(style_level);
        let none = || Ok(String::new());
        let Some(number) = own_number.or(style_number).filter(|number| number != "0") else {
            return none();
        };
        let Some(num) = self.numbers.get(number.as_str()).copied() else { return none() };
        let Some(abstract_id) = child_value(list, num, "w:abstractNumId") else { return none() };
        let Some(base) = self.abstracts.get(abstract_id).copied() else { return none() };
        let level = match (level, style) {
            (Some(level), _) => level,
            (None, None) => 0,
            (None, Some(style)) => {
                if style.contains('"') {
                    return Err(Error::InvalidInput("XPathEvalError: Invalid predicate".into()));
                }
                let mut levels = list.children(base).filter(|id| list.tag(*id) == "w:lvl");
                let linked = levels.find_map(|id| {
                    (child_value(list, id, "w:pStyle") == Some(style.as_str()))
                        .then(|| list.attribute(id, "w:ilvl"))
                        .flatten()
                });
                linked.map_or(Ok(0), py_int)?
            }
        };
        if !(0..=MAX_LEVEL).contains(&level) {
            return none();
        }
        let definition = Definition { list, num, base };
        let Some(current) = definition.level(level) else { return none() };
        let counters = self.counters.entry(abstract_id.to_owned()).or_insert([None; 9]);
        let at = usize::try_from(level).unwrap_or(0);
        let restarts =
            definition.overrides(level).any(|id| list.child(id, "w:startOverride").is_some());
        if restarts && self.restarted.insert((number, level)) {
            counters[at] = Some(definition.start(current, level)?);
        } else {
            counters[at] = Some(match counters[at] {
                None => definition.start(current, level)?,
                Some(count) => count.saturating_add(1),
            });
        }
        for deeper in level + 1..=MAX_LEVEL {
            let restart =
                definition.level(deeper).and_then(|id| child_value(list, id, "w:lvlRestart"));
            let resets = match restart {
                None => true,
                Some("0") => false,
                Some(restart) => level < py_int(restart)?,
            };
            if resets {
                counters[usize::try_from(deeper).unwrap_or(0)] = None;
            }
        }
        if matches!(child_value(list, current, "w:numFmt"), Some("bullet" | "none")) {
            return none();
        }
        let text = child_value(list, current, "w:lvlText").unwrap_or_default();
        let mut out = String::new();
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            let digit = chars.peek().filter(|_| c == '%').and_then(|c| py_int(&c.to_string()).ok());
            let Some(digit) = digit else {
                out.push(c);
                continue;
            };
            chars.next();
            let shown = digit - 1;
            let Some(referenced) = definition.level(shown).filter(|_| shown <= level) else {
                continue;
            };
            // -- level -1 reads the last counter --
            let count = counters[usize::try_from(shown).unwrap_or(8)];
            let count = match count {
                Some(count) => count,
                None => definition.start(referenced, shown)?,
            };
            let format = child_value(list, referenced, "w:numFmt").filter(|f| !f.is_empty());
            match format_number(count, format.unwrap_or("decimal")) {
                Some(number) => out.push_str(&number),
                None => return none(),
            }
        }
        Ok(py_strip(&out).to_owned())
    }
}

/// A `w:num` with its `w:abstractNum`.
struct Definition<'a> {
    list: &'a Document,
    num: usize,
    base: usize,
}

impl Definition<'_> {
    fn at_level(&self, parent: usize, tag: &str, level: i64) -> impl Iterator<Item = usize> {
        let level = level.to_string();
        self.list.children(parent).filter(move |id| {
            self.list.tag(*id) == tag && self.list.attribute(*id, "w:ilvl") == Some(level.as_str())
        })
    }

    fn overrides(&self, level: i64) -> impl Iterator<Item = usize> {
        self.at_level(self.num, "w:lvlOverride", level)
    }

    /// `_level`
    fn level(&self, level: i64) -> Option<usize> {
        self.overrides(level)
            .find_map(|id| self.list.child(id, "w:lvl"))
            .or_else(|| self.at_level(self.base, "w:lvl", level).next())
    }

    /// `_level_start`
    fn start(&self, definition: usize, level: i64) -> Result<i64> {
        let start = self
            .overrides(level)
            .find_map(|id| child_value(self.list, id, "w:startOverride"))
            .or_else(|| child_value(self.list, definition, "w:start"));
        start.map_or(Ok(1), py_int)
    }
}

/// `_is_section_break_mark`: a paragraph that only ends a section.
fn is_section_break_mark(document: &Document, paragraph: usize) -> bool {
    fn has_content(document: &Document, id: usize) -> bool {
        document.children(id).any(|child| {
            let tag = document.tag(child);
            if matches!(tag, "w:pPr" | "w:rPr" | "w:sdtPr") {
                return false;
            }
            let name = tag.rsplit(['}', ':']).next().unwrap_or(tag);
            let empty = matches!(
                name,
                "r" | "hyperlink"
                    | "sdt"
                    | "sdtContent"
                    | "smartTag"
                    | "ins"
                    | "del"
                    | "t"
                    | "delText"
                    | "bookmarkStart"
                    | "bookmarkEnd"
                    | "proofErr"
                    | "permStart"
                    | "permEnd"
                    | "commentRangeStart"
                    | "commentRangeEnd"
                    | "lastRenderedPageBreak"
            );
            !empty
                || (tag == "w:t" && !document.text(child).is_empty())
                || has_content(document, child)
        })
    }
    document.path(paragraph, &["w:pPr", "w:sectPr"]).is_some() && !has_content(document, paragraph)
}

/// `_format_number`, `None` for a label that is left out.
fn format_number(value: i64, format: &str) -> Option<String> {
    if !(0..=MAX_NUMBER).contains(&value) {
        return None;
    }
    let cased = |text: String, lower: bool| if lower { text.to_lowercase() } else { text };
    Some(match format {
        "decimal" => value.to_string(),
        "decimalZero" => format!("{value:02}"),
        "lowerLetter" | "upperLetter" if value > 0 => {
            let letter = char::from(b'A' + u8::try_from((value - 1) % 26).unwrap_or(0));
            let count = usize::try_from((value - 1) / 26 + 1).unwrap_or(1);
            cased(String::from(letter).repeat(count), format == "lowerLetter")
        }
        "lowerRoman" | "upperRoman" if 0 < value && value < 4000 => {
            let mut rest = value;
            let mut roman = String::new();
            for (numeral, size) in ROMAN_NUMERALS {
                while rest >= size {
                    roman.push_str(numeral);
                    rest -= size;
                }
            }
            cased(roman, format == "lowerRoman")
        }
        "ordinal" => {
            let suffix = match (value % 100, value % 10) {
                (10..=20, _) => "th",
                (_, 1) => "st",
                (_, 2) => "nd",
                (_, 3) => "rd",
                _ => "th",
            };
            format!("{value}{suffix}")
        }
        "decimalEnclosedCircle" => match u32::try_from(value) {
            Ok(n @ 1..=20) => char::from_u32(0x2460 + n - 1).map(String::from)?,
            _ => value.to_string(),
        },
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_list_numbers_as_word() {
        let format = |value, name| format_number(value, name).unwrap_or_default();
        assert_eq!(format(28, "lowerLetter"), "bb");
        assert_eq!(format(1994, "upperRoman"), "MCMXCIV");
        assert_eq!(format(7, "decimalZero"), "07");
        assert_eq!(format(112, "ordinal"), "112th");
        assert_eq!(format(22, "ordinal"), "22nd");
        assert_eq!(format(3, "decimalEnclosedCircle"), "\u{2462}");
        assert_eq!(format_number(0, "lowerLetter"), None);
        assert_eq!(format_number(1, "chicago"), None);
    }

    #[test]
    fn reads_floats_as_python() {
        assert_eq!(py_float(" 1_0.5 ").ok(), Some(10.5));
        assert!(py_float("1__0").is_err() && py_float("").is_err() && py_float("x").is_err());
    }
}
