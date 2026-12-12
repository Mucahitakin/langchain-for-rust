//! A strict XML parser with the results of lxml (libxml2) for
//! `resolve_entities=False`: a document that is not well-formed fails, and a
//! reference to a declared entity stays in the tree as a node of its own,
//! where the text before it ends.

use std::collections::HashMap;
use std::rc::Rc;

use encoding_rs::{Encoding, UTF_16BE, UTF_16LE};
use langchain_core::{Error, Result};

use super::encoding::{decode_replace, utf_8};

/// The prefixes of the Office Open XML namespaces, which tags and attributes
/// in them get whatever prefix the document uses.
const PREFIXES: &[(&str, &str)] = &[
    ("http://schemas.openxmlformats.org/wordprocessingml/2006/main", "w"),
    ("http://schemas.openxmlformats.org/drawingml/2006/main", "a"),
    ("http://schemas.openxmlformats.org/presentationml/2006/main", "p"),
    ("http://schemas.openxmlformats.org/officeDocument/2006/relationships", "r"),
    ("http://schemas.openxmlformats.org/package/2006/relationships", "rel"),
    ("http://schemas.openxmlformats.org/package/2006/content-types", "ct"),
    ("http://schemas.openxmlformats.org/drawingml/2006/picture", "pic"),
    ("http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing", "wp"),
    ("http://schemas.openxmlformats.org/markup-compatibility/2006", "mc"),
    ("http://schemas.openxmlformats.org/drawingml/2006/chart", "c"),
    ("http://www.w3.org/XML/1998/namespace", "xml"),
];

/// A child of an element.
#[derive(Debug)]
pub(super) enum Child {
    Element(usize),
    Text(String),
    /// A comment or a processing instruction.
    Other,
    /// A reference to an entity.
    Entity,
}

/// An element. The tag is `{namespace}name`, or `prefix:name` for a
/// namespace of [`PREFIXES`].
#[derive(Debug)]
pub(super) struct Element {
    pub tag: String,
    pub attributes: Vec<(String, String)>,
    pub children: Vec<Child>,
    pub parent: Option<usize>,
}

/// The elements of a document, the root first.
#[derive(Debug)]
pub(super) struct Document(pub Vec<Element>);

impl Document {
    pub(super) fn tag(&self, id: usize) -> &str {
        &self.0[id].tag
    }

    pub(super) fn attribute(&self, id: usize, name: &str) -> Option<&str> {
        self.0[id].attributes.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }

    /// The child elements.
    pub(super) fn children(&self, id: usize) -> impl Iterator<Item = usize> {
        self.0[id].children.iter().filter_map(|child| match child {
            Child::Element(id) => Some(*id),
            _ => None,
        })
    }

    /// The first child with a tag.
    pub(super) fn child(&self, id: usize, tag: &str) -> Option<usize> {
        self.children(id).find(|child| self.tag(*child) == tag)
    }

    /// The child at the end of a path of tags.
    pub(super) fn path(&self, id: usize, path: &[&str]) -> Option<usize> {
        path.iter().try_fold(id, |id, tag| self.child(id, tag))
    }

    /// `element.text`
    pub(super) fn text(&self, id: usize) -> String {
        self.text_from(id, 0)
    }

    /// The text from a child of an element up to the next node that is not
    /// text.
    pub(super) fn text_from(&self, id: usize, at: usize) -> String {
        self.0[id].children[at..]
            .iter()
            .map_while(|child| match child {
                Child::Text(text) => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    /// The descendants of an element in document order, without itself.
    pub(super) fn descendants(&self, id: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut stack: Vec<usize> = self.children(id).collect();
        stack.reverse();
        while let Some(id) = stack.pop() {
            out.push(id);
            let at = stack.len();
            stack.extend(self.children(id));
            stack[at..].reverse();
        }
        out
    }
}

fn is_name_start(c: char) -> bool {
    matches!(c, ':' | '_' | 'A'..='Z' | 'a'..='z' | '\u{c0}'..='\u{d6}' | '\u{d8}'..='\u{f6}'
        | '\u{f8}'..='\u{2ff}' | '\u{370}'..='\u{37d}' | '\u{37f}'..='\u{1fff}'
        | '\u{200c}'..='\u{200d}' | '\u{2070}'..='\u{218f}' | '\u{2c00}'..='\u{2fef}'
        | '\u{3001}'..='\u{d7ff}' | '\u{f900}'..='\u{fdcf}' | '\u{fdf0}'..='\u{fffd}'
        | '\u{10000}'..='\u{effff}')
}

fn is_name(c: char) -> bool {
    is_name_start(c)
        || matches!(c, '-' | '.' | '0'..='9' | '\u{b7}' | '\u{300}'..='\u{36f}'
            | '\u{203f}'..='\u{2040}')
}

fn is_char(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r' | ' '..='\u{d7ff}' | '\u{e000}'..='\u{fffd}' | '\u{10000}'..)
}

fn is_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r')
}

/// The text of the document, by its byte order mark or declared encoding.
fn decode(data: &[u8]) -> Result<String> {
    let not_utf_8 =
        |_| Error::Parse("XMLSyntaxError: Input is not proper UTF-8, indicate encoding !".into());
    let wide = |encoding: &'static Encoding, data: &[u8]| {
        encoding
            .decode_without_bom_handling_and_without_replacement(data)
            .map(Into::into)
            .ok_or_else(|| Error::Parse("XMLSyntaxError: input conversion failed".into()))
    };
    if let Some(data) = data.strip_prefix(b"\xef\xbb\xbf") {
        return utf_8(data).map(str::to_owned).map_err(not_utf_8);
    }
    match data {
        [0xff, 0xfe, rest @ ..] => return wide(UTF_16LE, rest),
        [0xfe, 0xff, rest @ ..] => return wide(UTF_16BE, rest),
        [b'<', 0, b'?', 0, ..] => return wide(UTF_16LE, data),
        [0, b'<', 0, b'?', ..] => return wide(UTF_16BE, data),
        _ => {}
    }
    // -- the name in the declaration, which the parser checks later --
    let start = &data[..data.len().min(1024)];
    let declaration: String = start.iter().map(|b| char::from(*b)).collect();
    let declared = declaration
        .strip_prefix("<?xml")
        .and_then(|rest| rest.split("?>").next())
        .and_then(|rest| rest.split_once("encoding"))
        .and_then(|(_, rest)| rest.trim_start_matches(is_space).strip_prefix('='))
        .map(|rest| rest.trim_start_matches(is_space))
        .and_then(|rest| rest.strip_prefix(['"', '\'']))
        .and_then(|rest| rest.split(['"', '\'']).next());
    let Some(name) = declared.filter(|name| !name.eq_ignore_ascii_case("utf-8")) else {
        return utf_8(data).map(str::to_owned).map_err(not_utf_8);
    };
    let lower = name.to_ascii_lowercase();
    if lower.starts_with("utf-16") {
        return Err(Error::Parse(
            "XMLSyntaxError: Document labelled UTF-16 but has UTF-8 content".into(),
        ));
    }
    let known = Encoding::for_label(lower.as_bytes()).is_some();
    known
        .then(|| decode_replace(data, &lower))
        .flatten()
        .ok_or_else(|| Error::Parse(format!("XMLSyntaxError: Unsupported encoding {name}")))
}

/// What the document type declares about entities.
#[derive(Debug, Default)]
struct Entities {
    names: Vec<String>,
    /// Whether declarations may be missing: there is an external subset or
    /// a reference to a parameter entity.
    incomplete: bool,
    standalone: bool,
}

/// The namespaces of the prefixes in scope.
type Namespaces<'a> = Rc<HashMap<&'a str, String>>;

struct Parser<'a> {
    text: &'a str,
    at: usize,
    entities: Entities,
    elements: Vec<Element>,
    /// The open elements: their index, name and namespaces.
    open: Vec<(usize, &'a str, Namespaces<'a>)>,
}

impl<'a> Parser<'a> {
    fn rest(&self) -> &'a str {
        &self.text[self.at..]
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn eat(&mut self, token: &str) -> bool {
        let found = self.rest().starts_with(token);
        if found {
            self.at += token.len();
        }
        found
    }

    /// Whether there was white space to skip.
    fn skip_space(&mut self) -> bool {
        let rest = self.rest();
        let length = rest.len() - rest.trim_start_matches(is_space).len();
        self.at += length;
        length > 0
    }

    fn error<T>(&self, message: impl std::fmt::Display) -> Result<T> {
        let before = &self.text[..self.at.min(self.text.len())];
        let line = before.matches('\n').count() + 1;
        let column = before.rsplit('\n').next().unwrap_or_default().chars().count() + 1;
        Err(Error::Parse(format!("XMLSyntaxError: {message}, line {line}, column {column}")))
    }

    /// The text up to `end`, which is skipped.
    fn until(&mut self, end: &str, message: &str) -> Result<&'a str> {
        let rest = self.rest();
        let Some(length) = rest.find(end) else {
            self.at = self.text.len();
            return self.error(message);
        };
        self.at += length + end.len();
        Ok(&rest[..length])
    }

    fn name(&mut self) -> Option<&'a str> {
        let rest = self.rest();
        let first = rest.chars().next().filter(|c| is_name_start(*c))?;
        let length = rest[first.len_utf8()..].find(|c| !is_name(c));
        let name = &rest[..length.map_or(rest.len(), |l| l + first.len_utf8())];
        self.at += name.len();
        Some(name)
    }

    fn quoted(&mut self) -> Option<&'a str> {
        let quote = self.peek().filter(|c| matches!(c, '"' | '\''))?;
        let rest = &self.rest()[1..];
        let length = rest.find(quote)?;
        self.at += length + 2;
        Some(&rest[..length])
    }

    /// `<?xml ... ?>` at the start.
    fn declaration(&mut self) -> Result<()> {
        if !self.rest().starts_with("<?xml") || !self.text[5..].starts_with(is_space) {
            return Ok(());
        }
        self.at = 5;
        let value = |parser: &mut Self, name: &str| {
            let start = parser.at;
            let space = parser.skip_space();
            if space && parser.eat(name) {
                parser.skip_space();
                if parser.eat("=") {
                    parser.skip_space();
                    if let Some(value) = parser.quoted() {
                        return Some(value);
                    }
                }
            }
            parser.at = start;
            None
        };
        match value(self, "version") {
            None => return self.error("Malformed declaration expecting version"),
            Some(version) if !version.starts_with("1.") => {
                return self.error(format!("Unsupported version '{version}'"));
            }
            Some(_) => {}
        }
        value(self, "encoding");
        match value(self, "standalone") {
            Some("yes") => self.entities.standalone = true,
            Some("no") | None => {}
            Some(_) => return self.error("standalone accepts only 'yes' or 'no'"),
        }
        self.skip_space();
        if !self.eat("?>") {
            return self.error("parsing XML declaration: '?>' expected");
        }
        Ok(())
    }

    /// A comment or a processing instruction, if there is one.
    fn other(&mut self) -> Result<bool> {
        if self.eat("<!--") {
            let comment = self.until("--", "Comment not terminated")?;
            self.check_chars(comment)?;
            if !self.eat(">") {
                return self.error(format!("Double hyphen within comment: <!--{comment}"));
            }
            return Ok(true);
        }
        if !self.eat("<?") {
            return Ok(false);
        }
        let Some(name) = self.name() else {
            return self.error("xmlParsePI : no target name");
        };
        if name == "xml" {
            return self.error("XML declaration allowed only at the start of the document");
        }
        if name.eq_ignore_ascii_case("xml") {
            return self.error("Invalid PI name");
        }
        if !self.rest().starts_with("?>") && !self.skip_space() {
            return self.error(format!("ParsePI: PI {name} space expected"));
        }
        let data = self.until("?>", &format!("ParsePI: PI {name} never end ..."))?;
        self.check_chars(data)?;
        Ok(true)
    }

    fn check_chars(&self, text: &str) -> Result<()> {
        match text.chars().find(|c| !is_char(*c)) {
            Some(c) => self.error(format!("PCDATA invalid Char value {}", u32::from(c))),
            None => Ok(()),
        }
    }

    /// White space, comments and instructions outside the root.
    fn misc(&mut self) -> Result<()> {
        loop {
            self.skip_space();
            if !self.other()? {
                return Ok(());
            }
        }
    }

    fn doctype(&mut self) -> Result<()> {
        if !self.eat("<!DOCTYPE") {
            return Ok(());
        }
        self.skip_space();
        if self.name().is_none() {
            return self.error("xmlParseDocTypeDecl : no DOCTYPE name !");
        }
        self.skip_space();
        let public = self.eat("PUBLIC");
        if public || self.eat("SYSTEM") {
            for _ in 0..if public { 2 } else { 1 } {
                if !self.skip_space() || self.quoted().is_none() {
                    return self.error("SystemLiteral \" or ' expected");
                }
            }
            self.entities.incomplete = true;
            self.skip_space();
        }
        if self.eat("[") {
            self.internal_subset()?;
            self.skip_space();
        }
        if !self.eat(">") {
            return self.error("DOCTYPE improperly terminated");
        }
        Ok(())
    }

    fn internal_subset(&mut self) -> Result<()> {
        loop {
            self.skip_space();
            if self.eat("]") {
                return Ok(());
            }
            if self.eat("%") {
                if self.name().is_none() || !self.eat(";") {
                    return self.error("PEReference: no name");
                }
                self.entities.incomplete = true;
                continue;
            }
            if self.other()? {
                continue;
            }
            let kinds = ["<!ENTITY", "<!ELEMENT", "<!ATTLIST", "<!NOTATION"];
            let Some(kind) = kinds.into_iter().find(|k| self.eat(k)) else {
                return self.error(
                    "internal error: xmlParseInternalSubset: error detected in Markup declaration",
                );
            };
            if !self.skip_space() {
                return self.error(format!("Space required after '{kind}'"));
            }
            if kind == "<!ENTITY" && !self.rest().starts_with('%') {
                match self.name() {
                    Some(name) => self.entities.names.push(name.to_owned()),
                    None => return self.error("xmlParseEntityDecl: no name"),
                }
            }
            // -- the rest of the declaration, with quoted strings --
            loop {
                match self.peek() {
                    Some('>') => {
                        self.at += 1;
                        break;
                    }
                    Some('"' | '\'') => {
                        if self.quoted().is_none() {
                            return self.error("EntityValue: \" or ' expected");
                        }
                    }
                    Some(c) if c != '<' => self.at += c.len_utf8(),
                    _ => return self.error(format!("declaration {kind} not terminated")),
                }
            }
        }
    }

    /// The character or entity reference at `&`: its text, or `None` for an
    /// entity of the document type.
    fn reference(&mut self) -> Result<Option<char>> {
        if self.eat("&#") {
            let (radix, message) = if self.eat("x") {
                (16, "invalid hexadecimal value")
            } else {
                (10, "invalid decimal value")
            };
            let digits = self.rest().split(|c: char| !c.is_digit(radix)).next().unwrap_or_default();
            self.at += digits.len();
            if digits.is_empty() || !self.eat(";") {
                return self.error(format!("xmlParseCharRef: {message}"));
            }
            let code = u32::from_str_radix(digits, radix).unwrap_or(u32::MAX);
            return match char::from_u32(code).filter(|c| is_char(*c)) {
                Some(c) => Ok(Some(c)),
                None => self.error(format!("xmlParseCharRef: invalid xmlChar value {code}")),
            };
        }
        self.at += 1;
        let Some(name) = self.name() else {
            return self.error("xmlParseEntityRef: no name");
        };
        if !self.eat(";") {
            return self.error("EntityRef: expecting ';'");
        }
        Ok(Some(match name {
            "lt" => '<',
            "gt" => '>',
            "amp" => '&',
            "quot" => '"',
            "apos" => '\'',
            _ => {
                let known = self.entities.names.iter().any(|n| n == name)
                    || (self.entities.incomplete && !self.entities.standalone);
                return if known {
                    Ok(None)
                } else {
                    Err(Error::Parse("XMLSyntaxError: no element found (line 0)".into()))
                };
            }
        }))
    }

    fn attribute_value(&mut self) -> Result<String> {
        let Some(quote) = self.peek().filter(|c| matches!(c, '"' | '\'')) else {
            return self.error("AttValue: \" or ' expected");
        };
        self.at += 1;
        let mut value = String::new();
        loop {
            match self.peek() {
                Some(c) if c == quote => {
                    self.at += 1;
                    return Ok(value);
                }
                Some('<') => {
                    return self.error("Unescaped '<' not allowed in attributes values");
                }
                Some('&') => value.extend(self.reference()?),
                Some(c) if is_char(c) => {
                    value.push(if is_space(c) { ' ' } else { c });
                    self.at += c.len_utf8();
                }
                Some(_) => return self.error("invalid character in attribute value"),
                None => return self.error("AttValue: ' expected"),
            }
        }
    }

    /// The name with the prefix of its namespace.
    fn qualify(
        &self,
        name: &str,
        namespaces: &HashMap<&str, String>,
        of: Option<&str>,
    ) -> Result<String> {
        let (prefix, local) = match name.split_once(':') {
            Some((prefix, local))
                if prefix.is_empty() || local.is_empty() || local.contains(':') =>
            {
                return self.error(format!("Failed to parse QName '{name}'"));
            }
            Some(parts) => parts,
            None => ("", name),
        };
        if prefix.is_empty() && of.is_some() {
            return Ok(local.to_owned());
        }
        let uri = match prefix {
            "xml" => PREFIXES.iter().find(|(_, p)| *p == "xml").map(|(uri, _)| *uri),
            _ => namespaces.get(prefix).map(String::as_str).filter(|uri| !uri.is_empty()),
        };
        match uri {
            Some(uri) => Ok(match PREFIXES.iter().find(|(known, _)| *known == uri) {
                Some((_, prefix)) => format!("{prefix}:{local}"),
                None => format!("{{{uri}}}{local}"),
            }),
            None if prefix.is_empty() => Ok(local.to_owned()),
            None => match of {
                Some(tag) => self.error(format!(
                    "Namespace prefix {prefix} for {local} on {tag} is not defined"
                )),
                None => self.error(format!("Namespace prefix {prefix} on {local} is not defined")),
            },
        }
    }

    /// A start tag, at `<`.
    fn start_tag(&mut self) -> Result<()> {
        self.at += 1;
        let Some(name) = self.name() else {
            return self.error("StartTag: invalid element name");
        };
        let mut raw: Vec<(&str, String)> = Vec::new();
        let empty = loop {
            let space = self.skip_space();
            if self.eat("/>") {
                break true;
            }
            if self.eat(">") {
                break false;
            }
            if !space {
                return if self.rest().is_empty() {
                    self.error(format!("Couldn't find end of Start Tag {name}"))
                } else {
                    self.error("attributes construct error")
                };
            }
            let Some(attribute) = self.name() else {
                return self.error("error parsing attribute name");
            };
            self.skip_space();
            if !self.eat("=") {
                return self
                    .error(format!("Specification mandates value for attribute {attribute}"));
            }
            self.skip_space();
            let value = self.attribute_value()?;
            if raw.iter().any(|(n, _)| *n == attribute) {
                return self.error(format!("Attribute {attribute} redefined"));
            }
            raw.push((attribute, value));
        };
        let mut namespaces = self.open.last().map(|o| o.2.clone()).unwrap_or_default();
        for (attribute, value) in &raw {
            if *attribute == "xmlns" {
                Rc::make_mut(&mut namespaces).insert("", value.clone());
            } else if let Some(prefix) = attribute.strip_prefix("xmlns:") {
                if value.is_empty() {
                    return self
                        .error(format!("xmlns:{prefix}: Empty XML namespace is not allowed"));
                }
                Rc::make_mut(&mut namespaces).insert(prefix, value.clone());
            }
        }
        let tag = self.qualify(name, &namespaces, None)?;
        let mut attributes: Vec<(String, String)> = Vec::new();
        for (attribute, value) in raw {
            if attribute == "xmlns" || attribute.starts_with("xmlns:") {
                continue;
            }
            let qualified = self.qualify(attribute, &namespaces, Some(name))?;
            if attributes.iter().any(|(n, _)| *n == qualified) {
                return self.error(format!("Namespaced Attribute {attribute} redefined"));
            }
            attributes.push((qualified, value));
        }
        let id = self.elements.len();
        let parent = self.open.last().map(|o| o.0);
        self.elements.push(Element { tag, attributes, children: Vec::new(), parent });
        if let Some(parent) = parent {
            self.elements[parent].children.push(Child::Element(id));
        }
        if !empty {
            self.open.push((id, name, namespaces));
        }
        Ok(())
    }

    fn end_tag(&mut self) -> Result<()> {
        self.at += 2;
        let name = self.name().unwrap_or_default();
        self.skip_space();
        let Some((_, open, _)) = self.open.pop() else { return Ok(()) };
        if name != open {
            return self.error(format!("Opening and ending tag mismatch: {open} and {name}"));
        }
        if !self.eat(">") {
            return self.error("expected '>'");
        }
        Ok(())
    }

    fn push(&mut self, child: Child) {
        if let Some((id, ..)) = self.open.last() {
            let children = &mut self.elements[*id].children;
            match (children.last_mut(), child) {
                (Some(Child::Text(text)), Child::Text(more)) => text.push_str(&more),
                (_, Child::Text(text)) if text.is_empty() => {}
                (_, child) => children.push(child),
            }
        }
    }

    /// The content of the root, from its start tag to its end tag.
    fn content(&mut self) -> Result<()> {
        self.start_tag()?;
        while !self.open.is_empty() {
            let rest = self.rest();
            if rest.is_empty() {
                return self.error("Extra content at the end of the document");
            }
            if rest.starts_with("</") {
                self.end_tag()?;
            } else if self.eat("<![CDATA[") {
                let text = self.until("]]>", "CData section not finished")?;
                self.check_chars(text)?;
                self.push(Child::Text(text.to_owned()));
            } else if rest.starts_with("<!--") || rest.starts_with("<?") {
                self.other()?;
                self.push(Child::Other);
            } else if rest.starts_with("<!") {
                return self.error("internal error: detected an error in element content\n");
            } else if rest.starts_with('<') {
                self.start_tag()?;
            } else if rest.starts_with('&') {
                let child = match self.reference()? {
                    Some(c) => Child::Text(c.into()),
                    None => Child::Entity,
                };
                self.push(child);
            } else {
                let text = &rest[..rest.find(['<', '&']).unwrap_or(rest.len())];
                if let Some(at) = text.find("]]>") {
                    self.at += at;
                    return self.error("Sequence ']]>' not allowed in content");
                }
                self.check_chars(text)?;
                self.at += text.len();
                self.push(Child::Text(text.to_owned()));
            }
        }
        Ok(())
    }
}

/// `etree.parse` of a document.
pub(super) fn parse(data: &[u8]) -> Result<Document> {
    let text = decode(data)?.replace("\r\n", "\n").replace('\r', "\n");
    let mut parser = Parser {
        text: &text,
        at: 0,
        entities: Entities::default(),
        elements: Vec::new(),
        open: Vec::new(),
    };
    parser.declaration()?;
    parser.misc()?;
    parser.doctype()?;
    parser.misc()?;
    match parser.peek() {
        None => return Err(Error::Parse("XMLSyntaxError: no element found (line 0)".into())),
        Some('<') => parser.content()?,
        Some(_) => return parser.error("Extra content at the end of the document"),
    }
    parser.misc()?;
    if !parser.rest().is_empty() {
        return parser.error("Extra content at the end of the document");
    }
    Ok(Document(parser.elements))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// The text of the root and the error messages are the ones of lxml
    /// 6.2.1 for `iterparse(..., resolve_entities=False)`.
    #[test]
    fn as_lxml() {
        let root = |xml: &[u8]| parse(xml).map(|d| d.text(0));
        for (xml, text) in [
            (&b"<!DOCTYPE a [<!ENTITY e 'v'>]><a>1&e;2</a>"[..], "1"),
            (b"<a>&#x41;&#66;&lt;</a>", "AB<"),
            (b"<a><![CDATA[x]]>y<![CDATA[z]]></a>", "xyz"),
            (b"<a>\r\nb\rc</a>", "\nb\nc"),
            (b"<a>1&#xD;2</a>", "1\r2"),
            (b"\xff\xfe<\0a\0>\0\xe9\0<\0/\0a\0>\0", "\u{e9}"),
            (b"<?xml version='1.0' encoding='cp1252'?><a>\xe9\x85</a>", "\u{e9}\u{2026}"),
            (b"<?xml version='1.1'?><!-- c --><a/><!-- d -->\n<?p?>", ""),
            (b"<a xml:b='1' xmlns=''/>", ""),
        ] {
            assert_eq!(root(xml).unwrap(), text);
        }
        for (xml, message) in [
            (" <?xml version='1.0'?><a/>", "XML declaration allowed only at the start"),
            ("<a><b></a></b>", "Opening and ending tag mismatch: b"),
            ("<a b='1' b='2'/>", "Attribute b redefined, line 1, column 15"),
            ("<a b='<'/>", "Unescaped '<' not allowed in attributes values, line 1, column 7"),
            ("<a>]]></a>", "Sequence ']]>' not allowed in content, line 1, column 4"),
            ("<a><!-- x -- y --></a>", "Double hyphen within comment: <!-- x "),
            ("<a>&nbsp;</a>", "no element found (line 0)"),
            ("<a b='&x;'/>", "no element found (line 0)"),
            ("<!DOCTYPE a SYSTEM 'x'><a>&#0;</a>", "xmlParseCharRef: invalid xmlChar value 0"),
            ("<a/>x", "Extra content at the end of the document, line 1, column 5"),
            ("<a>\u{1}</a>", "PCDATA invalid Char value 1"),
            ("<p:a/>", "Namespace prefix p on a is not defined"),
            ("<a p:b='1'/>", "Namespace prefix p for b on a is not defined"),
            ("<a>& b</a>", "xmlParseEntityRef: no name, line 1, column 5"),
            ("<a b/>", "Specification mandates value for attribute b, line 1, column 5"),
            ("<a b='1'c='2'/>", "attributes construct error, line 1, column 9"),
            ("<?xml version='2.0'?><a/>", "Unsupported version '2.0'"),
            ("<?xml encoding='utf-8'?><a/>", "Malformed declaration expecting version"),
            ("<?xml version='1.0' encoding='nope'?><a/>", "Unsupported encoding nope"),
            ("<a><?XML x?></a>", "Invalid PI name"),
            ("<a", "Couldn't find end of Start Tag a"),
            ("<a>", "Extra content at the end of the document, line 1, column 4"),
            ("<a:b:c/>", "Failed to parse QName"),
            ("<!DOCTYPE a><!DOCTYPE a><a/>", "StartTag: invalid element name, line 1, column 14"),
        ] {
            let error = root(xml.as_bytes()).unwrap_err().to_string();
            assert!(error.contains(message), "{xml}: {error}");
        }
    }
}
