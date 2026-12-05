//! ZIP containers and their XML parts, shared by the DOCX, PPTX and EPUB loaders.
//!
//! Everything here treats the archive as untrusted: the number of entries, the bytes each entry
//! decompresses to, the bytes decompressed in total and the XML nesting depth are bounded, and
//! paths found inside the archive are only ever resolved against other entries of the same
//! archive, never against the file system.

use std::borrow::Cow;
use std::io::{Cursor, Read};

use quick_xml::events::{BytesEnd, BytesStart, Event};
use quick_xml::{Reader, XmlVersion};
use zip::ZipArchive;

use crate::{Error, Input, Limits, Result};

/// The format name and `source` used in error messages.
#[derive(Debug, Clone)]
pub(crate) struct ErrorContext {
    format: &'static str,
    source: String,
}

impl ErrorContext {
    /// An [`Error::Parse`] for this input.
    pub(crate) fn parse(&self, message: impl Into<String>) -> Error {
        Error::Parse {
            format: self.format,
            source_name: self.source.clone(),
            message: message.into(),
        }
    }

    /// The `source` of the input.
    pub(crate) fn source(&self) -> &str {
        &self.source
    }
}

/// An opened ZIP archive that keeps count of the bytes decompressed from it.
pub(crate) struct Archive<'a> {
    zip: ZipArchive<Cursor<Cow<'a, [u8]>>>,
    limits: Limits,
    decompressed: u64,
    context: ErrorContext,
}

impl<'a> Archive<'a> {
    /// Reads and opens the archive, checking [`Limits::max_bytes`] and
    /// [`Limits::max_archive_entries`].
    pub(crate) fn open(input: &'a Input, limits: Limits, format: &'static str) -> Result<Self> {
        let data = input.read(limits.max_bytes)?;
        let context = ErrorContext { format, source: input.source_name() };
        let zip = ZipArchive::new(Cursor::new(data))
            .map_err(|error| context.parse(format!("not a valid ZIP archive: {error}")))?;
        if zip.len() > limits.max_archive_entries {
            return Err(Error::LimitExceeded(format!(
                "{} has {} archive entries, more than {}",
                context.source,
                zip.len(),
                limits.max_archive_entries
            )));
        }
        Ok(Self { zip, limits, decompressed: 0, context })
    }

    /// The error context of this archive.
    pub(crate) fn context(&self) -> &ErrorContext {
        &self.context
    }

    /// The names of all entries, in archive order. Names that are not valid UTF-8 are left out.
    #[cfg_attr(not(feature = "pptx"), allow(dead_code))]
    pub(crate) fn names(&self) -> Vec<String> {
        self.zip.file_names().filter_map(|name| name.ok().map(Cow::into_owned)).collect()
    }

    /// Reads an entry by its exact name; `None` if there is no such entry.
    ///
    /// The entry is read through a bounded reader, so its decompressed size is checked against
    /// [`Limits::max_decompressed_bytes`] and the archive total against
    /// [`Limits::max_archive_bytes`] whatever its header claims.
    pub(crate) fn read(&mut self, name: &str) -> Result<Option<Vec<u8>>> {
        let Some(index) = self.zip.index_for_name(name) else { return Ok(None) };
        let per_entry = u64::try_from(self.limits.max_decompressed_bytes).unwrap_or(u64::MAX);
        let remaining = self.limits.max_archive_bytes.saturating_sub(self.decompressed);
        let cap = per_entry.min(remaining);
        let context = self.context.clone();
        let file = self
            .zip
            .by_index(index)
            .map_err(|error| context.parse(format!("cannot open entry {name}: {error}")))?;
        if file.is_dir() {
            return Ok(None);
        }
        let mut data = Vec::new();
        file.take(cap.saturating_add(1))
            .read_to_end(&mut data)
            .map_err(|error| context.parse(format!("cannot read entry {name}: {error}")))?;
        let read = data.len() as u64;
        if read > cap {
            return Err(Error::LimitExceeded(if cap == per_entry {
                format!(
                    "entry {name} of {} decompresses to more than {per_entry} bytes",
                    context.source
                )
            } else {
                format!(
                    "{} decompresses to more than {} bytes in total",
                    context.source, self.limits.max_archive_bytes
                )
            }));
        }
        self.decompressed += read;
        Ok(Some(data))
    }

    /// Reads an entry as XML text (UTF-8, or UTF-16 with a byte order mark).
    pub(crate) fn read_text(&mut self, name: &str) -> Result<Option<String>> {
        match self.read(name)? {
            Some(data) => decode_text(data)
                .map(Some)
                .ok_or_else(|| self.context.parse(format!("entry {name} is not valid UTF-8"))),
            None => Ok(None),
        }
    }

    /// Reads a required XML entry, failing with [`Error::Parse`] when it is missing.
    pub(crate) fn require_text(&mut self, name: &str) -> Result<String> {
        self.read_text(name)?.ok_or_else(|| self.context.parse(format!("missing entry {name}")))
    }
}

/// Decodes UTF-8 (an optional byte order mark is dropped) or UTF-16 with a byte order mark.
fn decode_text(data: Vec<u8>) -> Option<String> {
    let utf16 = |bytes: &[u8], from: fn([u8; 2]) -> u16| {
        let units: Vec<u16> = bytes.as_chunks::<2>().0.iter().map(|pair| from(*pair)).collect();
        String::from_utf16(&units).ok()
    };
    match data.as_slice() {
        [0xEF, 0xBB, 0xBF, rest @ ..] => String::from_utf8(rest.to_vec()).ok(),
        [0xFF, 0xFE, rest @ ..] => utf16(rest, u16::from_le_bytes),
        [0xFE, 0xFF, rest @ ..] => utf16(rest, u16::from_be_bytes),
        _ => String::from_utf8(data).ok(),
    }
}

/// An XML event, with text already unescaped.
#[cfg_attr(not(any(feature = "docx", feature = "pptx")), allow(dead_code))]
pub(crate) enum XmlEvent<'a> {
    /// A start tag with content.
    Open(BytesStart<'a>),
    /// A self-closing tag; no [`Close`](Self::Close) follows.
    Empty(BytesStart<'a>),
    /// An end tag.
    Close(BytesEnd<'a>),
    /// Character data, including CDATA and resolved character references.
    Text(Cow<'a, str>),
}

/// A streaming XML reader that bounds nesting depth.
///
/// Document type declarations are ignored and entities are never expanded: only the five
/// predefined entities and character references are resolved; any other entity reference is
/// dropped. Nothing is resolved over the network or the file system.
pub(crate) struct XmlReader<'a> {
    reader: Reader<&'a [u8]>,
    depth: usize,
    max_depth: usize,
    part: &'a str,
    context: &'a ErrorContext,
}

impl<'a> XmlReader<'a> {
    /// Reads `xml`, the archive entry `part`.
    pub(crate) fn new(
        xml: &'a str,
        part: &'a str,
        max_depth: usize,
        context: &'a ErrorContext,
    ) -> Self {
        Self { reader: Reader::from_str(xml), depth: 0, max_depth, part, context }
    }

    fn error(&self, message: impl std::fmt::Display) -> Error {
        self.context.parse(format!("{}: {message}", self.part))
    }

    /// The next event, or `None` at the end of a well-formed document.
    pub(crate) fn next(&mut self) -> Result<Option<XmlEvent<'a>>> {
        loop {
            let event = self.reader.read_event().map_err(|error| self.error(error))?;
            return Ok(Some(match event {
                Event::Start(element) => {
                    self.depth += 1;
                    if self.depth > self.max_depth {
                        return Err(Error::LimitExceeded(format!(
                            "{} nests XML elements in {} deeper than {}",
                            self.context.source, self.part, self.max_depth
                        )));
                    }
                    XmlEvent::Open(element)
                }
                Event::Empty(element) => XmlEvent::Empty(element),
                Event::End(element) => {
                    self.depth = self.depth.saturating_sub(1);
                    XmlEvent::Close(element)
                }
                Event::Text(text) => XmlEvent::Text(text.xml10_content()),
                Event::CData(data) => XmlEvent::Text(data.xml10_content()),
                Event::GeneralRef(reference) => {
                    let resolved = match reference.resolve_char_ref() {
                        Ok(Some(c)) => Some(Cow::Owned(c.to_string())),
                        Ok(None) => quick_xml::escape::resolve_predefined_entity(&reference)
                            .map(Cow::Borrowed),
                        Err(error) => return Err(self.error(error)),
                    };
                    match resolved {
                        Some(text) => XmlEvent::Text(text),
                        None => continue,
                    }
                }
                Event::Eof => {
                    if self.depth > 0 {
                        return Err(self.error("unexpected end of document"));
                    }
                    return Ok(None);
                }
                Event::Comment(_) | Event::Decl(_) | Event::PI(_) | Event::DocType(_) => continue,
            }));
        }
    }
}

/// The local (unprefixed) name of an element.
pub(crate) fn local_name<'a>(element: &'a BytesStart<'_>) -> &'a str {
    element.local_name().into_inner()
}

/// The local (unprefixed) name of an end tag.
#[cfg_attr(not(any(feature = "docx", feature = "pptx")), allow(dead_code))]
pub(crate) fn end_name<'a>(element: &'a BytesEnd<'_>) -> &'a str {
    element.local_name().into_inner()
}

/// The unescaped value of the attribute with this local name.
pub(crate) fn attribute(element: &BytesStart<'_>, name: &str) -> Option<String> {
    element.attributes().with_checks(false).filter_map(std::result::Result::ok).find_map(
        |attribute| {
            (attribute.key.local_name().into_inner() == name)
                .then(|| attribute.normalized_value(XmlVersion::Implicit1_0).ok())
                .flatten()
                .map(Cow::into_owned)
        },
    )
}

/// Resolves `href`, found in an entry of directory `base` (empty or ending in `/`), to an
/// entry name. Percent-escapes are decoded and a `#fragment` or `?query` is dropped. A path
/// starting with `/` is relative to the archive root.
///
/// Returns `None` for paths that would leave the archive root through `..`, URLs with a scheme
/// and backslashes, so an archive can never point outside itself.
pub(crate) fn resolve_href(base: &str, href: &str) -> Option<String> {
    let href = href.split(['#', '?']).next().unwrap_or_default();
    let href = percent_decode(href)?;
    if href.is_empty() || href.contains('\\') || href.contains('\0') {
        return None;
    }
    let first_segment = href.split('/').next().unwrap_or_default();
    if first_segment.contains(':') {
        return None;
    }
    let (start, rest) = match href.strip_prefix('/') {
        Some(rest) => ("", rest),
        None => (base, href.as_str()),
    };
    let mut parts: Vec<&str> = start.split('/').filter(|part| !part.is_empty()).collect();
    for part in rest.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            part => parts.push(part),
        }
    }
    (!parts.is_empty()).then(|| parts.join("/"))
}

/// The directory of an entry name, empty or ending in `/`.
#[cfg_attr(not(feature = "epub"), allow(dead_code))]
pub(crate) fn parent_dir(name: &str) -> &str {
    name.rfind('/').map_or("", |slash| &name[..=slash])
}

fn percent_decode(text: &str) -> Option<String> {
    if !text.contains('%') {
        return Some(text.to_owned());
    }
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = text.get(i + 1..i + 3)?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// A relationship from an Open Packaging Conventions `.rels` part.
#[cfg(any(feature = "docx", feature = "pptx"))]
pub(crate) struct Relationship {
    /// The `Type` URI.
    pub(crate) kind: String,
    /// The `Target`, relative to the source part's directory.
    pub(crate) target: String,
    /// Whether `TargetMode="External"`: such targets are never read.
    pub(crate) external: bool,
}

/// Parses a `.rels` part. A missing part has no relationships.
#[cfg(any(feature = "docx", feature = "pptx"))]
pub(crate) fn relationships(archive: &mut Archive<'_>, part: &str) -> Result<Vec<Relationship>> {
    let Some(xml) = archive.read_text(part)? else { return Ok(Vec::new()) };
    let context = archive.context().clone();
    let mut reader = XmlReader::new(&xml, part, archive.limits.max_xml_depth, &context);
    let mut found = Vec::new();
    while let Some(event) = reader.next()? {
        if let XmlEvent::Open(element) | XmlEvent::Empty(element) = event
            && local_name(&element) == "Relationship"
            && let (Some(kind), Some(target)) =
                (attribute(&element, "Type"), attribute(&element, "Target"))
        {
            let external = attribute(&element, "TargetMode")
                .is_some_and(|mode| mode.eq_ignore_ascii_case("external"));
            found.push(Relationship { kind, target, external });
        }
    }
    Ok(found)
}

/// The entry the first internal relationship of type `…{kind_suffix}` points to, resolved
/// against `base`, the directory of the part the relationships belong to.
#[cfg(any(feature = "docx", feature = "pptx"))]
pub(crate) fn find_related(
    relationships: &[Relationship],
    base: &str,
    kind_suffix: &str,
) -> Option<String> {
    relationships
        .iter()
        .filter(|relationship| !relationship.external)
        .find(|relationship| relationship.kind.ends_with(kind_suffix))
        .and_then(|relationship| resolve_href(base, &relationship.target))
}

/// Text extraction from WordprocessingML and DrawingML parts.
#[cfg(any(feature = "docx", feature = "pptx"))]
#[derive(Clone, Copy, Default)]
pub(crate) struct OoxmlText {
    /// Drops the text of fields (`<a:fld>`), such as slide numbers on a notes page.
    pub(crate) skip_fields: bool,
}

#[cfg(any(feature = "docx", feature = "pptx"))]
impl OoxmlText {
    /// Extracts the text of a WordprocessingML or DrawingML part.
    ///
    /// Paragraphs (`<w:p>`, `<a:p>`) become lines; runs of text (`<w:t>`, `<a:t>`) are joined;
    /// `<w:tab>`/`<a:tab>` become tabs and `<w:br>`/`<a:br>` line breaks. Table rows become
    /// lines of tab-separated cells, with the paragraphs of a cell joined by spaces. Deleted
    /// text and field instructions are not text runs, so they are left out; the fallback
    /// branch of `<mc:AlternateContent>` is skipped so text boxes are not duplicated.
    pub(crate) fn extract(self, xml: &str, part: &str, archive: &Archive<'_>) -> Result<String> {
        let context = archive.context();
        let mut reader = XmlReader::new(xml, part, archive.limits.max_xml_depth, context);
        let mut out = String::new();
        let mut cells: Vec<String> = Vec::new();
        let mut rows: Vec<Vec<String>> = Vec::new();
        let mut skip = 0usize;
        let mut in_text = 0usize;

        fn target<'s>(out: &'s mut String, cells: &'s mut [String]) -> &'s mut String {
            match cells.last_mut() {
                Some(cell) => cell,
                None => out,
            }
        }

        while let Some(event) = reader.next()? {
            match event {
                XmlEvent::Open(element) => {
                    if skip > 0 {
                        skip += 1;
                        continue;
                    }
                    match local_name(&element) {
                        "Fallback" => skip = 1,
                        "fld" if self.skip_fields => skip = 1,
                        "t" => in_text += 1,
                        "tr" => rows.push(Vec::new()),
                        "tc" => cells.push(String::new()),
                        "tab" => target(&mut out, &mut cells).push('\t'),
                        "br" | "cr" => target(&mut out, &mut cells).push('\n'),
                        _ => {}
                    }
                }
                XmlEvent::Empty(element) => {
                    if skip > 0 {
                        continue;
                    }
                    match local_name(&element) {
                        "tab" => target(&mut out, &mut cells).push('\t'),
                        "br" | "cr" => target(&mut out, &mut cells).push('\n'),
                        "p" => target(&mut out, &mut cells).push('\n'),
                        "tc" => {
                            if let Some(row) = rows.last_mut() {
                                row.push(String::new());
                            }
                        }
                        _ => {}
                    }
                }
                XmlEvent::Close(element) => {
                    if skip > 0 {
                        skip -= 1;
                        continue;
                    }
                    match end_name(&element) {
                        "t" => in_text = in_text.saturating_sub(1),
                        "p" => target(&mut out, &mut cells).push('\n'),
                        "tc" => {
                            let cell = cells.pop().unwrap_or_default();
                            let cell = cell.split_whitespace().collect::<Vec<_>>().join(" ");
                            match rows.last_mut() {
                                Some(row) => row.push(cell),
                                None => {
                                    let target = target(&mut out, &mut cells);
                                    target.push_str(&cell);
                                    target.push('\n');
                                }
                            }
                        }
                        "tr" => {
                            let row = rows.pop().unwrap_or_default();
                            let target = target(&mut out, &mut cells);
                            target.push_str(&row.join("\t"));
                            target.push('\n');
                        }
                        _ => {}
                    }
                }
                XmlEvent::Text(text) => {
                    if skip == 0 && in_text > 0 {
                        target(&mut out, &mut cells).push_str(&text);
                    }
                }
            }
        }
        Ok(tidy_lines(&out))
    }
}

/// Trims trailing whitespace from every line, collapses runs of blank lines into one and drops
/// leading and trailing blank lines.
#[cfg(any(feature = "docx", feature = "pptx"))]
pub(crate) fn tidy_lines(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut blank = false;
    for line in text.lines().map(str::trim_end) {
        if line.is_empty() {
            blank = !out.is_empty();
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
            if blank {
                out.push('\n');
            }
        }
        blank = false;
        out.push_str(line);
    }
    out
}

/// Collects the text of the first element with each of the given local names, for example the
/// Dublin Core `title` and `creator` of `docProps/core.xml` or an EPUB package. Values are
/// whitespace-collapsed; empty values are left out.
#[cfg_attr(not(feature = "docx"), allow(dead_code))]
pub(crate) fn first_texts<const N: usize>(
    reader: &mut XmlReader<'_>,
    names: [&str; N],
) -> Result<[Option<String>; N]> {
    let mut found: [Option<String>; N] = std::array::from_fn(|_| None);
    let mut capture: Option<(usize, usize, String)> = None;
    while let Some(event) = reader.next()? {
        match event {
            XmlEvent::Open(element) => {
                let name = local_name(&element);
                if capture.is_none()
                    && let Some(index) = names.iter().position(|n| *n == name)
                    && found[index].is_none()
                {
                    capture = Some((index, 0, String::new()));
                } else if let Some((_, depth, _)) = capture.as_mut() {
                    *depth += 1;
                }
            }
            XmlEvent::Close(_) => match capture.as_mut() {
                Some((_, depth, _)) if *depth > 0 => *depth -= 1,
                Some(_) => {
                    if let Some((index, _, text)) = capture.take() {
                        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
                        if !text.is_empty() {
                            found[index] = Some(text);
                        }
                    }
                }
                None => {}
            },
            XmlEvent::Text(text) => {
                if let Some((_, _, buffer)) = capture.as_mut() {
                    buffer.push_str(&text);
                }
            }
            XmlEvent::Empty(_) => {}
        }
    }
    Ok(found)
}

impl Archive<'_> {
    /// The configured limits.
    #[cfg_attr(not(feature = "docx"), allow(dead_code))]
    pub(crate) fn limits(&self) -> &Limits {
        &self.limits
    }
}

#[cfg(test)]
mod tests {
    use super::{parent_dir, resolve_href};

    #[test]
    fn hrefs() {
        assert_eq!(resolve_href("OEBPS/", "ch1.xhtml#x").as_deref(), Some("OEBPS/ch1.xhtml"));
        assert_eq!(
            resolve_href("OEBPS/text/", "../a%20b.xhtml").as_deref(),
            Some("OEBPS/a b.xhtml")
        );
        assert_eq!(
            resolve_href("word/", "/word/document.xml").as_deref(),
            Some("word/document.xml")
        );
        assert_eq!(resolve_href("OEBPS/", "../../etc/passwd"), None);
        assert_eq!(resolve_href("", "../x"), None);
        assert_eq!(resolve_href("", "http://example.com/x"), None);
        assert_eq!(resolve_href("", "C:/x"), None);
        assert_eq!(resolve_href("", "a\\..\\..\\x"), None);
        assert_eq!(resolve_href("", "%zz"), None);
        assert_eq!(parent_dir("OEBPS/content.opf"), "OEBPS/");
        assert_eq!(parent_dir("content.opf"), "");
    }
}
