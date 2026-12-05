//! EPUB e-books, behind the `epub` feature.

use std::collections::HashMap;

use langchain_core::Document;

use crate::archive::{
    Archive, XmlEvent, XmlReader, attribute, local_name, parent_dir, resolve_href,
};
use crate::html::html_to_text;
use crate::{DocumentLoader, Input, Limits, Result};

const CONTAINER: &str = "META-INF/container.xml";
const PACKAGE_MEDIA_TYPE: &str = "application/oebps-package+xml";

/// How an [`EpubLoader`] divides a book.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EpubMode {
    /// One document per chapter (spine item) with text, like LangChain JS's
    /// `splitChapters: true`. Metadata adds `chapter` (1-based position in the spine) and
    /// `chapter_title` (the chapter's `<title>`, when present).
    #[default]
    Chapters,
    /// The whole book is one document; chapters are separated by blank lines.
    Whole,
}

/// Loads the text of an EPUB (2 or 3) e-book.
///
/// The package document named by `META-INF/container.xml` gives the reading order (the
/// spine). Each XHTML or HTML chapter is converted to text exactly like
/// [`HtmlLoader`](crate::HtmlLoader) does; other spine items (images, SVG) and chapters without text, such
/// as a cover page, are skipped.
///
/// Metadata: `source`, plus the book's `title` and `author` (the first Dublin Core `title` and
/// `creator`) when present, and per chapter what [`EpubMode::Chapters`] lists.
///
/// The file is untrusted: the archive is bounded by [`Limits::max_bytes`],
/// [`Limits::max_archive_entries`], [`Limits::max_decompressed_bytes`] per entry,
/// [`Limits::max_archive_bytes`] in total, [`Limits::max_xml_depth`] for the container and
/// package documents and [`Limits::max_html_depth`] for chapters, and the number of documents
/// by [`Limits::max_documents`]. Paths inside the book are resolved only against entries of
/// the archive: a reference that would leave the archive root (`../..`), has a URL scheme or
/// names a missing entry fails with [`Error::Parse`](crate::Error::Parse), as do a missing
/// container or package document and malformed XML. Spine entries that reference an unknown
/// manifest item are skipped.
#[derive(Debug, Clone)]
pub struct EpubLoader {
    input: Input,
    mode: EpubMode,
    limits: Limits,
}

impl EpubLoader {
    /// Reads from a file.
    pub fn new(path: impl Into<std::path::PathBuf>) -> Self {
        Self::from_input(Input::path(path))
    }

    /// Reads from a buffer.
    pub fn from_bytes(data: impl Into<Vec<u8>>) -> Self {
        Self::from_input(Input::bytes(data))
    }

    /// Reads from any [`Input`].
    pub fn from_input(input: Input) -> Self {
        Self { input, mode: EpubMode::Chapters, limits: Limits::default() }
    }

    /// Sets the `source` reported for a buffer. Ignored for paths.
    #[must_use]
    pub fn with_source_name(mut self, name: impl Into<String>) -> Self {
        self.input.rename(name.into());
        self
    }

    /// Sets how the book is divided.
    #[must_use]
    pub fn with_mode(mut self, mode: EpubMode) -> Self {
        self.mode = mode;
        self
    }

    /// Shorthand for [`EpubMode::Whole`].
    #[must_use]
    pub fn whole_book(self) -> Self {
        self.with_mode(EpubMode::Whole)
    }

    /// Sets the limits.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }
}

/// What the package document says.
#[derive(Default)]
struct Package {
    title: Option<String>,
    author: Option<String>,
    /// Manifest item id to (href, media type).
    manifest: HashMap<String, (String, String)>,
    /// Manifest item ids in reading order.
    spine: Vec<String>,
}

impl DocumentLoader for EpubLoader {
    fn load(&self) -> Result<Vec<Document>> {
        let mut archive = Archive::open(&self.input, self.limits, "epub")?;
        let context = archive.context().clone();
        let source = context.source().to_owned();
        let max_xml_depth = self.limits.max_xml_depth;

        let container = archive.require_text(CONTAINER)?;
        let package_path =
            rootfile(&mut XmlReader::new(&container, CONTAINER, max_xml_depth, &context))?
                .ok_or_else(|| context.parse("the container names no package document"))?;
        let package_path = resolve_href("", &package_path).ok_or_else(|| {
            context.parse(format!("package path {package_path:?} leaves the archive"))
        })?;
        let package_xml = archive.require_text(&package_path)?;
        let package = parse_package(&mut XmlReader::new(
            &package_xml,
            &package_path,
            max_xml_depth,
            &context,
        ))?;
        drop(package_xml);
        let base = parent_dir(&package_path).to_owned();

        let mut chapters: Vec<(usize, String, Option<String>)> = Vec::new();
        for (index, idref) in package.spine.iter().enumerate() {
            let Some((href, media_type)) = package.manifest.get(idref) else { continue };
            let media_type = media_type.to_ascii_lowercase();
            if media_type != "application/xhtml+xml" && media_type != "text/html" {
                continue;
            }
            let path = resolve_href(&base, href).ok_or_else(|| {
                context.parse(format!("chapter path {href:?} leaves the archive"))
            })?;
            let data = archive
                .read(&path)?
                .ok_or_else(|| context.parse(format!("missing chapter {path}")))?;
            let page = html_to_text(&data, &self.limits, &source)?;
            if page.text.trim().is_empty() {
                continue;
            }
            if self.mode == EpubMode::Chapters {
                self.limits.check_documents(chapters.len() + 1)?;
            }
            chapters.push((index + 1, page.text, page.title));
        }

        let with_book = |mut document: Document| {
            document = document.with_metadata("source", source.clone());
            if let Some(title) = &package.title {
                document = document.with_metadata("title", title.clone());
            }
            if let Some(author) = &package.author {
                document = document.with_metadata("author", author.clone());
            }
            document
        };
        Ok(match self.mode {
            EpubMode::Whole => {
                let content =
                    chapters.into_iter().map(|(_, text, _)| text).collect::<Vec<_>>().join("\n\n");
                vec![with_book(Document::new(content))]
            }
            EpubMode::Chapters => chapters
                .into_iter()
                .map(|(chapter, text, chapter_title)| {
                    let mut document =
                        with_book(Document::new(text)).with_metadata("chapter", chapter);
                    if let Some(chapter_title) = chapter_title {
                        document = document.with_metadata("chapter_title", chapter_title);
                    }
                    document
                })
                .collect(),
        })
    }
}

/// The `full-path` of the package document in `META-INF/container.xml`: the first rootfile
/// with the OPF media type, else the first rootfile.
fn rootfile(reader: &mut XmlReader<'_>) -> Result<Option<String>> {
    let mut first = None;
    while let Some(event) = reader.next()? {
        if let XmlEvent::Open(element) | XmlEvent::Empty(element) = event
            && local_name(&element) == "rootfile"
            && let Some(path) = attribute(&element, "full-path")
        {
            if attribute(&element, "media-type").as_deref() == Some(PACKAGE_MEDIA_TYPE) {
                return Ok(Some(path));
            }
            first.get_or_insert(path);
        }
    }
    Ok(first)
}

fn parse_package(reader: &mut XmlReader<'_>) -> Result<Package> {
    let mut package = Package::default();
    // The metadata field being captured: (is title, nesting below it, text).
    let mut capture: Option<(bool, usize, String)> = None;
    while let Some(event) = reader.next()? {
        match event {
            XmlEvent::Open(element) | XmlEvent::Empty(element)
                if capture.is_none() && matches!(local_name(&element), "item" | "itemref") =>
            {
                if local_name(&element) == "item" {
                    if let (Some(id), Some(href)) =
                        (attribute(&element, "id"), attribute(&element, "href"))
                    {
                        let media_type = attribute(&element, "media-type").unwrap_or_default();
                        package.manifest.entry(id).or_insert((href, media_type));
                    }
                } else if let Some(idref) = attribute(&element, "idref") {
                    package.spine.push(idref);
                }
            }
            XmlEvent::Open(element) => match capture.as_mut() {
                Some((_, depth, _)) => *depth += 1,
                None => match local_name(&element) {
                    "title" if package.title.is_none() => {
                        capture = Some((true, 0, String::new()));
                    }
                    "creator" if package.author.is_none() => {
                        capture = Some((false, 0, String::new()));
                    }
                    _ => {}
                },
            },
            XmlEvent::Close(_) => match capture.as_mut() {
                Some((_, depth, _)) if *depth > 0 => *depth -= 1,
                Some(_) => {
                    if let Some((is_title, _, text)) = capture.take() {
                        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
                        if !text.is_empty() {
                            if is_title {
                                package.title = Some(text);
                            } else {
                                package.author = Some(text);
                            }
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
    Ok(package)
}
