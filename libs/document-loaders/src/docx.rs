//! Word `.docx` files, behind the `docx` feature.

use langchain_core::Document;

use crate::archive::{Archive, OoxmlText, XmlReader, find_related, first_texts, relationships};
use crate::{DocumentLoader, Input, Limits, Result};

const MAIN_DOCUMENT: &str = "word/document.xml";
const CORE_PROPERTIES: &str = "docProps/core.xml";

/// Loads the text of a Word `.docx` file as one document.
///
/// The main document part (found through the package relationships, normally
/// `word/document.xml`) is read in order: each paragraph becomes a line, headings included;
/// each table row becomes a line of tab-separated cells (the paragraphs of one cell are joined
/// by spaces); tabs and line breaks are kept. Deleted revisions, field codes, headers,
/// footers, footnotes and comments are left out. Runs of blank lines are collapsed into one.
///
/// Metadata: `source`, plus `title` and `author` (Dublin Core `title` and `creator` in
/// `docProps/core.xml`) when present and non-empty.
///
/// The file is untrusted: the archive is bounded by [`Limits::max_bytes`],
/// [`Limits::max_archive_entries`], [`Limits::max_decompressed_bytes`] per entry,
/// [`Limits::max_archive_bytes`] in total and [`Limits::max_xml_depth`]. XML entities other
/// than the predefined ones are never expanded. A file that is not a ZIP archive, lacks the
/// main document or holds malformed XML fails with [`Error::Parse`](crate::Error::Parse).
#[derive(Debug, Clone)]
pub struct DocxLoader {
    input: Input,
    limits: Limits,
}

impl DocxLoader {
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
        Self { input, limits: Limits::default() }
    }

    /// Sets the `source` reported for a buffer. Ignored for paths.
    #[must_use]
    pub fn with_source_name(mut self, name: impl Into<String>) -> Self {
        self.input.rename(name.into());
        self
    }

    /// Sets the limits.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }
}

impl DocumentLoader for DocxLoader {
    fn load(&self) -> Result<Vec<Document>> {
        let mut archive = Archive::open(&self.input, self.limits, "docx")?;
        let package = relationships(&mut archive, "_rels/.rels")?;
        let main = find_related(&package, "", "/officeDocument")
            .unwrap_or_else(|| MAIN_DOCUMENT.to_owned());
        let core = find_related(&package, "", "/core-properties")
            .unwrap_or_else(|| CORE_PROPERTIES.to_owned());

        let xml = archive.require_text(&main)?;
        let text = OoxmlText::default().extract(&xml, &main, &archive)?;
        drop(xml);

        let mut document =
            Document::new(text).with_metadata("source", archive.context().source().to_owned());
        if let Some(xml) = archive.read_text(&core)? {
            let context = archive.context().clone();
            let mut reader = XmlReader::new(&xml, &core, archive.limits().max_xml_depth, &context);
            let [title, author] = first_texts(&mut reader, ["title", "creator"])?;
            if let Some(title) = title {
                document = document.with_metadata("title", title);
            }
            if let Some(author) = author {
                document = document.with_metadata("author", author);
            }
        }
        Ok(vec![document])
    }
}
