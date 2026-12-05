//! PowerPoint `.pptx` files, behind the `pptx` feature.

use langchain_core::Document;

use crate::archive::{Archive, OoxmlText, find_related, relationships};
use crate::{DocumentLoader, Input, Limits, Result};

/// How a [`PptxLoader`] divides a deck.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PptxMode {
    /// The whole deck is one document; the text of the slides is separated by blank lines.
    /// Slides without text are left out.
    #[default]
    Whole,
    /// One document per slide, empty slides included, with a `slide` metadata entry (1-based
    /// position in the deck).
    Slides,
}

/// Loads the text of a PowerPoint `.pptx` deck.
///
/// Slides are the `ppt/slides/slideN.xml` parts, read in numeric order of `N` (so `slide10`
/// comes after `slide2`), which is the deck order in files saved by PowerPoint and LibreOffice.
/// Each paragraph becomes a line and each table row a line of tab-separated cells. With
/// [`with_notes`](Self::with_notes), the speaker notes of a slide follow its text after a
/// blank line (the slide-number field of the notes page is left out).
///
/// Metadata: `source`, `total_slides`, and with [`PptxMode::Slides`] `slide`.
///
/// The file is untrusted: the archive is bounded by [`Limits::max_bytes`],
/// [`Limits::max_archive_entries`], [`Limits::max_decompressed_bytes`] per entry,
/// [`Limits::max_archive_bytes`] in total and [`Limits::max_xml_depth`], and per-slide
/// documents by [`Limits::max_documents`]. A file that is not a ZIP archive or holds malformed
/// XML fails with [`Error::Parse`](crate::Error::Parse).
#[derive(Debug, Clone)]
pub struct PptxLoader {
    input: Input,
    mode: PptxMode,
    notes: bool,
    limits: Limits,
}

impl PptxLoader {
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
        Self { input, mode: PptxMode::Whole, notes: false, limits: Limits::default() }
    }

    /// Sets the `source` reported for a buffer. Ignored for paths.
    #[must_use]
    pub fn with_source_name(mut self, name: impl Into<String>) -> Self {
        self.input.rename(name.into());
        self
    }

    /// Sets how the deck is divided.
    #[must_use]
    pub fn with_mode(mut self, mode: PptxMode) -> Self {
        self.mode = mode;
        self
    }

    /// Shorthand for [`PptxMode::Slides`].
    #[must_use]
    pub fn split_slides(self) -> Self {
        self.with_mode(PptxMode::Slides)
    }

    /// Also includes speaker notes, off by default.
    #[must_use]
    pub fn with_notes(mut self, notes: bool) -> Self {
        self.notes = notes;
        self
    }

    /// Sets the limits.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }
}

/// The number `N` of a `ppt/slides/slideN.xml` entry.
fn slide_number(name: &str) -> Option<u64> {
    let digits = name.strip_prefix("ppt/slides/slide")?.strip_suffix(".xml")?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

impl DocumentLoader for PptxLoader {
    fn load(&self) -> Result<Vec<Document>> {
        let mut archive = Archive::open(&self.input, self.limits, "pptx")?;
        let mut slides: Vec<(u64, String)> = archive
            .names()
            .into_iter()
            .filter_map(|name| slide_number(&name).map(|number| (number, name)))
            .collect();
        slides.sort();
        slides.dedup_by_key(|(number, _)| *number);
        if self.mode == PptxMode::Slides {
            self.limits.check_documents(slides.len())?;
        }
        let total = slides.len();
        let source = archive.context().source().to_owned();

        let mut texts = Vec::with_capacity(total);
        for (number, name) in &slides {
            let xml = archive.require_text(name)?;
            let mut text = OoxmlText::default().extract(&xml, name, &archive)?;
            drop(xml);
            if self.notes
                && let Some(notes) = self.notes_text(&mut archive, *number)?
                && !notes.is_empty()
            {
                if !text.is_empty() {
                    text.push_str("\n\n");
                }
                text.push_str(&notes);
            }
            texts.push(text);
        }

        Ok(match self.mode {
            PptxMode::Whole => {
                let content = texts
                    .into_iter()
                    .filter(|text| !text.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n\n");
                vec![
                    Document::new(content)
                        .with_metadata("source", source)
                        .with_metadata("total_slides", total),
                ]
            }
            PptxMode::Slides => texts
                .into_iter()
                .enumerate()
                .map(|(index, text)| {
                    Document::new(text)
                        .with_metadata("source", source.clone())
                        .with_metadata("slide", index + 1)
                        .with_metadata("total_slides", total)
                })
                .collect(),
        })
    }
}

impl PptxLoader {
    /// The speaker notes of slide `number`, found through the slide's relationships.
    fn notes_text(&self, archive: &mut Archive<'_>, number: u64) -> Result<Option<String>> {
        let rels = format!("ppt/slides/_rels/slide{number}.xml.rels");
        let related = relationships(archive, &rels)?;
        let Some(part) = find_related(&related, "ppt/slides/", "/notesSlide") else {
            return Ok(None);
        };
        let Some(xml) = archive.read_text(&part)? else { return Ok(None) };
        OoxmlText { skip_fields: true }.extract(&xml, &part, archive).map(Some)
    }
}
