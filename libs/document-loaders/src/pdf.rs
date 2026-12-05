//! PDF files, behind the `pdf` feature.

use std::panic::{AssertUnwindSafe, catch_unwind};

use langchain_core::Document;
use lopdf::LoadOptions;

use crate::{DocumentLoader, Error, Input, Limits, Result};

/// Loads the text of a PDF, one document per page.
///
/// Metadata: `source`, `page` (1-based) and `total_pages`. Files with more than
/// [`Limits::max_pages`] pages are rejected before any text is extracted, and every stream is
/// bounded by [`Limits::max_decompressed_bytes`] against decompression bombs. Encrypted files
/// are opened only if the empty password works.
///
/// Text extraction uses the pure-Rust `lopdf` crate. It reads text operators in content
/// order, so complex layouts (columns, positioned glyphs) may come out without spaces or in
/// an unexpected order. Every call into the parser runs inside
/// [`std::panic::catch_unwind`], so a parser panic on a malformed file becomes
/// [`Error::Parse`] instead of crashing; the panic message is still printed by the process's
/// panic hook.
#[derive(Debug, Clone)]
pub struct PdfLoader {
    input: Input,
    limits: Limits,
}

impl PdfLoader {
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

    fn parse_error(&self, message: impl Into<String>) -> Error {
        Error::Parse {
            format: "pdf",
            source_name: self.input.source_name(),
            message: message.into(),
        }
    }
}

/// Runs `f`, turning a panic into an error.
fn guarded<T>(f: impl FnOnce() -> T) -> std::result::Result<T, String> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|payload| {
        let message = payload
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown panic".to_owned());
        format!("PDF parser panicked: {message}")
    })
}

impl DocumentLoader for PdfLoader {
    fn load(&self) -> Result<Vec<Document>> {
        let data = self.input.read(self.limits.max_bytes)?;
        let source = self.input.source_name();
        let max_pages = self.limits.max_pages;

        let max_decompressed = self.limits.max_decompressed_bytes;

        let pages = guarded(|| -> std::result::Result<Vec<String>, PageError> {
            let options = LoadOptions {
                max_decompressed_size: Some(max_decompressed),
                ..LoadOptions::default()
            };
            let document = lopdf::Document::load_mem_with_options(&data, options)?;
            let page_numbers: Vec<u32> = document.get_pages().into_keys().collect();
            if page_numbers.len() > max_pages {
                return Err(PageError::TooManyPages(page_numbers.len()));
            }
            let mut texts = Vec::with_capacity(page_numbers.len());
            for number in page_numbers {
                texts.push(document.extract_text_with_limit(&[number], max_decompressed)?);
            }
            Ok(texts)
        })
        .map_err(|message| self.parse_error(message))?
        .map_err(|error| match error {
            PageError::TooManyPages(count) => {
                Error::LimitExceeded(format!("{source} has {count} pages, more than {max_pages}"))
            }
            PageError::Pdf(message) => self.parse_error(message),
        })?;

        let total = pages.len();
        Ok(pages
            .into_iter()
            .enumerate()
            .map(|(index, text)| {
                Document::new(text.trim().to_owned())
                    .with_metadata("source", source.clone())
                    .with_metadata("page", index + 1)
                    .with_metadata("total_pages", total)
            })
            .collect())
    }
}

enum PageError {
    TooManyPages(usize),
    Pdf(String),
}

impl From<lopdf::Error> for PageError {
    fn from(error: lopdf::Error) -> Self {
        Self::Pdf(error.to_string())
    }
}
