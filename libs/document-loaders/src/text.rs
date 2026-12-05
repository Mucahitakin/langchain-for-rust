//! Plain text files.

use langchain_core::Document;

use crate::{DocumentLoader, Input, Limits, Result};

/// Loads a UTF-8 file as a single document.
///
/// Invalid UTF-8 is an error unless [`lossy`](Self::lossy) is set.
#[derive(Debug, Clone)]
pub struct TextLoader {
    input: Input,
    lossy: bool,
    limits: Limits,
}

impl TextLoader {
    /// Reads from a file.
    pub fn new(path: impl Into<std::path::PathBuf>) -> Self {
        Self::from_input(Input::path(path))
    }

    /// Reads from a buffer. A `String` works too.
    pub fn from_bytes(data: impl Into<Vec<u8>>) -> Self {
        Self::from_input(Input::bytes(data))
    }

    /// Reads from any [`Input`].
    pub fn from_input(input: Input) -> Self {
        Self { input, lossy: false, limits: Limits::default() }
    }

    /// Sets the `source` reported for a buffer. Ignored for paths.
    #[must_use]
    pub fn with_source_name(mut self, name: impl Into<String>) -> Self {
        self.input.rename(name.into());
        self
    }

    /// Replaces invalid UTF-8 with U+FFFD instead of failing.
    #[must_use]
    pub fn lossy(mut self) -> Self {
        self.lossy = true;
        self
    }

    /// Sets the limits.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }
}

impl DocumentLoader for TextLoader {
    fn load(&self) -> Result<Vec<Document>> {
        let text = self.input.read_string(self.limits.max_bytes, self.lossy)?;
        Ok(vec![Document::new(text).with_metadata("source", self.input.source_name())])
    }
}
