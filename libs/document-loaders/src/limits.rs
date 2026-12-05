//! Safety limits for untrusted inputs.

/// Caps applied while loading. The defaults suit untrusted input; raise them deliberately.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Most bytes read from one file or buffer. Default 50 MiB.
    pub max_bytes: u64,
    /// Most documents one loader returns. Default 100 000.
    pub max_documents: usize,
    /// Largest CSV field in bytes. Default 1 MiB.
    pub max_field_bytes: usize,
    /// Most PDF pages per file. Default 10 000.
    pub max_pages: usize,
    /// Most bytes one PDF stream or one archive entry (DOCX, PPTX, EPUB) may decompress to,
    /// against decompression bombs. Archive entries are read through a bounded reader, so a
    /// false size in the ZIP header does not help an attacker. Default 256 MiB.
    pub max_decompressed_bytes: usize,
    /// Deepest HTML element nesting, estimated before parsing. The HTML parser is quadratic in
    /// nesting depth, so deep nesting is rejected up front. Default 512.
    pub max_html_depth: usize,
    /// Most files a directory loader loads. Default 10 000.
    pub max_files: usize,
    /// Deepest directory level a directory loader descends to. Default 32.
    pub max_depth: usize,
    /// Most directory entries a directory loader inspects. Default 1 000 000.
    pub max_entries: usize,
    /// Most entries a ZIP-based file (DOCX, PPTX, EPUB) may contain. Default 10 000.
    pub max_archive_entries: usize,
    /// Most bytes decompressed in total from one ZIP-based file, summed over every entry read.
    /// Default 512 MiB.
    pub max_archive_bytes: u64,
    /// Deepest XML element nesting in DOCX, PPTX and EPUB package files. Default 256.
    pub max_xml_depth: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_bytes: 50 * 1024 * 1024,
            max_documents: 100_000,
            max_field_bytes: 1024 * 1024,
            max_pages: 10_000,
            max_decompressed_bytes: 256 * 1024 * 1024,
            max_html_depth: 512,
            max_files: 10_000,
            max_depth: 32,
            max_entries: 1_000_000,
            max_archive_entries: 10_000,
            max_archive_bytes: 512 * 1024 * 1024,
            max_xml_depth: 256,
        }
    }
}

impl Limits {
    /// Sets [`max_bytes`](Self::max_bytes).
    #[must_use]
    pub fn with_max_bytes(mut self, max_bytes: u64) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Sets [`max_documents`](Self::max_documents).
    #[must_use]
    pub fn with_max_documents(mut self, max_documents: usize) -> Self {
        self.max_documents = max_documents;
        self
    }

    /// Sets [`max_field_bytes`](Self::max_field_bytes).
    #[must_use]
    pub fn with_max_field_bytes(mut self, max_field_bytes: usize) -> Self {
        self.max_field_bytes = max_field_bytes;
        self
    }

    /// Sets [`max_pages`](Self::max_pages).
    #[must_use]
    pub fn with_max_pages(mut self, max_pages: usize) -> Self {
        self.max_pages = max_pages;
        self
    }

    /// Sets [`max_decompressed_bytes`](Self::max_decompressed_bytes).
    #[must_use]
    pub fn with_max_decompressed_bytes(mut self, max_decompressed_bytes: usize) -> Self {
        self.max_decompressed_bytes = max_decompressed_bytes;
        self
    }

    /// Sets [`max_html_depth`](Self::max_html_depth).
    #[must_use]
    pub fn with_max_html_depth(mut self, max_html_depth: usize) -> Self {
        self.max_html_depth = max_html_depth;
        self
    }

    /// Sets [`max_files`](Self::max_files).
    #[must_use]
    pub fn with_max_files(mut self, max_files: usize) -> Self {
        self.max_files = max_files;
        self
    }

    /// Sets [`max_depth`](Self::max_depth).
    #[must_use]
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Sets [`max_entries`](Self::max_entries).
    #[must_use]
    pub fn with_max_entries(mut self, max_entries: usize) -> Self {
        self.max_entries = max_entries;
        self
    }

    /// Sets [`max_archive_entries`](Self::max_archive_entries).
    #[must_use]
    pub fn with_max_archive_entries(mut self, max_archive_entries: usize) -> Self {
        self.max_archive_entries = max_archive_entries;
        self
    }

    /// Sets [`max_archive_bytes`](Self::max_archive_bytes).
    #[must_use]
    pub fn with_max_archive_bytes(mut self, max_archive_bytes: u64) -> Self {
        self.max_archive_bytes = max_archive_bytes;
        self
    }

    /// Sets [`max_xml_depth`](Self::max_xml_depth).
    #[must_use]
    pub fn with_max_xml_depth(mut self, max_xml_depth: usize) -> Self {
        self.max_xml_depth = max_xml_depth;
        self
    }

    pub(crate) fn check_documents(&self, count: usize) -> crate::Result<()> {
        if count > self.max_documents {
            return Err(crate::Error::LimitExceeded(format!(
                "more than {} documents",
                self.max_documents
            )));
        }
        Ok(())
    }
}
