//! Notion Markdown exports.

use std::path::{Path, PathBuf};

use langchain_core::Document;

use crate::base::{DocumentIter, collect};
use crate::directory::factory;
use crate::{DirectoryLoader, DocumentLoader, Limits, MarkdownLoader, Result};

/// Loads a folder exported from Notion as "Markdown & CSV": one document per `.md` file
/// (other files, such as the CSV of databases and attachments, are ignored).
///
/// Notion appends a 32-digit hexadecimal page id to every file name, as in
/// `Meeting notes 0123456789abcdef0123456789abcdef.md`. Metadata: `source` (the path) and
/// `title`, the file name without extension and without that id.
///
/// The folder is walked by a [`DirectoryLoader`], with the same safety rules: links are not
/// followed, hidden entries are skipped, and the walk is bounded by [`Limits`].
#[derive(Debug, Clone)]
pub struct NotionLoader {
    inner: DirectoryLoader,
}

impl NotionLoader {
    /// Loads the export under `root`, recursively.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            inner: DirectoryLoader::without_loaders(root).with_loader(
                "md",
                factory(|input, limits| MarkdownLoader::from_input(input).with_limits(limits)),
            ),
        }
    }

    /// Skips files that fail to load instead of stopping, as
    /// [`DirectoryLoader::silent_errors`] does.
    #[must_use]
    pub fn silent_errors(mut self, silent_errors: bool) -> Self {
        self.inner = self.inner.silent_errors(silent_errors);
        self
    }

    /// Sets the limits for the walk and for every file.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.inner = self.inner.with_limits(limits);
        self
    }
}

impl DocumentLoader for NotionLoader {
    fn load(&self) -> Result<Vec<Document>> {
        collect(self.load_iter())
    }

    fn load_iter(&self) -> DocumentIter<'_> {
        Box::new(self.inner.load_iter().map(|document| {
            document.map(|document| {
                let title = document
                    .metadata
                    .get("source")
                    .and_then(serde_json::Value::as_str)
                    .and_then(|source| Path::new(source).file_stem())
                    .map(|stem| notion_title(&stem.to_string_lossy()).to_owned());
                match title {
                    Some(title) => document.with_metadata("title", title),
                    None => document,
                }
            })
        }))
    }
}

/// Removes a trailing Notion page id (32 hexadecimal digits, normally after a space).
pub(crate) fn notion_title(stem: &str) -> &str {
    const ID_LEN: usize = 32;
    let Some(split) = stem.len().checked_sub(ID_LEN) else { return stem };
    let Some(id) = stem.get(split..) else { return stem };
    if !id.bytes().all(|b| b.is_ascii_hexdigit()) {
        return stem;
    }
    let title = stem[..split].trim_end();
    if title.is_empty() { stem } else { title }
}

#[cfg(test)]
mod tests {
    use super::notion_title;

    #[test]
    fn titles() {
        assert_eq!(notion_title("Meeting notes 0123456789abcdef0123456789abcdef"), "Meeting notes");
        assert_eq!(notion_title("Plain"), "Plain");
        assert_eq!(
            notion_title("0123456789abcdef0123456789abcdef"),
            "0123456789abcdef0123456789abcdef"
        );
        assert_eq!(notion_title("Ünïcode ℕ 0123456789ABCDEF0123456789abcdef"), "Ünïcode ℕ");
        assert_eq!(
            notion_title("Not an id 0123456789abcdef0123456789abcdeg"),
            "Not an id 0123456789abcdef0123456789abcdeg"
        );
    }
}
