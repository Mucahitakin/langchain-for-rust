//! Document loaders: turn files and byte buffers into [`Document`]s.
//!
//! Every loader implements [`DocumentLoader`]. Loaders read either a path or an in-memory
//! buffer (`from_bytes`), so they also work without a file system. Every document carries a
//! `source` metadata entry: the path, or the name given with
//! [`with_source_name`](TextLoader::with_source_name) for buffers.
//!
//! Formats: plain text, Markdown, CSV, JSON and JSON Lines, and HTML are always available.
//! Optional Cargo features add PDF (`pdf`), Word `.docx` (`docx`), PowerPoint `.pptx`
//! (`pptx`), EPUB e-books (`epub`) and SubRip/WebVTT subtitles (`srt`). [`DirectoryLoader`]
//! picks a loader by file extension; [`NotionLoader`] reads a Notion Markdown export and
//! [`ObsidianLoader`] an Obsidian vault, with front matter, tags, links and Dataview fields.
//!
//! Inputs are treated as untrusted. [`Limits`] caps the bytes read per file, the number of
//! documents, CSV field sizes, PDF pages and the files a [`DirectoryLoader`] visits. JSON
//! nesting is bounded by `serde_json`'s built-in recursion limit (128 levels). HTML is parsed
//! only after the size check and traversed without recursion. ZIP-based formats (DOCX, PPTX,
//! EPUB) are bounded in entries, bytes decompressed per entry and in total, and XML nesting;
//! their XML is read by a streaming parser that never expands entities, and paths inside an
//! archive are only resolved against the archive itself.
//!
//! Loading is synchronous because it is file IO plus CPU-bound parsing. Use [`load_async`] to
//! run a loader on Tokio's blocking thread pool from async code.

#[cfg(any(feature = "docx", feature = "pptx", feature = "epub"))]
mod archive;
mod base;
mod csv_loader;
mod directory;
#[cfg(feature = "docx")]
mod docx;
#[cfg(feature = "epub")]
mod epub;
mod error;
mod html;
mod input;
mod json;
mod limits;
mod markdown;
mod notion;
mod obsidian;
#[cfg(feature = "pdf")]
mod pdf;
#[cfg(feature = "pptx")]
mod pptx;
#[cfg(feature = "srt")]
mod srt;
mod text;

pub use base::{AsyncLoader, DocumentIter, DocumentLoader, load_async};
pub use csv_loader::CsvLoader;
pub use directory::{DirectoryLoader, LoaderFactory, UnknownExtension, loader_for_extension};
#[cfg(feature = "docx")]
pub use docx::DocxLoader;
#[cfg(feature = "epub")]
pub use epub::{EpubLoader, EpubMode};
pub use error::{Error, Result};
pub use html::HtmlLoader;
pub use input::Input;
pub use json::JsonLoader;
pub use langchain_core::Document;
pub use limits::Limits;
pub use markdown::{MarkdownLoader, MarkdownMode};
pub use notion::NotionLoader;
pub use obsidian::ObsidianLoader;
#[cfg(feature = "pdf")]
pub use pdf::PdfLoader;
#[cfg(feature = "pptx")]
pub use pptx::{PptxLoader, PptxMode};
#[cfg(feature = "srt")]
pub use srt::SrtLoader;
pub use text::TextLoader;
