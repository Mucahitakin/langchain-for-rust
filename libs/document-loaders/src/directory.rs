//! Directories of files.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use globset::{GlobBuilder, GlobMatcher};
use langchain_core::Document;

use crate::base::{DocumentIter, collect};
use crate::{
    CsvLoader, DocumentLoader, Error, HtmlLoader, Input, JsonLoader, Limits, MarkdownLoader,
    Result, TextLoader,
};

/// Builds the loader for one file from its input and the directory loader's limits.
pub type LoaderFactory = Arc<dyn Fn(Input, Limits) -> Box<dyn DocumentLoader> + Send + Sync>;

/// What a [`DirectoryLoader`] does with a matched file whose extension has no loader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UnknownExtension {
    /// Ignore the file.
    #[default]
    Skip,
    /// Load it with a [`TextLoader`]; invalid UTF-8 is still an error.
    Text,
    /// Fail with [`Error::Config`].
    Error,
}

/// Loads every matching file under a directory, choosing a loader by file extension.
///
/// Default loaders: `txt`, `text`, `log`, `rst` ([`TextLoader`]); `md`, `markdown`
/// ([`MarkdownLoader`], whole file); `csv`, `tsv` ([`CsvLoader`]); `json` and `jsonl`,
/// `ndjson` ([`JsonLoader`], JSON Lines); `html`, `htm`, `xhtml` ([`HtmlLoader`]); and with
/// the `pdf` feature, `pdf`; with `docx`, `docx`; with `pptx`, `pptx`; with `epub`, `epub`;
/// with `srt`, `srt` and `vtt`. Extensions are compared case-insensitively. Replace or add
/// loaders with [`with_loader`](Self::with_loader).
///
/// The glob (default `**/*`) is matched against the path relative to the root with `/`
/// separators; `*` does not cross directories, `**` does. Files are visited in sorted order.
///
/// Safety: symbolic links, and on Windows junctions and other reparse points, are never
/// followed (entries are inspected with [`fs::symlink_metadata`]), so loading cannot leave
/// the root. Hidden entries (names starting with `.`, and on Windows entries with the hidden
/// attribute) are skipped unless [`include_hidden`](Self::include_hidden) is set. Each file is
/// subject to [`Limits::max_bytes`]; the walk stops with [`Error::LimitExceeded`] after
/// [`Limits::max_files`] matched files, [`Limits::max_entries`] inspected entries or below
/// [`Limits::max_depth`] levels, and loading stops after [`Limits::max_documents`] documents
/// in total.
#[derive(Clone)]
pub struct DirectoryLoader {
    root: PathBuf,
    glob: String,
    recursive: bool,
    include_hidden: bool,
    silent_errors: bool,
    unknown: UnknownExtension,
    loaders: HashMap<String, LoaderFactory>,
    limits: Limits,
}

impl std::fmt::Debug for DirectoryLoader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut extensions: Vec<&String> = self.loaders.keys().collect();
        extensions.sort();
        f.debug_struct("DirectoryLoader")
            .field("root", &self.root)
            .field("glob", &self.glob)
            .field("recursive", &self.recursive)
            .field("include_hidden", &self.include_hidden)
            .field("silent_errors", &self.silent_errors)
            .field("unknown", &self.unknown)
            .field("extensions", &extensions)
            .field("limits", &self.limits)
            .finish()
    }
}

pub(crate) fn factory<L, F>(build: F) -> LoaderFactory
where
    L: DocumentLoader + 'static,
    F: Fn(Input, Limits) -> L + Send + Sync + 'static,
{
    Arc::new(move |input, limits| Box::new(build(input, limits)))
}

fn default_loaders() -> HashMap<String, LoaderFactory> {
    let mut loaders: HashMap<String, LoaderFactory> = HashMap::new();
    let text = factory(|input, limits| TextLoader::from_input(input).with_limits(limits));
    let markdown = factory(|input, limits| MarkdownLoader::from_input(input).with_limits(limits));
    let csv = factory(|input, limits| CsvLoader::from_input(input).with_limits(limits));
    let tsv = factory(|input, limits| {
        CsvLoader::from_input(input).with_delimiter(b'\t').with_limits(limits)
    });
    let json = factory(|input, limits| JsonLoader::from_input(input).with_limits(limits));
    let json_lines =
        factory(|input, limits| JsonLoader::from_input(input).json_lines().with_limits(limits));
    let html = factory(|input, limits| HtmlLoader::from_input(input).with_limits(limits));
    for (extensions, loader) in [
        (&["txt", "text", "log", "rst"][..], text),
        (&["md", "markdown"][..], markdown),
        (&["csv"][..], csv),
        (&["tsv"][..], tsv),
        (&["json"][..], json),
        (&["jsonl", "ndjson"][..], json_lines),
        (&["html", "htm", "xhtml"][..], html),
    ] {
        for extension in extensions {
            loaders.insert((*extension).to_owned(), Arc::clone(&loader));
        }
    }
    #[cfg(feature = "pdf")]
    loaders.insert(
        "pdf".to_owned(),
        factory(|input, limits| crate::PdfLoader::from_input(input).with_limits(limits)),
    );
    #[cfg(feature = "docx")]
    loaders.insert(
        "docx".to_owned(),
        factory(|input, limits| crate::DocxLoader::from_input(input).with_limits(limits)),
    );
    #[cfg(feature = "pptx")]
    loaders.insert(
        "pptx".to_owned(),
        factory(|input, limits| crate::PptxLoader::from_input(input).with_limits(limits)),
    );
    #[cfg(feature = "epub")]
    loaders.insert(
        "epub".to_owned(),
        factory(|input, limits| crate::EpubLoader::from_input(input).with_limits(limits)),
    );
    #[cfg(feature = "srt")]
    {
        let subtitles =
            factory(|input, limits| crate::SrtLoader::from_input(input).with_limits(limits));
        loaders.insert("srt".to_owned(), Arc::clone(&subtitles));
        loaders.insert("vtt".to_owned(), subtitles);
    }
    loaders
}

impl DirectoryLoader {
    /// Loads files under `root`, recursively, matching `**/*`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            glob: "**/*".to_owned(),
            recursive: true,
            include_hidden: false,
            silent_errors: false,
            unknown: UnknownExtension::Skip,
            loaders: default_loaders(),
            limits: Limits::default(),
        }
    }

    /// A loader for `root` that knows no extensions yet, for loaders built on the walk.
    pub(crate) fn without_loaders(root: impl Into<PathBuf>) -> Self {
        Self { loaders: HashMap::new(), ..Self::new(root) }
    }

    /// Only loads files whose path relative to the root matches this glob.
    #[must_use]
    pub fn with_glob(mut self, glob: impl Into<String>) -> Self {
        self.glob = glob.into();
        self
    }

    /// Whether to descend into subdirectories, `true` by default.
    #[must_use]
    pub fn recursive(mut self, recursive: bool) -> Self {
        self.recursive = recursive;
        self
    }

    /// Also visits hidden files and directories.
    #[must_use]
    pub fn include_hidden(mut self, include_hidden: bool) -> Self {
        self.include_hidden = include_hidden;
        self
    }

    /// Skips files and directories that fail to load instead of stopping. Limit errors on the
    /// walk itself and on the total number of documents still stop loading.
    #[must_use]
    pub fn silent_errors(mut self, silent_errors: bool) -> Self {
        self.silent_errors = silent_errors;
        self
    }

    /// Sets what happens to files with an extension that has no loader.
    #[must_use]
    pub fn on_unknown_extension(mut self, unknown: UnknownExtension) -> Self {
        self.unknown = unknown;
        self
    }

    /// Uses `loader` for files with this extension (without the dot, case-insensitive).
    #[must_use]
    pub fn with_loader(mut self, extension: &str, loader: LoaderFactory) -> Self {
        self.loaders.insert(normalize_extension(extension), loader);
        self
    }

    /// Stops loading files with this extension.
    #[must_use]
    pub fn without_loader(mut self, extension: &str) -> Self {
        self.loaders.remove(&normalize_extension(extension));
        self
    }

    /// Sets the limits, which are also passed to every file loader.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Lists the files that would be loaded, in order, without reading them.
    pub fn files(&self) -> Result<Vec<PathBuf>> {
        let matcher = GlobBuilder::new(&self.glob)
            .literal_separator(true)
            .build()
            .map_err(|e| Error::Config(format!("invalid glob {:?}: {e}", self.glob)))?
            .compile_matcher();
        let root_meta = fs::metadata(&self.root).map_err(|source| io_error(&self.root, source))?;
        if !root_meta.is_dir() {
            return Err(Error::Config(format!("{} is not a directory", self.root.display())));
        }
        let mut walk = Walk { loader: self, matcher, files: Vec::new(), entries: 0 };
        walk.run()?;
        let mut files = walk.files;
        files.sort();
        Ok(files.into_iter().map(|relative| self.root.join(relative)).collect())
    }

    fn loader_for(&self, path: &Path) -> Result<Option<Box<dyn DocumentLoader>>> {
        let extension = path.extension().map(|e| normalize_extension(&e.to_string_lossy()));
        let input = Input::Path(path.to_path_buf());
        if let Some(factory) = extension.as_ref().and_then(|e| self.loaders.get(e)) {
            return Ok(Some(factory(input, self.limits)));
        }
        match self.unknown {
            UnknownExtension::Skip => Ok(None),
            UnknownExtension::Text => {
                Ok(Some(Box::new(TextLoader::from_input(input).with_limits(self.limits))))
            }
            UnknownExtension::Error => {
                Err(Error::Config(format!("no loader for {}", path.display())))
            }
        }
    }
}

/// The loader a [`DirectoryLoader`] uses by default for files with this extension (without the
/// dot, case-insensitive), reading `input` with `limits`; `None` when no default loader handles
/// the extension. For loaders that fetch files from elsewhere, such as object stores or Git
/// hosts, and parse the bytes as a directory loader would:
///
/// ```
/// use langchain_document_loaders::{DocumentLoader, Input, Limits, loader_for_extension};
///
/// let input = Input::Bytes { data: b"# Title\n\nBody".to_vec(), name: "s3://b/a.md".into() };
/// let loader = loader_for_extension("md", input, Limits::default()).unwrap();
/// assert_eq!(loader.load().unwrap()[0].metadata["source"], "s3://b/a.md");
/// assert!(loader_for_extension("exe", Input::bytes(Vec::new()), Limits::default()).is_none());
/// ```
pub fn loader_for_extension(
    extension: &str,
    input: Input,
    limits: Limits,
) -> Option<Box<dyn DocumentLoader>> {
    default_loaders().get(&normalize_extension(extension)).map(|factory| factory(input, limits))
}

fn normalize_extension(extension: &str) -> String {
    extension.trim_start_matches('.').to_ascii_lowercase()
}

fn io_error(path: &Path, source: std::io::Error) -> Error {
    Error::Io { path: path.to_path_buf(), source }
}

struct Walk<'a> {
    loader: &'a DirectoryLoader,
    matcher: GlobMatcher,
    files: Vec<PathBuf>,
    entries: usize,
}

impl Walk<'_> {
    fn run(&mut self) -> Result<()> {
        let limits = self.loader.limits;
        // Iterative depth-first walk over (relative path, depth).
        let mut pending = vec![(PathBuf::new(), 0usize)];
        while let Some((relative, depth)) = pending.pop() {
            let directory = self.loader.root.join(&relative);
            let entries = match fs::read_dir(&directory) {
                Ok(entries) => entries,
                Err(_) if self.loader.silent_errors => continue,
                Err(source) => return Err(io_error(&directory, source)),
            };
            for entry in entries {
                self.entries += 1;
                if self.entries > limits.max_entries {
                    return Err(Error::LimitExceeded(format!(
                        "more than {} directory entries under {}",
                        limits.max_entries,
                        self.loader.root.display()
                    )));
                }
                let entry = match entry {
                    Ok(entry) => entry,
                    Err(_) if self.loader.silent_errors => continue,
                    Err(source) => return Err(io_error(&directory, source)),
                };
                let path = entry.path();
                let metadata = match fs::symlink_metadata(&path) {
                    Ok(metadata) => metadata,
                    Err(_) if self.loader.silent_errors => continue,
                    Err(source) => return Err(io_error(&path, source)),
                };
                let name = entry.file_name();
                if !self.loader.include_hidden && is_hidden(&name, &metadata) {
                    continue;
                }
                if is_link(&metadata) {
                    continue;
                }
                let child = relative.join(&name);
                let file_type = metadata.file_type();
                if file_type.is_dir() {
                    if !self.loader.recursive {
                        continue;
                    }
                    if depth + 1 > limits.max_depth {
                        return Err(Error::LimitExceeded(format!(
                            "{} is nested deeper than {} levels",
                            path.display(),
                            limits.max_depth
                        )));
                    }
                    pending.push((child, depth + 1));
                } else if file_type.is_file() && self.matcher.is_match(&child) {
                    self.files.push(child);
                    if self.files.len() > limits.max_files {
                        return Err(Error::LimitExceeded(format!(
                            "more than {} files under {}",
                            limits.max_files,
                            self.loader.root.display()
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

fn is_hidden(name: &std::ffi::OsStr, metadata: &fs::Metadata) -> bool {
    if name.to_string_lossy().starts_with('.') {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_HIDDEN: u32 = 0x2;
        if metadata.file_attributes() & FILE_ATTRIBUTE_HIDDEN != 0 {
            return true;
        }
    }
    #[cfg(not(windows))]
    let _ = metadata;
    false
}

/// Symbolic links and, on Windows, any reparse point (junctions included).
fn is_link(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    let reparse_point = {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
    };
    #[cfg(not(windows))]
    let reparse_point = false;
    metadata.file_type().is_symlink() || reparse_point
}

struct DirectoryDocuments<'a> {
    loader: &'a DirectoryLoader,
    files: std::vec::IntoIter<PathBuf>,
    current: std::vec::IntoIter<Document>,
    count: usize,
    done: bool,
}

impl DirectoryDocuments<'_> {
    fn next_document(&mut self) -> Result<Option<Document>> {
        loop {
            if let Some(document) = self.current.next() {
                self.count += 1;
                self.loader.limits.check_documents(self.count)?;
                return Ok(Some(document));
            }
            let Some(path) = self.files.next() else { return Ok(None) };
            let loaded = self.loader.loader_for(&path).and_then(|loader| match loader {
                Some(loader) => loader.load(),
                None => Ok(Vec::new()),
            });
            match loaded {
                Ok(documents) => self.current = documents.into_iter(),
                Err(_) if self.loader.silent_errors => {}
                Err(error) => return Err(error),
            }
        }
    }
}

impl Iterator for DirectoryDocuments<'_> {
    type Item = Result<Document>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        match self.next_document() {
            Ok(Some(document)) => Some(Ok(document)),
            Ok(None) => {
                self.done = true;
                None
            }
            Err(error) => {
                self.done = true;
                Some(Err(error))
            }
        }
    }
}

impl DocumentLoader for DirectoryLoader {
    fn load(&self) -> Result<Vec<Document>> {
        collect(self.load_iter())
    }

    fn load_iter(&self) -> DocumentIter<'_> {
        match self.files() {
            Ok(files) => Box::new(DirectoryDocuments {
                loader: self,
                files: files.into_iter(),
                current: Vec::new().into_iter(),
                count: 0,
                done: false,
            }),
            Err(error) => Box::new(std::iter::once(Err(error))),
        }
    }
}
