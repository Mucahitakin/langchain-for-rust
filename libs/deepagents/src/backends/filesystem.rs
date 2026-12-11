//! Files in a directory of the host, Python's `FilesystemBackend`.

use std::io::{ErrorKind, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use base64::Engine;
use cap_std::ambient_authority;
use cap_std::fs::{Dir, OpenOptions};
use langchain::agents::AgentUpdate;
use langchain::{Error, Result};

use super::base::{Backend, Entry, Run};
use super::protocol::{
    DEFAULT_GREP_TIMEOUT, EditResult, FileData, FileInfo, GlobResult, GlobTruncationReason,
    GrepMatch, GrepOptions, GrepResult, LsResult, ReadResult, WriteResult,
};
use super::utils::{
    EMPTY_CONTENT_WARNING, FileType, GlobMatcher, MAX_VIDEO_INPUT_BYTES, casefold,
    check_empty_content, get_backend_read_file_type, local_iso, perform_string_replacement,
    slice_read_response,
};
use crate::VirtualPath;

/// Directory entries visited by one listing.
const MAX_VISITED: usize = 200_000;
/// Python's `_DEFAULT_GLOB_TIMEOUT`.
const GLOB_TIMEOUT: Duration = Duration::from_secs(5);

/// Keeps files in one directory of the host.
///
/// By default, Python's `virtual_mode=True`, paths are virtual paths below
/// the directory, which the backend cannot leave: the directory is opened
/// once and every path is resolved inside it. Links are refused, so that
/// permissions cannot be avoided through another name. Hard links cannot be
/// recognized: do not put any to protected files in the directory.
///
/// [`with_virtual_mode(false)`](Self::with_virtual_mode) is Python's
/// `virtual_mode=False`: absolute paths are host paths, used as they are
/// (on Windows, on the drive of the directory), and listings show host
/// paths. The agent can then reach every file the process can.
///
/// The agent changes real files. Keep secrets out of the directory, and consider
/// requiring approval for writes.
#[derive(Clone)]
pub struct FilesystemBackend {
    root: Arc<Dir>,
    cwd: Arc<PathBuf>,
    virtual_mode: bool,
    max_file_bytes: u64,
}

impl FilesystemBackend {
    /// Opens an existing directory.
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        let cwd = std::fs::canonicalize(root.as_ref())
            .map(strip_verbatim)
            .map_err(|e| Error::Config(format!("cannot open the directory: {e}")))?;
        let dir = Dir::open_ambient_dir(&cwd, ambient_authority())
            .map_err(|e| Error::Config(format!("cannot open the directory: {e}")))?;
        Ok(Self {
            root: Arc::new(dir),
            cwd: Arc::new(cwd),
            virtual_mode: true,
            max_file_bytes: 10 * 1024 * 1024,
        })
    }

    /// Python's `virtual_mode`: `false` gives the agent the host's paths.
    #[must_use]
    pub fn with_virtual_mode(mut self, virtual_mode: bool) -> Self {
        self.virtual_mode = virtual_mode;
        self
    }

    /// Whether paths are virtual, below the directory.
    pub fn virtual_mode(&self) -> bool {
        self.virtual_mode
    }

    /// Sets the largest file `grep` searches, Python's `max_file_size_mb`.
    /// The default is 10 MiB.
    #[must_use]
    pub fn with_max_file_bytes(mut self, bytes: u64) -> Self {
        self.max_file_bytes = bytes;
        self
    }

    /// The host path of a path, for `virtual_mode=False`: Python's
    /// `cwd / path`, which keeps an absolute path (on Windows, on the drive
    /// of the directory).
    fn host(&self, path: &VirtualPath) -> PathBuf {
        self.cwd.join(path.as_str())
    }

    /// How a host path is shown: the host path itself without virtual mode.
    fn display(&self, path: &VirtualPath) -> String {
        if self.virtual_mode { path.to_string() } else { self.host(path).display().to_string() }
    }

    /// Runs file operations on a thread where blocking is allowed.
    async fn run<T: Send + 'static>(
        &self,
        path: &VirtualPath,
        work: impl FnOnce(&Fs, &VirtualPath) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let fs = if self.virtual_mode {
            Fs::Virtual(Arc::clone(&self.root))
        } else {
            Fs::Host(Arc::clone(&self.cwd))
        };
        let path = path.clone();
        tokio::task::spawn_blocking(move || {
            if let Fs::Virtual(root) = &fs {
                check_parts(root, &path)?;
            }
            work(&fs, &path)
        })
        .await
        .map_err(|e| Error::Tool(format!("the file operation failed: {e}")))?
    }

    /// Reads a file, or `None` if it does not exist.
    pub async fn read_raw(&self, path: &VirtualPath) -> Result<Option<Vec<u8>>> {
        self.run(path, |fs, path| fs.read(path, None)).await
    }

    /// Writes a file; fails if it exists and `replace` is false.
    pub async fn write_raw(
        &self,
        path: &VirtualPath,
        content: Vec<u8>,
        replace: bool,
    ) -> Result<()> {
        self.run(path, move |fs, path| fs.write(path, &content, replace)).await
    }

    /// Metadata of what is at a path, without following a last link.
    async fn kind(&self, path: &VirtualPath) -> Result<Option<Kind>> {
        self.run(path, |fs, path| fs.kind(path)).await
    }
}

/// Removes Windows' `\\?\` prefix, which `canonicalize` adds.
fn strip_verbatim(path: PathBuf) -> PathBuf {
    let text = path.to_string_lossy();
    match text.strip_prefix(r"\\?\") {
        Some(rest) if !rest.starts_with("UNC") => PathBuf::from(rest),
        _ => path,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    File,
    Dir,
    Other,
}

/// The two ways of reaching files.
enum Fs {
    /// Inside a directory opened once, Python's `virtual_mode=True`.
    Virtual(Arc<Dir>),
    /// Host paths, relative ones below this directory.
    Host(Arc<PathBuf>),
}

impl Fs {
    fn host(cwd: &Path, path: &VirtualPath) -> PathBuf {
        cwd.join(path.as_str())
    }

    fn kind(&self, path: &VirtualPath) -> Result<Option<Kind>> {
        let found = match self {
            Self::Virtual(_) if path.relative().is_empty() => Ok(Kind::Dir),
            Self::Virtual(root) => root.metadata(path.relative()).map(|m| {
                if m.is_dir() {
                    Kind::Dir
                } else if m.is_file() {
                    Kind::File
                } else {
                    Kind::Other
                }
            }),
            Self::Host(cwd) => std::fs::metadata(Self::host(cwd, path)).map(|m| {
                if m.is_dir() {
                    Kind::Dir
                } else if m.is_file() {
                    Kind::File
                } else {
                    Kind::Other
                }
            }),
        };
        match found {
            Ok(kind) => Ok(Some(kind)),
            Err(e) if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
                Ok(None)
            }
            Err(e) => Err(failed(&e)),
        }
    }

    /// Size and time of change of a file or directory.
    fn stat(&self, path: &VirtualPath) -> Option<(u64, String)> {
        let (len, modified) = match self {
            Self::Virtual(root) => {
                let m = if path.relative().is_empty() {
                    root.dir_metadata().ok()?
                } else {
                    root.metadata(path.relative()).ok()?
                };
                (m.len(), m.modified().ok()?.into_std())
            }
            Self::Host(cwd) => {
                let m = std::fs::metadata(Self::host(cwd, path)).ok()?;
                (m.len(), m.modified().ok()?)
            }
        };
        Some((len, local_iso(modified)))
    }

    fn read(&self, path: &VirtualPath, max: Option<u64>) -> Result<Option<Vec<u8>>> {
        match self.kind(path)? {
            None => return Ok(None),
            Some(Kind::File) => {}
            Some(_) => return Err(Error::Tool("this is not a file".into())),
        }
        let mut file: Box<dyn Read> = match self {
            Self::Virtual(root) => {
                Box::new(root.open(path.relative()).map_err(|e| failed(&e))?.into_std())
            }
            Self::Host(cwd) => {
                Box::new(std::fs::File::open(Self::host(cwd, path)).map_err(|e| failed(&e))?)
            }
        };
        let mut bytes = Vec::new();
        match max {
            Some(max) => {
                file.take(max + 1).read_to_end(&mut bytes).map_err(|e| failed(&e))?;
                if bytes.len() as u64 > max {
                    return Err(Error::Tool(format!("the file is larger than {max} bytes")));
                }
            }
            None => {
                file.read_to_end(&mut bytes).map_err(|e| failed(&e))?;
            }
        }
        Ok(Some(bytes))
    }

    fn write(&self, path: &VirtualPath, content: &[u8], replace: bool) -> Result<()> {
        if path.relative().is_empty() {
            return Err(Error::Tool("the path names no file".into()));
        }
        match self {
            Self::Virtual(root) => {
                if let Some((dir, _)) = path.relative().rsplit_once('/') {
                    root.create_dir_all(dir).map_err(|e| failed(&e))?;
                }
                let mut options = OpenOptions::new();
                options.write(true);
                if replace {
                    options.create(true).truncate(true);
                } else {
                    options.create_new(true);
                }
                let mut file = root.open_with(path.relative(), &options).map_err(|e| failed(&e))?;
                file.write_all(content).map_err(|e| failed(&e))
            }
            Self::Host(cwd) => {
                let target = Self::host(cwd, path);
                if let Some(parent) = target.parent() {
                    std::fs::create_dir_all(parent).map_err(|e| failed(&e))?;
                }
                // Python's `O_NOFOLLOW`: a link in its place is not written through.
                if std::fs::symlink_metadata(&target).is_ok_and(|m| m.is_symlink()) {
                    return Err(Error::Tool("the path is a link, which is not followed".into()));
                }
                let mut options = std::fs::OpenOptions::new();
                options.write(true);
                if replace {
                    options.create(true).truncate(true);
                } else {
                    options.create_new(true);
                }
                let mut file = options.open(target).map_err(|e| failed(&e))?;
                file.write_all(content).map_err(|e| failed(&e))
            }
        }
    }

    fn delete(&self, path: &VirtualPath) -> Result<()> {
        if path.relative().is_empty() {
            return Err(Error::Tool("the top directory cannot be deleted".into()));
        }
        match self {
            Self::Virtual(root) => {
                let found = root.symlink_metadata(path.relative()).map_err(|e| failed(&e))?;
                let result = if found.is_dir() {
                    root.remove_dir_all(path.relative())
                } else {
                    root.remove_file(path.relative())
                };
                result.map_err(|e| failed(&e))
            }
            Self::Host(cwd) => {
                let target = Self::host(cwd, path);
                let found = std::fs::symlink_metadata(&target).map_err(|e| failed(&e))?;
                let result = if found.is_dir() {
                    std::fs::remove_dir_all(&target)
                } else {
                    std::fs::remove_file(&target)
                };
                result.map_err(|e| failed(&e))
            }
        }
    }

    /// Lists a directory in order, without links (in virtual mode) and
    /// names that cannot be used.
    fn children(&self, dir: &VirtualPath) -> Result<Vec<Entry>> {
        let mut found = Vec::new();
        match self {
            Self::Virtual(root) => {
                let entries = match dir.relative() {
                    "" => root.entries(),
                    path => root.read_dir(path),
                };
                let entries = match entries {
                    Ok(entries) => entries,
                    Err(e)
                        if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) =>
                    {
                        return Ok(Vec::new());
                    }
                    Err(e) => return Err(failed(&e)),
                };
                for entry in entries {
                    let entry = entry.map_err(|e| failed(&e))?;
                    let kind = entry.file_type().map_err(|e| failed(&e))?;
                    let path = entry.file_name().to_str().and_then(|name| dir.join(name).ok());
                    if let Some(path) = path.filter(|_| kind.is_dir() || kind.is_file()) {
                        found.push(Entry { path, is_dir: kind.is_dir() });
                    }
                }
            }
            Self::Host(cwd) => {
                let entries = match std::fs::read_dir(Self::host(cwd, dir)) {
                    Ok(entries) => entries,
                    Err(e)
                        if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) =>
                    {
                        return Ok(Vec::new());
                    }
                    Err(e) => return Err(failed(&e)),
                };
                for entry in entries {
                    let entry = entry.map_err(|e| failed(&e))?;
                    // Python's `is_file()` and `is_dir()` follow links.
                    let Ok(meta) = std::fs::metadata(entry.path()) else { continue };
                    let path = entry.file_name().to_str().and_then(|name| dir.join(name).ok());
                    if let Some(path) = path.filter(|_| meta.is_dir() || meta.is_file()) {
                        found.push(Entry { path, is_dir: meta.is_dir() });
                    }
                }
            }
        }
        found.sort();
        Ok(found)
    }

    /// Files below a directory, or the file itself, in order.
    fn walk(
        &self,
        dir: &VirtualPath,
        limit: usize,
        deadline: Option<Instant>,
    ) -> Result<(Vec<VirtualPath>, bool)> {
        if self.kind(dir)? == Some(Kind::File) {
            return Ok((vec![dir.clone()], false));
        }
        let (mut found, mut visited) = (Vec::new(), 0);
        let mut waiting = vec![dir.clone()];
        let mut stopped = false;
        while let Some(dir) = waiting.pop() {
            if deadline.is_some_and(|deadline| Instant::now() > deadline) {
                stopped = true;
                break;
            }
            let entries = self.children(&dir)?;
            visited += entries.len();
            // Reversed, so that the stack returns them in order.
            for entry in entries.into_iter().rev() {
                if entry.is_dir {
                    waiting.push(entry.path);
                } else {
                    found.push(entry.path);
                }
            }
            if visited > MAX_VISITED {
                return Err(Error::Tool("the directory is too large to search".into()));
            }
            if found.len() >= limit {
                break;
            }
        }
        found.sort();
        found.truncate(limit);
        Ok((found, stopped))
    }
}

/// Refuses links and short names, which would be second names for a file.
fn check_parts(root: &Dir, path: &VirtualPath) -> Result<()> {
    let mut so_far = String::new();
    for part in path.relative().split('/').filter(|part| !part.is_empty()) {
        if cfg!(windows) && is_short_name(part) {
            return Err(Error::Tool("names like `NAME~1` are not allowed".into()));
        }
        if !so_far.is_empty() {
            so_far.push('/');
        }
        so_far.push_str(part);
        match root.symlink_metadata(&so_far) {
            Ok(found) if found.is_symlink() => {
                return Err(Error::Tool("the path contains a link, which is not allowed".into()));
            }
            Ok(_) => {}
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(failed(&e)),
        }
    }
    Ok(())
}

fn is_short_name(part: &str) -> bool {
    let stem = part.split('.').next().unwrap_or(part);
    stem.rsplit_once('~')
        .is_some_and(|(_, n)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// Describes an error without host paths.
fn failed(error: &std::io::Error) -> Error {
    Error::Tool(match error.kind() {
        ErrorKind::NotFound => "there is no such file".into(),
        ErrorKind::AlreadyExists => "the file already exists".into(),
        ErrorKind::PermissionDenied => "the system denied access".into(),
        ErrorKind::IsADirectory => "this is a directory".into(),
        // Python maps `NotADirectoryError` to `invalid_path`.
        ErrorKind::NotADirectory => "a part of the path is a file".into(),
        kind => format!("the file operation failed: {kind}"),
    })
}

/// The text of a failed operation.
fn reason(error: Error) -> String {
    match error {
        Error::Tool(message) => message,
        error => error.to_string(),
    }
}

#[async_trait]
impl Backend for FilesystemBackend {
    async fn list(&self, dir: &VirtualPath, _: Run<'_>) -> Result<Vec<Entry>> {
        self.run(dir, |fs, dir| fs.children(dir)).await
    }

    /// Links are refused in virtual mode, so a path has no other name; one
    /// with a link cannot be resolved. Without virtual mode, Python's
    /// `os.path.realpath` without the drive.
    fn real_path(&self, path: &VirtualPath) -> Result<VirtualPath> {
        if !self.virtual_mode {
            let host = self.host(path);
            let Ok(real) = std::fs::canonicalize(&host).map(strip_verbatim) else {
                return Ok(path.clone());
            };
            let parts: Vec<String> = real
                .components()
                .filter_map(|c| match c {
                    Component::Normal(part) => Some(part.to_string_lossy().into_owned()),
                    _ => None,
                })
                .collect();
            return VirtualPath::parse(&format!("/{}", parts.join("/")));
        }
        check_parts(&self.root, path)?;
        Ok(path.clone())
    }

    async fn files(&self, dir: &VirtualPath, limit: usize, _: Run<'_>) -> Result<Vec<VirtualPath>> {
        self.run(dir, move |fs, dir| fs.walk(dir, limit, None).map(|(found, _)| found)).await
    }

    async fn read(&self, path: &VirtualPath, run: Run<'_>) -> Result<Option<String>> {
        let Some(bytes) = self.read_bytes(path, run).await? else { return Ok(None) };
        String::from_utf8(bytes)
            .map(Some)
            .map_err(|_| Error::Tool("this is not a UTF-8 text file".into()))
    }

    async fn read_bytes(&self, path: &VirtualPath, _: Run<'_>) -> Result<Option<Vec<u8>>> {
        self.read_raw(path).await
    }

    async fn write(
        &self,
        path: &VirtualPath,
        content: String,
        replace: bool,
        _: Run<'_>,
    ) -> Result<AgentUpdate> {
        self.write_raw(path, content.into_bytes(), replace).await?;
        Ok(AgentUpdate::default())
    }

    async fn write_bytes(
        &self,
        path: &VirtualPath,
        content: Vec<u8>,
        replace: bool,
        _: Run<'_>,
    ) -> Result<AgentUpdate> {
        self.write_raw(path, content, replace).await?;
        Ok(AgentUpdate::default())
    }

    async fn delete(&self, path: &VirtualPath, _: Run<'_>) -> Result<AgentUpdate> {
        self.run(path, |fs, path| fs.delete(path)).await?;
        Ok(AgentUpdate::default())
    }

    /// Python's `FilesystemBackend.ls`.
    async fn ls(&self, path: &str, _: Run<'_>) -> Result<LsResult> {
        let error = |error: String| LsResult { error: Some(error), entries: None };
        let dir = match VirtualPath::parse(path) {
            Ok(dir) => dir,
            Err(e) => return Ok(error(format!("Cannot list '{path}': {}", reason(e)))),
        };
        match self.kind(&dir).await {
            Ok(None) => return Ok(error(format!("Path '{path}': path_not_found"))),
            Ok(Some(Kind::Dir)) => {}
            Ok(Some(_)) => return Ok(error(format!("Path '{path}': not_a_directory"))),
            Err(e) => return Ok(error(format!("Cannot list '{path}': {}", reason(e)))),
        }
        let this = self.clone();
        let entries = self
            .run(&dir, move |fs, dir| {
                let mut infos = Vec::new();
                for entry in fs.children(dir)? {
                    let shown = this.display(&entry.path);
                    let shown = if entry.is_dir { format!("{shown}/") } else { shown };
                    infos.push(match fs.stat(&entry.path) {
                        Some((size, modified)) => FileInfo::new(
                            shown,
                            entry.is_dir,
                            if entry.is_dir { 0 } else { size },
                            modified,
                        ),
                        None => FileInfo {
                            path: shown,
                            is_dir: Some(entry.is_dir),
                            ..FileInfo::default()
                        },
                    });
                }
                infos.sort_by(|a, b| a.path.cmp(&b.path));
                Ok(infos)
            })
            .await;
        Ok(match entries {
            Ok(entries) => LsResult { error: None, entries: Some(entries) },
            Err(e) => LsResult {
                error: Some(format!("Listing of '{path}' aborted: {}", reason(e))),
                entries: Some(Vec::new()),
            },
        })
    }

    /// Python's `FilesystemBackend.read`: text by lines, other files whole
    /// as base64; videos up to `MAX_VIDEO_INPUT_BYTES`.
    async fn read_file(
        &self,
        path: &str,
        offset: i64,
        limit: i64,
        _: Run<'_>,
    ) -> Result<ReadResult> {
        let file = match VirtualPath::parse(path) {
            Ok(file) => file,
            Err(e) => {
                return Ok(ReadResult::error(format!(
                    "Error reading file '{path}': {}",
                    reason(e)
                )));
            }
        };
        let file_type = get_backend_read_file_type(path);
        if !matches!(self.kind(&file).await, Ok(Some(Kind::File))) {
            return Ok(ReadResult::error(format!("File '{path}' not found")));
        }
        let max = (file_type == FileType::Video).then_some(MAX_VIDEO_INPUT_BYTES);
        let bytes = match self.run(&file, move |fs, file| fs.read(file, max)).await {
            Ok(Some(bytes)) => bytes,
            Ok(None) => return Ok(ReadResult::error(format!("File '{path}' not found"))),
            Err(_) if max.is_some() => {
                return Ok(ReadResult::error(format!(
                    "Video file exceeds maximum input size of {MAX_VIDEO_INPUT_BYTES} bytes"
                )));
            }
            Err(e) => {
                return Ok(ReadResult::error(format!(
                    "Error reading file '{path}': {}",
                    reason(e)
                )));
            }
        };
        if file_type != FileType::Text {
            return Ok(ReadResult::data(FileData {
                content: base64::engine::general_purpose::STANDARD.encode(bytes),
                encoding: "base64".into(),
                created_at: None,
                modified_at: None,
            }));
        }
        let content = match String::from_utf8(bytes) {
            Ok(content) => content,
            Err(e) => {
                return Ok(ReadResult::error(format!(
                    "Error reading file '{path}': 'utf-8' codec can't decode bytes: {}",
                    e.utf8_error()
                )));
            }
        };
        // Python reads text with universal newlines.
        let content = content.replace("\r\n", "\n").replace('\r', "\n");
        let data =
            FileData { content, encoding: "utf-8".into(), created_at: None, modified_at: None };
        if check_empty_content(&data.content).is_some() {
            return Ok(ReadResult::data(FileData {
                content: EMPTY_CONTENT_WARNING.into(),
                ..data
            }));
        }
        Ok(slice_read_response(&data, offset, limit))
    }

    /// Python's `FilesystemBackend.write`.
    async fn write_file(&self, path: &str, content: String, run: Run<'_>) -> Result<WriteResult> {
        let file = match VirtualPath::parse(path) {
            Ok(file) => file,
            Err(e) => {
                return Ok(WriteResult::error(format!(
                    "Error writing file '{path}': {}",
                    reason(e)
                )));
            }
        };
        Ok(match self.write(&file, content, true, run).await {
            Ok(update) => WriteResult::written(path, update),
            Err(e) => WriteResult::error(format!("Error writing file '{path}': {}", reason(e))),
        })
    }

    /// Python's `FilesystemBackend.edit`: line ends of the file and of both
    /// strings become `\n`.
    async fn edit(
        &self,
        path: &str,
        old: &str,
        new: &str,
        replace_all: bool,
        run: Run<'_>,
    ) -> Result<EditResult> {
        let file = match VirtualPath::parse(path) {
            Ok(file) => file,
            Err(e) => {
                return Ok(EditResult::error(format!(
                    "Error editing file '{path}': {}",
                    reason(e)
                )));
            }
        };
        if !matches!(self.kind(&file).await, Ok(Some(Kind::File))) {
            return Ok(EditResult::error(format!("Error: File '{path}' not found")));
        }
        let content = match self.read(&file, run).await {
            Ok(Some(content)) => content.replace("\r\n", "\n").replace('\r', "\n"),
            Ok(None) => return Ok(EditResult::error(format!("Error: File '{path}' not found"))),
            Err(e) => {
                return Ok(EditResult::error(format!(
                    "Error editing file '{path}': {}",
                    reason(e)
                )));
            }
        };
        let lf = |text: &str| text.replace("\r\n", "\n").replace('\r', "\n");
        let (content, occurrences) =
            match perform_string_replacement(&content, &lf(old), &lf(new), replace_all) {
                Ok(done) => done,
                Err(error) => return Ok(EditResult::error(error)),
            };
        Ok(match self.write(&file, content, true, run).await {
            Ok(update) => EditResult {
                error: None,
                path: Some(path.to_owned()),
                occurrences: Some(occurrences),
                update,
            },
            Err(e) => EditResult::error(format!("Error editing file '{path}': {}", reason(e))),
        })
    }

    /// Python's `FilesystemBackend.grep` without ripgrep (`_python_search`):
    /// UTF-8 files up to the size limit, at most `DEFAULT_GREP_TIMEOUT`
    /// seconds.
    async fn grep(
        &self,
        pattern: &str,
        path: Option<&str>,
        glob: Option<&str>,
        options: GrepOptions,
        _: Run<'_>,
    ) -> Result<GrepResult> {
        let matcher = match glob.filter(|glob| !glob.is_empty()).map(GlobMatcher::new).transpose() {
            Ok(matcher) => matcher,
            Err(error) => {
                return Ok(GrepResult {
                    error: Some(error),
                    matches: Some(Vec::new()),
                    truncated: false,
                });
            }
        };
        let Ok(base) = VirtualPath::parse(path.unwrap_or("/")) else {
            return Ok(GrepResult { matches: Some(Vec::new()), ..GrepResult::default() });
        };
        let this = self.clone();
        let pattern = pattern.to_owned();
        let max_size = self.max_file_bytes;
        self.run(&base, move |fs, base| {
            let deadline = Instant::now() + Duration::from_secs(DEFAULT_GREP_TIMEOUT);
            let (files, root) = match fs.kind(base)? {
                None => {
                    return Ok(GrepResult { matches: Some(Vec::new()), ..GrepResult::default() });
                }
                Some(Kind::File) => {
                    let parent = base.as_str().rsplit_once('/').map_or("/", |(dir, _)| dir);
                    (vec![base.clone()], VirtualPath::parse(parent)?)
                }
                Some(_) => (fs.walk(base, usize::MAX, Some(deadline))?.0, base.clone()),
            };
            let needle = if options.ignore_case { casefold(&pattern) } else { pattern.clone() };
            let mut matches = Vec::new();
            let mut errors = Vec::new();
            for file in files {
                if Instant::now() > deadline {
                    return Ok(GrepResult { error: None, matches: Some(matches), truncated: true });
                }
                let relative =
                    file.within(&root).map(|p| p.relative().to_owned()).unwrap_or_default();
                if matcher.as_ref().is_some_and(|m| !m.is_match(&relative)) {
                    continue;
                }
                if fs.stat(&file).is_none_or(|(size, _)| size > max_size) {
                    continue;
                }
                let shown = this.display(&file);
                let bytes = match fs.read(&file, None) {
                    Ok(Some(bytes)) => bytes,
                    Ok(None) => continue,
                    Err(e) => {
                        errors.push(format!("- {shown}: {}", reason(e)));
                        continue;
                    }
                };
                let Ok(text) = String::from_utf8(bytes) else { continue };
                let text = text.replace("\r\n", "\n").replace('\r', "\n");
                for (number, line) in text.split_inclusive('\n').enumerate() {
                    let found = if options.ignore_case {
                        casefold(line).contains(&needle)
                    } else {
                        line.contains(&needle)
                    };
                    if !found {
                        continue;
                    }
                    if options.max_count.is_some_and(|max| matches.len() >= max) {
                        let error = (!errors.is_empty()).then(|| {
                            format!(
                                "One or more files could not be fully searched:\n{}",
                                errors.join("\n")
                            )
                        });
                        return Ok(GrepResult { error, matches: Some(matches), truncated: true });
                    }
                    matches.push(GrepMatch::new(
                        shown.clone(),
                        number + 1,
                        line.trim_end_matches('\n'),
                    ));
                }
            }
            let error = (!errors.is_empty()).then(|| {
                format!("One or more files could not be fully searched:\n{}", errors.join("\n"))
            });
            Ok(GrepResult { error, matches: Some(matches), truncated: false })
        })
        .await
    }

    /// Python's `FilesystemBackend.glob`: files by path, at most five
    /// seconds of walking.
    async fn glob(&self, pattern: &str, path: Option<&str>, _: Run<'_>) -> Result<GlobResult> {
        let matcher = match GlobMatcher::new(pattern) {
            Ok(matcher) => matcher,
            Err(error) => return Ok(GlobResult { error: Some(error), ..GlobResult::default() }),
        };
        let shown = path.unwrap_or("<default>").to_owned();
        let dir = match VirtualPath::parse(path.unwrap_or("/")) {
            Ok(dir) => dir,
            Err(e) => {
                return Ok(GlobResult {
                    error: Some(format!("Error globbing path '{shown}': {}", reason(e))),
                    matches: Some(Vec::new()),
                    ..GlobResult::default()
                });
            }
        };
        let this = self.clone();
        let result = self
            .run(&dir, move |fs, dir| {
                if fs.kind(dir)? != Some(Kind::Dir) {
                    return Ok((Vec::new(), false));
                }
                let (files, stopped) =
                    fs.walk(dir, usize::MAX, Some(Instant::now() + GLOB_TIMEOUT))?;
                let mut infos: Vec<FileInfo> = files
                    .into_iter()
                    .filter(|file| {
                        file.within(dir).is_some_and(|inner| matcher.is_match(inner.relative()))
                    })
                    .map(|file| match fs.stat(&file) {
                        Some((size, modified)) => {
                            FileInfo::new(this.display(&file), false, size, modified)
                        }
                        None => FileInfo {
                            path: this.display(&file),
                            is_dir: Some(false),
                            ..FileInfo::default()
                        },
                    })
                    .collect();
                infos.sort_by(|a, b| a.path.cmp(&b.path));
                Ok((infos, stopped))
            })
            .await;
        Ok(match result {
            Ok((matches, truncated)) => GlobResult {
                error: None,
                matches: Some(matches),
                truncated,
                truncation_reason: truncated.then_some(GlobTruncationReason::Budget),
            },
            Err(e) => GlobResult {
                error: Some(format!("Glob of '{shown}' aborted partway: {}", reason(e))),
                matches: Some(Vec::new()),
                ..GlobResult::default()
            },
        })
    }
}
