//! What the file tools do.

use std::fmt::Write;

use base64::Engine;
use langchain::agents::{AgentUpdate, ToolOutput};
use langchain::{Error, Result};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::FileTools;
use crate::backends::Run;
use crate::permissions::glob;
use crate::{Access, Operation, VirtualPath};

/// Output of one call; below the size at which results are moved to a file.
const MAX_OUTPUT: usize = 60_000;
/// Longest line shown.
const MAX_LINE: usize = 5_000;
/// Files looked at by one search.
const MAX_FILES: usize = 50_000;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Ls {
    /// Directory.
    #[serde(default = "root")]
    path: String,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct ReadFile {
    /// File to read.
    file_path: String,
    /// Lines to skip.
    #[serde(default)]
    offset: usize,
    /// Most lines to return.
    #[serde(default = "lines")]
    limit: usize,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct WriteFile {
    /// File to create. Missing directories are created.
    file_path: String,
    /// The whole content.
    content: String,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct EditFile {
    /// File to change.
    file_path: String,
    /// Exact text to replace, without line numbers. It must occur once unless
    /// `replace_all` is set.
    old_string: String,
    /// Text to put there.
    new_string: String,
    /// Replace every occurrence.
    #[serde(default)]
    replace_all: bool,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Delete {
    /// File or directory.
    file_path: String,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct GlobFiles {
    /// Pattern such as `**/*.rs`, relative to `path`.
    pattern: String,
    /// Directory to search.
    #[serde(default = "root")]
    path: String,
}

#[derive(Default, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum GrepOutput {
    #[default]
    FilesWithMatches,
    Content,
    Count,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Grep {
    /// Text to find, taken literally.
    pattern: String,
    /// Directory or file to search.
    #[serde(default = "root")]
    path: String,
    /// Only search files whose path below `path` matches, such as `**/*.rs`.
    #[serde(default)]
    glob: Option<String>,
    /// File names, matching lines with numbers, or numbers of matching lines.
    #[serde(default)]
    output_mode: GrepOutput,
}

fn root() -> String {
    "/".into()
}

fn lines() -> usize {
    2000
}

/// Collects lines up to the size limit.
#[derive(Default)]
struct Page(String);

impl Page {
    /// Returns whether the line still fitted.
    fn push(&mut self, line: &str) -> bool {
        if self.0.len() + line.len() > MAX_OUTPUT {
            return false;
        }
        self.0.push_str(line);
        self.0.push('\n');
        true
    }

    fn finish(self, complete: bool, empty: &str) -> String {
        match (self.0.is_empty(), complete) {
            (true, true) => empty.to_owned(),
            (_, true) => self.0,
            (_, false) => self.0 + "[more results left out; search more narrowly]",
        }
    }
}

fn shorten(line: &str) -> String {
    if line.len() <= MAX_LINE {
        return line.to_owned();
    }
    format!("{} [line truncated]", &line[..line.floor_char_boundary(MAX_LINE)])
}

impl FileTools {
    fn allowed(&self, operation: Operation, path: &VirtualPath) -> bool {
        self.permissions.check(operation, path) == Access::Allow
    }

    /// Calls that need approval were approved before they got here.
    fn refuse_denied(&self, operation: Operation, path: &VirtualPath) -> Result<()> {
        match self.permissions.check(operation, path) {
            Access::Deny => Err(Error::Tool(format!("access to {path} is not permitted"))),
            Access::Allow | Access::Ask => Ok(()),
        }
    }

    async fn existing(&self, path: &VirtualPath, run: Run<'_>) -> Result<String> {
        let content = self.backend.read(path, run).await?;
        content.ok_or_else(|| Error::Tool(format!("there is no file {path}")))
    }

    pub(super) async fn ls(&self, args: Ls, run: Run<'_>) -> Result<ToolOutput> {
        let dir = VirtualPath::parse(&args.path)?;
        let mut page = Page::default();
        let mut entries = self.backend.list(&dir, run).await?.into_iter();
        let complete = entries
            .by_ref()
            .filter(|entry| self.allowed(Operation::Read, &entry.path))
            .all(|entry| {
                page.push(&format!("{}{}", entry.path, if entry.is_dir { "/" } else { "" }))
            });
        Ok(page.finish(complete, "no files").into())
    }

    pub(super) async fn read_file(&self, args: ReadFile, run: Run<'_>) -> Result<ToolOutput> {
        let path = VirtualPath::parse(&args.file_path)?;
        self.refuse_denied(Operation::Read, &path)?;
        if let Some(media_type) = media_type(&path) {
            return self.read_media(&path, media_type, run).await;
        }
        #[cfg(feature = "pdf")]
        let content = if path.as_str().to_ascii_lowercase().ends_with(".pdf") {
            self.read_pdf(&path, run).await?
        } else {
            self.existing(&path, run).await?
        };
        #[cfg(not(feature = "pdf"))]
        let content = self.existing(&path, run).await?;
        if content.is_empty() {
            return Ok("the file is empty".to_owned().into());
        }
        let mut lines = content.lines().enumerate().skip(args.offset).peekable();
        if lines.peek().is_none() {
            return Err(Error::Tool("the file has fewer lines than `offset`".into()));
        }
        let mut page = Page::default();
        for _ in 0..args.limit {
            let Some((number, line)) = lines.peek() else { break };
            if !page.push(&format!("{:>6}\t{}", number + 1, shorten(line))) {
                break;
            }
            lines.next();
        }
        let mut text = page.0;
        if let Some((next, _)) = lines.peek() {
            let _ = write!(text, "[more lines follow; continue with offset {next}]");
        }
        Ok(text.into())
    }

    /// The text of each page, under a line that names the page. Layout is lost.
    #[cfg(feature = "pdf")]
    async fn read_pdf(&self, path: &VirtualPath, run: Run<'_>) -> Result<String> {
        use langchain_document_loaders::{PdfLoader, load_async};
        let bytes = self.backend.read_bytes(path, run).await?;
        let bytes = bytes.ok_or_else(|| Error::Tool(format!("there is no file {path}")))?;
        let pages = load_async(PdfLoader::from_bytes(bytes))
            .await
            .map_err(|e| Error::Tool(format!("the PDF could not be read: {e}")))?;
        let mut text = String::new();
        for (number, page) in pages.iter().enumerate() {
            let _ = writeln!(text, "--- page {} ---", number + 1);
            let _ = writeln!(text, "{}", page.page_content.trim_end());
        }
        Ok(text)
    }

    /// Images, audio, and video are shown to the model in a message after the
    /// tool results, because tool results are text for most providers.
    async fn read_media(
        &self,
        path: &VirtualPath,
        media_type: &'static str,
        run: Run<'_>,
    ) -> Result<ToolOutput> {
        let task_id = run.context.task_id().to_owned();
        let bytes = self.backend.read_bytes(path, run).await?;
        let bytes = bytes.ok_or_else(|| Error::Tool(format!("there is no file {path}")))?;
        let image = sniffed(media_type);
        let max = if image { MAX_IMAGE_BYTES } else { MAX_MEDIA_BYTES };
        if bytes.len() > max {
            return Err(Error::Tool(format!("such files may be at most {max} bytes")));
        }
        // For common images the content decides, not the name.
        let media_type = if image {
            sniff_image(&bytes).ok_or_else(|| {
                Error::Tool("the file is not a PNG, JPEG, GIF, or WebP image".into())
            })?
        } else {
            media_type
        };
        let mut entry = serde_json::json!({ "path": path.as_str(), "media_type": media_type });
        let blob = if self.offload_binary {
            super::blobs::store(&*self.backend, bytes.clone(), run).await
        } else {
            None
        };
        match blob {
            Some(blob) => entry["blob"] = Value::String(blob),
            None => {
                entry["data"] = base64::engine::general_purpose::STANDARD.encode(&bytes).into();
            }
        }
        let media = serde_json::Map::from_iter([(task_id, entry)]);
        let update = AgentUpdate::default().with_data(IMAGES, Value::Object(media));
        let what = if media_type.starts_with("image/") { "image" } else { "file" };
        Ok(ToolOutput::from(format!(
            "the {what} {path} ({media_type}) is shown in the next message"
        ))
        .with_update(update))
    }
    pub(super) async fn write_file(&self, args: WriteFile, run: Run<'_>) -> Result<ToolOutput> {
        let path = file(&args.file_path)?;
        self.refuse_denied(Operation::Write, &path)?;
        let update = self.backend.write(&path, args.content, false, run).await?;
        Ok(ToolOutput::from(format!("created {path}")).with_update(update))
    }

    pub(super) async fn edit_file(&self, args: EditFile, run: Run<'_>) -> Result<ToolOutput> {
        let path = file(&args.file_path)?;
        // The outcome of an edit reveals content.
        self.refuse_denied(Operation::Read, &path)?;
        self.refuse_denied(Operation::Write, &path)?;
        if args.old_string.is_empty() || args.old_string == args.new_string {
            return Err(Error::Tool("`old_string` is empty or the same as `new_string`".into()));
        }
        let content = self.existing(&path, run).await?;
        let count = content.matches(&args.old_string).count();
        match count {
            0 => return Err(Error::Tool("`old_string` does not occur in the file".into())),
            2.. if !args.replace_all => {
                return Err(Error::Tool(format!(
                    "`old_string` occurs {count} times; include more text or set `replace_all`"
                )));
            }
            _ => {}
        }
        let content = content.replace(&args.old_string, &args.new_string);
        let update = self.backend.write(&path, content, true, run).await?;
        Ok(ToolOutput::from(format!("replaced {count} in {path}")).with_update(update))
    }

    pub(super) async fn delete(&self, args: Delete, run: Run<'_>) -> Result<ToolOutput> {
        let path = file(&args.file_path)?;
        self.refuse_denied(Operation::Write, &path)?;
        // Approval covers the path that was shown, not everything below it.
        let files = self.backend.files(&path, MAX_FILES, run).await?;
        let below = files.iter().filter(|file| **file != path);
        if files.len() >= MAX_FILES
            || below.into_iter().any(|file| !self.allowed(Operation::Write, file))
        {
            return Err(Error::Tool("the directory is too large or has protected files".into()));
        }
        let update = self.backend.delete(&path, run).await?;
        Ok(ToolOutput::from(format!("deleted {path}")).with_update(update))
    }

    /// Readable files below a directory, filtered by a pattern.
    async fn find(
        &self,
        dir: &VirtualPath,
        pattern: Option<&str>,
        run: Run<'_>,
    ) -> Result<Vec<VirtualPath>> {
        let pattern = match pattern {
            Some(pattern) => {
                let absolute = format!("/{}", pattern.trim_start_matches('/'));
                Some(glob(&absolute, false)?.compile_matcher())
            }
            None => None,
        };
        let matches = |file: &VirtualPath| {
            pattern.as_ref().is_none_or(|pattern| {
                file.within(dir).is_some_and(|inner| pattern.is_match(inner.as_str()))
            })
        };
        let mut files = self.backend.files(dir, MAX_FILES, run).await?;
        files.retain(|file| self.allowed(Operation::Read, file) && matches(file));
        Ok(files)
    }

    pub(super) async fn glob_files(&self, args: GlobFiles, run: Run<'_>) -> Result<ToolOutput> {
        let dir = VirtualPath::parse(&args.path)?;
        let files = self.find(&dir, Some(&args.pattern), run).await?;
        let mut page = Page::default();
        let complete = files.iter().all(|file| page.push(file.as_str()));
        Ok(page.finish(complete, "no files match").into())
    }

    pub(super) async fn grep(&self, args: Grep, run: Run<'_>) -> Result<ToolOutput> {
        if args.pattern.is_empty() {
            return Err(Error::Tool("`pattern` is empty".into()));
        }
        let dir = VirtualPath::parse(&args.path)?;
        let mut page = Page::default();
        let mut complete = true;
        'files: for file in self.find(&dir, args.glob.as_deref(), run).await? {
            // Files that are not text or too large are skipped.
            let content = match self.backend.read(&file, run).await {
                Ok(Some(content)) if content.contains(&args.pattern) => content,
                Ok(_) | Err(Error::Tool(_)) => continue,
                Err(error) => return Err(error),
            };
            let lines =
                content.lines().enumerate().filter(|(_, line)| line.contains(&args.pattern));
            match args.output_mode {
                GrepOutput::FilesWithMatches => complete = page.push(file.as_str()),
                GrepOutput::Count => complete = page.push(&format!("{file}: {}", lines.count())),
                GrepOutput::Content => {
                    for (number, line) in lines {
                        complete = page.push(&format!("{file}:{}: {}", number + 1, shorten(line)));
                        if !complete {
                            break 'files;
                        }
                    }
                }
            }
            if !complete {
                break;
            }
        }
        Ok(page.finish(complete, "no matches").into())
    }
}

/// A path that can be a file.
fn file(path: &str) -> Result<VirtualPath> {
    let path = VirtualPath::parse(path)?;
    if path == VirtualPath::root() {
        return Err(Error::Tool("the path names no file".into()));
    }
    Ok(path)
}

/// Data field holding media read in this turn until the model sees them.
pub(crate) const IMAGES: &str = "images";
const MAX_IMAGE_BYTES: usize = 5 * 1024 * 1024;
const MAX_MEDIA_BYTES: usize = 20 * 1024 * 1024;

/// Media type of a file that `read_file` shows instead of reading as text.
fn media_type(path: &VirtualPath) -> Option<&'static str> {
    let name = path.as_str().to_ascii_lowercase();
    let extension = name.rsplit_once('.')?.1.to_owned();
    Some(match extension.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "heic" => "image/heic",
        "heif" => "image/heif",
        "wav" => "audio/wav",
        "mp3" => "audio/mpeg",
        "aiff" => "audio/aiff",
        "aac" => "audio/aac",
        "ogg" => "audio/ogg",
        "flac" => "audio/flac",
        "mp4" => "video/mp4",
        "mpeg" | "mpg" => "video/mpeg",
        "mov" => "video/quicktime",
        "avi" => "video/x-msvideo",
        "flv" => "video/x-flv",
        "webm" => "video/webm",
        "wmv" => "video/x-ms-wmv",
        "3gp" | "3gpp" => "video/3gpp",
        _ => return None,
    })
}

/// Whether the type is recognized from the content.
fn sniffed(media_type: &str) -> bool {
    matches!(media_type, "image/png" | "image/jpeg" | "image/gif" | "image/webp")
}

fn sniff_image(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        Some("image/png")
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}
