//! The text editor and memory tools over files on disk.

use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::tools::ToolDefinition;
use langchain_core::{AiMessage, Error, Result};
use serde_json::Value;

use super::editor::{self, EditorArgs, Entry, Kind, Rules, Store};
use super::{Settings, Tool, max_characters_builder, paths, settings_builders};
use crate::agents::middleware::{Middleware, ModelRequest, NextModel};
use crate::agents::{AgentTool, ToolOutput, ToolRuntime};

/// Largest file by default: 10 MiB.
const MAX_FILE_SIZE: u64 = 10 << 20;
/// Entries a directory listing looks at, at most.
const MAX_WALK: usize = 10_000;

/// Gives the agent Claude's text editor tool (`str_replace_based_edit_tool`,
/// type [`TEXT_EDITOR_TOOL_TYPE`](super::TEXT_EDITOR_TOOL_TYPE)) over the files
/// of one directory, Python's `FilesystemClaudeTextEditorMiddleware`.
///
/// The model sees the directory as `/`: `/src/main.rs` is `src/main.rs` in it.
/// Commands as for [`StateClaudeTextEditor`](super::StateClaudeTextEditor).
///
/// # Confinement
///
/// Paths with `..`, a leading `~`, `:` (drive letters), control characters or
/// encoded dots are rejected, and so is any path whose nearest existing part
/// resolves, through symbolic links, to somewhere outside the directory.
/// Listings do not follow links. Reads and writes are limited to
/// [`max_file_size`](Self::max_file_size) bytes (10 MiB by default), and only
/// UTF-8 text is read. The checks happen before each operation, so another
/// process that swaps in a link at the same moment can still race them; do not
/// share the directory with untrusted writers.
///
/// The tool changes files without approval. For the `anthropic` provider it is
/// sent as Anthropic's own tool; other providers get a JSON Schema.
#[derive(Debug, Clone)]
pub struct FilesystemClaudeTextEditor {
    settings: Settings,
    root: PathBuf,
}

impl FilesystemClaudeTextEditor {
    /// The tool for the directory `root`, which is created if missing.
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        Ok(Self { settings: Settings::new(Tool::TextEditor, MAX_FILE_SIZE), root: open(root)? })
    }
}

settings_builders!(FilesystemClaudeTextEditor);
max_characters_builder!(FilesystemClaudeTextEditor);

/// Gives the agent Claude's memory tool (`memory`, type
/// [`MEMORY_TOOL_TYPE`](super::MEMORY_TOOL_TYPE)) over the files of one
/// directory, Python's `FilesystemClaudeMemoryMiddleware`, so that the memory
/// outlasts the conversation.
///
/// The model's `/memories/notes.md` is `memories/notes.md` in the directory;
/// only paths below [`MEMORY_ROOT`](super::MEMORY_ROOT) are allowed by
/// default, the memory directory itself cannot be deleted or renamed, and
/// [`MEMORY_SYSTEM_PROMPT`](super::MEMORY_SYSTEM_PROMPT) is added to the system
/// prompt. Confinement as for [`FilesystemClaudeTextEditor`].
#[derive(Debug, Clone)]
pub struct FilesystemClaudeMemory {
    settings: Settings,
    root: PathBuf,
}

impl FilesystemClaudeMemory {
    /// The tool for the directory `root`, which is created if missing.
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        Ok(Self { settings: Settings::new(Tool::Memory, MAX_FILE_SIZE), root: open(root)? })
    }
}

settings_builders!(FilesystemClaudeMemory);

/// Creates the root if needed and resolves it.
fn open(root: impl AsRef<Path>) -> Result<PathBuf> {
    let root = root.as_ref();
    let fail = |e: std::io::Error| {
        Error::Config(format!("cannot open the directory {}: {e}", root.display()))
    };
    std::fs::create_dir_all(root).map_err(fail)?;
    let canonical = root.canonicalize().map_err(fail)?;
    if !canonical.is_dir() {
        return Err(Error::Config(format!("{} is not a directory", root.display())));
    }
    Ok(canonical)
}

fn tool(settings: &Settings, root: &Path) -> Result<Vec<Arc<dyn AgentTool>>> {
    let definition =
        ToolDefinition::of::<EditorArgs>(settings.tool.name(), settings.tool.description())?;
    let tool = FsTool { rules: Arc::new(settings.rules()?), root: Arc::from(root), definition };
    Ok(vec![Arc::new(tool)])
}

#[async_trait]
impl Middleware for FilesystemClaudeTextEditor {
    fn name(&self) -> String {
        "FilesystemClaudeTextEditorMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        tool(&self.settings, &self.root)
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        self.settings.wrap(request, next).await
    }
}

#[async_trait]
impl Middleware for FilesystemClaudeMemory {
    fn name(&self) -> String {
        "FilesystemClaudeMemoryMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        tool(&self.settings, &self.root)
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        self.settings.wrap(request, next).await
    }
}

struct FsTool {
    rules: Arc<Rules>,
    root: Arc<Path>,
    definition: ToolDefinition,
}

#[async_trait]
impl AgentTool for FsTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value, _: ToolRuntime) -> Result<ToolOutput> {
        let args: EditorArgs = serde_json::from_value(args)
            .map_err(|e| Error::InvalidInput(format!("arguments do not match the schema: {e}")))?;
        let (rules, root) = (Arc::clone(&self.rules), Arc::clone(&self.root));
        let ran = tokio::task::spawn_blocking(move || {
            let mut store = FsStore { root: &root };
            editor::run(&mut store, &args, &rules)
        })
        .await
        .map_err(|e| Error::Tool(format!("the file operation stopped: {e}")))?;
        Ok(match ran {
            Ok(text) => ToolOutput::from(text),
            Err(message) => ToolOutput::error(message),
        })
    }
}

/// Files below a resolved root directory.
struct FsStore<'a> {
    root: &'a Path,
}

fn io_error(path: &str, error: &std::io::Error) -> String {
    format!("Error: {path}: {error}")
}

impl FsStore<'_> {
    /// The place of a normal path, checked to stay inside the root.
    fn resolve(&self, path: &str) -> Result<PathBuf, String> {
        let mut real = self.root.to_path_buf();
        real.extend(path.split('/').filter(|part| !part.is_empty()));
        // The nearest part that exists must resolve to inside the root; parts
        // that do not exist yet cannot be links.
        let mut probe = real.clone();
        loop {
            if probe.symlink_metadata().is_ok() {
                let resolved = probe
                    .canonicalize()
                    .map_err(|_| format!("Error: the path {path} cannot be resolved"))?;
                if !resolved.starts_with(self.root) {
                    return Err(format!(
                        "Error: the path {path} leads outside the allowed directory"
                    ));
                }
                return Ok(real);
            }
            if !probe.pop() || !probe.starts_with(self.root) {
                return Err(format!("Error: the path {path} leads outside the allowed directory"));
            }
        }
    }
}

impl Store for FsStore<'_> {
    fn kind(&self, path: &str) -> Result<Kind, String> {
        let real = self.resolve(path)?;
        match std::fs::metadata(&real) {
            Ok(meta) if meta.is_file() => Ok(Kind::File),
            Ok(meta) if meta.is_dir() => Ok(Kind::Dir),
            Ok(_) => Err(format!("Error: {path} is not a regular file or directory")),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(Kind::Missing),
            Err(e) => Err(io_error(path, &e)),
        }
    }

    fn read(&self, path: &str, max: u64) -> Result<String, String> {
        let real = self.resolve(path)?;
        let size = std::fs::metadata(&real).map_err(|e| io_error(path, &e))?.len();
        if size > max {
            return Err(editor::too_large(path, max));
        }
        let mut bytes = Vec::new();
        let file = std::fs::File::open(&real).map_err(|e| io_error(path, &e))?;
        file.take(max.saturating_add(1)).read_to_end(&mut bytes).map_err(|e| io_error(path, &e))?;
        if bytes.len() as u64 > max {
            return Err(editor::too_large(path, max));
        }
        String::from_utf8(bytes).map_err(|_| format!("Error: {path} is not a UTF-8 text file"))
    }

    fn write(&mut self, path: &str, text: &str) -> Result<(), String> {
        let real = self.resolve(path)?;
        if let Some(parent) = real.parent() {
            std::fs::create_dir_all(parent).map_err(|e| io_error(path, &e))?;
        }
        std::fs::write(&real, text).map_err(|e| io_error(path, &e))
    }

    fn walk(&self, dir: &str) -> Result<Vec<Entry>, String> {
        let real = self.resolve(dir)?;
        let mut entries = Vec::new();
        let mut pending = vec![(real, dir.to_owned())];
        while let Some((current, shown)) = pending.pop() {
            let Ok(children) = std::fs::read_dir(&current) else { continue };
            for child in children.flatten() {
                if entries.len() >= MAX_WALK {
                    return Ok(entries);
                }
                // Links are not followed.
                let Ok(kind) = child.file_type() else { continue };
                let name = child.file_name().to_string_lossy().into_owned();
                let path = paths::join(&shown, &name);
                if kind.is_dir() {
                    entries.push(Entry { path: path.clone(), is_dir: true, size: 0 });
                    if !name.starts_with('.') && name != "node_modules" {
                        pending.push((child.path(), path));
                    }
                } else if kind.is_file() {
                    let size = child.metadata().map(|meta| meta.len()).unwrap_or(0);
                    entries.push(Entry { path, is_dir: false, size });
                }
            }
        }
        Ok(entries)
    }

    fn delete(&mut self, path: &str) -> Result<(), String> {
        let real = self.resolve(path)?;
        let meta = real.symlink_metadata().map_err(|e| io_error(path, &e))?;
        let removed = if meta.is_dir() {
            std::fs::remove_dir_all(&real)
        } else {
            std::fs::remove_file(&real)
        };
        removed.map_err(|e| io_error(path, &e))
    }

    fn rename(&mut self, from: &str, to: &str) -> Result<(), String> {
        let (source, target) = (self.resolve(from)?, self.resolve(to)?);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(|e| io_error(to, &e))?;
        }
        std::fs::rename(&source, &target).map_err(|e| io_error(from, &e))
    }
}
