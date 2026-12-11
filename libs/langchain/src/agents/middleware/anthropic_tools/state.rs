//! The text editor and memory tools over files kept in the agent state.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::tools::ToolDefinition;
use langchain_core::{AiMessage, Error, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::editor::{self, EditorArgs, Entry, Kind, Rules, Store};
use super::{
    ClaudeFile, MEMORY_FILES_KEY, Settings, TEXT_EDITOR_FILES_KEY, Tool, max_characters_builder,
    paths, settings_builders,
};
use crate::agents::middleware::{Middleware, ModelRequest, NextModel};
use crate::agents::{AgentState, AgentTool, AgentUpdate, StateSchema, ToolOutput, ToolRuntime};

/// Largest file by default: 1 MiB, since the state is saved with every step.
const MAX_FILE_SIZE: u64 = 1 << 20;

/// Gives the agent Claude's text editor tool (`str_replace_based_edit_tool`,
/// type [`TEXT_EDITOR_TOOL_TYPE`](super::TEXT_EDITOR_TOOL_TYPE)) over files
/// kept in the agent state, under
/// [`TEXT_EDITOR_FILES_KEY`](super::TEXT_EDITOR_FILES_KEY), Python's
/// `StateClaudeTextEditorMiddleware`.
///
/// The commands are `view` (a file with line numbers, or a directory listing),
/// `create`, `str_replace` (the old text must occur exactly once), `insert`,
/// `delete` and `rename`. Files live in the conversation, so they last as long
/// as its checkpoints; nothing touches the disk. Every path is normalized
/// (`/` first, no `.` or repeated `/`) and `..` is rejected; with
/// [`allowed_path_prefixes`](Self::allowed_path_prefixes) only paths below
/// those are allowed. Files are at most 1 MiB by default.
///
/// For the `anthropic` provider the tool is sent as Anthropic's own tool;
/// other providers get a JSON Schema. Parallel calls of one turn each see the
/// files as they were before the turn; changes to different files all apply,
/// and of two changes to one file the later wins.
#[derive(Debug, Clone)]
pub struct StateClaudeTextEditor {
    settings: Settings,
}

impl Default for StateClaudeTextEditor {
    fn default() -> Self {
        Self::new()
    }
}

impl StateClaudeTextEditor {
    /// The tool for any path, with files of at most 1 MiB and no system prompt.
    pub fn new() -> Self {
        // Python's `Annotated[dict[str, FileData], files_reducer]`.
        crate::agents::register_reducer(TEXT_EDITOR_FILES_KEY, files_reducer);
        Self { settings: Settings::new(Tool::TextEditor, MAX_FILE_SIZE) }
    }

    /// The files of an agent, by path.
    pub fn files(state: &AgentState) -> Result<BTreeMap<String, ClaudeFile>> {
        files(state, TEXT_EDITOR_FILES_KEY)
    }
}

settings_builders!(StateClaudeTextEditor);
max_characters_builder!(StateClaudeTextEditor);

/// Gives the agent Claude's memory tool (`memory`, type
/// [`MEMORY_TOOL_TYPE`](super::MEMORY_TOOL_TYPE)) over files kept in the agent
/// state, under [`MEMORY_FILES_KEY`](super::MEMORY_FILES_KEY), Python's
/// `StateClaudeMemoryMiddleware`.
///
/// Like [`StateClaudeTextEditor`], but only paths below
/// [`MEMORY_ROOT`](super::MEMORY_ROOT) (`/memories`) are allowed by default,
/// the memory directory itself cannot be deleted or renamed, and
/// [`MEMORY_SYSTEM_PROMPT`](super::MEMORY_SYSTEM_PROMPT) is added to the system
/// prompt. The memory lasts as long as the conversation's checkpoints; to keep
/// it across conversations use [`FilesystemClaudeMemory`](super::FilesystemClaudeMemory).
#[derive(Debug, Clone)]
pub struct StateClaudeMemory {
    settings: Settings,
}

impl Default for StateClaudeMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl StateClaudeMemory {
    /// The tool for `/memories`, with files of at most 1 MiB and the default
    /// memory prompt.
    pub fn new() -> Self {
        // Python's `Annotated[dict[str, FileData], files_reducer]`.
        crate::agents::register_reducer(MEMORY_FILES_KEY, files_reducer);
        Self { settings: Settings::new(Tool::Memory, MAX_FILE_SIZE) }
    }

    /// The memory files of an agent, by path.
    pub fn files(state: &AgentState) -> Result<BTreeMap<String, ClaudeFile>> {
        files(state, MEMORY_FILES_KEY)
    }
}

settings_builders!(StateClaudeMemory);

/// The files kept under a key of the data.
pub(super) fn files(state: &AgentState, key: &str) -> Result<BTreeMap<String, ClaudeFile>> {
    match state.data.get(key) {
        None | Some(Value::Null) => Ok(BTreeMap::new()),
        Some(value) => serde_json::from_value(value.clone()).map_err(|e| {
            Error::InvalidInput(format!("the state field `{key}` does not hold files: {e}"))
        }),
    }
}

#[derive(Default, Serialize, Deserialize, JsonSchema)]
struct TextEditorState {
    /// Files of the text editor, by path.
    text_editor_files: BTreeMap<String, ClaudeFile>,
}

#[derive(Default, Serialize, Deserialize, JsonSchema)]
struct MemoryState {
    /// Memory files, by path.
    memory_files: BTreeMap<String, ClaudeFile>,
}

fn tool(settings: &Settings, key: &'static str) -> Result<Vec<Arc<dyn AgentTool>>> {
    let definition =
        ToolDefinition::of::<EditorArgs>(settings.tool.name(), settings.tool.description())?;
    Ok(vec![Arc::new(StateTool { rules: settings.rules()?, key, definition })])
}

#[async_trait]
impl Middleware for StateClaudeTextEditor {
    fn name(&self) -> String {
        "StateClaudeTextEditorMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        tool(&self.settings, TEXT_EDITOR_FILES_KEY)
    }

    fn state_schema(&self) -> Result<Option<StateSchema>> {
        StateSchema::of::<TextEditorState>().map(Some)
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
impl Middleware for StateClaudeMemory {
    fn name(&self) -> String {
        "StateClaudeMemoryMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        tool(&self.settings, MEMORY_FILES_KEY)
    }

    fn state_schema(&self) -> Result<Option<StateSchema>> {
        StateSchema::of::<MemoryState>().map(Some)
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        self.settings.wrap(request, next).await
    }
}

struct StateTool {
    rules: Rules,
    key: &'static str,
    definition: ToolDefinition,
}

#[async_trait]
impl AgentTool for StateTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        let args: EditorArgs = serde_json::from_value(args)
            .map_err(|e| Error::InvalidInput(format!("arguments do not match the schema: {e}")))?;
        let mut store = StateStore::new(files(&runtime.state, self.key)?);
        match editor::run(&mut store, &args, &self.rules) {
            Ok(text) if store.changes.is_empty() => Ok(ToolOutput::from(text)),
            Ok(text) => {
                let update =
                    AgentUpdate::default().with_data(self.key, Value::Object(store.changes));
                Ok(ToolOutput::from(text).with_update(update))
            }
            Err(message) => Ok(ToolOutput::error(message)),
        }
    }
}

/// Files of the state, with the changes made to them as an update of the
/// data: a file by path, `null` for a removed one.
struct StateStore {
    files: BTreeMap<String, ClaudeFile>,
    changes: Map<String, Value>,
    now: String,
}

impl StateStore {
    fn new(files: BTreeMap<String, ClaudeFile>) -> Self {
        Self { files, changes: Map::new(), now: super::now() }
    }

    fn put(&mut self, path: String, file: ClaudeFile) -> Result<(), String> {
        let value = serde_json::to_value(&file).map_err(|e| format!("Error: {e}"))?;
        self.changes.insert(path.clone(), value);
        self.files.insert(path, file);
        Ok(())
    }

    fn remove(&mut self, path: &str) {
        self.files.remove(path);
        self.changes.insert(path.to_owned(), Value::Null);
    }

    /// Paths of the files at or below `path`.
    fn below(&self, path: &str) -> Vec<String> {
        self.files.keys().filter(|key| paths::under(key, path)).cloned().collect()
    }
}

impl Store for StateStore {
    fn kind(&self, path: &str) -> Result<Kind, String> {
        Ok(if self.files.contains_key(path) {
            Kind::File
        } else if self.files.keys().any(|key| key != path && paths::under(key, path)) {
            Kind::Dir
        } else {
            Kind::Missing
        })
    }

    fn read(&self, path: &str, max: u64) -> Result<String, String> {
        let file =
            self.files.get(path).ok_or_else(|| format!("Error: The path {path} does not exist"))?;
        let text = file.text();
        if text.len() as u64 > max {
            return Err(editor::too_large(path, max));
        }
        Ok(text)
    }

    fn write(&mut self, path: &str, text: &str) -> Result<(), String> {
        let created_at = match self.files.get(path) {
            Some(old) => old.created_at.clone(),
            None => self.now.clone(),
        };
        let content = text.split('\n').map(str::to_owned).collect();
        let file = ClaudeFile { content, created_at, modified_at: self.now.clone() };
        self.put(path.to_owned(), file)
    }

    fn walk(&self, dir: &str) -> Result<Vec<Entry>, String> {
        let mut entries = Vec::new();
        let mut dirs = BTreeSet::new();
        for (path, file) in
            self.files.iter().filter(|(key, _)| *key != dir && paths::under(key, dir))
        {
            let size = file.content.iter().map(|line| line.len() as u64 + 1).sum::<u64>();
            entries.push(Entry { path: path.clone(), is_dir: false, size: size.saturating_sub(1) });
            let mut above = path.as_str();
            while let Some((parent, _)) = above.rsplit_once('/') {
                if parent.len() <= dir.len() {
                    break;
                }
                dirs.insert(parent.to_owned());
                above = parent;
            }
        }
        entries.extend(dirs.into_iter().map(|path| Entry { path, is_dir: true, size: 0 }));
        Ok(entries)
    }

    fn delete(&mut self, path: &str) -> Result<(), String> {
        for key in self.below(path) {
            self.remove(&key);
        }
        Ok(())
    }

    fn rename(&mut self, from: &str, to: &str) -> Result<(), String> {
        for key in self.below(from) {
            let Some(mut file) = self.files.get(&key).cloned() else { continue };
            file.modified_at = self.now.clone();
            self.remove(&key);
            self.put(format!("{to}{}", &key[from.len()..]), file)?;
        }
        Ok(())
    }
}

/// Python's `files_reducer`: the files written replace those at their paths,
/// `null` deleting one.
fn files_reducer(left: Option<serde_json::Value>, right: serde_json::Value) -> serde_json::Value {
    let mut files = match left {
        Some(serde_json::Value::Object(files)) => files,
        _ => serde_json::Map::new(),
    };
    if let serde_json::Value::Object(right) = right {
        for (path, data) in right {
            if data.is_null() {
                files.remove(&path);
            } else {
                files.insert(path, data);
            }
        }
    }
    serde_json::Value::Object(files)
}
