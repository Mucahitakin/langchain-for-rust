//! Tools for files and commands.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use langchain::agents::middleware::{
    ExtendedModelResponse, Hook, Middleware, ModelRequest, NextModel,
};
use langchain::agents::{AgentState, AgentTool, AgentUpdate, ToolOutput, ToolRuntime};
use langchain::tools::ToolDefinition;
use langchain::{Error, ModelErrorKind, Result};
use langgraph::Context;
use schemars::JsonSchema;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use super::blobs::Cache;
use super::files::{
    DEFAULT_READ_LIMIT, Delete, EditFile, GlobFiles, Grep, Ls, ReadFile, ReadVideoFile, WriteFile,
};
use super::video::{
    VideoDecoder, move_media_results_after_tool_results, replace_rejected_file_content,
};
use crate::backends::{Backend, Run};
use crate::{Access, Operation, Permissions, VirtualPath};

/// Longest time limit the model may ask for, in seconds.
const MAX_TIMEOUT: u64 = 3600;

/// Python's `LIST_FILES_TOOL_DESCRIPTION`.
pub const LIST_FILES_TOOL_DESCRIPTION: &str = "Lists all files in a directory.

This is useful for exploring the filesystem and finding the right file to read or edit.
You should almost ALWAYS use this tool before using the read_file or edit_file tools.";

/// Python's `_IMAGE_PDF_PAGINATION_BULLET`.
const IMAGE_PDF_PAGINATION_BULLET: &str =
    "- For images and PDFs, pagination via `offset`/`limit` is text-only - supply `file_path` only";

/// Python's `_READ_FILE_TOOL_DESCRIPTION_TEMPLATE`.
fn read_file_description(first_line: &str, multimodal_bullets: &str) -> String {
    format!(
        "Reads a file from the filesystem. Assume any path the user provides is valid; reading a missing file returns an error.

Usage:
- {first_line}.
- A status header, `@@ field | field | ... @@`, sits above the file content, and every line after it is verbatim file content. When content is truncated, there may be an explanation before the header. Never include the header when editing.
- Speculatively batch multiple `read_file` calls in one response when several files may be useful.
- An empty file returns a system-reminder warning in place of contents.
- Large tool results may be offloaded to a file; the tool message gives the path. Read that path here, paging with `offset`/`limit`.
- Images (`.png`, `.jpg`, etc.), audio, video, and PDFs return multimodal content blocks (https://docs.langchain.com/oss/python/langchain/messages#multimodal).
{multimodal_bullets}
- Always read a file before editing it."
    )
}

/// Python's `READ_FILE_TOOL_DESCRIPTION`.
pub fn read_file_tool_description() -> String {
    read_file_description(
        &format!(
            "By default, it reads up to {DEFAULT_READ_LIMIT} lines starting from the beginning of the file"
        ),
        IMAGE_PDF_PAGINATION_BULLET,
    )
}

/// Python's `READ_FILE_VIDEO_TOOL_DESCRIPTION`.
pub fn read_file_video_tool_description() -> String {
    read_file_description(
        &format!(
            "For text files, by default it reads up to {DEFAULT_READ_LIMIT} lines starting from the beginning of the file"
        ),
        &format!(
            "{IMAGE_PDF_PAGINATION_BULLET}\n- For videos, `offset`/`limit` are interpreted as seconds (default window {DEFAULT_READ_LIMIT} s; sampled at a fixed rate). Use smaller windows when you need more temporal detail."
        ),
    )
}

/// Python's `EDIT_FILE_TOOL_DESCRIPTION`.
pub const EDIT_FILE_TOOL_DESCRIPTION: &str = "Performs exact string replacements in files.

Usage:
- You must read the file before editing.
- Preserve the exact source indentation from the read output, and never include the read status header in old_string or new_string.
- Prefer editing an existing file over creating a new one.
- Only use emojis if the user explicitly requests it.";

/// Python's `WRITE_FILE_TOOL_DESCRIPTION`.
pub const WRITE_FILE_TOOL_DESCRIPTION: &str = "Writes content to a file. Creates the file if it does not exist; replaces it entirely if it does.

Usage:
- Use this tool when you intend to create a new file or replace the whole file. You do not need to read the file first.
- Prefer to edit existing files (with the edit_file tool) over creating new ones when possible.
";

/// Python's `DELETE_TOOL_DESCRIPTION`.
pub const DELETE_TOOL_DESCRIPTION: &str = "Deletes a file or directory from the filesystem.

Usage:
- Permanently removes the file or directory at the given absolute path.
- Deleting a directory removes it and everything inside it, recursively. Prefer
  deleting a directory in one call over deleting each file individually.
- This cannot be undone, so only delete paths you are sure are no longer needed.
";

/// Python's `GLOB_TOOL_DESCRIPTION`.
pub const GLOB_TOOL_DESCRIPTION: &str = "Find files matching a glob pattern, returning absolute paths.

Supports `*` (any characters within a path segment), `**` (any directories), `?` (single character), `[abc]` (one character from a set), and `{a,b}` (alternatives), e.g. `*.py`, `src/**/*.py`, `*.{yml,yaml}`.

A pattern without `/` matches the file name at any depth under the search root (`*.py` matches `src/app/main.py`). A pattern containing `/` matches the search-root-relative path (`src/**/*.py`). A leading `/` anchors to the search root (`/*.py` matches only top-level Python files).

Leading-dot names are only matched when the pattern segment itself starts with `.` (use `.env`, or `.github/**/*.yml`). Because `**` will not descend into dot-directories, the bare form `*.yml` is *broader* than `**/*.yml` and is usually what you want.";

/// Python's `_GREP_TOOL_DESCRIPTION_TEMPLATE`.
fn grep_description(execute_fallback: &str) -> String {
    format!(
        "Search for a LITERAL text pattern across files (NOT regex).

The pattern is matched verbatim: regex metacharacters are ordinary characters, not operators. To match any of several strings, run a separate grep for each; `grep(pattern=\"foo|bar\")` searches for the literal text \"foo|bar\", and `.*` or `\\.` match those characters literally.{execute_fallback}

Returns matching files or content per `output_mode`. Offloaded large tool results live under the artifacts root (`/large_tool_results/` by default); grep that directory to search them when you do not know the exact path."
    )
}

/// Python's `GREP_TOOL_DESCRIPTION`, for agents with the `execute` tool.
pub fn grep_tool_description() -> String {
    grep_description(
        "\n- If you genuinely need regex, use the execute tool with `rg '<regex>'` instead.",
    )
}

/// Python's `_GREP_TOOL_DESCRIPTION_WITHOUT_EXECUTE`.
pub fn grep_tool_description_without_execute() -> String {
    grep_description("")
}

/// Python's `EXECUTE_TOOL_DESCRIPTION`.
pub const EXECUTE_TOOL_DESCRIPTION: &str = "Executes a shell command in an isolated sandbox and returns combined stdout/stderr with the exit code (truncated if very large).

Usage:
- Quote paths containing spaces (e.g. cd \"/path/with spaces\").
- Chain commands with ';' or '&&' (use '&&' when a command depends on the previous); do not use newlines except inside quoted strings.
- Use absolute paths and avoid `cd` so the working directory stays stable; use the optional timeout to override the default.
- You MUST avoid using search commands like find and grep. Instead use the grep, glob tools to search. Use read_file rather than cat/head/tail.
    - execute(command=\"find . -name '*.py'\")  # Use glob tool instead
    - execute(command=\"grep -r 'pattern' .\")  # Use grep tool instead";

/// What the file tools work on.
#[derive(Clone)]
pub struct FileTools {
    pub(super) backend: Arc<dyn Backend>,
    pub(super) permissions: Arc<Permissions>,
    pub(super) offload_binary: bool,
    /// Python's `tool_token_limit_before_evict`, which also bounds `read_file`.
    pub(super) token_limit: Option<usize>,
    /// Python's `grep_max_count`.
    pub(super) grep_max_count: Option<usize>,
    /// Decodes videos for `read_file`; Python's `[video]` extra.
    pub(super) video: Option<Arc<dyn VideoDecoder>>,
    /// Python's `custom_tool_descriptions`.
    descriptions: HashMap<String, String>,
}

impl FileTools {
    /// Uses a backend without restrictions. If it is a
    /// [`SandboxBackend`](crate::backends::SandboxBackend), the `execute` tool
    /// is added as well.
    pub fn new(backend: Arc<dyn Backend>) -> Self {
        crate::backends::register_files_channel();
        Self {
            backend,
            permissions: Arc::default(),
            offload_binary: false,
            token_limit: Some(20_000),
            grep_max_count: Some(1000),
            // Python decodes videos when its `[video]` extra is installed.
            video: super::FfmpegDecoder::detect()
                .map(|decoder| Arc::new(decoder) as Arc<dyn VideoDecoder>),
            descriptions: HashMap::new(),
        }
    }

    /// Python's `tool_token_limit_before_evict` as far as `read_file` uses
    /// it: longer reads are cut at about four characters per token. `None`
    /// turns that off. The default is 20,000.
    #[must_use]
    pub fn with_read_token_limit(mut self, tokens: Option<usize>) -> Self {
        self.token_limit = tokens;
        self
    }

    /// Python's `grep_max_count`: the default cap on matches of one `grep`
    /// call, `None` for none. The default is 1,000.
    pub fn with_grep_max_count(mut self, max_count: Option<usize>) -> Result<Self> {
        if max_count == Some(0) {
            return Err(Error::Config("grep_max_count must be positive or None, got 0".into()));
        }
        self.grep_max_count = max_count;
        Ok(self)
    }

    /// Lets `read_file` sample frames of videos with this decoder, as Python
    /// does with its `[video]` extra; see [`VideoDecoder`]. The default is
    /// [`FfmpegDecoder`](super::FfmpegDecoder) when `ffmpeg` and `ffprobe`
    /// are installed.
    #[must_use]
    pub fn with_video_decoder(mut self, decoder: Arc<dyn VideoDecoder>) -> Self {
        self.video = Some(decoder);
        self
    }

    /// Returns videos whole, as Python does without its `[video]` extra.
    #[must_use]
    pub fn without_video_decoder(mut self) -> Self {
        self.video = None;
        self
    }

    /// Python's `custom_tool_descriptions`: replaces the description of a
    /// tool.
    #[must_use]
    pub fn with_tool_description(
        mut self,
        tool: impl Into<String>,
        description: impl Into<String>,
    ) -> Self {
        self.descriptions.insert(tool.into(), description.into());
        self
    }

    fn description(&self, tool: &str, default: impl FnOnce() -> String) -> String {
        self.descriptions.get(tool).cloned().unwrap_or_else(default)
    }

    /// Restricts the file tools.
    #[must_use]
    pub fn with_permissions(mut self, permissions: Permissions) -> Self {
        self.permissions = Arc::new(permissions);
        self
    }

    /// Keeps media that `read_file` shows, and media in user messages, in
    /// files under `/blobs/<sha256>` (below the backend's artifacts root)
    /// instead of in the saved conversation. The
    /// model still gets the content: it is put back before each model call.
    ///
    /// It has no effect when `/blobs` is kept in the agent's state, as with a
    /// [`StateBackend`](crate::backends::StateBackend). Earlier checkpoints
    /// still hold media from before, and `/blobs` must stay available as long
    /// as conversations that use it are resumed.
    #[must_use]
    pub fn with_offload_binary_content(mut self) -> Self {
        self.offload_binary = true;
        self
    }

    fn has_execute(&self) -> bool {
        self.backend.as_sandbox().is_some()
    }

    /// Python's `_candidate_paths`: the path and the name it resolves to,
    /// or nothing when it cannot be resolved.
    fn candidate_paths(&self, path: &VirtualPath) -> Vec<VirtualPath> {
        match self.backend.real_path(path) {
            Ok(real) => vec![path.clone(), real],
            Err(_) => Vec::new(),
        }
    }

    /// Python's `_FS_TOOL_PATH_ARGS` with the `when` predicates of
    /// `_build_interrupt_on_from_permissions`.
    fn needs_approval(&self, kind: Kind, args: &Value) -> bool {
        let (operation, scope) = match kind {
            Kind::Execute => {
                let sandbox = self.backend.as_sandbox();
                return sandbox.is_none_or(|sandbox| sandbox.commands_need_approval());
            }
            Kind::Ls | Kind::Grep => (Operation::Read, Scope::Bulk { pattern: None }),
            Kind::Glob => (Operation::Read, Scope::Bulk { pattern: Some("pattern") }),
            Kind::Delete => (Operation::Write, Scope::Bulk { pattern: None }),
            Kind::ReadFile => (Operation::Read, Scope::Exact),
            Kind::WriteFile | Kind::EditFile => (Operation::Write, Scope::Exact),
        };
        let path_arg = match kind {
            Kind::Ls | Kind::Glob | Kind::Grep => "path",
            _ => "file_path",
        };
        match scope {
            // Python's `_make_exact_when_predicate`: the first rule that
            // matches asks. Calls with an unusable path fail later, without
            // doing anything.
            // Both the path and the name it resolves to count.
            Scope::Exact => {
                let Some(path) = args
                    .get(path_arg)
                    .and_then(Value::as_str)
                    .and_then(|p| VirtualPath::parse(p).ok())
                else {
                    return false;
                };
                let decisions: Vec<Access> = self
                    .candidate_paths(&path)
                    .iter()
                    .map(|path| self.permissions.check(operation, path))
                    .collect();
                decisions.contains(&Access::Ask) && !decisions.contains(&Access::Deny)
            }
            // Python's `_make_bulk_when_predicate`: the call may reach
            // anything below its path, so it asks when that subtree and an
            // asking rule's overlap. Without a path it cannot be localized
            // and asks whenever a rule may; another value is malformed.
            Scope::Bulk { pattern } => {
                if !self.permissions.may_ask(operation) {
                    return false;
                }
                let path = match args.get(path_arg) {
                    None | Some(Value::Null) => return true,
                    Some(Value::String(path)) => path,
                    Some(_) => return false,
                };
                let Ok(path) = VirtualPath::parse(path) else { return false };
                let candidates = self.candidate_paths(&path);
                if candidates.iter().any(|path| self.permissions.asks_within(operation, path)) {
                    return true;
                }
                // `glob`'s pattern can lead away from the path.
                pattern
                    .and_then(|name| args.get(name))
                    .and_then(Value::as_str)
                    .is_some_and(|pattern| self.permissions.pattern_may_ask(operation, pattern))
            }
        }
    }
}

impl FileTools {
    /// Python's `execute` tool: the result is a success whatever the exit code,
    /// with the status and truncation notes of `_format_execute_output`.
    async fn execute(&self, args: Execute) -> Result<ToolOutput> {
        if let Some(timeout) = args.timeout {
            if timeout < 0 {
                return Ok(ToolOutput::error(format!(
                    "Error: timeout must be non-negative, got {timeout}."
                )));
            }
            if timeout.unsigned_abs() > MAX_TIMEOUT {
                return Ok(ToolOutput::error(format!(
                    "Error: timeout {timeout}s exceeds maximum allowed ({MAX_TIMEOUT}s)."
                )));
            }
        }
        let Some(sandbox) = self.backend.as_sandbox() else {
            return Ok(ToolOutput::error(
                "Error: Execution not available. This agent's backend does not support command \
                 execution (SandboxBackendProtocol). To use the execute tool, provide a backend \
                 that implements SandboxBackendProtocol.",
            ));
        };
        let timeout = args.timeout.map(|secs| Duration::from_secs(secs.unsigned_abs()));
        let response = match sandbox.execute(&args.command, timeout).await {
            Ok(response) => response,
            Err(Error::InvalidInput(message)) => {
                return Ok(ToolOutput::error(format!("Error: Invalid parameter. {message}")));
            }
            Err(error) => return Err(error),
        };
        let mut artifact = serde_json::Map::new();
        artifact.insert("truncated".into(), Value::Bool(response.truncated));
        if let Some(code) = response.exit_code {
            artifact.insert("exit_code".into(), code.into());
        }
        Ok(ToolOutput {
            content: format_execute_output(&response),
            artifact: Some(Value::Object(artifact)),
            ..ToolOutput::default()
        })
    }
}

/// Python's `FilesystemMiddleware._format_execute_output`.
fn format_execute_output(response: &crate::execute::ExecuteResponse) -> String {
    let mut content = response.output.clone();
    if let Some(code) = response.exit_code {
        let status = if code == 0 { "succeeded" } else { "failed" };
        content.push_str(&format!("\n[Command {status} with exit code {code}]"));
    }
    if response.truncated {
        content.push_str("\n[Output was truncated due to size limits]");
    }
    content
}

fn path_argument(args: &Value) -> Option<VirtualPath> {
    VirtualPath::parse(args.get("file_path")?.as_str()?).ok()
}

/// Python's `ToolScope`.
#[derive(Debug, Clone, Copy)]
enum Scope {
    /// The call works on the path it names.
    Exact,
    /// The call may reach anything below the path it names; `pattern` names
    /// an argument that can lead elsewhere.
    Bulk { pattern: Option<&'static str> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Ls,
    ReadFile,
    WriteFile,
    EditFile,
    Delete,
    Glob,
    Grep,
    Execute,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Execute {
    /// Shell command.
    command: String,
    /// Optional timeout in seconds for this command. Overrides the default timeout.
    #[serde(default)]
    timeout: Option<i64>,
}

struct FileTool {
    kind: Kind,
    definition: ToolDefinition,
    tools: FileTools,
}

fn parse<T: DeserializeOwned>(args: Value) -> Result<T> {
    serde_json::from_value(args)
        .map_err(|e| Error::InvalidInput(format!("arguments do not match the schema: {e}")))
}

#[async_trait]
impl AgentTool for FileTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    fn requires_approval(&self, args: &Value) -> bool {
        self.tools.needs_approval(self.kind, args)
    }

    fn unbounded(&self) -> bool {
        self.kind == Kind::Execute
    }

    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        let run = Run { state: &runtime.state, context: &runtime.context };
        let tools = &self.tools;
        let call_id = runtime.call_id.as_str();
        // Python's file tools answer the model with error text.
        ToolOutput::answer_tool_errors(match self.kind {
            Kind::Ls => tools.ls(parse::<Ls>(args)?, run).await,
            Kind::ReadFile if tools.video.is_some() => {
                let args = parse::<ReadVideoFile>(args)?;
                tools.read_file(args.into(), call_id, run).await
            }
            Kind::ReadFile => tools.read_file(parse::<ReadFile>(args)?, call_id, run).await,
            Kind::WriteFile => tools.write_file(parse::<WriteFile>(args)?, run).await,
            Kind::EditFile => tools.edit_file(parse::<EditFile>(args)?, run).await,
            Kind::Delete => tools.delete(parse::<Delete>(args)?, run).await,
            Kind::Glob => tools.glob_files(parse::<GlobFiles>(args)?, run).await,
            Kind::Grep => tools.grep(parse::<Grep>(args)?, run).await,
            Kind::Execute => tools.execute(parse(args)?).await,
        })
    }
}

/// Gives an agent tools for files and, if the backend is a sandbox, commands.
#[derive(Clone)]
pub struct Filesystem {
    tools: FileTools,
    cache: Cache,
}

impl Filesystem {
    /// Creates the middleware.
    pub fn new(tools: FileTools) -> Self {
        crate::backends::register_files_channel();
        Self { tools, cache: Cache::default() }
    }

    /// The rules of its file tools.
    pub(crate) fn permissions(&self) -> &Permissions {
        &self.tools.permissions
    }

    /// Python's `_with_permissions`: a copy with these rules.
    pub(crate) fn with_permissions(&self, permissions: Permissions) -> Self {
        let mut copy = self.clone();
        copy.tools.permissions = Arc::new(permissions);
        copy
    }
}

#[async_trait]
impl Middleware for Filesystem {
    fn name(&self) -> String {
        "FilesystemMiddleware".into()
    }

    fn hooks(&self) -> langchain::agents::middleware::Hooks {
        langchain::agents::middleware::Hooks::NONE.with_before_model().with_after_model()
    }

    /// Python's `FilesystemState`: `files`, kept in a `DeltaChannel`.
    fn state_schema(&self) -> Result<Option<langchain::agents::StateSchema>> {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {crate::backends::FILES: {"type": "object"}},
        });
        Ok(Some(langchain::agents::StateSchema::from_json_schema(schema)?))
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        let tools = &self.tools;
        let execute = tools.has_execute();
        let read_file = if tools.video.is_some() {
            let description = tools.description("read_file", read_file_video_tool_description);
            ToolDefinition::of::<ReadVideoFile>("read_file", description)?
        } else {
            let description = tools.description("read_file", read_file_tool_description);
            ToolDefinition::of::<ReadFile>("read_file", description)?
        };
        let text = |name: &str, text: &str| tools.description(name, || text.to_owned());
        let grep = tools.description("grep", || {
            if execute { grep_tool_description() } else { grep_tool_description_without_execute() }
        });
        let mut all = vec![
            (Kind::Ls, ToolDefinition::of::<Ls>("ls", text("ls", LIST_FILES_TOOL_DESCRIPTION))?),
            (Kind::ReadFile, read_file),
            (
                Kind::WriteFile,
                ToolDefinition::of::<WriteFile>(
                    "write_file",
                    text("write_file", WRITE_FILE_TOOL_DESCRIPTION),
                )?,
            ),
            (
                Kind::EditFile,
                ToolDefinition::of::<EditFile>(
                    "edit_file",
                    text("edit_file", EDIT_FILE_TOOL_DESCRIPTION),
                )?,
            ),
            (
                Kind::Delete,
                ToolDefinition::of::<Delete>("delete", text("delete", DELETE_TOOL_DESCRIPTION))?,
            ),
            (
                Kind::Glob,
                ToolDefinition::of::<GlobFiles>("glob", text("glob", GLOB_TOOL_DESCRIPTION))?,
            ),
            (Kind::Grep, ToolDefinition::of::<Grep>("grep", grep)?),
        ];
        if execute {
            let description = text("execute", EXECUTE_TOOL_DESCRIPTION);
            all.push((Kind::Execute, ToolDefinition::of::<Execute>("execute", description)?));
        }
        let tool = |(kind, definition)| {
            Arc::new(FileTool { kind, definition, tools: self.tools.clone() }) as Arc<dyn AgentTool>
        };
        Ok(all.into_iter().map(tool).collect())
    }

    /// Moves media of user and tool messages to `/blobs` if asked to.
    async fn before_model(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        let mut update = AgentUpdate::default();
        if self.tools.offload_binary {
            let run = Run { state, context };
            let backend = &*self.tools.backend;
            update.replace_messages = self.cache.offload(backend, &state.messages, run).await;
        }
        Ok(Hook::from(update))
    }

    /// Tools of one reply run at the same time, so two changes to one file would
    /// overwrite each other.
    async fn after_model(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        let mut changed = HashSet::new();
        let mut deny = BTreeMap::new();
        let calls = state.last_reply().into_iter().flat_map(|reply| reply.tool_calls());
        for call in calls {
            let writes = matches!(&*call.name, "write_file" | "edit_file" | "delete");
            // Compared as Python's `validate_path` results are.
            let path = path_argument(&call.args).map(|path| path.as_str().to_owned());
            if let Some(path) = path.filter(|_| writes)
                && !changed.insert(path)
            {
                // Python's `_parallel_file_mutation_error`.
                let reason = "Error: parallel file mutations to the same path are not allowed.";
                deny.insert(call.id.clone(), reason.to_owned());
            }
        }
        Ok(Hook { deny, ..Hook::default() })
    }

    /// Python's `wrap_model_call`: frames of videos follow the tool
    /// results, stored media is put back, and when the provider rejects the
    /// request (HTTP 400) media read since the last reply are replaced with
    /// a notice, in the request and in the state, and the call is repeated.
    async fn wrap_model_call_extended(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<ExtendedModelResponse> {
        // Like Python, no tool-usage prose: the tools describe themselves.
        let messages = std::mem::take(&mut request.chat.messages);
        request.chat.messages = move_media_results_after_tool_results(messages);
        let state = Arc::clone(&request.state);
        let run = Run { state: &state, context: &request.context };
        self.cache.restore(&*self.tools.backend, &mut request.chat.messages, run).await;
        match next.call(request.clone()).await {
            Err(error) if error.model_error_kind() == Some(ModelErrorKind::InvalidRequest) => {
                let Some(messages) = replace_rejected_file_content(&request.chat.messages) else {
                    return Err(error);
                };
                let replacements: Vec<_> = messages
                    .iter()
                    .zip(&request.chat.messages)
                    .filter(|(new, old)| new != old)
                    .map(|(new, _)| new.clone())
                    .collect();
                request.chat.messages = messages;
                let response = next.call(request).await?;
                let update = AgentUpdate { messages: replacements, ..AgentUpdate::default() };
                Ok(ExtendedModelResponse::new(response, update))
            }
            other => other.map(ExtendedModelResponse::from),
        }
    }
}
