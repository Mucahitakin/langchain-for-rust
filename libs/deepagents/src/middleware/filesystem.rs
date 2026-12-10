//! Tools for files and commands.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use langchain::agents::middleware::{Hook, Middleware, ModelRequest, NextModel};
use langchain::agents::{AgentState, AgentTool, AgentUpdate, ToolOutput, ToolRuntime};
use langchain::tools::ToolDefinition;
use langchain::{AiMessage, ContentBlock, Error, Message, Result};
use langgraph::Context;
use schemars::JsonSchema;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use super::blobs::{self, Cache};
use super::files::{Delete, EditFile, GlobFiles, Grep, IMAGES, Ls, ReadFile, WriteFile};
use crate::backends::{Backend, Run};
use crate::{Access, Operation, Permissions, VirtualPath};

/// Longest time limit the model may ask for, in seconds.
const MAX_TIMEOUT: u64 = 3600;

/// What the file tools work on.
#[derive(Clone)]
pub struct FileTools {
    pub(super) backend: Arc<dyn Backend>,
    pub(super) permissions: Arc<Permissions>,
    pub(super) offload_binary: bool,
}

impl FileTools {
    /// Uses a backend without restrictions. If it is a
    /// [`SandboxBackend`](crate::backends::SandboxBackend), the `execute` tool
    /// is added as well.
    pub fn new(backend: Arc<dyn Backend>) -> Self {
        Self { backend, permissions: Arc::default(), offload_binary: false }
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
        // Python's file tools answer the model with error text.
        ToolOutput::answer_tool_errors(match self.kind {
            Kind::Ls => tools.ls(parse::<Ls>(args)?, run).await,
            Kind::ReadFile => tools.read_file(parse::<ReadFile>(args)?, run).await,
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
        Self { tools, cache: Cache::default() }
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

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        let mut all = vec![
            (Kind::Ls, ToolDefinition::of::<Ls>("ls", "Lists a directory.")?),
            (
                Kind::ReadFile,
                ToolDefinition::of::<ReadFile>(
                    "read_file",
                    "Reads a text file with line numbers, or shows an image (PNG, JPEG, GIF, \
                     WebP, HEIC), audio (WAV, MP3, AIFF, AAC, OGG, FLAC), or video (MP4, MPEG, \
                     MOV, AVI, FLV, WebM, WMV, 3GPP).",
                )?,
            ),
            (
                Kind::WriteFile,
                ToolDefinition::of::<WriteFile>(
                    "write_file",
                    "Writes content to a file. Creates the file if it does not exist; replaces \
                     it entirely if it does.",
                )?,
            ),
            (
                Kind::EditFile,
                ToolDefinition::of::<EditFile>("edit_file", "Replaces exact text in a file.")?,
            ),
            (
                Kind::Delete,
                ToolDefinition::of::<Delete>("delete", "Deletes a file or a whole directory.")?,
            ),
            (Kind::Glob, ToolDefinition::of::<GlobFiles>("glob", "Finds files by their path.")?),
            (Kind::Grep, ToolDefinition::of::<Grep>("grep", "Finds text in files.")?),
        ];
        if self.tools.has_execute() {
            let description = if self.tools.needs_approval(Kind::Execute, &Value::Null) {
                "Runs a shell command after a person approved it."
            } else {
                "Runs a shell command in the sandbox."
            };
            all.push((Kind::Execute, ToolDefinition::of::<Execute>("execute", description)?));
        }
        let tool = |(kind, definition)| {
            Arc::new(FileTool { kind, definition, tools: self.tools.clone() }) as Arc<dyn AgentTool>
        };
        Ok(all.into_iter().map(tool).collect())
    }

    /// Shows media read by `read_file`, after all tool results of the turn,
    /// where every provider accepts a user message. Moves media of user
    /// messages to `/blobs` if asked to.
    async fn before_model(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        let mut update = AgentUpdate::default();
        if self.tools.offload_binary {
            let run = Run { state, context };
            let backend = &*self.tools.backend;
            update.replace_messages = self.cache.offload(backend, &state.messages, run).await;
        }
        let media = state.data.get(IMAGES).and_then(Value::as_object);
        if let Some(media) = media.filter(|media| !media.is_empty()) {
            let mut content = vec![ContentBlock::text("Files read with read_file:")];
            let mut done = serde_json::Map::new();
            for (key, item) in media {
                let field = |name: &str| item.get(name).and_then(Value::as_str);
                let media_type = field("media_type").unwrap_or_default();
                content.push(ContentBlock::text(field("path").unwrap_or_default()));
                content.push(match (field("blob"), field("data")) {
                    (Some(blob), _) => blobs::reference(blob, media_type),
                    (None, data) => blobs::inline(media_type, data.unwrap_or_default().to_owned()),
                });
                done.insert(key.clone(), Value::Null);
            }
            update.messages.push(Message::human_blocks(content));
            update = update.with_data(IMAGES, Value::Object(done));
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

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        // Like Python, no tool-usage prose: the tools describe themselves.
        let state = Arc::clone(&request.state);
        let run = Run { state: &state, context: &request.context };
        self.cache.restore(&*self.tools.backend, &mut request.chat.messages, run).await;
        next.run(request).await
    }
}
