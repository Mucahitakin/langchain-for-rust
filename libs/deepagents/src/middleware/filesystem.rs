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

const PROMPT: &str = "You have a file system. Paths are absolute and start with `/`. Read a file \
    before you edit it, and prefer editing to rewriting. Keep notes and long intermediate results \
    in files instead of repeating them.";

const EXECUTE_PROMPT: &str = "`execute` runs shell commands. Its paths are those of the machine it \
    runs on, which can differ from the paths of the file tools.";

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
    /// files under `/blobs/<sha256>` instead of in the saved conversation. The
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

    fn needs_approval(&self, kind: Kind, args: &Value) -> bool {
        let operations: &[Operation] = match kind {
            Kind::Execute => {
                let sandbox = self.backend.as_sandbox();
                return sandbox.is_none_or(|sandbox| sandbox.commands_need_approval());
            }
            Kind::Ls | Kind::Glob | Kind::Grep => return false,
            Kind::ReadFile => &[Operation::Read],
            Kind::WriteFile | Kind::Delete => &[Operation::Write],
            Kind::EditFile => &[Operation::Read, Operation::Write],
        };
        // Calls with an unusable path fail later, without doing anything.
        path_argument(args).is_some_and(|path| {
            let access = |operation: &Operation| self.permissions.check(*operation, &path);
            operations.iter().any(|operation| access(operation) == Access::Ask)
        })
    }
}

fn path_argument(args: &Value) -> Option<VirtualPath> {
    VirtualPath::parse(args.get("file_path")?.as_str()?).ok()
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
    /// Longest time the command may take, in seconds. The sandbox has a default.
    #[serde(default)]
    timeout: Option<u64>,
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
        match self.kind {
            Kind::Ls => tools.ls(parse::<Ls>(args)?, run).await,
            Kind::ReadFile => tools.read_file(parse::<ReadFile>(args)?, run).await,
            Kind::WriteFile => tools.write_file(parse::<WriteFile>(args)?, run).await,
            Kind::EditFile => tools.edit_file(parse::<EditFile>(args)?, run).await,
            Kind::Delete => tools.delete(parse::<Delete>(args)?, run).await,
            Kind::Glob => tools.glob_files(parse::<GlobFiles>(args)?, run).await,
            Kind::Grep => tools.grep(parse::<Grep>(args)?, run).await,
            Kind::Execute => {
                let args: Execute = parse(args)?;
                let sandbox = tools.backend.as_sandbox();
                let sandbox = sandbox.ok_or_else(|| Error::Tool("not available".into()))?;
                let timeout =
                    args.timeout.map(|secs| Duration::from_secs(secs.clamp(1, MAX_TIMEOUT)));
                let result = sandbox.execute(&args.command, timeout).await?;
                let code = result.exit_code.map_or("none".into(), |code| code.to_string());
                let mut content = result.output.trim_end().to_owned();
                if result.truncated {
                    content.push_str("\n[output truncated]");
                }
                content.push_str(&format!("\n[exit code: {code}]"));
                let is_error = result.exit_code != Some(0);
                Ok(ToolOutput { content, is_error, ..Default::default() })
            }
        }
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
                    "Creates a file. Fails if it exists; use `edit_file` then.",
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
            // Compared without case, because some file systems ignore it.
            let path = path_argument(&call.args).map(|path| path.as_str().to_lowercase());
            if let Some(path) = path.filter(|_| writes)
                && !changed.insert(path)
            {
                let reason = "not run: only one change per file is possible at a time";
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
        request.system.push(PROMPT.into());
        if self.tools.has_execute() {
            request.system.push(EXECUTE_PROMPT.into());
        }
        let state = Arc::clone(&request.state);
        let run = Run { state: &state, context: &request.context };
        self.cache.restore(&*self.tools.backend, &mut request.chat.messages, run).await;
        next.run(request).await
    }
}
