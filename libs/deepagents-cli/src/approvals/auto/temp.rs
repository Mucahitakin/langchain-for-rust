//! The managed scratch files of Python's `AutoModeHITLMiddleware`:
//! `create_temp_artifact`, `delete_temp_artifact`, and the protection of
//! their paths from the generic file tools (`_managed_temp_rejection`).

use std::io::Write;
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use langchain::agents::{AgentState, AgentTool, AgentUpdate, ToolOutput, ToolRuntime};
use langchain::tools::ToolDefinition;
use langchain_core::{Error, Result};
use serde_json::{Value, json};

use super::context::{latest_turn_id, trusted_thread_key};
use super::state::{
    TEMP_ARTIFACT_PREFIX, TEMP_ARTIFACT_STATE_KEY, TempArtifact, TempArtifactMutation,
    active_temp_artifacts,
};

/// The description of `create_temp_artifact`, Python's docstring.
pub const CREATE_TEMP_ARTIFACT_DESCRIPTION: &str = "Create a private OS-temp text file for this \
request.\n\nUse this instead of `write_file` when a command needs a temporary input\nfile, such as \
a pull-request body passed with `--body-file`. Dcode chooses\nand exclusively allocates the path; \
callers cannot select or overwrite one.";

/// The description of `delete_temp_artifact`, Python's docstring.
pub const DELETE_TEMP_ARTIFACT_DESCRIPTION: &str =
    "Delete one exact OS-temp artifact created for this request.";

/// The identity of an open file, Python's `(st_dev, st_ino)` of its
/// `os.fstat`: on Windows the volume serial number and the NTFS file index,
/// as CPython reads them with `GetFileInformationByHandle`.
///
/// # Errors
///
/// When the file cannot be queried.
pub fn file_identity(file: &std::fs::File) -> std::io::Result<(u64, u64)> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let metadata = file.metadata()?;
        Ok((metadata.dev(), metadata.ino()))
    }
    #[cfg(windows)]
    {
        let information = winapi_util::file::information(file)?;
        Ok((information.volume_serial_number(), information.file_index()))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = file;
        Err(std::io::Error::other("file identity is unsupported on this platform"))
    }
}

/// [`file_identity`] of the file at `path`, Python's `os.stat`.
///
/// # Errors
///
/// When the file cannot be opened or queried.
pub fn path_identity(path: &Path) -> std::io::Result<(u64, u64)> {
    file_identity(&std::fs::File::open(path)?)
}

/// Python's `_TEMP_ARTIFACT_SUFFIX_RE` with `fullmatch`: empty, or a dot,
/// an alphanumeric, and up to 31 of `[A-Za-z0-9._-]`.
fn valid_suffix(suffix: &str) -> bool {
    if suffix.is_empty() {
        return true;
    }
    let mut chars = suffix.chars();
    if chars.next() != Some('.') {
        return false;
    }
    let Some(first) = chars.next() else { return false };
    if !first.is_ascii_alphanumeric() {
        return false;
    }
    let rest: Vec<char> = chars.collect();
    rest.len() <= 31
        && rest.iter().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// Python's `tempfile` name characters.
fn random_name() -> String {
    const CHARS: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789_";
    let mut bytes = [0_u8; 8];
    let _ = getrandom::fill(&mut bytes);
    bytes.iter().map(|b| char::from(CHARS[usize::from(*b) % CHARS.len()])).collect()
}

/// Python's `_allocate_temp_artifact`: an exclusively created file in the
/// OS temp directory holding `content`.
fn allocate_temp_artifact(
    content: &str,
    suffix: &str,
    thread_key: &str,
    turn_id: &str,
    tool_call_id: &str,
) -> std::io::Result<TempArtifact> {
    let root = crate::mcp::trust::abspath(&std::env::temp_dir());
    let (mut file, path) = loop {
        let path = root.join(format!("{TEMP_ARTIFACT_PREFIX}{}{suffix}", random_name()));
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        match options.open(&path) {
            Ok(file) => break (file, path),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    };
    let result = (|| {
        file.write_all(content.as_bytes())?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(std::io::Error::other("temporary artifact is not a regular file"));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if metadata.permissions().mode() & 0o077 != 0 {
                return Err(std::io::Error::other("temporary artifact permissions are too broad"));
            }
        }
        let (file_device, file_inode) = file_identity(&file)?;
        Ok(TempArtifact {
            allocation_id: crate::goal::notice::uuid4_hex(),
            file_path: path.to_string_lossy().into_owned(),
            thread_key: thread_key.to_owned(),
            turn_id: turn_id.to_owned(),
            created_by_tool_call_id: tool_call_id.to_owned(),
            file_device,
            file_inode,
        })
    })();
    drop(file);
    if result.is_err() {
        let _ = std::fs::remove_file(&path);
    }
    result
}

/// Python's `_delete_temp_artifact_file`: removes the file only when it is
/// still the one allocated.
fn delete_temp_artifact_file(artifact: &TempArtifact) -> std::io::Result<()> {
    let path = Path::new(&artifact.file_path);
    let named = path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with(TEMP_ARTIFACT_PREFIX));
    if !named {
        return Err(std::io::Error::other("temporary artifact provenance is invalid"));
    }
    let metadata = std::fs::symlink_metadata(path)?;
    if !metadata.is_file() || path_identity(path)? != (artifact.file_device, artifact.file_inode) {
        return Err(std::io::Error::other("temporary artifact identity changed"));
    }
    std::fs::remove_file(path)
}

/// Python's `str()` of an `OSError`: `[Errno N] text: 'path'` cannot be
/// reproduced, so the error's own text.
fn os_error_text(error: &std::io::Error) -> String {
    error.to_string()
}

/// Python's `_temp_artifact_tool_context`: the trusted thread, turn and
/// call of a run.
fn tool_context(runtime: &ToolRuntime) -> std::result::Result<(String, String, String), String> {
    let thread_key = trusted_thread_key(&runtime.context);
    let turn_id = latest_turn_id(&runtime.state.messages);
    match (thread_key, turn_id, runtime.call_id.is_empty()) {
        (Some(thread_key), Some(turn_id), false) => {
            Ok((thread_key, turn_id, runtime.call_id.clone()))
        }
        _ => Err("trusted thread, turn, and tool-call identity are required".into()),
    }
}

fn string_arg(args: &Value, name: &str, default: Option<&str>) -> Result<String> {
    match args.get(name) {
        Some(Value::String(text)) => Ok(text.clone()),
        None if default.is_some() => Ok(default.unwrap_or_default().to_owned()),
        _ => Err(Error::InvalidInput(format!(
            "arguments do not match the schema: {name} must be a string"
        ))),
    }
}

/// `create_temp_artifact`.
pub struct CreateTempArtifact {
    definition: ToolDefinition,
}

impl Default for CreateTempArtifact {
    fn default() -> Self {
        Self {
            definition: ToolDefinition {
                name: "create_temp_artifact".into(),
                description: CREATE_TEMP_ARTIFACT_DESCRIPTION.into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "content": {
                            "description": "UTF-8 text to write once to the scratch file.",
                            "type": "string",
                        },
                        "suffix": {
                            "default": "",
                            "description": "Optional short extension such as `.md`.",
                            "type": "string",
                        },
                    },
                    "required": ["content"],
                }),
            },
        }
    }
}

#[async_trait]
impl AgentTool for CreateTempArtifact {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        let content = string_arg(&args, "content", None)?;
        let suffix = string_arg(&args, "suffix", Some(""))?;
        let allocated = tool_context(&runtime).and_then(|(thread_key, turn_id, call_id)| {
            if !valid_suffix(&suffix) {
                return Err("suffix must be empty or a short extension such as .md".to_owned());
            }
            allocate_temp_artifact(&content, &suffix, &thread_key, &turn_id, &call_id)
                .map_err(|e| os_error_text(&e))
        });
        let artifact = match allocated {
            Ok(artifact) => artifact,
            Err(error) => {
                return Ok(ToolOutput::error(format!(
                    "Could not create a temporary artifact: {error}"
                )));
            }
        };
        let mutation = TempArtifactMutation {
            allocation_id: artifact.allocation_id.clone(),
            artifact: Some(artifact.clone()),
        };
        let mut output = ToolOutput::from(format!(
            "Created current-request temporary artifact at {}",
            artifact.file_path
        ));
        output.update = AgentUpdate::default().with_data(
            TEMP_ARTIFACT_STATE_KEY,
            json!({artifact.file_path.clone(): mutation.to_value()}),
        );
        Ok(output)
    }
}

/// `delete_temp_artifact`.
pub struct DeleteTempArtifact {
    definition: ToolDefinition,
}

impl Default for DeleteTempArtifact {
    fn default() -> Self {
        Self {
            definition: ToolDefinition {
                name: "delete_temp_artifact".into(),
                description: DELETE_TEMP_ARTIFACT_DESCRIPTION.into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "description": "Exact path returned by `create_temp_artifact`.",
                            "type": "string",
                        },
                    },
                    "required": ["file_path"],
                }),
            },
        }
    }
}

#[async_trait]
impl AgentTool for DeleteTempArtifact {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        let file_path = string_arg(&args, "file_path", None)?;
        if let Err(error) = tool_context(&runtime) {
            return Ok(ToolOutput::error(format!(
                "Could not authorize temporary artifact cleanup: {error}"
            )));
        }
        let thread_key = trusted_thread_key(&runtime.context);
        let artifacts = super::context::current_temp_artifacts(
            &runtime.state.data,
            thread_key.as_deref(),
            &runtime.state.messages,
        );
        let Some(artifact) = artifacts.get(&file_path) else {
            return Ok(ToolOutput::error(
                "Denied temporary artifact cleanup: the exact path is not owned by this request.",
            ));
        };
        if let Err(error) = delete_temp_artifact_file(artifact) {
            return Ok(ToolOutput::error(format!(
                "Could not delete the temporary artifact safely: {}",
                os_error_text(&error)
            )));
        }
        let mutation =
            TempArtifactMutation { allocation_id: artifact.allocation_id.clone(), artifact: None };
        let mut output = ToolOutput::from(format!("Deleted temporary artifact {file_path}"));
        output.update = AgentUpdate::default()
            .with_data(TEMP_ARTIFACT_STATE_KEY, json!({file_path: mutation.to_value()}));
        Ok(output)
    }
}

/// Python's `os.path.normcase` of an absolute path.
fn normcase(path: &Path) -> String {
    let text = crate::mcp::trust::abspath(path).to_string_lossy().into_owned();
    if cfg!(windows) { text.replace('/', "\\").to_lowercase() } else { text }
}

/// Python's `_managed_temp_rejection` for the generic file tools: the
/// rejection of a write to a managed scratch file, or of a path that
/// cannot be expanded. `None` lets the call run.
pub fn managed_path_rejection(
    tool_name: &str,
    args: &Value,
    root: &Path,
    state: &AgentState,
) -> Option<String> {
    if !super::rules::WRITE_PATH_TOOLS.contains(&tool_name) {
        return None;
    }
    let raw_path = args.get("file_path")?.as_str()?;
    let candidate =
        match super::rules::expanduser_with_env(raw_path, &|name| std::env::var(name).ok()) {
            Ok(expanded) => PathBuf::from(expanded),
            Err(error) => return Some(super::rules::path_error_reason(&error, raw_path)),
        };
    let candidate = if candidate.is_absolute() { candidate } else { root.join(candidate) };
    let normalized = normcase(&candidate);
    let artifacts = active_temp_artifacts(&state.data);
    let mut targets = artifacts.values().any(|a| normcase(Path::new(&a.file_path)) == normalized);
    if !targets && let Ok(identity) = path_identity(&candidate) {
        targets = artifacts.values().any(|a| (a.file_device, a.file_inode) == identity);
    }
    targets.then(|| {
        "Managed temporary artifacts cannot be changed with generic file tools. Use \
         delete_temp_artifact with the exact allocated file path."
            .to_owned()
    })
}
