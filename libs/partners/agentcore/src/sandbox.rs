//! Commands and files of one Code Interpreter session, like
//! `AgentCoreSandbox` of Python's `langchain-agentcore-codeinterpreter`.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use base64::Engine;
use deepagents::backends::{
    BaseSandbox, CommandRunner, ExecuteResponse, FileOperationError, FileTransfer,
};
use langchain_core::{Error, Result};
use langchain_http::aws_sigv4::AwsCredentials;
use serde_json::{Value, json};
use tokio::sync::OnceCell;

use crate::INTEGRATION_SOURCE;
use crate::client::{CodeInterpreter, client_error, is_response_too_large};
use crate::util::{python_json_len, shlex_quote, uuid4_hex};

/// A [`SandboxBackend`](deepagents::backends::SandboxBackend) on a Code
/// Interpreter session, with `/` of the file tools at the session's working
/// directory, as the Python class resolves paths. Make one with
/// [`AgentCoreRunner::into_backend`].
pub type AgentCoreSandbox = BaseSandbox<AgentCoreRunner>;

/// Exit status GNU `timeout` returns when it stops a command.
const TIMEOUT_EXIT_CODE: i32 = 124;
/// Request payloads are capped at 100 MB; this leaves room for the envelope.
const WRITE_FILES_BUDGET_BYTES: usize = 90_000_000;
/// Raw bytes per part of a file too large for one request.
const PART_BYTES: usize = WRITE_FILES_BUDGET_BYTES / 4 * 3;
/// Files up to this size are read together.
const READ_FILES_BUDGET_BYTES: usize = 10_000_000;
/// Raw bytes per chunk of a file read in chunks.
const READ_CHUNK_BYTES: usize = 15_000_000;

/// Options of [`AgentCoreRunner::create`].
#[derive(Debug, Clone)]
pub struct CreateOptions {
    /// Interpreter to start a session on; `aws.codeinterpreter.v1` by default.
    pub identifier: Option<String>,
    /// Session lifetime; 900 seconds by default, at most 28,800.
    pub session_timeout: Duration,
    /// The working directory, if already known.
    pub cwd: Option<String>,
}

impl Default for CreateOptions {
    fn default() -> Self {
        Self { identifier: None, session_timeout: Duration::from_secs(900), cwd: None }
    }
}

/// Runs commands and moves files through the `executeCommand`, `readFiles`
/// and `writeFiles` tools of a session.
#[derive(Clone)]
pub struct AgentCoreRunner {
    interpreter: CodeInterpreter,
    id: String,
    cwd: Arc<OnceCell<String>>,
    owns_interpreter: Arc<AtomicBool>,
}

impl fmt::Debug for AgentCoreRunner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentCoreRunner")
            .field("id", &self.id)
            .field("cwd", &self.cwd.get())
            .finish_non_exhaustive()
    }
}

type Events = Vec<Value>;

/// Output text and exit code of a reply, like `_extract_text_from_stream`.
pub(crate) fn extract_text(events: &[Value]) -> (String, Option<i32>) {
    let mut parts: Vec<String> = Vec::new();
    let mut exit_code: Option<i32> = None;
    let as_code = |v: &Value| v.as_i64().map(|c| i32::try_from(c).unwrap_or(1));
    for event in events {
        let Some(result) = event.get("result") else { continue };
        let structured = result.get("structuredContent").filter(|v| v.is_object());
        if let Some(code) = structured.and_then(|s| s.get("exitCode")) {
            exit_code = as_code(code);
        } else if let Some(code) = result.get("exitCode") {
            exit_code = as_code(code);
        } else if result.get("isError").and_then(Value::as_bool) == Some(true)
            && exit_code.is_none()
        {
            exit_code = Some(1);
        }
        for item in result.get("content").and_then(Value::as_array).into_iter().flatten() {
            match item.get("type").and_then(Value::as_str) {
                Some("text") => {
                    parts.push(item.get("text").and_then(Value::as_str).unwrap_or("").to_owned());
                }
                Some("error") => {
                    let text = item.get("text").and_then(Value::as_str).unwrap_or("Unknown error");
                    parts.push(format!("Error: {text}"));
                    if exit_code.is_none() {
                        exit_code = Some(1);
                    }
                }
                _ => {}
            }
        }
    }
    (parts.join("\n"), exit_code)
}

/// Strips leading slashes and `./`, like `_normalize_relative_path`.
fn normalize_relative(path: &str) -> String {
    let mut path = path.trim_start_matches('/');
    while let Some(rest) = path.strip_prefix("./") {
        path = rest;
    }
    path.to_owned()
}

/// File contents of a `readFiles` reply by requested path, like
/// `_extract_files_from_stream`.
pub(crate) fn extract_files(events: &[Value], requested: &[String]) -> HashMap<String, Vec<u8>> {
    let lookup: HashMap<String, &String> =
        requested.iter().map(|path| (normalize_relative(path), path)).collect();
    let mut files = HashMap::new();
    for event in events {
        let Some(result) = event.get("result") else { continue };
        for item in result.get("content").and_then(Value::as_array).into_iter().flatten() {
            if item.get("type").and_then(Value::as_str) != Some("resource") {
                continue;
            }
            let Some(resource) = item.get("resource") else { continue };
            let uri = resource.get("uri").and_then(Value::as_str).unwrap_or("");
            let file = normalize_relative(&uri.replace("file://", ""));
            let content = if let Some(text) = resource.get("text").and_then(Value::as_str) {
                Some(text.as_bytes().to_vec())
            } else {
                resource
                    .get("blob")
                    .and_then(Value::as_str)
                    .and_then(|blob| base64::engine::general_purpose::STANDARD.decode(blob).ok())
            };
            if let Some(content) = content {
                let original = lookup.get(&file).map_or_else(|| file.clone(), |p| (*p).clone());
                files.insert(original, content);
            }
        }
    }
    files
}

/// A `writeFiles` entry: UTF-8 content as text, anything else as a blob.
fn write_entry(path: String, content: &[u8]) -> Value {
    match std::str::from_utf8(content) {
        Ok(text) => json!({"path": path, "text": text}),
        Err(_) => json!({
            "path": path,
            "blob": base64::engine::general_purpose::STANDARD.encode(content),
        }),
    }
}

/// Bytes an entry takes in the request, like `_encoded_size`.
fn encoded_size(path: &str, content: &[u8]) -> usize {
    let size = python_json_len(path);
    match std::str::from_utf8(content) {
        Ok(text) => size + python_json_len(text),
        Err(_) => size + 4 * content.len().div_ceil(3),
    }
}

/// Packs `(index, size)` pairs into groups that fit `budget`, like
/// `_group_by_budget`.
fn group_by_budget(sizes: &[(usize, usize)], budget: usize) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut total = budget;
    for &(index, size) in sizes {
        if total + size > budget {
            groups.push(Vec::new());
            total = 0;
        }
        if let Some(group) = groups.last_mut() {
            group.push(index);
        }
        total += size;
    }
    groups
}

/// The command that joins uploaded parts, like `_assemble_command`.
fn assemble_command(parts: &[String], scratch: &str, target: &str, size: usize) -> String {
    let tmp = shlex_quote(scratch);
    let appends = parts
        .iter()
        .map(|part| format!("cat {} >> {tmp} && rm -f {}", shlex_quote(part), shlex_quote(part)))
        .collect::<Vec<_>>()
        .join(" && ");
    format!(
        ": > {tmp} && {appends} && test \"$(wc -c < {tmp})\" -eq {size} && mv -f {tmp} {}",
        shlex_quote(target)
    )
}

impl AgentCoreRunner {
    /// Wraps a started session; its lifecycle stays with the caller. `cwd`
    /// is detected with `pwd` when not given.
    pub fn new(interpreter: CodeInterpreter, cwd: Option<&str>) -> Self {
        let id = interpreter.session_id().unwrap_or_default();
        let cell = OnceCell::new();
        if let Some(cwd) = cwd {
            let _ = cell.set(cwd.trim_end_matches('/').to_owned());
        }
        Self {
            interpreter,
            id,
            cwd: Arc::new(cell),
            owns_interpreter: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Starts a session tagged for Deep Agents that [`close`](Self::close)
    /// stops, like `AgentCoreSandbox.create`.
    pub async fn create(
        region: &str,
        credentials: AwsCredentials,
        options: CreateOptions,
    ) -> Result<Self> {
        let interpreter = CodeInterpreter::new(region, credentials, Some(INTEGRATION_SOURCE))?;
        interpreter
            .start(options.identifier.as_deref(), None, Some(options.session_timeout))
            .await?;
        let runner = Self::new(interpreter, options.cwd.as_deref());
        runner.owns_interpreter.store(true, Ordering::SeqCst);
        Ok(runner)
    }

    /// Stops the session if [`create`](Self::create) started it. A session
    /// that already ended counts as stopped; another error can be retried.
    pub async fn close(&self) -> Result<()> {
        if self.owns_interpreter.load(Ordering::SeqCst) {
            match self.interpreter.stop().await {
                Ok(()) => {}
                Err(error) if client_error(&error).is_some_and(|e| e.is_session_ended()) => {}
                Err(error) => return Err(error),
            }
            self.owns_interpreter.store(false, Ordering::SeqCst);
        }
        Ok(())
    }

    /// The session.
    pub fn interpreter(&self) -> &CodeInterpreter {
        &self.interpreter
    }

    /// The backend for agents, rooted at the session's working directory.
    pub async fn into_backend(self) -> Result<AgentCoreSandbox> {
        let cwd = self.cwd().await?;
        let root = if cwd.is_empty() { "/".to_owned() } else { cwd };
        BaseSandbox::new(self, &root)
    }

    /// The working directory without a trailing slash, detected once.
    pub async fn cwd(&self) -> Result<String> {
        self.cwd
            .get_or_try_init(|| async {
                let result = self.execute("pwd", None).await?;
                let output = result.output.trim();
                if !matches!(result.exit_code, Some(0) | None) || output.is_empty() {
                    let code =
                        result.exit_code.map_or_else(|| "None".to_owned(), |c| c.to_string());
                    return Err(Error::Tool(format!(
                        "Failed to detect sandbox working directory: exit_code={code}, \
                         output={:?}",
                        result.output
                    )));
                }
                Ok(output.trim_end_matches('/').to_owned())
            })
            .await
            .cloned()
    }

    fn to_relative(&self, path: &str) -> String {
        if let Some(cwd) = self.cwd.get() {
            let prefix = format!("{cwd}/");
            if let Some(rest) = path.strip_prefix(&prefix) {
                return rest.to_owned();
            }
        }
        normalize_relative(path)
    }

    /// Invokes a tool. `writeFiles` reports failures as `isError`, which
    /// becomes an error here so that nothing written is not reported as
    /// written.
    async fn invoke(&self, method: &str, params: Value) -> Result<Events> {
        let events = self.interpreter.invoke(method, params).await?;
        if method == "writeFiles" {
            for event in &events {
                let failed =
                    event.get("result").and_then(|r| r.get("isError")).and_then(Value::as_bool)
                        == Some(true);
                if failed {
                    let (text, _) = extract_text(std::slice::from_ref(event));
                    let text = if text.is_empty() { "writeFiles failed".to_owned() } else { text };
                    return Err(Error::Tool(text));
                }
            }
        }
        Ok(events)
    }

    fn is_expired(error: &Error) -> bool {
        client_error(error).is_some_and(|e| e.is_session_ended())
    }

    async fn download_all(
        &self,
        paths: &[String],
    ) -> Result<Vec<std::result::Result<Vec<u8>, FileOperationError>>> {
        self.cwd().await?;
        let relative: Vec<String> = paths.iter().map(|p| self.to_relative(p)).collect();
        let events = match self.invoke("readFiles", json!({"paths": relative})).await {
            Ok(events) => events,
            Err(error) if is_response_too_large(&error) => {
                return self.download_separately(&relative).await;
            }
            Err(error) => return Err(error),
        };
        let mut contents = extract_files(&events, &relative);
        if paths.len() > 1 && !relative.iter().all(|r| contents.contains_key(r)) {
            // One missing file fails the whole call, so retry the rest.
            return self.download_separately(&relative).await;
        }
        Ok(relative
            .iter()
            .map(|rel| contents.remove(rel).ok_or(FileOperationError::FileNotFound))
            .collect())
    }

    async fn download_separately(
        &self,
        relative: &[String],
    ) -> Result<Vec<std::result::Result<Vec<u8>, FileOperationError>>> {
        let cwd = self.cwd().await?;
        let absolute: Vec<String> = relative.iter().map(|rel| format!("{cwd}/{rel}")).collect();
        let sizes = self.file_sizes(&absolute).await?;
        let mut results: Vec<Option<std::result::Result<Vec<u8>, FileOperationError>>> =
            vec![None; relative.len()];
        let mut fitting = Vec::new();
        for (i, size) in sizes.iter().enumerate() {
            match size {
                None => results[i] = Some(Err(FileOperationError::FileNotFound)),
                Some(size) if *size < 0 => results[i] = Some(Err(FileOperationError::IsDirectory)),
                Some(size) if (*size as usize) <= READ_FILES_BUDGET_BYTES => {
                    fitting.push((i, *size as usize));
                }
                Some(_) => {}
            }
        }
        for group in group_by_budget(&fitting, READ_FILES_BUDGET_BYTES) {
            let rels: Vec<String> = group.iter().map(|i| relative[*i].clone()).collect();
            let events = match self.invoke("readFiles", json!({"paths": rels})).await {
                Ok(events) => events,
                // Heavily escaped text can still be too large; read it in chunks.
                Err(error) if is_response_too_large(&error) => continue,
                Err(error) => return Err(error),
            };
            let mut contents = extract_files(&events, &rels);
            for i in group {
                results[i] =
                    Some(contents.remove(&relative[i]).ok_or(FileOperationError::FileNotFound));
            }
        }
        for (i, size) in sizes.iter().enumerate() {
            if results[i].is_none()
                && let Some(size) = size
            {
                results[i] = Some(self.download_in_chunks(&relative[i], *size as usize).await?);
            }
        }
        Ok(results.into_iter().flatten().collect())
    }

    /// Size of each regular file, -1 for a directory, `None` if missing.
    async fn file_sizes(&self, paths: &[String]) -> Result<Vec<Option<i64>>> {
        let quoted: Vec<String> = paths.iter().map(|p| shlex_quote(p)).collect();
        let result = self
            .execute(
                &format!(
                    "for f in {}; do if [ -d \"$f\" ]; then echo -1; elif [ -f \"$f\" ]; then wc \
                     -c < \"$f\"; else echo -; fi; done",
                    quoted.join(" ")
                ),
                None,
            )
            .await?;
        let lines: Vec<&str> = result.output.split_whitespace().collect();
        if result.exit_code != Some(0) || lines.len() != paths.len() {
            let head: String = result.output.chars().take(200).collect();
            return Err(Error::Tool(format!("Could not read file sizes: {head}")));
        }
        lines
            .iter()
            .map(|line| {
                if *line == "-" {
                    Ok(None)
                } else {
                    line.parse().map(Some).map_err(|_| {
                        Error::Tool(format!("Could not read file sizes: {}", result.output))
                    })
                }
            })
            .collect()
    }

    async fn download_in_chunks(
        &self,
        relative: &str,
        size: usize,
    ) -> Result<std::result::Result<Vec<u8>, FileOperationError>> {
        let cwd = self.cwd().await?;
        let scratch = format!(".download-{}", uuid4_hex());
        let source = shlex_quote(&format!("{cwd}/{relative}"));
        let target = shlex_quote(&format!("{cwd}/{scratch}"));
        let mut content = Vec::with_capacity(size);
        let outcome = async {
            let mut offset = 0;
            while offset < size {
                let result = self
                    .execute(
                        &format!(
                            "tail -c +{} {source} | head -c {READ_CHUNK_BYTES} | base64 -w0 > \
                             {target}",
                            offset + 1
                        ),
                        None,
                    )
                    .await?;
                if result.exit_code != Some(0) {
                    tracing::error!(output = %result.output, "Error encoding chunk of {relative}");
                    return Ok(Err(FileOperationError::FileNotFound));
                }
                let names = [scratch.clone()];
                let events = self.invoke("readFiles", json!({"paths": names})).await?;
                let Some(encoded) = extract_files(&events, &names).remove(&scratch) else {
                    tracing::error!("Error reading chunk of {relative}");
                    return Ok(Err(FileOperationError::FileNotFound));
                };
                let text: Vec<u8> =
                    encoded.into_iter().filter(|b| !b.is_ascii_whitespace()).collect();
                let chunk = base64::engine::general_purpose::STANDARD
                    .decode(text)
                    .map_err(|e| Error::Parse(format!("invalid base64 chunk: {e}")))?;
                content.extend_from_slice(&chunk);
                offset += READ_CHUNK_BYTES;
            }
            Ok::<_, Error>(Ok(()))
        }
        .await;
        self.remove(&[format!("{cwd}/{scratch}")]).await;
        match outcome? {
            Err(error) => Ok(Err(error)),
            Ok(()) if content.len() != size => {
                tracing::error!("Downloaded {} of {size} bytes from {relative}", content.len());
                Ok(Err(FileOperationError::FileNotFound))
            }
            Ok(()) => Ok(Ok(content)),
        }
    }

    /// Sends one `writeFiles` request; any failure is `PermissionDenied`.
    async fn write_entries(&self, entries: Vec<Value>) -> Option<FileOperationError> {
        match self.invoke("writeFiles", json!({"content": entries})).await {
            Ok(_) => None,
            Err(error) => {
                if Self::is_expired(&error) {
                    tracing::error!("AgentCore session expired while uploading files");
                } else {
                    tracing::error!(%error, "Error uploading files");
                }
                Some(FileOperationError::PermissionDenied)
            }
        }
    }

    async fn upload_in_parts(&self, relative: &str, content: &[u8]) -> Option<FileOperationError> {
        let Ok(cwd) = self.cwd().await else {
            return Some(FileOperationError::PermissionDenied);
        };
        let tag = uuid4_hex();
        let parts: Vec<String> = (0..content.len().div_ceil(PART_BYTES))
            .map(|n| format!("{relative}.part-{tag}-{n:05}"))
            .collect();
        let scratch = format!("{cwd}/{relative}.assembling-{tag}");
        let mut written: Vec<String> = Vec::new();
        for (part, blob) in parts.iter().zip(content.chunks(PART_BYTES)) {
            let entry = json!({
                "path": part,
                "blob": base64::engine::general_purpose::STANDARD.encode(blob),
            });
            if let Some(error) = self.write_entries(vec![entry]).await {
                let leftovers: Vec<String> = written.iter().map(|p| format!("{cwd}/{p}")).collect();
                self.remove(&leftovers).await;
                return Some(error);
            }
            written.push(part.clone());
        }
        let absolute: Vec<String> = parts.iter().map(|p| format!("{cwd}/{p}")).collect();
        let command =
            assemble_command(&absolute, &scratch, &format!("{cwd}/{relative}"), content.len());
        let failed = match self.execute(&command, None).await {
            Ok(result) => result.exit_code != Some(0),
            Err(_) => true,
        };
        if failed {
            let mut leftovers = absolute;
            leftovers.push(scratch);
            self.remove(&leftovers).await;
            return Some(FileOperationError::PermissionDenied);
        }
        None
    }

    /// Best-effort removal of leftover files.
    async fn remove(&self, paths: &[String]) {
        if !paths.is_empty() {
            let quoted: Vec<String> = paths.iter().map(|p| shlex_quote(p)).collect();
            let _ = self.execute(&format!("rm -f {}", quoted.join(" ")), None).await;
        }
    }
}

#[async_trait]
impl CommandRunner for AgentCoreRunner {
    fn id(&self) -> &str {
        &self.id
    }

    /// Runs the command with `executeCommand`. A time limit is enforced with
    /// GNU `timeout` inside the sandbox (SIGTERM, then SIGKILL 5 seconds
    /// later); without one only the service's request timeout applies.
    /// Failures become output with exit code 1, as in Python.
    async fn execute(&self, command: &str, timeout: Option<Duration>) -> Result<ExecuteResponse> {
        let limit = timeout.filter(|t| !t.is_zero()).map(|t| t.as_secs());
        let to_run = match limit {
            Some(secs) => format!("timeout -k 5 {secs}s sh -c {}", shlex_quote(command)),
            None => command.to_owned(),
        };
        let started = Instant::now();
        match self.invoke("executeCommand", json!({"command": to_run})).await {
            Ok(events) => {
                let elapsed = started.elapsed();
                let (output, exit_code) = extract_text(&events);
                // The command runs under a terminal, which turns "\n" into "\r\n".
                let mut output = output.replace("\r\n", "\n");
                if let Some(secs) = limit
                    && exit_code == Some(TIMEOUT_EXIT_CODE)
                    && elapsed.as_secs_f64() >= secs as f64
                {
                    let note = format!("Command timed out after {secs} seconds.");
                    output = if output.is_empty() { note } else { format!("{output}\n{note}") };
                }
                Ok(ExecuteResponse { output, exit_code, truncated: false })
            }
            Err(error) if Self::is_expired(&error) => {
                tracing::error!("AgentCore session expired while executing a command");
                Ok(ExecuteResponse {
                    output:
                        "Error: AgentCore session has expired. Start a new session to continue."
                            .into(),
                    exit_code: Some(1),
                    truncated: false,
                })
            }
            Err(error) => {
                tracing::error!(%error, "Error executing command");
                Ok(ExecuteResponse {
                    output: format!("Error executing command: {error}"),
                    exit_code: Some(1),
                    truncated: false,
                })
            }
        }
    }

    fn file_transfer(&self) -> Option<&dyn FileTransfer> {
        Some(self)
    }
}

#[async_trait]
impl FileTransfer for AgentCoreRunner {
    /// Batches files into `writeFiles` requests within the 100 MB request
    /// cap; a file too large for one is sent in parts and joined in the
    /// sandbox. A failed request fails its own files as `PermissionDenied`.
    async fn upload(
        &self,
        files: Vec<(String, Vec<u8>)>,
    ) -> Result<Vec<Option<FileOperationError>>> {
        let relative: Vec<String> = files.iter().map(|(p, _)| self.to_relative(p)).collect();
        let sizes: Vec<usize> =
            files.iter().zip(&relative).map(|((_, c), rel)| encoded_size(rel, c)).collect();
        let mut errors: Vec<Option<FileOperationError>> = vec![None; files.len()];
        let fitting: Vec<(usize, usize)> = sizes
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, size)| *size <= WRITE_FILES_BUDGET_BYTES)
            .collect();
        for group in group_by_budget(&fitting, WRITE_FILES_BUDGET_BYTES) {
            let entries =
                group.iter().map(|i| write_entry(relative[*i].clone(), &files[*i].1)).collect();
            let error = self.write_entries(entries).await;
            for i in group {
                errors[i] = error;
            }
        }
        for (i, size) in sizes.iter().enumerate() {
            if *size > WRITE_FILES_BUDGET_BYTES {
                errors[i] = self.upload_in_parts(&relative[i], &files[i].1).await;
            }
        }
        Ok(errors)
    }

    /// Reads files with `readFiles`: together when the reply fits, else in
    /// smaller batches, and a large file as base64 chunks. An expired session
    /// fails every file as `PermissionDenied`, any other failure as
    /// `FileNotFound`, as in Python.
    async fn download(
        &self,
        paths: Vec<String>,
    ) -> Result<Vec<std::result::Result<Vec<u8>, FileOperationError>>> {
        match self.download_all(&paths).await {
            Ok(results) => Ok(results),
            Err(error) => {
                let kind = if Self::is_expired(&error) {
                    tracing::error!("AgentCore session expired while downloading files");
                    FileOperationError::PermissionDenied
                } else {
                    tracing::error!(%error, "Error downloading files");
                    FileOperationError::FileNotFound
                };
                Ok(vec![Err(kind); paths.len()])
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_text_and_exit_codes() {
        let events = vec![
            json!({"result": {"content": [{"type": "text", "text": "a"}], "structuredContent": {"exitCode": 3}}}),
            json!({"result": {"content": [{"type": "error", "text": "bad"}]}}),
            json!({"other": {}}),
        ];
        assert_eq!(extract_text(&events), ("a\nError: bad".into(), Some(3)));
        let events = vec![json!({"result": {"content": [], "isError": true}})];
        assert_eq!(extract_text(&events), (String::new(), Some(1)));
        let events = vec![json!({"result": {"content": [], "exitCode": 0}})];
        assert_eq!(extract_text(&events).1, Some(0));
    }

    #[test]
    fn maps_resources_back_to_requested_paths() {
        let events = vec![json!({"result": {"content": [
            {"type": "resource", "resource": {"uri": "file:///a/b.txt", "text": "hi"}},
            {"type": "resource", "resource": {"uri": "file://c.bin", "blob": "AAE="}},
        ]}})];
        let files = extract_files(&events, &["./a/b.txt".into(), "c.bin".into()]);
        assert_eq!(files["./a/b.txt"], b"hi");
        assert_eq!(files["c.bin"], vec![0, 1]);
    }

    #[test]
    fn groups_and_assembles_like_python() {
        assert_eq!(group_by_budget(&[(0, 6), (1, 5), (2, 4)], 10), vec![vec![0], vec![1, 2]]);
        assert_eq!(
            assemble_command(&["/w/a.part".into()], "/w/a.tmp", "/w/a", 3),
            ": > /w/a.tmp && cat /w/a.part >> /w/a.tmp && rm -f /w/a.part && test \"$(wc -c < \
             /w/a.tmp)\" -eq 3 && mv -f /w/a.tmp /w/a"
        );
        assert_eq!(encoded_size("p", &[0xff, 0, 1]), 3 + 4);
        assert_eq!(normalize_relative("//./././x"), "x");
    }
}
