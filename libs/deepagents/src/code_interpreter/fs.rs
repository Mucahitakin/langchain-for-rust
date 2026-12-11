//! The host side of the `fs` global, Python's `langchain_quickjs._fs`.

use langchain::agents::AgentUpdate;
use serde_json::{Map, Value, json};

use super::{node_code, parse_path};
use crate::backends::{Backend, Run};

/// Python's `FsError`: the `{error}` reply.
struct FsError {
    message: String,
    code: String,
    props: Map<String, Value>,
}

impl FsError {
    fn reply(self) -> Value {
        let mut error = self.props;
        error.insert("message".into(), self.message.into());
        error.insert("code".into(), self.code.into());
        json!({ "error": error })
    }
}

/// Python's `_ERROR_TEXT`.
fn error_text(code: &str) -> &'static str {
    match code {
        "ENOENT" => "no such file or directory",
        "EISDIR" => "illegal operation on a directory",
        "ENOTDIR" => "not a directory",
        "EACCES" => "permission denied",
        "EINVAL" => "invalid argument",
        "EIO" => "i/o error",
        _ => "function not implemented",
    }
}

/// Python's `_OPERATIONS` system call names.
fn syscall(op: &str) -> &'static str {
    match op {
        "readFile" | "writeFile" => "open",
        "readdir" => "scandir",
        "access" => "access",
        "rmStat" => "lstat",
        _ => "rm",
    }
}

/// Python's `_system_error`.
fn system_error(op: &str, path: &str, code: &str, reason: Option<&str>) -> FsError {
    let call = syscall(op);
    let mut message = format!("{code}: {}, {call} '{path}'", error_text(code));
    if let Some(reason) = reason.filter(|reason| !reason.is_empty()) {
        message.push_str(&format!(" ({reason})"));
    }
    let mut props = Map::new();
    props.insert("syscall".into(), call.into());
    props.insert("path".into(), path.into());
    FsError { message, code: code.into(), props }
}

/// Python's `posixpath.normpath` of an absolute path.
fn normpath(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            part => parts.push(part),
        }
    }
    format!("/{}", parts.join("/"))
}

/// Python's `run`: one `fs` call, answered with `{value}` or `{error}`.
pub(super) async fn run(
    backend: &dyn Backend,
    op: &str,
    args: &Value,
    run: Run<'_>,
) -> (Value, AgentUpdate) {
    let strings = ["path", "data"].iter().all(|key| args.get(key).is_none_or(Value::is_string));
    let raw = args.get("path").and_then(Value::as_str);
    let Some(raw) = raw.filter(|_| strings) else {
        let mut props = Map::new();
        props.insert("name".into(), "TypeError".into());
        let error = FsError {
            message: "The \"path\" and \"data\" arguments must be of type string".into(),
            code: "ERR_INVALID_ARG_TYPE".into(),
            props,
        };
        return (error.reply(), AgentUpdate::default());
    };
    let target = normpath(&format!("/{raw}"));
    let path = if raw.ends_with('/') && target != "/" { format!("{target}/") } else { target };
    let mut update = AgentUpdate::default();
    let result = match op {
        "readFile" => read_file(backend, op, &path, run).await,
        "writeFile" => {
            let data = args.get("data").and_then(Value::as_str).unwrap_or_default().to_owned();
            write_file(backend, op, &path, data, run, &mut update).await
        }
        "readdir" => readdir(backend, op, &path, run).await,
        "access" => stat(backend, op, &path, run).await.map(|_| Value::Null),
        "rmStat" => stat(backend, op, &path, run).await.map(Value::Bool),
        "rm" => match backend.delete_file(&path, run).await {
            Ok(result) => match result.error {
                Some(error) => Err(system_error(op, &path, "EIO", Some(&error))),
                None => {
                    update = result.update;
                    Ok(Value::Null)
                }
            },
            Err(e) => Err(system_error(op, &path, "EIO", Some(&e.to_string()))),
        },
        _ => Err(system_error(op, &path, "ENOSYS", Some("the backend does not support it"))),
    };
    match result {
        Ok(value) => (json!({ "value": value }), update),
        Err(error) => (error.reply(), update),
    }
}

async fn read_file(
    backend: &dyn Backend,
    op: &str,
    path: &str,
    run: Run<'_>,
) -> Result<Value, FsError> {
    if path.ends_with('/') {
        return Err(system_error(op, path, "ENOTDIR", None));
    }
    let Some(file) = parse_path(path) else {
        return Err(system_error(op, path, "EINVAL", None));
    };
    let responses = backend
        .download(std::slice::from_ref(&file), run)
        .await
        .map_err(|e| system_error(op, path, "EIO", Some(&e.to_string())))?;
    let Some(response) = responses.into_iter().next() else {
        return Err(system_error(op, path, "EIO", None));
    };
    if let Some(error) = response.error {
        return Err(failure(backend, op, path, node_code(error), &format!("{error:?}"), run).await);
    }
    String::from_utf8(response.content.unwrap_or_default()).map(Value::String).map_err(|_| {
        let mut props = Map::new();
        props.insert("name".into(), "TypeError".into());
        FsError {
            message: "The encoded data was not valid for encoding utf-8".into(),
            code: "ERR_ENCODING_INVALID_ENCODED_DATA".into(),
            props,
        }
    })
}

async fn write_file(
    backend: &dyn Backend,
    op: &str,
    path: &str,
    data: String,
    run: Run<'_>,
    update: &mut AgentUpdate,
) -> Result<Value, FsError> {
    if path.ends_with('/') {
        return Err(system_error(op, path, "EISDIR", None));
    }
    let result = backend
        .write_file(path, data, run)
        .await
        .map_err(|e| system_error(op, path, "EIO", Some(&e.to_string())))?;
    if let Some(error) = result.error {
        return Err(failure(backend, op, path, None, &error, run).await);
    }
    *update = result.update;
    Ok(Value::Null)
}

async fn readdir(
    backend: &dyn Backend,
    op: &str,
    path: &str,
    run: Run<'_>,
) -> Result<Value, FsError> {
    if !stat(backend, op, path, run).await? {
        return Err(system_error(op, path, "ENOTDIR", None));
    }
    let listing = backend
        .ls(path, run)
        .await
        .map_err(|e| system_error(op, path, "EIO", Some(&e.to_string())))?;
    if let Some(error) = listing.error {
        return Err(system_error(op, path, "EIO", Some(&error)));
    }
    let names: Vec<Value> = listing
        .entries
        .unwrap_or_default()
        .into_iter()
        .map(|entry| {
            let trimmed = entry.path.trim_end_matches('/');
            trimmed.rsplit('/').next().unwrap_or(trimmed).to_owned().into()
        })
        .collect();
    Ok(Value::Array(names))
}

/// Python's `_failure`.
async fn failure(
    backend: &dyn Backend,
    op: &str,
    path: &str,
    code: Option<&'static str>,
    error: &str,
    run: Run<'_>,
) -> FsError {
    if let Some(code @ ("EISDIR" | "EACCES")) = code {
        return system_error(op, path, code, None);
    }
    match is_directory(backend, op, path, run).await {
        Ok(Some(true)) => system_error(op, path, "EISDIR", None),
        Err(e) => e,
        _ => system_error(
            op,
            path,
            code.unwrap_or("EIO"),
            if code.is_some() { None } else { Some(error) },
        ),
    }
}

/// Python's `_stat`: whether `path` is a directory; `ENOENT` if missing.
async fn stat(backend: &dyn Backend, op: &str, path: &str, run: Run<'_>) -> Result<bool, FsError> {
    match is_directory(backend, op, path, run).await? {
        None => Err(system_error(op, path, "ENOENT", None)),
        Some(false) if path.ends_with('/') => Err(system_error(op, path, "ENOTDIR", None)),
        Some(directory) => Ok(directory),
    }
}

/// Python's `_is_directory`.
async fn is_directory(
    backend: &dyn Backend,
    op: &str,
    path: &str,
    run: Run<'_>,
) -> Result<Option<bool>, FsError> {
    let target = path.trim_end_matches('/');
    if target.is_empty() {
        return Ok(Some(true));
    }
    let parent = match target.rsplit_once('/') {
        Some(("", _)) | None => "/",
        Some((parent, _)) => parent,
    };
    let listing = backend
        .ls(parent, run)
        .await
        .map_err(|e| system_error(op, path, "ENOENT", Some(&e.to_string())))?;
    if let Some(error) = listing.error {
        return Err(system_error(op, path, "ENOENT", Some(&error)));
    }
    Ok(listing
        .entries
        .unwrap_or_default()
        .into_iter()
        .find(|entry| entry.path.trim_end_matches('/') == target)
        .map(|entry| entry.is_dir.unwrap_or(false)))
}
