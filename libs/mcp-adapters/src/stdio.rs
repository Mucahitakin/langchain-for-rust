//! Starting a stdio server and stopping it with everything it started.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex, PoisonError};

use langchain_core::{Error, Result};
use rmcp::RoleClient;
use rmcp::transport::async_rw::AsyncRwTransport;
use tokio::io::{AsyncRead, AsyncReadExt};
#[cfg(not(windows))]
use tokio::process::Child;
use tokio::process::{ChildStdin, ChildStdout, Command};

use crate::config::StdioConnection;

/// The transport of a stdio server.
pub(crate) type StdioTransport = AsyncRwTransport<RoleClient, ChildStdout, ChildStdin>;

/// The newest bytes a server wrote to its standard error.
#[derive(Debug, Clone, Default)]
pub(crate) struct StderrTail(Arc<Mutex<Vec<u8>>>);

impl StderrTail {
    fn push(&self, bytes: &[u8], max: usize) {
        let mut kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        kept.extend_from_slice(bytes);
        if kept.len() > max {
            let excess = kept.len() - max;
            kept.drain(..excess);
        }
    }

    /// The kept bytes as text.
    pub(crate) fn text(&self) -> String {
        let kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        String::from_utf8_lossy(&kept).into_owned()
    }
}

/// A running server. Dropping it stops the server and the programs it started.
pub(crate) struct ServerProcess {
    /// In a job object that ends every process in it when its handle closes.
    #[cfg(windows)]
    child: Box<dyn process_wrap::tokio::ChildWrapper>,
    // Dropped before the child, whose group could otherwise be gone.
    #[cfg(not(windows))]
    group: KillGroup,
    #[cfg(not(windows))]
    _child: Child,
}

impl ServerProcess {
    /// Stops the server now.
    pub(crate) fn kill(mut self) {
        #[cfg(windows)]
        let _ = self.child.start_kill();
        #[cfg(not(windows))]
        self.group.kill();
    }
}

/// Starts the server and returns its transport.
pub(crate) fn spawn(
    connection: &StdioConnection,
    max_message_bytes: usize,
    max_stderr_bytes: usize,
) -> Result<(ServerProcess, StdioTransport, StderrTail)> {
    let env = environment(connection);
    let path = env.iter().find(|(k, _)| same_name(k, "PATH")).map(|(_, v)| v.clone());
    let pathext = env.iter().find(|(k, _)| same_name(k, "PATHEXT")).map(|(_, v)| v.clone());
    let program = resolve(&connection.command, path.as_ref(), pathext.as_ref());
    let mut command = Command::new(program);
    command
        .args(&connection.args)
        .env_clear()
        .envs(env)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if let Some(dir) = &connection.cwd {
        command.current_dir(dir);
    }
    let failed =
        |e: std::io::Error| Error::Config(format!("the MCP server could not be started: {e}"));
    #[cfg(windows)]
    let (process, stdin, stdout, stderr) = {
        use process_wrap::tokio::{CommandWrap, JobObject, KillOnDrop};
        let mut command = CommandWrap::from(command);
        command.wrap(JobObject).wrap(KillOnDrop);
        let mut child = command.spawn().map_err(failed)?;
        let (stdin, stdout, stderr) =
            (child.stdin().take(), child.stdout().take(), child.stderr().take());
        (ServerProcess { child }, stdin, stdout, stderr)
    };
    #[cfg(not(windows))]
    let (process, stdin, stdout, stderr) = {
        // A group of its own, so that everything it starts can be stopped.
        command.process_group(0);
        let mut child = command.spawn().map_err(failed)?;
        let (stdin, stdout, stderr) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take());
        (ServerProcess { group: KillGroup(child.id()), _child: child }, stdin, stdout, stderr)
    };
    let (Some(stdin), Some(stdout)) = (stdin, stdout) else {
        return Err(Error::Config("the MCP server has no standard streams".into()));
    };
    let tail = StderrTail::default();
    if let Some(stderr) = stderr {
        tokio::spawn(capture(stderr, tail.clone(), max_stderr_bytes));
    }
    let transport = AsyncRwTransport::new(stdout, stdin).with_max_line_length(max_message_bytes);
    Ok((process, transport, tail))
}

/// The child's variables: the defaults and the named ones from this process,
/// then the configured values.
fn environment(connection: &StdioConnection) -> Vec<(String, OsString)> {
    let mut env: Vec<(String, OsString)> = Vec::new();
    let mut set = |name: &str, value: OsString| {
        env.retain(|(k, _)| !same_name(k, name));
        env.push((name.to_owned(), value));
    };
    let inherited = StdioConnection::DEFAULT_ENV
        .iter()
        .copied()
        .chain(connection.inherit_env.iter().map(|s| s.as_str()));
    for name in inherited {
        if let Some(value) = std::env::var_os(name) {
            set(name, value);
        }
    }
    for (name, value) in &connection.env {
        set(name, expand_env_vars(value).into());
    }
    env
}

/// Replaces `${NAME}` with the variable `NAME` of this process, Python's
/// `_expand_env_vars`: only the braced form, and unknown names are left as
/// they are (with a warning).
fn expand_env_vars(value: &str) -> String {
    let mut expanded = String::with_capacity(value.len());
    let mut rest = value;
    let mut unexpanded = false;
    while let Some(start) = rest.find("${") {
        expanded.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        match after.find('}').filter(|&end| end > 0) {
            Some(end) => {
                let name = &after[..end];
                match std::env::var(name) {
                    Ok(found) => expanded.push_str(&found),
                    Err(_) => {
                        unexpanded = true;
                        expanded.push_str(&rest[start..start + 2 + end + 1]);
                    }
                }
                rest = &after[end + 1..];
            }
            None => {
                expanded.push_str("${");
                rest = after;
            }
        }
    }
    expanded.push_str(rest);
    if unexpanded {
        tracing::warn!("an environment value of an MCP server refers to an unset variable");
    }
    expanded
}

fn same_name(a: &str, b: &str) -> bool {
    if cfg!(windows) { a.eq_ignore_ascii_case(b) } else { a == b }
}

/// On Windows, finds a bare program name in `PATH`, trying the `PATHEXT`
/// extensions, since `npx` is really `npx.cmd`. Elsewhere the standard library
/// searches the child's `PATH` itself.
fn resolve(command: &OsString, path: Option<&OsString>, pathext: Option<&OsString>) -> PathBuf {
    let given = PathBuf::from(command);
    let bare = given.components().count() == 1 && !given.has_root();
    let Some(path) = path.filter(|_| bare && cfg!(windows)) else { return given };
    let extensions: Vec<OsString> = if given.extension().is_none() {
        let pathext = pathext.and_then(|p| p.to_str()).unwrap_or(".COM;.EXE;.BAT;.CMD");
        pathext.split(';').filter(|e| !e.is_empty()).map(OsString::from).collect()
    } else {
        vec![OsString::new()]
    };
    for dir in std::env::split_paths(path) {
        for extension in &extensions {
            let mut name = command.clone();
            name.push(extension);
            let candidate = dir.join(&name);
            if is_file(&candidate) {
                return candidate;
            }
        }
    }
    given
}

fn is_file(path: &Path) -> bool {
    path.metadata().is_ok_and(|m| m.is_file())
}

/// Keeps the newest output and reads the rest, so that the server is not blocked.
async fn capture(mut stream: impl AsyncRead + Unpin, tail: StderrTail, max: usize) {
    let mut buffer = [0; 8192];
    while let Ok(read) = stream.read(&mut buffer).await {
        if read == 0 {
            break;
        }
        tail.push(&buffer[..read], max);
    }
}

/// Stops a process group: the server and the programs it started.
#[cfg(not(windows))]
struct KillGroup(Option<u32>);

#[cfg(not(windows))]
impl KillGroup {
    fn kill(&mut self) {
        let Some(id) = self.0.take() else { return };
        let mut kill = std::process::Command::new("/bin/kill");
        kill.args(["-KILL", "--", &format!("-{id}")]);
        // If this fails, the server itself is still stopped by `kill_on_drop`.
        let _ = kill.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).status();
    }
}

#[cfg(not(windows))]
impl Drop for KillGroup {
    fn drop(&mut self) {
        self.kill();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn environment_is_a_whitelist() {
        let connection = StdioConnection::new("x", Vec::<String>::new())
            .env("GIVEN", "1")
            .env("PATH", "/custom")
            .inherit_env("CARGO_PKG_NAME");
        let env = environment(&connection);
        let get = |name: &str| env.iter().find(|(k, _)| same_name(k, name)).map(|(_, v)| v);
        assert_eq!(get("GIVEN"), Some(&OsString::from("1")));
        assert_eq!(get("PATH"), Some(&OsString::from("/custom")));
        assert_eq!(env.iter().filter(|(k, _)| same_name(k, "PATH")).count(), 1);
        assert!(get("CARGO_MANIFEST_DIR").is_none());
        if std::env::var_os("CARGO_PKG_NAME").is_some() {
            assert!(get("CARGO_PKG_NAME").is_some());
        }
    }

    #[test]
    fn expands_braced_variables() {
        let path = std::env::var("PATH").unwrap();
        assert_eq!(expand_env_vars("a ${PATH} b"), format!("a {path} b"));
        assert_eq!(expand_env_vars("$PATH ${} ${"), "$PATH ${} ${");
        let unset = "${LANGCHAIN_MCP_SURELY_UNSET_VARIABLE}";
        assert_eq!(expand_env_vars(unset), unset);
    }

    #[test]
    fn stderr_keeps_the_newest_bytes() {
        let tail = StderrTail::default();
        tail.push(b"abcdef", 4);
        tail.push(b"gh", 4);
        assert_eq!(tail.text(), "efgh");
    }

    #[cfg(windows)]
    #[test]
    fn finds_programs_with_pathext() {
        let path = std::env::var_os("SystemRoot").map(|root| PathBuf::from(root).join("System32"));
        let path = path.unwrap().into_os_string();
        let pathext = OsString::from(".COM;.EXE");
        let found = resolve(&OsString::from("whoami"), Some(&path), Some(&pathext));
        let name = found.file_name().unwrap().to_string_lossy().to_lowercase();
        assert_eq!(name, "whoami.exe", "{found:?}");
    }

    #[cfg(windows)]
    #[test]
    fn paths_with_directories_are_not_searched() {
        let path = OsString::from(env!("CARGO_MANIFEST_DIR"));
        let given = OsString::from("./Cargo.toml");
        assert_eq!(resolve(&given, Some(&path), None), PathBuf::from("./Cargo.toml"));
        assert_eq!(
            resolve(&OsString::from("Cargo.toml"), Some(&path), None),
            Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml")
        );
    }
}
