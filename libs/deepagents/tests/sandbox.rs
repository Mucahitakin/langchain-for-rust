//! Sandboxes, the local shell, and the `execute` tool.

#![allow(clippy::unwrap_used, clippy::panic)]

mod common;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use common::*;
use deepagents::backends::{
    BaseSandbox, CommandRunner, ExecuteResponse, FileOperationError, FilesystemBackend,
    LocalShellBackend, SandboxBackend,
};
use deepagents::*;
use langchain::agents::{Approval, ToolApprover};
use langchain::{Result, ToolCall};
use serde_json::json;

struct Yes;

#[async_trait]
impl ToolApprover for Yes {
    async fn review(&self, _: &ToolCall) -> Result<Approval> {
        Ok(Approval::Allow)
    }
}

fn path(p: &str) -> VirtualPath {
    VirtualPath::parse(p).unwrap()
}

#[tokio::test]
async fn the_local_shell_runs_commands_in_its_directory() {
    let dir = TempDir::new();
    let shell = LocalShellBackend::new(&dir.0).unwrap().env("DEEP_VALUE", "42");
    let response = shell.execute("echo hello", None).await.unwrap();
    assert_eq!(response.exit_code, Some(0));
    assert_eq!(response.output.trim(), "hello");
    assert!(!response.truncated);

    let print = if cfg!(windows) { "echo %DEEP_VALUE%" } else { "echo $DEEP_VALUE" };
    assert_eq!(shell.execute(print, None).await.unwrap().output.trim(), "42");

    let failing = shell.execute("exit 7", None).await.unwrap();
    assert_eq!(failing.exit_code, Some(7));

    let long = if cfg!(windows) {
        "for /L %i in (1,1,200) do @echo 0123456789"
    } else {
        "i=0; while [ $i -lt 200 ]; do echo 0123456789; i=$((i+1)); done"
    };
    let small = LocalShellBackend::new(&dir.0).unwrap().with_max_output_bytes(50);
    let response = small.execute(long, None).await.unwrap();
    assert!(response.truncated);
    assert!(response.output.len() <= 50);

    let written = shell.upload_files(vec![(path("/up/data.bin"), vec![0, 159, 146, 150])]);
    assert_eq!(written.await.unwrap()[0].error, None);
    assert_eq!(std::fs::read(dir.0.join("up/data.bin")).unwrap(), [0, 159, 146, 150]);
    let read = shell.download_files(&[path("/up/data.bin"), path("/missing")]).await.unwrap();
    assert_eq!(read[0].content.as_deref(), Some(&[0, 159, 146, 150][..]));
    assert_eq!(read[1].error, Some(FileOperationError::FileNotFound));
}

#[tokio::test]
async fn commands_that_take_too_long_are_stopped() {
    let dir = TempDir::new();
    let shell = LocalShellBackend::new(&dir.0).unwrap().with_timeout(Duration::from_secs(60));
    let wait = if cfg!(windows) { "ping -n 30 127.0.0.1 > nul" } else { "sleep 30" };
    let start = Instant::now();
    let response = shell.execute(wait, Some(Duration::from_millis(300))).await.unwrap();
    assert_eq!(response.exit_code, None);
    assert!(response.output.contains("was stopped"), "{}", response.output);
    assert!(start.elapsed() < Duration::from_secs(10));
}

#[tokio::test]
async fn execute_is_offered_only_with_a_sandbox() {
    let dir = TempDir::new();
    let model = fake(vec![says("ok")]);
    let files = Arc::new(FilesystemBackend::new(&dir.0).unwrap());
    let _ = create_deep_agent(model.clone()).backend(files).build().unwrap().run("go").await;
    assert!(!model.requests()[0].tools.iter().any(|tool| tool.name == "execute"));

    let model = fake(vec![
        calls(&[("execute", json!({"command": "echo from the shell"}))]),
        calls(&[("execute", json!({"command": "exit 3"}))]),
        says("ok"),
    ]);
    let shell = Arc::new(LocalShellBackend::new(&dir.0).unwrap());
    let agent = create_deep_agent(model.clone()).backend(shell).approver(Arc::new(Yes));
    let outcome = agent.build().unwrap().run("go").await.unwrap();
    assert!(model.requests()[0].tools.iter().any(|tool| tool.name == "execute"));
    let results = results(outcome.messages());
    assert_eq!(results[0], "from the shell\n[exit code: 0]");
    assert!(results[1].starts_with('!') && results[1].ends_with("[exit code: 3]"));
}

/// Runs scripts with a POSIX shell of this machine.
struct Sh(PathBuf);

impl Sh {
    fn find() -> Option<Self> {
        let candidates = if cfg!(windows) {
            // Not `bin\sh.exe`, which cuts long command lines.
            vec![PathBuf::from(r"C:\Program Files\Git\usr\bin\sh.exe")]
        } else {
            vec![PathBuf::from("/bin/sh")]
        };
        candidates.into_iter().find(|path| path.exists()).map(Sh)
    }
}

#[async_trait]
impl CommandRunner for Sh {
    fn id(&self) -> &str {
        "sh"
    }

    async fn execute(&self, command: &str, _: Option<Duration>) -> Result<ExecuteResponse> {
        let mut shell = tokio::process::Command::new(&self.0);
        if let Some(bin) = self.0.parent().filter(|_| cfg!(windows)) {
            let path = std::env::var("PATH").unwrap_or_default();
            shell.env("PATH", format!("{};{path}", bin.display()));
        }
        let output = shell
            .arg("-c")
            .arg(command)
            .output()
            .await
            .map_err(|e| langchain::Error::Tool(e.to_string()))?;
        let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
        text.push_str(&String::from_utf8_lossy(&output.stderr));
        Ok(ExecuteResponse { output: text, exit_code: output.status.code(), truncated: false })
    }
}

#[tokio::test]
async fn a_base_sandbox_builds_files_on_commands() {
    let Some(sh) = Sh::find() else {
        eprintln!("no POSIX shell; skipped");
        return;
    };
    let dir = TempDir::new();
    let root = dir.0.to_str().unwrap().replace('\\', "/");
    let sandbox = Arc::new(
        BaseSandbox::new(sh, &root)
            .unwrap()
            .without_command_approval()
            .with_max_chunk_chars(if cfg!(windows) { 4_000 } else { 60_000 }),
    );
    // Quotes, `$(...)`, and spaces must stay part of the name.
    // Windows file names cannot hold `"`.
    let name = if cfg!(windows) {
        "/sub dir/it's $(touch pwned) `q`.txt"
    } else {
        "/sub dir/it's $(touch pwned) \"q\" `q`.txt"
    };
    let model = fake(vec![
        calls(&[("write_file", json!({"file_path": name, "content": "one\ntwo\n"}))]),
        calls(&[("edit_file", json!({"file_path": name, "old_string": "two", "new_string": "2"}))]),
        calls(&[
            ("read_file", json!({"file_path": name})),
            ("ls", json!({"path": "/sub dir"})),
            ("glob", json!({"pattern": "**/*.txt"})),
            ("grep", json!({"pattern": "one", "output_mode": "content"})),
            ("execute", json!({"command": "echo run"})),
        ]),
        calls(&[("delete", json!({"file_path": "/sub dir"}))]),
        calls(&[("ls", json!({}))]),
        says("ok"),
    ]);
    let agent = create_deep_agent(model).backend(sandbox.clone()).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    let results = results(outcome.messages());
    assert!(!dir.0.join("pwned").exists());
    assert_eq!(results[2], "     1\tone\n     2\t2\n");
    assert_eq!(results[3].trim(), name);
    assert_eq!(results[4].trim(), name);
    assert!(results[5].contains(&format!("{name}:1: one")), "{}", results[5]);
    assert_eq!(results[6], "run\n[exit code: 0]");
    assert_eq!(results[8].trim(), "no files");

    let bytes: Vec<u8> = (0..=255).cycle().take(200_000).collect();
    let uploaded = sandbox.upload_files(vec![(path("/bin/data"), bytes.clone())]).await.unwrap();
    assert_eq!(uploaded[0].error, None);
    let downloaded = sandbox.download_files(&[path("/bin/data"), path("/nope")]).await.unwrap();
    assert_eq!(downloaded[0].content.as_ref(), Some(&bytes));
    assert_eq!(downloaded[1].error, Some(FileOperationError::FileNotFound));
}
