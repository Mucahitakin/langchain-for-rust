//! The `Shell` middleware's Python options: workspaces, startup and shutdown commands, redaction, and execution policies (Docker only with `LANGCHAIN_TEST_DOCKER=1`).
#![allow(clippy::unwrap_used)]
#![allow(clippy::panic)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use langchain::agents::middleware::{
    ClaudeBash, DockerExecutionPolicy, HostExecutionPolicy, Middleware, RedactionRule,
    RedactionStrategy, Shell,
};
use langchain::agents::*;
use langchain::testing::FakeChatModel;
use langchain::*;
use serde_json::{Value, json};

/// A shell that runs here: Python's default `/bin/bash` does not exist on
/// Windows, where `cmd.exe` is given instead.
fn host_shell() -> Shell {
    if cfg!(windows) {
        let program = std::env::var("ComSpec").unwrap();
        Shell::new().shell_command([program, "/Q".into(), "/D".into()])
    } else {
        Shell::new()
    }
}

fn call(id: &str, name: &str, args: Value) -> ContentBlock {
    ContentBlock::ToolCall(ToolCall {
        extras: Default::default(),
        id: id.into(),
        name: name.into(),
        args,
    })
}

/// One model turn per call, so that they run in order, then an answer.
fn script(calls: Vec<ContentBlock>) -> Arc<FakeChatModel> {
    let mut replies: Vec<Result<AiMessage>> = calls
        .into_iter()
        .map(|call| {
            Ok(AiMessage {
                content: vec![call],
                stop_reason: Some(StopReason::ToolUse),
                ..Default::default()
            })
        })
        .collect();
    replies.push(Ok(AiMessage {
        content: vec![ContentBlock::text("done")],
        stop_reason: Some(StopReason::EndTurn),
        ..Default::default()
    }));
    Arc::new(FakeChatModel::new(replies))
}

fn results(outcome: &AgentOutcome) -> BTreeMap<String, (String, bool)> {
    outcome
        .messages()
        .iter()
        .filter_map(|m| match m {
            Message::Tool(t) => Some((t.tool_call_id.clone(), (t.content.clone(), t.is_error))),
            _ => None,
        })
        .collect()
}

fn limits() -> AgentLimits {
    AgentLimits { max_turns: 20, ..AgentLimits::default() }
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lc-{name}-{:016x}", fastrand::u64(..)));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

async fn run(
    middleware: impl Middleware + 'static,
    calls: Vec<ContentBlock>,
) -> Result<AgentOutcome> {
    let agent = create_agent(script(calls)).middleware(middleware).limits(limits()).build()?;
    agent.run("go").await
}

const PWD: &str = if cfg!(windows) { "cd" } else { "pwd" };

#[tokio::test]
async fn a_temporary_workspace_is_made_and_removed() {
    let outcome =
        run(host_shell().without_approval(), vec![call("pwd", "shell", json!({"command": PWD}))]);
    let r = results(&outcome.await.unwrap());
    let dir = PathBuf::from(r["pwd"].0.trim());
    let name = dir.file_name().unwrap().to_str().unwrap().to_owned();
    assert!(name.starts_with("langchain-shell-"), "{name}");
    assert!(!dir.exists(), "{} was not removed", dir.display());
}

#[tokio::test]
async fn startup_and_shutdown_commands_run_in_the_workspace() {
    let dir = temp_dir("shell-hooks");
    let workspace = dir.join("nested/work");
    let shell = host_shell()
        .without_approval()
        .workspace_root(&workspace)
        .startup_commands(["echo started> started.txt"])
        .shutdown_commands(["echo stopped> stopped.txt"]);
    let show = if cfg!(windows) { "type started.txt" } else { "cat started.txt" };
    let r =
        results(&run(shell, vec![call("show", "shell", json!({"command": show}))]).await.unwrap());
    assert_eq!(r["show"].0.trim(), "started");
    assert!(workspace.join("stopped.txt").exists());

    let failing =
        host_shell().workspace_root(&workspace).startup_commands(["lc_no_such_program_x"]);
    let error = run(failing, Vec::new()).await.unwrap_err();
    assert!(error.to_string().contains("Startup command 'lc_no_such_program_x' failed"), "{error}");
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn output_is_redacted_and_arguments_are_checked() {
    let shell = host_shell()
        .without_approval()
        .redaction_rule(RedactionRule::new("email"))
        .redaction_rule(RedactionRule::new("ip").strategy(RedactionStrategy::Mask));
    let r = results(
        &run(
            shell,
            vec![
                call(
                    "mail",
                    "shell",
                    json!({"command": "echo mail ali@example.com from 10.0.0.7"}),
                ),
                call("both", "shell", json!({"command": "echo x", "restart": true})),
                call("none", "shell", json!({})),
            ],
        )
        .await
        .unwrap(),
    );
    assert_eq!(r["mail"].0.trim_end(), "mail [REDACTED_EMAIL] from *.*.*.7");
    assert_eq!(r["both"], ("Specify only one of 'command' or 'restart'.".into(), true));
    assert_eq!(r["none"], ("Shell tool requires either 'command' or 'restart'.".into(), true));

    let blocking = host_shell()
        .without_approval()
        .redaction_rule(RedactionRule::new("email").strategy(RedactionStrategy::Block));
    let calls = vec![call("mail", "shell", json!({"command": "echo a@b.co"}))];
    let r = results(&run(blocking, calls).await.unwrap());
    assert_eq!(r["mail"], ("Output blocked: detected email.".into(), true));
}

#[tokio::test]
async fn policy_limits_apply() {
    let policy = HostExecutionPolicy::new()
        .command_timeout(Duration::from_secs(1))
        .termination_timeout(Duration::from_millis(200))
        .max_output_lines(2);
    let shell = host_shell()
        .without_approval()
        .execution_policy(policy)
        .env("PATH", std::env::var("PATH").unwrap());
    let lines = if cfg!(windows) { "echo 1& echo 2& echo 3" } else { "echo 1; echo 2; echo 3" };
    let slow = if cfg!(windows) { "ping -n 4 127.0.0.1 > nul" } else { "sleep 3" };
    let calls = vec![
        call("lines", "shell", json!({"command": lines})),
        call("slow", "shell", json!({"command": slow})),
        call("after", "shell", json!({"command": "echo after"})),
    ];
    let r = results(&run(shell, calls).await.unwrap());
    let lines = r["lines"].0.replace(' ', "");
    assert_eq!(lines, "1\n2\n\n...Outputtruncatedat2lines(observed3).");
    assert_eq!(r["slow"], ("Error: Command timed out after 1.0 seconds.".into(), true));
    assert_eq!(r["after"].0.trim_end(), "after");
}

#[cfg(windows)]
#[tokio::test]
async fn powershell_can_be_the_shell() {
    // As in Python (`env={}`), the shell gets only the variables given: no
    // `SystemRoot`, without which PowerShell cannot load .NET and exits.
    let bare = Shell::new().without_approval().powershell();
    // Python's run fails the same way (the shell is gone before the
    // command); PowerShell writes its error in UTF-16.
    let error = run(bare, vec![call("get", "shell", json!({"command": "\"n=1\""}))])
        .await
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("the shell ended right away"), "{error}");
    assert!(error.replace(['\0', ' '], "").contains("failedwitherror8009001d"), "{error}");
    let shell =
        Shell::new().without_approval().powershell().env("PATH", std::env::var("PATH").unwrap());
    // PowerShell needs `PATHEXT` to find `cmd`, and `SystemRoot` to start.
    let shell = shell
        .env("PATHEXT", std::env::var("PATHEXT").unwrap())
        .env("SystemRoot", std::env::var("SystemRoot").unwrap());
    let calls = vec![
        call("set", "shell", json!({"command": "$n = 6 * 7"})),
        call("get", "shell", json!({"command": "\"n=$n\""})),
        call("fail", "shell", json!({"command": "cmd /c exit 5"})),
    ];
    let r = results(&run(shell, calls).await.unwrap());
    assert_eq!(r["get"], ("n=42\n".into(), false));
    assert_eq!(r["fail"], ("<no output>\n\nExit code: 5".into(), true));
}

#[cfg(windows)]
#[tokio::test]
async fn python_s_default_bin_bash_is_not_found_on_windows() {
    // Python's `shell_command=None` is `("/bin/bash",)`; on Windows
    // `subprocess.Popen` raises `FileNotFoundError` and the run fails.
    let error = run(
        Shell::new().without_approval(),
        vec![call("a", "shell", json!({"command": "echo a"}))],
    )
    .await
    .err()
    .unwrap()
    .to_string();
    eprintln!("OBSERVED: {error}");
    assert!(!error.is_empty());
}

fn docker_enabled() -> bool {
    std::env::var("LANGCHAIN_TEST_DOCKER").is_ok_and(|value| value == "1")
}

fn docker_policy() -> DockerExecutionPolicy {
    DockerExecutionPolicy::new()
        .command_timeout(Duration::from_secs(120))
        .termination_timeout(Duration::from_secs(5))
}

#[tokio::test]
async fn docker_runs_commands_in_a_locked_down_container() {
    if !docker_enabled() {
        eprintln!("skipped: set LANGCHAIN_TEST_DOCKER=1 to run");
        return;
    }
    let dir = temp_dir("shell-docker");
    std::fs::write(dir.join("hello.txt"), "from the host\n").unwrap();
    let policy = docker_policy().read_only_rootfs(true).memory_bytes(256 * 1024 * 1024).cpus("1");
    let shell = Shell::new()
        .shell_command(["/bin/sh"])
        .without_approval()
        .workspace_root(&dir)
        .execution_policy(policy)
        .env("LC_VAR", "from env")
        .startup_commands(["echo started > started.txt"]);
    let calls = vec![
        call(
            "os",
            "shell",
            json!({"command": "cat /etc/alpine-release > /dev/null && echo alpine"}),
        ),
        call("read", "shell", json!({"command": "cat hello.txt"})),
        call("env", "shell", json!({"command": "echo \"$LC_VAR\"; echo \"${PATH:+has path}\""})),
        call("net", "shell", json!({"command": "ls /sys/class/net"})),
        call("rootfs", "shell", json!({"command": "touch /lc-rootfs-test"})),
        call("write", "shell", json!({"command": "echo made > made.txt && echo ok"})),
        call("exit", "shell", json!({"command": "exit 3"})),
        call("back", "shell", json!({"command": "cat started.txt"})),
    ];
    let r = results(&run(shell, calls).await.unwrap());
    assert_eq!(r["os"], ("alpine\n".into(), false), "{r:?}");
    assert_eq!(r["read"].0, "from the host\n");
    assert_eq!(r["env"].0, "from env\nhas path\n");
    assert_eq!(r["net"].0, "lo\n", "no network but loopback");
    assert!(r["rootfs"].1 && r["rootfs"].0.contains("Read-only file system"), "{:?}", r["rootfs"]);
    assert_eq!(r["write"].0, "ok\n");
    assert_eq!(std::fs::read_to_string(dir.join("made.txt")).unwrap(), "made\n");
    assert_eq!(r["exit"], ("<no output>\n\nExit code: 3".into(), true));
    assert_eq!(r["back"], ("started\n".into(), false));
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn docker_without_a_workspace_mounts_nothing_and_restarts_after_timeouts() {
    if !docker_enabled() {
        eprintln!("skipped: set LANGCHAIN_TEST_DOCKER=1 to run");
        return;
    }
    let policy = docker_policy().command_timeout(Duration::from_secs(20));
    let shell = Shell::new().shell_command(["/bin/sh"]).without_approval().execution_policy(policy);
    let calls = vec![
        call("warm", "shell", json!({"command": "true"})),
        call("pwd", "shell", json!({"command": "pwd"})),
        call("set", "shell", json!({"command": "X=kept"})),
        call("slow", "shell", json!({"command": "sleep 25"})),
        call("after", "shell", json!({"command": "echo \"${X:-gone}\""})),
    ];
    let r = results(&run(shell, calls).await.unwrap());
    assert_eq!(r["pwd"].0, "/\n");
    assert_eq!(r["slow"], ("Error: Command timed out after 20.0 seconds.".into(), true));
    assert_eq!(r["after"], ("gone\n".into(), false), "a new container after the timeout");
}

#[tokio::test]
async fn claude_bash_runs_in_docker() {
    if !docker_enabled() {
        eprintln!("skipped: set LANGCHAIN_TEST_DOCKER=1 to run");
        return;
    }
    let shell = Shell::new()
        .shell_command(["/bin/sh"])
        .without_approval()
        .execution_policy(docker_policy());
    let calls = vec![
        call("set", "bash", json!({"command": "cd /tmp && export LC=1"})),
        call("show", "bash", json!({"command": "echo \"$PWD $LC\"; uname -s"})),
        call("restart", "bash", json!({"restart": true})),
        call("after", "bash", json!({"command": "pwd"})),
    ];
    let r = results(&run(ClaudeBash::new(shell), calls).await.unwrap());
    assert_eq!(r["show"], ("/tmp 1\nLinux\n".into(), false));
    assert_eq!(r["restart"].0, "Shell session restarted.");
    assert_eq!(r["after"].0, "/\n");
}
