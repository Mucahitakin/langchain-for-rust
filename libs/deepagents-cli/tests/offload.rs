//! Offloaded conversation-history storage, Python's `deepagents_code.offload`:
//! the artifacts root and its fallback, the offload root and its temporary
//! fallbacks, the retention sweep, per-thread deletion, and the local-mode
//! artifact routes of `create_cli_agent`.
#![allow(clippy::unwrap_used)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use deepagents::backends::{Backend, FilesystemBackend};
use deepagents::create_deep_agent;
use deepagents_cli::configuration::{ConfigSources, TomlSnapshot, parse_toml};
use deepagents_cli::env::Env;
use deepagents_cli::offload::*;
use deepagents_cli::paths::{Paths, host_tool_path};
use langchain::testing::FakeChatModel;
use langchain::{AiMessage, ContentBlock, ToolCall};
use serde_json::json;

struct Sandbox {
    root: PathBuf,
}

impl Sandbox {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir()
            .join(format!("dcode-offload-{name}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(root.join("tmp")).unwrap();
        fs::create_dir_all(root.join("project")).unwrap();
        Self { root: dunce::canonicalize(&root).unwrap() }
    }

    fn tmp(&self) -> PathBuf {
        self.root.join("tmp")
    }

    fn cwd(&self) -> PathBuf {
        self.root.join("project")
    }

    fn profile(&self) -> PathBuf {
        self.root.join("profile")
    }

    fn paths(&self) -> Paths {
        Paths::at(self.profile(), None)
    }

    /// Temp files go to the sandbox through `TEMP`, as Python's
    /// `tempfile.gettempdir` reads it.
    fn env(&self) -> Env {
        Env::from_pairs([("TEMP", self.tmp().display().to_string())])
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn sources<'a>(env: &'a Env, user: &str) -> ConfigSources<'a> {
    ConfigSources {
        managed: TomlSnapshot::declaring_nothing("managed config"),
        user: TomlSnapshot::from_table("config.toml", parse_toml(user).unwrap()),
        env,
        cli: None,
        cwd: PathBuf::from("."),
        state_dir: None,
    }
}

fn age(path: &Path, days: u64) {
    let file = fs::OpenOptions::new().write(true).open(path).unwrap();
    file.set_modified(SystemTime::now() - Duration::from_secs(days * 86_400)).unwrap();
}

#[test]
fn constants_and_the_handoff_prefix_match_python() {
    assert_eq!(FALLBACK_ARTIFACTS_ROOT, "/dcode-artifacts-fallback");
    assert_eq!(CONVERSATION_HISTORY_DIRNAME, "conversation_history");
    assert_eq!(HISTORY_RETENTION_DAYS_DEFAULT, 30);
    // hashlib.sha256(b"thread-1").hexdigest()
    assert_eq!(
        handoff_archive_prefix("thread-1"),
        "handoff_4b0a5fefc328e6b9257bc535e3c5d26fec36b52f92e277618bf5b30fc3885e58_"
    );
    if cfg!(unix) {
        assert_ne!(temp_suffix(), std::process::id().to_string());
    } else {
        assert_eq!(temp_suffix(), std::process::id().to_string());
    }
}

#[test]
fn gettempdir_follows_pythons_candidates() {
    let sandbox = Sandbox::new("gettempdir");
    let cwd = sandbox.cwd();
    assert_eq!(gettempdir(&sandbox.env(), &cwd).unwrap(), sandbox.tmp());
    // TMPDIR comes first; one that does not exist is skipped.
    let mut env = sandbox.env();
    env.set("TMPDIR", sandbox.root.join("missing").display().to_string());
    assert_eq!(gettempdir(&env, &cwd).unwrap(), sandbox.tmp());
    env.set("TMPDIR", sandbox.cwd().display().to_string());
    assert_eq!(gettempdir(&env, &cwd).unwrap(), sandbox.cwd());
    // Relative candidates are made absolute against the working directory.
    env.set("TMPDIR", ".");
    assert_eq!(gettempdir(&env, &cwd).unwrap(), cwd);
    // No probe file is left behind.
    assert_eq!(fs::read_dir(sandbox.cwd()).unwrap().count(), 0);
}

#[test]
fn harden_dir_creates_and_rejects_files() {
    let sandbox = Sandbox::new("harden");
    let dir = sandbox.root.join("a").join("b");
    harden_dir(&dir).unwrap();
    assert!(dir.is_dir());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(fs::metadata(&dir).unwrap().permissions().mode() & 0o777, 0o700);
    }
    harden_dir(&dir).unwrap();
    let file = sandbox.root.join("file");
    fs::write(&file, "x").unwrap();
    // Python's `mkdir(exist_ok=True)` raises `FileExistsError` here too.
    assert!(harden_dir(&file).is_err());
    probe_writable(&dir).unwrap();
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
    let made = mkdtemp("deepagents-1-", &sandbox.root).unwrap();
    let name = made.file_name().unwrap().to_string_lossy().into_owned();
    assert_eq!(name.len(), "deepagents-1-".len() + 8);
    assert!(name.starts_with("deepagents-1-"));
    assert!(name[13..].chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'));
}

#[test]
fn artifacts_root_is_the_hardened_temp_dir_or_the_virtual_fallback() {
    let sandbox = Sandbox::new("artifacts");
    let cwd = sandbox.cwd();
    let predictable = sandbox.tmp().join(format!("dcode-artifacts-{}", temp_suffix()));
    let storage = artifacts_root(&sandbox.env(), &cwd).unwrap();
    assert_eq!(storage.root, host_tool_path(&predictable, &cwd).unwrap());
    assert_eq!(storage.large_results_dir, None);
    assert_eq!(storage.host_dir, predictable);
    assert!(predictable.is_dir());

    // A file in the way: a private unique directory behind the stable root.
    fs::remove_dir_all(&predictable).unwrap();
    fs::write(&predictable, "").unwrap();
    let storage = artifacts_root(&sandbox.env(), &cwd).unwrap();
    assert_eq!(storage.root, FALLBACK_ARTIFACTS_ROOT);
    let unique = storage.large_results_dir.unwrap();
    assert!(unique.is_dir());
    assert_eq!(unique.parent().unwrap(), sandbox.tmp());
    let name = unique.file_name().unwrap().to_string_lossy().into_owned();
    assert!(name.starts_with(&format!("dcode-artifacts-{}-", temp_suffix())), "{name}");
}

#[test]
fn retention_days_resolve_through_the_manifest() {
    let env = Env::default();
    assert_eq!(history_retention_days(&sources(&env, "")), 30);
    assert_eq!(history_retention_days(&sources(&env, "[history]\nretention_days = 7\n")), 7);
    assert_eq!(history_retention_days(&sources(&env, "[history]\nretention_days = 0\n")), 0);
    // A negative value is rejected and falls through to the default.
    assert_eq!(history_retention_days(&sources(&env, "[history]\nretention_days = -1\n")), 30);
    let env = Env::from_pairs([("DEEPAGENTS_CODE_HISTORY_RETENTION_DAYS", "2")]);
    assert_eq!(history_retention_days(&sources(&env, "[history]\nretention_days = 7\n")), 2);
}

fn tool_call(id: &str, name: &str, args: serde_json::Value) -> AiMessage {
    AiMessage {
        content: vec![ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: id.into(),
            name: name.into(),
            args,
        })],
        ..Default::default()
    }
}

/// Everything that resolves the offload root, in one test: the unique
/// temporary fallback is process-global, as in Python, and would change the
/// root for any test run after it.
#[tokio::test]
async fn offload_root_sweep_delete_and_routes() {
    let sandbox = Sandbox::new("root");
    let (paths, env, cwd) = (sandbox.paths(), sandbox.env(), sandbox.cwd());
    assert!(!offload_storage_is_ephemeral());

    // The persistent profile root, with a private archive directory.
    let root = offload_fallback_root(&paths, &env, &cwd).unwrap();
    assert_eq!(root, sandbox.profile());
    assert!(!offload_storage_is_ephemeral());
    let archive_dir = root.join(CONVERSATION_HISTORY_DIRNAME);
    assert!(archive_dir.is_dir());
    assert_eq!(fs::read_dir(&archive_dir).unwrap().count(), 0);

    // The sweep deletes only expired regular `.md` files.
    for (name, days) in [("old.md", 40), ("new.md", 1), ("old.txt", 40), (".md", 40)] {
        let path = archive_dir.join(name);
        fs::write(&path, "x").unwrap();
        age(&path, days);
    }
    fs::create_dir(archive_dir.join("dir.md")).unwrap();
    let none = sources(&env, "[history]\nretention_days = 0\n");
    assert_eq!(sweep_offloaded_history_with(&none, &paths, &env, &cwd), 0);
    let config = sources(&env, "");
    assert_eq!(sweep_offloaded_history_with(&config, &paths, &env, &cwd), 1);
    assert!(!archive_dir.join("old.md").exists());
    for kept in ["new.md", "old.txt", ".md", "dir.md"] {
        assert!(archive_dir.join(kept).exists(), "{kept}");
    }
    assert_eq!(sweep_offloaded_history_days(&paths, &env, &cwd, 2), 0);
    let mut env_override = env.clone();
    env_override.set("DEEPAGENTS_CODE_HISTORY_RETENTION_DAYS", "0");
    age(&archive_dir.join("new.md"), 5);
    assert_eq!(sweep_offloaded_history(&paths, &env_override, &cwd).await, 0);
    assert!(archive_dir.join("new.md").exists());

    // Deleting a thread removes its archive and its handoff snapshots.
    let prefix = handoff_archive_prefix("t1");
    fs::write(archive_dir.join("t1.md"), "x").unwrap();
    fs::write(archive_dir.join(format!("{prefix}a.md")), "x").unwrap();
    fs::write(archive_dir.join(format!("{prefix}.md")), "x").unwrap();
    fs::write(archive_dir.join(format!("{prefix}b.txt")), "x").unwrap();
    assert!(delete_offloaded_history(&paths, &env, &cwd, "t1"));
    assert!(!archive_dir.join("t1.md").exists());
    assert!(!archive_dir.join(format!("{prefix}a.md")).exists());
    assert!(!archive_dir.join(format!("{prefix}.md")).exists());
    assert!(archive_dir.join(format!("{prefix}b.txt")).exists());
    assert!(!delete_offloaded_history(&paths, &env, &cwd, "t1"));
    assert!(!delete_offloaded_history(&paths, &env, &cwd, ""));
    fs::write(sandbox.profile().join("escape.md"), "x").unwrap();
    assert!(!delete_offloaded_history(&paths, &env, &cwd, "../escape"));
    assert!(!delete_offloaded_history(&paths, &env, &cwd, "a/b"));
    assert!(sandbox.profile().join("escape.md").exists());

    // The local backend: both history routes reach the archive directory;
    // large results fall through to the default backend.
    let default: Arc<dyn Backend> =
        Arc::new(FilesystemBackend::new(&cwd).unwrap().with_virtual_mode(false));
    let backend = local_artifact_backend(Arc::clone(&default), &paths, &env, &cwd).unwrap();
    let predictable = sandbox.tmp().join(format!("dcode-artifacts-{}", temp_suffix()));
    let artifacts = host_tool_path(&predictable, &cwd).unwrap();
    assert_eq!(backend.artifacts_root(), artifacts);
    let writes = [
        format!("{artifacts}/conversation_history/a.md"),
        format!("{FALLBACK_ARTIFACTS_ROOT}/conversation_history/b.md"),
        format!("{artifacts}/large_tool_results/c"),
    ];
    let mut replies: Vec<_> = writes
        .iter()
        .enumerate()
        .map(|(i, path)| {
            Ok(tool_call(
                &format!("c{i}"),
                "write_file",
                json!({"file_path": path, "content": "hi"}),
            ))
        })
        .collect();
    replies.push(Ok(AiMessage::new("done")));
    let agent = create_deep_agent(Arc::new(FakeChatModel::new(replies)))
        .backend(Arc::clone(&backend))
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!(outcome.finish, langchain::agents::Finish::Completed);
    assert_eq!(fs::read_to_string(archive_dir.join("a.md")).unwrap(), "hi");
    assert_eq!(fs::read_to_string(archive_dir.join("b.md")).unwrap(), "hi");
    assert_eq!(fs::read_to_string(predictable.join("large_tool_results").join("c")).unwrap(), "hi");

    // A predictable artifacts directory in the way: large results are routed
    // to the private directory behind the fallback root.
    fs::remove_dir_all(&predictable).unwrap();
    fs::write(&predictable, "").unwrap();
    let backend = local_artifact_backend(Arc::clone(&default), &paths, &env, &cwd).unwrap();
    assert_eq!(backend.artifacts_root(), FALLBACK_ARTIFACTS_ROOT);
    fs::remove_file(&predictable).unwrap();

    // An unusable profile: the per-user temp directory, marked ephemeral.
    let blocked = Paths::at(sandbox.root.join("blocked"), None);
    fs::write(sandbox.root.join("blocked"), "").unwrap();
    let temp = sandbox.tmp().join(format!("deepagents-{}", temp_suffix()));
    assert_eq!(offload_fallback_root(&blocked, &env, &cwd).unwrap(), temp);
    assert!(offload_storage_is_ephemeral());
    let backend = local_artifact_backend(Arc::clone(&default), &blocked, &env, &cwd).unwrap();
    assert!(temp.join(CONVERSATION_HISTORY_DIRNAME).is_dir());
    drop(backend);
    assert_eq!(offload_fallback_root(&paths, &env, &cwd).unwrap(), sandbox.profile());
    assert!(!offload_storage_is_ephemeral());

    // That one unusable too: a unique directory, kept for the process.
    fs::remove_dir_all(&temp).unwrap();
    fs::write(&temp, "").unwrap();
    let unique = offload_fallback_root(&blocked, &env, &cwd).unwrap();
    assert_ne!(unique, temp);
    assert!(unique.is_dir());
    assert!(
        unique
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with(&format!("deepagents-{}-", temp_suffix()))
    );
    assert!(offload_storage_is_ephemeral());
    assert_eq!(offload_fallback_root(&paths, &env, &cwd).unwrap(), unique);
    assert!(offload_storage_is_ephemeral());
}
