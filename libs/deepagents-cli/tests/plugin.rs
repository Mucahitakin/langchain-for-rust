//! `dcode plugin`: marketplaces (local directories, Git repositories cloned
//! from a local repository), installs, enablement, updates and removal,
//! with the texts, JSON and state files of Python's plugin commands. No
//! network: `DEEPAGENTS_CODE_OFFLINE` is set and Git URLs are rewritten to
//! a local repository.
#![allow(clippy::unwrap_used)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use deepagents_cli::env::Env;
use deepagents_cli::model::ModelFactory;
use deepagents_cli::paths::Paths;
use deepagents_cli::skills::load::{SkillDirs, list_skills};
use deepagents_cli::skills::plugins::PluginContext;
use deepagents_cli::skills::plugins::adapters::{
    discover_plugin_skill_state, plugin_mcp_configs, scoped_mcp_server_name,
};
use deepagents_cli::skills::plugins::discovery::discover_plugins;
use deepagents_cli::skills::plugins::store::sanitize_plugin_id;
use deepagents_cli::stream::Io;
use deepagents_cli::{Cli, Stdin};
use serde_json::{Value, json};

#[derive(Clone, Default)]
struct Buffer(Arc<Mutex<Vec<u8>>>);

impl Write for Buffer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Buffer {
    fn text(&self) -> String {
        String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
    }
}

struct Sandbox {
    root: PathBuf,
    extra: Vec<(String, String)>,
}

impl Sandbox {
    fn new(name: &str) -> Self {
        let nanos =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir()
            .join(format!("dcode-plugin-{name}-{:x}{nanos:x}", std::process::id()));
        std::fs::create_dir_all(root.join("home")).unwrap();
        std::fs::create_dir_all(root.join("project")).unwrap();
        let root = dunce::canonicalize(&root).unwrap();
        Self { root, extra: Vec::new() }
    }

    fn home(&self) -> PathBuf {
        self.root.join("home")
    }

    fn project(&self) -> PathBuf {
        self.root.join("project")
    }

    fn env(&self) -> Env {
        let home = self.home().display().to_string();
        let mut pairs: Vec<(String, String)> = std::env::vars()
            .filter(|(k, _)| {
                let k = k.to_uppercase();
                k == "PATH" || k == "PATHEXT" || k == "SYSTEMROOT" || k == "TEMP" || k == "TMP"
            })
            .collect();
        pairs.extend([
            ("HOME".to_owned(), home.clone()),
            ("USERPROFILE".to_owned(), home),
            ("DEEPAGENTS_CODE_UI_CHARSET_MODE".to_owned(), "ascii".to_owned()),
            ("DEEPAGENTS_CODE_OFFLINE".to_owned(), "1".to_owned()),
        ]);
        pairs.extend(self.extra.iter().cloned());
        Env::from_pairs(pairs)
    }

    fn cli(&self) -> Cli {
        let factory: ModelFactory = Arc::new(|_| Err("no model".into()));
        Cli {
            env: self.env(),
            cwd: self.project(),
            model_factory: factory,
            prog: "dcode".into(),
            stdout_is_terminal: false,
        }
    }

    fn state(&self, name: &str) -> Value {
        let path = self.home().join(".deepagents").join(".state").join(name);
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

async fn run(cli: &Cli, argv: &[&str]) -> (i32, String, String) {
    let (out, err) = (Buffer::default(), Buffer::default());
    let mut io = Io { stdout: Box::new(out.clone()), stderr: Box::new(err.clone()), quiet: false };
    let argv: Vec<String> = argv.iter().map(|s| (*s).to_owned()).collect();
    let reader = tokio::io::BufReader::new(std::io::Cursor::new(Vec::new()));
    let code = cli.run(&argv, Stdin::Terminal, &mut io, reader, None).await;
    (code, out.text(), err.text())
}

fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

/// A marketplace `local` with one plugin `demo` at `version`.
fn marketplace(dir: &Path, version: &str) {
    write(
        &dir.join(".claude-plugin").join("marketplace.json"),
        r#"{"name": "local", "plugins": [
            {"name": "demo", "source": "./plugins/demo", "description": "Demo plugin"},
            {"name": "bad name", "source": "./x"},
            {"name": "escape", "source": "../outside"},
            {"name": "remote", "source": {"source": "npm"}}
        ]}"#,
    );
    let plugin = dir.join("plugins").join("demo");
    write(
        &plugin.join(".claude-plugin").join("plugin.json"),
        &format!(
            r#"{{"name": "demo", "version": "{version}",
                "mcpServers": {{"docs": {{"command": "${{CLAUDE_PLUGIN_ROOT}}/srv", "cwd": "bin"}}}}}}"#
        ),
    );
    write(
        &plugin.join("skills").join("review").join("SKILL.md"),
        "---\nname: review\ndescription: Reviews code.\n---\nReview it.\n",
    );
}

#[tokio::test]
async fn default_marketplace_offline() {
    let sandbox = Sandbox::new("default");
    let cli = sandbox.cli();
    let (code, out, _) = run(&cli, &["plugin", "marketplace", "list"]).await;
    assert_eq!(code, 0);
    assert_eq!(out, "langchain-plugins langchain-ai/langchain-plugins\n");
    let (_, out, _) = run(&cli, &["plugins", "marketplace", "ls", "--json"]).await;
    let envelope: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(envelope["command"], "plugin marketplace list");
    assert_eq!(
        envelope["data"],
        json!([{"name": "langchain-plugins", "source_type": "github",
                "source": "langchain-ai/langchain-plugins", "install_location": "<managed cache>"}])
    );
    let (code, out, _) = run(&cli, &["plugin", "list"]).await;
    assert_eq!(code, 0);
    assert_eq!(
        out,
        "disabled <marketplace:langchain-plugins> Marketplace 'langchain-plugins' is not cached; \
         connect to browse it\n"
    );
    let (code, out, _) = run(&cli, &["plugin", "marketplace"]).await;
    assert_eq!(code, 0);
    assert_eq!(
        out,
        "Usage: plugin {list,install,reinstall,update,uninstall,enable,disable,marketplace}\n"
    );
    let (code, out, _) = run(&cli, &["plugin", "marketplace", "remove", "langchain-plugins"]).await;
    assert_eq!(code, 0);
    assert_eq!(out, "Removed marketplace langchain-plugins and its installed plugins.\n");
    assert_eq!(
        sandbox.state("plugin_marketplaces.json"),
        json!({"marketplaces": {"langchain-plugins": null}, "version": 1})
    );
    let (_, out, _) = run(&cli, &["plugin", "list"]).await;
    assert_eq!(out, "No plugin marketplaces configured.\n");
    let (_, out, _) = run(&cli, &["plugin", "marketplace", "remove", "langchain-plugins"]).await;
    assert_eq!(out, "Marketplace langchain-plugins is not configured.\n");
}

#[tokio::test]
async fn source_errors() {
    let sandbox = Sandbox::new("errors");
    let cli = sandbox.cli();
    let cases = [
        (
            "foo",
            "Failed to add marketplace foo: Invalid marketplace source format. Try: owner/repo, https://..., or ./path",
        ),
        (
            "http://x.io/m.json",
            "Failed to add marketplace http://x.io/m.json: Remote marketplace sources must use https",
        ),
        (
            "https://github.com/a/b/c",
            "Failed to add marketplace https://github.com/a/b/c: GitHub marketplace URLs must contain exactly owner/repo",
        ),
    ];
    for (source, message) in cases {
        let (code, out, _) = run(&cli, &["plugin", "marketplace", "add", source]).await;
        assert_eq!(code, 1);
        assert_eq!(out, format!("{message}\n"));
    }
    let missing = sandbox.project().join("nope");
    let (_, out, _) = run(&cli, &["plugin", "marketplace", "add", "./nope"]).await;
    assert_eq!(
        out,
        format!("Failed to add marketplace ./nope: Path does not exist: {}\n", missing.display())
    );
    let (code, out, _) = run(&cli, &["plugin", "install", "bad"]).await;
    assert_eq!(code, 1);
    assert_eq!(out, "Failed to install bad: Invalid plugin id 'bad'; expected name@marketplace\n");
    let (code, out, _) = run(&cli, &["plugin", "enable", "x@y"]).await;
    assert_eq!(code, 1);
    assert_eq!(out, "Failed to enable x@y: Plugin 'x@y' is not installed\n");
    let (code, out, _) = run(&cli, &["plugin", "update", "x@y"]).await;
    assert_eq!(code, 1);
    assert_eq!(out, "Failed to update plugins: Plugin 'x@y' is not installed\n");
    let (code, out, _) = run(&cli, &["plugin", "update"]).await;
    assert_eq!(code, 0);
    assert_eq!(out, "All plugins are up to date.\n");
}

#[tokio::test]
async fn local_marketplace_lifecycle() {
    let sandbox = Sandbox::new("local");
    let cli = sandbox.cli();
    let market = sandbox.root.join("market");
    marketplace(&market, "1.0.0");

    let (code, out, _) =
        run(&cli, &["plugin", "marketplace", "add", &market.display().to_string()]).await;
    assert_eq!(code, 0, "{out}");
    assert_eq!(out, "Added marketplace local (2 plugin(s)).\n");
    let records = sandbox.state("plugin_marketplaces.json");
    assert_eq!(records["marketplaces"]["local"]["source_type"], "directory");
    assert_eq!(records["marketplaces"]["local"]["source"], market.display().to_string());

    let (_, out, _) = run(&cli, &["plugin", "marketplace", "list"]).await;
    assert_eq!(
        out,
        format!("langchain-plugins langchain-ai/langchain-plugins\nlocal {}\n", market.display())
    );

    let (code, out, _) = run(&cli, &["plugin", "install", "demo@local"]).await;
    assert_eq!(code, 0, "{out}");
    assert_eq!(out, "Installed plugin demo@local (version: 1.0.0). Run /reload to activate.\n");
    let cache = sandbox
        .home()
        .join(".deepagents")
        .join("plugins")
        .join("cache")
        .join(sanitize_plugin_id("local"))
        .join(sanitize_plugin_id("demo"))
        .join(sanitize_plugin_id("1.0.0"));
    assert!(cache.join("skills").join("review").join("SKILL.md").is_file());
    assert_eq!(
        sandbox.state("installed_plugins.json"),
        json!({"plugins": {"demo@local": [{"installPath": cache.display().to_string(), "version": "1.0.0"}]}, "version": 2})
    );
    assert_eq!(
        sandbox.state("plugin_state.json"),
        json!({"enabledPlugins": {"demo@local": true}, "version": 1})
    );
    let raw = std::fs::read_to_string(
        sandbox.home().join(".deepagents").join(".state").join("plugin_state.json"),
    )
    .unwrap();
    assert_eq!(
        raw,
        "{\n  \"enabledPlugins\": {\n    \"demo@local\": true\n  },\n  \"version\": 1\n}\n"
    );

    let (_, out, _) = run(&cli, &["plugin", "list"]).await;
    assert!(out.ends_with("enabled demo@local Demo plugin\ndisabled escape@local\n"), "{out}");
    let (_, out, _) = run(&cli, &["plugin", "list", "--json"]).await;
    let envelope: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(
        envelope["data"][1],
        json!({"id": "demo@local", "description": "Demo plugin", "enabled": true, "needs_repair": false})
    );

    // The agent's view: namespaced skills and scoped MCP servers.
    let paths = Paths::resolve(&sandbox.env()).unwrap();
    let env = sandbox.env();
    let cwd = sandbox.project();
    let ctx = PluginContext { paths: &paths, env: &env, cwd: &cwd };
    let state = discover_plugin_skill_state(&ctx);
    assert_eq!(state.plugin_ids, ["demo@local"]);
    let skills =
        list_skills(&SkillDirs { plugins: state.sources.clone(), ..SkillDirs::default() }, &cwd);
    assert_eq!(skills[0].name, "demo@local:review");
    let plugins = discover_plugins(&ctx).plugins;
    let configs = plugin_mcp_configs(&plugins, None, &cwd);
    let scoped = scoped_mcp_server_name("demo@local", "docs");
    assert!(scoped.starts_with("plugin__demo_local_"), "{scoped}");
    let server = &configs[0]["mcpServers"][&scoped];
    let root = cache.display().to_string();
    assert_eq!(server["command"], format!("{root}/srv"));
    assert_eq!(server["cwd"], cache.join("bin").display().to_string());
    assert_eq!(server["env"]["CLAUDE_PLUGIN_ROOT"], root);

    let (_, out, _) = run(&cli, &["plugin", "disable", "demo@local"]).await;
    assert_eq!(out, "Disabled plugin demo@local.\n");
    let (_, out, _) = run(&cli, &["plugin", "enable", "demo@local"]).await;
    assert_eq!(out, "Enabled plugin demo@local.\n");

    let (code, out, _) = run(&cli, &["plugin", "update", "--check"]).await;
    assert_eq!(code, 0);
    assert_eq!(out, "All plugins are up to date.\n");
    marketplace(&market, "1.1.0");
    let (_, out, _) = run(&cli, &["plugin", "update", "--check", "--json"]).await;
    let envelope: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(
        envelope["data"],
        json!({"updated": [], "available": [{"id": "demo@local", "installed_version": "1.0.0", "available_version": "1.1.0"}], "unversioned": [], "errors": []})
    );
    let (code, out, _) = run(&cli, &["plugin", "update"]).await;
    assert_eq!(code, 0);
    assert_eq!(out, "Updated demo@local 1.0.0 -> 1.1.0.\nRun /reload to apply.\n");

    std::fs::remove_dir_all(
        sandbox.state("installed_plugins.json")["plugins"]["demo@local"][0]["installPath"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    let (_, out, _) = run(&cli, &["plugin", "list"]).await;
    assert!(out.contains("needs repair demo@local Demo plugin\n"), "{out}");
    let (code, out, _) = run(&cli, &["plugin", "reinstall", "demo@local"]).await;
    assert_eq!(code, 0);
    assert_eq!(out, "Reinstalled plugin demo@local. Run /reload to activate.\n");

    let (code, out, _) = run(&cli, &["plugin", "install", "remote@local"]).await;
    assert_eq!(code, 1);
    assert_eq!(
        out,
        "Failed to install remote@local: Plugin 'remote@local' not found in marketplace local\n"
    );
    let (code, out, _) = run(&cli, &["plugin", "install", "escape@local"]).await;
    assert_eq!(code, 1);
    assert_eq!(
        out,
        "Failed to install escape@local: Plugin escape@local has an unusable source path \
         (plugins.escape.source: path must not contain '..')\n"
    );

    let (_, out, _) = run(&cli, &["plugin", "uninstall", "demo@local"]).await;
    assert_eq!(out, "Uninstalled plugin demo@local.\n");
    assert_eq!(sandbox.state("installed_plugins.json"), json!({"plugins": {}, "version": 2}));
    let (_, out, _) = run(&cli, &["plugin", "marketplace", "remove", "local"]).await;
    assert_eq!(out, "Removed marketplace local and its installed plugins.\n");
    assert!(market.join(".claude-plugin").join("marketplace.json").exists());
}

fn git(dir: &Path, args: &[&str]) -> bool {
    std::process::Command::new("git")
        .args([
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            "-c",
            "commit.gpgsign=false",
        ])
        .args(args)
        .current_dir(dir)
        .output()
        .is_ok_and(|o| o.status.success())
}

#[tokio::test]
async fn git_marketplace_from_local_repository() {
    let mut sandbox = Sandbox::new("git");
    let repo = sandbox.root.join("repo");
    marketplace(&repo, "2.0.0");
    if !git(&repo, &["init", "-q"]) {
        eprintln!("git is not available; skipping");
        return;
    }
    assert!(git(&repo, &["add", "-A"]));
    assert!(git(&repo, &["commit", "-q", "-m", "init"]));
    let url = format!(
        "file:///{}",
        repo.display().to_string().replace('\\', "/").trim_start_matches('/')
    );
    sandbox.extra = vec![
        ("GIT_CONFIG_COUNT".into(), "2".into()),
        ("GIT_CONFIG_KEY_0".into(), format!("url.{url}.insteadOf")),
        ("GIT_CONFIG_VALUE_0".into(), "https://example.invalid/team/market.git".into()),
        // Windows: the managed cache paths are long, as in Python.
        ("GIT_CONFIG_KEY_1".into(), "core.longpaths".into()),
        ("GIT_CONFIG_VALUE_1".into(), "true".into()),
    ];
    let cli = sandbox.cli();
    let (code, out, err) = run(
        &cli,
        &["plugin", "marketplace", "add", "https://user:secret@example.invalid/team/market.git"],
    )
    .await;
    // Credentials in the URL defeat the rewrite; the failure is redacted.
    assert_eq!(code, 1, "{err}");
    assert!(
        out.starts_with("Failed to add marketplace https://***@example.invalid/team/market.git: "),
        "{out}"
    );
    assert!(!out.contains("secret"));

    let (code, out, _) =
        run(&cli, &["plugin", "marketplace", "add", "https://example.invalid/team/market.git"])
            .await;
    assert_eq!(code, 0, "{out}");
    assert_eq!(out, "Added marketplace local (2 plugin(s)).\n");
    let record = &sandbox.state("plugin_marketplaces.json")["marketplaces"]["local"];
    assert_eq!(record["source_type"], "git");
    let location = PathBuf::from(record["install_location"].as_str().unwrap());
    assert!(location.join(".claude-plugin").join("marketplace.json").is_file());
    let (_, out, _) = run(&cli, &["plugin", "marketplace", "list", "--json"]).await;
    let envelope: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(envelope["data"][1]["install_location"], "<managed cache>");

    let (code, out, _) = run(&cli, &["plugin", "install", "demo@local"]).await;
    assert_eq!(code, 0, "{out}");
    assert_eq!(out, "Installed plugin demo@local (version: 2.0.0). Run /reload to activate.\n");
    let (_, out, _) = run(&cli, &["plugin", "marketplace", "remove", "local"]).await;
    assert_eq!(out, "Removed marketplace local and its installed plugins.\n");
    assert!(!location.exists());
}
