//! `dcode config`, `config get` and `config path` against payloads recorded
//! from Python's `run_config_command`, plus the text renderings.
#![allow(clippy::unwrap_used)]

use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use deepagents_cli::configuration::{
    ConfigSources, ManagedHealth, PyValue, TomlSnapshot, get_option, managed_policy_violations,
    managed_rejections, resolve_option, resolve_option_value, set_managed_config_path_override,
    validate_remote_source_url,
};
use deepagents_cli::env::Env;
use deepagents_cli::model::ModelFactory;
use deepagents_cli::stream::Io;
use deepagents_cli::{Cli, Stdin};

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

/// A home with a profile, a project and a managed-policy file.
struct Sandbox {
    root: PathBuf,
}

impl Sandbox {
    fn new(name: &str) -> Self {
        let nanos =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir()
            .join(format!("dcode-cfg-{name}-{:x}{nanos:x}", std::process::id()));
        std::fs::create_dir_all(root.join("home").join(".deepagents")).unwrap();
        std::fs::create_dir_all(root.join("project")).unwrap();
        Self { root }
    }

    fn profile(&self) -> PathBuf {
        self.root.join("home").join(".deepagents")
    }

    fn managed(&self) -> PathBuf {
        self.root.join("managed.toml")
    }

    fn env(&self, extra: &[(&str, &str)]) -> Env {
        let home = self.root.join("home").display().to_string();
        let mut env = Env::from_pairs([
            ("HOME", home.clone()),
            ("USERPROFILE", home),
            ("COLUMNS", "100".into()),
            ("DEEPAGENTS_CODE_UI_CHARSET_MODE", "ascii".into()),
        ]);
        for (key, value) in extra {
            env.set(*key, *value);
        }
        env
    }

    fn cli(&self, env: Env) -> Cli {
        let factory: ModelFactory = Arc::new(|_| Err("no models in this test".into()));
        Cli {
            env,
            cwd: self.root.join("project"),
            model_factory: factory,
            prog: "dcode".into(),
            stdout_is_terminal: false,
        }
    }

    async fn run(&self, env: Env, argv: &[&str]) -> (i32, String, String) {
        set_managed_config_path_override(Some(self.managed()));
        let (out, err) = (Buffer::default(), Buffer::default());
        let mut io =
            Io { stdout: Box::new(out.clone()), stderr: Box::new(err.clone()), quiet: false };
        let argv: Vec<String> = argv.iter().map(|s| (*s).to_owned()).collect();
        let reader = tokio::io::BufReader::new(std::io::Cursor::new(Vec::new()));
        let code = self.cli(env).run(&argv, Stdin::Terminal, &mut io, reader, None).await;
        set_managed_config_path_override(None);
        (code, out.text(), err.text())
    }

    /// Output with this sandbox's root replaced by `{SB}`, as the fixtures
    /// were recorded.
    fn scrub(&self, text: &str) -> String {
        let root = self.root.display().to_string();
        let escaped = serde_json::to_string(&root).unwrap();
        text.replace(&escaped[1..escaped.len() - 1], "{SB}").replace(&root, "{SB}")
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/config_cmd");

fn fixture(name: &str) -> String {
    std::fs::read_to_string(format!("{FIXTURES}/{name}")).unwrap()
}

/// The scenario the fixtures were recorded with: a `config.toml`, a managed
/// policy with one unenforceable key, and a few environment variables.
fn recorded_scenario(name: &str) -> (Sandbox, Env) {
    let sandbox = Sandbox::new(name);
    std::fs::write(sandbox.profile().join("config.toml"), fixture("config.toml")).unwrap();
    std::fs::write(sandbox.managed(), fixture("managed.toml")).unwrap();
    let env = sandbox.env(&[
        ("LANGSMITH_PROJECT", "myproj"),
        ("OPENAI_API_KEY", "sk-x"),
        ("DEEPAGENTS_CODE_ANTHROPIC_API_KEY", "y"),
    ]);
    (sandbox, env)
}

fn assert_same_json(actual: &str, expected: &str) {
    let actual: serde_json::Value = serde_json::from_str(actual.trim()).unwrap();
    let expected: serde_json::Value = serde_json::from_str(expected.trim()).unwrap();
    if let (Some(a), Some(e)) = (actual["data"].as_array(), expected["data"].as_array()) {
        for (row_a, row_e) in a.iter().zip(e) {
            assert_eq!(row_a, row_e);
        }
        assert_eq!(a.len(), e.len());
    }
    assert_eq!(actual, expected);
}

#[tokio::test]
async fn verbose_json_matches_python() {
    let (sandbox, env) = recorded_scenario("full");
    let (code, out, err) = sandbox.run(env, &["config", "--json", "-v"]).await;
    assert_eq!(code, 0, "{err}");
    assert_same_json(&sandbox.scrub(&out), &fixture("full.json"));
}

#[tokio::test]
async fn get_json_reports_managed_violations_like_python() {
    let (sandbox, env) = recorded_scenario("get");
    let (code, out, _) = sandbox
        .run(env, &["config", "get", "interpreter.enable_interpreter", "--json", "--verbose"])
        .await;
    assert_eq!(code, 0);
    assert_same_json(&sandbox.scrub(&out), &fixture("get.json"));
}

#[tokio::test]
async fn path_json_matches_python() {
    let (sandbox, env) = recorded_scenario("path");
    let (code, out, _) = sandbox.run(env, &["config", "path", "--json"]).await;
    assert_eq!(code, 0);
    assert_same_json(&sandbox.scrub(&out), &fixture("path.json"));
}

#[tokio::test]
async fn get_text_and_errors() {
    let (sandbox, env) = recorded_scenario("text");
    let mut wide = env.clone();
    wide.set("COLUMNS", "500");
    let (code, out, _) =
        sandbox.run(wide, &["config", "get", "runtime.recursion_limit", "-v"]).await;
    assert_eq!(code, 0);
    let managed = sandbox.managed().display().to_string();
    // Recorded from Python; Rich drops `[runtime]` as a markup tag.
    assert_eq!(
        out,
        format!(
            "runtime.recursion_limit = 500  (config.toml)\n  Main agent LangGraph recursion_limit (graph step \
             budget).\n  set via managed toml .recursion_limit, env DEEPAGENTS_CODE_RECURSION_LIMIT, toml \
             .recursion_limit, cli --recursion-limit\nWarning: managed config at {managed} rejects \
             threads.max_resume_age; an agent launch will refuse to start until an administrator corrects the \
             value.\n"
        )
    );
    let (_, out, _) = sandbox.run(env.clone(), &["config", "get", "runtime.recursion_limit"]).await;
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "runtime.recursion_limit = 500  (config.toml)");
    assert!(lines[1..].iter().all(|line| line.len() <= 100), "{out}");
    assert_eq!(
        lines[1..].concat(),
        format!(
            "Warning: managed config at {managed} rejects threads.max_resume_age; an agent launch will refuse to start until an administrator corrects the value."
        )
    );

    let (code, out, err) = sandbox.run(env.clone(), &["config", "get"]).await;
    assert_eq!((code, out.as_str()), (2, ""));
    assert_eq!(
        err,
        "`dcode config get` needs an option key, e.g. `dcode config get interpreter.memory_limit_mb`. Run `dcode \
         config` to list options and their effective values, or `dcode config --verbose` to see every key.\n"
    );
    let (code, out, _) = sandbox.run(env.clone(), &["config", "get", "--json"]).await;
    assert_eq!(code, 2);
    let payload: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(payload["data"]["error"], "missing key");
    assert_eq!(payload["data"]["keys"].as_array().unwrap().len(), 137);

    let (code, _, err) = sandbox.run(env.clone(), &["config", "get", "nope.key"]).await;
    assert_eq!(code, 1);
    assert_eq!(
        err,
        "Unknown config option or section: 'nope.key'. Run `dcode config` to list keys, then `dcode config get \
         <key>` or `dcode config get <section>`.\n"
    );
    let (code, out, _) = sandbox.run(env, &["config", "get", "nope", "--json"]).await;
    assert_eq!(code, 1);
    assert_eq!(
        out,
        "{\"schema_version\": 1, \"command\": \"config get\", \"data\": {\"key\": \"nope\", \"error\": \"unknown \
         option or section\"}}\n"
    );
}

#[tokio::test]
async fn section_table_is_a_padded_grid() {
    let sandbox = Sandbox::new("section");
    std::fs::write(sandbox.profile().join("config.toml"), "[runtime]\nrecursion_limit = 500\n")
        .unwrap();
    let env = sandbox.env(&[]);
    let (code, out, _) = sandbox.run(env, &["config", "get", "runtime."]).await;
    assert_eq!(code, 0);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "");
    assert_eq!(lines[1], "Runtime");
    let row = lines.iter().find(|l| l.starts_with("  runtime.recursion_limit")).unwrap();
    let cells: Vec<&str> = row.split("  ").filter(|c| !c.trim().is_empty()).collect();
    assert_eq!(
        cells.iter().map(|c| c.trim()).collect::<Vec<_>>(),
        ["runtime.recursion_limit", "500", "config.toml"]
    );
}

#[tokio::test]
async fn bare_config_prints_tracing_summary_and_groups() {
    let sandbox = Sandbox::new("bare");
    let mut env = sandbox.env(&[("COLUMNS", "200")]);
    env.remove("DEEPAGENTS_CODE_UI_CHARSET_MODE");
    let (code, out, _) = sandbox.run(env, &["config"]).await;
    assert_eq!(code, 0);
    assert!(out.starts_with(
        "LangSmith agent tracing: OFF\nDisable for a session: dcode --no-tracing\nOr set \
         DEEPAGENTS_CODE_LANGSMITH_TRACING=false\nLocal configuration only; existing servers are unaffected. Local \
         history and model-provider requests are unchanged.\n\n\n"
    ), "{out}");
    assert!(out.contains("\nCredentials\n"));
    let charset = out.lines().find(|l| l.starts_with("  display.charset ")).unwrap();
    assert!(charset.contains("  auto (using "), "{charset}");
    assert!(!out.ends_with("\n\n"));
}

#[tokio::test]
async fn cli_values_are_attributed_and_masked_flags_warn() {
    let sandbox = Sandbox::new("cli");
    std::fs::write(sandbox.managed(), "[runtime]\nrecursion_limit = 300\n").unwrap();
    let env = sandbox.env(&[]);
    let (code, out, err) = sandbox
        .run(env, &["--recursion-limit", "900", "config", "get", "runtime.recursion_limit"])
        .await;
    assert_eq!(code, 0);
    assert_eq!(out, "runtime.recursion_limit = 300  (managed config)\n");
    assert_eq!(
        err,
        "Warning: --recursion-limit was ignored: managed config takes precedence. Ask your administrator if this is \
         unexpected.\n"
    );
}

#[test]
fn resolver_api_reads_every_tier() {
    let env = Env::from_pairs([("DEEPAGENTS_CODE_RECURSION_LIMIT", "700")]);
    let user =
        deepagents_cli::configuration::parse_toml("[runtime]\nrecursion_limit = 500\n").unwrap();
    let sources = ConfigSources {
        managed: TomlSnapshot::declaring_nothing("managed config"),
        user: TomlSnapshot::from_table("config.toml", user),
        env: &env,
        cli: None,
        cwd: PathBuf::from("."),
        state_dir: None,
    };
    let (value, source) = resolve_option_value(&sources, "runtime.recursion_limit").unwrap();
    assert_eq!(value, PyValue::Int(700));
    assert_eq!(source, "env (DEEPAGENTS_CODE_RECURSION_LIMIT)");
    assert!(resolve_option(&sources, "no.such.key").is_none());
    assert!(get_option("startup.mode").is_some());
}

#[test]
fn managed_policy_checks() {
    let env = Env::from_pairs::<String, String>([]);
    let cwd = PathBuf::from(".");
    let policy = deepagents_cli::configuration::parse_toml(
        "[models]\nallowed = [\"openai:*\"]\ndefault = \"anthropic:x\"\n[runtime]\nrecursion_limit = 5\n",
    )
    .unwrap();
    assert_eq!(
        managed_policy_violations(&policy, &env, &cwd),
        ["models.default", "runtime.recursion_limit"]
    );
    let lenient = deepagents_cli::configuration::parse_toml("[display]\ncharset = 5\n").unwrap();
    assert!(managed_rejections(&lenient, &env, &cwd).is_empty());
    let bad =
        deepagents_cli::configuration::parse_toml("[runtime]\nrecursion_limit = \"x\"\n").unwrap();
    assert_eq!(managed_rejections(&bad, &env, &cwd), ["runtime.recursion_limit"]);
    let _: Option<ManagedHealth> = None;
    assert_eq!(
        validate_remote_source_url("https://Example.com./p").unwrap(),
        "https://example.com/p"
    );
    assert_eq!(
        validate_remote_source_url("http://x").unwrap_err(),
        "remote source must be an absolute HTTPS URL"
    );
    assert_eq!(
        validate_remote_source_url("https://u:p@x/").unwrap_err(),
        "remote source must not contain credentials"
    );
}
