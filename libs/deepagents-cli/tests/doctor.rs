//! `dcode doctor`: rows recorded from Python's `doctor` collectors, the
//! tree rendering, the JSON payload and the exit code.
#![allow(clippy::unwrap_used)]

use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use deepagents_cli::configuration::set_managed_config_path_override;
use deepagents_cli::doctor::tracing_status;
use deepagents_cli::env::Env;
use deepagents_cli::model::ModelFactory;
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
}

impl Sandbox {
    fn new(name: &str) -> Self {
        let nanos =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir()
            .join(format!("dcode-doctor-{name}-{:x}{nanos:x}", std::process::id()));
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
            ("COLUMNS", "300".into()),
            ("DEEPAGENTS_CODE_UI_CHARSET_MODE", "ascii".into()),
            ("DEEPAGENTS_CODE_NO_UPDATE_CHECK", "1".into()),
        ]);
        for (key, value) in extra {
            env.set(*key, *value);
        }
        env
    }

    async fn run(&self, env: Env, argv: &[&str]) -> (i32, String) {
        set_managed_config_path_override(Some(self.managed()));
        let (out, err) = (Buffer::default(), Buffer::default());
        let mut io = Io { stdout: Box::new(out.clone()), stderr: Box::new(err), quiet: false };
        let argv: Vec<String> = argv.iter().map(|s| (*s).to_owned()).collect();
        let factory: ModelFactory = Arc::new(|_| Err("no models in this test".into()));
        let cli = Cli {
            env,
            cwd: self.root.join("project"),
            model_factory: factory,
            prog: "dcode".into(),
            stdout_is_terminal: false,
        };
        let reader = tokio::io::BufReader::new(std::io::Cursor::new(Vec::new()));
        let code = cli.run(&argv, Stdin::Terminal, &mut io, reader, None).await;
        set_managed_config_path_override(None);
        (code, out.text())
    }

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

fn section<'v>(payload: &'v Value, title: &str) -> &'v Value {
    payload["data"]["sections"].as_array().unwrap().iter().find(|s| s["title"] == title).unwrap()
}

fn rows(section: &Value) -> Vec<Value> {
    section["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| json!([i["label"], i["value"], i["ok"]]))
        .collect()
}

/// Tracing rows recorded from Python's `_collect_tracing`.
#[tokio::test]
async fn tracing_rows_match_python() {
    let cases: [(&[(&str, &str)], Value); 4] = [
        (
            &[
                ("LANGSMITH_TRACING", "true"),
                ("LANGSMITH_API_KEY", "k"),
                ("LANGSMITH_ENDPOINT", "https://user:pw@Eu.Smith.LangChain.com:8443/x?y"),
                ("DEEPAGENTS_CODE_LANGSMITH_REPLICA_PROJECTS", "r1, r2,r1"),
            ],
            json!([
                ["Tracing", "enabled", true],
                ["Credentials", "configured", true],
                ["Project", "deepagents-code (default)", true],
                ["Endpoint", "https://eu.smith.langchain.com:8443", true],
                ["Gateway", "yes", true],
                ["Replica project", "r1", true]
            ]),
        ),
        (
            &[("LANGSMITH_TRACING", "false"), ("LANGSMITH_PROJECT", "p")],
            json!([
                ["Tracing", "disabled", true],
                ["Credentials", "not set", true],
                ["Project", "p", true]
            ]),
        ),
        (
            &[
                ("DEEPAGENTS_CODE_LANGSMITH_TRACING_V2", ""),
                ("LANGCHAIN_TRACING_V2", "true"),
                ("LANGSMITH_RUNS_ENDPOINTS", r#"[{"api_url":"http://[::1]:99","api_key":"x"}]"#),
            ],
            json!([
                ["Tracing", "enabled", true],
                ["Credentials", "not set", false],
                ["Project", "deepagents-code (default)", true],
                ["Gateway", "no", true]
            ]),
        ),
        (
            &[
                ("LANGCHAIN_TRACING_V2", "true"),
                ("LANGSMITH_RUNS_ENDPOINTS", r#"{"https://bad host":"k"}"#),
            ],
            json!([
                ["Tracing", "enabled", true],
                ["Credentials", "not set", false],
                ["Project", "deepagents-code (default)", true],
                ["Gateway", "no", true]
            ]),
        ),
    ];
    for (extra, expected) in cases {
        let sandbox = Sandbox::new("tracing");
        let (code, out) = sandbox.run(sandbox.env(extra), &["doctor", "--json"]).await;
        let payload: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(Value::Array(rows(section(&payload, "Tracing"))), expected, "{extra:?}");
        let tracing_ok = expected.as_array().unwrap().iter().all(|row| row[2] == true);
        assert_eq!(
            payload["data"]["healthy"],
            payload["data"]["sections"].as_array().unwrap().iter().all(|s| s["ok"] == true)
        );
        if !tracing_ok {
            assert_eq!(code, 1);
        }
    }
}

/// The managed-config and config-file rows recorded from Python.
#[tokio::test]
async fn configuration_rows_match_python() {
    let sandbox = Sandbox::new("config");
    std::fs::write(sandbox.profile().join("config.toml"), "[runtime]\nrecursion_limit = 500\n")
        .unwrap();
    std::fs::write(
        sandbox.managed(),
        "[interpreter]\nenable_interpreter = false\n\n[threads]\nmax_resume_age = \"bogus\"\n",
    )
    .unwrap();
    let (code, out) = sandbox.run(sandbox.env(&[]), &["doctor", "--json"]).await;
    assert_eq!(code, 1);
    let payload: Value = serde_json::from_str(&sandbox.scrub(&out)).unwrap();
    assert_eq!(payload["command"], "doctor");
    assert_eq!(payload["data"]["healthy"], false);
    let configuration = rows(section(&payload, "Configuration"));
    let sep = std::path::MAIN_SEPARATOR;
    assert_eq!(
        configuration[1],
        json!([
            "Managed config",
            format!(
                "{{SB}}{sep}managed.toml (ok) - rejects threads.max_resume_age; ask your administrator to correct the value"
            ),
            false
        ])
    );
    assert_eq!(
        configuration[2],
        json!([
            "Config file",
            format!("{{SB}}{sep}home{sep}.deepagents{sep}config.toml (exists)"),
            true
        ])
    );
    assert_eq!(configuration[0][0], "Data directory");
    assert_eq!(configuration[3][0], "Managed binaries");
    assert_eq!(configuration[4][0], "Update locks");

    std::fs::write(sandbox.profile().join("config.toml"), "[runtime\n").unwrap();
    std::fs::remove_file(sandbox.managed()).unwrap();
    let (_, out) = sandbox.run(sandbox.env(&[]), &["doctor", "--json"]).await;
    let payload: Value = serde_json::from_str(&sandbox.scrub(&out)).unwrap();
    let configuration = rows(section(&payload, "Configuration"));
    assert_eq!(
        configuration[1],
        json!(["Managed config", format!("{{SB}}{sep}managed.toml (missing)"), true])
    );
    let config_file = configuration[2][1].as_str().unwrap();
    assert!(
        config_file
            .starts_with(&format!("{{SB}}{sep}home{sep}.deepagents{sep}config.toml (corrupt) - ")),
        "{config_file}"
    );
    assert!(config_file.ends_with("; every option in it falls back to its default"));
    assert_eq!(configuration[2][2], false);
}

#[tokio::test]
async fn updates_and_text_rendering() {
    let sandbox = Sandbox::new("text");
    let (code, out) = sandbox.run(sandbox.env(&[]), &["doctor"]).await;
    assert_eq!(code, 0, "{out}");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "");
    assert_eq!(lines[1], "  Diagnostics [OK]");
    assert!(lines[2].starts_with("  |- deepagents-code: "));
    let updates = lines.iter().position(|l| *l == "  Updates [OK]").unwrap();
    assert_eq!(
        &lines[updates..updates + 6],
        [
            "  Updates [OK]",
            "  |- Update checks: disabled",
            "  |- Auto-updates: enabled",
            "  |- Latest version: not checked (checks disabled)",
            "  `- Last checked: never",
            "",
        ]
    );
    assert!(out.ends_with(
        "\n  Tip: Run `dcode config` or `dcode config get <key>` to drill into config details.\n       Run `dcode \
         --version` (or `dcode -v`) for dependency versions.\n\n"
    ));
}

#[test]
fn tracing_status_resolves_prefixed_flags() {
    let env = Env::from_pairs([
        ("DEEPAGENTS_CODE_LANGSMITH_TRACING", "true"),
        ("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com/"),
    ]);
    let status = tracing_status(&env);
    assert!(status.enabled);
    assert_eq!(status.endpoint, None);
    let off = Env::from_pairs([
        ("DEEPAGENTS_CODE_LANGSMITH_TRACING", "0"),
        ("LANGSMITH_TRACING", "true"),
    ]);
    let status = tracing_status(&off);
    assert!(!status.enabled && status.explicitly_disabled);
}
