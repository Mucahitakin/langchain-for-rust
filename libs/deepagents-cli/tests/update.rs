//! `dcode update`, `install`, `uninstall`, the update flags, the startup
//! auto-update and the exit banner, against a local fake PyPI.
#![allow(clippy::unwrap_used)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use deepagents_cli::args::parse_args;
use deepagents_cli::cli::VERSION;
use deepagents_cli::commands::CommandContext;
use deepagents_cli::config::Config;
use deepagents_cli::env::Env;
use deepagents_cli::glyphs::ASCII_GLYPHS;
use deepagents_cli::model::ModelFactory;
use deepagents_cli::paths::Paths;
use deepagents_cli::stream::Io;
use deepagents_cli::update::{
    Updater, Version, background_update_check, canonical_prerelease_pin, latest_from_releases,
    print_exit_update_banner, rich_wrap, run_startup_auto_update, run_update, run_update_flags,
};
use deepagents_cli::{Cli, Stdin};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// The update lock is process-wide, as in Python: tests that update run
/// one at a time.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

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

fn new_io() -> (Io, Buffer, Buffer) {
    let (out, err) = (Buffer::default(), Buffer::default());
    (Io { stdout: Box::new(out.clone()), stderr: Box::new(err.clone()), quiet: false }, out, err)
}

struct Sandbox {
    root: PathBuf,
}

impl Sandbox {
    fn new(name: &str) -> Self {
        let stamp =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("dcode-update-{name}-{stamp:x}"));
        std::fs::create_dir_all(root.join("home")).unwrap();
        std::fs::create_dir_all(root.join("project")).unwrap();
        Self { root }
    }

    fn home(&self) -> PathBuf {
        self.root.join("home")
    }

    fn profile(&self) -> PathBuf {
        self.home().join(".deepagents")
    }

    fn env(&self) -> Env {
        let home = self.home().display().to_string();
        Env::from_pairs([("HOME", home.clone()), ("USERPROFILE", home)])
    }

    fn paths(&self) -> Paths {
        Paths::at(self.profile(), Some(self.home()))
    }

    fn updater(&self, url: &str) -> Updater {
        let mut updater = Updater::new(&self.paths(), &self.env(), 1000);
        updater.pypi_url = url.into();
        updater
    }

    fn cli(&self) -> Cli {
        let factory: ModelFactory = Arc::new(|_| Err("no model in these tests".into()));
        Cli {
            env: self.env(),
            cwd: self.root.join("project"),
            model_factory: factory,
            prog: "dcode".into(),
            stdout_is_terminal: false,
        }
    }

    /// A fresh `latest_version.json`, as a previous check left it.
    fn seed_cache(&self, latest: &str, installed_days: i64, latest_days: i64) {
        let state = self.profile().join(".state");
        std::fs::create_dir_all(&state).unwrap();
        let data = json!({
            "version": latest,
            "version_prerelease": latest,
            "release_times": {latest: iso_days_ago(latest_days), VERSION: iso_days_ago(installed_days)},
            "release_prerelease_pins": {latest: []},
            "checked_at": now(),
        });
        std::fs::write(state.join("latest_version.json"), data.to_string()).unwrap();
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64()
}

fn iso_days_ago(days: i64) -> String {
    (chrono::Utc::now() - chrono::Duration::days(days) - chrono::Duration::hours(1))
        .format("%Y-%m-%dT%H:%M:%S%.6fZ")
        .to_string()
}

async fn run(cli: &Cli, argv: &[&str], stdin: Stdin) -> (i32, String, String) {
    let (mut io, out, err) = new_io();
    let argv: Vec<String> = argv.iter().map(|s| (*s).to_owned()).collect();
    let reader = tokio::io::BufReader::new(std::io::Cursor::new(Vec::new()));
    let code = cli.run(&argv, stdin, &mut io, reader, None).await;
    (code, out.text(), err.text())
}

/// A fake PyPI: `routes` maps a path to a JSON body; requests are recorded.
struct FakePypi {
    url: String,
    requests: Arc<Mutex<Vec<String>>>,
}

async fn fake_pypi(routes: Vec<(&str, Value)>) -> FakePypi {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&requests);
    let routes: Vec<(String, String)> =
        routes.into_iter().map(|(p, v)| (p.to_owned(), v.to_string())).collect();
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else { return };
            let mut buf = vec![0u8; 8192];
            let n = socket.read(&mut buf).await.unwrap_or(0);
            let head = String::from_utf8_lossy(&buf[..n]).to_string();
            seen.lock().unwrap().push(head.clone());
            let path =
                head.split_whitespace().nth(1).unwrap_or("/").split('?').next().unwrap_or("/");
            let (status, body) = routes
                .iter()
                .find(|(p, _)| p == path)
                .map_or(("404 Not Found", "{}".to_owned()), |(_, b)| ("200 OK", b.clone()));
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = socket.write_all(response.as_bytes()).await;
        }
    });
    FakePypi { url: format!("http://{addr}/pypi/deepagents-code/json"), requests }
}

fn payload(stable: &str, requires: Value) -> Value {
    json!({
        "info": {"version": stable, "requires_dist": requires},
        "releases": {
            VERSION: [{"upload_time_iso_8601": iso_days_ago(10)}],
            "0.2.18": [{"upload_time_iso_8601": iso_days_ago(20)}],
            stable: [{"upload_time_iso_8601": iso_days_ago(3)}],
            "0.3.0a1": [{"upload_time_iso_8601": iso_days_ago(1)}],
            "9.9.9": [],
            "not-a-version": [{}],
        }
    })
}

#[test]
fn versions_match_packaging() {
    // `str(Version(v))` and `is_prerelease`, recorded from `packaging`.
    let cases = [
        ("1.0", "1.0", false),
        ("v1.0.0", "1.0.0", false),
        ("1.0a1", "1.0a1", true),
        ("1.0.0-alpha.2", "1.0.0a2", true),
        ("1.0b", "1.0b0", true),
        ("1.0c3", "1.0rc3", true),
        ("1.0-1", "1.0.post1", false),
        ("1.0rev", "1.0.post0", false),
        ("1.0.dev", "1.0.dev0", true),
        ("1.0a1.dev2", "1.0a1.dev2", true),
        ("1!1.0", "1!1.0", false),
        ("1.0+local.7", "1.0+local.7", false),
        ("2.0.0pre", "2.0.0rc0", true),
        ("1.0.0.0.post0.dev0", "1.0.0.0.post0.dev0", true),
        ("1.0-dev1", "1.0.dev1", true),
        ("1.0_PREVIEW_3", "1.0rc3", true),
    ];
    for (raw, normal, pre) in cases {
        let v = Version::parse(raw).unwrap_or_else(|| panic!("{raw}"));
        assert_eq!(v.to_string(), normal, "{raw}");
        assert_eq!(v.is_prerelease(), pre, "{raw}");
    }
    for bad in ["", "1.0.", "abc", "1.0+", "1..0", "1.0 2"] {
        assert!(Version::parse(bad).is_none(), "{bad}");
    }
    // `sorted(..., key=Version)` from `packaging` (a stable sort).
    let input = [
        "1.0",
        "v1.0.0",
        "1.0a1",
        "1.0.0-alpha.2",
        "1.0b",
        "1.0rc1",
        "1.0c3",
        "1.0.post1",
        "1.0-1",
        "1.0rev",
        "1.0.dev",
        "1.0a1.dev2",
        "1!1.0",
        "1.0+local.7",
        "1.0+abc",
        "1.0.0",
        "2.0.0pre",
        "1.0.0.0.post0.dev0",
        "0.2.19",
        "0.0",
        "1.0-dev1",
        "1.0_PREVIEW_3",
    ];
    let mut sorted = input.to_vec();
    sorted.sort_by_key(|v| Version::parse(v).unwrap());
    assert_eq!(
        sorted,
        [
            "0.0",
            "0.2.19",
            "1.0.dev",
            "1.0-dev1",
            "1.0a1.dev2",
            "1.0a1",
            "1.0.0-alpha.2",
            "1.0b",
            "1.0rc1",
            "1.0c3",
            "1.0_PREVIEW_3",
            "1.0",
            "v1.0.0",
            "1.0.0",
            "1.0+abc",
            "1.0+local.7",
            "1.0.0.0.post0.dev0",
            "1.0rev",
            "1.0.post1",
            "1.0-1",
            "2.0.0pre",
            "1!1.0",
        ]
    );
}

#[test]
fn prerelease_pins_follow_the_contract() {
    let pin = |s: &str| canonical_prerelease_pin(&json!(s));
    assert_eq!(pin("deepagents==0.7.0a7").as_deref(), Some("deepagents==0.7.0a7"));
    assert_eq!(pin("Deep_Agents (==0.7.0.alpha7)").as_deref(), Some("deep-agents==0.7.0a7"));
    assert_eq!(pin("x[extra]===1.0a1").as_deref(), Some("x==1.0a1"));
    for outside in [
        "x==1.0",
        "pydantic<2.14.0a0",
        "package!=1.0rc1",
        "x==1.0rc1; extra == \"y\"",
        "x>=1,==1.0a1",
        "x==1.0.*",
        "x @ https://example.com/x.whl",
        "-r other.txt",
    ] {
        assert_eq!(pin(outside), None, "{outside}");
    }
    assert_eq!(canonical_prerelease_pin(&json!(3)), None);
}

#[test]
fn latest_release_skips_empty_and_invalid_entries() {
    let releases = payload("0.2.19", json!(null))["releases"].as_object().unwrap().clone();
    assert_eq!(latest_from_releases(&releases, false).as_deref(), Some("0.2.19"));
    assert_eq!(latest_from_releases(&releases, true).as_deref(), Some("0.3.0a1"));
}

#[test]
fn text_wraps_like_rich() {
    assert_eq!(rich_wrap("aaa bbb ccc", 7), "aaa bbb\nccc");
    assert_eq!(rich_wrap("abcdefghij", 4), "abcd\nefgh\nij");
    assert_eq!(rich_wrap("one\ntwo three", 5), "one\ntwo\nthree");
}

#[tokio::test]
async fn latest_version_is_fetched_cached_and_reused() {
    let _serial = SERIAL.lock().await;
    let sandbox = Sandbox::new("fetch");
    let pypi = fake_pypi(vec![(
        "/pypi/deepagents-code/json",
        payload("0.2.19", json!(["deepagents==0.7.0a7", "x>=1"])),
    )])
    .await;
    let updater = sandbox.updater(&pypi.url);
    assert_eq!(updater.get_latest_version(false, false).await.as_deref(), Some("0.2.19"));
    let cache: Value = serde_json::from_str(
        &std::fs::read_to_string(sandbox.profile().join(".state/latest_version.json")).unwrap(),
    )
    .unwrap();
    let keys: Vec<&String> = cache.as_object().unwrap().keys().collect();
    assert_eq!(
        keys,
        ["version", "version_prerelease", "release_times", "release_prerelease_pins", "checked_at"]
    );
    assert_eq!(cache["version_prerelease"], "0.3.0a1");
    assert_eq!(cache["release_prerelease_pins"], json!({"0.2.19": ["deepagents==0.7.0a7"]}));
    let times: Vec<&String> = cache["release_times"].as_object().unwrap().keys().collect();
    assert_eq!(times, ["0.2.19", "0.3.0a1", VERSION]);
    // Fresh, with the installed release time: no second request.
    assert_eq!(updater.get_latest_version(false, true).await.as_deref(), Some("0.3.0a1"));
    assert_eq!(pypi.requests.lock().unwrap().len(), 1);
    // A forced check defeats the CDN cache.
    updater.get_latest_version(true, false).await;
    let forced = pypi.requests.lock().unwrap()[1].clone();
    assert!(forced.contains("?_="), "{forced}");
    assert!(forced.to_lowercase().contains("cache-control: no-cache"));
    assert!(forced.contains(&format!("deepagents-code/{VERSION} update-check")));
    assert_eq!(updater.get_cached_update_available(), (true, Some("0.2.19".into())));
}

#[tokio::test]
async fn update_reports_the_release_and_refuses_this_install_method() {
    let _serial = SERIAL.lock().await;
    let sandbox = Sandbox::new("update");
    let pypi = fake_pypi(vec![("/pypi/deepagents-code/json", payload("0.2.19", json!([])))]).await;
    let updater = sandbox.updater(&pypi.url);
    let (mut io, out, _) = new_io();
    assert_eq!(run_update(&updater, &mut io, false).await, 1);
    let text = out.text();
    let flat = text.replace('\n', " ");
    assert!(
        flat.starts_with(&format!(
            "Checking for updates... Update available: v0.2.19 (released 3d ago). Currently \
             installed: {VERSION} (10 days old). Upgrading... Update log: "
        )),
        "{text}"
    );
    assert!(
        flat.ends_with(
            " Auto-update failed: Unsupported install method detected — cannot auto-update \
             without knowing which environment provides `dcode`. Reinstall with `uv tool install \
             -U deepagents-code` or upgrade with the package manager ori Run \
             manually: uv tool install -U deepagents-code "
        ),
        "{text}"
    );
    assert!(sandbox.home().join("AppData").exists() || sandbox.home().join(".cache").exists());
}

#[tokio::test]
async fn update_when_current_unreachable_or_prerelease() {
    let _serial = SERIAL.lock().await;
    let sandbox = Sandbox::new("current");
    let pypi = fake_pypi(vec![("/pypi/deepagents-code/json", payload(VERSION, json!([])))]).await;
    let updater = sandbox.updater(&pypi.url);
    let (mut io, out, _) = new_io();
    assert_eq!(run_update(&updater, &mut io, false).await, 0);
    assert_eq!(
        out.text(),
        format!(
            "Checking for updates...\nAlready on the latest version (v{VERSION}, released 3d ago).\n"
        )
    );

    let offline = sandbox.updater("http://127.0.0.1:9/pypi/deepagents-code/json");
    let (mut io, out, _) = new_io();
    std::fs::remove_file(sandbox.profile().join(".state/latest_version.json")).unwrap();
    assert_eq!(run_update(&offline, &mut io, false).await, 1);
    assert_eq!(
        out.text(),
        "Checking for updates...\nWarning: Could not determine the latest version. Check your \
         network and try again.\n"
    );

    let (mut io, out, _) = new_io();
    assert_eq!(run_update(&updater, &mut io, true).await, 1);
    assert_eq!(
        out.text(),
        "Error: Pre-release updates aren't supported for this install. Reinstall with \
         pre-releases enabled:\n  curl -LsSf https://langch.in/dcode | \
         DEEPAGENTS_CODE_PRERELEASE=\"allow\" bash\n"
    );
}

#[tokio::test]
async fn update_to_a_release_pinning_a_prerelease_is_refused() {
    let _serial = SERIAL.lock().await;
    let sandbox = Sandbox::new("pins");
    let pypi = fake_pypi(vec![(
        "/pypi/deepagents-code/json",
        payload("0.2.19", json!(["deepagents==0.7.0a7"])),
    )])
    .await;
    let (mut io, out, _) = new_io();
    assert_eq!(run_update(&sandbox.updater(&pypi.url), &mut io, false).await, 1);
    assert!(out.text().ends_with("DEEPAGENTS_CODE_PRERELEASE=\"allow\" bash\n"), "{}", out.text());
    // The per-release metadata of a version not in the cache.
    let pypi = fake_pypi(vec![(
        "/pypi/deepagents-code/1.0.0/json",
        json!({"info": {"requires_dist": ["deepagents==0.8.0rc1"]}}),
    )])
    .await;
    let updater = sandbox.updater(&pypi.url);
    assert!(updater.release_requires_prereleases("1.0.0").await);
    assert!(updater.release_requires_prereleases("1.0.0").await);
    assert_eq!(pypi.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn update_lock_and_debug_mode() {
    let _serial = SERIAL.lock().await;
    let sandbox = Sandbox::new("lock");
    sandbox.seed_cache("0.2.19", 10, 3);
    let updater = sandbox.updater("http://127.0.0.1:9/pypi/deepagents-code/json");
    let lock_path = updater.lock_file();
    std::fs::create_dir_all(lock_path.parent().unwrap()).unwrap();
    let held = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&lock_path)
        .unwrap();
    held.try_lock().unwrap();
    let (mut io, out, _) = new_io();
    assert_eq!(run_update(&updater, &mut io, false).await, 1);
    assert_eq!(
        out.text(),
        "Another dcode session is currently updating. Try again after it finishes.\n"
    );
    held.unlock().unwrap();

    let mut debug = updater.clone();
    debug.env.set("DEEPAGENTS_CODE_DEBUG_UPDATE", "1");
    let (mut io, out, _) = new_io();
    assert_eq!(run_update(&debug, &mut io, false).await, 0);
    assert_eq!(
        out.text(),
        format!(
            "Update available: v0.2.19 (released 3d ago). Currently installed: {VERSION} (10 days \
             old). Upgrading...\nSkipped update install (debug mode).\n"
        )
    );
}

#[tokio::test]
async fn update_install_and_uninstall_subcommands() {
    let _serial = SERIAL.lock().await;
    let sandbox = Sandbox::new("cli");
    sandbox.seed_cache("0.2.19", 2, 0);
    let cli = sandbox.cli();
    let (code, out, _) = run(&cli, &["update"], Stdin::Terminal).await;
    assert_eq!(code, 1);
    let flat = out.replace('\n', " ");
    assert!(
        flat.starts_with(&format!(
            "Update available: v0.2.19 (released 1h ago). Currently installed: {VERSION}. Upgrading... Update log: "
        )),
        "{out}"
    );
    assert!(out.ends_with("Run manually: uv tool install -U deepagents-code\n"), "{out}");

    let (code, out, _) = run(&cli, &["install", "daytona"], Stdin::Terminal).await;
    assert_eq!(
        (code, out.as_str()),
        (0, "Extra 'daytona' is already included in this build of dcode.\n")
    );

    let (code, out, _) = run(&cli, &["install", "fireworks"], Stdin::Terminal).await;
    assert_eq!(code, 1);
    let flat = out.replace('\n', " ");
    assert!(flat.starts_with("Installing extra 'fireworks'... Install log: "), "{out}");
    assert!(
        flat.contains(
            " Install failed: tras without knowing which environment provides `dcode`. Reinstall with `curl -LsSf https://langch.in/dcode | \
             DEEPAGENTS_CODE_EXTRAS=fireworks bash` to switch to a uv-managed tool install with \
             extras. Log: "
        ),
        "{out}"
    );
    assert!(
        flat.ends_with(
            "-update.log Run manually: curl -LsSf https://langch.in/dcode | \
             DEEPAGENTS_CODE_EXTRAS=fireworks bash "
        ),
        "{out}"
    );

    let (code, out, _) = run(&cli, &["install", "not-listed"], Stdin::Piped(String::new())).await;
    assert_eq!(code, 2);
    assert!(out.starts_with(
        "Warning: 'not-listed' is not a known extra.\nKnown extras: agentcore, anthropic, baseten,"
    ));
    assert!(
        out.replace('\n', " ").ends_with(
            "Error: Refusing unknown extra in non-interactive mode. Pass --yes to override. "
        ),
        "{out}"
    );

    let (code, out, _) = run(&cli, &["install"], Stdin::Terminal).await;
    assert_eq!(code, 2);
    assert!(out.contains("dcode install NAME"));

    let (code, out, _) = run(&cli, &["install", "-bad"], Stdin::Terminal).await;
    assert_eq!(code, 2, "{out}");

    let (code, out, _) =
        run(&cli, &["install", "langchain-x", "--package"], Stdin::Piped(String::new())).await;
    assert_eq!(code, 2);
    assert!(
        out.replace('\n', " ").ends_with(
            "Error: Refusing package install in non-interactive mode. Pass --yes to proceed. "
        ),
        "{out}"
    );
    let (code, out, _) =
        run(&cli, &["install", "langchain-x", "--package", "--yes"], Stdin::Terminal).await;
    assert_eq!(code, 1);
    assert!(out.contains("Installing package 'langchain-x'...\n"), "{out}");
    assert!(out.contains("Install failed: "), "{out}");

    let (code, out, _) = run(&cli, &["uninstall", "ollama"], Stdin::Terminal).await;
    assert_eq!(code, 1);
    assert_eq!(
        out.replace('\n', " "),
        "Error: Unsupported install method detected — cannot remove extras without knowing which \
         environment provides `dcode`. "
    );
    let (code, out, _) = run(&cli, &["uninstall", "bad name"], Stdin::Terminal).await;
    assert_eq!((code, out.as_str()), (2, "Error: Invalid extra name 'bad name'.\n"));
}

async fn flags(sandbox: &Sandbox, env: &Env, argv: &[&str]) -> (Option<i32>, String, String) {
    let args = parse_args(&argv.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>()).unwrap();
    let paths = sandbox.paths();
    let config = Config::load(&paths.config_file());
    let command = args.command_path();
    let cwd = sandbox.root.join("project");
    let ctx = CommandContext {
        ns: &args.main,
        command: &command,
        paths: &paths,
        config: &config,
        env,
        cwd: &cwd,
        json_output: false,
        stdin: &Stdin::Piped(String::new()),
        stdout_is_terminal: false,
        prog: "dcode",
        glyphs: &ASCII_GLYPHS,
        width: 78,
    };
    let (mut io, out, err) = new_io();
    let code = run_update_flags(&ctx, &mut io).await;
    (code, out.text(), err.text())
}

#[tokio::test]
async fn main_parser_flags() {
    let _serial = SERIAL.lock().await;
    let sandbox = Sandbox::new("flags");
    let env = sandbox.env();
    assert_eq!(flags(&sandbox, &env, &[]).await.0, None);
    let (code, _, err) = flags(&sandbox, &env, &["--prerelease"]).await;
    assert_eq!(
        (code, err.as_str()),
        (Some(2), "Error: --prerelease requires --update or the update subcommand\n")
    );
    let (code, out, _) = flags(&sandbox, &env, &["--package"]).await;
    assert_eq!(code, Some(2));
    assert_eq!(
        out,
        "Error: --package requires `dcode install <package> --package` (or the `--install\n<package>` alias).\n"
    );
    let (code, out, _) = flags(&sandbox, &env, &["--install", "modal"]).await;
    assert_eq!(
        (code, out.as_str()),
        (Some(0), "Extra 'modal' is already included in this build of dcode.\n")
    );
    let (code, out, _) = flags(&sandbox, &env, &["--uninstall", "modal"]).await;
    assert_eq!(code, Some(1), "{out}");

    let (code, out, _) = flags(&sandbox, &env, &["--auto-update"]).await;
    assert_eq!((code, out.as_str()), (Some(0), "Auto-updates disabled.\n"));
    let config = std::fs::read_to_string(sandbox.profile().join("config.toml")).unwrap();
    assert_eq!(config, "[update]\nauto_update = false\n");
    let (code, out, _) = flags(&sandbox, &env, &["--auto-update"]).await;
    assert_eq!((code, out.as_str()), (Some(0), "Auto-updates enabled.\n"));
    let mut forced = env.clone();
    forced.set("DEEPAGENTS_CODE_AUTO_UPDATE", "0");
    let (code, out, _) = flags(&sandbox, &forced, &["--auto-update"]).await;
    assert_eq!(code, Some(0));
    assert_eq!(
        out,
        "Preference saved, but auto-updates remain disabled due to\nDEEPAGENTS_CODE_AUTO_UPDATE.\n"
    );
}

#[tokio::test]
async fn startup_auto_update_announces_fails_then_cools_down() {
    let _serial = SERIAL.lock().await;
    let sandbox = Sandbox::new("startup");
    sandbox.seed_cache("0.2.19", 10, 3);
    let updater = sandbox.updater("http://127.0.0.1:9/pypi/deepagents-code/json");

    let (mut io, out, _) = new_io();
    run_startup_auto_update(&updater, &mut io, false).await;
    assert_eq!(
        out.text(),
        format!(
            "dcode now updates automatically by default. v0.2.19 will be installed on the next \
             launch.\nTo opt out, set [update].auto_update = false in config.toml or \
             DEEPAGENTS_CODE_AUTO_UPDATE=0 (or run dcode --auto-update to toggle it off \
             now).\nContinuing with v{VERSION} for now.\n"
        )
    );

    let (mut io, out, _) = new_io();
    run_startup_auto_update(&updater, &mut io, false).await;
    let text = out.text();
    assert!(
        text.starts_with(&format!(
            "Updating dcode from v{VERSION} to v0.2.19 (released 3d ago)...\nUpdate log: "
        )),
        "{text}"
    );
    assert!(
        text.ends_with(&format!(
            "Run manually: uv tool install -U deepagents-code\nContinuing with v{VERSION}.\n"
        )),
        "{text}"
    );

    let (mut io, out, _) = new_io();
    run_startup_auto_update(&updater, &mut io, false).await;
    assert_eq!(
        out.text(),
        format!(
            "Warning: Skipping automatic update to v0.2.19; the last attempt did not complete. \
             Run dcode update to retry.\nContinuing with v{VERSION}.\n"
        )
    );
    let state: Value = serde_json::from_str(
        &std::fs::read_to_string(sandbox.profile().join(".state/update_state.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(state["startup_auto_update_failed_version"], "0.2.19");
    assert_eq!(state["startup_auto_update_deferred"], false);

    // A resumed launch starts its grace period and skips the update path.
    let (mut io, out, _) = new_io();
    run_startup_auto_update(&updater, &mut io, true).await;
    assert_eq!(out.text(), "");

    // Disabled checks skip everything.
    let mut off = updater.clone();
    off.env.set("DEEPAGENTS_CODE_NO_UPDATE_CHECK", "0");
    assert!(!off.is_update_check_enabled());
    let (mut io, out, _) = new_io();
    run_startup_auto_update(&off, &mut io, false).await;
    assert_eq!(out.text(), "");
}

#[tokio::test]
async fn exit_banner_is_throttled() {
    let _serial = SERIAL.lock().await;
    let sandbox = Sandbox::new("banner");
    let pypi = fake_pypi(vec![("/pypi/deepagents-code/json", payload("0.2.19", json!([])))]).await;
    let updater = sandbox.updater(&pypi.url);
    let latest = background_update_check(&updater, false).await.unwrap();
    assert_eq!(latest, "0.2.19");
    let (mut io, out, _) = new_io();
    print_exit_update_banner(&updater, &mut io, &latest);
    assert_eq!(
        out.text(),
        format!(
            "\nUpdate available: v0.2.19 (released 3d ago). Currently installed: {VERSION} (10 \
             days old).\nRun: uv tool install -U deepagents-code\n"
        )
    );
    let (mut io, out, _) = new_io();
    print_exit_update_banner(&updater, &mut io, &latest);
    assert_eq!(out.text(), "");
    let config = sandbox.profile().join("config.toml");
    std::fs::write(&config, "[update]\nauto_update = false\ncheck = false\n").unwrap();
    assert!(background_update_check(&updater, false).await.is_none());
    assert!(!updater.is_auto_update_enabled());
    assert!(Path::new(&config).exists());
}
