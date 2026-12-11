//! `dcode tools`: the catalog and the managed ripgrep installer against a
//! local fake release server (no network).
#![allow(clippy::unwrap_used)]

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use deepagents_cli::env::Env;
use deepagents_cli::model::ModelFactory;
use deepagents_cli::paths::Paths;
use deepagents_cli::stream::Io;
use deepagents_cli::tools_cmd::ripgrep::{EnsureError, Installer, sha256_file};
use deepagents_cli::tools_cmd::{
    ToolCatalog, ToolEntry, ToolGroup, UnavailableServer, first_line, render_catalog, truncate,
};
use deepagents_cli::{Cli, Stdin};
use serde_json::Value;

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
            .join(format!("dcode-tools-{name}-{}-{nanos:x}", std::process::id()));
        std::fs::create_dir_all(root.join("home").join(".deepagents")).unwrap();
        std::fs::create_dir_all(root.join("project").join(".git")).unwrap();
        Self { root }
    }

    fn home(&self) -> PathBuf {
        self.root.join("home")
    }

    fn env(&self, extra: &[(&str, &str)]) -> Env {
        let home = self.home().display().to_string();
        let mut env = Env::from_pairs([
            ("HOME", home.clone()),
            ("USERPROFILE", home),
            ("PATH", String::new()),
            ("DEEPAGENTS_CODE_UI_CHARSET_MODE", "ascii".into()),
        ]);
        for (k, v) in extra {
            env.set(*k, *v);
        }
        env
    }

    fn cli(&self, extra: &[(&str, &str)]) -> Cli {
        let factory: ModelFactory = Arc::new(|_| Err("no model in this test".into()));
        Cli {
            env: self.env(extra),
            cwd: self.root.join("project"),
            model_factory: factory,
            prog: "dcode".into(),
            stdout_is_terminal: false,
        }
    }

    fn installer(&self, base: &str) -> Installer {
        let paths = Paths::at(self.home().join(".deepagents"), Some(self.home()));
        let mut installer = Installer::for_installation(&paths, &self.env(&[]));
        installer.bin_dir = self.root.join("install").join("bin");
        installer.release_url_prefix = base.to_owned();
        installer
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
    let code = cli.run(&argv, Stdin::Piped(String::new()), &mut io, reader, None).await;
    (code, out.text(), err.text())
}

/// Serves `files` by path; everything else is a 404.
fn release_server(files: Vec<(String, Vec<u8>)>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            let _ = reader.read_line(&mut line);
            loop {
                let mut header = String::new();
                if reader.read_line(&mut header).is_err() || header.trim().is_empty() {
                    break;
                }
            }
            let path = line.split_whitespace().nth(1).unwrap_or_default().to_owned();
            let body = files.iter().find(|(p, _)| *p == path).map(|(_, b)| b.clone());
            let (status, body) = match body {
                Some(b) => ("200 OK", b),
                None => ("404 Not Found", Vec::new()),
            };
            let head = format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(&body);
        }
    });
    base
}

fn tar_gz(name: &str, data: &[u8]) -> Vec<u8> {
    let mut header = [0u8; 512];
    header[..name.len()].copy_from_slice(name.as_bytes());
    header[100..107].copy_from_slice(b"0000755");
    header[124..135].copy_from_slice(format!("{:011o}", data.len()).as_bytes());
    header[156] = b'0';
    header[257..263].copy_from_slice(b"ustar\0");
    header[148..156].copy_from_slice(b"        ");
    let sum: u32 = header.iter().map(|b| u32::from(*b)).sum();
    header[148..155].copy_from_slice(format!("{sum:06o}\0").as_bytes());
    let mut tar = header.to_vec();
    tar.extend_from_slice(data);
    tar.resize(512 + data.len().div_ceil(512) * 512 + 1024, 0);
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(&tar).unwrap();
    encoder.finish().unwrap()
}

fn zip_archive(name: &str, data: &[u8]) -> Vec<u8> {
    let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    writer.start_file(name, zip::write::SimpleFileOptions::default()).unwrap();
    writer.write_all(data).unwrap();
    writer.finish().unwrap().into_inner()
}

fn sha_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn catalog_text_matches_python() {
    let catalog = ToolCatalog {
        groups: vec![
            ToolGroup {
                label: "Built-in".into(),
                source: "built-in",
                tools: vec![
                    ToolEntry { name: "ls".into(), description: "List files.".into() },
                    ToolEntry { name: "read_file".into(), description: "x".repeat(100) },
                ],
            },
            ToolGroup { label: "empty".into(), source: "mcp", tools: Vec::new() },
        ],
        unavailable: vec![
            UnavailableServer { name: "a".into(), status: "error".into(), detail: "boom".into() },
            UnavailableServer {
                name: "off".into(),
                status: "disabled".into(),
                detail: String::new(),
            },
        ],
        mcp_error: Some("MCP discovery failed; showing built-in tools only.".into()),
    };
    let text = render_catalog(&catalog, 40, "...");
    let expected = format!(
        "\n2 tools available\n\nBuilt-in\n  ls         List files.\n  read_file  {}...\n\nUnavailable MCP servers\n  a    error: boom\n  off  disabled by user\n\nNote: MCP discovery failed; showing\nbuilt-in tools only.\n\n",
        "x".repeat(24)
    );
    assert_eq!(text, expected);
    assert_eq!(truncate("abcdef", 2, "..."), "ab");
    assert_eq!(truncate("abc def", 6, "..."), "abc...");
    assert_eq!(first_line("\n  Echo   text.\nmore"), "Echo text.");
}

#[tokio::test]
async fn install_skips_when_offline_or_system() {
    let sandbox = Sandbox::new("optout");
    let (code, out, _) =
        run(&sandbox.cli(&[("DEEPAGENTS_CODE_OFFLINE", "1")]), &["tools", "install", "--json"])
            .await;
    assert_eq!(code, 0);
    let value: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(value["command"], "tools install");
    assert_eq!(value["data"]["status"], "skipped");
    assert_eq!(value["data"]["ok"], true);
    assert_eq!(
        value["data"]["message"],
        "Skipped managed ripgrep install: DEEPAGENTS_CODE_OFFLINE is set. Unset it to download the managed binary."
    );

    let (code, out, _) = run(
        &sandbox.cli(&[("DEEPAGENTS_CODE_RIPGREP_INSTALLER", "system")]),
        &["tools", "install", "--json"],
    )
    .await;
    assert_eq!(code, 0);
    let value: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(value["data"]["status"], "skipped");
    assert!(value["data"]["message"].as_str().unwrap().contains("=system."));
}

#[tokio::test]
async fn installs_from_a_verified_archive() {
    let sandbox = Sandbox::new("install");
    let windows = cfg!(windows);
    let (asset, archive) = if windows {
        ("ripgrep-test.zip", zip_archive("ripgrep-test/rg.exe", b"fake rg"))
    } else {
        ("ripgrep-test.tar.gz", tar_gz("ripgrep-test/rg", b"fake rg"))
    };
    let base = release_server(vec![(format!("/{asset}"), archive.clone())]);
    let mut installer = sandbox.installer(&base);
    installer.asset_override = Some((asset.into(), sha_hex(&archive)));
    let installed = installer.ensure_ripgrep().await.unwrap().unwrap();
    assert_eq!(installed, installer.managed_rg_path());
    assert_eq!(std::fs::read(&installed).unwrap(), b"fake rg");
    assert_eq!(sha256_file(&installed).unwrap(), sha_hex(b"fake rg"));
    // No temporary directories are left behind.
    let leftovers: Vec<_> = std::fs::read_dir(&installer.bin_dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().starts_with(".deepagents-"))
        .collect();
    assert!(leftovers.is_empty());
}

#[tokio::test]
async fn refuses_a_tampered_archive_and_reports_missing_artifacts() {
    let sandbox = Sandbox::new("tampered");
    let archive = zip_archive("rg.exe", b"evil");
    let base = release_server(vec![("/a.zip".into(), archive)]);
    let mut installer = sandbox.installer(&base);
    installer.asset_override = Some(("a.zip".into(), "0".repeat(64)));
    let error = installer.ensure_ripgrep().await.unwrap_err();
    assert!(matches!(error, EnsureError::ChecksumMismatch(_)), "{error:?}");
    assert!(!installer.managed_rg_path().exists());

    installer.asset_override = Some(("missing.zip".into(), "0".repeat(64)));
    let EnsureError::Unavailable { reason, message } =
        installer.ensure_ripgrep().await.unwrap_err()
    else {
        panic!("expected unavailable");
    };
    assert_eq!(reason, "artifact_not_found");
    assert!(message.starts_with("Managed ripgrep artifact for "), "{message}");
    assert!(message.ends_with(" was not found in pinned ripgrep 14.1.1. Install ripgrep manually, or try a newer dcode version."));
}

/// Builds the agent on the stack the binary gives its runtime
/// (`MAIN_STACK_SIZE`): its middleware chain is too deep for the default
/// test stack in debug builds.
#[test]
fn tools_list_shows_the_agent_tools() {
    let size = deepagents_cli::MAIN_STACK_SIZE;
    std::thread::Builder::new()
        .stack_size(size)
        .spawn(move || {
            tokio::runtime::Builder::new_multi_thread()
                .thread_stack_size(size)
                .enable_all()
                .build()
                .unwrap()
                .block_on(tools_list_shows_the_agent_tools_body());
        })
        .unwrap()
        .join()
        .unwrap();
}

async fn tools_list_shows_the_agent_tools_body() {
    let sandbox = Sandbox::new("list");
    let (code, out, err) = run(&sandbox.cli(&[]), &["--no-mcp", "tools", "list", "--json"]).await;
    assert_eq!(code, 0, "{err}");
    let value: Value = serde_json::from_str(out.trim()).unwrap();
    let names: Vec<&str> = value["data"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    for expected in [
        "fetch_url",
        "ls",
        "read_file",
        "write_file",
        "edit_file",
        "execute",
        "write_todos",
        "task",
    ] {
        assert!(names.contains(&expected), "{expected} missing from {names:?}");
    }
    assert_eq!(value["data"]["count"], names.len());
    assert_eq!(value["data"]["tools"][0]["group"], "Built-in");
    assert_eq!(value["data"]["tools"][0]["source"], "built-in");
    assert_eq!(value["data"]["mcp_error"], Value::Null);
}
