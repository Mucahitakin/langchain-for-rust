//! `dcode mcp` and the MCP runtime against a local fake MCP server with
//! OAuth (no network).
#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use deepagents_cli::env::Env;
use deepagents_cli::mcp::auth::{LoginFailure, OAuthInteraction, TokenStorage, login};
use deepagents_cli::mcp::tools::{mcp_tool_name, normalize_mcp_arguments, unique_mcp_tool_names};
use deepagents_cli::mcp::{
    LoadOptions, McpProviderToolSearch, McpToolMiddleware, middleware::supported_provider,
    resolve_and_load_mcp_tools, resolve_mcp_config, select_server,
};
use deepagents_cli::model::ModelFactory;
use deepagents_cli::paths::Paths;
use deepagents_cli::stream::Io;
use deepagents_cli::{Cli, Stdin};
use langchain_core::tools::Tool;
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
        let root =
            std::env::temp_dir().join(format!("dcode-mcp-{name}-{}-{nanos:x}", std::process::id()));
        std::fs::create_dir_all(root.join("home").join(".deepagents")).unwrap();
        std::fs::create_dir_all(root.join("project").join(".git")).unwrap();
        Self { root }
    }

    fn home(&self) -> PathBuf {
        self.root.join("home")
    }

    fn project(&self) -> PathBuf {
        self.root.join("project")
    }

    fn profile(&self) -> PathBuf {
        self.home().join(".deepagents")
    }

    fn paths(&self) -> Paths {
        Paths::resolve(&self.env()).unwrap()
    }

    fn env(&self) -> Env {
        let home = self.home().display().to_string();
        Env::from_pairs([
            ("HOME", home.clone()),
            ("USERPROFILE", home),
            ("BROWSER", "dcode-test-no-such-browser".into()),
            ("DEEPAGENTS_CODE_UI_CHARSET_MODE", "ascii".into()),
        ])
    }

    fn cli(&self) -> Cli {
        let factory: ModelFactory = Arc::new(|_| Err("no model in this test".into()));
        Cli {
            env: self.env(),
            cwd: self.project(),
            model_factory: factory,
            prog: "dcode".into(),
            stdout_is_terminal: false,
        }
    }

    fn user_config(&self, value: &Value) {
        std::fs::write(self.profile().join(".mcp.json"), value.to_string()).unwrap();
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

// ---------------------------------------------------------------------------
// A fake MCP server (streamable HTTP, JSON responses) with OAuth.
// ---------------------------------------------------------------------------

struct FakeServer {
    base: String,
    log: Arc<Mutex<Vec<String>>>,
}

struct Request {
    method: String,
    path: String,
    headers: BTreeMap<String, String>,
    body: String,
}

fn read_request(stream: &mut TcpStream) -> Option<Request> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut line = String::new();
    reader.read_line(&mut line).ok()?;
    let mut parts = line.split_whitespace();
    let method = parts.next()?.to_owned();
    let path = parts.next()?.to_owned();
    let mut headers = BTreeMap::new();
    loop {
        let mut header = String::new();
        reader.read_line(&mut header).ok()?;
        let header = header.trim_end();
        if header.is_empty() {
            break;
        }
        if let Some((k, v)) = header.split_once(':') {
            headers.insert(k.trim().to_lowercase(), v.trim().to_owned());
        }
    }
    let length: usize = headers.get("content-length").and_then(|l| l.parse().ok()).unwrap_or(0);
    let mut body = vec![0u8; length];
    reader.read_exact(&mut body).ok()?;
    Some(Request { method, path, headers, body: String::from_utf8_lossy(&body).into_owned() })
}

fn respond(stream: &mut TcpStream, status: &str, headers: &[(&str, String)], body: &str) {
    let mut text =
        format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n", body.len());
    for (k, v) in headers {
        text.push_str(&format!("{k}: {v}\r\n"));
    }
    text.push_str("\r\n");
    text.push_str(body);
    let _ = stream.write_all(text.as_bytes());
    let _ = stream.flush();
}

impl FakeServer {
    fn start(require_auth: bool) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let log = Arc::new(Mutex::new(Vec::new()));
        let (base_t, log_t) = (base.clone(), Arc::clone(&log));
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let (base, log) = (base_t.clone(), Arc::clone(&log_t));
                std::thread::spawn(move || {
                    if let Some(request) = read_request(&mut stream) {
                        log.lock().unwrap().push(format!("{} {}", request.method, request.path));
                        handle(&mut stream, &request, &base, require_auth);
                    }
                });
            }
        });
        Self { base, log }
    }

    fn url(&self) -> String {
        format!("{}/mcp", self.base)
    }
}

fn handle(stream: &mut TcpStream, request: &Request, base: &str, require_auth: bool) {
    let json_type = ("Content-Type", "application/json".to_owned());
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/.well-known/oauth-protected-resource/mcp") => respond(
            stream,
            "200 OK",
            &[json_type],
            &json!({"resource": format!("{base}/mcp"), "authorization_servers": [base]})
                .to_string(),
        ),
        ("GET", "/.well-known/oauth-authorization-server") => respond(
            stream,
            "200 OK",
            &[json_type],
            &json!({
                "issuer": base,
                "authorization_endpoint": format!("{base}/authorize"),
                "token_endpoint": format!("{base}/token"),
                "registration_endpoint": format!("{base}/register"),
                "response_types_supported": ["code"],
                "code_challenge_methods_supported": ["S256"],
            })
            .to_string(),
        ),
        ("POST", "/register") => {
            let mut info: Value = serde_json::from_str(&request.body).unwrap_or(json!({}));
            info["client_id"] = json!("client-1");
            respond(stream, "201 Created", &[json_type], &info.to_string());
        }
        ("POST", "/token") => {
            let ok =
                request.body.contains("code=code-1") && request.body.contains("code_verifier=");
            if ok {
                respond(
                    stream,
                    "200 OK",
                    &[json_type],
                    &json!({"access_token": "tok-1", "token_type": "Bearer", "expires_in": 3600, "refresh_token": "r-1"})
                        .to_string(),
                );
            } else {
                respond(stream, "400 Bad Request", &[json_type], r#"{"error":"invalid_grant"}"#);
            }
        }
        (_, "/mcp") => {
            let authorized =
                request.headers.get("authorization").map(String::as_str) == Some("Bearer tok-1");
            if require_auth && !authorized {
                respond(
                    stream,
                    "401 Unauthorized",
                    &[(
                        "WWW-Authenticate",
                        format!(
                            "Bearer resource_metadata=\"{base}/.well-known/oauth-protected-resource/mcp\""
                        ),
                    )],
                    "",
                );
                return;
            }
            if request.method != "POST" {
                respond(stream, "405 Method Not Allowed", &[], "");
                return;
            }
            let message: Value = serde_json::from_str(&request.body).unwrap_or(Value::Null);
            let Some(id) = message.get("id").cloned() else {
                respond(stream, "202 Accepted", &[], "");
                return;
            };
            let result = match message["method"].as_str().unwrap_or_default() {
                "initialize" => json!({
                    "protocolVersion": message["params"]["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "fake", "version": "1.0"},
                }),
                "tools/list" => json!({"tools": [
                    {"name": "echo", "description": "Echo text.\nSecond line.", "inputSchema": {
                        "type": "object",
                        "properties": {"text": {"type": "string"}, "count": {"type": "integer"}},
                        "required": ["text"],
                    }},
                    {"name": "tool.name", "description": "Dotted.", "inputSchema": {"type": "object"}},
                ]}),
                "tools/call" => json!({"content": [{"type": "text", "text": format!(
                    "echo:{}", message["params"]["arguments"]
                )}]}),
                _ => json!({}),
            };
            respond(
                stream,
                "200 OK",
                &[json_type],
                &json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string(),
            );
        }
        _ => respond(stream, "404 Not Found", &[], ""),
    }
}

/// Answers the OAuth prompts like a person pasting the callback URL.
#[derive(Default)]
struct PasteBack {
    shown: Vec<String>,
    notices: Vec<String>,
    success: Vec<String>,
}

#[async_trait]
impl OAuthInteraction for PasteBack {
    async fn show_authorize_url(&mut self, url: &str, _opened_in_browser: bool) {
        self.shown.push(url.to_owned());
    }

    async fn request_callback_url(&mut self) -> Result<String, LoginFailure> {
        let url = self.shown.last().cloned().unwrap_or_default();
        let state = url
            .split(['?', '&'])
            .find_map(|p| p.strip_prefix("state="))
            .unwrap_or_default()
            .to_owned();
        Ok(format!("http://localhost:1/callback?code=code-1&state={state}"))
    }

    async fn show_device_code(
        &mut self,
        _verification_uri: &str,
        _user_code: &str,
        _expires_in: i64,
    ) {
    }

    async fn show_success(&mut self, message: &str) {
        self.success.push(message.to_owned());
    }

    async fn show_notice(&mut self, message: &str) {
        self.notices.push(message.to_owned());
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn tool_names_match_python() {
    assert_eq!(mcp_tool_name("srv", "echo"), "srv_echo");
    assert_eq!(mcp_tool_name("srv", "tool.name"), "srv_tool_name_cec758fb310c");
    assert_eq!(
        mcp_tool_name("my server", &"x".repeat(80)),
        "my_server_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx_6eae7ab4334e"
    );
    let ids = vec![("a".to_owned(), "b_c".to_owned()), ("a_b".to_owned(), "c".to_owned())];
    let names = unique_mcp_tool_names(&ids);
    assert_eq!(names[&ids[0]], "a_b_c");
    assert_eq!(names[&ids[1]], "a_b_c_1");
}

#[test]
fn empty_optional_strings_are_dropped() {
    let schema = json!({"properties": {"a": {"type": "string"}, "b": {"type": "integer"}, "r": {"type": "string"}}, "required": ["r"]});
    let args = json!({"a": "", "b": "", "r": "", "c": ""});
    assert_eq!(normalize_mcp_arguments(&args, Some(&schema)), json!({"b": "", "r": ""}));
}

#[test]
fn provider_tool_search_support_matches_python() {
    assert_eq!(supported_provider("anthropic", "claude-sonnet-4-6"), Some("anthropic"));
    assert_eq!(supported_provider("anthropic", "claude-opus-4-5-20251101"), Some("anthropic"));
    assert_eq!(supported_provider("anthropic", "claude-3-haiku"), None);
    assert_eq!(supported_provider("openai", "openai/gpt-5.5"), Some("openai"));
    assert_eq!(supported_provider("openai", "gpt-4o"), None);
    let _ = McpProviderToolSearch::new(&[]);
    let _ = McpToolMiddleware::new(120.0);
}

#[tokio::test]
async fn mcp_config_lists_discovery_paths() {
    let sandbox = Sandbox::new("config");
    std::fs::write(sandbox.project().join(".mcp.json"), "{}").unwrap();
    let (code, out, _) = run(&sandbox.cli(), &["mcp", "config"]).await;
    assert_eq!(code, 0);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "MCP config discovery paths (lowest to highest precedence):");
    let user = sandbox.paths().display(&sandbox.profile().join(".mcp.json"));
    assert_eq!(lines[1], format!("  [missing]  {user:<36}  (user-level)"));
    assert_eq!(lines[2], "  [missing]  <project-root>/.deepagents/.mcp.json  (project subdir)");
    assert_eq!(lines[3], "  [  found]  <project-root>/.mcp.json              (project root)");
    assert_eq!(lines[5], "<project-root> = nearest ancestor with `.git`, else current directory.");
}

#[tokio::test]
async fn mcp_login_without_configs() {
    let sandbox = Sandbox::new("noconfig");
    let (code, out, err) = run(&sandbox.cli(), &["mcp", "login"]).await;
    assert_eq!(code, 2);
    assert_eq!(out, "");
    assert_eq!(
        err,
        "No MCP config file found in any auto-discovered location. Pass --mcp-config <path>, or \
         run `dcode mcp login --help` to see the search paths and config format.\n"
    );
}

#[tokio::test]
async fn mcp_login_unknown_server() {
    let sandbox = Sandbox::new("unknown");
    sandbox.user_config(&json!({"mcpServers": {"b": {"command": "x"}, "a": {"command": "y"}}}));
    let (code, _, err) = run(&sandbox.cli(), &["mcp", "login", "nope"]).await;
    assert_eq!(code, 1);
    let path = sandbox.profile().join(".mcp.json");
    assert_eq!(
        err,
        format!("Server 'nope' not found in {}. Known servers: ['a', 'b']\n", path.display())
    );
}

#[tokio::test]
async fn untrusted_project_servers_are_skipped_with_a_notice() {
    let sandbox = Sandbox::new("untrusted");
    let project_file = sandbox.project().join(".mcp.json");
    std::fs::write(&project_file, json!({"mcpServers": {"p": {"command": "x"}}}).to_string())
        .unwrap();
    sandbox.user_config(
        &json!({"mcpServers": {"u": {"url": "http://127.0.0.1:9/mcp", "auth": "oauth"}}}),
    );
    let (code, out, err) = run(&sandbox.cli(), &["mcp", "login"]).await;
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        err,
        format!(
            "Skipping untrusted project MCP server entries (not yet approved or disabled): {}. \
             Approve them by running `dcode` in this project, or pass --mcp-config <path> to use \
             the file explicitly.\n",
            project_file.display()
        )
    );
    assert_eq!(
        out,
        "MCP servers needing login:\n  u\n\nRun `dcode mcp login <server>` to authenticate.\n"
    );
}

#[tokio::test]
async fn oauth_login_then_tools_load_with_the_stored_token() {
    let sandbox = Sandbox::new("oauth");
    let server = FakeServer::start(true);
    let config = json!({"mcpServers": {"srv": {"url": server.url(), "auth": "oauth"}}});
    sandbox.user_config(&config);
    let (paths, env) = (sandbox.paths(), sandbox.env());

    // Before login: the server needs it, and the runtime reports it.
    let (code, out, _) = run(&sandbox.cli(), &["mcp", "login"]).await;
    assert_eq!(code, 0);
    assert!(out.starts_with("MCP servers needing login:\n  srv\n"), "{out}");
    let options = LoadOptions {
        explicit_config_path: None,
        no_mcp: false,
        trust_project_mcp: None,
        cwd: sandbox.project(),
        additional_configs: Vec::new(),
    };
    let loaded = resolve_and_load_mcp_tools(&paths, &env, &json!({}), &options).await.unwrap();
    assert!(loaded.tools.is_empty());
    assert_eq!(loaded.server_infos[0].status, "unauthenticated");
    assert_eq!(
        loaded.server_infos[0].error.as_deref(),
        Some("MCP server 'srv' needs re-authentication.")
    );

    // Login through discovery, registration, PKCE and the token exchange.
    let resolution = resolve_mcp_config(&paths, &env, &sandbox.project(), None, None).unwrap();
    let selected = select_server(&resolution, "srv").unwrap();
    let mut ui = PasteBack::default();
    login(&paths, &env, "srv", &selected, &mut ui).await.unwrap();
    assert_eq!(ui.success, vec!["Logged in to MCP server 'srv'.".to_owned()]);
    let authorize = &ui.shown[0];
    assert!(
        authorize.starts_with(&format!(
            "{}/authorize?response_type=code&client_id=client-1",
            server.base
        ))
    );
    assert!(authorize.contains("code_challenge_method=S256"));
    let storage = TokenStorage::new(&paths, "srv", Some(&server.url()), None).unwrap();
    assert_eq!(storage.get_tokens().unwrap().unwrap().access_token, "tok-1");
    let log = server.log.lock().unwrap().clone();
    assert!(log.contains(&"POST /register".to_owned()), "{log:?}");
    assert!(log.contains(&"POST /token".to_owned()), "{log:?}");

    let (code, out, _) = run(&sandbox.cli(), &["mcp", "login"]).await;
    assert_eq!((code, out.as_str()), (0, "No MCP servers need login.\n"));

    // The runtime now connects with the bearer token.
    let loaded = resolve_and_load_mcp_tools(&paths, &env, &json!({}), &options).await.unwrap();
    let info = &loaded.server_infos[0];
    assert_eq!(
        (info.status.as_str(), info.transport.as_str(), info.uses_oauth),
        ("ok", "http", true)
    );
    let names: Vec<&str> = loaded.tools.iter().map(|t| t.definition().name.as_str()).collect();
    assert_eq!(names, ["srv_echo", "srv_tool_name_cec758fb310c"]);
    let echo = &loaded.tools[0];
    let metadata = echo.metadata().unwrap();
    assert_eq!(metadata["_deepagents_code_mcp"], json!(true));
    assert_eq!(metadata["_deepagents_code_mcp_server"], json!("srv"));
    assert_eq!(metadata["_deepagents_code_mcp_tool"], json!("echo"));
    let answer = echo.call(json!({"text": "hi", "count": ""})).await.unwrap();
    assert!(answer.contains("echo:"), "{answer}");
    loaded.sessions.cleanup().await;
}

#[tokio::test]
async fn servers_without_login_are_reported_unauthenticated() {
    let sandbox = Sandbox::new("challenge");
    let server = FakeServer::start(true);
    sandbox.user_config(&json!({"mcpServers": {"srv": {"url": server.url()}}}));
    let options = LoadOptions {
        explicit_config_path: None,
        no_mcp: false,
        trust_project_mcp: None,
        cwd: sandbox.project(),
        additional_configs: Vec::new(),
    };
    let loaded = resolve_and_load_mcp_tools(&sandbox.paths(), &sandbox.env(), &json!({}), &options)
        .await
        .unwrap();
    let info = &loaded.server_infos[0];
    assert_eq!(info.status, "unauthenticated");
    assert_eq!(
        info.error.as_deref(),
        Some("MCP server 'srv' requires authentication; run `dcode mcp login srv`.")
    );
}

#[tokio::test]
async fn allowed_tools_filter_and_disabled_servers() {
    let sandbox = Sandbox::new("filter");
    let server = FakeServer::start(false);
    sandbox.user_config(&json!({"mcpServers": {
        "srv": {"url": server.url(), "allowedTools": ["ech*"]},
        "off": {"command": "nothing-here"},
    }}));
    std::fs::write(sandbox.profile().join("config.toml"), "[mcp]\ndisabled_servers = [\"off\"]\n")
        .unwrap();
    let options = LoadOptions {
        explicit_config_path: None,
        no_mcp: false,
        trust_project_mcp: None,
        cwd: sandbox.project(),
        additional_configs: Vec::new(),
    };
    let loaded = resolve_and_load_mcp_tools(&sandbox.paths(), &sandbox.env(), &json!({}), &options)
        .await
        .unwrap();
    let names: Vec<&str> = loaded.tools.iter().map(|t| t.definition().name.as_str()).collect();
    assert_eq!(names, ["srv_echo"]);
    let off = loaded.server_infos.iter().find(|i| i.name == "off").unwrap();
    assert_eq!(
        (off.status.as_str(), off.error.as_deref()),
        ("disabled", Some("Disabled by user (F2 to re-enable)."))
    );
    loaded.sessions.cleanup().await;
}

#[tokio::test]
async fn missing_explicit_config_is_fatal() {
    let sandbox = Sandbox::new("explicit");
    let options = LoadOptions {
        explicit_config_path: Some("missing.json".into()),
        no_mcp: false,
        trust_project_mcp: None,
        cwd: sandbox.project(),
        additional_configs: Vec::new(),
    };
    let error = resolve_and_load_mcp_tools(&sandbox.paths(), &sandbox.env(), &json!({}), &options)
        .await
        .unwrap_err();
    assert!(matches!(error, deepagents_cli::mcp::LoadMcpError::NotFound(_)), "{error}");
}
