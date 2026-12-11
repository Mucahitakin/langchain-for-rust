//! The command line with fake models: parsing, help, profile files, agents,
//! threads, headless runs and the interactive session, without a terminal.
#![allow(clippy::unwrap_used)]

use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use deepagents_cli::args::parse_args;
use deepagents_cli::config::Config;
use deepagents_cli::env::Env;
use deepagents_cli::glyphs::{ASCII_GLYPHS, Glyphs, UNICODE_GLYPHS};
use deepagents_cli::model::{ModelFactory, detect_provider, resolve_model};
use deepagents_cli::output::py_dumps;
use deepagents_cli::paths::{Paths, validate_agent_name};
use deepagents_cli::prompt::{PromptOptions, build_model_identity_section, get_system_prompt};
use deepagents_cli::shell::{ShellAllowList, is_shell_command_allowed, parse_shell_allow_list};
use deepagents_cli::stream::Io;
use deepagents_cli::threads::{format_relative_timestamp, format_timestamp};
use deepagents_cli::{Cli, Stdin};
use futures::{StreamExt, stream};
use langchain::language_models::{ChatModel, ChatRequest, ChunkStream};
use langchain::messages::{AiMessage, AiMessageChunk, ContentBlock, ContentDelta, ToolCall};
use serde_json::{Value, json};

/// Replies in order; streams text word by word and tool calls as chunks.
struct Scripted(Mutex<VecDeque<AiMessage>>);

#[async_trait]
impl ChatModel for Scripted {
    fn provider(&self) -> &str {
        "fake"
    }

    fn model_name(&self) -> &str {
        "scripted"
    }

    async fn generate(&self, _request: &ChatRequest) -> langchain::Result<AiMessage> {
        self.0
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| langchain::Error::InvalidInput("no more replies".into()))
    }

    async fn stream(&self, request: &ChatRequest) -> langchain::Result<ChunkStream> {
        let reply = self.generate(request).await?;
        let mut chunks = Vec::new();
        for (i, word) in reply.text().split(' ').enumerate() {
            let text = if i > 0 { format!(" {word}") } else { word.to_owned() };
            if !text.is_empty() {
                chunks.push(AiMessageChunk {
                    deltas: vec![ContentDelta::Text { index: 0, text }],
                    ..AiMessageChunk::default()
                });
            }
        }
        for (index, call) in reply.tool_calls().enumerate() {
            chunks.push(AiMessageChunk {
                deltas: vec![ContentDelta::ToolCall {
                    index: u32::try_from(index).unwrap() + 1,
                    id: Some(call.id.clone()),
                    name: Some(call.name.clone()),
                    args: call.args.to_string(),
                }],
                ..AiMessageChunk::default()
            });
        }
        Ok(stream::iter(chunks.into_iter().map(Ok)).boxed())
    }
}

fn text(reply: &str) -> AiMessage {
    AiMessage { content: vec![ContentBlock::text(reply)], ..AiMessage::default() }
}

fn call(name: &str, args: Value) -> AiMessage {
    AiMessage {
        content: vec![ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: "call_1".into(),
            name: name.into(),
            args,
        })],
        ..AiMessage::default()
    }
}

/// A buffer shared with an [`Io`].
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

/// A fresh directory with a home, a profile and a project.
struct Sandbox {
    root: PathBuf,
}

impl Sandbox {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!("dcode-test-{name}-{}", uuid_like()));
        std::fs::create_dir_all(root.join("home")).unwrap();
        std::fs::create_dir_all(root.join("project")).unwrap();
        Self { root }
    }

    fn home(&self) -> PathBuf {
        self.root.join("home")
    }

    fn project(&self) -> PathBuf {
        self.root.join("project")
    }

    fn profile(&self) -> PathBuf {
        self.root.join("home").join(".deepagents")
    }

    fn env(&self) -> Env {
        let home = self.home().display().to_string();
        Env::from_pairs([
            ("HOME", home.clone()),
            ("USERPROFILE", home),
            ("OPENAI_API_KEY", "test".into()),
            ("DEEPAGENTS_CODE_UI_CHARSET_MODE", "ascii".into()),
            // No managed ripgrep download from tests.
            ("DEEPAGENTS_CODE_RIPGREP_INSTALLER", "system".into()),
        ])
    }

    fn cli(&self, replies: Vec<AiMessage>) -> (Cli, Arc<Mutex<Vec<String>>>) {
        let model = Arc::new(Scripted(Mutex::new(replies.into())));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_by_factory = Arc::clone(&seen);
        let factory: ModelFactory = Arc::new(move |choice| {
            seen_by_factory.lock().unwrap().push(choice.spec());
            Ok(Arc::clone(&model) as Arc<dyn ChatModel>)
        });
        (
            Cli {
                env: self.env(),
                cwd: self.project(),
                model_factory: factory,
                prog: "dcode".into(),
                stdout_is_terminal: false,
            },
            seen,
        )
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn uuid_like() -> String {
    format!(
        "{:x}{:x}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    )
}

async fn run(cli: &Cli, argv: &[&str], stdin: Stdin, input: &str) -> (i32, String, String) {
    let (out, err) = (Buffer::default(), Buffer::default());
    let mut io = Io { stdout: Box::new(out.clone()), stderr: Box::new(err.clone()), quiet: false };
    let argv: Vec<String> = argv.iter().map(|s| (*s).to_owned()).collect();
    let reader = tokio::io::BufReader::new(std::io::Cursor::new(input.as_bytes().to_vec()));
    // Debug builds of the agent graph need more than a test thread's stack,
    // as the binaries give them.
    let code = std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(deepagents_cli::MAIN_STACK_SIZE)
            .spawn_scoped(scope, || {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(cli.run(&argv, stdin, &mut io, reader, None))
            })
            .unwrap()
            .join()
            .unwrap()
    });
    (code, out.text(), err.text())
}

/// Python's optional-tools notices of a non-interactive launch (no `rg` on
/// the test `PATH`, no Tavily key), checked once and then left out.
fn without_tool_notices(err: &str) -> &str {
    let rest = err.strip_prefix("Installing ripgrep...\n").unwrap();
    let rest = rest
        .strip_prefix(
            "Warning: ripgrep is not installed; the grep tool will use a slower fallback.\n",
        )
        .unwrap();
    let end = "suppress = [\"tavily\"]\n\n";
    let at = rest.find(end).unwrap();
    assert!(rest.contains("To suppress, edit "), "{rest}");
    assert!(rest.contains(
        "Warning: Web search is disabled \u{2014} TAVILY_API_KEY is not set.\nGet a key at \
         https://tavily.com\n\n"
    ));
    &rest[at + end.len()..]
}

fn strings(argv: &[&str]) -> Vec<String> {
    argv.iter().map(|s| (*s).to_owned()).collect()
}

#[test]
fn shell_allow_lists_match_python() {
    let list = parse_shell_allow_list(Some("ls,cat,grep")).unwrap();
    assert_eq!(
        list,
        Some(ShellAllowList::Commands(vec!["ls".into(), "cat".into(), "grep".into()]))
    );
    assert_eq!(parse_shell_allow_list(Some(" ALL ")).unwrap(), Some(ShellAllowList::All));
    assert_eq!(parse_shell_allow_list(Some("")).unwrap(), None);
    assert_eq!(parse_shell_allow_list(Some(" , ")).unwrap(), None);
    assert_eq!(
        parse_shell_allow_list(Some("ls,all")).unwrap_err(),
        "Cannot combine 'all' with other commands in --shell-allow-list. Use '--shell-allow-list all' alone to allow any command."
    );
    let recommended = parse_shell_allow_list(Some("recommended")).unwrap().unwrap();
    assert_eq!(recommended.names().len(), 25);
    let merged = parse_shell_allow_list(Some("ls,recommended,make")).unwrap().unwrap().names();
    assert_eq!(merged.first().map(String::as_str), Some("ls"));
    assert_eq!(merged.last().map(String::as_str), Some("make"));
    assert_eq!(merged.iter().filter(|c| *c == "ls").count(), 1);

    let list = Some(ShellAllowList::Commands(vec!["ls".into(), "cat".into(), "grep".into()]));
    let allowed = |c: &str| is_shell_command_allowed(c, list.as_ref());
    assert!(allowed("ls -la"));
    assert!(allowed("cat file.txt | grep foo"));
    assert!(allowed("ls && cat x; grep y z"));
    assert!(!allowed("rm -rf /"));
    assert!(!allowed("ls | rm x"));
    assert!(!allowed("ls $(rm -rf /)"));
    assert!(!allowed("cat x > y"));
    assert!(!allowed("ls $HOME"));
    assert!(!allowed("ls & rm x"));
    assert!(!allowed("cat 'unterminated"));
    assert!(!allowed("   "));
    assert!(!is_shell_command_allowed("ls", None));
    assert!(is_shell_command_allowed("rm -rf / > x", Some(&ShellAllowList::All)));
}

#[test]
fn providers_are_detected_like_python() {
    let env = Env::default();
    assert_eq!(detect_provider("gpt-5.5", &env), Some("openai"));
    assert_eq!(detect_provider("o3-mini", &env), Some("openai"));
    assert_eq!(detect_provider("claude-sonnet-4-5", &env), Some("anthropic"));
    assert_eq!(detect_provider("gemini-2.5-pro", &env), Some("google_genai"));
    assert_eq!(
        detect_provider("us.anthropic.claude-3-5-sonnet-20241022-v2:0", &env),
        Some("bedrock")
    );
    assert_eq!(detect_provider("mistral-large", &env), Some("mistralai"));
    assert_eq!(detect_provider("command-r", &env), Some("cohere"));
    assert_eq!(detect_provider("grok-4", &env), Some("xai"));
    assert_eq!(detect_provider("llama3", &env), None);
    let vertex = Env::from_pairs([("GOOGLE_CLOUD_PROJECT", "p")]);
    assert_eq!(detect_provider("claude-opus-4", &vertex), Some("google_anthropic_vertex"));
    assert_eq!(detect_provider("gemini-2.5-pro", &vertex), Some("google_vertexai"));

    let env = Env::from_pairs([("OPENAI_API_KEY", "k"), ("DEEPAGENTS_CODE_ANTHROPIC_API_KEY", "")]);
    let choice = resolve_model("gpt-5.5", &env, &Config::default()).unwrap();
    assert_eq!(
        (choice.provider.as_str(), choice.model_name.as_str(), choice.api_key.as_deref()),
        ("openai", "gpt-5.5", Some("k"))
    );
    assert_eq!(
        resolve_model("openai:gpt-5.5", &env, &Config::default()).unwrap().spec(),
        "openai:gpt-5.5"
    );
    // An empty prefixed variable hides the canonical one.
    let shadowed =
        Env::from_pairs([("ANTHROPIC_API_KEY", "k"), ("DEEPAGENTS_CODE_ANTHROPIC_API_KEY", "")]);
    assert_eq!(
        resolve_model("anthropic:claude-sonnet-4-5", &shadowed, &Config::default()).unwrap_err(),
        "No credentials found for provider 'anthropic'. Please set the ANTHROPIC_API_KEY environment variable."
    );
    assert_eq!(
        resolve_model("openai:", &env, &Config::default()).unwrap_err(),
        "Invalid model spec 'openai:': model name is required (e.g., 'anthropic:claude-sonnet-4-5' or 'claude-sonnet-4-5')"
    );
    assert_eq!(
        resolve_model(":gpt-5.5", &env, &Config::default()).unwrap().spec(),
        "openai:gpt-5.5"
    );
    assert_eq!(
        resolve_model("ollama:llama3", &Env::default(), &Config::default()).unwrap().spec(),
        "ollama:llama3"
    );
}

#[test]
fn arguments_parse_like_argparse() {
    let args =
        parse_args(&strings(&["threads", "ls", "--cwd", "-n", "5", "--no-relative"])).unwrap();
    assert_eq!(args.command, ["threads", "list"]);
    assert_eq!(
        (args.main.text("cwd"), args.main.int("limit"), args.main.tri("relative")),
        (Some(""), Some(5), Some(false))
    );
    let args = parse_args(&strings(&["--default-model"])).unwrap();
    assert_eq!(args.main.text("default_model"), Some("__SHOW__"));
}

#[test]
fn profile_paths_and_agent_names() {
    let home = std::env::temp_dir().join("dcode-paths-home");
    let env = Env::from_pairs([
        ("HOME", home.display().to_string()),
        ("USERPROFILE", home.display().to_string()),
    ]);
    let paths = Paths::resolve(&env).unwrap();
    assert_eq!(paths.root, home.join(".deepagents"));
    assert!(paths.uses_default_profile);
    assert_eq!(paths.sessions_file(), home.join(".deepagents").join(".state").join("sessions.db"));
    assert_eq!(
        paths.display(&paths.agent_skills_dir("agent").unwrap()),
        Path::new("~").join(".deepagents").join("agent").join("skills").display().to_string()
    );

    let mut relative = env.clone();
    relative.set("DEEPAGENTS_HOME", "profile");
    assert_eq!(
        Paths::resolve(&relative).unwrap_err(),
        "Invalid DEEPAGENTS_HOME 'profile': use an absolute path or a path beginning with '~/'."
    );
    relative.set("DEEPAGENTS_HOME", "~bob/x");
    assert!(Paths::resolve(&relative).unwrap_err().contains("'~user' forms are not allowed"));
    relative.set("DEEPAGENTS_HOME", "~/custom");
    let custom = Paths::resolve(&relative).unwrap();
    assert_eq!(custom.root, home.join("custom"));
    assert!(!custom.uses_default_profile);

    assert!(validate_agent_name("my agent_1-x").is_ok());
    assert_eq!(
        validate_agent_name("../x").unwrap_err(),
        "Invalid agent name: '../x'. Agent names can only contain letters, numbers, hyphens, underscores, and spaces."
    );
    assert_eq!(
        validate_agent_name("plugins").unwrap_err(),
        "Invalid agent name: 'plugins' is reserved for dcode's own state."
    );
}

#[test]
fn prompt_and_output_helpers() {
    let prompt = get_system_prompt(&PromptOptions {
        interactive: false,
        cwd: Path::new("/work"),
        skills_path: "~/.deepagents/agent/skills",
        cli_name: "dcode",
        model_name: Some("gpt-5.5"),
        provider: Some("openai"),
        context_limit: Some(400_000),
        has_tavily: false,
        sandbox_working_dir: None,
    });
    assert!(prompt.contains("non-interactive (headless) mode"));
    assert!(prompt.contains("You are running as model `gpt-5.5` (provider: openai).\nYour context window is 400,000 tokens.\n"));
    assert!(prompt.contains("The filesystem backend is currently operating in: `/work`"));
    assert!(prompt.contains("this session's CLI command is `dcode`"));
    assert!(!prompt.contains("{mode_description}"));
    assert_eq!(build_model_identity_section(None, None, None), "");

    let escaped = format!("{{\"a\": [1, \"{}u00e9\"], \"b\": null}}", '\\');
    assert_eq!(py_dumps(&json!({"a": [1, "\u{e9}"], "b": null})), escaped);
    assert_eq!(Glyphs::detect(&Env::from_pairs([("UI_CHARSET_MODE", "ascii")])), ASCII_GLYPHS);
    assert_eq!(Glyphs::detect(&Env::default()), UNICODE_GLYPHS);

    assert_eq!(format_timestamp(None), "");
    assert_eq!(format_timestamp(Some("not a date")), "");
    assert!(format_timestamp(Some("2025-12-05T18:10:00+00:00")).starts_with("dec 0"));
    let now = chrono::Local::now();
    let five_minutes_ago = (now - chrono::Duration::minutes(5)).to_rfc3339();
    assert_eq!(format_relative_timestamp(Some(&five_minutes_ago), now), "5m ago");
}

#[tokio::test]
async fn version_and_help() {
    let sandbox = Sandbox::new("help");
    let (cli, _) = sandbox.cli(Vec::new());
    let (code, out, _) = run(&cli, &["--version"], Stdin::Terminal, "").await;
    assert_eq!(
        (code, out.as_str()),
        (
            0,
            format!("deepagents-code {0}\ndeepagents (SDK) {0}\n", deepagents_cli::VERSION)
                .as_str()
        )
    );
    let (code, out, _) = run(&cli, &["--help"], Stdin::Terminal, "").await;
    assert_eq!(code, 0);
    assert!(
        out.contains("  dcode threads <list|delete>               Manage conversation threads")
    );
    assert!(out.contains("  -n, --non-interactive MSG  Run one task and exit; no human approvals"));
    let (code, _, err) = run(&cli, &["--nope"], Stdin::Terminal, "").await;
    assert_eq!(code, 2);
    assert!(err.ends_with("dcode: error: unrecognized arguments: --nope\n"));
    let (code, _, err) = run(&cli, &["-q"], Stdin::Terminal, "").await;
    assert_eq!(code, 2);
    assert_eq!(
        err,
        "Error: --quiet requires --non-interactive (-n) or piped stdin\n  dcode -n 'summarize README.md' --quiet\n"
    );
    let (code, _, err) = run(&cli, &["-r", "-n", "go"], Stdin::Terminal, "").await;
    assert_eq!(code, 2);
    assert!(
        err.starts_with("Error: -r needs a thread ID with --non-interactive (-n) or piped stdin")
    );
    let (code, out, _) = run(&cli, &["mcp"], Stdin::Terminal, "").await;
    assert_eq!(code, 0);
    assert!(out.starts_with("\nUsage:\n  dcode mcp <command> \n"), "{out}");
}

#[tokio::test]
async fn default_model_is_saved_shown_and_cleared() {
    let sandbox = Sandbox::new("default-model");
    let (cli, _) = sandbox.cli(Vec::new());
    assert_eq!(
        run(&cli, &["--default-model"], Stdin::Terminal, "").await.1,
        "No default model set.\n"
    );
    assert_eq!(
        run(&cli, &["--default-model", "gpt-5.5"], Stdin::Terminal, "").await.1,
        "Default model set to openai:gpt-5.5\n"
    );
    let config = std::fs::read_to_string(sandbox.profile().join("config.toml")).unwrap();
    assert_eq!(config, "[models]\ndefault = \"openai:gpt-5.5\"\n");
    assert_eq!(
        run(&cli, &["--default-model"], Stdin::Terminal, "").await.1,
        "Default model: openai:gpt-5.5\n"
    );
    assert_eq!(
        run(&cli, &["--clear-default-model"], Stdin::Terminal, "").await.1,
        "Default model cleared.\n"
    );
    // Without a model there is nothing to run.
    let (code, _, err) = run(&cli, &["-n", "hi"], Stdin::Terminal, "").await;
    assert_eq!(code, 1);
    assert!(err.starts_with("No model configured."));
}

#[tokio::test]
async fn agents_are_listed_and_reset() {
    let sandbox = Sandbox::new("agents");
    let (cli, _) = sandbox.cli(Vec::new());
    let (_, out, _) = run(&cli, &["agents", "list"], Stdin::Terminal, "").await;
    assert_eq!(
        out,
        format!(
            "No agents found.\nAgents will be created in {} when you first use them.\n",
            Path::new("~").join(".deepagents").display()
        )
    );
    let (code, out, _) =
        run(&cli, &["agents", "reset", "--agent", "coder", "--dry-run"], Stdin::Terminal, "").await;
    assert_eq!(code, 0);
    assert!(out.starts_with("Would create "));
    assert!(out.ends_with(" with default prompt.\nNo changes made.\n"));
    let (code, out, _) =
        run(&cli, &["agents", "reset", "--agent", "coder"], Stdin::Terminal, "").await;
    assert_eq!(code, 0);
    assert!(out.starts_with("[OK] Agent 'coder' reset to default\nLocation: "));
    assert!(
        std::fs::read_to_string(sandbox.profile().join("coder").join("AGENTS.md"))
            .unwrap()
            .starts_with("# Project Notes")
    );
    std::fs::create_dir_all(sandbox.profile().join("plugins")).unwrap();
    std::fs::write(sandbox.profile().join("plugins").join("AGENTS.md"), "").unwrap();
    let (_, out, _) = run(&cli, &["agents", "ls", "--json"], Stdin::Terminal, "").await;
    let value: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(value["command"], "list");
    assert_eq!(value["data"].as_array().unwrap().len(), 1);
    assert_eq!(value["data"][0]["name"], "coder");
    assert_eq!(value["data"][0]["is_default"], false);
    let (code, out, _) =
        run(&cli, &["agents", "reset", "--agent", "x", "--target", "missing"], Stdin::Terminal, "")
            .await;
    assert_eq!(code, 1);
    assert_eq!(
        out,
        "Error: Source agent 'missing' not found or has no AGENTS.md\n  Available agents: dcode agents list\n"
    );
}

#[tokio::test]
async fn headless_run_streams_the_answer_and_saves_the_thread() {
    let sandbox = Sandbox::new("headless");
    let (cli, seen) = sandbox.cli(vec![text("Hello from the agent")]);
    let (code, out, err) = run(&cli, &["-n", "say hi", "-M", "gpt-5.5"], Stdin::Terminal, "").await;
    assert_eq!(code, 0, "{err}{out}");
    assert_eq!(seen.lock().unwrap().as_slice(), ["openai:gpt-5.5"]);
    let mut lines = out.lines();
    assert_eq!(lines.next(), Some("Running task non-interactively..."));
    let header = lines.next().unwrap();
    assert!(header.starts_with(&format!(
        "App: v{} | Agent: agent (default) | Model: gpt-5.5 | Thread: ",
        deepagents_cli::VERSION
    )));
    assert_eq!(lines.next(), Some("Hello from the agent"));
    assert_eq!(lines.next(), Some(""));
    assert_eq!(lines.next(), Some("[OK] Task completed"));
    assert!(sandbox.profile().join("agent").join("AGENTS.md").is_file());

    let (code, out, err) = run(&cli, &["threads", "list", "--json"], Stdin::Terminal, "").await;
    assert_eq!(code, 0, "{err}");
    let value: Value = serde_json::from_str(out.trim()).unwrap();
    let thread = &value["data"][0];
    assert_eq!(thread["agent_name"], "agent");
    assert_eq!(thread["message_count"], 2);
    assert_eq!(thread["cwd"], sandbox.project().display().to_string());
    let id = thread["thread_id"].as_str().unwrap().to_owned();
    assert!(header.ends_with(&id));

    let (_, out, _) =
        run(&cli, &["threads", "delete", &id, "--dry-run"], Stdin::Terminal, "").await;
    assert_eq!(out, format!("Would delete thread '{id}'.\nNo changes made.\n"));
    let (_, out, _) = run(&cli, &["threads", "delete", &id], Stdin::Terminal, "").await;
    assert_eq!(out, format!("Thread '{id}' deleted.\n"));
    let (_, out, _) = run(&cli, &["threads", "list"], Stdin::Terminal, "").await;
    assert_eq!(out, "No threads found.\nStart a conversation with: deepagents\n");
}

#[tokio::test]
async fn quiet_piped_runs_print_only_the_answer() {
    let sandbox = Sandbox::new("quiet");
    let (cli, _) = sandbox.cli(vec![text("piped answer")]);
    let (code, out, err) = run(
        &cli,
        &["-q", "--no-stream", "-M", "openai:gpt-5.5"],
        Stdin::Piped("summarize this\n".into()),
        "",
    )
    .await;
    assert_eq!(code, 0, "{err}");
    assert_eq!(out, "piped answer\n");
    assert!(without_tool_notices(&err).starts_with("Thread: "), "{err}");
}

#[tokio::test]
async fn headless_shell_follows_the_allow_list() {
    let sandbox = Sandbox::new("shell");
    let (cli, _) = sandbox.cli(vec![call("execute", json!({"command": "rm -rf x"})), text("done")]);
    let (code, out, err) =
        run(&cli, &["-n", "clean", "-M", "gpt-5.5", "-S", "ls"], Stdin::Terminal, "").await;
    assert_eq!(code, 0, "{err}{out}");
    assert!(out.contains("[T] Calling tool: execute\n"));
    assert!(out.contains("done\n"));
}

#[tokio::test]
async fn interactive_session_asks_before_writing() {
    let sandbox = Sandbox::new("interactive");
    let path = sandbox.project().join("note.txt");
    let tool_path = deepagents_cli::paths::host_tool_path(&path, &sandbox.project()).unwrap();
    let (cli, _) = sandbox.cli(vec![
        call("write_file", json!({"file_path": tool_path, "content": "hi"})),
        text("Wrote it."),
    ]);
    let (code, out, err) =
        run(&cli, &["-M", "gpt-5.5"], Stdin::Terminal, "write a note\ny\n/tokens\n/quit\n").await;
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("[!] write_file requires approval"), "{out}");
    assert!(out.contains("Wrote it."), "{out}");
    assert!(out.contains("Input tokens: "), "{out}");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "hi");
}

/// Runs on the stack the binary gives its runtime (`MAIN_STACK_SIZE`): the
/// agent's middleware chain is too deep for the default test stack in debug
/// builds.
#[test]
fn acp_mode_serves_the_cli_agent() {
    let size = deepagents_cli::MAIN_STACK_SIZE;
    std::thread::Builder::new()
        .stack_size(size)
        .spawn(move || {
            tokio::runtime::Builder::new_multi_thread()
                .thread_stack_size(size)
                .enable_all()
                .build()
                .unwrap()
                .block_on(acp_mode_serves_the_cli_agent_body());
        })
        .unwrap()
        .join()
        .unwrap();
}

async fn acp_mode_serves_the_cli_agent_body() {
    let sandbox = Sandbox::new("acp");
    let (cli, _) = sandbox.cli(vec![text("from acp")]);
    let (client, server) = tokio::io::duplex(1 << 16);
    let (server_read, server_write) = tokio::io::split(server);
    let reader = tokio::io::BufReader::new(server_read);
    let handle = tokio::spawn(async move {
        let mut io = Io {
            stdout: Box::new(Buffer::default()),
            stderr: Box::new(Buffer::default()),
            quiet: false,
        };
        cli.run(
            &strings(&["--acp", "-M", "gpt-5.5"]),
            Stdin::Terminal,
            &mut io,
            reader,
            Some(Box::new(server_write)),
        )
        .await
    });
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt};
    let (client_read, mut client_write) = tokio::io::split(client);
    let mut lines = tokio::io::BufReader::new(client_read).lines();
    let cwd = sandbox.project().display().to_string();
    for request in [
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": cwd, "mcpServers": []}}),
    ] {
        client_write.write_all(format!("{request}\n").as_bytes()).await.unwrap();
    }
    let init: Value = serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
    assert_eq!(init["result"]["agentCapabilities"]["loadSession"], true);
    let session: Value = serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
    assert_eq!(session["result"]["configOptions"][0]["currentValue"], "openai:gpt-5.5");
    let session_id = session["result"]["sessionId"].as_str().unwrap().to_owned();
    let prompt = json!({"jsonrpc": "2.0", "id": 3, "method": "session/prompt", "params": {"sessionId": session_id, "prompt": [{"type": "text", "text": "hi"}]}});
    client_write.write_all(format!("{prompt}\n").as_bytes()).await.unwrap();
    let mut said = String::new();
    loop {
        let frame: Value =
            serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        if frame["id"] == 3 {
            assert_eq!(frame["result"]["stopReason"], "end_turn");
            break;
        }
        if frame["params"]["update"]["sessionUpdate"] == "agent_message_chunk" {
            said.push_str(frame["params"]["update"]["content"]["text"].as_str().unwrap());
        }
    }
    assert_eq!(said, "from acp");
    drop(client_write);
    drop(lines);
    assert_eq!(handle.await.unwrap(), 0);
}

#[cfg(windows)]
#[test]
fn other_drives_are_routed_below_mnt() {
    use deepagents_cli::paths::{drive_route, host_tool_path};
    use std::path::Path;
    let cwd = Path::new(r"C:\work\project");
    assert_eq!(
        host_tool_path(Path::new(r"C:\Users\me\.deepagents\agent\AGENTS.md"), cwd).as_deref(),
        Some("/Users/me/.deepagents/agent/AGENTS.md")
    );
    assert_eq!(
        host_tool_path(Path::new(r"D:\home\.deepagents\skills"), cwd).as_deref(),
        Some("/mnt/d/home/.deepagents/skills")
    );
    assert_eq!(host_tool_path(Path::new(r"D:\a\..\..\b"), cwd).as_deref(), Some("/mnt/d/b"));
    assert_eq!(
        drive_route(Path::new(r"d:\x"), cwd),
        Some(("/mnt/d".to_owned(), std::path::PathBuf::from(r"D:\")))
    );
    assert_eq!(drive_route(Path::new(r"C:\x"), cwd), None);
}

#[tokio::test]
async fn auth_stores_lists_and_removes_keys() {
    let sandbox = Sandbox::new("auth");
    let (cli, _) = sandbox.cli(vec![]);
    let (code, out, _) =
        run(&cli, &["auth", "set", "anthropic"], Stdin::Piped("sk-test\n".into()), "").await;
    assert_eq!((code, out.as_str()), (0, "Stored credential for anthropic.\n"));
    let (code, out, _) = run(&cli, &["auth", "status", "anthropic"], Stdin::Terminal, "").await;
    assert_eq!((code, out.as_str()), (0, "anthropic  stored\n"));
    let (_, out, _) = run(&cli, &["auth", "list"], Stdin::Terminal, "").await;
    assert!(out.contains("openai        env: OPENAI_API_KEY\n"), "{out}");
    assert!(out.contains("tavily        missing\n"), "{out}");
    let (code, _, err) = run(&cli, &["auth", "set", "openai"], Stdin::Terminal, "").await;
    assert_eq!(code, 1);
    assert!(err.starts_with("Error: refusing to read an API key from an interactive terminal."));
    let (code, _, err) = run(
        &cli,
        &["auth", "set", "openai", "--from-env", "OPENAI_API_KEY", "--base-url", "ftp://x"],
        Stdin::Terminal,
        "",
    )
    .await;
    assert_eq!((code, err.as_str()), (1, "Error: --base-url must be an http(s) URL.\n"));
    let (_, out, _) = run(&cli, &["auth", "rm", "anthropic"], Stdin::Terminal, "").await;
    assert_eq!(out, "Removed stored credential for anthropic.\n");
    let (_, out, _) = run(&cli, &["auth", "delete", "anthropic"], Stdin::Terminal, "").await;
    assert_eq!(out, "No stored credential for anthropic.\n");
}

#[tokio::test]
async fn sandbox_flags_are_validated_like_python() {
    let sandbox = Sandbox::new("sandbox-flags");
    let (cli, _) = sandbox.cli(vec![]);
    let (code, _, err) = run(&cli, &["--sandbox-id", "x", "-n", "hi"], Stdin::Terminal, "").await;
    assert_eq!(code, 2);
    assert!(err.ends_with("dcode: error: --sandbox-id requires a --sandbox provider\n"), "{err}");
    let (code, _, err) = run(&cli, &["--sandbox", "nope", "-n", "hi"], Stdin::Terminal, "").await;
    assert_eq!(code, 2);
    assert!(
        err.contains(
            "dcode: error: Unknown sandbox provider 'nope'.\nAvailable providers: agentcore, daytona, langsmith, \
             modal, openshell, runloop, vercel.\n"
        ),
        "{err}"
    );
    let (code, _, err) = run(
        &cli,
        &["--sandbox", "modal", "--sandbox-snapshot-name", "s", "-n", "hi"],
        Stdin::Terminal,
        "",
    )
    .await;
    assert_eq!(code, 2);
    assert!(
        err.ends_with(
            "dcode: error: --sandbox-snapshot-name is not supported by provider 'modal'\n"
        ),
        "{err}"
    );
    let (code, _, err) = run(&cli, &["-n", "hi", "--sandbox"], Stdin::Terminal, "").await;
    assert_eq!(code, 2);
    assert!(
        err.contains(
            "--sandbox was given with no value but no [sandboxes].default is configured in"
        ),
        "{err}"
    );
    // Credentials are checked before anything is started.
    let (code, _, err) =
        run(&cli, &["--sandbox", "runloop", "-M", "openai:gpt-5", "-n", "hi"], Stdin::Terminal, "")
            .await;
    assert_eq!(code, 1);
    // The interpreter warning comes first, as in Python (the sandbox is
    // created after `_warn_if_interpreter_disabled_by_sandbox`).
    assert_eq!(
        without_tool_notices(&err),
        "Warning: JS interpreter (`js_eval`) is unavailable under a remote sandbox; it runs in local mode only.\nInvalid sandbox configuration: No Runloop API key found. Set RUNLOOP_API_KEY or DEEPAGENTS_CODE_RUNLOOP_API_KEY.\n"
    );
}

#[test]
fn setup_scripts_expand_like_string_template() {
    use deepagents_cli::sandbox::{safe_substitute, shlex_quote};
    let env = Env::from_pairs([("NAME", "x y"), ("B", "1")]);
    assert_eq!(
        safe_substitute("a $NAME ${B} $$ $MISSING ${MISSING} $ ${1}", &env),
        "a x y 1 $ $MISSING ${MISSING} $ ${1}"
    );
    assert_eq!(shlex_quote("echo 'hi'"), "'echo '\"'\"'hi'\"'\"''");
    assert_eq!(shlex_quote("plain-word"), "plain-word");
}

#[tokio::test]
async fn startup_command_output_and_failures_are_shown() {
    let mut out = Vec::new();
    deepagents_cli::headless::run_startup_command(
        "echo hello",
        &std::env::vars().collect::<Vec<_>>(),
        &mut out,
        false,
    )
    .await;
    let text = String::from_utf8(out).unwrap();
    assert!(text.starts_with("Running startup command: echo hello\nhello"), "{text}");
    let mut out = Vec::new();
    deepagents_cli::headless::run_startup_command(
        "exit 3",
        &std::env::vars().collect::<Vec<_>>(),
        &mut out,
        true,
    )
    .await;
    assert_eq!(
        String::from_utf8(out).unwrap(),
        "Warning: startup command exited with code 3 — continuing anyway\n"
    );
}
