//! The full-screen app with fake models on a ratatui `TestBackend`: the
//! screens, the streamed transcript, approvals, keys and slash commands.
#![allow(clippy::unwrap_used)]

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use crossterm::event::{Event, KeyCode, KeyEvent, KeyModifiers};
use deepagents_cli::agent::{CliAgentOptions, create_cli_agent};
use deepagents_cli::approvals::control::LiveApproval;
use deepagents_cli::paths::Paths;
use deepagents_cli::rubric::goal::create_goal_criteria_fallback_agent;
use deepagents_cli::threads::ThreadInfo;
use deepagents_cli::tui::app::{App, AppConfig, Background, Effect, Entry};
use deepagents_cli::tui::glyphs::UNICODE;
use deepagents_cli::tui::history::History;
use deepagents_cli::tui::runtime::{ApprovalControl, GoalAgents, Host, Runtime};
use futures::{StreamExt, stream};
use langchain::language_models::{ChatModel, ChatRequest, ChunkStream};
use langchain::messages::{
    AiMessage, AiMessageChunk, ContentBlock, ContentDelta, Message, ToolCall, Usage,
};
use langgraph::{CheckpointSaver, InMemorySaver, RunConfig};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use serde_json::{Value, json};

/// Runs a test on the stack the binary gives its runtime
/// (`MAIN_STACK_SIZE`): the agent's middleware chain is too deep for the
/// default test stack in debug builds.
fn on_main_stack<F, Fut>(test: F)
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = ()>,
{
    let size = deepagents_cli::MAIN_STACK_SIZE;
    let result = std::thread::Builder::new()
        .stack_size(size)
        .spawn(move || {
            tokio::runtime::Builder::new_multi_thread()
                .thread_stack_size(size)
                .enable_all()
                .build()
                .unwrap()
                .block_on(test());
        })
        .unwrap()
        .join();
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
}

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
        let reply = self
            .0
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| langchain::Error::InvalidInput("no more replies".into()))?;
        if reply.text() == TRANSIENT {
            return Err(transient_error());
        }
        Ok(reply)
    }

    async fn stream(&self, request: &ChatRequest) -> langchain::Result<ChunkStream> {
        let reply = self.generate(request).await?;
        if let Some(partial) = reply.text().strip_prefix(PARTIAL) {
            // Streams some text, then the connection drops.
            let chunks: Vec<langchain::Result<AiMessageChunk>> = vec![
                Ok(AiMessageChunk {
                    id: Some("partial-reply".into()),
                    deltas: vec![ContentDelta::Text { index: 0, text: partial.to_owned() }],
                    ..AiMessageChunk::default()
                }),
                Err(transient_error()),
            ];
            return Ok(stream::iter(chunks).boxed());
        }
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
        chunks.push(AiMessageChunk {
            usage: Some(reply.usage.clone().unwrap_or(Usage {
                input_tokens: 1200,
                output_tokens: 34,
                total_tokens: 1234,
                ..Usage::default()
            })),
            ..AiMessageChunk::default()
        });
        Ok(stream::iter(chunks.into_iter().map(Ok)).boxed())
    }
}

/// A reply the scripted model fails with, as a transient provider error.
const TRANSIENT: &str = "@TRANSIENT@";
/// A reply whose text streams before the connection drops.
const PARTIAL: &str = "@PARTIAL@";

fn transient_error() -> langchain::Error {
    langchain::Error::Provider {
        provider: "anthropic".into(),
        status: Some(529),
        message: "overloaded".into(),
        retryable: true,
        retry_after: None,
    }
}

fn text(reply: &str) -> AiMessage {
    AiMessage { content: vec![ContentBlock::text(reply)], ..AiMessage::default() }
}

fn call(id: &str, name: &str, args: Value) -> AiMessage {
    AiMessage {
        content: vec![ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: id.into(),
            name: name.into(),
            args,
        })],
        ..AiMessage::default()
    }
}

/// The tool path of the project directory with a trailing `/`.
fn tool_root(project: &std::path::Path) -> String {
    let path = deepagents_cli::paths::host_tool_path(project, project)
        .unwrap_or_else(|| project.to_string_lossy().replace('\\', "/"));
    format!("{}/", path.trim_end_matches('/'))
}

/// Replaces `@ROOT@` in tool arguments.
fn with_root(mut reply: AiMessage, prefix: &str) -> AiMessage {
    for block in &mut reply.content {
        if let ContentBlock::ToolCall(call) = block {
            call.args =
                serde_json::from_str(&call.args.to_string().replace("@ROOT@", prefix)).unwrap();
        }
    }
    reply
}

fn unique(name: &str) -> PathBuf {
    let nanos =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    std::env::temp_dir().join(format!("dcode-tui-{name}-{}-{nanos:x}", std::process::id()))
}

struct Harness {
    runtime: Runtime<'static>,
    terminal: Terminal<TestBackend>,
    now: Instant,
    root: PathBuf,
}

impl Drop for Harness {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn config(root: &std::path::Path, thread: &str) -> AppConfig {
    AppConfig {
        version: "0.0.1".into(),
        sdk_version: "0.0.1".into(),
        provider: "fake".into(),
        model: "scripted".into(),
        context_limit: Some(200_000),
        cwd: root.join("project"),
        home: Some(root.join("home")),
        branch: Some("main".into()),
        thread_id: thread.into(),
        assistant_id: "agent".into(),
        agent_dir: None,
        glyphs: UNICODE,
        show_model: false,
        show_cwd: false,
        debug: false,
        experimental: false,
        hide_version: false,
        hide_cwd: false,
        hide_branch: false,
        newline_shortcut: "Ctrl+J".into(),
        editor: None,
        yolo: false,
        initial_prompt: None,
        default_model: None,
        resumed: false,
        initial_goal: None,
        initial_skill: None,
        approval_state: Some(root.join("state").join("approval.json")),
        auto_eligible: false,
        start_auto: false,
        yolo_switcher: true,
        goal_auto_accept: false,
        auto_classifier: None,
        summarization_model: None,
        summarization_default: None,
        show_header: false,
        stale_install_days: None,
        sandbox: None,
        auto_classifier_env_override: false,
        mcp_servers: Vec::new(),
        mcp_disabled: false,
        offline: false,
        display: deepagents_cli::tui::DisplayPrefs {
            show_scrollbar: false,
            show_message_timestamps: false,
            show_diff_line_numbers: true,
        },
        session_cost_threshold_usd: 50.0,
        cold_cache_threshold_usd: 0.5,
        theme: "langchain".into(),
        themes: deepagents_cli::configuration::ThemeRegistry::build(None),
        term_program: None,
        terminal_default: None,
        agents_root: Some(root.join("home").join(".deepagents")),
        prog: "dcode".into(),
        resume_blocked: None,
        launch_notice: None,
        startup_notifications: Vec::new(),
        tool_toasts: Vec::new(),
        config_display: "~/.deepagents/config.toml".into(),
        debug_notifications: false,
        has_tavily: false,
    }
}

impl Harness {
    fn new(name: &str, replies: Vec<AiMessage>) -> Self {
        Self::with_goal(name, replies, None)
    }

    /// With `/goal` criteria drafted by a model giving `goal_replies`.
    fn with_goal(
        name: &str,
        replies: Vec<AiMessage>,
        goal_replies: Option<Vec<AiMessage>>,
    ) -> Self {
        Self::build(name, replies, goal_replies, false)
    }

    /// On `anthropic:claude-sonnet-4-5` (as far as the cache policy and
    /// pricing see it), recording the model state, with a low cold-cache
    /// threshold.
    fn with_cache(name: &str, replies: Vec<AiMessage>) -> Self {
        Self::build_with(name, replies, None, false, true)
    }

    /// With classifier-backed Auto: the live approval mode of the session
    /// and the main model reviewing (no separate classifier).
    fn with_auto(name: &str, replies: Vec<AiMessage>) -> Self {
        Self::build(name, replies, None, true)
    }

    fn build(
        name: &str,
        replies: Vec<AiMessage>,
        goal_replies: Option<Vec<AiMessage>>,
        auto: bool,
    ) -> Self {
        Self::build_with(name, replies, goal_replies, auto, false)
    }

    fn build_with(
        name: &str,
        replies: Vec<AiMessage>,
        goal_replies: Option<Vec<AiMessage>>,
        auto: bool,
        cache: bool,
    ) -> Self {
        let root = unique(name);
        std::fs::create_dir_all(root.join("project")).unwrap();
        std::fs::create_dir_all(root.join("home")).unwrap();
        let prefix = tool_root(&root.join("project"));
        let replies: Vec<AiMessage> = replies.into_iter().map(|r| with_root(r, &prefix)).collect();
        let model = Arc::new(Scripted(Mutex::new(replies.into())));
        let saver: Arc<dyn CheckpointSaver> = Arc::new(InMemorySaver::new());
        let mut options = CliAgentOptions::new(
            model,
            "agent",
            Paths::at(root.join("home").join(".deepagents"), Some(root.join("home"))),
            root.join("project"),
        );
        options.model_name = Some("scripted".into());
        options.provider = Some("fake".into());
        options.checkpointer = Some(saver);
        options.env = deepagents_cli::env::Env::from_pairs([(
            "HOME",
            root.join("home").display().to_string(),
        )]);
        let live: Option<&'static LiveApproval> = auto.then(|| {
            &*Box::leak(Box::new(LiveApproval::new(
                options.env.clone(),
                deepagents_cli::config::Config::default(),
            )))
        });
        if let Some(live) = live {
            options.store = Some(live.store());
            options.auto_mode_enabled = true;
        }
        let offload_slot: deepagents_cli::offload_operation::OffloadSlot = Arc::default();
        options.offload = Some(Arc::clone(&offload_slot));
        if cache {
            options.model_state = Some(deepagents_cli::cold_cache::EffectiveModel {
                spec: CACHE_SPEC.into(),
                ..Default::default()
            });
        }
        let agent = create_cli_agent(&options).unwrap();
        let cwd = root.join("project");
        let config_for: &'static (dyn Fn(&str) -> Result<RunConfig, String> + Send + Sync) =
            Box::leak(Box::new(move |thread: &str| {
                let config =
                    deepagents_cli::cli::build_stream_config(thread, "agent", &cwd, false)?;
                Ok(match live {
                    Some(live) => config.with_context(live.context(thread)),
                    None => config,
                })
            }));
        let auth_env = Arc::new(Mutex::new(deepagents_cli::env::Env::default()));
        let host = Host {
            agent,
            config_for,
            switch_model: None,
            sessions_db: None,
            config_file: None,
            profile_display: "~/.deepagents".into(),
            assistant_id: "agent".into(),
            goal_agents: goal_replies.map(|replies| GoalAgents {
                criteria: create_goal_criteria_fallback_agent(
                    Arc::new(Scripted(Mutex::new(replies.into()))),
                    &deepagents_cli::model_retry::RetryBudget::default(),
                )
                .unwrap(),
                fallback: None,
            }),
            approval: live.map(|live| live as &(dyn ApprovalControl + Send + Sync)),
            hooks: None,
            set_grader: None,
            list_tools: None,
            managed_verdict: None,
            updater: None,
            side_model: None,
            btw: None,
            offload: Some(offload_slot),
            set_summary_model: None,
            effort_context: None,
            set_session_params: None,
            cold_cache_settings: None,
            reload: None,
            agents: None,
            context_doctor: None,
            open_url: None,
            mcp: None,
            plugins: Some(deepagents_cli::tui::runtime::PluginHost {
                context: Box::leak(Box::new({
                    let paths =
                        Paths::at(root.join("home").join(".deepagents"), Some(root.join("home")));
                    let env = deepagents_cli::env::Env::from_pairs([
                        ("HOME", root.join("home").display().to_string()),
                        ("DEEPAGENTS_CODE_OFFLINE", "1".to_owned()),
                    ]);
                    let cwd = root.join("project");
                    move || {
                        (
                            paths.clone(),
                            env.clone(),
                            cwd.clone(),
                            deepagents_cli::config::Config::default(),
                        )
                    }
                })),
                session_plugin_ids: Box::leak(Box::new(std::collections::BTreeSet::new)),
                seed_fingerprints: Box::leak(Box::new(|_| {})),
            }),
            auth: Some(deepagents_cli::tui::runtime::AuthHost {
                context: Box::leak(Box::new({
                    let paths =
                        Paths::at(root.join("home").join(".deepagents"), Some(root.join("home")));
                    let env = Arc::clone(&auth_env);
                    move || {
                        (
                            paths.clone(),
                            deepagents_cli::config::Config::default(),
                            env.lock().unwrap().clone(),
                        )
                    }
                })),
                set_env: Box::leak(Box::new({
                    let env = Arc::clone(&auth_env);
                    move |next: deepagents_cli::env::Env| *env.lock().unwrap() = next
                })),
                reload_env: Box::leak(Box::new(
                    || -> futures::future::BoxFuture<'static, Result<(), Option<String>>> {
                        Box::pin(async { Ok(()) })
                    },
                )),
            }),
        };
        let now = Instant::now();
        let mut app_config = config(&root, "thread-1");
        app_config.auto_eligible = auto;
        if cache {
            app_config.provider = "anthropic".into();
            app_config.model = "claude-sonnet-4-5".into();
            app_config.cold_cache_threshold_usd = 0.001;
        }
        let app = App::new(app_config, History::new(None, 100), now);
        let runtime = Runtime::new(app, host);
        let terminal = Terminal::new(TestBackend::new(100, 40)).unwrap();
        Self { runtime, terminal, now, root }
    }

    fn app(&self) -> &App {
        &self.runtime.app
    }

    async fn key_with(&mut self, code: KeyCode, modifiers: KeyModifiers) {
        self.runtime.on_event(Event::Key(KeyEvent::new(code, modifiers))).await;
    }

    async fn key(&mut self, code: KeyCode) {
        self.key_with(code, KeyModifiers::NONE).await;
    }

    async fn ctrl(&mut self, c: char) {
        self.key_with(KeyCode::Char(c), KeyModifiers::CONTROL).await;
    }

    async fn type_str(&mut self, text: &str) {
        for c in text.chars() {
            self.key(KeyCode::Char(c)).await;
        }
    }

    async fn submit(&mut self, text: &str) {
        self.type_str(text).await;
        self.key(KeyCode::Enter).await;
        self.settle().await;
    }

    async fn settle(&mut self) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while (self.runtime.busy() || self.runtime.side_tasks() > 0) && Instant::now() < deadline {
            self.runtime.step().await;
        }
    }

    fn advance(&mut self, seconds: f64) {
        self.now += Duration::from_secs_f64(seconds);
        let now = self.now;
        self.runtime.app.tick(now);
    }

    /// Python's 1-second interval checks: the due effects, run.
    async fn due(&mut self) -> Vec<Effect> {
        let effects = self.runtime.due_effects();
        self.runtime.apply(effects.clone()).await;
        self.settle().await;
        effects
    }

    fn screen(&mut self) -> String {
        self.runtime.draw(&mut self.terminal).unwrap();
        let buffer = self.terminal.backend().buffer();
        let width = usize::from(buffer.area.width);
        buffer
            .content
            .chunks(width)
            .map(|row| {
                row.iter()
                    .map(ratatui::buffer::Cell::symbol)
                    .collect::<String>()
                    .trim_end()
                    .to_owned()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn transcript(&self) -> String {
        let lines = deepagents_cli::tui::view::transcript(self.app(), 100);
        lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

#[test]
fn welcome_banner_and_status_bar() {
    on_main_stack(|| async {
        let mut h = Harness::new("welcome", vec![]);
        let screen = h.screen();
        assert!(screen.contains("dcode  v0.0.1"), "{screen}");
        assert!(screen.contains(" manual "), "{screen}");
        assert!(screen.contains("main"), "{screen}");
        assert!(screen.contains("fake:scripted"), "{screen}");
        assert!(screen.contains("Context: 0% / Tokens: 0"), "{screen}");
    });
}

#[test]
fn streams_a_reply_and_counts_tokens() {
    on_main_stack(|| async {
        let mut h = Harness::new("stream", vec![text("Hello from the **agent**.")]);
        h.submit("hi there").await;
        let screen = h.screen();
        assert!(screen.contains("> hi there"), "{screen}");
        assert!(screen.contains("Hello from the agent."), "{screen}");
        assert!(screen.contains("Tokens: 1.2K"), "{screen}");
        assert!(!h.app().agent_running);
        // `/tokens` reports the same count.
        h.submit("/tokens").await;
        assert!(
            h.transcript().contains("1.2K / 200.0K tokens (1%) · scripted"),
            "{}",
            h.transcript()
        );
    });
}

#[test]
fn approval_menu_approves_a_write() {
    on_main_stack(|| async {
        let mut h = Harness::new(
            "approve",
            vec![
                call(
                    "c1",
                    "write_file",
                    json!({"file_path": "@ROOT@notes.txt", "content": "alpha\nbeta\n"}),
                ),
                text("Done."),
            ],
        );
        h.submit("write it").await;
        let screen = h.screen();
        assert!(screen.contains(">>> write_file Requires Approval <<<"), "{screen}");
        assert!(screen.contains("› 1. Approve (y)"), "{screen}");
        assert!(screen.contains("  2. Reject (n)"), "{screen}");
        assert!(
            screen.contains(
                "↑/↓ navigate • Enter select • y/n quick keys • Tab reject with feedback • Esc reject"
            ),
            "{screen}"
        );
        assert!(screen.contains("Awaiting decision..."), "{screen}");
        h.key(KeyCode::Char('y')).await;
        h.settle().await;
        let written = std::fs::read_to_string(h.root.join("project").join("notes.txt")).unwrap();
        assert_eq!(written, "alpha\nbeta\n");
        let transcript = h.transcript();
        assert!(transcript.contains("notes.txt  +2"), "{transcript}");
        assert!(transcript.contains("Wrote "), "{transcript}");
        assert!(transcript.contains("Done."), "{transcript}");
        assert!(h.app().approval.is_none());
    });
}

#[test]
fn bare_reject_ends_the_turn() {
    on_main_stack(|| async {
        let mut h = Harness::new(
            "reject",
            vec![
                call("c1", "write_file", json!({"file_path": "@ROOT@x.txt", "content": "x"})),
                text("unused"),
            ],
        );
        h.submit("write").await;
        h.key(KeyCode::Char('n')).await;
        h.settle().await;
        let transcript = h.transcript();
        assert!(transcript.contains("✗ Rejected"), "{transcript}");
        assert!(
            transcript.contains("Command rejected. Tell the agent what you'd like instead."),
            "{transcript}"
        );
        assert!(!h.app().agent_running);
        assert!(!h.root.join("project").join("x.txt").exists());
    });
}

#[test]
fn reject_with_a_reason_resumes() {
    on_main_stack(|| async {
        let mut h = Harness::new(
            "reason",
            vec![
                call("c1", "write_file", json!({"file_path": "@ROOT@x.txt", "content": "x"})),
                text("Understood."),
            ],
        );
        h.submit("write").await;
        h.key(KeyCode::Tab).await;
        let screen = h.screen();
        assert!(screen.contains("Reason (Enter to submit, Esc to cancel)"), "{screen}");
        assert!(
            screen.contains("Enter submit • Esc cancel • leave blank to reject without a reason"),
            "{screen}"
        );
        h.type_str("use y.txt").await;
        h.key(KeyCode::Enter).await;
        h.settle().await;
        let transcript = h.transcript();
        assert!(transcript.contains("Reason: use y.txt"), "{transcript}");
        assert!(transcript.contains("Understood."), "{transcript}");
    });
}

#[test]
fn shift_tab_switches_to_yolo() {
    on_main_stack(|| async {
        let mut h = Harness::new(
            "yolo",
            vec![
                call("c1", "write_file", json!({"file_path": "@ROOT@y.txt", "content": "y"})),
                text("ok"),
            ],
        );
        h.key(KeyCode::BackTab).await;
        // The first switch asks for Python's acknowledgement.
        let screen = h.screen();
        assert!(screen.contains("YOLO mode"), "{screen}");
        assert!(screen.contains("Enter to enable YOLO"), "{screen}");
        assert!(screen.contains(" manual "), "{screen}");
        h.key(KeyCode::Esc).await;
        assert!(h.screen().contains("Stayed in the current approval mode."));
        h.key(KeyCode::BackTab).await;
        h.key(KeyCode::Enter).await;
        let screen = h.screen();
        assert!(screen.contains(" YOLO "), "{screen}");
        assert!(screen.contains("YOLO is active"), "{screen}");
        assert!(h.root.join("state").join("approval.json").exists());
        h.submit("go").await;
        assert!(h.app().approval.is_none());
        assert!(h.root.join("project").join("y.txt").exists());
        h.submit("/manual").await;
        assert!(h.screen().contains(" manual "));
        h.submit("/manual").await;
        assert!(h.screen().contains("Already in Manual mode."));
        // Acknowledged once: `/yolo` switches without the notice.
        h.submit("/yolo").await;
        assert!(h.screen().contains(" YOLO "));
        // Auto needs the agent's run-time mode.
        h.submit("/auto").await;
        assert!(h.screen().contains("Auto is unavailable with a sandbox."));
        h.submit("/auto foo").await;
        assert!(h.transcript().contains("/auto model clear          Reuse the main agent model"));
    });
}

/// A classifier verdict from the main model (Auto reviews with it when no
/// classifier is configured).
fn verdict(decision: &str, category: &str, reason: &str) -> AiMessage {
    call(
        "v",
        "_ClassifierBatch",
        json!({"decisions": [{"decision": decision, "category": category, "reason": reason,
            "action_index": 0}]}),
    )
}

#[test]
fn shift_tab_switches_to_auto_and_the_classifier_reviews() {
    on_main_stack(|| async {
        let mut h = Harness::with_auto(
            "auto",
            vec![
                // A routine write in the project is allowed without review.
                call("c1", "write_file", json!({"file_path": "@ROOT@a.txt", "content": "a"})),
                text("written"),
                call("c2", "execute", json!({"command": "echo reviewed-run"})),
                verdict("allow", "other_policy", ""),
                text("ran"),
                call("c3", "execute", json!({"command": "echo never-run"})),
                verdict("deny", "destructive_action", "not asked"),
                text("stopped"),
            ],
        );
        h.key(KeyCode::BackTab).await;
        // The first switch shows Python's Auto notice.
        assert!(h.screen().contains(" manual "), "{}", h.screen());
        h.key(KeyCode::Enter).await;
        let screen = h.screen();
        assert!(screen.contains(" auto "), "{screen}");
        assert!(h.root.join("state").join("approval.json").exists());
        h.submit("write a").await;
        assert!(h.app().approval.is_none());
        assert!(h.root.join("project").join("a.txt").exists());
        assert!(h.transcript().contains("written"), "{}", h.transcript());
        // The classifier allows the command: no approval prompt.
        h.submit("run it").await;
        assert!(h.app().approval.is_none());
        let transcript = h.transcript();
        assert!(transcript.contains("reviewed-run"), "{transcript}");
        assert!(transcript.contains("ran"), "{transcript}");
        // The classifier denies the next one.
        h.submit("run again").await;
        assert!(h.app().approval.is_none());
        let transcript = h.transcript();
        assert!(transcript.contains("Auto denied"), "{transcript}");
        assert!(transcript.contains("stopped"), "{transcript}");
        // Already in Auto.
        h.submit("/auto").await;
        assert!(h.screen().contains("Already in Auto mode."), "{}", h.screen());
        // Manual and back to Auto (the notice was acknowledged).
        h.submit("/manual").await;
        assert!(h.screen().contains(" manual "));
        h.submit("/auto").await;
        assert!(h.screen().contains(" auto "), "{}", h.screen());
    });
}

#[test]
fn execute_approval_is_minimal() {
    on_main_stack(|| async {
        let mut h =
            Harness::new("exec", vec![call("c1", "execute", json!({"command": "echo hi"}))]);
        h.submit("run").await;
        let screen = h.screen();
        assert!(screen.contains(">>> execute Requires Approval <<<"), "{screen}");
        assert!(screen.contains("echo hi"), "{screen}");
        h.key(KeyCode::Esc).await;
        h.settle().await;
        assert!(h.transcript().contains("Command rejected."));
    });
}

#[test]
fn help_and_unknown_commands() {
    on_main_stack(|| async {
        let mut h = Harness::new("help", vec![]);
        h.submit("/help").await;
        let transcript = h.transcript();
        assert!(transcript.contains("> /help") || transcript.contains("/ help"), "{transcript}");
        assert!(transcript.contains("Interactive Features:"), "{transcript}");
        assert!(transcript.contains("Docs: https://"), "{transcript}");
        h.submit("/zzqqxx").await;
        assert!(h.transcript().contains("Unknown command: /zzqqxx"), "{}", h.transcript());
        h.submit("/version").await;
        assert!(h.transcript().contains("deepagents-code version: 0.0.1"));
    });
}

#[test]
fn slash_completion_lists_commands() {
    on_main_stack(|| async {
        let mut h = Harness::new("complete", vec![]);
        h.type_str("/cle").await;
        let screen = h.screen();
        assert!(screen.contains("clear"), "{screen}");
        assert!(screen.contains(" CMD "), "{screen}");
        h.key(KeyCode::Tab).await;
        assert_eq!(h.app().editor.text(), "clear ");
        h.key(KeyCode::Enter).await;
        assert!(h.transcript().contains("Started new thread"));
        assert_ne!(h.app().thread_id, "thread-1");
    });
}

#[test]
fn ctrl_c_twice_quits_and_copies_input_first() {
    on_main_stack(|| async {
        let mut h = Harness::new("ctrlc", vec![]);
        h.type_str("draft").await;
        h.ctrl('c').await;
        assert!(h.screen().contains("Input copied to clipboard"));
        assert_eq!(h.runtime.clipboard, vec!["draft".to_owned()]);
        h.ctrl('u').await;
        h.advance(1.5);
        h.ctrl('c').await;
        assert!(h.screen().contains("Press Ctrl+C again to quit"));
        h.advance(0.5);
        h.ctrl('c').await;
        assert_eq!(h.app().exit, Some(0));
    });
}

#[test]
fn esc_twice_clears_input_and_ctrl_z_undoes() {
    on_main_stack(|| async {
        let mut h = Harness::new("esc", vec![]);
        h.type_str("some text").await;
        h.key(KeyCode::Esc).await;
        assert!(h.screen().contains("Press Esc again to clear input"));
        h.key(KeyCode::Esc).await;
        assert!(h.screen().contains("Input cleared (ctrl+z to undo)"));
        assert_eq!(h.app().editor.text(), "");
        h.ctrl('z').await;
        assert_eq!(h.app().editor.text(), "some text");
    });
}

#[test]
fn esc_interrupts_a_running_turn() {
    on_main_stack(|| async {
        let mut h = Harness::new("interrupt", vec![text("never shown")]);
        h.type_str("long task").await;
        h.key(KeyCode::Enter).await;
        assert!(h.app().agent_running);
        assert!(h.screen().contains("Thinking..."));
        h.key(KeyCode::Esc).await;
        assert!(!h.app().agent_running);
        assert!(!h.runtime.busy());
        assert!(h.transcript().contains("■ Interrupted by user"), "{}", h.transcript());
        // Nothing was shown yet, so the prompt comes back.
        assert_eq!(h.app().editor.text(), "long task");
    });
}

#[test]
fn history_recalls_prompts() {
    on_main_stack(|| async {
        let mut h = Harness::new("history", vec![text("one"), text("two")]);
        h.submit("first prompt").await;
        h.submit("second prompt").await;
        h.key(KeyCode::Up).await;
        assert_eq!(h.app().editor.text(), "second prompt");
        h.key(KeyCode::Up).await;
        assert_eq!(h.app().editor.text(), "first prompt");
        h.key(KeyCode::Down).await;
        assert_eq!(h.app().editor.text(), "second prompt");
    });
}

#[test]
fn multiline_input_with_ctrl_j() {
    on_main_stack(|| async {
        let mut h = Harness::new("multiline", vec![text("ok")]);
        h.type_str("line one").await;
        h.ctrl('j').await;
        h.type_str("line two").await;
        assert_eq!(h.app().editor.text(), "line one\nline two");
        h.key(KeyCode::Enter).await;
        h.settle().await;
        let transcript = h.transcript();
        assert!(transcript.contains("> line one"), "{transcript}");
        assert!(transcript.contains("  line two"), "{transcript}");
    });
}

#[test]
fn todos_render_from_write_todos() {
    on_main_stack(|| async {
        let todos = json!({"todos": [
            {"content": "Plan", "status": "completed"},
            {"content": "Build", "status": "in_progress"},
            {"content": "Ship", "status": "pending"}
        ]});
        let mut h = Harness::new("todos", vec![call("c1", "write_todos", todos), text("planned")]);
        h.submit("plan").await;
        let transcript = h.transcript();
        assert!(transcript.contains("✓ done   Plan"), "{transcript}");
        assert!(transcript.contains("● active Build"), "{transcript}");
        assert!(transcript.contains("○ todo   Ship"), "{transcript}");
    });
}

#[test]
fn shell_commands_show_output() {
    on_main_stack(|| async {
        let mut h = Harness::new("shell", vec![]);
        h.submit("!echo hello-shell").await;
        let transcript = h.transcript();
        assert!(transcript.contains("hello-shell"), "{transcript}");
        assert!(h.screen().contains("$ echo hello-shell"));
    });
}

#[test]
fn thread_picker_lists_and_resumes() {
    on_main_stack(|| async {
        let mut h = Harness::new("threads", vec![]);
        h.submit("/threads").await;
        let screen = h.screen();
        assert!(screen.contains("Select Thread (current: thread-1)"), "{screen}");
        assert!(screen.contains("No threads found"), "{screen}");
        let cwd = h.root.join("project").to_string_lossy().into_owned();
        let thread = |id: &str, name: &str| ThreadInfo {
            thread_id: id.into(),
            agent_name: Some("agent".into()),
            updated_at: Some("2026-01-01T10:00:00+00:00".into()),
            latest_checkpoint_id: None,
            created_at: Some("2026-01-01T09:00:00+00:00".into()),
            git_branch: None,
            cwd: Some(cwd.clone()),
            thread_name: Some(name.into()),
            message_count: 4,
            initial_prompt: Some("fix the bug".into()),
        };
        let effects = h.runtime.app.on_background(Background::Threads(Ok(vec![
            thread("thread-1", "Current"),
            thread("thread-2", "Older"),
        ])));
        h.runtime.apply(effects).await;
        let screen = h.screen();
        assert!(screen.contains("Current"), "{screen}");
        assert!(screen.contains("Older"), "{screen}");
        assert!(screen.contains("Ctrl+C copy ID"), "{screen}");
        assert!(screen.contains("Esc cancel"), "{screen}");
        h.ctrl('c').await;
        assert_eq!(h.runtime.clipboard.last().map(String::as_str), Some("thread-1"));
        h.key(KeyCode::Esc).await;
        assert!(h.app().modal.is_none());
        // Python resolves the target in the checkpoint store first; this
        // harness has none, so the thread is not found.
        h.submit("/threads -r thread-1").await;
        assert!(
            h.transcript().contains("No previous threads for 'agent' to resume.")
                || h.transcript().contains("Thread 'thread-1' not found."),
            "{}",
            h.transcript()
        );
        // A resolved target of the active agent resumes in place.
        let effects = h
            .runtime
            .app
            .on_background(Background::ResumeTarget(Ok(("thread-1".into(), "agent".into()))));
        h.runtime.apply(effects).await;
        assert!(h.screen().contains("Already on thread: thread-1"));
        // Another agent's thread asks first.
        let effects = h
            .runtime
            .app
            .on_background(Background::ResumeTarget(Ok(("t-9".into(), "coder".into()))));
        h.runtime.apply(effects).await;
        assert!(
            h.transcript()
                .contains("Agent 'coder' is no longer available, so thread t-9 was not resumed.")
        );
        std::fs::create_dir_all(h.root.join("home").join(".deepagents").join("coder")).unwrap();
        let effects = h
            .runtime
            .app
            .on_background(Background::ResumeTarget(Ok(("t-9".into(), "coder".into()))));
        h.runtime.apply(effects).await;
        let screen = h.screen();
        assert!(screen.contains("Switch agents to resume?"), "{screen}");
        assert!(
            screen.contains("Thread t-9 belongs to agent coder, but agent is active."),
            "{screen}"
        );
        h.key(KeyCode::Esc).await;
        assert!(h.transcript().contains("Agent switch canceled; staying on the current thread."));
        // A resume policy block is shown instead of the prompt.
        let effects = h.runtime.app.on_background(Background::ResumeBlock {
            thread: "t-9".into(),
            agent: "coder".into(),
            block: Some(
                "Thread t-9 cannot be resumed because it is older than the configured maximum age."
                    .into(),
            ),
        });
        h.runtime.apply(effects).await;
        assert!(h.transcript().contains("Thread t-9 cannot be resumed because"));
        // A thread from another directory offers the switch.
        let other = h.root.join("other");
        let effects = h.runtime.app.on_background(Background::ThreadCwd {
            thread: "t-9".into(),
            agent: "coder".into(),
            raw: Some(other.display().to_string()),
            status: Some(deepagents_cli::resume_policy::CwdMatch::Mismatch(other.clone())),
            settings_change: true,
        });
        h.runtime.apply(effects).await;
        let screen = h.screen();
        assert!(screen.contains("Switch to the thread's original directory?"), "{screen}");
        assert!(screen.contains("A: don't switch"), "{screen}");
        h.key(KeyCode::Char('a')).await;
        assert!(!h.screen().contains("Switch to the thread's original directory?"));
    });
}

#[test]
fn model_picker_opens_and_closes() {
    on_main_stack(|| async {
        let mut h = Harness::new("models", vec![]);
        h.submit("/model").await;
        let screen = h.screen();
        assert!(screen.contains("Select Model (current: fake:scripted)"), "{screen}");
        assert!(screen.contains("Recent"), "{screen}");
        assert!(screen.contains("Ctrl+S set default"), "{screen}");
        assert!(screen.contains("Ctrl+N IDs"), "{screen}");
        let help =
            deepagents_cli::tui::pickers::ModelPicker::new("fake", "scripted", None, UNICODE)
                .help_text();
        assert_eq!(
            help,
            "↑/↓ navigate • Tab autocomplete • Enter select • Ctrl+S set default • Ctrl+R all models • Ctrl+N IDs • Esc close"
        );
        h.key(KeyCode::Esc).await;
        assert!(h.app().modal.is_none());
        h.submit("/model fake:scripted").await;
        assert!(h.screen().contains("Already using fake:scripted"));
        h.submit("/model --default").await;
        assert!(h.transcript().contains("Usage: /model --default provider:model"));
    });
}

#[test]
fn copy_command_copies_latest_reply() {
    on_main_stack(|| async {
        let mut h = Harness::new("copy", vec![text("copy me")]);
        h.submit("/copy").await;
        assert!(h.transcript().contains("No message to copy yet."));
        h.submit("hello").await;
        h.submit("/copy").await;
        assert!(h.transcript().contains("Copied latest response to clipboard."));
        assert_eq!(h.runtime.clipboard.last().map(String::as_str), Some("copy me"));
    });
}

#[test]
fn edit_approval_shows_a_diff_then_the_result() {
    on_main_stack(|| async {
        let mut h = Harness::new(
            "edit",
            vec![
                call(
                    "c1",
                    "edit_file",
                    json!({"file_path": "@ROOT@a.txt", "old_string": "two", "new_string": "TWO"}),
                ),
                text("edited"),
            ],
        );
        std::fs::write(h.root.join("project").join("a.txt"), "one\ntwo\nthree\n").unwrap();
        h.submit("edit").await;
        let screen = h.screen();
        assert!(screen.contains(">>> edit_file Requires Approval <<<"), "{screen}");
        assert!(screen.contains("- two"), "{screen}");
        assert!(screen.contains("+ TWO"), "{screen}");
        h.key(KeyCode::Enter).await;
        h.settle().await;
        let transcript = h.transcript();
        assert!(transcript.contains("a.txt  +1 -1"), "{transcript}");
        assert!(transcript.contains("Edited "), "{transcript}");
        assert_eq!(
            std::fs::read_to_string(h.root.join("project").join("a.txt")).unwrap(),
            "one\nTWO\nthree\n"
        );
        assert!(h.app().entries.iter().any(|e| matches!(e, Entry::Diff(_))));
    });
}

fn proposal(objective: &str, criteria: &str) -> AiMessage {
    call("proposal", "GoalProposal", json!({"objective": objective, "criteria": criteria}))
}

#[test]
fn goal_drafts_criteria_for_review() {
    on_main_stack(|| async {
        let mut h = Harness::with_goal(
            "goal",
            vec![],
            Some(vec![
                proposal("add a README", "- README.md exists"),
                proposal("add a README", "- README.md has a title"),
            ]),
        );
        h.submit("/goal add a README").await;
        let screen = h.screen();
        assert!(screen.contains("› Review goal criteria"), "{screen}");
        assert!(screen.contains("Proposed criteria"), "{screen}");
        assert!(screen.contains("README.md exists"), "{screen}");
        assert!(screen.contains("› 1. Accept proposed criteria (y)"), "{screen}");
        assert!(screen.contains("  4. Cancel (n)"), "{screen}");
        assert!(
            screen.contains("↑/↓ navigate • Enter select • y/e/r/n quick keys • Esc cancel"),
            "{screen}"
        );
        // Reject with a message drafts again.
        h.key(KeyCode::Char('r')).await;
        assert!(
            h.screen()
                .contains("Enter regenerate • Ctrl+J newline • Ctrl+G external editor • Esc back")
        );
        h.key(KeyCode::Enter).await;
        assert!(h.screen().contains("Enter some feedback, or press Esc to go back"));
        h.type_str("needs a title").await;
        h.key(KeyCode::Enter).await;
        h.settle().await;
        assert!(h.screen().contains("README.md has a title"), "{}", h.screen());
        h.key(KeyCode::Char('n')).await;
        assert!(h.transcript().contains("Goal proposal cancelled."));
        assert!(h.app().goal_review.is_none());
        h.submit("/goal show").await;
        assert!(h.transcript().contains("No goal set. Use `/goal <objective>` to set one."));
    });
}

#[test]
fn accepted_goal_starts_the_graded_run() {
    on_main_stack(|| async {
        let mut h = Harness::with_goal(
            "goal-accept",
            vec![],
            Some(vec![proposal("ship it", "- tests pass")]),
        );
        h.submit("/goal ship it").await;
        h.key(KeyCode::Char('y')).await;
        assert!(h.transcript().contains("Goal accepted. It will stay active for this thread until paused, completed, blocked, or cleared."));
        assert!(h.app().agent_running);
        assert_eq!(h.app().active_goal, Some(("ship it".to_owned(), "- tests pass".to_owned())));
    });
}

#[test]
fn ask_user_prompt_answers_the_tool() {
    on_main_stack(|| async {
        let mut h = Harness::new(
            "ask-user",
            vec![
                call(
                    "q1",
                    "ask_user",
                    json!({"questions": [{"question": "Color? (required)", "type": "multiple_choice", "choices": [{"value": "red"}, {"value": "blue"}]}]}),
                ),
                text("Blue it is."),
            ],
        );
        h.submit("pick a color").await;
        let screen = h.screen();
        assert!(screen.contains("› Agent has a question for you"), "{screen}");
        assert!(screen.contains("Color? (required)"), "{screen}");
        assert!(screen.contains("› red"), "{screen}");
        assert!(screen.contains("• Other (type your answer)"), "{screen}");
        assert!(screen.contains("Enter to continue"), "{screen}");
        h.key(KeyCode::Down).await;
        h.key(KeyCode::Enter).await;
        h.settle().await;
        assert!(h.app().ask_user.is_none());
        assert!(h.transcript().contains("Blue it is."), "{}", h.transcript());
    });
}

#[test]
fn ask_user_text_opens_the_external_editor() {
    on_main_stack(|| async {
        let mut h = Harness::new(
            "ask-user-editor",
            vec![
                call(
                    "q1",
                    "ask_user",
                    json!({"questions": [{"question": "Name?", "type": "text"}]}),
                ),
                text("Thanks."),
            ],
        );
        h.submit("ask me").await;
        let screen = h.screen();
        assert!(screen.contains("Ctrl+G external editor"), "{screen}");
        h.type_str("draft").await;
        h.ctrl('g').await;
        assert_eq!(h.runtime.editor_request.take().as_deref(), Some("draft"));
        let effects =
            h.runtime.app.on_background(Background::EditorClosed(Some("from editor\n".into())));
        assert!(effects.is_empty());
        // The chat input is untouched; the answer has the edited text.
        h.key(KeyCode::Enter).await;
        h.settle().await;
        assert!(h.app().ask_user.is_none());
        assert!(h.transcript().contains("Thanks."), "{}", h.transcript());
        assert!(h.transcript().contains("from editor"), "{}", h.transcript());
    });
}

#[test]
fn display_toggles_follow_python() {
    on_main_stack(|| async {
        let mut h = Harness::new("display", vec![text("hello there")]);
        h.submit("hi").await;
        h.settle().await;
        assert!(!h.app().show_timestamps);
        h.submit("/timestamps").await;
        assert!(h.screen().contains("Message timestamps shown."), "{}", h.screen());
        // The user and assistant messages carry a footer; Python's clock
        // shows seconds.
        let transcript = h.transcript();
        let footers = transcript
            .lines()
            .filter(|l| l.trim().len() >= 7 && l.trim().chars().filter(|c| *c == ':').count() == 2)
            .count();
        assert!(footers >= 2, "{transcript}");
        h.submit("/timestamps").await;
        assert!(h.screen().contains("Message timestamps hidden."));
        h.submit("/scrollbar").await;
        assert!(h.screen().contains("Chat scrollbar shown."));
        assert!(h.app().show_scrollbar);
        h.submit("/line-numbers").await;
        assert!(h.screen().contains("Line numbers hidden for new diffs."));
        assert!(!h.app().show_diff_line_numbers);
    });
}

#[test]
fn rename_btw_and_effort_follow_python() {
    on_main_stack(|| async {
        let mut h = Harness::new("rename", vec![text("hello there")]);
        h.submit("hi").await;
        h.settle().await;
        h.submit(&format!("/rename {}", "x".repeat(51))).await;
        assert!(
            h.app()
                .toasts
                .iter()
                .any(|t| t.text.contains("Thread names must contain between 1 and 50 characters")),
            "{:?}",
            h.app().toasts
        );
        h.submit("/rename").await;
        h.settle().await;
        assert!(
            h.app()
                .toasts
                .iter()
                .any(|t| t.text.contains("Thread naming is unavailable in this session.")),
            "{:?}",
            h.app().toasts
        );
        let side: deepagents_cli::tui::runtime::SideModel<'static> =
            Box::leak(Box::new(|_spec: Option<&str>| {
                let replies = vec![text("\"Greeting the assistant.\""), text("A side answer")];
                Ok(Arc::new(Scripted(Mutex::new(replies.into()))) as Arc<dyn ChatModel>)
            }));
        h.runtime.host.side_model = Some(side);
        h.submit("/rename").await;
        h.settle().await;
        assert!(h.screen().contains("Rename thread"), "{}", h.screen());
        assert!(h.screen().contains("Greeting the assistant"), "{}", h.screen());
        h.key(KeyCode::Enter).await;
        // The in-memory test thread is not in a sessions database.
        assert!(
            h.app()
                .toasts
                .iter()
                .any(|t| t.text.contains("Send a message before naming this thread.")),
            "{:?}",
            h.app().toasts
        );
        h.submit("/btw what was said?").await;
        h.settle().await;
        assert!(h.screen().contains("/btw"), "{}", h.screen());
        assert!(h.screen().contains("> what was said?"), "{}", h.screen());
        assert!(h.screen().contains("Ask a quick question without interrupting"), "{}", h.screen());
        h.key(KeyCode::Esc).await;
        h.submit("/effort high").await;
        assert!(
            h.transcript().contains("No model is configured yet. Run `/model` to choose one."),
            "{}",
            h.transcript()
        );
    });
}

#[test]
fn tools_lists_the_catalog() {
    on_main_stack(|| async {
        let mut h = Harness::new("tools", vec![]);
        h.submit("/tools").await;
        assert!(
            h.transcript().contains("Could not enumerate built-in tools. The agent still has"),
            "{}",
            h.transcript()
        );
        let lister: &'static (
                     dyn Fn() -> futures::future::BoxFuture<
            'static,
            Result<Vec<deepagents_cli::tools_cmd::ToolEntry>, String>,
        > + Send
                         + Sync
                 ) = Box::leak(Box::new(|| {
            Box::pin(async {
                Ok(vec![deepagents_cli::tools_cmd::ToolEntry {
                    name: "read_file".into(),
                    description: "Read a file.".into(),
                }])
            }) as futures::future::BoxFuture<'static, _>
        }));
        h.runtime.host.list_tools = Some(lister);
        h.submit("/tools").await;
        let transcript = h.transcript();
        assert!(transcript.contains("1 tool available"), "{transcript}");
        assert!(transcript.contains("Built-in"), "{transcript}");
        assert!(transcript.contains("read_file"), "{transcript}");
        assert!(transcript.contains("Read a file."), "{transcript}");
    });
}

#[test]
fn rubric_commands_keep_the_rubric_in_the_thread() {
    on_main_stack(|| async {
        let mut h = Harness::new("rubric", vec![]);
        h.submit("/rubric").await;
        assert!(h.transcript().contains("/rubric set <criteria>"), "{}", h.transcript());
        h.submit("/rubric clear").await;
        assert!(h.transcript().contains("No rubric set. Nothing to clear."));
        h.submit("/rubric set tests pass").await;
        h.settle().await;
        assert!(h.transcript().contains("Rubric set."), "{}", h.transcript());
        assert_eq!(h.app().goal_status_label(), "✓ Rubric set");
        h.submit("/rubric show").await;
        assert!(h.transcript().contains(" Rubric:\n tests pass"), "{}", h.transcript());
        assert!(h.transcript().contains("Rubric max iterations: 3 (SDK default)"));
        h.submit("/criteria next no unrelated changes").await;
        assert!(h.transcript().contains("Rubric set for next turn."));
        assert_eq!(h.app().goal_status_label(), "✓ Rubric: next turn");
        h.submit("/rubric max-iterations 0").await;
        assert!(h.transcript().contains("Max iterations must be a positive whole number."));
        h.submit("/rubric max-iterations").await;
        assert!(h.transcript().contains("Usage: /rubric max-iterations <N|clear>"));
        h.submit("/rubric max-iterations clear").await;
        assert!(h.transcript().contains("Max iterations already use the SDK default (3)."));
        h.submit("/rubric clear").await;
        h.settle().await;
        assert!(h.transcript().contains("Rubric cleared."), "{}", h.transcript());
        assert_eq!(h.app().goal_status_label(), "");
        h.submit("/goal amend tighter").await;
        assert!(h.transcript().contains("No active goal to amend."), "{}", h.transcript());
    });
}

#[test]
fn goal_state_is_kept_in_the_thread() {
    on_main_stack(|| async {
        let mut h = Harness::with_goal(
            "goal-thread",
            vec![text("working on it")],
            Some(vec![proposal("ship it", "- tests pass")]),
        );
        h.submit("/goal ship it").await;
        h.settle().await;
        // The pending proposal is kept in the thread, as Python's
        // `_pending_goal_*` channels.
        let config = RunConfig::thread("thread-1").unwrap();
        let state = h.runtime.host.agent.graph().get_state(&config).await.unwrap().unwrap();
        let data = &state.state.data;
        assert_eq!(data.get("_pending_goal_objective"), Some(&json!("ship it")));
        assert_eq!(data.get("_pending_goal_rubric"), Some(&json!("- tests pass")));
        assert_eq!(data.get("_pending_goal_kind"), Some(&json!("create")));
        h.key(KeyCode::Char('y')).await;
        h.settle().await;
        assert!(!h.transcript().contains("could not be saved"), "{}", h.transcript());
        let state = h.runtime.host.agent.graph().get_state(&config).await.unwrap().unwrap();
        assert_eq!(state.state.data.get("_pending_goal_objective").filter(|v| !v.is_null()), None);
        assert_eq!(state.state.data.get("_goal_objective"), Some(&json!("ship it")));
        h.submit("/goal pause").await;
        h.settle().await;
        assert!(
            h.transcript().contains("Goal paused. Use `/goal resume` to continue it."),
            "{}",
            h.transcript()
        );
        h.submit("/goal show").await;
        assert!(h.transcript().contains(" Status:\n paused"), "{}", h.transcript());
        assert!(h.transcript().contains("Goal is paused. It remains saved"));
        h.submit("/goal pause").await;
        assert!(h.transcript().contains("Goal is already paused."));
        assert_eq!(h.app().goal_status_label(), "⏸ Goal paused");
        h.submit("/goal resume").await;
        assert!(h.transcript().contains("Goal resumed."));
        h.settle().await;
        h.submit("/goal clear").await;
        h.settle().await;
        assert!(h.transcript().contains("Goal cleared."), "{}", h.transcript());
        assert!(h.app().active_goal.is_none());
        h.submit("/goal clear").await;
        assert!(h.transcript().contains("No goal set. Use `/goal <objective>` to set one."));
    });
}

#[test]
fn goal_usage_and_missing_agents() {
    on_main_stack(|| async {
        let mut h = Harness::new("goal-usage", vec![]);
        h.submit("/goal").await;
        assert!(h.transcript().contains("No goal set."), "{}", h.transcript());
        assert!(h.transcript().contains("  /goal <objective>"));
        h.submit("/goal do things").await;
        assert!(h.transcript().contains(
            "Could not generate acceptance criteria for this goal. Run `/goal` again to retry."
        ));
    });
}

#[test]
fn clicks_choose_approval_options() {
    on_main_stack(|| async {
        use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
        let mut h = Harness::new(
            "click",
            vec![
                call("c1", "write_file", json!({"file_path": "@ROOT@c.txt", "content": "c"})),
                text("ok"),
            ],
        );
        h.submit("write").await;
        let screen = h.screen();
        let row = screen.lines().position(|l| l.contains("2. Reject (n)")).unwrap();
        let click = MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: 5,
            row: u16::try_from(row).unwrap(),
            modifiers: KeyModifiers::NONE,
        };
        h.runtime.on_event(Event::Mouse(click)).await;
        h.settle().await;
        assert!(h.transcript().contains("Command rejected."), "{}", h.transcript());
    });
}

#[test]
fn file_mentions_complete_and_embed() {
    on_main_stack(|| async {
        let mut h = Harness::new("mention", vec![text("seen")]);
        std::fs::write(h.root.join("project").join("notes.md"), "remember me").unwrap();
        h.type_str("read @not").await;
        let screen = h.screen();
        assert!(screen.contains("@notes.md"), "{screen}");
        h.key(KeyCode::Tab).await;
        assert_eq!(h.app().editor.text(), "read @notes.md ");
        h.key(KeyCode::Enter).await;
        h.settle().await;
        let config = (h.runtime.host.config_for)("thread-1").unwrap();
        let messages =
            h.runtime.host.agent.graph().get_state(&config).await.unwrap().unwrap().state.messages;
        let human = messages.iter().find(|m| matches!(m, Message::Human { .. })).unwrap();
        let text = human.text();
        assert!(text.starts_with("read @notes.md\n\n\n## Referenced Files\n"), "{text}");
        assert!(text.contains("```text\nremember me\n```"), "{text}");
    });
}

#[test]
fn skill_command_pins_the_skill() {
    on_main_stack(|| async {
        let mut h = Harness::new("skill", vec![text("ok")]);
        // Pasted: typing would let the slash completion pick a command.
        h.runtime.on_event(Event::Paste("/skill:Demo do it".into())).await;
        h.key(KeyCode::Enter).await;
        h.settle().await;
        let screen = h.screen();
        assert!(screen.contains("/ skill:demo"), "{screen}");
        assert!(screen.contains("User request: do it"), "{screen}");
        h.runtime.on_event(Event::Paste("/skill: ".into())).await;
        h.key(KeyCode::Enter).await;
        h.settle().await;
        assert!(h.transcript().contains("Usage: /skill:<name> [args]"));
    });
}

#[test]
fn ctrl_r_searches_prompt_history() {
    on_main_stack(|| async {
        let mut h = Harness::new("search", vec![text("one"), text("two")]);
        h.submit("first prompt").await;
        h.submit("second prompt").await;
        h.ctrl('r').await;
        let screen = h.screen();
        assert!(screen.contains("Tab/Enter insert"), "{screen}");
        assert!(screen.contains("second prompt"), "{screen}");
        h.type_str("fir").await;
        h.key(KeyCode::Enter).await;
        assert_eq!(h.app().editor.text(), "first prompt");
        assert!(h.app().prompt_search.is_none());
        // Esc keeps the draft; a second Ctrl+R opens the full clipboard.
        h.ctrl('r').await;
        h.key(KeyCode::Esc).await;
        assert_eq!(h.app().editor.text(), "first prompt");
        h.ctrl('r').await;
        h.ctrl('r').await;
        let screen = h.screen();
        assert!(screen.contains("Prompt Clipboard"), "{screen}");
        h.ctrl('c').await;
        assert_eq!(h.runtime.clipboard.last().map(String::as_str), Some("first prompt"));
        h.key(KeyCode::Esc).await;
        assert!(h.app().modal.is_none());
    });
}

#[test]
fn skill_trust_prompt_answers_the_interrupt() {
    on_main_stack(|| async {
        use deepagents_cli::tui::app::{Effect, TurnInput};
        let mut h = Harness::new("trust", vec![]);
        let interrupt: langgraph::Interrupt = serde_json::from_value(json!({
            "id": "i1",
            "value": {"type": "skill_trust", "skill": "demo", "directory": "/x/skills/demo"},
        }))
        .unwrap();
        let app = &mut h.runtime.app;
        app.agent_running = true;
        app.on_background(Background::Interrupts(vec![interrupt.clone()]));
        app.on_background(Background::TurnDone(Ok(())));
        let screen = h.screen();
        assert!(screen.contains("Allow skill from outside trusted directories?"), "{screen}");
        let effects = h.runtime.app.on_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        let answer = effects.iter().find_map(|e| match e {
            Effect::Turn { input: TurnInput::Resume(answers), .. } => answers.get("i1").cloned(),
            _ => None,
        });
        assert_eq!(answer, Some(json!({"approved": false})));
        // A denied directory is not asked about again.
        let app = &mut h.runtime.app;
        app.agent_running = true;
        app.on_background(Background::Interrupts(vec![interrupt]));
        app.on_background(Background::TurnDone(Ok(())));
        assert!(app.modal.is_none());
        assert!(h.transcript().contains("you denied trust for /x/skills/demo earlier"));
    });
}

#[test]
fn pinned_skill_body_fills_the_skill_row() {
    assert_eq!(deepagents_cli::tui::app::strip_frontmatter("---\nname: x\n---\n\nBody"), "Body");
    assert_eq!(deepagents_cli::tui::app::strip_frontmatter("plain"), "plain");
}

#[test]
fn debug_console_shows_the_snapshot() {
    on_main_stack(|| async {
        let mut h = Harness::new("debug", vec![]);
        h.runtime.on_event(Event::Paste("/debug".into())).await;
        h.key(KeyCode::Enter).await;
        let screen = h.screen();
        assert!(screen.contains("Debug Console"), "{screen}");
        assert!(screen.contains("Approval mode"), "{screen}");
        assert!(screen.contains("Sandbox") && screen.contains("local"), "{screen}");
        assert!(screen.contains("Esc close"), "{screen}");
        h.key(KeyCode::Char('c')).await;
        h.key(KeyCode::Esc).await;
        assert!(h.app().modal.is_none());
    });
}

#[test]
fn custom_events_feed_the_panel_and_rubric_results() {
    on_main_stack(|| async {
        let mut h = Harness::new("custom", vec![]);
        let app = &mut h.runtime.app;
        app.agent_running = true;
        app.on_background(Background::Custom(json!({
            "type": "subagent", "phase": "start", "id": "s1", "eval_id": "e1",
            "subagent_type": "general-purpose", "description": "scan the repo",
        })));
        app.on_background(Background::Custom(json!({
            "type": "rubric_evaluation_end", "result": "failed",
        })));
        let screen = h.screen();
        assert!(screen.contains("dynamic subagents"), "{screen}");
        assert!(screen.contains("general-purpose: scan the repo"), "{screen}");
        assert!(screen.contains("Rubric is invalid or cannot be evaluated"), "{screen}");
        assert!(screen.contains("click or Ctrl+O to show details"), "{screen}");
        h.ctrl('t').await;
        assert!(!h.app().subagent_panel.expanded);
        h.ctrl('o').await;
        assert!(h.screen().contains("Review or replace the rubric before grading again."));
    });
}

#[test]
fn hook_status_shows_after_two_seconds() {
    on_main_stack(|| async {
        let mut h = Harness::new("hookstatus", vec![]);
        h.runtime.app.update_hook_status("Running lint hook".into());
        assert!(!h.screen().contains("Running lint hook"));
        h.advance(2.1);
        assert!(h.screen().contains("Running lint hook"));
        h.runtime.app.update_hook_status(String::new());
        assert!(!h.screen().contains("Running lint hook"));
    });
}

#[test]
fn prompts_command_opens_the_search() {
    on_main_stack(|| async {
        let mut h = Harness::new("prompts", vec![text("one")]);
        h.submit("first prompt").await;
        h.runtime.on_event(Event::Paste("/prompts".into())).await;
        h.key(KeyCode::Enter).await;
        assert!(h.app().prompt_search.is_some());
    });
}

#[test]
fn cost_command_and_footer_follow_python() {
    on_main_stack(|| async {
        let mut h = Harness::new("cost", vec![text("hello there")]);
        h.submit("/cost").await;
        assert!(h.screen().contains("Cost & Token Breakdown"), "{}", h.screen());
        assert!(h.screen().contains("No model usage recorded for this thread yet."));
        h.key(KeyCode::Esc).await;
        assert!(!h.screen().contains("Cost & Token Breakdown"));
        h.submit("hi").await;
        h.settle().await;
        assert_eq!(h.app().cost.thread_stats.request_count, 1);
        assert_eq!(h.app().cost.thread_stats.input_tokens, 1200);
        assert!(h.screen().contains("$0.00"), "{}", h.screen());
        h.submit("/tokens").await;
        assert!(h.transcript().contains("1.2K"), "{}", h.transcript());
        // Python's side-cost cache: a /btw charge shows at once.
        let mut side = deepagents_cli::cost_tracking::empty_cost_breakdown(true);
        side.request_count = 1;
        side.priced_request_count = 1;
        side.total_cost_usd = 0.5;
        let thread_id = h.app().thread_id.clone();
        h.runtime.app.on_background(Background::SideCost { thread_id, breakdown: Some(side) });
        assert!((h.app().displayed_cost_usd() - 0.5).abs() < 1e-9);
        assert!(
            h.app().format_cost_summary().contains("- Side questions and thread names: $0.50"),
            "{}",
            h.app().format_cost_summary()
        );
    });
}

#[test]
fn reload_and_restart_report_like_python() {
    on_main_stack(|| async {
        let mut h = Harness::new("reload", vec![text("hello")]);
        // Without a launch to reload, the agent is not rebuilt.
        h.submit("/reload").await;
        let transcript = h.transcript();
        assert!(transcript.contains("Configuration reloaded."), "{transcript}");
        assert!(transcript.contains("Model config caches cleared."), "{transcript}");
        assert!(
            transcript.contains("The agent keeps its current skills until its server restarts."),
            "{transcript}"
        );
        let report = deepagents_cli::tui::app::ReloadReport {
            changes: vec!["openai_api_key: unset -> set".into()],
            skills: Some((vec!["web".into()], Vec::new())),
            plugin_report: Some(
                "\nPlugins: 0 plugins | 0 skills | 0 plugin MCP servers | 0 hooks".into(),
            ),
            restarted: Some(Ok(())),
            mcp_servers: Some(Vec::new()),
            ..Default::default()
        };
        h.runtime.app.on_background(Background::Reloaded { restart: false, report });
        let transcript = h.transcript();
        assert!(
            transcript
                .contains("Configuration reloaded. Changes:\n  - openai_api_key: unset -> set")
                || transcript.contains("openai_api_key: unset -> set"),
            "{transcript}"
        );
        assert!(transcript.contains("Added: web"), "{transcript}");
        assert!(transcript.contains("Agent server restarted."), "{transcript}");
        assert!(transcript.contains("MCP configuration re-read (including .mcp.json)."));
        assert!(transcript.contains("MCP server changes: no metadata changes detected."));
        h.submit("/restart").await;
        let transcript = h.transcript();
        assert!(
            transcript.contains("Restart did not complete. Run `/restart` to try again."),
            "{transcript}"
        );
        assert!(!transcript.contains("Restarting server..."), "{transcript}");
    });
}

#[test]
fn context_command_shows_usage_like_python() {
    on_main_stack(|| async {
        let mut h = Harness::new("context", vec![text("hello there")]);
        h.submit("/context").await;
        // Python: an unreported thread counts as 0 of the window.
        assert!(h.screen().contains("0 / 200.0K  0.0%"), "{}", h.screen());
        assert!(h.screen().contains("Free space"), "{}", h.screen());
        h.key(KeyCode::Esc).await;
        h.submit("hi").await;
        h.settle().await;
        h.submit("/context").await;
        let screen = h.screen();
        assert!(screen.contains("Context"), "{screen}");
        assert!(screen.contains("Esc to close"), "{screen}");
    });
}

#[test]
fn install_and_uninstall_follow_the_unsupported_method_branch() {
    on_main_stack(|| async {
        let mut h = Harness::new("install", vec![text("hello")]);
        h.submit("/install").await;
        assert!(h.transcript().contains("Usage: /install <extra> [--force]"), "{}", h.transcript());
        h.submit("/install nosuchextra").await;
        assert!(
            h.transcript().contains("'nosuchextra' is not a known extra."),
            "{}",
            h.transcript()
        );
        h.submit("/install somepkg --package").await;
        assert!(h.screen().contains("Install package?"), "{}", h.screen());
        h.key(KeyCode::Esc).await;
        assert!(h.transcript().contains("Cancelled install of package 'somepkg'."));
        h.submit("/install somepkg --package --force").await;
        assert!(h.transcript().contains("Installing package 'somepkg'..."));
        assert!(
            h.transcript().contains("Install failed: nsupported install method"),
            "{}",
            h.transcript()
        );
        h.submit("/uninstall ollama").await;
        assert!(
            h.transcript().contains("Unsupported install method detected"),
            "{}",
            h.transcript()
        );
    });
}

#[test]
fn theme_picker_previews_selects_and_cancels_like_python() {
    on_main_stack(|| async {
        let mut h = Harness::new("theme", vec![text("hello")]);
        h.submit("/theme").await;
        let screen = h.screen();
        assert!(screen.contains("Select Theme"), "{screen}");
        assert!(screen.contains("LangChain Dark (current)"), "{screen}");
        h.key(KeyCode::Down).await;
        assert_eq!(h.app().theme, "langchain-light");
        assert_eq!(deepagents_cli::tui::theme::palette(), deepagents_cli::tui::theme::LIGHT);
        h.key(KeyCode::Char('n')).await;
        assert!(h.screen().contains("langchain (current)"), "{}", h.screen());
        h.key(KeyCode::Esc).await;
        assert_eq!(h.app().theme, "langchain");
        assert_eq!(deepagents_cli::tui::theme::palette(), deepagents_cli::tui::theme::DARK);
        h.submit("/theme").await;
        h.key(KeyCode::Down).await;
        h.key(KeyCode::Enter).await;
        assert_eq!(h.app().theme, "langchain-light");
        assert!(!h.screen().contains("Select Theme"));
        let report = deepagents_cli::tui::app::ReloadReport {
            themes: Some((
                deepagents_cli::configuration::ThemeRegistry::build(None),
                "nord".into(),
            )),
            ..Default::default()
        };
        h.runtime.app.on_background(Background::Reloaded { restart: false, report });
        assert!(h.transcript().contains("Switched theme to Nord."), "{}", h.transcript());
        assert_eq!(h.app().theme, "nord");
        deepagents_cli::tui::theme::set_palette(deepagents_cli::tui::theme::DARK);
    });
}

#[test]
fn agents_selector_switches_like_python() {
    on_main_stack(|| async {
        let mut h = Harness::new("agents", vec![text("hello")]);
        h.submit("/agents").await;
        assert!(h.screen().contains("No agents found in"), "{}", h.screen());
        h.key(KeyCode::Esc).await;
        let effects = h.runtime.app.on_background(Background::Agents {
            names: vec!["agent".into(), "coder".into()],
            default: Some("coder".into()),
        });
        h.runtime.apply(effects).await;
        let screen = h.screen();
        assert!(screen.contains("Select Agent"), "{screen}");
        assert!(screen.contains("agent (current)"), "{screen}");
        assert!(screen.contains("coder (default)"), "{screen}");
        assert!(screen.contains("Switching restarts the agent"), "{screen}");
        h.key(KeyCode::Down).await;
        h.key(KeyCode::Enter).await;
        assert!(
            h.app().toasts.iter().any(|t| t.text == "Agent 'coder' is no longer available."),
            "{:?}",
            h.app().toasts
        );
        std::fs::create_dir_all(h.root.join("home").join(".deepagents").join("coder")).unwrap();
        let thread = h.app().thread_id.clone();
        let effects = h.runtime.app.on_background(Background::Agents {
            names: vec!["agent".into(), "coder".into()],
            default: None,
        });
        h.runtime.apply(effects).await;
        h.key(KeyCode::Down).await;
        h.key(KeyCode::Enter).await;
        // No agent factory here: the swap fails and rolls back.
        assert!(
            h.transcript().contains("Server failed to start: Agent switching is not available."),
            "{}",
            h.transcript()
        );
        assert_eq!(h.app().thread_id, thread);
        let effects = h.runtime.app.on_background(Background::AgentSwitched(
            deepagents_cli::tui::app::AgentSwitch {
                name: "coder".into(),
                previous_thread: thread,
                had_output: true,
                resumable: true,
                result: Ok(("fake".into(), "scripted".into(), Some(200_000))),
                saved: true,
                resume: None,
            },
        ));
        h.runtime.apply(effects).await;
        let transcript = h.transcript();
        assert!(transcript.contains("Switched to coder. New thread started."), "{transcript}");
        assert!(transcript.contains("Resume previous thread with /threads -r"), "{transcript}");
        assert_eq!(h.app().config.assistant_id, "coder");
        // A cross-agent resume confirms once the history loaded.
        let effects = h.runtime.app.on_background(Background::AgentSwitched(
            deepagents_cli::tui::app::AgentSwitch {
                name: "agent".into(),
                previous_thread: "t-1".into(),
                had_output: false,
                resumable: false,
                result: Ok(("fake".into(), "scripted".into(), Some(200_000))),
                saved: true,
                resume: Some("t-2".into()),
            },
        ));
        assert!(effects.iter().any(|e| matches!(e, Effect::LoadThread(id) if id == "t-2")));
        let effects =
            h.runtime.app.on_background(Background::ThreadMessages("t-2".into(), Ok(Vec::new())));
        h.runtime.apply(effects).await;
        assert!(
            h.transcript().contains("Switched to agent and resumed thread t-2."),
            "{}",
            h.transcript()
        );
    });
}

#[test]
fn resume_blocked_offers_a_new_session_or_exit_like_python() {
    on_main_stack(|| async {
        let mut h = Harness::new("blocked", vec![text("hello")]);
        h.runtime.app.modal = Some(deepagents_cli::tui::app::Modal::ResumeBlocked(
            "Thread t-1 is open elsewhere. Close it there to resume.".into(),
            0,
        ));
        let screen = h.screen();
        assert!(screen.contains("Thread can't be resumed"), "{screen}");
        assert!(screen.contains("Choose what to do next."), "{screen}");
        assert!(screen.contains("Start a new session"), "{screen}");
        h.key(KeyCode::Enter).await;
        assert!(h.app().modal.is_none());
        assert!(h.app().exit.is_none());
        h.runtime.app.modal =
            Some(deepagents_cli::tui::app::Modal::ResumeBlocked("blocked".into(), 0));
        h.key(KeyCode::Down).await;
        h.key(KeyCode::Enter).await;
        assert_eq!(h.app().exit, Some(0));
    });
}

#[test]
fn context_doctor_reports_like_python() {
    on_main_stack(|| async {
        let mut h = Harness::new("doctor", vec![text("hello")]);
        h.submit("/context-doctor").await;
        let transcript = h.transcript();
        assert!(
            transcript.contains("Fresh-session context audit (estimated tokens)"),
            "{transcript}"
        );
        assert!(transcript.contains("unavailable for custom or remote agent"), "{transcript}");
        assert!(transcript.contains("TOTAL injected before conversation"), "{transcript}");
        assert!(
            transcript
                .contains("Trim skills or disable an MCP server, then run /context-doctor again."),
            "{transcript}"
        );
    });
}

#[test]
fn notification_center_lists_drills_and_suppresses_like_python() {
    use deepagents_cli::notifications::{
        ActionId, MissingDepPayload, NotificationAction, Payload, PendingNotification,
        build_missing_tool_notification,
    };
    use deepagents_cli::tui::app::Severity;
    on_main_stack(|| async {
        let mut h = Harness::new("notices", vec![text("hello")]);
        let env = deepagents_cli::env::Env::default();
        h.runtime.app.notify_actionable(
            build_missing_tool_notification("ripgrep", &env),
            Severity::Warning,
            15,
        );
        h.runtime.app.notify_actionable(
            build_missing_tool_notification("tavily", &env),
            Severity::Warning,
            15,
        );
        let screen = h.screen();
        assert!(screen.contains("Web search disabled"), "{screen}");
        assert!(screen.contains("Press ctrl+n to review"), "{screen}");
        h.ctrl('n').await;
        assert!(h.app().toasts.is_empty());
        let screen = h.screen();
        for text in ["Notifications", "Pending", "ripgrep is not installed", "Preferences"] {
            assert!(screen.contains(text), "{text}: {screen}");
        }
        assert!(screen.contains("Notification settings"), "{screen}");
        // ctrl+n over a modal points at closing it.
        h.ctrl('n').await;
        assert!(h.screen().contains("Close the current dialog to view notifications."));
        // Drill into tavily, back with Esc.
        h.key(KeyCode::Down).await;
        h.key(KeyCode::Enter).await;
        let screen = h.screen();
        assert!(screen.contains("Add a Tavily API key to enable web search."), "{screen}");
        assert!(screen.contains("Enter API key"), "{screen}");
        assert!(screen.contains("Enter select"), "{screen}");
        h.key(KeyCode::Esc).await;
        assert!(h.screen().contains("Notification settings"), "{}", h.screen());
        // Suppress ripgrep in place: the center stays, the row goes.
        h.key(KeyCode::Up).await;
        h.key(KeyCode::Enter).await;
        h.key(KeyCode::Down).await;
        h.key(KeyCode::Enter).await;
        let screen = h.screen();
        assert!(screen.contains("Won't warn about ripgrep again."), "{screen}");
        assert!(!screen.contains("ripgrep is not installed"), "{screen}");
        assert!(screen.contains("Notifications"), "{screen}");
        // Settings expand under the row and toggle.
        h.key(KeyCode::Down).await;
        h.key(KeyCode::Enter).await;
        let screen = h.screen();
        assert!(screen.contains("Warn when ripgrep is not installed"), "{screen}");
        assert!(screen.contains("Space/Enter toggle"), "{screen}");
        h.key(KeyCode::Char(' ')).await;
        h.key(KeyCode::Esc).await;
        assert!(h.screen().contains("Enter open"), "{}", h.screen());
        h.key(KeyCode::Esc).await;
        assert!(!h.screen().contains("Notification settings"));
        // A terminal action closes the center and runs.
        h.runtime.app.notices.add(
            PendingNotification::new(
                "dep:x",
                "x is not installed",
                "x",
                vec![NotificationAction {
                    action_id: ActionId::CopyInstall,
                    label: "Copy install command".into(),
                    primary: true,
                }],
                Payload::MissingDep(MissingDepPayload {
                    tool: "x".into(),
                    install_command: Some("install x".into()),
                    url: None,
                }),
            )
            .unwrap(),
        );
        h.submit("/notifications").await;
        h.key(KeyCode::Down).await;
        h.key(KeyCode::Enter).await;
        h.key(KeyCode::Enter).await;
        assert_eq!(h.runtime.clipboard.last().map(String::as_str), Some("install x"));
        assert!(h.screen().contains("Copied: install x"), "{}", h.screen());
        assert!(h.app().modal.is_none());
    });
}

#[test]
fn auth_manager_saves_replaces_and_deletes_like_python() {
    on_main_stack(|| async {
        let mut h = Harness::new("auth", vec![text("hello")]);
        h.submit("/auth").await;
        let screen = h.screen();
        assert!(screen.contains("Manage API keys"), "{screen}");
        assert!(screen.contains("Anthropic"), "{screen}");
        assert!(screen.contains("[missing]"), "{screen}");
        assert!(screen.contains("Enter add"), "{screen}");
        // Open the first row's prompt.
        h.key(KeyCode::Enter).await;
        let screen = h.screen();
        assert!(screen.contains("API key for Anthropic"), "{screen}");
        assert!(screen.contains("Paste your API key"), "{screen}");
        assert!(screen.contains("Subscription plans"), "{screen}");
        h.key(KeyCode::Enter).await;
        assert!(h.screen().contains("API key cannot be empty."), "{}", h.screen());
        h.runtime.on_event(Event::Paste("sk-test".into())).await;
        assert!(h.screen().contains("\u{2022}\u{2022}\u{2022}"), "{}", h.screen());
        h.key(KeyCode::F(2)).await;
        h.key(KeyCode::Tab).await;
        h.type_str("ftp://x").await;
        h.key(KeyCode::Enter).await;
        assert!(h.screen().contains("Base URL must be an http(s) URL."), "{}", h.screen());
        for _ in 0..7 {
            h.key(KeyCode::Backspace).await;
        }
        h.key(KeyCode::Enter).await;
        let screen = h.screen();
        assert!(screen.contains("Successfully saved key for Anthropic."), "{screen}");
        assert!(screen.contains("[stored]"), "{screen}");
        assert!(screen.contains("Enter replace/delete"), "{screen}");
        // Replace prompt, then delete.
        h.key(KeyCode::Enter).await;
        assert!(h.screen().contains("Replace key for Anthropic (stored)"), "{}", h.screen());
        h.ctrl('d').await;
        assert!(h.screen().contains("Delete stored API key for anthropic?"), "{}", h.screen());
        h.key(KeyCode::Enter).await;
        let screen = h.screen();
        assert!(screen.contains("Successfully removed key for Anthropic."), "{screen}");
        h.key(KeyCode::Esc).await;
        assert!(!h.screen().contains("Manage API keys"));
    });
}

#[test]
fn codex_sign_in_screen_shows_a_collapsible_browser_url() {
    use deepagents_cli::tui::app::{CodexEvent, Modal};
    on_main_stack(|| async {
        let mut h = Harness::new("codex", vec![text("hello")]);
        h.submit("/auth").await;
        let Some(Modal::AuthManager(manager)) = &mut h.runtime.app.modal else {
            panic!("no auth manager");
        };
        manager.index = manager.rows.iter().position(|r| r.provider == "openai_codex").unwrap();
        // The sign-in effect is not run: no browser, no network.
        let enter = KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE);
        let effects = h.runtime.app.on_key(enter);
        assert!(matches!(effects.as_slice(), [Effect::CodexLogin]), "{effects:?}");
        let screen = h.screen();
        assert!(screen.contains("Sign in with ChatGPT"), "{screen}");
        assert!(screen.contains("Preparing OAuth flow..."), "{screen}");
        assert!(screen.contains("\u{25b8} Browser URL"), "{screen}");
        let url = "https://auth.example/authorize?x=1".to_owned();
        let event = CodexEvent::Url { url: url.clone(), opened: true };
        h.runtime.app.on_background(Background::Codex(event));
        let screen = h.screen();
        assert!(screen.contains("Waiting for you to finish signing in..."), "{screen}");
        assert!(!screen.contains(&url), "{screen}");
        h.runtime.app.on_key(enter);
        let screen = h.screen();
        assert!(screen.contains("\u{25be} Browser URL") && screen.contains(&url), "{screen}");
        // Without a browser the section opens by itself.
        h.runtime.app.on_key(enter);
        let event = CodexEvent::Url { url: url.clone(), opened: false };
        h.runtime.app.on_background(Background::Codex(event));
        let screen = h.screen();
        assert!(screen.contains("open this URL manually:") && screen.contains(&url), "{screen}");
        let effects = h.runtime.app.on_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert!(matches!(effects.first(), Some(Effect::CodexLoginCancel)), "{effects:?}");
        assert!(h.screen().contains("Sign-in cancelled."), "{}", h.screen());
    });
}

#[test]
fn notification_enter_api_key_opens_the_auth_prompt_in_place() {
    use deepagents_cli::notifications::build_missing_tool_notification;
    on_main_stack(|| async {
        let mut h = Harness::new("notice-key", vec![text("hello")]);
        let env = deepagents_cli::env::Env::default();
        h.runtime.app.notices.add(build_missing_tool_notification("tavily", &env));
        h.ctrl('n').await;
        h.key(KeyCode::Enter).await;
        h.key(KeyCode::Enter).await;
        let screen = h.screen();
        assert!(screen.contains("API key for Tavily"), "{screen}");
        h.key(KeyCode::Esc).await;
        assert!(h.screen().contains("Web search disabled"), "{}", h.screen());
        h.key(KeyCode::Enter).await;
        h.key(KeyCode::Enter).await;
        h.type_str("tvly-x").await;
        h.key(KeyCode::Enter).await;
        let screen = h.screen();
        assert!(screen.contains("Restart to apply your new key."), "{screen}");
        assert!(screen.contains("No pending notifications."), "{screen}");
    });
}

#[test]
fn update_available_modal_and_install_progress_follow_python() {
    use deepagents_cli::tui::app::{UpdateCheck, UpdateInstallEvent, format_update_summary};
    on_main_stack(|| async {
        let mut h = Harness::new("update-modal", vec![text("hello")]);
        let check = UpdateCheck {
            latest: "9.9.9".into(),
            available: true,
            auto_update: false,
            should_notify: true,
            summary: format_update_summary("9.9.9", "0.0.1", "", ""),
            installed: "0.0.1".into(),
            installed_days_old: None,
            release_age: String::new(),
            installed_age: String::new(),
            upgrade_cmd: "uv tool install -U deepagents-code".into(),
        };
        let effects = h.runtime.app.on_background(Background::UpdateChecked {
            check: Some(Box::new(check.clone())),
            periodic: false,
        });
        assert!(effects.contains(&Effect::MarkUpdateNotified("9.9.9".into())));
        h.runtime.apply(effects).await;
        let screen = h.screen();
        assert!(screen.contains("Update available"), "{screen}");
        assert!(screen.contains("v9.9.9 is available."), "{screen}");
        assert!(screen.contains("View changelog"), "{screen}");
        assert!(screen.contains("> Install now") || screen.contains("Install now"), "{screen}");
        // "Skip this version" closes and removes the entry.
        h.key(KeyCode::Down).await;
        h.key(KeyCode::Down).await;
        h.key(KeyCode::Enter).await;
        let screen = h.screen();
        assert!(screen.contains("Skipped v9.9.9."), "{screen}");
        assert!(h.runtime.app.notices.get("update:available").is_none());
        assert_eq!(h.runtime.app.update_available.as_deref(), Some("9.9.9"));
        // A periodic recheck registers the entry and mounts the message once.
        let effects = h.runtime.app.on_background(Background::UpdateChecked {
            check: Some(Box::new(check)),
            periodic: true,
        });
        h.runtime.apply(effects).await;
        assert!(
            h.transcript().contains("Run /update, or press ctrl+n to review"),
            "{}",
            h.transcript()
        );
        // The install's progress modal and its failure.
        let started = UpdateInstallEvent::Started {
            key: "update:available".into(),
            latest: "9.9.9".into(),
            command: "uv tool install -U deepagents-code".into(),
            log_path: PathBuf::from("update.log"),
        };
        h.runtime.app.on_background(Background::UpdateInstall(started));
        let screen = h.screen();
        assert!(screen.contains("Updating dcode"), "{screen}");
        assert!(screen.contains("Installing v9.9.9..."), "{screen}");
        assert!(screen.contains("Esc close when complete"), "{screen}");
        h.key(KeyCode::Esc).await;
        assert!(h.screen().contains("Updating dcode"));
        h.runtime.app.on_background(Background::UpdateInstall(UpdateInstallEvent::Finished {
            success: false,
            output: "boom".into(),
            mock: false,
        }));
        let screen = h.screen();
        assert!(screen.contains("Update failed. Try manually:"), "{screen}");
        assert!(screen.contains("Auto-update failed. Run manually:"), "{screen}");
        assert!(screen.contains("Log: update.log"), "{screen}");
        h.key(KeyCode::Esc).await;
        assert!(!h.screen().contains("Updating dcode"));
    });
}

#[test]
fn mcp_viewer_toggle_reconnect_and_login_follow_python() {
    use deepagents_cli::mcp::{McpServerInfo, McpToolInfo};
    use deepagents_cli::tui::app::{McpLoginEvent, McpReconnectPrompt};
    on_main_stack(|| async {
        let mut h = Harness::new("mcp-viewer", vec![text("hello")]);
        let server = |name: &str, status: &str, tools: Vec<McpToolInfo>| McpServerInfo {
            name: name.into(),
            transport: "http".into(),
            tools,
            status: status.into(),
            error: (status == "error").then(|| "boom".to_owned()),
            pending_reconnect: false,
            uses_oauth: false,
            duration_ms: Some(1500),
        };
        let tool = |name: &str, description: &str| McpToolInfo {
            name: name.into(),
            description: description.into(),
            input_schema: Some(serde_json::json!({
                "type": "object",
                "properties": {"query": {"type": ["string", "null"]}},
                "required": ["query"],
            })),
        };
        h.runtime.app.config.mcp_servers = vec![
            server("docs", "ok", vec![tool("search", "Search docs"), tool("fetch", "Fetch")]),
            server("broken", "error", Vec::new()),
            server("linear", "unauthenticated", Vec::new()),
        ];
        h.submit("/mcp").await;
        let screen = h.screen();
        assert!(screen.contains("MCP Servers (3 servers, 2 tools)"), "{screen}");
        assert!(screen.contains("linear http"), "{screen}");
        assert!(screen.contains("unauthenticated"), "{screen}");
        assert!(screen.contains("docs http"), "{screen}");
        assert!(screen.contains("2 tools"), "{screen}");
        assert!(screen.contains("1.5 s"), "{screen}");
        assert!(screen.contains("Enter log in"), "{screen}");
        // The unauthenticated server sorts first; Tab jumps between headers.
        h.key(KeyCode::Tab).await;
        h.key(KeyCode::Tab).await;
        assert!(h.screen().contains("Enter details"), "{}", h.screen());
        h.key(KeyCode::Enter).await;
        let screen = h.screen();
        assert!(screen.contains("MCP Server Error: broken"), "{screen}");
        assert!(screen.contains("boom"), "{screen}");
        h.key(KeyCode::Esc).await;
        // Filtering by tool text, then expanding the tool.
        h.type_str("search").await;
        let screen = h.screen();
        assert!(screen.contains("search Search docs"), "{screen}");
        assert!(!screen.contains("broken"), "{screen}");
        h.key(KeyCode::Down).await;
        h.key(KeyCode::Enter).await;
        let screen = h.screen();
        assert!(screen.contains("Parameters:"), "{screen}");
        assert!(screen.contains("query: string|null *"), "{screen}");
        // A disable toggle's write landed: optimistic state, toast, Esc prompt.
        let effects = h.runtime.app.on_background(Background::McpDisableToggled {
            server: "docs".into(),
            disabled: true,
            ok: true,
            detail: None,
        });
        h.runtime.apply(effects).await;
        assert!(
            h.app().toasts.iter().any(|t| t.text
                == "MCP server 'docs' disabled. Run `/mcp reconnect` or press Ctrl+R to apply."),
            "{:?}",
            h.app().toasts
        );
        let docs = h.app().config.mcp_servers.iter().find(|s| s.name == "docs").unwrap();
        assert_eq!(docs.status, "disabled");
        assert_eq!(docs.error.as_deref(), Some("Disabled by user (pending reconnect)."));
        h.key(KeyCode::Esc).await;
        let screen = h.screen();
        assert!(screen.contains("Apply MCP server changes?"), "{screen}");
        assert!(screen.contains("Reconnect to apply the changes to docs."), "{screen}");
        h.key(KeyCode::Esc).await;
        assert!(
            h.app().toasts.iter().any(|t| t.text.contains("MCP server changes are still pending"))
        );
        // Re-enabling restores the original info and clears the pending set.
        let effects = h.runtime.app.on_background(Background::McpDisableToggled {
            server: "docs".into(),
            disabled: false,
            ok: true,
            detail: None,
        });
        h.runtime.apply(effects).await;
        let docs = h.app().config.mcp_servers.iter().find(|s| s.name == "docs").unwrap();
        assert_eq!(docs.status, "ok");
        assert!(h.app().mcp.pending_disable.is_empty());
        // Subcommands.
        h.submit("/mcp reconnect").await;
        assert!(h.transcript().contains("No MCP login is queued in this session."));
        h.submit("/mcp reconnect now").await;
        assert!(h.transcript().contains("Usage: /mcp reconnect [force]"));
        h.submit("/mcp login").await;
        assert!(h.transcript().contains("Usage: /mcp login <server>"));
        h.submit("/mcp nope").await;
        assert!(h.transcript().contains("Unknown `/mcp` subcommand: 'nope'."));
        h.submit("/mcp reconnect force").await;
        assert!(h.screen().contains("Force reconnect?"));
        h.key(KeyCode::Esc).await;
        // The login screen, then its reconnect prompt.
        let send = |h: &mut Harness, event: McpLoginEvent| {
            h.runtime.app.on_background(Background::McpLogin { server: "linear".into(), event })
        };
        send(&mut h, McpLoginEvent::Opened);
        send(
            &mut h,
            McpLoginEvent::AuthorizeUrl {
                url: "https://auth.example/authorize".into(),
                opened_in_browser: true,
            },
        );
        let screen = h.screen();
        assert!(screen.contains("MCP login: linear"), "{screen}");
        assert!(screen.contains("We opened your browser to connect linear."), "{screen}");
        assert!(screen.contains("Having trouble? Show manual authorization URL"), "{screen}");
        h.key(KeyCode::Enter).await;
        assert!(h.screen().contains("https://auth.example/authorize"));
        send(&mut h, McpLoginEvent::Finished(Ok(())));
        assert!(h.screen().contains("Reconnect required to load new tools."));
        h.runtime.app.now += std::time::Duration::from_secs(1);
        let due = h.runtime.app.due_effects();
        h.runtime.apply(due).await;
        assert!(h.transcript().contains("Logged in to 'linear'."));
        assert!(matches!(
            h.app().modal,
            Some(deepagents_cli::tui::app::Modal::McpReconnect(McpReconnectPrompt::Login(_)))
        ));
        h.key(KeyCode::Esc).await;
        let linear = h.app().config.mcp_servers.iter().find(|s| s.name == "linear").unwrap();
        assert_eq!(linear.status, "awaiting_reconnect");
        assert!(h.screen().contains("ready to load"), "{}", h.screen());
        assert!(h.screen().contains("reconnect • type to filter"), "{}", h.screen());
    });
}

#[test]
fn plugin_manager_adds_a_marketplace_installs_and_prompts_reload_like_python() {
    on_main_stack(|| async {
        let mut h = Harness::new("plugin-manager", vec![text("hello")]);
        let market = unique("plugin-manager-market");
        let write = |path: &std::path::Path, text: &str| {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        };
        write(
            &market.join(".claude-plugin").join("marketplace.json"),
            r#"{"name": "local", "plugins": [
                {"name": "demo", "source": "./plugins/demo", "description": "Demo plugin"}
            ]}"#,
        );
        let plugin = market.join("plugins").join("demo");
        write(
            &plugin.join(".claude-plugin").join("plugin.json"),
            r#"{"name": "demo", "version": "1.0.0"}"#,
        );
        write(
            &plugin.join("skills").join("review").join("SKILL.md"),
            "---\nname: review\ndescription: Reviews code.\n---\nReview it.\n",
        );
        h.submit("/plugins").await;
        h.settle().await;
        let screen = h.screen();
        assert!(screen.contains("> Plugins <"), "{screen}");
        assert!(screen.contains("Installed"), "{screen}");
        // Marketplaces is two tabs to the right; "+ Add marketplace" leads.
        h.key(KeyCode::Right).await;
        h.key(KeyCode::Right).await;
        let screen = h.screen();
        assert!(screen.contains("> Marketplaces <"), "{screen}");
        assert!(screen.contains("+ Add marketplace"), "{screen}");
        assert!(screen.contains("Enter add/view"), "{screen}");
        h.key(KeyCode::Enter).await;
        let screen = h.screen();
        assert!(screen.contains("Add Marketplace"), "{screen}");
        assert!(screen.contains("Enter marketplace source:"), "{screen}");
        h.key(KeyCode::Enter).await;
        assert!(h.screen().contains("Please enter a marketplace source."));
        h.runtime.on_event(Event::Paste(market.display().to_string())).await;
        h.key(KeyCode::Enter).await;
        h.settle().await;
        h.settle().await;
        let screen = h.screen();
        assert!(screen.contains("Added marketplace local (1 plugin(s))."), "{screen}");
        assert!(screen.contains("demo"), "{screen}");
        assert!(screen.contains("1 skill"), "{screen}");
        assert!(screen.contains("Demo plugin"), "{screen}");
        // The details view, then the install.
        h.key(KeyCode::Enter).await;
        let screen = h.screen();
        assert!(screen.contains("Plugin details"), "{screen}");
        assert!(screen.contains("Will install:"), "{screen}");
        assert!(screen.contains("Skills: demo@local:review"), "{screen}");
        assert!(screen.contains("Make sure you trust a plugin"), "{screen}");
        h.key(KeyCode::Enter).await;
        h.settle().await;
        h.settle().await;
        let screen = h.screen();
        assert!(screen.contains("Installed demo. Run /reload to activate."), "{screen}");
        assert!(screen.contains("> Installed <"), "{screen}");
        assert!(screen.contains("pending /reload"), "{screen}");
        assert!(h.app().toasts.iter().any(|t| t.text == "Installed demo"));
        // Esc runs the close check: the install changed the enabled set.
        h.key(KeyCode::Esc).await;
        let screen = h.screen();
        assert!(screen.contains("Reload plugins?"), "{screen}");
        assert!(screen.contains("Enter to reload, Esc for later"), "{screen}");
        h.key(KeyCode::Esc).await;
        assert!(h.transcript().contains("Plugin changes are pending. Run /reload when ready."));
        assert!(h.app().modal.is_none());
    });
}

#[test]
fn offload_compacts_older_messages_like_python() {
    on_main_stack(|| async {
        let mut h = Harness::new(
            "offload",
            vec![
                text("one"),
                text("two"),
                text("three"),
                text("four"),
                text("The user said four things."),
            ],
        );
        h.submit("/offload").await;
        let transcript = h.transcript();
        assert!(
            transcript.contains("Nothing to offload \u{2014} start a conversation first"),
            "{transcript}"
        );
        for prompt in ["a", "b", "c", "d"] {
            h.submit(prompt).await;
        }
        h.submit("/compact").await;
        let transcript = h.transcript();
        assert!(
            transcript.contains("Offloaded 2 older messages, but the summary was larger than"),
            "{transcript}"
        );
        assert!(transcript.contains("tokens (increase), 6 messages kept."), "{transcript}");
        assert!(!h.app().agent_running);
        let archive = h.root.join("home/.deepagents/conversation_history");
        let files: Vec<_> = std::fs::read_dir(&archive).unwrap().collect();
        assert_eq!(files.len(), 1, "{archive:?}");
        // Everything eligible is already behind the summary.
        h.submit("/offload").await;
        assert!(
            h.transcript()
                .contains("Nothing to offload \u{2014} the conversation is already compact."),
            "{}",
            h.transcript()
        );
        h.submit("/offload model a b").await;
        assert!(h.transcript().contains("Usage: /offload model [<spec>|clear]"));
        h.submit("/offload model").await;
        assert!(h.screen().contains("Choose the summarization model"), "{}", h.screen());
    });
}

#[test]
fn stale_install_header_follows_python() {
    use deepagents_cli::tui::app::{UpdateCheck, format_update_summary};
    on_main_stack(|| async {
        let mut h = Harness::new("stale-header", vec![]);
        assert!(!h.screen().contains("Deep Agents"));
        let check = |available: bool, days: Option<i64>| UpdateCheck {
            latest: "9.9.9".into(),
            available,
            auto_update: false,
            should_notify: false,
            summary: format_update_summary("9.9.9", "0.0.1", "", ""),
            installed: "0.0.1".into(),
            installed_days_old: days,
            release_age: String::new(),
            installed_age: String::new(),
            upgrade_cmd: String::new(),
        };
        h.runtime.app.on_background(Background::UpdateChecked {
            check: Some(Box::new(check(true, Some(8)))),
            periodic: true,
        });
        let screen = h.screen();
        let first = screen.lines().next().unwrap_or_default();
        assert!(
            first.contains(
                "Deep Agents \u{2014} Update available \u{2014} installed version is 8 days old (run /update)"
            ),
            "{screen}"
        );
        // An unknown age leaves the banner; no update hides it.
        h.runtime.app.on_background(Background::UpdateChecked {
            check: Some(Box::new(check(true, None))),
            periodic: true,
        });
        assert!(h.screen().lines().next().unwrap_or_default().contains("8 days old"));
        h.runtime.app.on_background(Background::UpdateChecked {
            check: Some(Box::new(check(false, None))),
            periodic: true,
        });
        assert!(!h.screen().contains("Deep Agents"), "{}", h.screen());
    });
}

// ----- prompt-cache warnings (Python's cold-cache subsystem) ----------------

/// The model the cache tests price and resolve policies for.
const CACHE_SPEC: &str = "anthropic:claude-sonnet-4-5";

/// A reply whose usage reports a 50k-token cache write.
fn cached(reply: &str) -> AiMessage {
    AiMessage {
        usage: Some(Usage {
            input_tokens: 60_000,
            output_tokens: 34,
            total_tokens: 60_034,
            input_token_details: langchain_core::messages::InputTokenDetails {
                cache_creation: Some(50_000),
                ..Default::default()
            },
            ..Usage::default()
        }),
        ..text(reply)
    }
}

#[test]
fn cold_cache_records_the_model_state_and_shows_footer_timing() {
    on_main_stack(|| async {
        let mut h = Harness::with_cache("cache-footer", vec![cached("warm reply")]);
        h.submit("hello").await;
        assert!(h.transcript().contains("warm reply"), "{}", h.transcript());
        // The recorder's channels, read back after the turn.
        let cold = &h.app().cold;
        assert_eq!(cold.last_cache_model_spec, CACHE_SPEC);
        assert_eq!(cold.last_cache_endpoint.as_deref(), Some("default"));
        assert!(cold.last_model_request_at.as_deref().is_some_and(|t| t.ends_with("+00:00")));
        let write = cold.last_cache_write.clone().unwrap();
        assert_eq!(write.model_spec, CACHE_SPEC);
        assert_eq!(cold.last_cache_use, Some(write));
        assert_eq!(cold.window_seconds, Some(300));
        assert!(!cold.reconciliation_pending);
        // The footer: `Cache <hit> • <read> / <write> • wrote HH:MM:SS / m:ss`.
        let screen = h.screen();
        assert!(screen.contains("Cache 0% hit"), "{screen}");
        assert!(screen.contains("0 read / 50K write"), "{screen}");
        assert!(screen.contains("wrote "), "{screen}");
        assert!(screen.contains(" / 4:5") || screen.contains(" / 5:00"), "{screen}");
        assert!(!screen.contains("Prompt cache expired"), "{screen}");
    });
}

#[test]
fn cold_cache_expiring_notification_and_expired_banner() {
    on_main_stack(|| async {
        let mut h = Harness::with_cache("cache-banner", vec![cached("warm reply")]);
        h.runtime.app.cold.settings.prompt_mode = "send".into();
        h.submit("hello").await;
        h.advance(244.0);
        // Not while a thread is being switched (Python's `_thread_switching`).
        h.runtime.app.set_thread_switching(true);
        assert!(h.due().await.is_empty());
        h.runtime.app.set_thread_switching(false);
        h.advance(1.0);
        let effects = h.due().await;
        assert!(
            effects.iter().any(|e| matches!(
                e,
                Effect::HookNotify { kind: deepagents_cli::hooks::models::NotificationKind::CacheExpiring, message, title }
                    if message == "Prompt-cache retention may end within 60 seconds."
                        && title == "Prompt cache expiring"
            )),
            "{effects:?}"
        );
        let screen = h.screen();
        assert!(screen.contains("Prompt cache expiring"), "{screen}");
        // Once per expiry.
        assert!(h.due().await.is_empty());
        h.advance(60.0);
        assert!(h.due().await.is_empty(), "the send mode does not prompt at expiry");
        let screen = h.screen();
        let banner = screen.lines().next().unwrap_or_default();
        assert!(banner.contains("Prompt cache expired at "), "{screen}");
        assert!(banner.contains("(just now)") || banner.contains("minute ago"), "{screen}");
        assert!(screen.contains("expired"), "{screen}");
    });
}

#[test]
fn cold_cache_send_gate_modal_cancels_and_sends() {
    on_main_stack(|| async {
        let mut h =
            Harness::with_cache("cache-gate", vec![text("first"), text("second"), text("third")]);
        h.submit("hello").await;
        h.advance(400.0);
        h.submit("again").await;
        let screen = h.screen();
        assert!(screen.contains("Continuing may cost more"), "{screen}");
        assert!(
            screen.contains("After 6m of inactivity, this conversation's cache has likely"),
            "{screen}"
        );
        assert!(screen.contains("Rereading this conversation could cost up to <$0.01"), "{screen}");
        assert!(screen.contains("Send anyway"), "{screen}");
        assert!(screen.contains("Don't send (keep draft)"), "{screen}");
        assert!(screen.contains("Enter select"), "{screen}");
        // Up wraps to "Don't send": the draft comes back.
        h.key(KeyCode::Up).await;
        h.key(KeyCode::Enter).await;
        assert!(h.app().modal.is_none());
        assert_eq!(h.app().editor.text(), "again");
        assert!(!h.transcript().contains("second"));
        // Sent with the session mute: later sends do not warn.
        h.key(KeyCode::Enter).await;
        h.settle().await;
        assert!(h.screen().contains("Continuing may cost more"));
        h.key(KeyCode::Down).await;
        h.key(KeyCode::Enter).await;
        h.settle().await;
        assert!(h.transcript().contains("second"), "{}", h.transcript());
        h.advance(400.0);
        h.submit("third time").await;
        assert!(h.app().modal.is_none());
        assert!(h.transcript().contains("third"), "{}", h.transcript());
    });
}

#[test]
fn cold_cache_identity_change_warns_and_esc_keeps_the_draft() {
    on_main_stack(|| async {
        let mut h = Harness::with_cache("cache-identity", vec![text("first")]);
        h.submit("hello").await;
        // A different model recorded the cache: the prefix cannot be reused.
        h.runtime.app.cold.last_cache_model_spec = "anthropic:claude-opus-4-1".into();
        h.submit("again").await;
        let screen = h.screen();
        assert!(
            screen.contains("Your model settings changed, so the conversation needs to be"),
            "{screen}"
        );
        h.key(KeyCode::Esc).await;
        assert!(h.app().modal.is_none());
        assert_eq!(h.app().editor.text(), "again");
        // Python's `[warnings].cold_cache_min_delta_usd = 0` disables it.
        h.runtime.app.config.cold_cache_threshold_usd = 0.0;
        h.key(KeyCode::Enter).await;
        h.settle().await;
        assert!(h.app().modal.is_none());
    });
}

#[test]
fn cold_cache_expiry_prompt_stays_then_hands_off() {
    on_main_stack(|| async {
        let mut h = Harness::with_cache(
            "cache-handoff",
            vec![cached("warm reply"), text("A short summary of the work.")],
        );
        // A sessions database: threads are reserved (Python's thread leases).
        let db = h.root.join("sessions.db");
        h.runtime.host.sessions_db = Some(db.clone());
        h.submit("hello").await;
        h.advance(301.0);
        let effects = h.due().await;
        assert!(
            effects.iter().any(|e| matches!(
                e,
                Effect::HookNotify { kind: deepagents_cli::hooks::models::NotificationKind::ColdCacheWarning, title, .. }
                    if title == "Warning: cache may be cold"
            )),
            "{effects:?}"
        );
        let screen = h.screen();
        assert!(screen.contains("Continuing may cost more"), "{screen}");
        assert!(screen.contains("Start new thread with summary"), "{screen}");
        assert!(screen.contains("Stay in current thread"), "{screen}");
        assert!(screen.contains("Esc stay"), "{screen}");
        assert!(screen.contains("Manage this warning in /notifications"), "{screen}");
        assert!(screen.contains("Creating the summary also costs money"), "{screen}");
        // Staying declines this window: no prompt again for it.
        h.key(KeyCode::Esc).await;
        assert!(h.app().modal.is_none());
        assert!(h.app().cold.expiry_bypassed.is_some());
        assert!(h.due().await.is_empty());
        // Buffered `!` context goes to the expired thread before the handoff.
        h.submit("!echo shell-context").await;
        h.settle().await;
        // A send after the expiry offers the handoff once more, with Send.
        h.runtime.app.cold.expiry_seen.clear();
        h.submit("next step").await;
        let screen = h.screen();
        assert!(screen.contains("Send in current thread"), "{screen}");
        assert!(screen.contains("Cancel (keep draft)"), "{screen}");
        let old = h.app().thread_id.clone();
        h.key(KeyCode::Enter).await;
        assert_eq!(h.app().editor.text(), "next step", "the draft is kept");
        h.settle().await;
        assert_ne!(h.app().thread_id, old, "{}", h.transcript());
        let transcript = h.transcript();
        assert!(transcript.contains("Continue from this conversation summary."), "{transcript}");
        assert!(transcript.contains("A short summary of the work."), "{transcript}");
        assert!(transcript.contains(&format!("Previous thread ID: {old}")), "{transcript}");
        // The child was reserved while it was seeded, and stays reserved as
        // the thread the app is on (Python's `_reserve_thread(child_id)`).
        let child = h.app().thread_id.clone();
        h.runtime.sync_thread_leases();
        assert!(deepagents_cli::thread_ownership::held_lease(&child, &db).is_some());
        let config = (h.runtime.host.config_for)(&old).unwrap();
        let messages =
            h.runtime.host.agent.graph().get_state(&config).await.unwrap().unwrap().state.messages;
        assert!(
            messages.iter().any(|m| matches!(m, Message::Human { .. })
                && m.text().contains("<user_shell_command>")
                && m.text().contains("shell-context")),
            "{messages:?}"
        );
    });
}

#[test]
fn cold_cache_idle_compaction_before_expiry() {
    on_main_stack(|| async {
        let mut h = Harness::with_cache("cache-idle", vec![cached("warm reply")]);
        h.runtime.app.cold.settings.prompt_mode = "off".into();
        h.runtime.app.cold.settings.idle_compaction_tokens = 1000;
        h.submit("hello").await;
        // Not yet within the lead (min(300 * 0.2, 120) = 60 s).
        h.advance(200.0);
        assert!(!h.runtime.app.due_effects().iter().any(|e| matches!(e, Effect::Offload { .. })),);
        h.advance(45.0);
        let effects = h.due().await;
        assert!(
            effects.iter().any(|e| matches!(e, Effect::Offload { automatic: true, .. })),
            "{effects:?}"
        );
        assert!(
            h.app().toasts.iter().any(|t| t.text == "Compacting idle context before cache expiry."),
            "{:?}",
            h.app().toasts
        );
        // Once per expiry.
        assert!(!h.due().await.iter().any(|e| matches!(e, Effect::Offload { .. })));
    });
}

#[test]
fn cold_cache_retried_attempts_are_numbered_and_recorded() {
    on_main_stack(|| async {
        let mut h = Harness::with_cache(
            "cache-retry",
            vec![text(TRANSIENT), text(&format!("{PARTIAL}half an ans")), cached("warm reply")],
        );
        h.submit("hello").await;
        let transcript = h.transcript();
        assert!(transcript.contains("warm reply"), "{transcript}");
        // The second attempt streamed before failing: its partial reply is
        // kept, and the seam is marked with the counts of the retry.
        assert!(transcript.contains("half an ans"), "{transcript}");
        assert!(
            transcript.contains(
                "Connection dropped; the partial response above is incomplete. Retrying 2/5."
            ),
            "{transcript}"
        );
        assert!(!transcript.contains("Retrying 1/5."), "{transcript}");
        // Three attempts of one model call: the third settled the cache.
        let (_, attempt) = h.app().cache_attempt().unwrap().clone();
        assert_eq!(attempt, 2);
        assert!(h.app().spinner_status.is_none());
        let cold = &h.app().cold;
        assert_eq!(cold.last_cache_write.as_ref().map(|w| w.model_spec.as_str()), Some(CACHE_SPEC));
        // The checkpoint records the last attempt's start.
        let config = (h.runtime.host.config_for)("thread-1").unwrap();
        let state = h.runtime.host.agent.graph().get_state(&config).await.unwrap().unwrap();
        let requested = state.state.data.get("_last_model_request_at").cloned().unwrap();
        let written = state.state.data.get("_last_cache_write").cloned().unwrap();
        assert_eq!(written["requested_at"], requested);
    });
}

#[test]
fn cold_cache_streamed_usage_reconciles_before_the_attempt_completes() {
    on_main_stack(|| async {
        let mut h = Harness::with_cache("cache-early", vec![]);
        let activity = json!({
            "requested_at": "2026-01-01T00:00:00+00:00",
            "model_spec": CACHE_SPEC,
            "endpoint": "default",
            "params": null,
        });
        h.runtime.app.agent_running = true;
        let start = json!({"type": "model_attempt", "phase": "start", "call_id": "abc",
            "attempt": 0, "cache_activity": activity});
        h.runtime.app.on_background(Background::Custom(start));
        assert!(h.app().cold.reconciliation_pending);
        let usage = |attempt: i64| {
            let chunk = AiMessageChunk {
                usage: Some(Usage {
                    input_tokens: 10,
                    input_token_details: langchain_core::messages::InputTokenDetails {
                        cache_read: Some(8),
                        ..Default::default()
                    },
                    ..Usage::default()
                }),
                ..AiMessageChunk::default()
            };
            let mut metadata = serde_json::Map::new();
            metadata.insert("dcode_cache_attempt".into(), json!(["abc", attempt]));
            Background::Usage {
                message: deepagents_cli::session_stats::UsageMessage::from_chunk(&chunk),
                metadata,
                main: true,
            }
        };
        // Another attempt's usage does not settle this one.
        h.runtime.app.on_background(usage(1));
        assert!(h.app().cold.reconciliation_pending);
        h.runtime.app.on_background(usage(0));
        assert!(!h.app().cold.reconciliation_pending);
        assert_eq!(
            h.app().cold.last_cache_use.as_ref().map(|u| u.requested_at.as_str()),
            Some("2026-01-01T00:00:00+00:00")
        );
        assert!(h.app().cold.last_cache_write.is_none());
    });
}

#[test]
fn cold_cache_expiry_prompt_waits_while_the_user_types() {
    on_main_stack(|| async {
        let mut h = Harness::with_cache("cache-typing", vec![cached("warm reply")]);
        h.submit("hello").await;
        h.advance(300.5);
        h.key(KeyCode::Char('x')).await;
        // Typed within 2 s: the idle check waits.
        h.advance(1.0);
        assert!(h.due().await.is_empty());
        assert!(h.app().modal.is_none());
        // Ctrl keys are not typing; the 2 s pass and the next 1 s check
        // offers the handoff.
        h.key_with(KeyCode::Char('a'), KeyModifiers::CONTROL).await;
        h.advance(1.5);
        h.due().await;
        assert!(h.screen().contains("Start new thread with summary"), "{}", h.screen());
    });
}

#[test]
fn cold_cache_settings_are_read_live_by_each_check() {
    on_main_stack(|| async {
        static OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let mut h = Harness::with_cache("cache-live", vec![cached("warm reply")]);
        h.runtime.host.cold_cache_settings =
            Some(Box::leak(Box::new(|| deepagents_cli::tui::app::CacheSettings {
                prompt_mode: if OFF.load(std::sync::atomic::Ordering::SeqCst) {
                    "off".into()
                } else {
                    "expiry".into()
                },
                ..Default::default()
            })));
        h.submit("hello").await;
        OFF.store(true, std::sync::atomic::Ordering::SeqCst);
        h.advance(301.0);
        assert!(h.due().await.is_empty());
        assert!(h.app().modal.is_none());
        assert_eq!(h.app().cold.settings.prompt_mode, "off");
    });
}
