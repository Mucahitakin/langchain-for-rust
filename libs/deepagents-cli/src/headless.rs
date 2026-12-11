//! `dcode -n`, Python's `run_non_interactive` and `_run_agent_loop`.

use std::collections::BTreeMap;

use langchain::Message;
use langchain::agents::Agent;
use langgraph::{Answers, Input, Interrupt, RunConfig};
use serde_json::{Value, json};

use crate::glyphs::Glyphs;
use crate::paths::DEFAULT_AGENT_NAME;
use crate::shell::{ShellAllowList, is_shell_command_allowed};
use crate::stream::{Io, StreamState, run_turn};

/// The turn limit without `--max-turns`, Python's `_MAX_HITL_ITERATIONS`.
pub const MAX_HITL_ITERATIONS: u64 = 50;

/// Settings of a headless run.
#[derive(Debug, Clone, Default)]
pub struct HeadlessOptions {
    /// The task.
    pub message: String,
    /// The thread.
    pub thread_id: String,
    /// The agent.
    pub assistant_id: String,
    /// The model name for the header.
    pub model_name: Option<String>,
    /// The application version for the header.
    pub version: String,
    /// `--no-stream` not given.
    pub stream: bool,
    /// `--show-reasoning`.
    pub show_reasoning: bool,
    /// `--max-turns`.
    pub max_turns: Option<u64>,
    /// The shell allow-list, for approval requests.
    pub shell_allow_list: Option<ShellAllowList>,
    /// `--rubric`, resolved: the acceptance criteria of the run.
    pub rubric: Option<String>,
    /// The thread is resumed (`-r ID`): the input clears the rubric.
    pub resumed: bool,
    /// `--rubric-max-iterations` was given.
    pub show_rubric_iterations: bool,
    /// `--skill`, the skill invoked with the message.
    pub skill: Option<String>,
    /// The session's hooks, Python's `HooksManager` (`None`: no hooks).
    pub hooks: Option<crate::hooks::session::HooksManager>,
    /// Hook notices waiting to be shown (the manager's notice sink).
    pub hook_notices: HookNotices,
    /// `--startup-cmd`, run before the agent.
    pub startup_cmd: Option<String>,
    /// The environment the startup command runs with.
    pub env: Vec<(String, String)>,
}

/// Hook notices collected by the hooks' notice sink, shown by the run.
pub type HookNotices = std::sync::Arc<std::sync::Mutex<Vec<String>>>;

/// A notice sink for [`crate::hooks::session::HooksManager`] that collects
/// into `notices`.
pub fn hook_notice_sink(notices: &HookNotices) -> crate::hooks::engine::NoticeSink {
    let notices = std::sync::Arc::clone(notices);
    std::sync::Arc::new(move |message: &str, _severity| {
        if let Ok(mut list) = notices.lock() {
            list.push(message.to_owned());
        }
    })
}

/// Python's `present_hook_notice`: shows the collected notices.
fn flush_hook_notices(notices: &HookNotices, io: &mut Io) {
    let taken = notices.lock().map(|mut l| std::mem::take(&mut *l)).unwrap_or_default();
    for message in taken {
        io.status(&message);
    }
}

/// Python's `ClientHookStopError` handling: shown, exit 0.
fn hook_stop(io: &mut Io, reason: &str) -> i32 {
    io.status(&format!("\nOperation stopped by hook: {reason}"));
    0
}

/// The header line, Python's `_build_non_interactive_header`.
pub fn header(options: &HeadlessOptions) -> String {
    let default = if options.assistant_id == DEFAULT_AGENT_NAME { " (default)" } else { "" };
    let mut parts = vec![
        format!("App: v{}", options.version),
        format!("Agent: {}{default}", options.assistant_id),
    ];
    if let Some(model) = options.model_name.as_ref().filter(|m| !m.is_empty()) {
        parts.push(format!("Model: {model}"));
    }
    parts.push(format!("Thread: {}", options.thread_id));
    if options.rubric.is_some() {
        return parts.join(" | ") + crate::rubric::HEADER_RUBRIC_SUFFIX;
    }
    parts.join(" | ")
}

/// The decision for one action request, Python's `_make_hitl_decision`.
pub fn make_hitl_decision(
    action: &Value,
    allow_list: Option<&ShellAllowList>,
    io: &mut Io,
    glyphs: &Glyphs,
) -> Value {
    let name = action.get("name").and_then(Value::as_str).unwrap_or_default();
    let command = action
        .get("args")
        .and_then(|a| a.get("command"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    if name == "execute" {
        let names = allow_list.map(ShellAllowList::names).unwrap_or_default();
        if names.is_empty() {
            io.status(&format!("\nShell command rejected (no allow-list configured): {command}"));
            return json!({
                "type": "reject",
                "message": "Shell commands are not permitted in non-interactive mode without a \
                            --shell-allow-list. Use --shell-allow-list to specify allowed commands."
            });
        }
        if is_shell_command_allowed(command, allow_list) {
            io.status(&format!("{} Auto-approved: {command}", glyphs.checkmark));
            return json!({"type": "approve"});
        }
        let allowed = names.join(", ");
        io.status(&format!("\nShell command rejected: {command}"));
        io.status(&format!("Allowed commands: {allowed}"));
        return json!({
            "type": "reject",
            "message": format!(
                "Command '{command}' is not in the allow-list. Allowed commands: {allowed}. Please use \
                 allowed commands or try another approach."
            )
        });
    }
    io.status(&format!("{} Auto-approved action: {name}", glyphs.checkmark));
    json!({"type": "approve"})
}

fn decisions(
    interrupts: &[Interrupt],
    allow_list: Option<&ShellAllowList>,
    io: &mut Io,
    glyphs: &Glyphs,
) -> BTreeMap<String, Value> {
    let mut answers = BTreeMap::new();
    for interrupt in interrupts {
        // Python's `_deny_skill_trust`: headless runs cannot ask.
        if interrupt.value.get("type").and_then(Value::as_str)
            == Some(crate::skills::trust::SKILL_TRUST_INTERRUPT_TYPE)
        {
            if let Some(request) = crate::skills::trust::parse_skill_trust_request(&interrupt.value)
            {
                io.status(&crate::skills::invocation::headless_trust_denied_message(&request));
            }
            answers.insert(interrupt.id.clone(), json!({"approved": false}));
            continue;
        }
        let Some(actions) = interrupt.value.get("action_requests").and_then(Value::as_array) else {
            io.status(&format!(
                "Warning: Received malformed tool approval request (interrupt {}). Rejecting.",
                interrupt.id
            ));
            answers.insert(
                interrupt.id.clone(),
                json!({"decisions": [{"type": "reject", "message": "Malformed interrupt"}]}),
            );
            continue;
        };
        let resolved: Vec<Value> =
            actions.iter().map(|a| make_hitl_decision(a, allow_list, io, glyphs)).collect();
        answers.insert(interrupt.id.clone(), json!({ "decisions": resolved }));
    }
    answers
}

/// Runs the task until it is done and returns the exit code, Python's
/// `run_non_interactive` after the agent exists.
pub async fn run_non_interactive(
    agent: &Agent,
    options: &HeadlessOptions,
    config: &RunConfig,
    io: &mut Io,
    glyphs: &Glyphs,
) -> i32 {
    if io.quiet {
        io.status(&format!("Thread: {}", options.thread_id));
    }
    if let Some(command) = options.startup_cmd.as_deref().map(str::trim).filter(|c| !c.is_empty()) {
        let quiet = io.quiet;
        run_startup_command(command, &options.env, io.console(), quiet).await;
    }
    // Python's `build_skill_invocation_envelope`: the agent resolves,
    // trust-checks, and reads the skill.
    let mut human = Message::human(options.message.clone());
    let mut pinned: Option<String> = None;
    if let Some(name) =
        options.skill.as_deref().and_then(crate::skills::invocation::normalize_skill_name)
    {
        let envelope =
            crate::skills::invocation::build_skill_invocation_envelope(&name, &options.message);
        human = Message::human(envelope.prompt);
        if let Message::Human { additional_kwargs, .. } = &mut human {
            *additional_kwargs = envelope.additional_kwargs;
        }
        pinned = Some(envelope.skill_name);
    }
    if !io.quiet {
        io.status("Running task non-interactively...");
        io.status(&header(options));
    }
    use crate::hooks::models::{HookEvent, NotificationKind, SessionEndCause, SessionStartCause};
    let hooks = options.hooks.clone().unwrap_or_else(crate::hooks::session::HooksManager::inert);
    let notices = &options.hook_notices;
    let cause =
        if options.resumed { SessionStartCause::Resume } else { SessionStartCause::Startup };
    let start = hooks.on_session_start(cause, options.model_name.as_deref()).await;
    flush_hook_notices(notices, io);
    if !start.ok {
        hooks.on_session_end(SessionEndCause::Other, None).await;
        flush_hook_notices(notices, io);
        return hook_stop(
            io,
            start.stop_reason.as_deref().unwrap_or("Session start stopped by hook"),
        );
    }
    let mut messages = Vec::new();
    let session_context = hooks.take_pending_context(None);
    if !session_context.is_empty() {
        messages.push(Message::system(session_context.join("\n\n")));
    }
    let mut keep_prompt = true;
    if hooks.has_handlers(HookEvent::UserPromptSubmit) {
        let outcome = hooks.on_user_prompt(&options.message).await;
        flush_hook_notices(notices, io);
        if !outcome.ok {
            hooks.on_session_end(SessionEndCause::Other, None).await;
            flush_hook_notices(notices, io);
            return hook_stop(
                io,
                outcome.stop_reason.as_deref().unwrap_or("User prompt submission stopped by hook"),
            );
        }
        if !outcome.context.is_empty() {
            messages.push(Message::system(outcome.context.join("\n\n")));
        }
        keep_prompt = !outcome.suppress_original_prompt;
    }
    if keep_prompt {
        messages.push(human);
    } else {
        // Skip the pin when a hook suppressed the prompt that requested it.
        pinned = None;
    }
    let mut state = StreamState::new(options.stream, options.show_reasoning);
    state.show_rubric_iterations = options.show_rubric_iterations;
    let limit = options.max_turns.unwrap_or(MAX_HITL_ITERATIONS);
    let mut first = Agent::new_run(messages);
    if let Some(name) = pinned {
        first = first.with_data(deepagents::middleware::PINNED_SKILLS_KEY, json!([name]));
    }
    if let Some(rubric) = crate::rubric::rubric_input(options.rubric.as_deref(), options.resumed) {
        first = first.with_data("rubric", rubric);
    }
    let mut input = langgraph::Input::New(first);
    let mut turns = 1;
    loop {
        let interrupts =
            match Box::pin(run_turn(agent, input, config, &mut state, io, glyphs)).await {
                Ok(interrupts) => interrupts,
                Err(error) => {
                    flush_hook_notices(notices, io);
                    hooks.on_session_end(SessionEndCause::Other, None).await;
                    flush_hook_notices(notices, io);
                    state.flush_pending(io);
                    io.status(&format!("\nError: {error}"));
                    return 1;
                }
            };
        flush_hook_notices(notices, io);
        if interrupts.is_empty() {
            break;
        }
        if turns >= limit {
            let source = match options.max_turns {
                Some(max) => format!("--max-turns {max}"),
                None => format!("the internal safety default of {MAX_HITL_ITERATIONS}"),
            };
            io.status(&format!(
                "\nExceeded {limit} agentic turns ({source}). The agent may be stuck retrying rejected \
                 commands. Increase --max-turns or break the task into smaller steps."
            ));
            io.status(
                "Hint: The agent may be repeatedly attempting commands that are not in the allow-list. \
                 Consider expanding the --shell-allow-list or adjusting the task.",
            );
            hooks.on_session_end(SessionEndCause::Other, None).await;
            flush_hook_notices(notices, io);
            return 124;
        }
        turns += 1;
        input = Input::Resume(Answers::ById(decisions(
            &interrupts,
            options.shell_allow_list.as_ref(),
            io,
            glyphs,
        )));
    }
    state.flush_pending(io);
    if !state.full_response.is_empty() {
        if !state.stream {
            io.text(&state.full_response.concat());
        }
        if !state.stream || state.text_line_open {
            io.text("\n");
        }
    }
    if !io.quiet {
        io.status("");
        io.status(&format!("{} Task completed", glyphs.checkmark));
    }
    let stop = hooks.notify(NotificationKind::AgentCompleted, "Agent completed", None).await.err();
    hooks.on_session_end(SessionEndCause::PromptInputExit, None).await;
    flush_hook_notices(notices, io);
    match stop {
        Some(stop) => hook_stop(io, &stop.0),
        None => 0,
    }
}

/// The shell of `asyncio.create_subprocess_shell`: `cmd.exe /c` (`COMSPEC`)
/// on Windows, `/bin/sh -c` elsewhere.
fn shell_command(command: &str, env: &[(String, String)]) -> tokio::process::Command {
    #[cfg(windows)]
    let mut process = {
        let comspec = env
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("COMSPEC"))
            .map_or_else(|| "cmd.exe".to_owned(), |(_, v)| v.clone());
        let mut process = tokio::process::Command::new(comspec);
        process.raw_arg("/c").raw_arg(command);
        process
    };
    #[cfg(not(windows))]
    let mut process = {
        let mut process = tokio::process::Command::new("/bin/sh");
        process.arg("-c").arg(command);
        process
    };
    process.env_clear().envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())));
    process
}

/// Python's `_run_startup_command`: runs `--startup-cmd` (60 s limit) and
/// shows its output; failures are warnings, never fatal.
pub async fn run_startup_command(
    command: &str,
    env: &[(String, String)],
    console: &mut (dyn std::io::Write + Send),
    quiet: bool,
) {
    if !quiet {
        let _ = writeln!(console, "Running startup command: {command}");
    }
    let mut process = shell_command(command, env);
    process
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let child = match process.spawn() {
        Ok(child) => child,
        Err(error) => {
            let _ = writeln!(console, "Warning: startup command failed to launch: {error}");
            return;
        }
    };
    let output =
        match tokio::time::timeout(std::time::Duration::from_secs(60), child.wait_with_output())
            .await
        {
            Ok(Ok(output)) => output,
            Ok(Err(error)) => {
                let _ = writeln!(console, "Warning: startup command failed to launch: {error}");
                return;
            }
            Err(_) => {
                let _ = writeln!(console, "Warning: startup command timed out (60s limit)");
                return;
            }
        };
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = stdout.trim_end_matches('\n');
    let stderr = stderr.trim_end_matches('\n');
    if !stdout.is_empty() {
        let _ = writeln!(console, "{stdout}");
    }
    if !stderr.is_empty() {
        let _ = writeln!(console, "{stderr}");
    }
    // Python's `returncode`: the exit code, or minus the signal number.
    #[cfg(unix)]
    let code = output
        .status
        .code()
        .or_else(|| std::os::unix::process::ExitStatusExt::signal(&output.status).map(|s| -s));
    #[cfg(not(unix))]
    let code = output.status.code();
    if let Some(code) = code.filter(|c| *c != 0) {
        let _ = writeln!(
            console,
            "Warning: startup command exited with code {code} — continuing anyway"
        );
    }
    let _ = console.flush();
}
