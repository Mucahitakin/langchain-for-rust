//! The interactive session. Python's is a Textual full-screen application;
//! this port reads lines instead, with the same slash commands where they
//! need no Textual screen, and asks for approvals as text.

use std::collections::BTreeMap;

use langchain::Message;
use langchain::agents::Agent;
use langgraph::{Answers, Input, RunConfig};
use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncBufReadExt};

use crate::glyphs::Glyphs;
use crate::stream::{Io, StreamState, run_turn};

/// The slash commands of the port, with Python's descriptions.
pub const SLASH_COMMANDS: [(&str, &str); 8] = [
    ("/clear", "Start a fresh thread"),
    ("/help", "Show help and available commands"),
    ("/manual", "Switch to Manual approval mode"),
    ("/quit", "Exit app"),
    ("/threads", "Browse and resume past threads"),
    ("/tokens", "Show token usage"),
    ("/version", "Show version information"),
    ("/yolo", "Switch to YOLO approval mode (no review)"),
];

/// What the session needs from the command line.
pub struct Session<'a> {
    /// The agent.
    pub agent: &'a Agent,
    /// Makes the run settings of a thread.
    pub config_for: &'a (dyn Fn(&str) -> Result<RunConfig, String> + Send + Sync),
    /// Makes a new thread identifier.
    pub new_thread: &'a (dyn Fn() -> String + Send + Sync),
    /// The current thread.
    pub thread_id: String,
    /// Approve every call without asking.
    pub yolo: bool,
    /// The version for `/version`.
    pub version: String,
    /// Glyphs.
    pub glyphs: Glyphs,
    /// Text to send first, `-m`.
    pub initial_prompt: Option<String>,
    /// `--skill`: the skill invoked with the first message.
    pub initial_skill: Option<String>,
    /// The session's hooks, Python's `HooksManager`.
    pub hooks: Option<crate::hooks::session::HooksManager>,
}

async fn read_line<R: AsyncBufRead + Unpin>(input: &mut R) -> Option<String> {
    let mut line = String::new();
    match input.read_line(&mut line).await {
        Ok(0) | Err(_) => None,
        Ok(_) => Some(line.trim_end_matches(['\n', '\r']).to_owned()),
    }
}

/// Runs the session until `/quit` or the end of input. Returns the exit
/// code.
pub async fn run_session<R: AsyncBufRead + Unpin>(
    session: &mut Session<'_>,
    input: &mut R,
    io: &mut Io,
) -> i32 {
    let glyphs = session.glyphs;
    let (mut input_tokens, mut output_tokens) = (0_u64, 0_u64);
    io.status(&format!("Thread: {}", session.thread_id));
    let mut skill = session
        .initial_skill
        .take()
        .as_deref()
        .and_then(crate::skills::invocation::normalize_skill_name);
    let mut pending = session.initial_prompt.take().filter(|p| !p.trim().is_empty());
    if skill.is_some() && pending.is_none() {
        // The skill runs at start, with no request text.
        pending = Some(String::new());
    }
    loop {
        let line = match pending.take() {
            Some(line) => line,
            None => {
                io.text(&format!("{} ", glyphs.cursor));
                match read_line(input).await {
                    Some(line) => line,
                    None => break,
                }
            }
        };
        let text = line.trim();
        let invoked = skill.take();
        if text.is_empty() && invoked.is_none() {
            continue;
        }
        if invoked.is_none() && text.starts_with('/') {
            let command = text.split_whitespace().next().unwrap_or_default().to_lowercase();
            match command.as_str() {
                "/quit" | "/q" | "/exit" => break,
                "/help" => {
                    io.status("Commands:");
                    for (name, description) in SLASH_COMMANDS {
                        io.status(&format!("  {name:<12}{description}"));
                    }
                }
                "/clear" => {
                    session.thread_id = (session.new_thread)();
                    (input_tokens, output_tokens) = (0, 0);
                    io.status(&format!("Thread: {}", session.thread_id));
                }
                "/tokens" => {
                    io.status(&format!(
                        "Input tokens: {input_tokens}  Output tokens: {output_tokens}"
                    ));
                }
                "/version" | "/about" => io.status(&format!("deepagents-code {}", session.version)),
                "/yolo" => {
                    session.yolo = true;
                    io.status("Approval mode: YOLO");
                }
                "/manual" => {
                    session.yolo = false;
                    io.status("Approval mode: Manual");
                }
                "/threads" | "/resume" => {
                    let id = text.split_whitespace().nth(1);
                    match id {
                        Some(id) => {
                            session.thread_id = id.to_owned();
                            io.status(&format!("Thread: {}", session.thread_id));
                        }
                        None => {
                            io.status("Usage: /threads <ID>  (list them with `dcode threads list`)")
                        }
                    }
                }
                other => io.status(&format!("Unknown command: {other}")),
            }
            continue;
        }
        let config = match (session.config_for)(&session.thread_id) {
            Ok(config) => config,
            Err(error) => {
                io.status(&format!("Error: {error}"));
                continue;
            }
        };
        let mut state = StreamState::new(true, true);
        // Python's `on_user_prompt`: a stop ends the turn; context goes in
        // before the prompt, which a hook may suppress.
        let mut prefix = Vec::new();
        let mut keep_prompt = true;
        if let Some(hooks) = &session.hooks {
            if let Ok(mut identity) = hooks.identity().lock() {
                identity.thread_id.clone_from(&session.thread_id);
            }
            let pending = hooks.take_pending_context(None);
            if !pending.is_empty() {
                prefix.push(Message::system(pending.join("\n\n")));
            }
            if hooks.has_handlers(crate::hooks::models::HookEvent::UserPromptSubmit) {
                let outcome = hooks.on_user_prompt(text).await;
                if !outcome.ok {
                    io.status(&format!(
                        "Operation stopped by hook: {}",
                        outcome
                            .stop_reason
                            .as_deref()
                            .unwrap_or("User prompt submission stopped by hook")
                    ));
                    continue;
                }
                if !outcome.context.is_empty() {
                    prefix.push(Message::system(outcome.context.join("\n\n")));
                }
                keep_prompt = !outcome.suppress_original_prompt;
            }
        }
        let mut turn_input = match invoked {
            Some(name) => {
                let envelope =
                    crate::skills::invocation::build_skill_invocation_envelope(&name, text);
                let mut human = Message::human(envelope.prompt);
                if let Message::Human { additional_kwargs, .. } = &mut human {
                    *additional_kwargs = envelope.additional_kwargs;
                }
                langgraph::Input::New(Agent::new_run(vec![human]).with_data(
                    deepagents::middleware::PINNED_SKILLS_KEY,
                    serde_json::json!([envelope.skill_name]),
                ))
            }
            None => Agent::input(vec![Message::human(text.to_owned())]),
        };
        if let langgraph::Input::New(update) = &mut turn_input {
            if !keep_prompt {
                update.messages.clear();
                update.data.remove(deepagents::middleware::PINNED_SKILLS_KEY);
            }
            if !prefix.is_empty() {
                prefix.append(&mut update.messages);
                update.messages = prefix;
            }
        }
        loop {
            let interrupts = match Box::pin(run_turn(
                session.agent,
                turn_input,
                &config,
                &mut state,
                io,
                &glyphs,
            ))
            .await
            {
                Ok(interrupts) => interrupts,
                Err(error) => {
                    io.status(&format!("\nError: {error}"));
                    break;
                }
            };
            if interrupts.is_empty() {
                break;
            }
            if state.text_line_open {
                io.text("\n");
                state.text_line_open = false;
            }
            let mut answers = BTreeMap::new();
            for interrupt in &interrupts {
                // Python's `_request_skill_trust` (`SkillTrustScreen`).
                if let Some(request) =
                    crate::skills::trust::parse_skill_trust_request(&interrupt.value)
                {
                    io.status(&format!(
                        "{} Skill '{}' is in {}, which is not trusted.",
                        session.glyphs.warning, request.skill, request.directory
                    ));
                    io.text("Trust this directory? [y/N]: ");
                    let approved = read_line(input)
                        .await
                        .is_some_and(|a| matches!(a.trim().to_lowercase().as_str(), "y" | "yes"));
                    answers.insert(interrupt.id.clone(), json!({ "approved": approved }));
                    continue;
                }
                let actions = interrupt
                    .value
                    .get("action_requests")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let mut decisions = Vec::new();
                for action in &actions {
                    decisions.push(ask_approval(session, action, input, io).await);
                }
                answers.insert(interrupt.id.clone(), json!({ "decisions": decisions }));
            }
            turn_input = Input::Resume(Answers::ById(answers));
        }
        if state.text_line_open {
            io.text("\n");
        }
        input_tokens += state.input_tokens;
        output_tokens += state.output_tokens;
    }
    0
}

async fn ask_approval<R: AsyncBufRead + Unpin>(
    session: &mut Session<'_>,
    action: &Value,
    input: &mut R,
    io: &mut Io,
) -> Value {
    if session.yolo {
        return json!({"type": "approve"});
    }
    let name = action.get("name").and_then(Value::as_str).unwrap_or_default();
    let args = action.get("args").cloned().unwrap_or(Value::Null);
    io.status(&format!("{} {name} requires approval", session.glyphs.warning));
    if let Some(description) = action.get("description").and_then(Value::as_str) {
        io.status(description);
    }
    io.status(&serde_json::to_string_pretty(&args).unwrap_or_default());
    loop {
        io.text("Approve? [y]es / [n]o / [a]lways (YOLO): ");
        let Some(answer) = read_line(input).await else { return json!({"type": "reject"}) };
        match answer.trim().to_lowercase().as_str() {
            "y" | "yes" => return json!({"type": "approve"}),
            "a" | "always" => {
                session.yolo = true;
                return json!({"type": "approve"});
            }
            "n" | "no" => {
                io.text("Reason (optional): ");
                let reason = read_line(input).await.unwrap_or_default();
                return if reason.trim().is_empty() {
                    json!({"type": "reject"})
                } else {
                    json!({"type": "reject", "message": reason.trim()})
                };
            }
            _ => {}
        }
    }
}
