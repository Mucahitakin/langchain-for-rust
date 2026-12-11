//! Streaming a turn of the agent to the terminal, Python's
//! `_stream_agent` with `_process_ai_message` and `_process_message_chunk`.

use std::collections::HashSet;
use std::io::Write;

use futures::StreamExt;
use langchain::Message;
use langchain::agents::{Agent, AgentUpdate};
use langchain::messages::{AiMessageChunk, ContentBlock, ContentDelta};
use langgraph::{EventKind, Input, Interrupt, RunConfig, StreamItem, StreamMessage, StreamMode};

use crate::glyphs::Glyphs;
use crate::model_retry::{
    RETRY_BOUNDARY_LINE, legacy_retry_index, model_attempt_from_event, model_retry_from_event,
    retry_status_from_event,
};

/// Where output goes: the answer to `stdout`, status to the console, which
/// is `stderr` with `--quiet`.
pub struct Io {
    /// Standard output.
    pub stdout: Box<dyn Write + Send>,
    /// Standard error.
    pub stderr: Box<dyn Write + Send>,
    /// Status goes to `stderr`.
    pub quiet: bool,
}

impl Io {
    /// The process's standard streams.
    pub fn std(quiet: bool) -> Self {
        Self { stdout: Box::new(std::io::stdout()), stderr: Box::new(std::io::stderr()), quiet }
    }

    /// Where status lines go.
    pub fn console(&mut self) -> &mut (dyn Write + Send) {
        if self.quiet { &mut *self.stderr } else { &mut *self.stdout }
    }

    /// Writes a status line, ignoring write errors as Rich does.
    pub fn status(&mut self, line: &str) {
        let console = self.console();
        let _ = writeln!(console, "{line}");
        let _ = console.flush();
    }

    /// Writes answer text without a newline, Python's `_write_text`.
    pub fn text(&mut self, text: &str) {
        let _ = self.stdout.write_all(text.as_bytes());
        let _ = self.stdout.flush();
    }
}

/// State of a streamed run, the parts of Python's `StreamState` the port
/// uses.
#[derive(Debug, Default)]
pub struct StreamState {
    /// Write text as it arrives (not `--no-stream`).
    pub stream: bool,
    /// Show reasoning on stderr.
    pub show_reasoning: bool,
    /// All text of the answer.
    pub full_response: Vec<String>,
    /// The last text written did not end a line.
    pub text_line_open: bool,
    /// Tool call lines held back with `--no-stream`.
    pub pending_tool_status_lines: Vec<String>,
    /// Tool calls shown, by identifier.
    pub displayed_tool_call_ids: HashSet<String>,
    /// Tool calls shown in the current message, by block index.
    displayed_indices: HashSet<u32>,
    /// Reasoning is being written.
    reasoning_open: bool,
    /// Input and output tokens.
    pub input_tokens: u64,
    /// Output tokens.
    pub output_tokens: u64,
    /// Rubric lines show the iteration, Python's `show_rubric_iterations`.
    pub show_rubric_iterations: bool,
    /// The main agent's open model attempt, `(call_id, attempt)`: Python's
    /// `active_attempts[()]`.
    active_attempt: Option<(String, i64)>,
    /// Where the open attempt's text starts in `full_response`, Python's
    /// `attempt_buffer_offsets`.
    attempt_offset: Option<usize>,
    /// Superseded attempts already reconciled, Python's `settled_attempts`.
    settled_attempts: HashSet<(String, i64)>,
    /// Tool calls of the streamed message still being built, Python's
    /// `tool_call_buffers` ids.
    buffered_tool_ids: Vec<String>,
}

impl StreamState {
    /// A state for a run.
    pub fn new(stream: bool, show_reasoning: bool) -> Self {
        Self { stream, show_reasoning, ..Self::default() }
    }

    fn end_reasoning(&mut self, io: &mut Io) {
        if self.reasoning_open {
            let _ = writeln!(io.stderr);
            self.reasoning_open = false;
        }
    }

    fn on_text(&mut self, io: &mut Io, text: &str) {
        if text.is_empty() {
            return;
        }
        self.end_reasoning(io);
        if self.stream {
            io.text(text);
            self.text_line_open = !text.ends_with('\n');
        }
        self.full_response.push(text.to_owned());
    }

    fn on_reasoning(&mut self, io: &mut Io, text: &str) {
        if self.show_reasoning && !text.is_empty() {
            let _ = io.stderr.write_all(text.as_bytes());
            let _ = io.stderr.flush();
            self.reasoning_open = true;
        }
    }

    fn on_tool_call(
        &mut self,
        io: &mut Io,
        glyphs: &Glyphs,
        index: Option<u32>,
        id: Option<&str>,
        name: Option<&str>,
    ) {
        self.end_reasoning(io);
        let Some(name) = name.filter(|n| !n.is_empty()) else { return };
        if id.is_some_and(|id| self.displayed_tool_call_ids.contains(id)) {
            return;
        }
        if let Some(index) = index
            && !self.displayed_indices.insert(index)
        {
            return;
        }
        if let Some(id) = id {
            self.displayed_tool_call_ids.insert(id.to_owned());
            if index.is_some() {
                self.buffered_tool_ids.push(id.to_owned());
            }
        }
        let line = format!("{} Calling tool: {name}", glyphs.tool);
        if self.stream {
            if !io.quiet {
                if self.text_line_open {
                    io.text("\n");
                    self.text_line_open = false;
                }
                io.status(&line);
            }
        } else if !io.quiet {
            self.pending_tool_status_lines.push(line);
        }
    }

    /// Renders a streamed chunk of the main agent.
    pub fn on_chunk(&mut self, io: &mut Io, glyphs: &Glyphs, chunk: &AiMessageChunk) {
        if let Some(usage) = &chunk.usage {
            self.input_tokens += usage.input_tokens;
            self.output_tokens += usage.output_tokens;
        }
        for delta in &chunk.deltas {
            match delta {
                ContentDelta::Text { text, .. } => self.on_text(io, text),
                ContentDelta::Reasoning { reasoning, .. } => self.on_reasoning(io, reasoning),
                ContentDelta::ToolCall { index, id, name, .. } => {
                    self.on_tool_call(io, glyphs, Some(*index), id.as_deref(), name.as_deref());
                }
                ContentDelta::Block { block, .. } => self.on_block(io, glyphs, block),
                _ => {}
            }
        }
    }

    fn on_block(&mut self, io: &mut Io, glyphs: &Glyphs, block: &ContentBlock) {
        match block {
            ContentBlock::Text { text, .. } => self.on_text(io, text),
            ContentBlock::Reasoning(reasoning) => self.on_reasoning(io, &reasoning.reasoning),
            ContentBlock::ToolCall(call) => {
                self.on_tool_call(io, glyphs, None, Some(&call.id), Some(&call.name))
            }
            _ => {}
        }
    }

    /// Renders a whole message of the main agent (a model that did not
    /// stream).
    pub fn on_message(&mut self, io: &mut Io, glyphs: &Glyphs, message: &Message) {
        if let Message::Ai(ai) = message {
            if let Some(usage) = &ai.usage {
                self.input_tokens += usage.input_tokens;
                self.output_tokens += usage.output_tokens;
            }
            for block in &ai.content {
                self.on_block(io, glyphs, block);
            }
        }
    }

    /// Python's `_process_attempt_lifecycle` for the main agent: a start
    /// opens the attempt's scope, a completion commits it.
    pub fn on_model_attempt(&mut self, io: &mut Io, data: &serde_json::Value) {
        let Some((phase, call_id, attempt)) = model_attempt_from_event(data) else { return };
        let scope = (call_id, attempt);
        if phase == "start" {
            if let Some(existing) = self.active_attempt.clone()
                && existing != scope
            {
                if existing.0 == scope.0 {
                    // The `model_retry` was lost: reconcile as it would.
                    tracing::warn!(
                        "Model attempt {}/{} superseded without a model_retry event; reconciling \
                         as a lost retry",
                        existing.0,
                        existing.1
                    );
                    self.reconcile_superseded_attempt(io, true, existing, true);
                } else {
                    tracing::warn!(
                        "Model attempt {}/{} did not receive a completion event; committing \
                         before model call {}",
                        existing.0,
                        existing.1,
                        scope.0
                    );
                    self.commit_attempt(io);
                }
            }
            if self.active_attempt.as_ref() != Some(&scope) {
                self.attempt_offset = Some(self.full_response.len());
            }
            self.active_attempt = Some(scope);
            return;
        }
        if self.active_attempt.as_ref() == Some(&scope) {
            self.commit_attempt(io);
        }
    }

    /// Python's `_commit_attempt_lifecycle` for the main agent.
    fn commit_attempt(&mut self, io: &mut Io) {
        self.active_attempt = None;
        self.attempt_offset = None;
        self.flush_pending(io);
    }

    /// Python's `_process_retry_lifecycle` (and its uncorrelated branch)
    /// for the main agent: the superseded attempt is reconciled, then the
    /// retry status is printed.
    pub fn on_model_retry(&mut self, io: &mut Io, data: &serde_json::Value) {
        match model_retry_from_event(data) {
            Some((call_id, failed, visible)) => {
                let identity = (call_id, failed);
                let scoped = match &self.active_attempt {
                    Some(scope) if *scope != identity => {
                        tracing::warn!(
                            "Uncorrelated model_retry for {}/{}; reconciling without a scope",
                            identity.0,
                            identity.1
                        );
                        false
                    }
                    Some(_) => true,
                    None => false,
                };
                self.reconcile_superseded_attempt(io, scoped, identity, visible);
            }
            None => {
                let identity = (String::new(), legacy_retry_index(data));
                self.reconcile_superseded_attempt(io, false, identity, false);
            }
        }
        io.status(&retry_status_from_event(data));
    }

    /// Python's `_reconcile_superseded_attempt` for the main agent.
    fn reconcile_superseded_attempt(
        &mut self,
        io: &mut Io,
        scoped: bool,
        identity: (String, i64),
        output_may_have_started: bool,
    ) {
        if !self.settled_attempts.insert(identity) {
            return;
        }
        let mut offset = None;
        if scoped {
            self.active_attempt = None;
            offset = self.attempt_offset.take();
        }
        // The failed attempt's tool calls never ran.
        for id in std::mem::take(&mut self.buffered_tool_ids) {
            self.displayed_tool_call_ids.remove(&id);
        }
        self.displayed_indices.clear();
        if !self.stream {
            self.pending_tool_status_lines.clear();
            if let Some(offset) = offset {
                self.full_response.truncate(offset);
            } else if output_may_have_started && !self.full_response.is_empty() {
                self.full_response.push(format!("\n{RETRY_BOUNDARY_LINE}\n"));
            }
            return;
        }
        if !output_may_have_started {
            return;
        }
        if !self.full_response.is_empty() {
            io.text("\n");
            self.text_line_open = false;
        }
        io.status(RETRY_BOUNDARY_LINE);
    }

    /// Prints held tool lines, Python's `_flush_pending_tool_status`.
    pub fn flush_pending(&mut self, io: &mut Io) {
        for line in std::mem::take(&mut self.pending_tool_status_lines) {
            io.status(&line);
        }
    }
}

/// Runs the agent until it ends or pauses and returns the interrupts it
/// paused with.
///
/// # Errors
///
/// The agent's error, as text.
pub async fn run_turn(
    agent: &Agent,
    input: Input<AgentUpdate>,
    config: &RunConfig,
    state: &mut StreamState,
    io: &mut Io,
    glyphs: &Glyphs,
) -> Result<Vec<Interrupt>, String> {
    let mut interrupts = Vec::new();
    let mut stream = agent.stream(
        input,
        config,
        &[StreamMode::Messages, StreamMode::Updates, StreamMode::Custom],
    );
    let mut last_message_id: Option<String> = None;
    let mut streamed_ids: HashSet<String> = HashSet::new();
    while let Some(item) = stream.next().await {
        let StreamItem::Event(event) = item.map_err(|e| e.to_string())? else { continue };
        let top_level = event.namespace.is_empty();
        match event.kind {
            EventKind::Interrupt(found) => interrupts.extend(found),
            // Python's `_process_rubric_event`, for custom events of any
            // namespace.
            EventKind::Custom(value)
                if top_level
                    && matches!(
                        value.get("type").and_then(serde_json::Value::as_str),
                        Some("model_attempt" | "model_retry")
                    ) =>
            {
                if value.get("type").and_then(serde_json::Value::as_str) == Some("model_retry") {
                    state.on_model_retry(io, &value);
                } else {
                    state.on_model_attempt(io, &value);
                }
            }
            EventKind::Custom(value) => {
                if let Some(text) =
                    crate::rubric::render_rubric_event(&value, state.show_rubric_iterations, glyphs)
                {
                    for line in text.split('\n') {
                        io.status(line);
                    }
                }
            }
            EventKind::Message { message, .. } if top_level => match message {
                StreamMessage::Chunk(chunk) => {
                    if chunk.id.is_some() && chunk.id != last_message_id {
                        last_message_id.clone_from(&chunk.id);
                        streamed_ids.extend(chunk.id.clone());
                        state.displayed_indices.clear();
                        state.buffered_tool_ids.clear();
                    }
                    state.on_chunk(io, glyphs, &chunk);
                }
                StreamMessage::Message(message) => {
                    if message.id().is_some_and(|id| streamed_ids.contains(id)) {
                        continue;
                    }
                    state.displayed_indices.clear();
                    state.on_message(io, glyphs, &message);
                }
                StreamMessage::Protocol(_) => {}
            },
            _ => {}
        }
    }
    Ok(interrupts)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::sync::{Arc, Mutex};

    use serde_json::json;

    use super::*;

    #[derive(Clone, Default)]
    struct Buffer(Arc<Mutex<Vec<u8>>>);

    impl Write for Buffer {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(data);
            Ok(data.len())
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

    fn io() -> (Io, Buffer) {
        let out = Buffer::default();
        (
            Io { stdout: Box::new(out.clone()), stderr: Box::new(Buffer::default()), quiet: false },
            out,
        )
    }

    fn start(attempt: i64) -> serde_json::Value {
        json!({"type": "model_attempt", "phase": "start", "call_id": "abc", "attempt": attempt})
    }

    fn retry(failed: i64, visible: bool) -> serde_json::Value {
        json!({"type": "model_retry", "attempt": failed + 1, "max_retries": 5,
            "message": format!("Retrying model request {}/5", failed + 1), "call_id": "abc",
            "failed_attempt": failed, "output_may_have_started": visible})
    }

    #[test]
    fn buffered_output_of_a_failed_attempt_is_dropped() {
        let (mut io, out) = io();
        let mut state = StreamState::new(false, false);
        state.full_response.push("earlier step".into());
        state.on_model_attempt(&mut io, &start(0));
        state.on_text(&mut io, "half an ans");
        state.on_model_retry(&mut io, &retry(0, true));
        assert_eq!(state.full_response, ["earlier step"]);
        assert_eq!(out.text(), "Retrying model request 1/5\n");
        // A redelivered event is a no-op.
        state.on_model_retry(&mut io, &retry(0, true));
        assert_eq!(out.text(), "Retrying model request 1/5\n".repeat(2));
        assert_eq!(state.full_response, ["earlier step"]);
    }

    #[test]
    fn streamed_output_of_a_failed_attempt_is_marked() {
        let (mut io, out) = io();
        let mut state = StreamState::new(true, false);
        state.on_model_attempt(&mut io, &start(0));
        state.on_text(&mut io, "half an ans");
        state.on_model_retry(&mut io, &retry(0, true));
        assert_eq!(
            out.text(),
            format!("half an ans\n{RETRY_BOUNDARY_LINE}\nRetrying model request 1/5\n")
        );
        // A retry before any output only reports the status.
        let (mut io, out) = super::tests::io();
        let mut state = StreamState::new(true, false);
        state.on_model_attempt(&mut io, &start(0));
        state.on_model_retry(&mut io, &retry(0, false));
        assert_eq!(out.text(), "Retrying model request 1/5\n");
    }
}
