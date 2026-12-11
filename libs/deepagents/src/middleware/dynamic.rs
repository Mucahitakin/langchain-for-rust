//! Subagents started by a script the model writes.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::{Arc, mpsc};

use async_trait::async_trait;
use futures::StreamExt;
use langchain::agents::middleware::{Middleware, ModelRequest, NextModel};
use langchain::agents::{
    Agent, AgentState, AgentTool, AgentUpdate, Counters, Finish, ToolOutput, ToolRuntime,
};
use langchain::tools::ToolDefinition;
use langchain::{AiMessage, Error, Message, Result, Usage};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value};
use tokio::sync::mpsc::unbounded_channel;

use super::subagents::file_changes;
use crate::backends::FILES;
use crate::js::{self, Call, Event, Limits, Reply};

const PROMPT: &str = "Use `eval` when work splits into many similar pieces, or when what to do \
    next depends on earlier answers. It runs JavaScript in which `await task(subagent_type, \
    description)` starts a subagent and returns its answer as a string. Start independent \
    subagents together with `Promise.all`. `return` the value you want back. There is no file \
    system, network, `Date`, or `Math.random`; files are shared with the subagents as with \
    `task`. A failed subagent makes `task` throw.";

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Script {
    /// JavaScript to run. Top-level `await` and `return` are allowed.
    code: String,
}

struct EvalTool {
    definition: ToolDefinition,
    agents: BTreeMap<String, Agent>,
    limits: Limits,
    max_parallel: usize,
}

/// Gives an agent the `eval` tool, which runs a script that starts subagents.
///
/// The script runs in the Boa JavaScript engine without access to files,
/// network, clock, or randomness. Subagents run inside the main agent, as with
/// [`SubAgents`](super::SubAgents): the checkpointer saves them, and questions
/// they ask pause the run. Afterwards the script runs again from the start, and
/// subagents that had finished return their saved answers, so a script must
/// ask for the same subagents in the same order every time.
#[derive(Clone)]
pub struct DynamicSubAgents(Arc<EvalTool>);

impl DynamicSubAgents {
    /// Creates the middleware from name, description, and agent.
    pub fn new(agents: impl IntoIterator<Item = (String, String, Agent)>) -> Result<Self> {
        let mut text = String::from(
            "Runs JavaScript that can start subagents with `await task(subagent_type, \
             description)`. Subagents:",
        );
        let mut all = BTreeMap::new();
        for (name, description, agent) in agents {
            let _ = write!(text, "\n- {name}: {description}");
            if all.insert(name.clone(), agent).is_some() {
                return Err(Error::Config(format!("two subagents are named `{name}`")));
            }
        }
        if all.is_empty() {
            return Err(Error::Config("no subagents were given".into()));
        }
        let definition = ToolDefinition::of::<Script>("eval", text)?;
        let tool = EvalTool { definition, agents: all, limits: Limits::default(), max_parallel: 8 };
        Ok(Self(Arc::new(tool)))
    }

    /// Limits the time of one script, 10 minutes by default.
    #[must_use]
    pub fn with_timeout(mut self, timeout: std::time::Duration) -> Self {
        if let Some(tool) = Arc::get_mut(&mut self.0) {
            tool.limits.timeout = timeout;
        }
        self
    }

    /// Limits the subagents one script may start, 64 by default.
    #[must_use]
    pub fn with_max_calls(mut self, calls: usize) -> Self {
        if let Some(tool) = Arc::get_mut(&mut self.0) {
            tool.limits.max_calls = calls;
        }
        self
    }

    /// Limits the subagents that run at the same time, 8 by default.
    #[must_use]
    pub fn with_max_parallel(mut self, subagents: usize) -> Self {
        if let Some(tool) = Arc::get_mut(&mut self.0) {
            tool.max_parallel = subagents.max(1);
        }
        self
    }
}

#[async_trait]
impl Middleware for DynamicSubAgents {
    fn hooks(&self) -> langchain::agents::middleware::Hooks {
        langchain::agents::middleware::Hooks::NONE
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        Ok(vec![self.0.clone()])
    }

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        request.append_system_prompt(PROMPT);
        next.run(request).await
    }
}

/// What the subagents of a script did together.
#[derive(Default)]
struct Work {
    files: Map<String, Value>,
    usage: Usage,
}

#[async_trait]
impl AgentTool for EvalTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    /// Subagents have their own limits, and the script has a timeout.
    fn unbounded(&self) -> bool {
        true
    }

    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        let Script { code } = serde_json::from_value(args)
            .map_err(|e| Error::InvalidInput(format!("arguments do not match the schema: {e}")))?;
        let (events_in, mut events) = unbounded_channel();
        let (replies, replies_out) = mpsc::channel();
        js::start(code, self.limits, events_in, replies_out)
            .map_err(|e| Error::Tool(format!("the script could not start: {e}")))?;

        let mut work = Work::default();
        let mut interrupted = false;
        let run = async {
            while let Some(event) = events.recv().await {
                match event {
                    Event::Calls(calls) => {
                        let (answers, stop) = self.run_calls(calls, &runtime, &mut work).await?;
                        if stop {
                            interrupted = true;
                            return Ok(None);
                        }
                        // The script may have failed in the meantime.
                        let _ = replies.send(answers);
                    }
                    Event::Done(result) => return Ok(Some(result)),
                }
            }
            Err(Error::Tool("the script stopped unexpectedly".into()))
        };
        // A little longer than the script's own limit, which reports better.
        let limit = self.limits.timeout + std::time::Duration::from_secs(5);
        let result = tokio::time::timeout(limit, run).await.map_err(|_| Error::Timeout(limit))?;
        // Dropping the channels ends a script that still waits for answers.
        drop(replies);
        let result = result?;
        if interrupted {
            return Err(Error::Interrupted);
        }

        let mut update = AgentUpdate::default();
        if !work.files.is_empty() {
            update = update.with_data(FILES, Value::Object(work.files));
        }
        // Counts towards the main agent's token budget.
        update.work = Counters { usage: work.usage, ..Counters::default() };
        let output = match result {
            Some(Ok(text)) => ToolOutput::from(text),
            Some(Err(error)) => ToolOutput::error(format!("the script failed: {error}")),
            None => ToolOutput::error("the script stopped".to_owned()),
        };
        Ok(output.with_update(update))
    }
}

impl EvalTool {
    /// Runs one batch of subagents. Returns the answers, and whether one of
    /// them is waiting for a person.
    async fn run_calls(
        &self,
        calls: Vec<Call>,
        runtime: &ToolRuntime,
        work: &mut Work,
    ) -> Result<(Vec<Reply>, bool)> {
        let runs = calls.into_iter().map(|call| async move {
            let index = call.index;
            (index, self.run_call(call, runtime).await)
        });
        let results: Vec<_> =
            futures::stream::iter(runs).buffered(self.max_parallel).collect().await;

        let mut answers = Vec::with_capacity(results.len());
        let mut stop = false;
        for (index, result) in results {
            match result {
                Ok((state, answer)) => {
                    // In call order, so a later subagent wins when two change one file.
                    work.files.extend(file_changes(&runtime.state, &state));
                    work.usage.accumulate(&state.run.usage);
                    answers.push((index, answer));
                }
                // Finished subagents are saved; the script runs again after the answer.
                Err(Error::Interrupted) => stop = true,
                Err(error) => {
                    answers.push((index, Err(langchain::tools::visible_error(error))));
                }
            }
        }
        Ok((answers, stop))
    }

    async fn run_call(
        &self,
        call: Call,
        runtime: &ToolRuntime,
    ) -> Result<(AgentState, std::result::Result<String, String>)> {
        let agent = self.agents.get(&call.agent).ok_or_else(|| {
            let names: Vec<_> = self.agents.keys().map(String::as_str).collect();
            Error::Tool(format!("unknown subagent; available: {}", names.join(", ")))
        })?;
        let mut input = Agent::new_run(vec![Message::human(call.description)]);
        if let Some(files) = runtime.state.data.get(FILES) {
            input = input.with_data(FILES, files.clone());
        }
        // Numbered by call order, so a rerun finds the saved subagents again.
        let name = format!("eval-{}", call.index);
        // On a task of its own, as `task` runs subagents.
        let graph = crate::middleware::subagents::named_graph(agent, &call.agent);
        let config = langgraph::RunConfig::default().with_metadata("ls_agent_type", "subagent");
        let state = crate::middleware::subagents::run_subagent(
            &runtime.context,
            &graph,
            &name,
            input,
            &config,
        )
        .await?;
        let text = state.last_reply().map(|reply| reply.text()).unwrap_or_default();
        let answer = match Some(state.finished()) {
            Some(Finish::Completed) => Ok(text),
            reason => {
                let reason = reason.unwrap_or(Finish::Stopped);
                Err(format!("the subagent did not finish ({reason:?}). {text}"))
            }
        };
        Ok((state, answer))
    }
}
