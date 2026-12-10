//! Planning with a to-do list.

use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::{AiMessage, Error, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::{Middleware, ModelRequest, NextModel};
use crate::agents::{
    AgentState, AgentTool, AgentUpdate, FnAgentTool, StateSchema, ToolOutput, ToolRuntime,
};

const KEY: &str = "todos";
const PROMPT: &str = "Use `write_todos` to plan work with three or more steps. Send the whole \
    list each time, keep the step you are working on in progress, and mark it completed as soon \
    as it is done. Skip the list for simple requests.";

/// Progress of a to-do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    /// Not started.
    Pending,
    /// Being worked on.
    InProgress,
    /// Done.
    Completed,
}

/// A step of a plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Todo {
    /// What to do.
    pub content: String,
    /// Progress.
    pub status: TodoStatus,
}

#[derive(Deserialize, JsonSchema)]
struct WriteTodos {
    /// The whole list; replaces the old one.
    todos: Vec<Todo>,
}

/// The state this middleware keeps.
#[derive(Default, Serialize, Deserialize, JsonSchema)]
struct TodoState {
    /// The list.
    todos: Vec<Todo>,
}

/// Gives the agent a to-do list, saved with the conversation.
#[derive(Debug, Clone, Copy, Default)]
pub struct TodoList;

impl TodoList {
    /// Reads the list of an agent.
    pub fn read(state: &AgentState) -> Vec<Todo> {
        let list = state.data.get(KEY).map(Vec::deserialize);
        list.and_then(std::result::Result::ok).unwrap_or_default()
    }
}

#[async_trait]
impl Middleware for TodoList {
    fn name(&self) -> String {
        "TodoListMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE.with_after_model()
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        let write = |args: WriteTodos, _: ToolRuntime| async move {
            let todos = serde_json::to_value(&args.todos)
                .map_err(|e| Error::InvalidInput(e.to_string()))?;
            let output = ToolOutput::from("The list was updated.".to_owned());
            Ok(output.with_update(AgentUpdate::default().with_data(KEY, todos)))
        };
        let tool = FnAgentTool::new("write_todos", "Creates or replaces your to-do list.", write)?;
        Ok(vec![Arc::new(tool)])
    }

    fn state_schema(&self) -> Result<Option<StateSchema>> {
        // Python's `todos: Annotated[..., OmitFromInput]`.
        StateSchema::of::<TodoState>().map(|schema| Some(schema.omit_from_input("todos")))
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
