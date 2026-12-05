//! Claude's bash tool over a persistent shell session.

use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::{AiMessage, Result};
use langgraph::Context;
use serde_json::json;

use super::{BASH_TOOL_NAME, BASH_TOOL_TYPE, swap_native};
use crate::agents::middleware::{Hook, Middleware, ModelRequest, NextModel, Shell};
use crate::agents::{AgentState, AgentTool};

/// Gives the agent Claude's bash tool (`bash`, type
/// [`BASH_TOOL_TYPE`](super::BASH_TOOL_TYPE)), Python's
/// `ClaudeBashToolMiddleware`: a [`Shell`] whose tool is called `bash` and,
/// for the `anthropic` provider, is sent as Anthropic's own tool. The
/// arguments are the same (`command`, `restart`).
///
/// Everything in the documentation of [`Shell`] applies, above all that it is
/// **not a sandbox** and that every command needs approval unless the shell
/// was made with [`Shell::without_approval`]. Configure the session (working
/// directory, environment, time limit) on the [`Shell`] given to
/// [`new`](Self::new). The shell is `cmd.exe` on Windows, where Claude's bash
/// commands may not work.
#[derive(Clone, Default)]
pub struct ClaudeBash {
    shell: Shell,
}

impl ClaudeBash {
    /// The bash tool over this shell.
    pub fn new(shell: Shell) -> Self {
        Self { shell }
    }
}

impl std::fmt::Debug for ClaudeBash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClaudeBash").finish_non_exhaustive()
    }
}

#[async_trait]
impl Middleware for ClaudeBash {
    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        let tool = self.shell.tool_named(
            BASH_TOOL_NAME,
            "Runs a command in a persistent bash session; the working directory and variables \
             carry over between calls. Set `restart` to start a fresh session.",
        )?;
        Ok(vec![tool])
    }

    async fn after_agent(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        self.shell.after_agent(state, context).await
    }

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        swap_native(
            &mut request,
            BASH_TOOL_NAME,
            json!({"type": BASH_TOOL_TYPE, "name": BASH_TOOL_NAME}),
        );
        next.run(request).await
    }
}
