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
/// Everything in the documentation of [`Shell`] applies, above all that the
/// host policy is **not a sandbox** and that, as in Python, commands run
/// without approval unless the shell was made with [`Shell::with_approval`]
/// (or the tool is named in
/// [`AgentBuilder::approve_tools`](crate::agents::AgentBuilder::approve_tools)). Configure the
/// session (workspace, startup and shutdown commands, execution policy such as
/// [`DockerExecutionPolicy`](crate::agents::middleware::DockerExecutionPolicy),
/// redaction rules, environment) on the [`Shell`] given to [`new`](Self::new);
/// its tool name is ignored. Python always runs `/bin/bash`; here the shell is
/// the [`Shell`]'s, so `cmd.exe` on Windows (where Claude's bash commands may
/// not work) and `/bin/sh` in Docker unless
/// [`Shell::shell_command`] says otherwise.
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
    fn name(&self) -> String {
        "ClaudeBashToolMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE.with_before_agent().with_after_agent()
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        Ok(vec![self.shell.tool_named(BASH_TOOL_NAME)?])
    }

    async fn before_agent(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        self.shell.before_agent(state, context).await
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

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::agents::middleware::DockerExecutionPolicy;

    #[test]
    fn bash_takes_a_docker_shell() {
        let policy = DockerExecutionPolicy::new().image("alpine:3.20").cpus("1");
        let bash = ClaudeBash::new(Shell::new().tool_name("ignored").execution_policy(policy));
        let tools = bash.tools().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].definition().name, BASH_TOOL_NAME);
        let bad =
            ClaudeBash::new(Shell::new().execution_policy(DockerExecutionPolicy::new().image("")));
        assert!(bad.tools().is_err());
    }
}
