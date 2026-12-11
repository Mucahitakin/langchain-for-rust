//! Runs the test agent of Python's `deepagents_acp.__main__` over standard
//! input and output: an `openai:gpt-5.2` deep agent working in the session's
//! directory, with `/memories/` and `/conversation_history/` kept in the
//! conversation.

use std::sync::Arc;

use deepagents::backends::{CompositeBackend, FilesystemBackend, StateBackend};
use deepagents::create_deep_agent;
use deepagents_acp::{AgentServerAcp, AgentSessionContext, AgentSource, run_agent_stdio};
use langgraph::{CheckpointSaver, InMemorySaver};

#[tokio::main]
async fn main() -> Result<(), String> {
    let checkpointer: Arc<dyn CheckpointSaver> = Arc::new(InMemorySaver::new());
    let build = move |context: &AgentSessionContext| {
        let ephemeral = Arc::new(StateBackend);
        let backend = CompositeBackend::new(Arc::new(FilesystemBackend::new(&context.cwd)?))
            .route("/memories/", ephemeral.clone())?
            .route("/conversation_history/", ephemeral)?;
        let model = langchain::init_chat_model("openai:gpt-5.2")?;
        create_deep_agent(model)
            .checkpointer(Arc::clone(&checkpointer))
            .backend(Arc::new(backend))
            .build()
    };
    let server = AgentServerAcp::new(AgentSource::Factory(Arc::new(build)), None, None, false)?;
    run_agent_stdio(Arc::new(server)).await;
    Ok(())
}
