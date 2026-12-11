//! A deep agent that works in a directory and asks before it changes anything.
//!
//! `cargo run -p deepagents --example assistant -- <anthropic|openai|ollama> <model> <dir> <task>`

use std::io::Write;
use std::sync::Arc;

use deepagents::backends::FilesystemBackend;
use deepagents::{Access, Operation, Permission, Permissions, create_deep_agent};
use futures::StreamExt;
use langchain::agents::{Agent, AgentOutcome, Decision};
use langchain::anthropic::ChatAnthropic;
use langchain::ollama::ChatOllama;
use langchain::openai::ChatOpenAi;
use langchain::{ChatModel, Error, Message, Result};
use langgraph::{
    Answers, EventKind, InMemorySaver, RunConfig, StreamItem, StreamMessage, StreamMode,
};

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [provider, model, dir, task] = &args[..] else {
        return Err(Error::Config("usage: <anthropic|openai|ollama> <model> <dir> <task>".into()));
    };
    let model: Arc<dyn ChatModel> = match &**provider {
        "anthropic" => Arc::new(ChatAnthropic::from_env(model)?),
        "openai" => Arc::new(ChatOpenAi::from_env(model)?),
        "ollama" => Arc::new(ChatOllama::new(model)?),
        other => return Err(Error::Config(format!("unknown provider `{other}`"))),
    };
    let agent = create_deep_agent(model)
        .backend(Arc::new(FilesystemBackend::new(dir)?))
        .permissions(Permissions::new([
            Permission::new(
                Access::Deny,
                &[Operation::Read, Operation::Write],
                ["/**/.env*", "/**/.git/**"],
            ),
            Permission::new(Access::Ask, &[Operation::Write], ["/**"]),
        ])?)
        .planning()
        .approve_by_interrupt()
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()?;

    let thread = RunConfig::thread("cli")?;
    let mut input = Agent::input(vec![Message::human(task)]);
    loop {
        let mut stream = agent.stream(input, &thread, &[StreamMode::Messages]);
        let mut outcome = None;
        while let Some(item) = stream.next().await {
            match item? {
                StreamItem::Event(event) => {
                    if let EventKind::Message { message: StreamMessage::Chunk(chunk), .. } =
                        event.kind
                    {
                        print!("{}", chunk.text());
                        let _ = std::io::stdout().flush();
                    }
                }
                StreamItem::Output(output) => outcome = Some(AgentOutcome::from(output)),
            }
        }
        println!();
        let Some(outcome) = outcome else { return Ok(()) };
        let open = outcome.approvals();
        if open.is_empty() {
            println!("[{:?}, {} token]", outcome.finish, outcome.usage().total());
            return Ok(());
        }
        let mut answers = std::collections::BTreeMap::new();
        for (id, request) in open {
            let decisions: Vec<Decision> = request
                .action_requests
                .iter()
                .map(|call| ask(&format!("{} {}", call.name, call.args)))
                .collect();
            // Python's `HITLResponse`.
            let decisions = serde_json::to_value(langchain::agents::HitlResponse { decisions });
            answers.insert(id, decisions.map_err(|e| Error::InvalidInput(e.to_string()))?);
        }
        input = langgraph::Input::Resume(Answers::ById(answers));
    }
}

fn ask(call: &str) -> Decision {
    // Debug formatting shows control characters instead of sending them to the terminal.
    print!("{call:?}\nizin verilsin mi? [e/H] ");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    let _ = std::io::stdin().read_line(&mut line);
    if line.trim().eq_ignore_ascii_case("e") {
        Decision::Approve
    } else {
        Decision::Reject { message: Some("the user said no".into()) }
    }
}
