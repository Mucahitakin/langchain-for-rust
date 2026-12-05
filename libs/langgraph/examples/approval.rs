//! A refund that waits for a person, even if the program ends in between.
//! Works offline.
//!
//! `cargo run -p langgraph --example approval` asks the question;
//! `cargo run -p langgraph --example approval -- true` answers it.

use std::sync::Arc;

use langchain_core::Result;
use langgraph::{
    Answers, Command, CompileOptions, Context, END, Input, RunConfig, START, State, StateGraph,
    Status,
};
use langgraph_checkpoint_sqlite::SqliteSaver;
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Refund {
    amount: u32,
    log: Vec<String>,
}

#[derive(Serialize, Deserialize)]
enum Change {
    Amount(u32),
    Log(String),
}

impl State for Refund {
    type Update = Change;

    fn apply(&mut self, change: Change) -> Result<()> {
        match change {
            Change::Amount(amount) => self.amount = amount,
            Change::Log(line) => self.log.push(line),
        }
        Ok(())
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let options = CompileOptions {
        checkpointer: Some(Arc::new(SqliteSaver::open("target/approval.db")?)),
        ..Default::default()
    };
    let graph = StateGraph::<Refund>::new()
        .add_node("check", |state: Arc<Refund>, _| async move {
            let next = if state.amount > 100 { "ask" } else { "pay" };
            Ok(Command::update(Change::Log("checked".into())).then(next))
        })
        .add_node("ask", |state: Arc<Refund>, ctx: Context| async move {
            let approved: bool = ctx.interrupt(json!({"refund": state.amount}))?;
            Ok(Command::goto(if approved { "pay" } else { END }))
        })
        .add_node("pay", |state: Arc<Refund>, _| async move {
            Ok(Change::Log(format!("paid {}", state.amount)))
        })
        .add_edge(START, "check")
        .compile_with(options)?;

    let thread = RunConfig::thread("refund-1")?;
    let input = match std::env::args().nth(1) {
        Some(answer) => Input::Resume(Answers::One(json!(answer == "true"))),
        None => Input::New(Change::Amount(250)),
    };
    let output = graph.run(input, &thread).await?;
    match output.status {
        Status::Interrupted(open) => println!("onay bekliyor: {}", open[0].value),
        _ => println!("bitti: {:?}", output.state.log),
    }
    Ok(())
}
