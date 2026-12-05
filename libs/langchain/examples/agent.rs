//! An agent with a typed tool.
//!
//! `cargo run -p langchain --example agent --all-features -- ollama <model>`

mod common;

use langchain::agents::create_agent;
use langchain::tools::FnTool;
use langchain::{Error, Result};
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Deserialize, JsonSchema)]
struct Multiply {
    /// First factor.
    a: i64,
    /// Second factor.
    b: i64,
}

#[tokio::main]
async fn main() -> Result<()> {
    let multiply = FnTool::new("multiply", "Multiplies two integers.", |x: Multiply| async move {
        let product = x.a.checked_mul(x.b).ok_or_else(|| Error::Tool("overflow".into()))?;
        Ok(product.to_string())
    })?;
    let agent = create_agent(common::model_from_args()?)
        .system("Hesaplamalar için her zaman araçları kullan.")
        .tool(multiply)
        .build()?;

    let outcome = agent.run("48151 ile 62342 çarpımı kaç eder?").await?;
    println!("{}\n[{:?}, {} token]", outcome.text(), outcome.finish, outcome.usage().total());
    Ok(())
}
