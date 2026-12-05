//! Streams an answer from a prompt piped into a model.
//!
//! `cargo run -p langchain --example chat --all-features -- ollama <model>`

mod common;

use std::io::Write;

use futures::TryStreamExt;
use langchain::language_models::ModelText;
use langchain::prompts::{ChatPromptTemplate, PromptArgs};
use langchain::runnables::StreamRunnable;
use langchain::{Result, RunnableExt};

#[tokio::main]
async fn main() -> Result<()> {
    let chain = ChatPromptTemplate::new()
        .system("Sen {alan} konusunda kısa ve net cevap veren bir uzmansın.")?
        .human("{soru}")?
        .pipe(ModelText::new(common::model_from_args()?));

    let args = PromptArgs::from([("alan", "Rust"), ("soru", "Sahiplik (ownership) nedir?")]);
    let mut stream = chain.stream(args).await?;
    while let Some(text) = stream.try_next().await? {
        print!("{text}");
        let _ = std::io::stdout().flush();
    }
    println!();
    Ok(())
}
