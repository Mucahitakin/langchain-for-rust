use std::sync::Arc;

use langchain::anthropic::ChatAnthropic;
use langchain::ollama::ChatOllama;
use langchain::openai::ChatOpenAi;
use langchain::{ChatModel, Error, Result};

/// Picks a model from `<provider> <model>` on the command line.
pub fn model_from_args() -> Result<Arc<dyn ChatModel>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    Ok(match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["anthropic"] => Arc::new(ChatAnthropic::from_env("claude-opus-5-5")?),
        ["anthropic", model] => Arc::new(ChatAnthropic::from_env(model)?),
        ["openai", model] => Arc::new(ChatOpenAi::from_env(model)?),
        ["ollama", model] => Arc::new(ChatOllama::new(model)?),
        _ => return Err(Error::Config("usage: <anthropic|openai|ollama> <model>".into())),
    })
}
