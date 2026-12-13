//! `--summarization-model`: the spec resolution of Python's
//! `_resolve_summarization_model`, the lazily built summary model that falls
//! back to the main model, and an agent whose summaries come from it, with
//! fake models.
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use deepagents::create_deep_agent;
use deepagents::middleware::ContextSize;
use deepagents_cli::configuration::{ConfigSources, Resolver, TomlSnapshot, parse_toml};
use deepagents_cli::env::Env;
use deepagents_cli::summarization::*;
use langchain::language_models::{ChatModel, ChatRequest};
use langchain::testing::FakeChatModel;
use langchain::{AiMessage, Message};
use langgraph::RunConfig;

fn resolver<'a>(env: &'a Env, user: &str) -> Resolver<'a> {
    Resolver::new(ConfigSources {
        managed: TomlSnapshot::declaring_nothing("managed config"),
        user: TomlSnapshot::from_table("config.toml", parse_toml(user).unwrap()),
        env,
        cli: None,
        cwd: PathBuf::from("."),
        state_dir: None,
    })
}

#[test]
fn the_flag_wins_over_the_configured_default() {
    let env = Env::default();
    let configured = resolver(&env, "[models]\nsummarization_default = \"openai:gpt-5-mini\"\n");
    assert_eq!(
        resolve_summarization_model(Some("anthropic:x"), &configured),
        Some("anthropic:x".into())
    );
    // A blank flag means "the main model" and overrides the default.
    assert_eq!(resolve_summarization_model(Some(""), &configured), Some(String::new()));
    assert_eq!(resolve_summarization_model(None, &configured), Some("openai:gpt-5-mini".into()));
    assert_eq!(resolve_summarization_model(None, &resolver(&env, "")), None);
    assert_eq!(effective_summary_spec(Some("")), None);
    assert_eq!(effective_summary_spec(Some("a:b")), Some("a:b"));
    assert_eq!(effective_summary_spec(None), None);
}

fn fake(replies: &[&str]) -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(replies.iter().map(|r| Ok(AiMessage::new(*r))).collect::<Vec<_>>()))
}

fn failing() -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(vec![Err(langchain::Error::InvalidInput("no access".into()))]))
}

#[tokio::test]
async fn a_summary_model_that_cannot_be_built_falls_back_to_the_main_model() {
    let main = fake(&["from main", "again main"]);
    let builds = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&builds);
    let lazy = LazySummaryModel::with_builder(
        "nope:model",
        main.clone(),
        Arc::new(move || {
            counted.fetch_add(1, Ordering::SeqCst);
            Err("unknown provider".to_owned())
        }),
    );
    let request = ChatRequest::new(vec![Message::human("summarize")]);
    assert_eq!(lazy.generate(&request).await.unwrap().text(), "from main");
    // The next summary tries to build it again.
    assert_eq!(lazy.generate(&request).await.unwrap().text(), "again main");
    assert_eq!(builds.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn a_failing_summary_model_degrades_and_is_retried() {
    let main = fake(&["from main"]);
    let summary_models = Arc::new(std::sync::Mutex::new(vec![fake(&["from summary"]), failing()]));
    let models = Arc::clone(&summary_models);
    let lazy = LazySummaryModel::with_builder(
        "x:y",
        main.clone(),
        Arc::new(move || {
            let model: Arc<dyn ChatModel> = models.lock().unwrap().pop().unwrap();
            Ok(model)
        }),
    );
    let request = ChatRequest::new(vec![Message::human("summarize")]);
    // The first build fails at generation: the main model answers.
    assert_eq!(lazy.generate(&request).await.unwrap().text(), "from main");
    // The override is built again for the next summary.
    assert_eq!(lazy.generate(&request).await.unwrap().text(), "from summary");
    assert!(summary_models.lock().unwrap().is_empty());
}

#[tokio::test]
async fn summaries_are_written_by_the_summary_model() {
    let main = fake(&["done"]);
    let summary = fake(&["the short summary"]);
    let summarizer: Arc<dyn ChatModel> = summary.clone();
    let main_model: Arc<dyn ChatModel> = main.clone();
    let agent = create_deep_agent(main.clone())
        .backend_middleware(move |backend| {
            Arc::new(
                summarization_middleware(
                    Arc::clone(&main_model),
                    backend,
                    Some(Arc::clone(&summarizer)),
                )
                .with_trigger(Some(ContextSize::Messages(4)))
                .with_keep(ContextSize::Messages(2)),
            )
        })
        .build()
        .unwrap();
    let mut messages = Vec::new();
    for i in 0..3 {
        messages.push(Message::human(format!("question {i}")));
        messages.push(Message::Ai(AiMessage::new(format!("answer {i}"))));
    }
    messages.push(Message::human("next"));
    let outcome = agent.invoke(messages, &RunConfig::default()).await.unwrap();
    assert_eq!(outcome.messages().last().unwrap().text(), "done");
    assert_eq!(summary.requests().len(), 1);
    let requests = main.requests();
    assert_eq!(requests.len(), 1);
    assert!(requests[0].messages.iter().any(|m| m.text().contains("the short summary")));
}

/// A model with a Python string.
struct Named(&'static str);

#[async_trait::async_trait]
impl ChatModel for Named {
    fn provider(&self) -> &str {
        "fake"
    }

    fn model_name(&self) -> &str {
        self.0
    }

    fn llm_string(&self, _call: &ChatRequest, _settings: &ChatRequest) -> Option<String> {
        Some(self.0.into())
    }

    async fn generate(&self, _request: &ChatRequest) -> langchain::Result<AiMessage> {
        Ok(AiMessage::new(self.0))
    }
}

#[test]
fn wrappers_give_the_llm_string_of_the_model_they_call() {
    use deepagents_cli::cost_tracking::SummarizationModel;
    use deepagents_cli::model_retry::RetryingModel;

    let string =
        |model: &dyn ChatModel| model.llm_string(&ChatRequest::default(), &ChatRequest::default());
    let wrapped = RetryingModel(SummarizationModel::wrap(Arc::new(Named("a"))));
    assert_eq!(string(&wrapped).as_deref(), Some("a"));
    let build = |fails: bool| {
        LazySummaryModel::with_builder(
            "x:y",
            Arc::new(Named("main")),
            Arc::new(move || {
                let model: Arc<dyn ChatModel> = Arc::new(Named("summary"));
                if fails { Err("no".to_owned()) } else { Ok(model) }
            }),
        )
    };
    assert_eq!(string(&build(false)).as_deref(), Some("summary"));
    assert_eq!(string(&build(true)).as_deref(), Some("main"));
}
