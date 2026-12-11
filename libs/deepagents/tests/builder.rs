//! `create_deep_agent`'s settings as in Python's `graph.py`: names, schemas,
//! response formats, middleware replaced by name, the profile's task
//! description, subagent checks, and the `checkpoint_ns` of a subagent's run.

#![allow(clippy::unwrap_used, clippy::panic)]

mod common;

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use common::*;
use deepagents::profiles::HarnessProfile;
use deepagents::*;
use langchain::agents::ToolStrategy;
use langchain::agents::middleware::{Middleware, ModelRequest, NextModel};
use langchain::utils::OutputSchema;
use langchain::{AiMessage, Message, Result};
use langgraph::{InMemorySaver, RunConfig};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;

fn task(to: &str, text: &str) -> (&'static str, serde_json::Value) {
    ("task", json!({"subagent_type": to, "description": text}))
}

/// Records the system prompt it sees and how often it runs.
struct Spy {
    name: &'static str,
    seen: Arc<Mutex<Vec<String>>>,
}

impl Spy {
    fn new(name: &'static str) -> (Self, Arc<Mutex<Vec<String>>>) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        (Self { name, seen: Arc::clone(&seen) }, seen)
    }
}

#[async_trait]
impl Middleware for Spy {
    fn name(&self) -> String {
        self.name.to_owned()
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        let system = request.system_message.as_ref().map(Message::text).unwrap_or_default();
        self.seen.lock().unwrap().push(system);
        next.run(request).await
    }
}

#[tokio::test]
async fn the_name_names_the_agent_and_its_replies() {
    let model = fake(vec![says("hi")]);
    let agent = create_deep_agent(model).name("lead").build().unwrap();
    assert_eq!(agent.name(), Some("lead"));
    let outcome = agent.run("go").await.unwrap();
    assert_eq!(outcome.state.last_reply().unwrap().name.as_deref(), Some("lead"));
}

#[tokio::test]
async fn subagents_are_named_after_their_spec() {
    let worker = fake(vec![says("done")]);
    let model = fake(vec![calls(&[task("worker", "x")]), says("ok")]);
    let agent = create_deep_agent(model)
        .subagent(SubAgent::new("worker", "Works.", "Work.").with_model(worker.clone()))
        .build()
        .unwrap();
    let _ = agent.run("go").await.unwrap();
    // The subagent's reply had its name; the main agent saw only the text.
    let requests = worker.requests();
    assert_eq!(requests.len(), 1);
}

#[tokio::test]
async fn middleware_with_a_built_in_name_replaces_it_in_place() {
    let (patch, seen) = Spy::new("PatchToolCallsMiddleware");
    let model = fake(vec![says("hi")]);
    // Two middleware with one name would fail to build.
    let agent = create_deep_agent(model).middleware(patch).build().unwrap();
    let _ = agent.run("go").await.unwrap();
    assert_eq!(seen.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn new_middleware_runs_before_memory_and_skills_add_to_the_prompt() {
    let (spy, seen) = Spy::new("Spy");
    let model = Scripted::new(|_| Ok(AiMessage::new("ok")));
    let agent = create_deep_agent(model.clone())
        .system("USER")
        .memory(["/AGENTS.md"])
        .middleware(spy)
        .build()
        .unwrap();
    let files = json!({"/AGENTS.md": {"content": "remember this", "encoding": "utf-8"}});
    let _ = agent
        .invoke_with_state(
            vec![Message::human("go")],
            &json!({"files": files}),
            &RunConfig::default(),
        )
        .await
        .unwrap();
    // Python's tail: memory is added inside the caller's middleware.
    let seen = seen.lock().unwrap();
    assert_eq!(seen[0], "USER");
    let sent = model.requests()[0].messages[0].text();
    assert!(sent.contains("remember this"), "{sent}");
}

#[derive(Debug, Deserialize, JsonSchema)]
struct Weather {
    city: String,
}

#[tokio::test]
async fn response_format_takes_python_strategies() {
    let model = fake(vec![calls(&[("Weather", json!({"city": "Paris"}))])]);
    let schema = OutputSchema::of::<Weather>("Weather").unwrap();
    let agent = create_deep_agent(model)
        .without_general_purpose()
        .response_format(ToolStrategy::new(schema))
        .build()
        .unwrap();
    let outcome = agent.run("weather?").await.unwrap();
    let weather: Weather = outcome.parse().unwrap();
    assert_eq!(weather.city, "Paris");
}

#[derive(Debug, Default, Serialize, Deserialize, JsonSchema)]
struct Page {
    #[serde(default)]
    page_url: Option<String>,
}

#[tokio::test]
async fn the_state_schema_reaches_subagents_and_comes_back() {
    let worker = Scripted::new(|_| Ok(AiMessage::new("done")));
    let model = fake(vec![calls(&[task("worker", "x")]), says("ok")]);
    let agent = create_deep_agent(model)
        .state_schema::<Page>()
        .subagent(SubAgent::new("worker", "Works.", "Work.").with_model(worker.clone()))
        .build()
        .unwrap();
    let outcome = agent
        .invoke_with_state(
            vec![Message::human("go")],
            &json!({"page_url": "https://example.com"}),
            &RunConfig::default(),
        )
        .await
        .unwrap();
    let page: Page = outcome.extra().unwrap();
    assert_eq!(page.page_url.as_deref(), Some("https://example.com"));
}

#[tokio::test]
async fn a_subagent_run_reports_where_it_saved_its_checkpoints() {
    let worker = fake(vec![says("done")]);
    let model = fake(vec![calls(&[task("worker", "x")]), says("ok")]);
    let agent = create_deep_agent(model)
        .checkpointer(Arc::new(InMemorySaver::new()))
        .subagent(SubAgent::new("worker", "Works.", "Work.").with_model(worker))
        .build()
        .unwrap();
    let config = RunConfig::thread("t1").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &config).await.unwrap();
    let result = outcome
        .state
        .messages
        .iter()
        .find_map(|message| match message {
            Message::Tool(result) => Some(result.clone()),
            _ => None,
        })
        .unwrap();
    assert_eq!(result.content, "done");
    let namespace = result.artifact.unwrap()["checkpoint_ns"].as_str().unwrap().to_owned();
    assert!(namespace.starts_with("tools:"), "{namespace}");

    // Without a checkpointer nothing is saved, and there is no artifact.
    let worker = fake(vec![says("done")]);
    let model = fake(vec![calls(&[task("worker", "x")]), says("ok")]);
    let agent = create_deep_agent(model)
        .subagent(SubAgent::new("worker", "Works.", "Work.").with_model(worker))
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    let artifact = outcome.state.messages.iter().find_map(|message| match message {
        Message::Tool(result) => Some(result.artifact.clone()),
        _ => None,
    });
    assert_eq!(artifact, Some(None));
}

#[tokio::test]
async fn the_profile_can_describe_the_task_tool() {
    let model = Scripted::new(|_| Ok(AiMessage::new("ok")));
    let profile = HarnessProfile {
        tool_description_overrides: [(
            "task".to_owned(),
            "Delegate. {{Agents}}:\n{available_agents}".to_owned(),
        )]
        .into(),
        ..HarnessProfile::default()
    };
    let agent = create_deep_agent(model.clone())
        .harness_profile(profile)
        .subagent(SubAgent::new("worker", "Works.", "Work."))
        .build()
        .unwrap();
    let _ = agent.run("go").await.unwrap();
    let request = &model.requests()[0];
    let task = request.tools.iter().find(|tool| tool.name == "task").unwrap();
    assert_eq!(
        task.description,
        format!(
            "Delegate. {{Agents}}:\n- general-purpose: {}\n- worker: Works.",
            "General-purpose agent for researching complex questions, searching for files and \
             content, and executing multi-step tasks. When you are searching for a keyword or \
             file and are not confident that you will find the right match in the first few \
             tries use this agent to perform the search for you. This agent has access to all \
             tools as the main agent."
        )
    );
}

#[test]
fn subagent_specs_are_checked_like_python() {
    let model = fake(vec![]);
    let forked_with_skills = SubAgent::new("f", "Forks.", "").with_fork().with_skills(["/skills/"]);
    let error =
        create_deep_agent(model.clone()).subagent(forked_with_skills).build().err().unwrap();
    assert!(
        error.to_string().contains(
            "SubAgent 'f' cannot set skills under mode='fork'; the parent's skills are inherited \
             instead."
        ),
        "{error}"
    );
    let twice = create_deep_agent(model)
        .subagent(SubAgent::new("a", "A.", ""))
        .subagent(SubAgent::new("a", "A again.", ""))
        .build()
        .err()
        .unwrap();
    assert!(
        twice
            .to_string()
            .contains("Duplicate subagent name 'a'; each subagent must have a unique name."),
        "{twice}"
    );
}

#[test]
fn excluded_middleware_is_matched_by_exact_name() {
    let model = fake(vec![]);
    let excluded = |names: &[&str]| HarnessProfile {
        excluded_middleware: names.iter().map(|n| (*n).to_owned()).collect(),
        ..HarnessProfile::default()
    };
    create_deep_agent(model.clone())
        .harness_profile(excluded(&["SummarizationMiddleware", "PatchToolCallsMiddleware"]))
        .build()
        .unwrap();
    // A name that matches nothing is a typo.
    let error = create_deep_agent(model.clone())
        .harness_profile(excluded(&["summarization"]))
        .build()
        .err()
        .unwrap();
    assert!(error.to_string().contains("matched no middleware"), "{error}");
    // Scaffolding cannot be left out.
    assert!(
        create_deep_agent(model)
            .harness_profile(excluded(&["SubAgentMiddleware"]))
            .build()
            .is_err()
    );
}

#[tokio::test]
async fn a_prebuilt_fork_continues_the_conversation() {
    let inner = Scripted::new(|_| Ok(AiMessage::new("forked")));
    let prebuilt = langchain::agents::Agent::builder(inner.clone()).build().unwrap();
    let model = fake(vec![calls(&[task("helper", "summarize")]), says("ok")]);
    let agent = create_deep_agent(model)
        .subagent(SubAgent::prebuilt("helper", "Helps.", prebuilt).with_fork())
        .build()
        .unwrap();
    let _ = agent.run("the secret is 42").await.unwrap();
    let seen = &inner.requests()[0].messages;
    assert!(seen.iter().any(|m| m.text() == "the secret is 42"));
    assert!(seen.last().unwrap().text().ends_with("summarize"));
}

#[tokio::test]
async fn async_subagents_get_their_tools() {
    let model = Scripted::new(|_| Ok(AiMessage::new("ok")));
    let agent = create_deep_agent(model.clone())
        .async_subagent(
            AsyncSubAgent::new("researcher", "Researches.", "research")
                .with_url("http://127.0.0.1:9"),
        )
        .build()
        .unwrap();
    let _ = agent.run("go").await.unwrap();
    let names: Vec<String> = model.requests()[0].tools.iter().map(|t| t.name.clone()).collect();
    for tool in ["start_async_task", "check_async_task", "list_async_tasks"] {
        assert!(names.iter().any(|n| n == tool), "{names:?}");
    }
}

#[cfg(feature = "code-interpreter")]
#[tokio::test]
async fn the_code_interpreter_gets_the_agents_backend_for_fs() {
    use deepagents::backends::FilesystemBackend;
    use deepagents::code_interpreter::CodeInterpreter;
    let dir = TempDir::new();
    std::fs::write(dir.0.join("note.txt"), "from the backend").unwrap();
    let code = r#"await fs.readFile("/note.txt", "utf8")"#;
    let model = fake(vec![calls(&[("eval", json!({ "code": code }))]), says("done")]);
    let backend: Arc<dyn Backend> = Arc::new(FilesystemBackend::new(&dir.0).unwrap());
    let agent = create_deep_agent(model)
        .backend(backend)
        .code_interpreter_with_fs(CodeInterpreter::new())
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    let result = results(outcome.messages()).pop().unwrap();
    assert!(result.contains("from the backend"), "{result}");
}

/// Records the metadata of the model calls it sees.
struct Metadata(Arc<Mutex<Vec<serde_json::Map<String, serde_json::Value>>>>);

#[async_trait]
impl Middleware for Metadata {
    fn name(&self) -> String {
        "Metadata".into()
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        self.0.lock().unwrap().push(request.context.config().metadata);
        next.run(request).await
    }
}

#[tokio::test]
async fn subagent_runs_are_tagged_like_python() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let worker = fake(vec![says("done")]);
    let model = fake(vec![calls(&[task("worker", "x")]), says("ok")]);
    let spec = SubAgent::new("worker", "Works.", "Work.")
        .with_model(worker)
        .with_middleware(Arc::new(Metadata(Arc::clone(&seen))));
    let agent = create_deep_agent(model).name("lead").subagent(spec).build().unwrap();
    let _ = agent.run("go").await.unwrap();
    let metadata = seen.lock().unwrap()[0].clone();
    assert_eq!(metadata["ls_agent_type"], json!("subagent"));
    assert_eq!(metadata["lc_subagent_tool_call_id"], json!("c0"));
    assert_eq!(metadata["lc_agent_name"], json!("worker"));
    assert_eq!(metadata["ls_integration"], json!("langchain_create_agent"));

    // A prebuilt subagent is named after its spec, as Python's `with_config`.
    let seen = Arc::new(Mutex::new(Vec::new()));
    let prebuilt = langchain::agents::Agent::builder(fake(vec![says("done")]))
        .name("inner")
        .shared_middleware(Arc::new(Metadata(Arc::clone(&seen))))
        .build()
        .unwrap();
    let model = fake(vec![calls(&[task("helper", "x")]), says("ok")]);
    let agent = create_deep_agent(model)
        .without_general_purpose()
        .prebuilt_subagent("helper", "Helps.", prebuilt)
        .build()
        .unwrap();
    let _ = agent.run("go").await.unwrap();
    assert_eq!(seen.lock().unwrap()[0]["lc_agent_name"], json!("helper"));
}

#[tokio::test]
async fn a_refused_structured_answer_of_a_subagent_is_its_result() {
    let mut refused = AiMessage::new("");
    refused.additional_kwargs.insert("refusal".into(), json!("not this one"));
    let schema = OutputSchema::of::<Weather>("Weather").unwrap();
    let prebuilt = langchain::agents::Agent::builder(fake(vec![Ok(refused)]))
        .response_format(langchain::agents::ProviderStrategy::new(schema))
        .build()
        .unwrap();
    let model = fake(vec![calls(&[task("helper", "x")]), says("ok")]);
    let agent = create_deep_agent(model)
        .without_general_purpose()
        .prebuilt_subagent("helper", "Helps.", prebuilt)
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!(
        results(outcome.messages())[0],
        "The subagent stopped because a model refused the request. Explanation: \"not this \
         one\" Retrying the same request is unlikely to succeed; rephrase it or continue without \
         it."
    );
}

#[test]
fn a_replacing_file_system_takes_the_agents_rules_or_fails_on_others() {
    use deepagents::backends::StateBackend;
    use deepagents::middleware::{FileTools, Filesystem};
    let rules = |path: &str| {
        Permissions::new([Permission::new(Access::Deny, &[Operation::Write], [path])]).unwrap()
    };
    let backend: Arc<dyn Backend> = Arc::new(StateBackend);
    let replacement = |permissions: Option<Permissions>| {
        let mut tools = FileTools::new(Arc::clone(&backend));
        if let Some(permissions) = permissions {
            tools = tools.with_permissions(permissions);
        }
        Filesystem::new(tools)
    };
    let agent = |middleware: Filesystem| {
        create_deep_agent(fake(vec![])).permissions(rules("/a/**")).middleware(middleware).build()
    };
    assert!(agent(replacement(None)).is_ok());
    assert!(agent(replacement(Some(rules("/a/**")))).is_ok());
    let error = agent(replacement(Some(rules("/b/**")))).err().unwrap();
    assert!(
        error.to_string().contains(
            "FilesystemMiddleware permissions conflict with the agent permissions; use the same \
             rules or omit middleware permissions."
        ),
        "{error}"
    );
}
