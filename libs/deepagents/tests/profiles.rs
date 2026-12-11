//! Harness and provider profiles, Python's `deepagents.profiles`: configs,
//! merge semantics, the registries, the built-in profiles, excluded
//! middleware, tool description overrides, and the Nemotron middleware.

#![allow(clippy::unwrap_used)]

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use common::*;
use deepagents::profiles::*;
use langchain::agents::middleware::{Middleware, ModelRequest, NextModel};
use langchain::agents::{Agent, AgentTool, PlainTool};
use langchain::tools::FnTool;
use langchain::{AiMessage, ContentBlock, Error, Message, ToolCall};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, json};

struct Named(&'static str);

#[async_trait]
impl Middleware for Named {
    fn name(&self) -> String {
        self.0.to_owned()
    }
}

fn names(stack: &[Arc<dyn Middleware>]) -> Vec<String> {
    stack.iter().map(|m| m.name()).collect()
}

fn set(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

fn map(items: &[(&str, &str)]) -> BTreeMap<String, String> {
    items.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect()
}

fn message(error: Error) -> String {
    match error {
        Error::Config(text) | Error::InvalidInput(text) => text,
        other => other.to_string(),
    }
}

// --- HarnessProfileConfig ----------------------------------------------------

#[test]
fn config_round_trips_through_its_plain_form() {
    let config = HarnessProfileConfig {
        base_system_prompt: Some("BASE".into()),
        system_prompt_suffix: Some("SUFFIX".into()),
        tool_description_overrides: map(&[("ls", "List.")]),
        excluded_tools: set(&["grep", "execute"]),
        excluded_middleware: set(&["SummarizationMiddleware"]),
        general_purpose_subagent: Some(GeneralPurposeSubAgent {
            enabled: Some(false),
            ..Default::default()
        }),
    };
    let value = config.to_value();
    assert_eq!(value["excluded_tools"], json!(["execute", "grep"]));
    assert_eq!(value["general_purpose_subagent"], json!({"enabled": false}));
    assert_eq!(HarnessProfileConfig::from_value(&value).unwrap(), config);
}

#[test]
fn empty_config_has_an_empty_plain_form() {
    assert_eq!(HarnessProfileConfig::default().to_value(), json!({}));
    let config = HarnessProfileConfig {
        general_purpose_subagent: Some(GeneralPurposeSubAgent::default()),
        ..Default::default()
    };
    assert_eq!(config.to_value(), json!({"general_purpose_subagent": {}}));
}

#[test]
fn config_refuses_unknown_keys_and_wrong_types() {
    let error = HarnessProfileConfig::from_value(&json!({"nope": 1})).unwrap_err();
    assert!(message(error).contains("nope"));
    assert!(HarnessProfileConfig::from_value(&json!({"excluded_tools": "grep"})).is_err());
    assert!(
        HarnessProfileConfig::from_value(&json!({"tool_description_overrides": {"ls": 1}}))
            .is_err()
    );
    let error =
        GeneralPurposeSubAgent::from_value(&json!({"enabled": true, "extra": 1})).unwrap_err();
    assert!(message(error).starts_with("Unknown keys in GeneralPurposeSubagentProfile dict"));
}

#[test]
fn config_becomes_a_profile_and_back() {
    let config = HarnessProfileConfig {
        system_prompt_suffix: Some("S".into()),
        excluded_tools: set(&["grep"]),
        ..Default::default()
    };
    let profile = config.to_harness_profile();
    assert_eq!(profile.system_prompt_suffix.as_deref(), Some("S"));
    assert_eq!(HarnessProfileConfig::from_harness_profile(&profile).unwrap(), config);

    let with_middleware =
        HarnessProfile { extra_middleware: vec![Arc::new(Named("X"))], ..Default::default() };
    assert!(HarnessProfileConfig::from_harness_profile(&with_middleware).is_err());
}

// --- Validation --------------------------------------------------------------

#[test]
fn excluded_middleware_names_follow_python_grammar() {
    for bad in ["", "  ", "pkg:Name", "_Private"] {
        let profile = HarnessProfile { excluded_middleware: set(&[bad]), ..Default::default() };
        assert!(profile.validate().is_err(), "{bad:?}");
    }
    for scaffolding in REQUIRED_MIDDLEWARE_NAMES {
        let profile =
            HarnessProfile { excluded_middleware: set(&[scaffolding]), ..Default::default() };
        let error = message(profile.validate().unwrap_err());
        assert!(error.contains(scaffolding), "{error}");
    }
    let fine =
        HarnessProfile { excluded_middleware: set(&["AnyCustomName"]), ..Default::default() };
    fine.validate().unwrap();
    validate_excluded_middleware_config(&fine).unwrap();
}

#[test]
fn static_and_factory_middleware_are_exclusive() {
    let factory: ExtraMiddlewareFactory = Arc::new(Vec::new);
    let profile = HarnessProfile {
        extra_middleware: vec![Arc::new(Named("A"))],
        extra_middleware_factory: Some(factory),
        ..Default::default()
    };
    assert!(profile.validate().is_err());
}

#[test]
fn profile_keys_are_checked() {
    validate_profile_key("openai").unwrap();
    validate_profile_key("openai:gpt-5").unwrap();
    // Only the first colon separates; the model may contain more.
    validate_profile_key("ollama:glm-5.2:cloud").unwrap();
    validate_profile_key("a:b:").unwrap();
    for bad in ["", " ", ":model", "provider:", " a:b", "a :b", "a: b"] {
        assert!(validate_profile_key(bad).is_err(), "{bad:?}");
    }
}

// --- Prompts and merging -----------------------------------------------------

#[test]
fn prompt_is_base_then_suffix() {
    let profile = HarnessProfile { system_prompt_suffix: Some("S".into()), ..Default::default() };
    assert_eq!(apply_profile_prompt(&profile, "B"), "B\n\nS");
    let profile = HarnessProfile {
        base_system_prompt: Some("OWN".into()),
        system_prompt_suffix: Some("S".into()),
        ..Default::default()
    };
    assert_eq!(apply_profile_prompt(&profile, "B"), "OWN\n\nS");
    assert_eq!(apply_profile_prompt(&HarnessProfile::default(), "B"), "B");
}

#[test]
fn merge_overrides_scalars_and_unions_sets() {
    let base = HarnessProfile {
        base_system_prompt: Some("B1".into()),
        system_prompt_suffix: Some("S1".into()),
        tool_description_overrides: map(&[("ls", "one"), ("grep", "g")]),
        excluded_tools: set(&["a"]),
        excluded_middleware: set(&["M1"]),
        general_purpose_subagent: GeneralPurposeSubAgent {
            enabled: Some(true),
            description: Some("D".into()),
            system_prompt: None,
        },
        ..Default::default()
    };
    let over = HarnessProfile {
        system_prompt_suffix: Some("S2".into()),
        tool_description_overrides: map(&[("ls", "two")]),
        excluded_tools: set(&["b"]),
        excluded_middleware: set(&["M2"]),
        general_purpose_subagent: GeneralPurposeSubAgent {
            system_prompt: Some("P".into()),
            ..Default::default()
        },
        ..Default::default()
    };
    let merged = merge_profiles(&base, &over);
    assert_eq!(merged.base_system_prompt.as_deref(), Some("B1"));
    assert_eq!(merged.system_prompt_suffix.as_deref(), Some("S2"));
    assert_eq!(merged.tool_description_overrides, map(&[("grep", "g"), ("ls", "two")]));
    assert_eq!(merged.excluded_tools, set(&["a", "b"]));
    assert_eq!(merged.excluded_middleware, set(&["M1", "M2"]));
    assert_eq!(merged.general_purpose_subagent.enabled, Some(true));
    assert_eq!(merged.general_purpose_subagent.description.as_deref(), Some("D"));
    assert_eq!(merged.general_purpose_subagent.system_prompt.as_deref(), Some("P"));
}

#[test]
fn merge_combines_extra_middleware_by_name() {
    let base = HarnessProfile {
        extra_middleware: vec![Arc::new(Named("A")), Arc::new(Named("B"))],
        ..Default::default()
    };
    let over = HarnessProfile {
        extra_middleware: vec![Arc::new(Named("B")), Arc::new(Named("C"))],
        ..Default::default()
    };
    let merged = merge_profiles(&base, &over);
    assert_eq!(names(&merged.materialize_extra_middleware()), ["A", "B", "C"]);

    // One side only: taken as it is.
    let merged = merge_profiles(&base, &HarnessProfile::default());
    assert_eq!(names(&merged.materialize_extra_middleware()), ["A", "B"]);
}

#[test]
fn factories_run_at_every_materialization() {
    let count = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&count);
    let factory: ExtraMiddlewareFactory = Arc::new(move || {
        counter.fetch_add(1, Ordering::SeqCst);
        vec![Arc::new(Named("F")) as Arc<dyn Middleware>]
    });
    let profile = HarnessProfile { extra_middleware_factory: Some(factory), ..Default::default() };
    assert_eq!(names(&profile.materialize_extra_middleware()), ["F"]);
    let _ = profile.materialize_extra_middleware();
    assert_eq!(count.load(Ordering::SeqCst), 2);
}

// --- Registry ----------------------------------------------------------------

#[test]
fn registry_merges_provider_and_model_profiles() {
    register_harness_profile(
        "reg-p",
        HarnessProfile {
            system_prompt_suffix: Some("P".into()),
            excluded_tools: set(&["x"]),
            ..Default::default()
        },
    )
    .unwrap();
    register_harness_profile(
        "reg-p:m",
        HarnessProfile { base_system_prompt: Some("M".into()), ..Default::default() },
    )
    .unwrap();
    let exact = get_harness_profile("reg-p:m").unwrap();
    assert_eq!(exact.base_system_prompt.as_deref(), Some("M"));
    assert_eq!(exact.system_prompt_suffix.as_deref(), Some("P"));
    assert_eq!(exact.excluded_tools, set(&["x"]));
    let provider = get_harness_profile("reg-p:other").unwrap();
    assert_eq!(provider.base_system_prompt, None);
    assert!(get_harness_profile("reg-none:m").is_none());
    assert!(get_harness_profile("").is_none());

    // Registering again layers over the old profile.
    register_harness_profile(
        "reg-p",
        HarnessProfile { excluded_tools: set(&["y"]), ..Default::default() },
    )
    .unwrap();
    assert_eq!(get_harness_profile("reg-p").unwrap().excluded_tools, set(&["x", "y"]));

    assert!(register_harness_profile(":bad", HarnessProfile::default()).is_err());
    let invalid = HarnessProfile { excluded_middleware: set(&["_x"]), ..Default::default() };
    assert!(register_harness_profile("reg-bad", invalid).is_err());
}

#[test]
fn registry_takes_configs() {
    let config =
        HarnessProfileConfig { system_prompt_suffix: Some("CFG".into()), ..Default::default() };
    register_harness_profile_config("reg-cfg", &config).unwrap();
    assert_eq!(
        get_harness_profile("reg-cfg:x").unwrap().system_prompt_suffix.as_deref(),
        Some("CFG")
    );
}

#[test]
fn models_find_their_profile_by_provider_and_name() {
    register_harness_profile(
        "reg-model",
        HarnessProfile { system_prompt_suffix: Some("PROVIDER".into()), ..Default::default() },
    )
    .unwrap();
    register_harness_profile(
        "reg-model:exact",
        HarnessProfile { base_system_prompt: Some("EXACT".into()), ..Default::default() },
    )
    .unwrap();
    let model = Wrapped::new(fake(vec![])).named("reg-model", "exact");
    let profile = harness_profile_for_model(&model, None);
    assert_eq!(profile.base_system_prompt.as_deref(), Some("EXACT"));
    assert_eq!(profile.system_prompt_suffix.as_deref(), Some("PROVIDER"));
    assert_eq!(harness_profile_for(&model), profile);

    // The spec the model was built from wins.
    let other = Wrapped::new(fake(vec![])).named("unknown", "thing");
    let from_spec = harness_profile_for_model(&other, Some("reg-model:exact"));
    assert_eq!(from_spec.base_system_prompt.as_deref(), Some("EXACT"));
    assert_eq!(harness_profile_for_model(&other, None), HarnessProfile::default());
}

// --- Provider profiles -------------------------------------------------------

#[test]
fn provider_profiles_layer_kwargs() {
    let mut init = Map::new();
    init.insert("temperature".into(), json!(0.1));
    init.insert("a".into(), json!("profile"));
    let factory: InitKwargsFactory = Arc::new(|| {
        let mut made = Map::new();
        made.insert("a".into(), json!("factory"));
        Ok(made)
    });
    register_provider_profile(
        "prov-x",
        ProviderProfile {
            init_kwargs: init,
            init_kwargs_factory: Some(factory),
            ..Default::default()
        },
    )
    .unwrap();
    let mut given = Map::new();
    given.insert("temperature".into(), json!(0.9));
    let kwargs = apply_provider_profile("prov-x:m", Some(&given), true).unwrap();
    assert_eq!(kwargs["temperature"], json!(0.9));
    assert_eq!(kwargs["a"], json!("factory"));
    assert_eq!(apply_provider_profile("prov-none:m", Some(&given), true).unwrap(), given);
}

#[test]
fn provider_pre_init_runs_and_chains() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let (first, second) = (Arc::clone(&seen), Arc::clone(&seen));
    let one: PreInit = Arc::new(move |spec: &str| {
        first.lock().unwrap().push(format!("1:{spec}"));
        Ok(())
    });
    let two: PreInit = Arc::new(move |spec: &str| {
        second.lock().unwrap().push(format!("2:{spec}"));
        Ok(())
    });
    register_provider_profile(
        "prov-pre",
        ProviderProfile { pre_init: Some(one), ..Default::default() },
    )
    .unwrap();
    register_provider_profile(
        "prov-pre",
        ProviderProfile { pre_init: Some(two), ..Default::default() },
    )
    .unwrap();
    apply_provider_profile("prov-pre:m", None, true).unwrap();
    assert_eq!(*seen.lock().unwrap(), ["1:prov-pre:m", "2:prov-pre:m"]);
    apply_provider_profile("prov-pre:m", None, false).unwrap();
    assert_eq!(seen.lock().unwrap().len(), 2);

    let failing: PreInit = Arc::new(|_: &str| Err(Error::Config("nope".into())));
    register_provider_profile(
        "prov-fail",
        ProviderProfile { pre_init: Some(failing), ..Default::default() },
    )
    .unwrap();
    assert!(apply_provider_profile("prov-fail:m", None, true).is_err());
}

#[test]
fn merged_provider_factories_chain() {
    let a: InitKwargsFactory =
        Arc::new(|| Ok(Map::from_iter([("k".into(), json!(1)), ("a".into(), json!(1))])));
    let b: InitKwargsFactory = Arc::new(|| Ok(Map::from_iter([("k".into(), json!(2))])));
    let merged = merge_provider_profiles(
        &ProviderProfile { init_kwargs_factory: Some(a), ..Default::default() },
        &ProviderProfile { init_kwargs_factory: Some(b), ..Default::default() },
    );
    let made = (merged.init_kwargs_factory.unwrap())().unwrap();
    assert_eq!(made["k"], json!(2));
    assert_eq!(made["a"], json!(1));
}

#[test]
fn built_in_provider_profiles() {
    let openai = apply_provider_profile("openai:gpt-5", None, true).unwrap();
    assert_eq!(openai["use_responses_api"], json!(true));
    let nvidia = apply_provider_profile("nvidia:any", None, true).unwrap();
    assert_eq!(nvidia["default_headers"], json!({NVIDIA_BILLING_ORIGIN_HEADER: NVIDIA_APP_ORIGIN}));
    let openrouter = apply_provider_profile("openrouter:x/y", None, true).unwrap();
    if std::env::var_os("OPENROUTER_APP_URL").is_none() {
        assert_eq!(openrouter["app_url"], json!(OPENROUTER_APP_URL));
    }
    if std::env::var_os("OPENROUTER_APP_TITLE").is_none() {
        assert_eq!(openrouter["app_title"], json!(OPENROUTER_APP_TITLE));
    }
    check_openrouter_version().unwrap();
}

#[test]
fn bedrock_specs_are_recognized() {
    assert!(is_bedrock_spec("bedrock:anthropic.claude"));
    assert!(is_bedrock_spec("bedrock_converse:x"));
    assert!(!is_bedrock_spec("anthropic:claude"));
    let model = Wrapped::new(fake(vec![])).named("anthropic", "claude-x");
    assert!(model_matches_spec(&model, "anthropic:claude-x"));
    assert!(!model_matches_spec(&model, "anthropic:claude-y"));
    assert_eq!(get_model_identifier(&model).as_deref(), Some("claude-x"));
    assert_eq!(get_model_provider(&model).as_deref(), Some("anthropic"));
}

// --- Built-in harness profiles -----------------------------------------------

#[test]
fn anthropic_profiles_share_the_universal_guidance() {
    let sonnet = get_harness_profile("anthropic:claude-sonnet-4-6").unwrap();
    let haiku = get_harness_profile("anthropic:claude-haiku-4-5").unwrap();
    let opus = get_harness_profile("anthropic:claude-opus-4-7").unwrap();
    let universal = sonnet.system_prompt_suffix.clone().unwrap();
    assert!(universal.starts_with("<use_parallel_tool_calls>"));
    assert_eq!(haiku.system_prompt_suffix, sonnet.system_prompt_suffix);
    let opus_suffix = opus.system_prompt_suffix.unwrap();
    assert!(opus_suffix.starts_with(&universal) && opus_suffix.len() > universal.len());
    assert!(get_harness_profile("anthropic:claude-unknown").is_none());
}

#[test]
fn codex_profiles_add_todo_middleware() {
    for spec in CODEX_MODEL_SPECS {
        let profile = get_harness_profile(spec).unwrap();
        assert!(profile.system_prompt_suffix.is_some(), "{spec}");
        assert_eq!(names(&profile.materialize_extra_middleware()), ["TodoListMiddleware"]);
    }
}

#[test]
fn selective_delegation_profiles_rewrite_the_task_tool() {
    for spec in ["openai:gpt-6.1-sol", "fireworks:accounts/fireworks/models/kimi-k3p1-pro"] {
        let profile = get_harness_profile(spec).unwrap();
        assert!(profile.tool_description_overrides.contains_key("task"), "{spec}");
        assert!(profile.general_purpose_subagent.description.is_some(), "{spec}");
    }
}

#[test]
fn nemotron_profile_has_its_middleware_in_order() {
    for spec in NEMOTRON_ULTRA_MODEL_SPECS {
        let profile = get_harness_profile(spec).unwrap();
        assert!(profile.system_prompt_suffix.as_deref().unwrap().starts_with("<approach>\n"));
        assert!(profile.tool_description_overrides.contains_key("read_file"));
    }
    let profile = get_harness_profile(NEMOTRON_ULTRA_MODEL_SPECS[0]).unwrap();
    assert_eq!(
        names(&profile.materialize_extra_middleware()),
        [
            "NemotronProgressBudgetMiddleware",
            "NemotronPolicyNudgeMiddleware",
            "NemotronToolCallShim",
            "ReadFileContinuationNoticeMiddleware",
            "ToolRetryMiddleware",
            "ModelRateLimitRetryMiddleware",
            "ChatNVIDIAMessageCompatibilityMiddleware",
            "NemotronReasoningTagCleanupMiddleware",
            "NemotronTextToolCallParser",
            "FollowupDisciplineMiddleware",
            "EntityResolutionGuardMiddleware",
            "FinalAnswerGuardMiddleware",
        ]
    );
}

// --- Excluded middleware -----------------------------------------------------

#[test]
fn excluded_middleware_is_removed_by_name_and_recorded() {
    let profile = HarnessProfile { excluded_middleware: set(&["B", "Z"]), ..Default::default() };
    let stack: Vec<Arc<dyn Middleware>> =
        vec![Arc::new(Named("A")), Arc::new(Named("B")), Arc::new(Named("C"))];
    let mut matched = BTreeSet::new();
    let kept = apply_excluded_middleware(stack, &profile, Some(&mut matched));
    assert_eq!(names(&kept), ["A", "C"]);
    assert_eq!(matched, set(&["B"]));
    let error = message(
        verify_excluded_middleware_coverage(&profile.excluded_middleware, &matched).unwrap_err(),
    );
    assert!(error.contains("'Z'"), "{error}");
    verify_excluded_middleware_coverage(&set(&["B"]), &matched).unwrap();
}

// --- Tool descriptions -------------------------------------------------------

#[derive(Deserialize, JsonSchema)]
struct Text {
    text: String,
}

fn echo() -> Arc<dyn AgentTool> {
    let tool = FnTool::new("echo", "Repeats.", |x: Text| async move { Ok(x.text) }).unwrap();
    Arc::new(PlainTool::new(Arc::new(tool)))
}

#[test]
fn tool_descriptions_are_overridden() {
    let tools = vec![echo()];
    let renamed = apply_tool_description_overrides(&tools, &map(&[("echo", "Echoes back.")]));
    assert_eq!(renamed[0].definition().description, "Echoes back.");
    assert_eq!(renamed[0].definition().name, "echo");
    let same = apply_tool_description_overrides(&tools, &map(&[("other", "x")]));
    assert_eq!(same[0].definition().description, "Repeats.");
}

struct WithTools(Vec<Arc<dyn AgentTool>>);

#[async_trait]
impl Middleware for WithTools {
    fn name(&self) -> String {
        "WithTools".into()
    }

    fn tools(&self) -> langchain::Result<Vec<Arc<dyn AgentTool>>> {
        Ok(self.0.clone())
    }
}

#[test]
fn middleware_tools_are_redescribed() {
    let wrapped = with_tool_descriptions(
        Arc::new(WithTools(vec![echo()])),
        &map(&[("echo", "Echoes back.")]),
    );
    assert_eq!(wrapped.name(), "WithTools");
    assert_eq!(wrapped.tools().unwrap()[0].definition().description, "Echoes back.");
}

// --- Nemotron middleware -----------------------------------------------------

#[tokio::test]
async fn text_tool_calls_become_real_calls() {
    let reply = AiMessage::new(
        "Let me look.<function=echo><parameter name=text>hi</parameter></function></tool_call>",
    );
    let model = fake(vec![Ok(reply), says("done")]);
    let agent = Agent::builder(model.clone())
        .agent_tool(echo())
        .middleware(NemotronTextToolCallParser)
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    let Message::Ai(first) = &outcome.state.messages[1] else { panic!() };
    let calls: Vec<&ToolCall> = first.tool_calls().collect();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "echo");
    assert_eq!(calls[0].args, json!({"text": "hi"}));
    assert_eq!(first.text(), "Let me look.");
    assert_eq!(results(&outcome.state.messages), ["hi"]);
}

#[tokio::test]
async fn json_tool_calls_and_unknown_tools() {
    let reply = AiMessage::new(r#"{"tool": "echo", "args": {"text": "j"}}"#);
    let model = fake(vec![Ok(reply), says("done")]);
    let agent = Agent::builder(model)
        .agent_tool(echo())
        .middleware(NemotronTextToolCallParser)
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!(results(&outcome.state.messages), ["j"]);

    let reply = AiMessage::new("<function=missing><parameter=text>x</parameter></function>");
    let model = fake(vec![Ok(reply)]);
    let agent = Agent::builder(model)
        .agent_tool(echo())
        .middleware(NemotronTextToolCallParser)
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert!(outcome.state.last_reply().unwrap().text().contains("<function=missing>"));
}

#[tokio::test]
async fn think_blocks_move_to_reasoning_content() {
    let model = fake(vec![says("<think>pondering</think>Answer.")]);
    let agent = Agent::builder(model).middleware(NemotronReasoningTagCleanup).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    let reply = outcome.state.last_reply().unwrap();
    assert_eq!(reply.text(), "Answer.");
    assert_eq!(reply.additional_kwargs["reasoning_content"], json!("pondering"));
}

/// Records the messages each model call sees.
struct Seen(Arc<Mutex<Vec<Vec<Message>>>>);

#[async_trait]
impl Middleware for Seen {
    fn name(&self) -> String {
        "Seen".into()
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> langchain::Result<AiMessage> {
        self.0.lock().unwrap().push(request.chat.messages.clone());
        next.run(request).await
    }
}

#[tokio::test]
async fn nvidia_compatibility_fills_additional_kwargs() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let model = fake(vec![calls(&[("echo", json!({"text": "a"}))]), says("done")]);
    let agent = Agent::builder(model)
        .agent_tool(echo())
        .middleware(ChatNvidiaMessageCompatibility)
        .middleware(Seen(Arc::clone(&seen)))
        .build()
        .unwrap();
    let _ = agent.run("go").await.unwrap();
    let seen = seen.lock().unwrap();
    let second = &seen[1];
    let Some(Message::Ai(reply)) = second.iter().find(|m| matches!(m, Message::Ai(_))) else {
        panic!()
    };
    let openai = &reply.additional_kwargs["tool_calls"][0];
    assert_eq!(openai["function"]["name"], json!("echo"));
    assert_eq!(openai["function"]["arguments"], json!(r#"{"text": "a"}"#));
    let Some(Message::Tool(result)) = second.iter().find(|m| matches!(m, Message::Tool(_))) else {
        panic!()
    };
    assert_eq!(result.additional_kwargs["name"], json!("echo"));
}

#[tokio::test]
async fn progress_budget_stops_repeated_calls() {
    let again = || calls(&[("echo", json!({"text": "same"}))]);
    let model = fake(vec![again(), again(), again(), says("never")]);
    let agent = Agent::builder(model)
        .agent_tool(echo())
        .middleware(NemotronProgressBudget::default())
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    let reply = outcome.state.last_reply().unwrap();
    assert_eq!(reply.name.as_deref(), Some("nemotron_progress_budget"));
    assert!(reply.text().starts_with("Using the tool results gathered so far:\n- echo: same"));
    assert_eq!(
        reply.response_metadata["nemotron_progress_budget_reason"],
        json!("3 repeated identical tool calls")
    );
}

#[tokio::test]
async fn final_answer_guard_asks_for_the_concrete_result_once() {
    #[derive(Deserialize, JsonSchema)]
    struct Ticket {
        title: String,
    }
    let create = FnTool::new("create_ticket", "Creates.", |t: Ticket| async move {
        Ok(format!("created {}", t.title))
    })
    .unwrap();
    let model = fake(vec![
        calls(&[("create_ticket", json!({"title": "Fix login v2.1.0"}))]),
        says("Done."),
        says("Created ticket 'Fix login v2.1.0'."),
    ]);
    let agent =
        Agent::builder(model.clone()).tool(create).middleware(FinalAnswerGuard).build().unwrap();
    let outcome = agent.run("make a ticket").await.unwrap();
    for m in &outcome.state.messages {
        eprintln!("DBG {m:?}");
    }
    eprintln!("DBG data {:?}", outcome.state.data);
    assert_eq!(outcome.state.last_reply().unwrap().text(), "Created ticket 'Fix login v2.1.0'.");
    let nudge = outcome
        .state
        .messages
        .iter()
        .find(|m| m.name() == Some("nemotron_final_answer_guard"))
        .unwrap();
    assert!(nudge.text().contains("v2.1.0, Fix login v2.1.0"), "{}", nudge.text());
}

#[tokio::test]
async fn followup_discipline_rewrites_redundant_schedule_questions() {
    let model = fake(vec![says("What time should I send it?"), says("Which channel?")]);
    let agent = Agent::builder(model).middleware(FollowupDiscipline).build().unwrap();
    let outcome = agent.run("Send me a daily summary at 9am").await.unwrap();
    assert_eq!(outcome.state.last_reply().unwrap().text(), "Which channel?");
    assert!(outcome.state.messages.iter().any(|m| m.name() == Some("nemotron_followup_guard")));
}

#[tokio::test]
async fn tool_call_shim_fixes_file_arguments() {
    #[derive(Deserialize, JsonSchema)]
    struct Read {
        file_path: String,
        limit: i64,
    }
    let read = FnTool::new("read_file", "Reads.", |r: Read| async move {
        Ok(format!("{}:{}", r.file_path, r.limit))
    })
    .unwrap();
    let model = fake(vec![calls(&[("read_file", json!({"path": "/a.txt"}))]), says("ok")]);
    let agent = Agent::builder(model).tool(read).middleware(NemotronToolCallShim).build().unwrap();
    let outcome = agent.run("read it").await.unwrap();
    assert_eq!(results(&outcome.state.messages), ["/a.txt:500"]);
}

#[tokio::test]
async fn read_file_continuation_notice_on_a_full_page() {
    #[derive(Deserialize, JsonSchema)]
    struct Read {
        #[allow(dead_code)]
        file_path: String,
    }
    let read = FnTool::new("read_file", "Reads.", |_: Read| async move {
        Ok("     1\ta\n     2\tb".to_owned())
    })
    .unwrap();
    let model = fake(vec![
        calls(&[("read_file", json!({"file_path": "/a", "limit": 2, "offset": 4}))]),
        says("ok"),
    ]);
    let agent =
        Agent::builder(model).tool(read).middleware(ReadFileContinuationNotice).build().unwrap();
    let outcome = agent.run("read").await.unwrap();
    let text = &results(&outcome.state.messages)[0];
    assert!(text.contains("call read_file again with offset=6"), "{text}");
}

#[tokio::test]
async fn rate_limits_are_retried() {
    let model = fake(vec![
        Err(Error::Provider {
            provider: "nvidia".into(),
            status: Some(429),
            message: "slow down".into(),
            retryable: true,
            retry_after: None,
        }),
        says("ok"),
    ]);
    let agent = Agent::builder(model)
        .middleware(ModelRateLimitRetry::new(vec![std::time::Duration::ZERO]))
        .build()
        .unwrap();
    assert_eq!(agent.run("go").await.unwrap().state.last_reply().unwrap().text(), "ok");
}

#[test]
fn nemotron_policy_nudge_name() {
    assert_eq!(NemotronPolicyNudge.name(), "NemotronPolicyNudgeMiddleware");
    assert_eq!(EntityResolutionGuard.name(), "EntityResolutionGuardMiddleware");
    let _ = ContentBlock::text("");
}
