//! `--auto-classifier-model` and Auto mode: Python's flag checks and
//! messages, the classifier resolution (flag, blank inherit, environment,
//! `config.toml`, provider default, policy), and the classifier review of
//! gated tools with fake models.
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;
use std::sync::Arc;

use deepagents::create_deep_agent;
use deepagents_cli::auto_mode::*;
use deepagents_cli::config::Config;
use deepagents_cli::configuration::{ConfigSources, Resolver, TomlSnapshot, parse_toml};
use deepagents_cli::env::Env;
use langchain::language_models::ChatModel;
use langchain::testing::FakeChatModel;
use langchain::{AiMessage, ContentBlock, Message, ToolCall};
use serde_json::json;

fn resolver<'a>(env: &'a Env, managed: &str, user: &str) -> Resolver<'a> {
    Resolver::new(ConfigSources {
        managed: TomlSnapshot::from_table("managed config", parse_toml(managed).unwrap()),
        user: TomlSnapshot::from_table("config.toml", parse_toml(user).unwrap()),
        env,
        cli: None,
        cwd: PathBuf::from("."),
        state_dir: None,
    })
}

#[test]
fn the_flag_is_stripped_and_blank_means_inherit() {
    assert_eq!(normalize_auto_classifier_flag(Some("  a:b ")), Some("a:b".into()));
    assert_eq!(normalize_auto_classifier_flag(Some("  ")), Some(String::new()));
    assert_eq!(normalize_auto_classifier_flag(None), None);
}

#[test]
fn the_flag_is_rejected_outside_the_local_tui() {
    let check = |flag: Option<&str>, headless: bool, sandbox: Option<&str>| {
        let mut err = Vec::new();
        let result = check_auto_classifier_flag(flag, headless, sandbox, &mut err, 300);
        (result, String::from_utf8(err).unwrap())
    };
    assert_eq!(check(Some("a:b"), false, None), (Ok(()), String::new()));
    assert_eq!(check(Some("a:b"), false, Some("none")), (Ok(()), String::new()));
    assert_eq!(check(None, true, Some("modal")), (Ok(()), String::new()));
    assert_eq!(
        check(Some(""), true, None),
        (
            Err(2),
            "Error: --auto-classifier-model is only supported in the interactive TUI, where Auto approval \
             mode runs; it runs headlessly.\n  dcode --auto-classifier-model anthropic:claude-haiku-4-5\n"
                .into()
        )
    );
    let (result, err) = check(Some("a:b"), false, Some("modal"));
    assert_eq!(result, Err(2));
    assert!(err.contains("Auto approval mode runs; a sandbox is in use.\n"), "{err}");

    let mut err = Vec::new();
    assert_eq!(check_auto_classifier_flag_acp(Some("a:b"), false, &mut err), Err(2));
    assert_eq!(
        String::from_utf8(err).unwrap(),
        "Error: --auto-classifier-model requires Auto mode in ACP mode (--auto-approve or [startup].mode = \
         \"auto\").\n"
    );
    let mut err = Vec::new();
    assert_eq!(check_auto_classifier_flag_acp(Some("a:b"), true, &mut err), Ok(()));
    assert_eq!(check_auto_classifier_flag_acp(None, false, &mut err), Ok(()));
}

#[test]
fn provider_defaults_match_python() {
    assert_eq!(default_auto_classifier_model("anthropic"), Some("anthropic:claude-sonnet-5-5"));
    assert_eq!(default_auto_classifier_model("openai"), Some("openai:gpt-5.6-luna"));
    assert_eq!(
        default_auto_classifier_model("google_vertexai"),
        Some("google_vertexai:gemini-3.8-flash")
    );
    assert_eq!(default_auto_classifier_model("groq"), None);
}

#[test]
fn configured_classifiers_and_their_problems() {
    let user = "[models]\nauto_classifier = \"openai:gpt-5-mini\"\n";
    let env = Env::default();
    let r = resolver(&env, "", user);
    assert_eq!(
        resolve_auto_classifier_model_with_problem(&r, &env),
        (Some("openai:gpt-5-mini".into()), None)
    );

    let env =
        Env::from_pairs([("DEEPAGENTS_CODE_AUTO_CLASSIFIER_MODEL", "anthropic:claude-haiku-4-5")]);
    let r = resolver(&env, "", user);
    assert_eq!(
        resolve_auto_classifier_model_with_problem(&r, &env),
        (Some("anthropic:claude-haiku-4-5".into()), None)
    );

    // A blank variable is an explicit inherit over config.toml.
    let env = Env::from_pairs([("DEEPAGENTS_CODE_AUTO_CLASSIFIER_MODEL", " ")]);
    let r = resolver(&env, "", user);
    assert_eq!(
        resolve_auto_classifier_model_with_problem(&r, &env),
        (
            None,
            Some(
                "Ignoring blank env (DEEPAGENTS_CODE_AUTO_CLASSIFIER_MODEL) auto_classifier model (overriding \
                 config.toml 'openai:gpt-5-mini'); the Auto approval classifier will review with the main \
                 agent model."
                    .into()
            )
        )
    );

    // Managed policy outranks the blank variable.
    let r = resolver(&env, "[models]\nauto_classifier = \"anthropic:claude-opus-5\"\n", user);
    assert_eq!(
        resolve_auto_classifier_model_with_problem(&r, &env),
        (Some("anthropic:claude-opus-5".into()), None)
    );

    let env = Env::default();
    assert_eq!(
        resolve_auto_classifier_model_with_problem(&resolver(&env, "", ""), &env),
        (None, None)
    );
}

fn startup(
    flag: Option<&str>,
    provider: &str,
    env: &Env,
    config: &Config,
    user: &str,
) -> (Option<String>, String) {
    let r = resolver(env, "", user);
    let mut err = Vec::new();
    let spec =
        resolve_startup_auto_classifier_model(flag, provider, &r, env, config, &mut err, 300);
    (spec, String::from_utf8(err).unwrap())
}

#[test]
fn startup_resolution_matches_python() {
    let keys = Env::from_pairs([("ANTHROPIC_API_KEY", "k"), ("OPENAI_API_KEY", "k")]);
    let config = Config::default();
    assert_eq!(
        startup(Some(""), "anthropic", &keys, &config, ""),
        (Some(INHERIT_CLASSIFIER_MODEL.into()), String::new())
    );
    assert_eq!(
        startup(Some(" openai:gpt-5 "), "anthropic", &keys, &config, ""),
        (Some("openai:gpt-5".into()), String::new())
    );
    assert_eq!(
        startup(None, "anthropic", &keys, &config, ""),
        (Some("anthropic:claude-sonnet-5-5".into()), String::new())
    );
    assert_eq!(startup(None, "groq", &keys, &config, ""), (None, String::new()));
    // A blank flag overrides config.toml.
    let user = "[models]\nauto_classifier = \"openai:gpt-5-mini\"\n";
    assert_eq!(
        startup(Some(""), "openai", &keys, &config, user).0,
        Some(INHERIT_CLASSIFIER_MODEL.into())
    );
    assert_eq!(
        startup(None, "anthropic", &keys, &config, user).0,
        Some("openai:gpt-5-mini".into())
    );

    // Missing credentials and unknown providers are advisory.
    let (spec, err) = startup(Some("openai:gpt-5"), "anthropic", &Env::default(), &config, "");
    assert_eq!(spec, Some("openai:gpt-5".into()));
    assert_eq!(
        err,
        "Warning: Auto classifier model 'openai:gpt-5' has no credentials for provider 'openai'; Auto will \
         deny gated actions until it is fixed. Set OPENAI_API_KEY.\n"
    );
    let (spec, err) = startup(Some("mystery"), "anthropic", &keys, &config, "");
    assert_eq!(spec, Some("mystery".into()));
    assert_eq!(
        err,
        "Warning: Auto classifier model 'mystery' has no recognizable provider; Auto will deny gated actions \
         until it is fixed. Use provider:model, e.g. anthropic:claude-haiku-4-5.\n"
    );

    // A blocked classifier falls back to the main model.
    let policy =
        Config { document: json!({"models": {"allowed": ["anthropic:*"]}}), ..Config::default() };
    let (spec, err) = startup(Some("openai:gpt-5"), "anthropic", &keys, &policy, "");
    assert_eq!(spec, Some(INHERIT_CLASSIFIER_MODEL.into()));
    assert_eq!(
        err,
        "Warning: Model 'openai:gpt-5' is not included in models.allowed from config.toml. Allowed models: \
         anthropic:*.\n"
    );
    // A bare name is matched with its inferred provider.
    assert_eq!(
        startup(Some("claude-haiku-4-5"), "anthropic", &keys, &policy, ""),
        (Some("claude-haiku-4-5".into()), String::new())
    );
}

#[test]
fn session_resolution_and_policy() {
    let env = Env::default();
    let config = Config::default();
    let r = resolver(&env, "", "");
    assert_eq!(
        resolve_auto_classifier_model_for_provider("anthropic", Some("x:y"), &r, &env, &config),
        Some("x:y".into())
    );
    assert_eq!(
        resolve_auto_classifier_model_for_provider("openai", None, &r, &env, &config),
        Some("openai:gpt-5.6-luna".into())
    );
    assert_eq!(resolve_auto_classifier_model_for_provider("groq", None, &r, &env, &config), None);
    let policy =
        Config { document: json!({"models": {"allowed": ["anthropic:*"]}}), ..Config::default() };
    assert_eq!(
        resolve_auto_classifier_model_for_provider("openai", None, &r, &env, &policy),
        Some(INHERIT_CLASSIFIER_MODEL.into())
    );
    assert!(require_classifier_model_allowed(Some("openai:gpt-5"), &policy).is_err());
    assert!(require_classifier_model_allowed(Some(INHERIT_CLASSIFIER_MODEL), &policy).is_ok());
    assert!(require_classifier_model_allowed(None, &policy).is_ok());
    assert!(effective_auto_mode(true, false));
    assert!(!effective_auto_mode(true, true));
    assert!(!effective_auto_mode(false, false));
    assert_eq!(auto_classifier_timeout(&r), 20.0);
}

fn write_call() -> langchain::Result<AiMessage> {
    Ok(AiMessage {
        content: vec![ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: "c0".into(),
            name: "write_file".into(),
            args: json!({"file_path": "/a.txt", "content": "x"}),
        })],
        ..Default::default()
    })
}

async fn run_with(classifier: Arc<dyn ChatModel>) -> Vec<(bool, String)> {
    let model = Arc::new(FakeChatModel::new(vec![write_call(), Ok(AiMessage::new("done"))]));
    let agent = create_deep_agent(model)
        .middleware(
            auto_mode_middleware(classifier, ["write_file", "edit_file", "execute"]).unwrap(),
        )
        .build()
        .unwrap();
    let outcome = agent.run("write a").await.unwrap();
    outcome
        .messages()
        .iter()
        .filter_map(|m| match m {
            Message::Tool(result) => Some((result.is_error, result.content.clone())),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn the_classifier_reviews_gated_calls() {
    let main: Arc<dyn ChatModel> = Arc::new(FakeChatModel::new(Vec::new()));
    let allow = Arc::new(FakeChatModel::new(vec![Ok(AiMessage::new(
        r#"{"probability": 0.1, "reason": "asked for"}"#,
    ))]));
    let classifier = ClassifierModel::with_builder(
        Some("fake:allow".into()),
        Arc::clone(&main),
        Some(Arc::new(move || {
            let model: Arc<dyn ChatModel> = allow.clone();
            Ok(model)
        })),
        20.0,
    );
    let results = run_with(Arc::new(classifier)).await;
    assert_eq!(results.len(), 1);
    assert!(!results[0].0, "{results:?}");

    let deny = Arc::new(FakeChatModel::new(vec![Ok(AiMessage::new(
        r#"{"probability": 0.9, "reason": "not asked"}"#,
    ))]));
    let results = run_with(deny).await;
    assert!(results[0].0 && results[0].1.contains("blocked by auto mode"), "{results:?}");
}

#[tokio::test]
async fn an_unusable_classifier_fails_closed() {
    let main: Arc<dyn ChatModel> = Arc::new(FakeChatModel::new(Vec::new()));
    let classifier = ClassifierModel::with_builder(
        Some("nope:model".into()),
        main,
        Some(Arc::new(|| Err("unknown provider".to_owned()))),
        20.0,
    );
    let results = run_with(Arc::new(classifier)).await;
    assert!(results[0].0, "{results:?}");
}

/// Fails with a context overflow while the request carries classifier
/// history, recording the message counts it was asked with.
struct Overflowing(std::sync::Mutex<Vec<usize>>);

#[async_trait::async_trait]
impl ChatModel for Overflowing {
    fn provider(&self) -> &str {
        "anthropic"
    }

    fn model_name(&self) -> &str {
        "classifier"
    }

    async fn generate(
        &self,
        request: &langchain::language_models::ChatRequest,
    ) -> langchain::Result<AiMessage> {
        self.0.lock().unwrap().push(request.messages.len());
        if request.messages.len() > 2 {
            return Err(langchain::Error::Provider {
                provider: "anthropic".into(),
                status: Some(400),
                message: "prompt is too long: 250000 tokens > 200000 maximum".into(),
                retryable: false,
                retry_after: None,
            });
        }
        Ok(AiMessage::new("ok"))
    }
}

#[tokio::test]
async fn classifier_context_overflow_drops_the_history_once() {
    let model = Arc::new(Overflowing(std::sync::Mutex::default()));
    let factory: deepagents_cli::model::ModelFactory =
        Arc::new(|_| Err("no factory in this test".to_owned()));
    let classifier =
        ClassifierModel::new(None, model.clone(), Env::default(), Config::default(), factory, 20.0);
    let request = langchain::language_models::ChatRequest::new(vec![
        Message::system("policy"),
        Message::human("earlier request"),
        Message::ai("earlier verdict"),
        Message::human("current"),
    ]);
    let reply = classifier.generate(&request).await.unwrap();
    assert_eq!(reply.text(), "ok");
    // Python: `[messages[0], messages[-1]]` after the overflow.
    assert_eq!(*model.0.lock().unwrap(), [4, 2]);
    let overflow = langchain::Error::Provider {
        provider: "openai".into(),
        status: Some(413),
        message: "Maximum context length exceeded".into(),
        retryable: false,
        retry_after: None,
    };
    assert!(is_classifier_context_overflow(&overflow));
    let other = langchain::Error::Provider {
        provider: "openai".into(),
        status: Some(500),
        message: "internal server error".into(),
        retryable: true,
        retry_after: None,
    };
    assert!(!is_classifier_context_overflow(&other));
}
