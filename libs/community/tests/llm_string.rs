//! `llm_string` against what `_get_llm_string` of the LangChain Python
//! classes built like `ChatOpenAI` gives. `fireworks_snapshot` holds the
//! serialized model of the package's own tests (`__snapshots__`). None of
//! the variables LangChain reads are expected to be set.

#![cfg(all(
    feature = "baseten",
    feature = "cerebras",
    feature = "deepinfra",
    feature = "fireworks",
    feature = "huggingface",
    feature = "ibm",
    feature = "litellm",
    feature = "llamacpp",
    feature = "novita",
    feature = "nvidia",
    feature = "perplexity",
    feature = "together",
    feature = "writer"
))]
#![allow(clippy::unwrap_used)]

use std::time::Duration;

use langchain_community::HttpConfig;
use langchain_community::chat_models::*;
use langchain_core::language_models::ToolChoice;
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use serde_json::{Map, Value, json};

fn key() -> SecretString {
    SecretString::new("k")
}

fn string(model: &dyn ChatModel, call: &ChatRequest) -> Option<String> {
    model.llm_string(call, &ChatRequest::default())
}

fn default_string(model: &dyn ChatModel) -> String {
    string(model, &ChatRequest::default()).unwrap()
}

fn weather() -> ToolDefinition {
    ToolDefinition {
        name: "get_weather".into(),
        description: "Weather.".into(),
        parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
    }
}

/// `convert_to_openai_tool` of [`weather`].
const WEATHER: &str = concat!(
    "{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Weather.', ",
    "'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}}}}",
);
const NAMED: &str = "{'type': 'function', 'function': {'name': 'get_weather'}}";

fn tools(choice: Option<ToolChoice>) -> ChatRequest {
    ChatRequest { tool_choice: choice, ..ChatRequest::default().with_tools(vec![weather()]) }
}

fn named() -> Option<ToolChoice> {
    Some(ToolChoice::Tool("get_weather".into()))
}

/// An output schema as `convert_to_json_schema` gives it.
fn answer() -> ChatRequest {
    ChatRequest::default().with_output_schema(OutputSchema {
        name: "Answer".into(),
        schema: json!({"title": "Answer", "description": "An answer.", "type": "object"}),
    })
}
const ANSWER: &str = "{'title': 'Answer', 'description': 'An answer.', 'type': 'object'}";

/// The classes built on `BaseChatOpenAI`.
#[test]
fn base_chat_openai_classes() {
    let baseten = ChatBaseten::new("m", &key()).unwrap();
    let together = ChatTogetherAi::new("m", &key()).unwrap();
    let cerebras = ChatCerebras::with_config(
        "m",
        &key(),
        langchain_community::HttpConfig::new("https://api.cerebras.ai/v1"),
    )
    .unwrap();
    let models: [(&dyn ChatModel, &str); 3] =
        [(&baseten, "baseten-chat"), (&together, "together-chat"), (&cerebras, "cerebras-chat")];
    for (model, kind) in models {
        assert_eq!(
            default_string(model),
            format!(
                "[('_type', '{kind}'), ('model', 'm'), ('model_name', 'm'), ('stop', None), \
                 ('stream', False)]"
            )
        );
        let mut call = tools(named()).with_stop(["x"]).with_parallel_tool_calls(false);
        call.provider_options =
            Map::from_iter([(model.provider().to_owned(), json!({"_leave_strict_unset": true}))]);
        let settings = ChatRequest::default().with_temperature(0.7).with_max_tokens(9);
        assert_eq!(
            model.llm_string(&call, &settings).unwrap(),
            format!(
                "[('_leave_strict_unset', True), ('_type', '{kind}'), ('max_tokens', 9), \
                 ('model', 'm'), ('model_name', 'm'), ('parallel_tool_calls', False), \
                 ('stop', ['x']), ('stream', False), ('temperature', 0.7), \
                 ('tool_choice', {NAMED}), ('tools', [{WEATHER}])]"
            )
        );
        assert_eq!(string(model, &answer()), None);
    }
    let together = together.with_reasoning(true).unwrap();
    assert_eq!(
        default_string(&together.with_body_field("repetition_penalty", json!(1.1)).unwrap()),
        concat!(
            "[('_type', 'together-chat'), ('extra_body', {'repetition_penalty': 1.1}), ",
            "('model', 'm'), ('model_name', 'm'), ('reasoning', {'enabled': True}), ",
            "('stop', None), ('stream', False)]",
        )
    );
    let cerebras = cerebras
        .with_body_field("top_k", json!(3))
        .and_then(|m| m.with_disable_reasoning(false))
        .and_then(|m| m.with_reasoning_effort("low"))
        .unwrap();
    assert_eq!(
        default_string(&cerebras),
        concat!(
            "[('_type', 'cerebras-chat'), ('extra_body', {'top_k': 3, 'disable_reasoning': ",
            "False}), ('model', 'm'), ('model_name', 'm'), ('reasoning_effort', 'low'), ",
            "('stop', None), ('stream', False)]",
        )
    );
}

const FIREWORKS: &str = concat!(
    r#"{"id": ["langchain", "chat_models", "fireworks", "ChatFireworks"], "kwargs": "#,
    r#"{"fireworks_api_key": {"id": ["FIREWORKS_API_KEY"], "lc": 1, "type": "secret"}, "#,
    r#""max_retries": 2, "model_name": "m", "n": 1, "stream_usage": true}, "lc": 1, "#,
    r#""name": "ChatFireworks", "type": "constructor"}---"#,
);

#[test]
fn fireworks() {
    let model = ChatFireworks::new("m", &key()).unwrap();
    assert_eq!(default_string(&model), format!("{FIREWORKS}[('stop', None)]"));
    let call = ChatRequest::default().with_stop(["x"]);
    assert_eq!(string(&model, &call).unwrap(), format!("{FIREWORKS}[('stop', ['x'])]"));
    for (choice, bound) in [
        (named(), NAMED),
        (Some(ToolChoice::Any), "'any'"),
        // `bind_tools` takes `"required"` for the name of a tool.
        (Some(ToolChoice::Required), "{'type': 'function', 'function': {'name': 'required'}}"),
    ] {
        assert_eq!(
            string(&model, &tools(choice)).unwrap(),
            format!(
                "{FIREWORKS}[('stop', None), ('tool_choice', {bound}), ('tools', [{WEATHER}])]"
            )
        );
    }
    assert_eq!(
        string(&model, &answer()).unwrap(),
        format!(
            "{FIREWORKS}[('response_format', {{'type': 'json_object', 'schema': {ANSWER}}}), \
             ('stop', None)]"
        )
    );
    let with_header = model.clone().with_header("x-team", "a").unwrap();
    assert_eq!(string(&with_header, &ChatRequest::default()), None);
    let model = model
        .with_body_field("top_p", json!(0.5))
        .and_then(|m| m.with_body_field("service_tier", json!("priority")))
        .unwrap();
    let string = default_string(&model);
    let json: Value = serde_json::from_str(string.split_once("---").unwrap().0).unwrap();
    assert_eq!(json["kwargs"]["model_kwargs"], json!({"top_p": 0.5}));
    assert_eq!(json["kwargs"]["service_tier"], json!("priority"));
}

#[test]
fn fireworks_snapshot() {
    let mut config = HttpConfig::new("https://api.fireworks.ai/inference/v1");
    config.timeout = Duration::from_secs(60);
    let name = "accounts/fireworks/models/llama-v3p1-70b-instruct";
    let model = ChatFireworks::with_config(name, &key(), config)
        .unwrap()
        .with_constructor_argument("stop", json!([]));
    let settings = ChatRequest::default().with_temperature(0.0).with_max_tokens(100);
    let string = model.llm_string(&ChatRequest::default(), &settings).unwrap();
    let json: Value = serde_json::from_str(string.split_once("---").unwrap().0).unwrap();
    assert_eq!(
        json,
        json!({
            "id": ["langchain", "chat_models", "fireworks", "ChatFireworks"],
            "kwargs": {
                "fireworks_api_key": {"id": ["FIREWORKS_API_KEY"], "lc": 1, "type": "secret"},
                "max_retries": 2,
                "max_tokens": 100,
                "model_name": name,
                "n": 1,
                "request_timeout": 60.0,
                "stop": [],
                "stream_usage": true,
                "temperature": 0.0,
            },
            "lc": 1,
            "name": "ChatFireworks",
            "type": "constructor",
        })
    );
}

#[test]
fn deepinfra() {
    let model = ChatDeepInfra::new("m", &key()).unwrap();
    assert_eq!(
        default_string(&model),
        concat!(
            "[('_type', 'deepinfra-chat'), ('model', 'm'), ('n', 1), ('stop', None), ",
            "('temperature', 1), ('top_k', None), ('top_p', None)]",
        )
    );
    let model = model.with_body_field("top_k", json!(5)).unwrap();
    let settings = ChatRequest::default().with_temperature(1.0);
    for (choice, bound) in [(named(), "'get_weather'"), (Some(ToolChoice::Any), "'any'")] {
        let call = tools(choice).with_stop(["x"]);
        assert_eq!(
            model.llm_string(&call, &settings).unwrap(),
            format!(
                "[('_type', 'deepinfra-chat'), ('model', 'm'), ('n', 1), ('stop', ['x']), \
                 ('temperature', 1.0), ('tool_choice', {bound}), ('tools', [{WEATHER}]), \
                 ('top_k', 5), ('top_p', None)]"
            )
        );
    }
}

#[test]
fn litellm() {
    let new = |name: &str| {
        ChatLiteLLM::with_config(name, &key(), HttpConfig::new("http://localhost:4000")).unwrap()
    };
    const FIELDS: &str = concat!(
        "('max_tokens', None), ('model', 'm'), ('n', None), ('num_ctx', None), ('stop', None), ",
        "('temperature', None), ",
    );
    const REST: &str = concat!(
        "('top_k', None), ('top_p', None), ('use_previous_response_id', False), ",
        "('use_responses_api', None)]",
    );
    assert_eq!(default_string(&new("m")), format!("[('_type', 'litellm-chat'), {FIELDS}{REST}"));
    for (choice, bound) in [(None, "None"), (named(), NAMED), (Some(ToolChoice::Any), "'required'")]
    {
        assert_eq!(
            string(&new("m"), &tools(choice)).unwrap(),
            format!(
                "[('_type', 'litellm-chat'), {FIELDS}('tool_choice', {bound}), \
                 ('tools', [{WEATHER}]), {REST}"
            )
        );
    }
    let other = tools(Some(ToolChoice::Tool("other".into())));
    assert_eq!(string(&new("m"), &other), None);
    assert_eq!(string(&new("anthropic/claude-sonnet-4-5"), &tools(named())), None);
    assert_eq!(string(&new("m"), &answer()), None);
}

#[test]
fn writer() {
    let model = ChatWriter::new("palmyra-x5", &key()).unwrap();
    assert_eq!(
        default_string(&model),
        concat!(
            "[('_type', 'writer-chat'), ('model_name', 'palmyra-x5'), ('stop', None), ",
            "('temperature', 0.7)]",
        )
    );
    let model = model
        .with_body_field("top_p", json!(0.5))
        .and_then(|m| m.with_body_field("n", json!(2)))
        .unwrap();
    assert_eq!(
        model.llm_string(&tools(named()), &ChatRequest::default().with_max_tokens(9)).unwrap(),
        format!(
            "[('_type', 'writer-chat'), ('model_name', 'palmyra-x5'), ('stop', None), \
             ('temperature', 0.7), ('tool_choice', {NAMED}), ('tools', [{WEATHER}]), \
             ('top_p', 0.5)]"
        )
    );
    assert_eq!(string(&model, &answer()), None);
}

/// Classes whose string has nothing of the model.
#[test]
fn type_only_classes() {
    let call = ChatRequest::default().with_stop(["x"]).with_temperature(0.5);
    let hugging_face = ChatHuggingFace::new("m", &key()).unwrap();
    assert_eq!(
        string(&hugging_face, &call).unwrap(),
        "[('_type', 'huggingface-chat-wrapper'), ('stop', ['x']), ('temperature', 0.5)]"
    );
    assert_eq!(
        string(&hugging_face, &tools(Some(ToolChoice::Any)).with_parallel_tool_calls(true))
            .unwrap(),
        format!(
            "[('_type', 'huggingface-chat-wrapper'), ('parallel_tool_calls', True), \
             ('stop', None), ('tool_choice', 'required'), ('tools', [{WEATHER}])]"
        )
    );
    assert_eq!(
        string(&hugging_face, &answer()).unwrap(),
        format!(
            "[('_type', 'huggingface-chat-wrapper'), ('response_format', \
             {{'type': 'json_object', 'schema': {ANSWER}}}), ('stop', None)]"
        )
    );
    let two = ChatRequest { tools: vec![weather(), weather()], ..tools(named()) };
    assert_eq!(string(&hugging_face, &two), None);

    let perplexity = ChatPerplexity::new("sonar", &key()).unwrap();
    assert_eq!(default_string(&perplexity), "[('_type', 'perplexitychat'), ('stop', None)]");
    assert_eq!(
        string(&perplexity, &answer()).unwrap(),
        format!(
            "[('_type', 'perplexitychat'), ('response_format', {{'type': 'json_schema', \
             'json_schema': {{'schema': {ANSWER}}}}}), ('stop', None)]"
        )
    );
    assert_eq!(
        string(&perplexity, &tools(named())).unwrap(),
        format!(
            "[('_type', 'perplexitychat'), ('stop', None), ('tool_choice', {NAMED}), \
             ('tools', [{WEATHER}])]"
        )
    );
}

#[test]
fn watsonx() {
    let model = ChatWatsonx::new(
        "ibm/granite-3-8b-instruct",
        "https://us-south.ml.cloud.ibm.com",
        WatsonxScope::Project("p".into()),
        &WatsonxAuth::bearer_token(key()),
    )
    .unwrap();
    assert_eq!(default_string(&model), "[('_type', 'watsonx-chat'), ('stop', None)]");
    for (choice, bound) in [
        (None, "('tool_choice_option', 'auto')".to_owned()),
        (Some(ToolChoice::Any), "('tool_choice_option', 'required')".to_owned()),
        (named(), format!("('tool_choice', {NAMED})")),
    ] {
        assert_eq!(
            string(&model, &tools(choice)).unwrap(),
            format!("[('_type', 'watsonx-chat'), ('stop', None), {bound}, ('tools', [{WEATHER}])]")
        );
    }
    assert_eq!(string(&model, &answer()), None);
}

#[test]
fn nvidia() {
    let config = HttpConfig::new("https://integrate.api.nvidia.com/v1");
    let model = ChatNvidia::with_config("m", &key(), config).unwrap();
    const TYPE: &str = "('_type', 'chat-nvidia-ai-playground')";
    assert_eq!(default_string(&model), format!("[{TYPE}, ('stop', None)]"));
    for (choice, bound) in [(None, "None"), (named(), NAMED), (Some(ToolChoice::Any), "'required'")]
    {
        assert_eq!(
            string(&model, &tools(choice)).unwrap(),
            format!("[{TYPE}, ('stop', None), ('tool_choice', {bound}), ('tools', [{WEATHER}])]")
        );
    }
    assert_eq!(string(&model, &answer()), None);
    let model = model.with_thinking_mode(false).unwrap();
    assert_eq!(
        default_string(&model),
        format!("[{TYPE}, ('stop', None), ('thinking_mode', False)]")
    );
}

#[test]
fn models_without_a_python_string() {
    let llama = ChatLlamaCpp::new("m").unwrap();
    let novita = ChatNovitaAi::new("m", &key()).unwrap();
    let models: [&dyn ChatModel; 2] = [&llama, &novita];
    for model in models {
        assert_eq!(string(model, &ChatRequest::default()), None);
    }
}
