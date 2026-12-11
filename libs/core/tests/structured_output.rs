//! `with_structured_output`, checked against LangChain's
//! `BaseChatModel.with_structured_output` and `BaseChatOpenAI`'s override.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_core::language_models::{
    ChatModel, StructuredOutputMethod, StructuredOutputOptions, StructuredOutputStyle,
    StructuredSchema, StructuredToolChoice, ToolChoice, set_additional_properties_false,
    with_structured_output,
};
use langchain_core::messages::ToolCall;
use langchain_core::runnables::Runnable;
use langchain_core::testing::FakeChatModel;
use langchain_core::{AiMessage, ContentBlock, Error, Message, ModelErrorKind};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

/// An answer with its justification.
#[derive(Debug, Deserialize, JsonSchema, PartialEq)]
struct Answer {
    answer: String,
    justification: Option<String>,
}

fn call(name: &str, args: Value) -> AiMessage {
    AiMessage {
        content: vec![ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: "call_1".into(),
            name: name.into(),
            args,
        })],
        ..AiMessage::default()
    }
}

fn input() -> Vec<Message> {
    vec![Message::human("What weighs more?")]
}

fn title_schema() -> Value {
    json!({
        "title": "Answer",
        "description": "An answer.",
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    })
}

#[tokio::test]
async fn core_default_is_function_calling_with_any_tool_choice() {
    let fake = Arc::new(FakeChatModel::new([
        Ok(call("Answer", json!({"answer": "same"}))),
        Ok(AiMessage::new("no tool")),
    ]));
    // The core default ignores the method, as `BaseChatModel` does.
    let options = StructuredOutputOptions::default().method(StructuredOutputMethod::JsonSchema);
    let structured = with_structured_output::<Value>(
        fake.clone(),
        StructuredSchema::from_value(title_schema()).unwrap(),
        options,
    )
    .unwrap();
    assert_eq!(structured.invoke(input()).await.unwrap(), Some(json!({"answer": "same"})));
    assert_eq!(structured.invoke(input()).await.unwrap(), None);
    let request = &fake.requests()[0];
    // `BaseChatModel` binds `tool_choice="any"`.
    assert_eq!(request.tool_choice, Some(ToolChoice::Any));
    assert_eq!(request.tools.len(), 1);
    assert_eq!(request.tools[0].name, "Answer");
    assert_eq!(request.tools[0].description, "An answer.");
    assert!(request.tools[0].parameters.get("title").is_none());
    assert!(request.output_schema.is_none());
    assert_eq!(request.strict, None);
}

#[tokio::test]
async fn openai_function_calling_names_the_tool_and_disables_parallel_calls() {
    let fake = Arc::new(
        FakeChatModel::new([Ok(call("Answer", json!({"answer": "a", "justification": null})))])
            .with_structured_output_style(StructuredOutputStyle::BASE_OPENAI),
    );
    let structured = with_structured_output::<Answer>(
        fake.clone(),
        StructuredSchema::of::<Answer>("Answer").unwrap(),
        StructuredOutputOptions::default().strict(true),
    )
    .unwrap();
    let parsed = structured.invoke(input()).await.unwrap().unwrap();
    assert_eq!(parsed, Answer { answer: "a".into(), justification: None });
    let request = &fake.requests()[0];
    assert_eq!(request.tool_choice, Some(ToolChoice::Tool("Answer".into())));
    assert_eq!(request.parallel_tool_calls, Some(false));
    assert_eq!(request.strict, Some(true));
    assert_eq!(request.tools[0].description, "An answer with its justification.");
}

#[tokio::test]
async fn openai_json_schema_is_the_chat_openai_default() {
    let fake = Arc::new(
        FakeChatModel::new([Ok(AiMessage::new("{\"answer\": \"x\"}")), Ok(AiMessage::new("{}"))])
            .with_structured_output_style(StructuredOutputStyle::OPENAI),
    );
    let typed = with_structured_output::<Value>(
        fake.clone(),
        StructuredSchema::of::<Answer>("Answer").unwrap(),
        StructuredOutputOptions::default(),
    )
    .unwrap();
    assert_eq!(typed.invoke(input()).await.unwrap(), Some(json!({"answer": "x"})));
    let dict = with_structured_output::<Value>(
        fake.clone(),
        StructuredSchema::from_value(title_schema()).unwrap(),
        StructuredOutputOptions::default(),
    )
    .unwrap();
    dict.invoke(input()).await.unwrap();
    let requests = fake.requests();
    // A type: OpenAI's SDK makes it strict.
    let schema = requests[0].output_schema.as_ref().unwrap();
    assert_eq!(schema.name, "Answer");
    assert_eq!(schema.schema["additionalProperties"], false);
    assert_eq!(requests[0].output_schema_strict, None);
    assert!(requests[0].tools.is_empty());
    // A dictionary: `strict` defaults to `False`, the description is kept.
    let schema = requests[1].output_schema.as_ref().unwrap();
    assert_eq!(schema.name, "Answer");
    assert!(schema.schema.get("title").is_none());
    assert_eq!(requests[1].output_schema_description.as_deref(), Some("An answer."));
    assert_eq!(requests[1].output_schema_strict, Some(false));
}

#[tokio::test]
async fn openai_strict_json_schema_closes_the_dictionary_schema() {
    let fake = Arc::new(
        FakeChatModel::new([Ok(AiMessage::new("{\"answer\": \"x\"}"))])
            .with_structured_output_style(StructuredOutputStyle::OPENAI),
    );
    let schema = json!({
        "name": "Answer",
        "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}},
    });
    let structured = with_structured_output::<Value>(
        fake.clone(),
        StructuredSchema::from_value(schema).unwrap(),
        StructuredOutputOptions::default().strict(true),
    )
    .unwrap();
    structured.invoke(input()).await.unwrap();
    let request = &fake.requests()[0];
    let schema = &request.output_schema.as_ref().unwrap().schema;
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(schema["required"], json!(["answer"]));
    assert_eq!(request.output_schema_strict, Some(true));
}

#[tokio::test]
async fn json_schema_dictionaries_are_used_as_given() {
    let fake = Arc::new(
        FakeChatModel::new([Ok(AiMessage::new("{}"))])
            .with_structured_output_style(StructuredOutputStyle::OPENAI),
    );
    let schema = json!({"name": "r", "strict": true, "schema": {"type": "object"}});
    let structured = with_structured_output::<Value>(
        fake.clone(),
        StructuredSchema::from_value(schema.clone()).unwrap(),
        StructuredOutputOptions::default(),
    )
    .unwrap();
    structured.invoke(input()).await.unwrap();
    let request = &fake.requests()[0];
    assert_eq!(request.output_schema.as_ref().unwrap().name, "r");
    assert_eq!(request.output_schema.as_ref().unwrap().schema, json!({"type": "object"}));
    assert_eq!(request.output_schema_strict, Some(true));
    // An explicit `strict` does not override, nor conflict with, the
    // schema's own: Python only checks `schema["json_schema"]["strict"]`.
    let fake = Arc::new(
        FakeChatModel::new([Ok(AiMessage::new("{}"))])
            .with_structured_output_style(StructuredOutputStyle::OPENAI),
    );
    let structured = with_structured_output::<Value>(
        fake.clone(),
        StructuredSchema::from_value(schema).unwrap(),
        StructuredOutputOptions::default().strict(false),
    )
    .unwrap();
    structured.invoke(input()).await.unwrap();
    assert_eq!(fake.requests()[0].output_schema_strict, Some(true));
    // A whole `response_format` is not a schema `convert_to_openai_tool` takes.
    let response_format = json!({"type": "json_schema", "json_schema": {"name": "r"}});
    assert!(StructuredSchema::from_value(response_format).is_err());
    // An OpenAI function whose `strict` differs from the explicit one.
    let function = json!({"name": "f", "strict": true, "parameters": {"type": "object"}});
    let error = with_structured_output::<Value>(
        fake,
        StructuredSchema::from_value(function).unwrap(),
        StructuredOutputOptions::default().strict(false),
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("already has a 'strict' key with value True"), "{error}");
}

#[tokio::test]
async fn json_mode_parses_text_and_rejects_strict_on_openai() {
    let fake = Arc::new(
        FakeChatModel::new([Ok(AiMessage::new("```json\n{\"answer\": \"y\"}\n```"))])
            .with_structured_output_style(StructuredOutputStyle::OPENAI),
    );
    let json_mode = StructuredOutputOptions::default().method(StructuredOutputMethod::JsonMode);
    let error = with_structured_output::<Value>(
        fake.clone(),
        StructuredSchema::of::<Answer>("Answer").unwrap(),
        json_mode.clone().strict(true),
    )
    .err()
    .unwrap();
    assert_eq!(
        error.to_string(),
        "invalid input: Argument `strict` is not supported with `method`='json_mode'"
    );
    let structured = with_structured_output::<Value>(
        fake.clone(),
        StructuredSchema::of::<Answer>("Answer").unwrap(),
        json_mode,
    )
    .unwrap();
    assert_eq!(structured.invoke(input()).await.unwrap(), Some(json!({"answer": "y"})));
    let request = &fake.requests()[0];
    assert!(request.json_mode);
    assert!(request.output_schema.is_none());
    assert!(request.tools.is_empty());
}

#[tokio::test]
async fn include_raw_returns_the_parsing_error() {
    let fake = Arc::new(FakeChatModel::new([Ok(call("Answer", json!({"wrong": 1})))]));
    let structured = with_structured_output::<Answer>(
        fake,
        StructuredSchema::of::<Answer>("Answer").unwrap(),
        StructuredOutputOptions::default(),
    )
    .unwrap()
    .include_raw();
    let result = structured.invoke(input()).await.unwrap();
    assert_eq!(result.raw.tool_calls().count(), 1);
    assert!(result.parsed.is_none());
    assert!(matches!(result.parsing_error, Some(Error::Parse(_))));
}

#[tokio::test]
async fn refusals_are_model_refusal_errors() {
    let mut refused = AiMessage::new("I can't help.");
    refused.additional_kwargs.insert("refusal".into(), json!("I can't help."));
    let mut filtered = AiMessage::new("");
    filtered.response_metadata.insert("finish_reason".into(), json!("content_filter"));
    let fake = Arc::new(
        FakeChatModel::new([Ok(refused.clone()), Ok(filtered), Ok(refused)])
            .with_structured_output_style(StructuredOutputStyle::OPENAI),
    );
    let structured = with_structured_output::<Value>(
        fake.clone(),
        StructuredSchema::of::<Answer>("Answer").unwrap(),
        StructuredOutputOptions::default(),
    )
    .unwrap();
    let error = structured.invoke(input()).await.unwrap_err();
    assert_eq!(error.to_string(), "I can't help.");
    assert_eq!(error.model_error_kind(), Some(ModelErrorKind::Refusal));
    assert!(error.raw_message().is_some());
    let error = structured.invoke(input()).await.unwrap_err();
    assert_eq!(error.to_string(), "Model output was stopped by a content filter");
    let result = structured.clone().include_raw().invoke(input()).await.unwrap();
    assert!(matches!(result.parsing_error, Some(Error::ModelRefusal { .. })));

    // Anthropic's refusal stop reason, through the core parsers.
    let mut anthropic = AiMessage::default();
    anthropic.response_metadata.insert("stop_reason".into(), json!("refusal"));
    let fake = Arc::new(FakeChatModel::new([Ok(anthropic)]));
    let structured = with_structured_output::<Value>(
        fake,
        StructuredSchema::of::<Answer>("Answer").unwrap(),
        StructuredOutputOptions::default(),
    )
    .unwrap();
    let error = structured.invoke(input()).await.unwrap_err();
    assert_eq!(error.to_string(), "Model refused to produce the requested output");
}

#[tokio::test]
async fn empty_openai_refusals_are_not_refusals() {
    // Python's `_raise_on_refusal` reads the standard content blocks, which
    // hold `additional_kwargs["refusal"]` only when it is truthy.
    let answer = || AiMessage::new(r#"{"answer": "a"}"#);
    let mut null = answer();
    null.additional_kwargs.insert("refusal".into(), Value::Null);
    let mut empty = answer();
    empty.additional_kwargs.insert("refusal".into(), json!(""));
    // A refusal content block always counts; an empty one has the default
    // message.
    let mut block = AiMessage::default();
    block.content.push(ContentBlock::Refusal(langchain_core::messages::RefusalContent::new("")));
    let fake = Arc::new(
        FakeChatModel::new([Ok(null), Ok(empty), Ok(block)])
            .with_structured_output_style(StructuredOutputStyle::OPENAI),
    );
    let structured = with_structured_output::<Value>(
        fake,
        StructuredSchema::of::<Answer>("Answer").unwrap(),
        StructuredOutputOptions::default(),
    )
    .unwrap();
    assert_eq!(structured.invoke(input()).await.unwrap(), Some(json!({"answer": "a"})));
    assert_eq!(structured.invoke(input()).await.unwrap(), Some(json!({"answer": "a"})));
    let error = structured.invoke(input()).await.unwrap_err();
    assert_eq!(error.to_string(), "Model refused to produce the requested output");
}

#[tokio::test]
async fn an_unforced_tool_call_must_happen() {
    let style = StructuredOutputStyle {
        tool_choice: StructuredToolChoice::Unforced,
        json_mode: Some(StructuredOutputMethod::JsonSchema),
        json_schema: Some(StructuredOutputMethod::JsonSchema),
        ..StructuredOutputStyle::LANGCHAIN_CORE
    };
    let fake = Arc::new(
        FakeChatModel::new([Ok(AiMessage::new("text only"))]).with_structured_output_style(style),
    );
    let structured = with_structured_output::<Value>(
        fake.clone(),
        StructuredSchema::of::<Answer>("Answer").unwrap(),
        StructuredOutputOptions::default(),
    )
    .unwrap()
    .include_raw();
    // The check belongs to the model call, so `include_raw` does not catch it.
    let error = structured.invoke(input()).await.err().unwrap();
    assert!(error.to_string().contains("on fake. This method will raise"), "{error}");
    assert_eq!(fake.requests()[0].tool_choice, None);
}

#[tokio::test]
async fn unsupported_methods_and_schemas_are_refused() {
    let style = StructuredOutputStyle { json_mode: None, ..StructuredOutputStyle::OPENAI };
    let fake: Arc<dyn ChatModel> =
        Arc::new(FakeChatModel::new([]).with_structured_output_style(style));
    let error = with_structured_output::<Value>(
        fake,
        StructuredSchema::of::<Answer>("Answer").unwrap(),
        StructuredOutputOptions::default().method(StructuredOutputMethod::JsonMode),
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("Unrecognized structured output method 'json_mode'"));
    let error = StructuredSchema::from_value(json!({"type": "object"})).unwrap_err();
    assert!(error.to_string().contains("it must have a top-level 'title' key"), "{error}");
    let error = StructuredSchema::from_value(json!({"x": 1})).unwrap_err();
    assert!(error.to_string().contains("Functions must be passed in as Dict"), "{error}");
    // An Anthropic tool and an OpenAI tool.
    let anthropic = json!({"name": "a", "input_schema": {"type": "object"}});
    assert_eq!(StructuredSchema::from_value(anthropic).unwrap().name(), "a");
    let tool = json!({"type": "function", "function": {"name": "t", "parameters": {}}});
    assert_eq!(StructuredSchema::from_value(tool).unwrap().name(), "t");
}

#[test]
fn strict_mode_closes_nested_objects() {
    let mut schema = json!({
        "type": "object",
        "properties": {
            "inner": {"type": "object", "properties": {"x": {"type": "string"}}},
            "list": {"type": "array", "items": {"type": "object", "properties": {}}},
            "map": {"type": "object", "additionalProperties": true},
        },
        "$defs": {"D": {"type": "object", "properties": {"y": {"type": "integer"}}}},
    });
    set_additional_properties_false(&mut schema);
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(schema["required"], json!(["inner", "list", "map"]));
    assert_eq!(schema["properties"]["inner"]["required"], json!(["x"]));
    assert_eq!(schema["properties"]["inner"]["additionalProperties"], false);
    assert_eq!(schema["properties"]["list"]["items"]["additionalProperties"], false);
    assert_eq!(schema["properties"]["map"]["additionalProperties"], false);
    assert_eq!(schema["$defs"]["D"]["additionalProperties"], false);
}

/// A model that streams the given chunks.
struct Chunks(Vec<langchain_core::messages::AiMessageChunk>, StructuredOutputStyle);

#[async_trait::async_trait]
impl ChatModel for Chunks {
    fn provider(&self) -> &str {
        "chunks"
    }

    fn model_name(&self) -> &str {
        "chunks"
    }

    fn structured_output_style(
        &self,
        _request: &langchain_core::ChatRequest,
    ) -> StructuredOutputStyle {
        self.1
    }

    async fn generate(
        &self,
        _request: &langchain_core::ChatRequest,
    ) -> langchain_core::Result<AiMessage> {
        let mut accumulator = langchain_core::messages::MessageAccumulator::default();
        for chunk in &self.0 {
            accumulator.push(chunk.clone())?;
        }
        Ok(accumulator.finish())
    }

    async fn stream(
        &self,
        _request: &langchain_core::ChatRequest,
    ) -> langchain_core::Result<langchain_core::language_models::ChunkStream> {
        use futures::StreamExt;
        Ok(futures::stream::iter(self.0.clone().into_iter().map(Ok)).boxed())
    }
}

fn delta(
    delta: langchain_core::messages::ContentDelta,
) -> langchain_core::messages::AiMessageChunk {
    langchain_core::messages::AiMessageChunk { deltas: vec![delta], ..Default::default() }
}

fn text(piece: &str) -> langchain_core::messages::AiMessageChunk {
    delta(langchain_core::messages::ContentDelta::Text { index: 0, text: piece.into() })
}

fn args(name: Option<&str>, piece: &str) -> langchain_core::messages::AiMessageChunk {
    delta(langchain_core::messages::ContentDelta::ToolCall {
        index: 0,
        id: name.map(|_| "c".to_owned()),
        name: name.map(str::to_owned),
        args: piece.into(),
    })
}

async fn collect<S: langchain_core::runnables::StreamRunnable<Input = Vec<Message>>>(
    runnable: &S,
) -> Vec<langchain_core::Result<S::Chunk>> {
    use futures::StreamExt;
    runnable.stream(input()).await.unwrap().collect().await
}

#[tokio::test]
async fn json_streams_each_new_partial_object() {
    let chunks = ["```json\n{\"ans", "wer\": \"sa", "me\", ", "\"x\": 1}", "\n```"];
    let model = Chunks(chunks.iter().map(|c| text(c)).collect(), StructuredOutputStyle::OPENAI);
    let structured = with_structured_output::<Value>(
        Arc::new(model),
        StructuredSchema::from_value(title_schema()).unwrap(),
        StructuredOutputOptions::default(),
    )
    .unwrap();
    let parts: Vec<Value> = collect(&structured).await.into_iter().map(Result::unwrap).collect();
    assert_eq!(
        parts,
        vec![
            json!({}),
            json!({"answer": "sa"}),
            json!({"answer": "same"}),
            json!({"answer": "same", "x": 1})
        ]
    );
}

#[tokio::test]
async fn typed_results_stream_once_they_validate() {
    let chunks = vec![args(Some("Answer"), ""), args(None, "{\"answer\": \"a"), args(None, "b\"}")];
    let model = Chunks(chunks, StructuredOutputStyle::BASE_OPENAI);
    let structured = with_structured_output::<Answer>(
        Arc::new(model),
        StructuredSchema::of::<Answer>("Answer").unwrap(),
        StructuredOutputOptions::default(),
    )
    .unwrap();
    let parts: Vec<Answer> = collect(&structured).await.into_iter().map(Result::unwrap).collect();
    assert_eq!(
        parts,
        vec![
            Answer { answer: "a".into(), justification: None },
            Answer { answer: "ab".into(), justification: None },
        ]
    );
    // A call to another tool fails as `PydanticToolsParser` does.
    let model = Chunks(vec![args(Some("Other"), "{}")], StructuredOutputStyle::BASE_OPENAI);
    let structured = with_structured_output::<Answer>(
        Arc::new(model),
        StructuredSchema::of::<Answer>("Answer").unwrap(),
        StructuredOutputOptions::default(),
    )
    .unwrap();
    let error = collect(&structured).await.remove(0).err().unwrap();
    assert!(
        error.to_string().contains("Unknown tool type: 'Other'. Available tools: Answer"),
        "{error}"
    );
}

#[tokio::test]
async fn streamed_refusals_and_raw_results() {
    let mut refused = text("");
    refused.additional_kwargs.insert("refusal".into(), json!("No."));
    let model = Chunks(vec![text("{\"a"), refused], StructuredOutputStyle::OPENAI);
    let structured = with_structured_output::<Value>(
        Arc::new(model),
        StructuredSchema::of::<Answer>("Answer").unwrap(),
        StructuredOutputOptions::default(),
    )
    .unwrap();
    let results = collect(&structured).await;
    assert_eq!(results.len(), 2);
    assert_eq!(results[1].as_ref().err().unwrap().to_string(), "No.");

    // `include_raw` streams one result.
    let model = Chunks(vec![text("{\"answer\": \"x\"}")], StructuredOutputStyle::OPENAI);
    let structured = with_structured_output::<Value>(
        Arc::new(model),
        StructuredSchema::of::<Answer>("Answer").unwrap(),
        StructuredOutputOptions::default(),
    )
    .unwrap()
    .include_raw();
    let results = collect(&structured).await;
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].as_ref().unwrap().parsed, Some(json!({"answer": "x"})));
}
