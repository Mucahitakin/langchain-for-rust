//! Output parsers checked against LangChain's text and behavior.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use futures::{StreamExt, TryStreamExt, stream};
use langchain_core::language_models::ModelText;
use langchain_core::messages::{AiMessage, ContentBlock, ToolCall};
use langchain_core::output_parsers::{
    BaseOutputParser, BaseOutputParserExt, BaseTransformOutputParser, BooleanOutputParser,
    CombiningOutputParser, CommaSeparatedListOutputParser, EnumOutputParser,
    JsonOutputKeyToolsParser, JsonOutputParser, JsonOutputToolsParser, PydanticOutputParser,
    PydanticToolsParser, RegexParser, ResponseSchema, StrOutputParser, StreamParseExt,
    StructuredOutputParser, XmlOutputParser,
};
use langchain_core::runnables::{Runnable, RunnableExt, StreamRunnable};
use langchain_core::testing::FakeChatModel;
use langchain_core::{Error, Result};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Debug, Deserialize, JsonSchema, PartialEq)]
struct Joke {
    /// question to set up a joke
    setup: String,
    /// answer to resolve the joke
    punchline: String,
}

/// Compares format instructions, reading the schema block as JSON: its key order follows
/// serde_json's features, which differ between a one-crate and a workspace build.
fn assert_same_instructions(actual: &str, expected: &str) {
    let split = |s: &str| -> (String, Value, String) {
        let (head, rest) = s.split_once("```\n").unwrap();
        let (schema, tail) = rest.split_once("\n```").unwrap();
        (head.to_owned(), serde_json::from_str(schema).unwrap(), tail.to_owned())
    };
    assert_eq!(split(actual), split(expected));
}

#[test]
fn json_format_instructions_match_python() {
    assert_eq!(
        JsonOutputParser::<Value>::new().format_instructions().unwrap(),
        "Return a JSON object."
    );
    let text = PydanticOutputParser::<Joke>::new().format_instructions().unwrap();
    let expected = "The output should be formatted as a JSON instance that conforms to the JSON schema below.\n\nAs an example, for the schema {\"properties\": {\"foo\": {\"title\": \"Foo\", \"description\": \"a list of strings\", \"type\": \"array\", \"items\": {\"type\": \"string\"}}}, \"required\": [\"foo\"]}\nthe object {\"foo\": [\"bar\", \"baz\"]} is a well-formatted instance of the schema. The object {\"properties\": {\"foo\": [\"bar\", \"baz\"]}} is not well-formatted.\n\nHere is the output schema:\n```\n{\"properties\": {\"punchline\": {\"description\": \"answer to resolve the joke\", \"type\": \"string\"}, \"setup\": {\"description\": \"question to set up a joke\", \"type\": \"string\"}}, \"required\": [\"setup\", \"punchline\"]}\n```";
    assert_same_instructions(&text, expected);
    let json =
        JsonOutputParser::<Value>::new().with_schema_of::<Joke>().format_instructions().unwrap();
    assert_same_instructions(&json, expected);
}

#[test]
fn pydantic_parser_validates() {
    let parser = PydanticOutputParser::<Joke>::new();
    let joke = parser.parse("```json\n{\"setup\": \"s\", \"punchline\": \"p\"}\n```").unwrap();
    assert_eq!(joke, Joke { setup: "s".into(), punchline: "p".into() });
    let error = parser.parse("{\"setup\": \"s\"}").unwrap_err().to_string();
    assert!(
        error.contains("Failed to parse Joke from completion {\"setup\": \"s\"}. Got: "),
        "{error}"
    );
    let error = parser.parse("not json").unwrap_err().to_string();
    assert!(error.ends_with("Invalid json output: not json"), "{error}");
}

#[tokio::test]
async fn json_streams_partial_objects() {
    let chunks = ["{\"setup\": \"Why", " did\", \"punch", "line\": \"x\"}"];
    let input = stream::iter(chunks.map(|c| Ok(c.to_owned()))).boxed();
    let out: Vec<Value> =
        JsonOutputParser::<Value>::new().transform(input).try_collect().await.unwrap();
    assert_eq!(
        out,
        [
            json!({"setup": "Why"}),
            json!({"setup": "Why did"}),
            json!({"setup": "Why did", "punchline": "x"})
        ]
    );
    // Through a streaming model, as `model | parser` would stream in Python.
    let model = Arc::new(
        FakeChatModel::new([Ok(AiMessage::new("{\"setup\": \"a\", \"punchline\": \"b\"}"))])
            .with_chunk_chars(7),
    );
    let chain = ModelText::new(model).pipe_parser(PydanticOutputParser::<Joke>::new());
    let jokes: Vec<Joke> = chain.stream(Vec::new()).await.unwrap().try_collect().await.unwrap();
    // Partial documents that do not deserialize yet are skipped, as in Python.
    assert_eq!(jokes, [Joke { setup: "a".into(), punchline: "b".into() }]);
}

#[test]
fn structured_parser_matches_python() {
    let parser = StructuredOutputParser::from_response_schemas([
        ResponseSchema::new("answer", "answer to the user's question"),
        ResponseSchema::new("source", "source used to answer").with_type("List[string]"),
    ]);
    assert_eq!(
        parser.format_instructions().unwrap(),
        "The output should be a markdown code snippet formatted in the following schema, including the leading and trailing \"```json\" and \"```\":\n\n```json\n{\n\t\"answer\": string  // answer to the user's question\n\t\"source\": List[string]  // source used to answer\n}\n```"
    );
    assert_eq!(
        parser.format_instructions_with(true),
        "\n```json\n{\n\t\"answer\": string  // answer to the user's question\n\t\"source\": List[string]  // source used to answer\n}\n```\n"
    );
    let out =
        parser.parse("```json\n{\"answer\": \"Paris\", \"source\": [\"wiki\"]}\n```").unwrap();
    assert_eq!(Value::Object(out), json!({"answer": "Paris", "source": ["wiki"]}));
    let error = parser.parse("{\"answer\": \"Paris\"}").unwrap_err().to_string();
    assert!(error.ends_with("Got invalid return object. Expected key `source` to be present, but got {'answer': 'Paris'}"));
}

#[test]
fn list_format_instructions_match_python() {
    use langchain_core::output_parsers::{MarkdownListOutputParser, NumberedListOutputParser};
    assert_eq!(
        CommaSeparatedListOutputParser.format_instructions().unwrap(),
        "Your response should be a list of comma separated values, eg: `foo, bar, baz` or `foo,bar,baz`"
    );
    assert_eq!(
        NumberedListOutputParser::new().format_instructions().unwrap(),
        "Your response should be a numbered list with each item on a new line. For example: \n\n1. foo\n\n2. bar\n\n3. baz"
    );
    assert_eq!(
        MarkdownListOutputParser::new().format_instructions().unwrap(),
        "Your response should be a markdown list, eg: `- foo\n- bar\n- baz`"
    );
    assert!(BooleanOutputParser::new().format_instructions().is_err());
}

#[test]
fn xml_instructions_match_python() {
    let text = XmlOutputParser::new().with_tags(["movies", "actor"]).format_instructions().unwrap();
    assert!(text.starts_with("The output should be formatted as a XML file.\n1. Output should conform to the tags below.\n2. If tags are not given, make them on your own.\n3. Remember to always open and close all the tags.\n\nAs an example, for the tags [\"foo\", \"bar\", \"baz\"]:\n1. String \"<foo>\n   <bar>\n      <baz></baz>\n   </bar>\n</foo>\" is a well-formatted instance of the schema.\n"));
    assert!(text.ends_with("Here are the output tags:\n```\n['movies', 'actor']\n```"));
}

#[test]
fn combining_merges_outputs() {
    let parser = CombiningOutputParser::new(
        RegexParser::new(r"Answer: (\w+)", ["answer"]).unwrap(),
        StructuredOutputParser::from_response_schemas([ResponseSchema::new("why", "reason")]),
    )
    .unwrap();
    let out = parser.parse("Answer: yes\n\n```json\n{\"why\": \"because\"}\n```").unwrap();
    assert_eq!(Value::Object(out), json!({"answer": "yes", "why": "because"}));
    // The regex parser has no instructions, as in Python.
    assert!(parser.format_instructions().is_err());
    let twice = CombiningOutputParser::new(
        StructuredOutputParser::from_response_schemas([ResponseSchema::new("a", "A")]),
        StructuredOutputParser::from_response_schemas([ResponseSchema::new("b", "B")]),
    )
    .unwrap();
    let text = twice.format_instructions().unwrap();
    assert!(
        text.starts_with("For your first output: The output should be a markdown code snippet")
    );
    assert!(text.contains("\nComplete that output fully. Then produce another output, separated by two newline characters: The output"));
    assert!(CombiningOutputParser::new(twice, StrOutputParser).is_err());
}

fn tool_reply() -> AiMessage {
    let call = |id: &str, name: &str, args: Value| {
        ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: id.into(),
            name: name.into(),
            args,
        })
    };
    AiMessage {
        content: vec![
            call("1", "Joke", json!({"setup": "s", "punchline": "p"})),
            call("2", "Other", json!({"x": 1})),
        ],
        ..AiMessage::default()
    }
}

#[derive(Debug, PartialEq, Deserialize)]
struct Other {
    x: i32,
}

#[derive(Debug, PartialEq)]
enum Tool {
    Joke(Joke),
    Other(Other),
}

impl From<Joke> for Tool {
    fn from(joke: Joke) -> Self {
        Self::Joke(joke)
    }
}

impl From<Other> for Tool {
    fn from(other: Other) -> Self {
        Self::Other(other)
    }
}

#[tokio::test]
async fn tool_parsers_match_python() {
    let reply = tool_reply();
    let all = JsonOutputToolsParser::new().invoke(reply.clone()).await.unwrap();
    assert_eq!(
        all,
        json!([{"args": {"setup": "s", "punchline": "p"}, "type": "Joke"}, {"args": {"x": 1}, "type": "Other"}])
    );
    let first =
        JsonOutputToolsParser { return_id: true, first_tool_only: true, ..Default::default() };
    assert_eq!(
        first.parse_message(&reply).unwrap(),
        json!({"args": {"setup": "s", "punchline": "p"}, "id": "1", "type": "Joke"})
    );
    assert_eq!(first.parse_message(&AiMessage::new("no tools")).unwrap(), json!([]));
    assert!(matches!(JsonOutputToolsParser::new().parse("text"), Err(Error::Parse(_))));

    let key = JsonOutputKeyToolsParser::new("Other");
    assert_eq!(key.parse_message(&reply).unwrap(), json!([{"x": 1}]));
    let key = JsonOutputKeyToolsParser {
        first_tool_only: true,
        ..JsonOutputKeyToolsParser::new("Other")
    };
    assert_eq!(key.parse_message(&reply).unwrap(), json!({"x": 1}));
    assert_eq!(key.parse_message(&AiMessage::new("")).unwrap(), Value::Null);

    let typed = PydanticToolsParser::<Tool>::new().tool::<Joke>().tool::<Other>();
    let tools = typed.parse_message(&reply).unwrap();
    assert_eq!(
        tools,
        [
            Tool::Joke(Joke { setup: "s".into(), punchline: "p".into() }),
            Tool::Other(Other { x: 1 })
        ]
    );
    let unknown = PydanticToolsParser::<Tool>::new().tool::<Joke>();
    assert!(matches!(unknown.parse_message(&reply), Err(Error::InvalidInput(_))));
    assert_eq!(unknown.with_first_tool_only(true).parse_message(&reply).unwrap().len(), 1);
    // Non-dict arguments are shown with `str()`, as Python's f-string does.
    let mut bad = AiMessage::default();
    bad.content.push(ContentBlock::ToolCall(ToolCall {
        extras: Default::default(),
        id: "1".into(),
        name: "Joke".into(),
        args: json!("not a dict"),
    }));
    let error = PydanticToolsParser::<Tool>::new().tool::<Joke>().parse_message(&bad).unwrap_err();
    assert_eq!(
        error.to_string(),
        "invalid input: Tool arguments must be specified as a dict, received: not a dict"
    );
}

#[tokio::test]
async fn parsers_chain_after_models_and_text() -> Result<()> {
    let model = Arc::new(FakeChatModel::new([Ok(AiMessage::new("red, green"))]));
    let chain = ModelText::new(model).pipe(CommaSeparatedListOutputParser.for_text());
    assert_eq!(chain.invoke(Vec::new()).await?, ["red", "green"]);
    let colors = EnumOutputParser::from_values(["red", "green"]);
    assert_eq!(colors.invoke(AiMessage::new(" green ")).await?, "green");
    assert!(BooleanOutputParser::new().for_text().invoke("YES".into()).await?);
    Ok(())
}
