//! `with_structured_output(method="prompt_prefill")`: the schema goes in
//! the system prompt and the reply is started with ```` ```json ````.

use std::marker::PhantomData;

use langchain_core::messages::ContentBlock;
use langchain_core::output_parsers::parse_json_markdown;
use langchain_core::{AiMessage, ChatModel, ChatRequest, Error, Message, Result};
use serde::de::DeserializeOwned;
use serde_json::Value;

use super::ChatBedrockConverse;

/// `_PROMPT_PREFILL_VALUE`: the start of the assistant's reply.
pub const PROMPT_PREFILL_VALUE: &str = "```json";
/// `_PROMPT_PREFILL_STOP`: where the reply stops.
pub const PROMPT_PREFILL_STOP: &str = "```";

const INSTRUCTIONS: &str = "You MUST respond with a single JSON object matching the schema \
provided. For this schema you'll be provided with all the \"properties\" and their types, as well \
as the required properties.

As an example, for the schema {\"properties\": {\"foo\": {\"title\": \"Foo\", \"description\": \
\"a list of strings\", \"type\": \"array\", \"items\": {\"type\": \"string\"}}}, \"required\": \
[\"foo\"]}
the object {\"foo\": [\"bar\", \"baz\"]} is a well-formatted instance of the schema. The object \
{\"properties\": {\"foo\": [\"bar\", \"baz\"]}} is NOT well-formatted.

Do not include any preamble, explanation, or text outside the JSON. Wrap the JSON in a ```json \
... ``` fenced code block.

## Response Schema:
";

/// `_prompt_prefill_instructions`: the instructions with `schema`, without
/// its top-level `title` and `type`, as `json.dumps(indent=2,
/// ensure_ascii=False)` writes it.
pub fn prompt_prefill_instructions(schema: &Value) -> Result<String> {
    let mut schema = schema.clone();
    if let Some(object) = schema.as_object_mut() {
        object.shift_remove("title");
        object.shift_remove("type");
    } else {
        return Err(Error::InvalidInput(format!(
            "Unsupported schema type: {schema}. Expected a Pydantic model class or a dict."
        )));
    }
    // `serde_json`'s pretty form is `json.dumps(indent=2)`'s: two spaces,
    // `": "`, `{}` and `[]` when empty, and other characters unescaped.
    let text = serde_json::to_string_pretty(&schema).map_err(|e| Error::Parse(e.to_string()))?;
    Ok(format!("{INSTRUCTIONS}{text}\n"))
}

/// `_append_to_system_message`: `text` after the first message when it is
/// a system message (after `"\n\n"`, in its last text block for block
/// content), else a new system message first.
pub fn append_to_system_message(messages: &[Message], text: &str) -> Vec<Message> {
    let Some(Message::System { content, content_blocks, list_content, .. }) = messages.first()
    else {
        let mut out = vec![Message::system(text)];
        out.extend_from_slice(messages);
        return out;
    };
    let system = if content_blocks.is_empty() && !list_content {
        Message::system(format!("{content}\n\n{text}"))
    } else {
        let mut blocks = content_blocks.clone();
        match blocks.iter_mut().rev().find_map(|b| match b {
            ContentBlock::Text { text, .. } => Some(text),
            _ => None,
        }) {
            Some(last) => {
                last.push_str("\n\n");
                last.push_str(text);
            }
            None => blocks.push(ContentBlock::text(text)),
        }
        Message::system_blocks(blocks)
    };
    let mut out = vec![system];
    out.extend_from_slice(&messages[1..]);
    out
}

/// A model answering with JSON of a schema through a prefilled reply,
/// from [`ChatBedrockConverse::with_prompt_prefill_output`]. Use
/// `T = serde_json::Value` for a dictionary schema (`JsonOutputParser`).
pub struct PromptPrefill<T> {
    model: ChatBedrockConverse,
    instructions: String,
    stop: Vec<String>,
    output: PhantomData<fn() -> T>,
}

impl<T> std::fmt::Debug for PromptPrefill<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PromptPrefill").field("stop", &self.stop).finish_non_exhaustive()
    }
}

impl ChatBedrockConverse {
    /// `with_structured_output(schema, method="prompt_prefill")` for a JSON
    /// schema. `stop` is the call's `stop`; as Python computes
    /// `self.stop_sequences or [] + stop + ["```"]`, the model's own stop
    /// sequences, when set, are used alone.
    pub fn with_prompt_prefill_output<T>(
        &self,
        schema: &Value,
        stop: Vec<String>,
    ) -> Result<PromptPrefill<T>> {
        let instructions = prompt_prefill_instructions(schema)?;
        let merged = match self.stop_sequences.as_ref().filter(|s| !s.is_empty()) {
            Some(own) => own.clone(),
            None => stop.into_iter().chain([PROMPT_PREFILL_STOP.to_owned()]).collect(),
        };
        let mut seen = std::collections::HashSet::new();
        let stop = merged.into_iter().filter(|s| seen.insert(s.clone())).collect();
        Ok(PromptPrefill { model: self.clone(), instructions, stop, output: PhantomData })
    }
}

impl<T: DeserializeOwned> PromptPrefill<T> {
    /// The messages sent: the instructions in the system prompt and the
    /// ```` ```json ```` prefill last.
    pub fn messages(&self, messages: &[Message]) -> Vec<Message> {
        let mut out = append_to_system_message(messages, &self.instructions);
        out.push(Message::ai(PROMPT_PREFILL_VALUE));
        out
    }

    /// The model's reply, unparsed (`include_raw`'s `raw`).
    pub async fn invoke_raw(&self, messages: &[Message]) -> Result<AiMessage> {
        let request =
            ChatRequest { stop: self.stop.clone(), ..ChatRequest::new(self.messages(messages)) };
        self.model.generate(&request).await
    }

    /// The reply parsed as `JsonOutputParser` (or `PydanticOutputParser`)
    /// reads it.
    pub fn parse(&self, reply: &AiMessage) -> Result<T> {
        let text = reply.text();
        let value = parse_json_markdown(&text)
            .map_err(|e| Error::Parse(format!("Invalid json output: {text}\n{e}")))?;
        serde_json::from_value(value).map_err(|e| Error::Parse(e.to_string()))
    }

    /// Calls the model and parses its reply.
    pub async fn invoke(&self, messages: &[Message]) -> Result<T> {
        let reply = self.invoke_raw(messages).await?;
        self.parse(&reply)
    }
}
