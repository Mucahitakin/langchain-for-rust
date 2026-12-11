//! Disclosing tools mid-conversation without changing a request's tools,
//! Python's `_tool_disclosure`.
//!
//! A tool that becomes available partway through a conversation can't just be
//! appended to the request's tools: the tool list sits at the front of the
//! provider's cached prefix, so changing it invalidates the cache for the whole
//! conversation. Models whose profile sets `mid_conversation_tools` can instead
//! be given the tool inline, in a provider-native block placed in the
//! conversation where the tool appeared. That block keeps its index and bytes
//! on every later call, so the cached prefix survives.

use std::collections::{BTreeMap, HashMap};

use langchain::agents::middleware::ModelRequest;
use langchain::tools::ToolDefinition;
use langchain::{ContentBlock, Message};
use serde_json::{Map, Value, json};

/// Tool `extras` key (and provider field) that withholds a tool's schema
/// until searched for, Python's `DEFER_LOADING`.
pub(crate) const DEFER_LOADING: &str = "defer_loading";

/// Root `input_schema` keys the Anthropic API rejects, failing the whole
/// request.
const ANTHROPIC_ROOT_COMBINATORS: [&str; 3] = ["oneOf", "anyOf", "allOf"];

/// Python's `_ANTHROPIC_EXTRA_FIELDS`, the extras `convert_to_anthropic_tool`
/// puts into a tool's definition.
const ANTHROPIC_EXTRA_FIELDS: [&str; 5] = [
    "allowed_callers",
    "cache_control",
    "defer_loading",
    "eager_input_streaming",
    "input_examples",
];

/// Providers whose LangChain chat model is a `BaseChatOpenAI`.
const OPENAI_PROVIDERS: [&str; 4] = ["openai", "azure_openai", "xai", "deepseek"];

/// A tool as a model request carries it: its definition and its extras.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BoundTool {
    /// The definition.
    pub definition: ToolDefinition,
    /// The tool's `extras`.
    pub extras: Map<String, Value>,
}

/// The tools one model call discloses mid-conversation, and where each is
/// anchored, Python's `ToolDisclosure`.
#[derive(Debug, Default)]
pub(crate) struct ToolDisclosure {
    /// Deferred tools already in the request, disclosed ahead of a search.
    pub deferred: BTreeMap<String, BoundTool>,
    /// Tools missing from the request.
    pub added: BTreeMap<String, BoundTool>,
    /// Index in the request's messages of the message each tool is
    /// disclosed after.
    pub anchors: HashMap<String, usize>,
}

impl ToolDisclosure {
    /// Every disclosed tool by name.
    pub fn tools(&self) -> BTreeMap<String, BoundTool> {
        let mut tools = self.deferred.clone();
        tools.extend(self.added.iter().map(|(k, v)| (k.clone(), v.clone())));
        tools
    }

    /// Withholds the tool `name`, so the model isn't shown it.
    pub fn discard(&mut self, name: &str) {
        self.deferred.remove(name);
        self.added.remove(name);
        self.anchors.remove(name);
    }
}

/// Python's `disclose_tools`: the request disclosing the disclosure's tools.
///
/// Tools whose schema the provider would reject are first discarded from
/// `disclosure`, so it ends up equal to what the model is shown. The rest are
/// placed inline when the model takes tools mid-conversation, and bound in
/// the request's tools otherwise, which changes the cached prefix.
pub(crate) fn disclose_tools(
    mut request: ModelRequest,
    disclosure: &mut ToolDisclosure,
) -> ModelRequest {
    discard_rejected_schemas(disclosure, request.model.provider());
    if disclosure.anchors.is_empty() {
        return request;
    }
    match inline_block_builder(&request) {
        None => bind_disclosures(&mut request, disclosure),
        Some(build) => {
            let messages = std::mem::take(&mut request.chat.messages);
            request.chat.messages = insert_disclosures(messages, disclosure, build);
        }
    }
    request
}

/// Python's `insertion_point`: the index after the anchor's tool-result
/// batch and any follow-ups queued behind it.
///
/// Anthropic needs the disclosure after a user turn and before an assistant
/// turn, so it may not split a tool-result batch or sit in front of a user
/// message; an empty reply is skipped too, as Anthropic drops it.
pub(crate) fn insertion_point(messages: &[Message], anchor: usize) -> usize {
    let mut index = anchor + 1;
    while let Some(message) = messages.get(index) {
        let skip = match message {
            Message::Tool(_) | Message::Human { .. } => true,
            Message::Ai(reply) => reply
                .content
                .iter()
                .all(|block| matches!(block, ContentBlock::Text { text, .. } if text.is_empty())),
            _ => false,
        };
        if !skip {
            break;
        }
        index += 1;
    }
    index
}

/// Python's `insert_disclosures`: one system message per insertion point,
/// carrying the tools anchored there, sorted by name.
fn insert_disclosures(
    messages: Vec<Message>,
    disclosure: &ToolDisclosure,
    build: fn(&BoundTool) -> Value,
) -> Vec<Message> {
    let tools = disclosure.tools();
    let mut names_by_index: BTreeMap<usize, Vec<&String>> = BTreeMap::new();
    for name in tools.keys() {
        if let Some(anchor) = disclosure.anchors.get(name) {
            names_by_index.entry(insertion_point(&messages, *anchor)).or_default().push(name);
        }
    }
    let mut result = messages;
    // Indexes were computed against the unmodified list, so insert back to front.
    for (index, mut names) in names_by_index.into_iter().rev() {
        names.sort();
        let blocks = names
            .into_iter()
            .filter_map(|name| tools.get(name))
            .map(|tool| ContentBlock::NonStandard { id: None, index: None, value: build(tool) })
            .collect();
        result.insert(index.min(result.len()), Message::system_blocks(blocks));
    }
    result
}

/// Python's `bind_disclosures`: deferred disclosures undeferred and added
/// ones appended, sorted by name.
fn bind_disclosures(request: &mut ModelRequest, disclosure: &ToolDisclosure) {
    for name in disclosure.deferred.keys() {
        if let Some(extras) = request.chat.tool_extras.get_mut(name) {
            extras.remove(DEFER_LOADING);
        }
    }
    for (name, tool) in &disclosure.added {
        request.chat.tools.push(tool.definition.clone());
        if !tool.extras.is_empty() {
            request.chat.tool_extras.insert(name.clone(), tool.extras.clone());
        }
    }
}

/// Python's `discard_rejected_schemas`: withholds each disclosed tool whose
/// schema the Anthropic API rejects, failing the whole request.
fn discard_rejected_schemas(disclosure: &mut ToolDisclosure, provider: &str) {
    if provider != "anthropic" {
        return;
    }
    for (name, tool) in disclosure.tools() {
        let schema = &anthropic_definition(&tool)["input_schema"];
        let keys: Vec<&str> = ANTHROPIC_ROOT_COMBINATORS
            .into_iter()
            .filter(|key| schema.get(key).is_some())
            .collect();
        if !keys.is_empty() {
            tracing::warn!(
                "Not disclosing tool '{name}': its input_schema has a top-level {}, which the \
                 Anthropic API does not support",
                keys.join("/")
            );
            disclosure.discard(&name);
        }
    }
}

/// Python's `inline_block_builder`: how the model is given a tool
/// mid-conversation, or `None` if it can't be.
fn inline_block_builder(request: &ModelRequest) -> Option<fn(&BoundTool) -> Value> {
    let provider = request.model.provider();
    let build: fn(&BoundTool) -> Value = if provider == "anthropic" {
        anthropic_tool_addition
    } else if OPENAI_PROVIDERS.contains(&provider) {
        openai_additional_tools
    } else {
        return None;
    };
    let inline = request.model.profile().and_then(|profile| profile.mid_conversation_tools);
    (inline == Some(true)).then_some(build)
}

/// Python's `convert_to_anthropic_tool` for a tool.
fn anthropic_definition(tool: &BoundTool) -> Map<String, Value> {
    if let Some(Value::Object(definition)) = tool.extras.get("provider_tool_definition") {
        return definition.clone();
    }
    let mut definition = Map::new();
    definition.insert("name".into(), tool.definition.name.clone().into());
    definition.insert("input_schema".into(), tool.definition.parameters.clone());
    definition.insert("description".into(), tool.definition.description.clone().into());
    for (key, value) in &tool.extras {
        if ANTHROPIC_EXTRA_FIELDS.contains(&key.as_str()) {
            definition.insert(key.clone(), value.clone());
        }
    }
    definition
}

/// Python's `_anthropic_tool_addition`: the `tool_addition` block carrying
/// the tool's full definition.
fn anthropic_tool_addition(tool: &BoundTool) -> Value {
    let mut definition = anthropic_definition(tool);
    definition.remove(DEFER_LOADING);
    definition.remove("cache_control");
    json!({"type": "tool_addition", "tool": {"type": "tool_definition", "definition": definition}})
}

/// Python's `_openai_additional_tools`: the OpenAI Responses
/// `additional_tools` item carrying the tool's function schema.
fn openai_additional_tools(tool: &BoundTool) -> Value {
    let function = json!({
        "type": "function",
        "name": tool.definition.name,
        "description": tool.definition.description,
        "parameters": tool.definition.parameters,
    });
    json!({"type": "additional_tools", "role": "developer", "tools": [function]})
}

#[cfg(test)]
mod tests {
    use super::*;
    use langchain::{AiMessage, ToolCall};

    #[test]
    fn insertion_point_skips_results_users_and_empty_replies() {
        let call = ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: "a".into(),
            name: "x".into(),
            args: json!({}),
        });
        let messages = vec![
            Message::human("hi"),
            Message::Ai(AiMessage { content: vec![call], ..Default::default() }),
            Message::Tool(langchain::ToolMessage::new("a", "x", "ok")),
            Message::human("more"),
            Message::Ai(AiMessage::default()),
            Message::Ai(AiMessage::new("answer")),
        ];
        assert_eq!(insertion_point(&messages, 2), 5);
        assert_eq!(insertion_point(&messages, 5), 6);
    }
}
