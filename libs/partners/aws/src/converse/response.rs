//! Converse replies to messages: `_bedrock_to_lc`, `_parse_response` and
//! LangChain's Bedrock Converse block translator (`content_blocks`).

use std::collections::BTreeMap;

use langchain_core::messages::{
    AiMessage, ContentBlock, InputTokenDetails, OutputTokenDetails, StopReason, Usage,
};
use langchain_core::{Error, Result};
use serde_json::{Map, Value, json};

use crate::PROVIDER;
use crate::util::{camel_to_snake_keys, str_of, truthy};

/// `FINISH_REASONS`: Bedrock stop reasons as LangChain's normalized ones.
const FINISH_REASONS: &[(&str, &str)] = &[
    ("end_turn", "stop"),
    ("stop_sequence", "stop"),
    ("max_tokens", "length"),
    ("tool_use", "tool_call"),
    ("guardrail_intervened", "content_filter"),
    ("content_filtered", "content_filter"),
    ("model_context_window_exceeded", "context_exceeded"),
    ("malformed_model_output", "error"),
    ("malformed_tool_use", "error"),
];

/// `_finish_reason_fields`.
pub(crate) fn finish_reason_fields(stop: Option<&Value>) -> Map<String, Value> {
    let mut out = Map::new();
    let Some(stop) = stop.filter(|s| truthy(Some(s))) else { return out };
    let normalized = stop
        .as_str()
        .and_then(|s| FINISH_REASONS.iter().find(|(k, _)| *k == s))
        .map_or("other", |(_, v)| v);
    out.insert("finish_reason".into(), stop.clone());
    out.insert("normalized_finish_reason".into(), normalized.into());
    out
}

/// The stop reason of a reply.
pub(crate) fn stop_reason(stop: Option<&Value>) -> Option<StopReason> {
    Some(match stop?.as_str()? {
        "end_turn" => StopReason::EndTurn,
        "max_tokens" => StopReason::MaxTokens,
        "tool_use" => StopReason::ToolUse,
        "stop_sequence" => StopReason::StopSequence,
        other => StopReason::Other(other.to_owned()),
    })
}

/// `_extract_thinking_tokens`.
pub(crate) fn thinking_tokens(fields: Option<&Value>) -> Option<u64> {
    fields?.get("usage")?.get("output_tokens_details")?.get("thinking_tokens")?.as_u64()
}

fn count(usage: &Value, key: &str) -> u64 {
    usage.get(key).and_then(Value::as_u64).unwrap_or(0)
}

/// `_extract_usage_metadata` of a `usage` object.
pub(crate) fn usage(usage: &Value, reasoning: Option<u64>) -> Usage {
    let bedrock_input = count(usage, "inputTokens");
    let output = count(usage, "outputTokens");
    let cache_read = count(usage, "cacheReadInputTokens");
    let cache_write = count(usage, "cacheWriteInputTokens");
    let input = bedrock_input + cache_read + cache_write;
    let total = usage.get("totalTokens").and_then(Value::as_u64).unwrap_or(input + output);
    let mut details = InputTokenDetails {
        cache_read: Some(cache_read),
        cache_creation: Some(cache_write),
        ..InputTokenDetails::default()
    };
    if let Some(Value::Array(cache)) = usage.get("cacheDetails").filter(|c| truthy(Some(c))) {
        let sum = |ttl: &str| -> u64 {
            cache
                .iter()
                .filter(|d| d.get("ttl").and_then(Value::as_str) == Some(ttl))
                .map(|d| count(d, "inputTokens"))
                .sum()
        };
        let (five, hour) = (sum("5m"), sum("1h"));
        let mut other = BTreeMap::new();
        if five != 0 {
            other.insert("ephemeral_5m_input_tokens".to_owned(), five);
        }
        if hour != 0 {
            other.insert("ephemeral_1h_input_tokens".to_owned(), hour);
        }
        if five + hour > 0 {
            details.cache_creation = Some(0);
        }
        details.other = other;
    }
    Usage {
        input_tokens: input,
        output_tokens: output,
        total_tokens: total,
        input_token_details: details,
        output_token_details: OutputTokenDetails { reasoning, ..OutputTokenDetails::default() },
    }
}

/// `_bedrock_to_lc`: Converse blocks as LangChain's Bedrock blocks.
pub(crate) fn bedrock_to_lc(content: &[Value]) -> Result<Vec<Value>> {
    let snake = camel_to_snake_keys(&Value::Array(content.to_vec()), &["input"]);
    let mut out = Vec::new();
    for block in snake.as_array().into_iter().flatten() {
        if let Some(text) = block.get("text") {
            out.push(json!({"type": "text", "text": text}));
        } else if let Some(tool_use) =
            block.get("tool_use").or_else(|| block.get("server_tool_use"))
        {
            let kind = if block.get("tool_use").is_some() { "tool_use" } else { "server_tool_use" };
            let mut object = tool_use.as_object().cloned().unwrap_or_default();
            let id = object.shift_remove("tool_use_id").unwrap_or(Value::Null);
            let mut lc = Map::new();
            lc.insert("type".into(), kind.into());
            lc.extend(object);
            lc.insert("id".into(), id);
            out.push(Value::Object(lc));
        } else if let Some(image) = block.get("image") {
            out.push(json!({"type": "image", "source": {
                "media_type": format!("image/{}", str_of(image.get("format"))),
                "type": "base64",
                "data": image.get("source").and_then(|s| s.get("bytes")),
            }}));
        } else if let Some(video) = block.get("video") {
            let source = video.get("source");
            let media_type = format!("video/{}", str_of(video.get("format")));
            if let Some(bytes) = source.and_then(|s| s.get("bytes")) {
                out.push(json!({"type": "video", "source": {
                    "media_type": media_type, "type": "base64", "data": bytes,
                }}));
            }
            if let Some(location) = source.and_then(|s| s.get("s3location")) {
                out.push(json!({"type": "video", "source": {
                    "media_type": media_type, "type": "s3Location", "data": location,
                }}));
            }
        } else if block.get("document").is_some() {
            let mut lc = Map::new();
            lc.insert("type".into(), "document".into());
            lc.extend(block.as_object().cloned().unwrap_or_default());
            out.push(Value::Object(lc));
        } else if let Some(result) = block.get("tool_result") {
            if let Value::Array(items) = result {
                out.extend(bedrock_to_lc(items)?);
            } else {
                let content = match result.get("content") {
                    None | Some(Value::Null) => json!(""),
                    Some(Value::Array(items)) if items.is_empty() => json!([]),
                    Some(Value::Array(items)) => Value::Array(bedrock_to_lc(items)?),
                    Some(other) => other.clone(),
                };
                out.push(json!({
                    "type": "tool_result",
                    "tool_use_id": result.get("tool_use_id"),
                    "is_error": str_of(result.get("status")) == "error",
                    "content": content,
                }));
            }
        } else if let Some(result) = block.get("server_tool_result") {
            let content = match result.get("content") {
                Some(Value::Array(items)) if !items.is_empty() => {
                    Value::Array(bedrock_to_lc(items)?)
                }
                _ => json!(""),
            };
            out.push(json!({
                "type": "server_tool_result",
                "tool_use_id": result.get("tool_use_id"),
                "is_error": str_of(result.get("status")) == "error",
                "content": content,
            }));
        } else if block.get("json").is_some() {
            let mut lc = Map::new();
            lc.insert("type".into(), "json".into());
            lc.extend(block.as_object().cloned().unwrap_or_default());
            out.push(Value::Object(lc));
        } else if let Some(guard) = block.get("guard_content") {
            out.push(json!({"type": "guard_content", "guard_content": {
                "type": "text",
                "text": guard.get("text").and_then(|t| t.get("text")),
            }}));
        } else if let Some(reasoning) = block.get("reasoning_content") {
            if let Some(text) = reasoning.get("reasoning_text").filter(|t| truthy(Some(t))) {
                out.push(json!({"type": "reasoning_content", "reasoning_content": {
                    "text": text.get("text").cloned().unwrap_or_else(|| "".into()),
                    "signature": text.get("signature").cloned().unwrap_or_else(|| "".into()),
                }}));
            } else {
                for key in ["redacted_content", "text", "signature"] {
                    if let Some(value) = reasoning.get(key) {
                        out.push(json!({"type": "reasoning_content",
                                        "reasoning_content": {key: value}}));
                    }
                }
            }
        } else if let Some(citations) = block.get("citations_content") {
            let cited = citations.get("citations").cloned().unwrap_or_else(|| json!([]));
            for item in citations.get("content").and_then(Value::as_array).into_iter().flatten() {
                if let Some(text) = item.get("text") {
                    let mut lc = json!({"type": "text", "text": text});
                    if truthy(Some(&cited)) {
                        lc["citations"] = cited.clone();
                    }
                    out.push(lc);
                }
            }
        } else if let Some(citation) = block.get("citation") {
            out.push(json!({"type": "text", "text": "", "citations": [citation]}));
        } else {
            return Err(Error::Parse(format!(
                "Unexpected content block type in content. Expected to have one of 'text', \
                 'tool_use', 'image', 'video, 'document', 'tool_result','json', \
                 'guard_content', 'citations_content' or 'reasoning_content' keys. \
                 Received:\n\n{block}"
            )));
        }
    }
    Ok(out)
}

/// `_split_inline_reasoning`.
fn split_inline_reasoning(text: &str, open: &str, close: &str) -> Vec<Value> {
    if !text.contains(open) {
        return vec![json!({"type": "text", "text": text})];
    }
    let mut blocks = Vec::new();
    let mut rest = text;
    let mut found = false;
    while let Some(start) = rest.find(open) {
        let after = &rest[start + open.len()..];
        let Some(end) = after.find(close) else { break };
        found = true;
        let lead = &rest[..start];
        if !lead.trim().is_empty() {
            blocks.push(json!({"type": "text", "text": lead}));
        }
        let inner = after[..end].trim();
        if !inner.is_empty() {
            blocks.push(json!({"type": "reasoning_content", "reasoning_content": {"text": inner}}));
        }
        rest = &after[end + close.len()..];
    }
    if !found {
        return vec![json!({"type": "text", "text": text})];
    }
    if !rest.trim().is_empty() {
        blocks.push(json!({"type": "text", "text": rest}));
    }
    blocks
}

/// `_expand_inline_reasoning`.
pub(crate) fn expand_inline_reasoning(content: Vec<Value>, tags: (&str, &str)) -> Vec<Value> {
    let mut out = Vec::new();
    for block in content {
        if str_of(block.get("type")) == "text" {
            out.extend(split_inline_reasoning(str_of(block.get("text")), tags.0, tags.1));
        } else {
            out.push(block);
        }
    }
    out
}

/// `_convert_citation_to_v1`.
fn citation_to_v1(citation: &Value) -> Value {
    let mut out = Map::new();
    out.insert("type".into(), "citation".into());
    if let Some(title) = citation.get("title") {
        out.insert("title".into(), title.clone());
    }
    if let Some(Value::Array(source)) = citation.get("source_content").filter(|s| truthy(Some(s)))
        && source.iter().all(Value::is_object)
    {
        let cited: String = source.iter().map(|s| str_of(s.get("text"))).collect();
        out.insert("cited_text".into(), cited.into());
    }
    let mut extras = Map::new();
    for (k, v) in citation.as_object().into_iter().flatten() {
        if !["type", "source_content", "title", "index", "extras"].contains(&k.as_str()) {
            extras.insert(k.clone(), v.clone());
        }
    }
    if !extras.is_empty() {
        out.insert("extras".into(), Value::Object(extras));
    }
    Value::Object(out)
}

/// A tool call as LangChain's `tool_calls` hold them: `(id, name, args)`.
pub(crate) type Call = (String, String, Value);

/// LangChain's `_convert_to_v1_from_converse` of one Bedrock block, with
/// the message's tool calls. `None` for blocks that are not objects.
pub(crate) fn block_to_v1(block: &Value, calls: &[Call]) -> Option<Value> {
    let object = block.as_object()?;
    let index = object.get("index").cloned();
    let with_index = |mut v: Value| {
        if let (Some(index), Value::Object(o)) = (&index, &mut v) {
            o.insert("index".into(), index.clone());
        }
        v
    };
    Some(match str_of(object.get("type")) {
        "text" => {
            let mut out = Map::new();
            out.insert("type".into(), "text".into());
            out.insert("text".into(), object.get("text").cloned().unwrap_or_else(|| "".into()));
            if let Some(Value::Array(citations)) =
                object.get("citations").filter(|c| truthy(Some(c)))
            {
                out.insert("annotations".into(), citations.iter().map(citation_to_v1).collect());
            }
            with_index(Value::Object(out))
        }
        "reasoning_content" => {
            let mut out = Map::new();
            out.insert("type".into(), "reasoning".into());
            let mut extras = Map::new();
            if let Some(content) = object.get("reasoning_content").filter(|c| truthy(Some(c))) {
                if let Some(text) = content.get("text").filter(|t| truthy(Some(t))) {
                    out.insert("reasoning".into(), text.clone());
                }
                for key in ["signature", "redacted_content"] {
                    if let Some(value) = content.get(key).filter(|v| truthy(Some(v))) {
                        extras.insert(key.into(), value.clone());
                    }
                }
            }
            for (k, v) in object {
                if !["type", "reasoning_content", "index", "extras"].contains(&k.as_str()) {
                    extras.insert(k.clone(), v.clone());
                }
            }
            if !extras.is_empty() {
                out.insert("extras".into(), Value::Object(extras));
            }
            with_index(Value::Object(out))
        }
        "tool_use" => {
            let id = object.get("id").and_then(Value::as_str).filter(|i| !i.is_empty());
            let call = if calls.len() == 1 {
                calls.first()
            } else {
                id.and_then(|id| calls.iter().find(|c| c.0 == id))
            };
            let call = match call {
                Some((id, name, args)) => {
                    json!({"type": "tool_call", "name": name, "args": args, "id": id})
                }
                None => json!({
                    "type": "tool_call",
                    "name": object.get("name").cloned().unwrap_or_else(|| "".into()),
                    "args": object.get("input").cloned().unwrap_or_else(|| json!({})),
                    "id": object.get("id").cloned().unwrap_or_else(|| "".into()),
                }),
            };
            with_index(call)
        }
        _ => {
            let mut value = object.clone();
            let index = value.shift_remove("index");
            let mut out = json!({"type": "non_standard", "value": value});
            if let Some(index) = index {
                out["index"] = index;
            }
            out
        }
    })
}

/// A v1 block as a [`ContentBlock`].
pub(crate) fn into_block(value: Value) -> ContentBlock {
    ContentBlock::try_from(value.clone()).unwrap_or(ContentBlock::NonStandard {
        id: None,
        index: None,
        value,
    })
}

/// `_extract_tool_calls`.
fn tool_calls(content: &[Value]) -> Vec<Call> {
    content
        .iter()
        .filter(|b| str_of(b.get("type")) == "tool_use")
        .map(|b| {
            (
                str_of(b.get("id")).to_owned(),
                str_of(b.get("name")).to_owned(),
                b.get("input").cloned().unwrap_or_else(|| json!({})),
            )
        })
        .collect()
}

/// `_parse_response` and `_generate`: the message of a Converse reply.
/// `response` is the reply with botocore's `ResponseMetadata` added.
pub(crate) fn message(
    mut response: Map<String, Value>,
    model_name: &str,
    model_id: &str,
    inline_tags: Option<(&str, &str)>,
) -> Result<AiMessage> {
    let Some(output) = response.shift_remove("output") else {
        return Err(Error::Parse(
            "No 'output' key found in the response from the Bedrock Converse API. This usually \
             happens due to misconfiguration of endpoint or region, ensure that you are using \
             valid values for endpoint_url (on AWS this starts with bedrock-runtime), see: \
             https://docs.aws.amazon.com/general/latest/gr/bedrock.html"
                .into(),
        ));
    };
    let blocks = output
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut content = bedrock_to_lc(&blocks)?;
    if let Some(tags) = inline_tags {
        content = expand_inline_reasoning(content, tags);
    }
    let calls = tool_calls(&content);
    let reasoning = thinking_tokens(response.get("additionalModelResponseFields"));
    let usage = usage(&response.shift_remove("usage").unwrap_or_else(|| json!({})), reasoning);
    if let Some(Value::Object(metrics)) = response.get_mut("metrics")
        && let Some(latency) = metrics.get("latencyMs").cloned()
    {
        metrics.insert("latencyMs".into(), json!([latency]));
    }
    let finish = finish_reason_fields(response.get("stopReason"));
    let stop = stop_reason(response.get("stopReason"));
    response.extend(finish);
    response.insert("model_provider".into(), PROVIDER.into());
    response.insert("model_name".into(), model_name.into());
    if model_id.contains("application-inference-profile") {
        response.insert("inference_profile_id".into(), model_id.into());
    }
    // `_str_if_single_text_block`, then the v1 translation.
    let single_text = content.len() == 1 && str_of(content[0].get("type")) == "text";
    let v1: Vec<ContentBlock> = if single_text {
        let text = str_of(content[0].get("text"));
        if text.is_empty() && calls.is_empty() {
            Vec::new()
        } else {
            vec![ContentBlock::text(text)]
        }
    } else {
        content.iter().filter_map(|b| block_to_v1(b, &calls)).map(into_block).collect()
    };
    Ok(AiMessage {
        content: v1,
        model: Some(model_name.to_owned()),
        stop_reason: stop,
        usage: Some(usage),
        response_metadata: response,
        ..AiMessage::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_inline_reasoning() {
        let blocks =
            split_inline_reasoning("a<thinking> x </thinking>b", "<thinking>", "</thinking>");
        assert_eq!(
            blocks,
            vec![
                json!({"type": "text", "text": "a"}),
                json!({"type": "reasoning_content", "reasoning_content": {"text": "x"}}),
                json!({"type": "text", "text": "b"}),
            ]
        );
        let usage = usage(
            &json!({"inputTokens": 3, "outputTokens": 2, "cacheReadInputTokens": 5,
                    "cacheDetails": [{"ttl": "1h", "inputTokens": 4}]}),
            Some(1),
        );
        assert_eq!((usage.input_tokens, usage.total_tokens), (8, 10));
        assert_eq!(usage.input_token_details.cache_creation, Some(0));
        assert_eq!(usage.input_token_details.other["ephemeral_1h_input_tokens"], 4);
        assert_eq!(usage.output_token_details.reasoning, Some(1));
    }
}
