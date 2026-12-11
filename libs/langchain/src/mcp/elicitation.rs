//! Answers MCP elicitation requests with a LangGraph interrupt, Python's
//! `langchain.mcp.elicitation`.
//!
//! A modern server that needs input mid-call answers `tools/call` with an
//! `InputRequiredResult` and expects the call to be retried with answers.
//! Each such round raises one interrupt with an [`McpElicitationInterrupt`]
//! payload; the run resumes with an [`McpElicitationResume`]. The interrupt
//! unwinds the call, so on resume it is sent again from the first round.
//!
//! Only elicitation is answered: sampling, roots and continuation rounds
//! (a round with no questions) are refused.

use std::collections::BTreeMap;

use langchain_core::{Error, Result};
use langchain_mcp_adapters::rmcp::model::{
    ElicitRequest, ElicitRequestParams, InputRequest, InputRequests, InputResponses,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// Discriminator of the interrupt payload, Python's
/// `ELICITATION_INTERRUPT_TYPE`.
pub const ELICITATION_INTERRUPT_TYPE: &str = "mcp_elicitation";

/// One question a server asks before finishing a tool call, Python's
/// `MCPElicitationRequest` (narrow on `mode`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "lowercase")]
pub enum McpElicitationRequest {
    /// Data matching a schema, `MCPElicitationFormRequest`.
    Form {
        /// The server's identifier of the request; answer under it.
        key: String,
        /// The server's prompt, for a human.
        message: String,
        /// JSON schema the answer's `content` must satisfy.
        requested_schema: Value,
    },
    /// A visit to an address, `MCPElicitationUrlRequest`.
    Url {
        /// The server's identifier of the request; answer under it.
        key: String,
        /// The server's prompt, for a human.
        message: String,
        /// The address to visit.
        url: String,
    },
}

/// The interrupt payload while a tool call waits on input, Python's
/// `MCPElicitationInterrupt`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpElicitationInterrupt {
    /// Always `mcp_elicitation`.
    #[serde(rename = "type")]
    pub kind: String,
    /// The tool whose call is waiting.
    pub tool_name: String,
    /// Every question of this round, in the order to ask them.
    pub requests: Vec<McpElicitationRequest>,
}

/// One answer, Python's `MCPElicitationResponse` (narrow on `action`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "lowercase")]
pub enum McpElicitationResponse {
    /// The answer, `MCPElicitationAccept`; `content` is expected for a
    /// form and absent for a URL.
    Accept {
        /// The answer, matching the request's schema.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        content: Option<Map<String, Value>>,
    },
    /// A refusal that lets the call go on, `MCPElicitationDecline`.
    Decline,
    /// A refusal that abandons the call, `MCPElicitationCancel`.
    Cancel,
}

/// The value a run resumes with, Python's `MCPElicitationResume`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpElicitationResume {
    /// One answer per request, by the request's key.
    pub responses: BTreeMap<String, McpElicitationResponse>,
}

/// Python's `_describe_request`.
fn describe_request(key: &str, request: &ElicitRequest) -> McpElicitationRequest {
    match &request.params {
        ElicitRequestParams::FormElicitationParams { message, requested_schema, .. } => {
            McpElicitationRequest::Form {
                key: key.to_owned(),
                message: message.clone(),
                requested_schema: serde_json::to_value(requested_schema).unwrap_or(Value::Null),
            }
        }
        ElicitRequestParams::UrlElicitationParams { message, url, .. } => {
            McpElicitationRequest::Url {
                key: key.to_owned(),
                message: message.clone(),
                url: url.clone(),
            }
        }
        other => {
            let wire = serde_json::to_value(other).unwrap_or(Value::Null);
            let field = |name: &str| wire.get(name).and_then(Value::as_str).unwrap_or_default();
            McpElicitationRequest::Url {
                key: key.to_owned(),
                message: field("message").to_owned(),
                url: field("url").to_owned(),
            }
        }
    }
}

fn method_of(request: &InputRequest) -> &'static str {
    match request {
        InputRequest::CreateMessage(_) => "sampling/createMessage",
        InputRequest::Elicitation(_) => "elicitation/create",
        InputRequest::ListRoots(_) => "roots/list",
        #[allow(unreachable_patterns)]
        _ => "unknown",
    }
}

/// Narrows a round's requests to elicitations, Python's `_elicit_requests`.
pub(crate) fn elicit_requests(
    requests: &InputRequests,
    tool_name: &str,
) -> Result<Vec<(String, ElicitRequest)>> {
    let mut unsupported: Vec<String> = requests
        .iter()
        .filter(|(_, request)| !matches!(request, InputRequest::Elicitation(_)))
        .map(|(key, request)| format!("{key} ({})", method_of(request)))
        .collect();
    if !unsupported.is_empty() {
        unsupported.sort();
        return Err(Error::InvalidInput(format!(
            "The MCP tool '{tool_name}' asked for input that interrupt-based elicitation cannot \
             answer: {}. Only elicitation requests are supported.",
            unsupported.join(", ")
        )));
    }
    Ok(requests
        .iter()
        .filter_map(|(key, request)| match request {
            InputRequest::Elicitation(request) => Some((key.clone(), request.clone())),
            _ => None,
        })
        .collect())
}

/// The interrupt payload of a round.
pub(crate) fn interrupt_payload(tool_name: &str, requests: &[(String, ElicitRequest)]) -> Value {
    let payload = McpElicitationInterrupt {
        kind: ELICITATION_INTERRUPT_TYPE.to_owned(),
        tool_name: tool_name.to_owned(),
        requests: requests.iter().map(|(key, request)| describe_request(key, request)).collect(),
    };
    serde_json::to_value(payload).unwrap_or(Value::Null)
}

/// Python's `repr` of an answer's `action`.
fn action_repr(action: Option<&Value>) -> String {
    match action {
        None | Some(Value::Null) => "None".into(),
        Some(Value::String(text)) => format!("'{text}'"),
        Some(other) => other.to_string(),
    }
}

/// Turns the resumed answers into the server's responses, Python's
/// `_build_responses`.
pub(crate) fn build_responses(
    requests: &[(String, ElicitRequest)],
    resume: &Value,
    tool_name: &str,
) -> Result<InputResponses> {
    let answers = resume.get("responses").and_then(Value::as_object).ok_or_else(|| {
        Error::InvalidInput(format!(
            "Resuming the MCP tool '{tool_name}' needs a value with `responses`"
        ))
    })?;
    let mut missing: Vec<&str> = requests
        .iter()
        .map(|(key, _)| key.as_str())
        .filter(|key| !answers.contains_key(*key))
        .collect();
    if !missing.is_empty() {
        missing.sort_unstable();
        return Err(Error::InvalidInput(format!(
            "Resuming the MCP tool '{tool_name}' needs an answer for every elicitation request, \
             but these had none: {}.",
            missing.join(", ")
        )));
    }
    let mut responses = InputResponses::new();
    for (key, _) in requests {
        let answer = &answers[key];
        let action = answer.get("action");
        let Some(name) = action
            .and_then(Value::as_str)
            .filter(|a| matches!(*a, "accept" | "decline" | "cancel"))
        else {
            return Err(Error::InvalidInput(format!(
                "Elicitation answer for '{key}' has action {}; expected 'accept', 'decline', or \
                 'cancel'.",
                action_repr(action)
            )));
        };
        let mut response = json!({"action": name});
        if name == "accept"
            && let Some(content) = answer.get("content").filter(|c| !c.is_null())
        {
            response["content"] = content.clone();
        }
        responses.insert(key.clone(), response);
    }
    Ok(responses)
}

#[cfg(test)]
mod tests {
    use langchain_mcp_adapters::rmcp::model::ElicitationSchema;

    use super::*;

    fn form(message: &str) -> ElicitRequest {
        ElicitRequest::new(ElicitRequestParams::FormElicitationParams {
            meta: None,
            message: message.into(),
            requested_schema: ElicitationSchema::builder()
                .required_string("name")
                .build()
                .unwrap_or_else(|_| ElicitationSchema::new(Default::default())),
        })
    }

    #[test]
    fn describes_and_answers_rounds() {
        let requests = vec![("a".to_owned(), form("Name?"))];
        let payload = interrupt_payload("t", &requests);
        assert_eq!(payload["type"], "mcp_elicitation");
        assert_eq!(payload["requests"][0]["mode"], "form");
        assert_eq!(payload["requests"][0]["key"], "a");
        assert_eq!(payload["requests"][0]["message"], "Name?");

        let resume = json!({"responses": {"a": {"action": "accept", "content": {"name": "x"}}}});
        let responses = build_responses(&requests, &resume, "t").unwrap_or_default();
        assert_eq!(responses["a"], json!({"action": "accept", "content": {"name": "x"}}));
        let declined = json!({"responses": {"a": {"action": "decline", "content": {"x": 1}}}});
        let responses = build_responses(&requests, &declined, "t").unwrap_or_default();
        assert_eq!(responses["a"], json!({"action": "decline"}));

        let error = build_responses(&requests, &json!({"responses": {}}), "t")
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(error.contains("but these had none: a."), "{error}");
        let error = build_responses(&requests, &json!({"responses": {"a": {"action": "ok"}}}), "t")
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(error.contains("has action 'ok'; expected"), "{error}");
    }
}
