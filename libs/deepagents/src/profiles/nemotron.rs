//! The NVIDIA Nemotron 3 Ultra profile, Python's
//! `profiles/harness/_nvidia_nemotron_3_ultra.py`: prompt guidance and
//! middleware for the tool calling, file, context, and final-answer habits
//! observed in agentic work.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use async_trait::async_trait;
use fancy_regex::Regex;
use langchain::agents::middleware::{
    ExtendedModelResponse, Hook, HookKind, Hooks, Jump, Middleware, ModelRequest, ModelResponse,
    NextModel, NextTool, ToolRequest, ToolRetry,
};
use langchain::agents::{AgentState, AgentUpdate, StateSchema, ToolOutput};
use langchain::utils::python::{json_dumps, repr_value};
use langchain::{AiMessage, ContentBlock, Error, Message, Result, ToolCall};
use langgraph::Context;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::harness::{ExtraMiddlewareFactory, HarnessProfile};

const FILESYSTEM_TOOLS: [&str; 7] =
    ["ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep"];
const FILE_PATH_TOOLS: [&str; 4] = ["read_file", "write_file", "edit_file", "delete"];
const EMPTY_TOOL_PLACEHOLDER: &str = "(empty tool result)";
const DEFAULT_READ_LIMIT: i64 = 500;
const HTTP_TOO_MANY_REQUESTS: u16 = 429;

/// The profile of [`NEMOTRON_ULTRA_MODEL_SPECS`](super::NEMOTRON_ULTRA_MODEL_SPECS).
pub(crate) fn profile() -> HarnessProfile {
    let factory: ExtraMiddlewareFactory = Arc::new(build_extra_middleware);
    HarnessProfile {
        system_prompt_suffix: Some(SYSTEM_PROMPT_SUFFIX.to_owned()),
        tool_description_overrides: BTreeMap::from([(
            "read_file".to_owned(),
            READ_FILE_DESCRIPTION_OVERRIDE.to_owned(),
        )]),
        extra_middleware_factory: Some(factory),
        ..HarnessProfile::default()
    }
}

/// Python's `_build_extra_middleware`.
fn build_extra_middleware() -> Vec<Arc<dyn Middleware>> {
    let retry = ToolRetry::all()
        .tools(FILESYSTEM_TOOLS)
        .max_retries(1)
        .on_failure(langchain::agents::middleware::OnFailure::Continue)
        .initial_delay(Duration::ZERO)
        .backoff_factor(1.0)
        .max_delay(Duration::ZERO)
        .jitter(false);
    vec![
        Arc::new(NemotronProgressBudget::default()),
        Arc::new(NemotronPolicyNudge),
        Arc::new(NemotronToolCallShim),
        Arc::new(ReadFileContinuationNotice),
        Arc::new(retry),
        Arc::new(ModelRateLimitRetry::default()),
        Arc::new(ChatNvidiaMessageCompatibility),
        Arc::new(NemotronReasoningTagCleanup),
        Arc::new(NemotronTextToolCallParser),
        Arc::new(FollowupDiscipline),
        Arc::new(EntityResolutionGuard),
        Arc::new(FinalAnswerGuard),
    ]
}

// --- Regexes ---------------------------------------------------------------

type Re = LazyLock<Option<Regex>>;

macro_rules! re {
    ($name:ident, $pattern:expr) => {
        static $name: Re = LazyLock::new(|| Regex::new($pattern).ok());
    };
}

re!(READ_STATUS_HEADER_RE, r"^@@ lines (\d+)-(\d+)(?: of \d+)?(?: \| .*)? @@$");
re!(NUMBERED_ROW_RE, r"^ *\d+(?:  |\t)");
re!(FUNCTION_BLOCK_RE, r"(?s)<function=([^>\s]+)\s*>(.*?)</function>");
re!(PARAMETER_RE, r"(?s)<parameter\s+name=([^>\s]+)\s*>(.*?)</parameter>");
re!(ALT_FUNCTION_BLOCK_RE, r"(?si)<function>\s*(.*?)</function>\s*(?:</tool_call>)?");
re!(ALT_NAME_RE, r"(?si)<name\s*>(.*?)</name>|<name=([^<>\s]+)</name>");
re!(ALT_PARAMETER_RE, r"(?si)<parameter(?:\s+name=([^>\s]+))?\s*>(.*?)</parameter>");
re!(ALT_INLINE_ARG_RE, r"(?s)^\s*<?([A-Za-z_][\w-]*)>?\s*:\s*(.*?)\s*$");
re!(THINK_BLOCK_RE, r"(?si)<think\b[^>]*>(.*?)</think>\s*");
re!(VERSION_LITERAL_RE, r"\bv\d+(?:\.\d+)+(?:[-._A-Za-z0-9]*)?\b");
re!(
    RECURRENCE_RE,
    r"(?i)\b(daily|weekly|monthly|nightly|morning|evening|every\s+(?:day|week|month|morning|night)|each\s+(?:day|week|month)|at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\b"
);
re!(
    SCHEDULE_QUESTION_RE,
    r"(?i)\b(day/time|timezone|time\s*zone|cadence|frequency|schedule|what time|which day|what day|how often|when should|when do you)\b"
);
re!(
    SOURCE_SCOPE_QUESTION_RE,
    r"(?i)\b(which|what)\s+(?:data\s+source|source|sources|scope|folders?|inboxes|labels|senders|projects?|repositories?|systems?|services?)\b"
);
re!(
    SOURCE_SCOPE_SUPPLIED_RE,
    r"(?i)\b(?:my|our|the|this|these|current|all)\s+(?:sources?|folders?|inboxes|labels|senders|projects?|repositories?|repos?|systems?|services?|workspaces?|accounts?)\b|\b(?:from|in|under|inside|within)\s+(?:/[\w./-]+|[\w.-]+\.[A-Za-z0-9]{1,8}|(?:the\s+)?[\w -]{2,80}?(?:source|folder|inbox|label|sender|project|repository|repo|system|service|workspace|account))\b"
);
re!(ANALYSIS_REQUEST_RE, r"(?i)\b(?:analy[sz]e|analysis|insight|report|dashboard)\b");
re!(
    ANALYSIS_GOAL_RE,
    r"(?i)\b(?:goal|objective|question|metric|measure|compare|trend|segment|outcome|trying to learn)\b"
);
re!(SUPPORT_REQUEST_RE, r"(?i)\b(?:customer|support|ticket|question|respond|response)\b");
re!(SUPPORT_DOMAIN_RE, r"(?i)\b(?:domain|product|service|business|industry|customers?|users?)\b");
re!(
    DELIVERY_CONTEXT_RE,
    r"(?i)\b(?:brief|summary|summaries|report|digest|recurring|daily|weekly|calendar|monitoring)\b"
);
re!(
    DELIVERY_QUESTION_RE,
    r"(?i)\b(?:how|where|which|what)\b.{0,80}\b(?:receive|send|deliver|delivery|channel|email|slack|sms|notify|notification)\b"
);
re!(QUESTION_START_RE, r"(?im)^\s*(?:[-*]\s*)?(?:what|which|how|where|when|who)\b");
re!(
    VAGUE_COMPLETION_RE,
    r"(?i)\A(?:^\s*(?:done|completed|all set|handled|taken care of|finished)[.!]*\s*$)\z"
);
re!(
    EXACT_SINGLE_WORD_REPLY_RE,
    r"(?i)\b(?:reply|respond|return|answer)\s+with\s+(?:the\s+)?(?:single\s+word|one\s+word)\s+([A-Za-z0-9_\-\[\]{}]+)\b"
);
re!(
    EXACT_PHRASE_REPLY_RE,
    r#"(?i)\b(?:reply|respond|return|answer)\s+with\s+exactly\s*:?\s*["']?([^"'.?!\n]{1,80})"#
);
re!(
    EXACT_ONLY_REPLY_RE,
    r"(?i)\b(?:reply|respond|return|answer)\s+with\s+([A-Za-z0-9_\-\[\]{}]+)\s+only\b"
);
re!(
    ACTION_REQUEST_RE,
    r"(?i)\b(proceed|go ahead|make it happen|do it|now|please\s+(?:cancel|book|update|upgrade|send|display|show|retrieve|start|fill|lock|charge)|i want to\s+(?:cancel|book|update|upgrade|send)|can you please\s+(?:cancel|book|update|upgrade|send))\b"
);
re!(
    CHAINED_ACTION_RE,
    r"(?i)\b(?:then|and|after(?:ward)?|after that|once)\b.{0,160}\b(?:email|send|notify|post|message|dm|create|schedule|book|cancel|update)\b"
);
re!(
    FILE_TASK_RE,
    r"(?i)\b(file|files|folder|folders|directory|directories|path|paths|read_file|write_file|edit_file|grep|glob|ls|filesystem|codebase|source code)\b"
);
re!(
    FILESYSTEM_ACCESS_REQUEST_RE,
    r"(?i)\b(?:read|open|inspect|review|summari[sz]e|analy[sz]e|process|edit)\b.{0,160}\b(?:file|files|document|transcript|log|repository|repo|codebase|source|/[\w./-]+|[\w.-]+\.[A-Za-z0-9]{1,8})\b"
);
re!(
    COMPACT_NEW_TASK_RE,
    r"(?i)\b(?:move on|switch(?:ing)? to|new task|different task|unrelated task|separate task|new topic|different topic|unrelated topic)\b"
);
re!(
    COMPACT_LARGE_READ_RE,
    r"(?i)\b(?:read|summari[sz]e|inspect|analy[sz]e|review|process)\b.{0,120}\b(?:file|document|transcript|log|repository|codebase|source|/[\w./-]+|[\w.-]+\.[A-Za-z0-9]{1,8})\b"
);
re!(COMPACT_FILE_REFERENCE_RE, r"(?:/[\w./-]+|\b[\w.-]+\.[A-Za-z0-9]{1,8}\b)");
re!(
    FOLLOW_ON_WORK_RE,
    r"(?i)\b(?:do the same|same thing|another|next|also|continue|again)\b.{0,120}\b(?:file|document|transcript|log|repository|repo|codebase|source|/[\w./-]+|[\w.-]+\.[A-Za-z0-9]{1,8})\b"
);
re!(TOOL_NAME_TOKEN_RE, r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+");
re!(WHITESPACE_RE, r"\s+");
re!(LONG_NUMBER_RE, r"\b\d{4,}\b");
re!(CURRENT_ID_TOOL_RE, r"\Aget_current_([a-z_]+)_id\z");
re!(DISPLAY_TOOL_RE, r"\Aget_[a-z_]+_(?:name|title)\z");
re!(DISPLAY_TOOL_ENTITY_RE, r"\Aget_([a-z_]+)_(?:name|title)\z");
re!(RELATION_TOOL_RE, r"\Aget_([a-z_]+)_([a-z_]+)\z");
re!(ENTITY_TOOL_RE, r"\Aget_([a-z_]+)_[a-z_]+\z");
re!(RELATION_LOOKUP_ITEM_RE, r"\A([a-z_]+) lookup for current ([a-z_]+) (\d+)\z");
re!(RELATION_ITEM_RE, r"\A([a-z_]+)_id (\d+) from (?:current )?([a-z_]+) (\d+)\z");
re!(DISPLAY_ITEM_RE, r"\A([a-z_]+)_id (\d+) title/name\z");

/// Whether the pattern matches somewhere in `text`, Python's `re.search`.
fn search(re: &Re, text: &str) -> bool {
    re.as_ref().is_some_and(|re| re.is_match(text).unwrap_or(false))
}

/// The groups of every match, Python's `finditer` (group 0 first).
fn captures_all(re: &Re, text: &str) -> Vec<Vec<Option<String>>> {
    let Some(re) = re.as_ref() else { return Vec::new() };
    re.captures_iter(text)
        .filter_map(std::result::Result::ok)
        .map(|caps| (0..caps.len()).map(|i| caps.get(i).map(|m| m.as_str().to_owned())).collect())
        .collect()
}

/// The groups of the first match, Python's `re.search` / `fullmatch` with
/// an anchored pattern.
fn captures(re: &Re, text: &str) -> Option<Vec<Option<String>>> {
    let caps = re.as_ref()?.captures(text).ok()??;
    Some((0..caps.len()).map(|i| caps.get(i).map(|m| m.as_str().to_owned())).collect())
}

/// Every whole match, Python's `findall` of a pattern without groups.
fn find_all(re: &Re, text: &str) -> Vec<String> {
    let Some(re) = re.as_ref() else { return Vec::new() };
    re.find_iter(text).filter_map(std::result::Result::ok).map(|m| m.as_str().to_owned()).collect()
}

/// Python's `re.sub(pattern, replacement, text)` with a literal replacement.
fn sub(re: &Re, replacement: &str, text: &str) -> String {
    let Some(re) = re.as_ref() else { return text.to_owned() };
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for found in re.find_iter(text).filter_map(std::result::Result::ok) {
        out.push_str(&text[last..found.start()]);
        out.push_str(replacement);
        last = found.end();
    }
    out.push_str(&text[last..]);
    out
}

fn group(groups: &[Option<String>], index: usize) -> Option<&str> {
    groups.get(index).and_then(|g| g.as_deref())
}

/// Python's `str.strip(chars)`.
fn strip_chars<'a>(text: &'a str, chars: &str) -> &'a str {
    text.trim_matches(|c| chars.contains(c))
}

/// Python's `str.strip()`.
fn strip(text: &str) -> &str {
    text.trim_matches(char::is_whitespace)
}

/// Python's `list(dict.fromkeys(items))`.
fn dedupe(items: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    items.into_iter().filter(|item| seen.insert(item.clone())).collect()
}

/// A fresh tool-call identifier, Python's `uuid.uuid4().hex`.
fn new_call_id() -> String {
    (0..32).map(|_| char::from(b"0123456789abcdef"[fastrand::usize(..16)])).collect()
}

/// Python's `json.dumps(value, sort_keys=True, default=str)`, which also
/// escapes non-ASCII characters.
fn json_sorted(value: &Value) -> String {
    fn sorted(value: &Value) -> Value {
        match value {
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                Value::Object(keys.into_iter().map(|k| (k.clone(), sorted(&map[k]))).collect())
            }
            Value::Array(items) => Value::Array(items.iter().map(sorted).collect()),
            other => other.clone(),
        }
    }
    let mut out = String::new();
    for c in json_dumps(&sorted(value)).chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut units = [0u16; 2];
            for unit in c.encode_utf16(&mut units) {
                out.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    out
}

// --- Messages --------------------------------------------------------------

const FINAL_GUARD_SOURCE: &str = "nemotron_final_answer_guard";
const TRANSITION_NUDGE_SOURCE: &str = "nemotron_transition_nudge";
const FOLLOWUP_GUARD_SOURCE: &str = "nemotron_followup_guard";
const ENTITY_GUARD_SOURCE: &str = "nemotron_entity_guard";
const ACTION_COMMIT_NUDGE_SOURCE: &str = "nemotron_action_commit_nudge";
const TOOL_CHAIN_NUDGE_SOURCE: &str = "nemotron_tool_chain_nudge";
const FILESYSTEM_REQUEST_NUDGE_SOURCE: &str = "nemotron_filesystem_request_nudge";
const DOMAIN_TOOL_PREFERENCE_SOURCE: &str = "nemotron_domain_tool_preference";
const DOMAIN_TOOL_NUDGE_SOURCE: &str = "nemotron_domain_tool_nudge";
const BUDGET_GUARD_SOURCE: &str = "nemotron_progress_budget";
const INTERNAL_MESSAGE_NAMES: [&str; 10] = [
    FINAL_GUARD_SOURCE,
    TRANSITION_NUDGE_SOURCE,
    FOLLOWUP_GUARD_SOURCE,
    ENTITY_GUARD_SOURCE,
    ACTION_COMMIT_NUDGE_SOURCE,
    TOOL_CHAIN_NUDGE_SOURCE,
    FILESYSTEM_REQUEST_NUDGE_SOURCE,
    DOMAIN_TOOL_PREFERENCE_SOURCE,
    DOMAIN_TOOL_NUDGE_SOURCE,
    BUDGET_GUARD_SOURCE,
];

const MUTATION_TOOL_VERBS: [&str; 33] = [
    "approve",
    "archive",
    "assign",
    "activate",
    "book",
    "cancel",
    "charge",
    "close",
    "create",
    "deactivate",
    "delete",
    "disable",
    "enable",
    "escalate",
    "grant",
    "invite",
    "notify",
    "pay",
    "post",
    "publish",
    "reject",
    "refund",
    "remove",
    "reserve",
    "revoke",
    "schedule",
    "send",
    "submit",
    "terminate",
    "transfer",
    "update",
    "upgrade",
    "write",
];
const READ_ONLY_TOOL_PREFIXES: [&str; 10] =
    ["count", "describe", "fetch", "find", "get", "list", "lookup", "read", "retrieve", "search"];
/// Deep Agents' own tools, which the heuristics do not take for the
/// application's.
const BUILTIN_NON_DOMAIN_TOOLS: [&str; 11] = [
    "ls",
    "read_file",
    "write_file",
    "edit_file",
    "delete",
    "glob",
    "grep",
    "compact_conversation",
    "execute",
    "task",
    "write_todos",
];
const MUTATION_LITERAL_KEYS: [&str; 2] = ["title", "subject"];
const MIN_MUTATION_LITERAL_LENGTH: usize = 3;
const MAX_MUTATION_LITERAL_LENGTH: usize = 80;
const TRANSITION_NUDGE_MIN_MESSAGES: usize = 6;
const TRANSITION_NUDGE_MIN_USER_TURNS: usize = 2;
const MAX_MODEL_CALLS: usize = 16;
const MAX_TOOL_RESULTS: usize = 48;
const MAX_REPEATED_TOOL_CALLS: usize = 3;
const MAX_REDUNDANT_FOLLOWUP_QUESTIONS: usize = 2;
const MAX_REPAIR_MODEL_CALLS: usize = 8;
const MAX_REPAIR_TOOL_RESULTS: usize = 28;
const MAX_BUDGET_RESULTS: usize = 12;
const MAX_BUDGET_RESULT_CHARS: usize = 500;
const UNINFORMATIVE_TOOL_RESULT_PREFIXES: [&str; 3] =
    ["no files found", "no matches found", "error:"];

fn is_internal(message: &Message) -> bool {
    message.name().is_some_and(|name| INTERNAL_MESSAGE_NAMES.contains(&name))
}

fn is_external_human(message: &Message) -> bool {
    matches!(message, Message::Human { .. }) && !is_internal(message)
}

fn last_external_human_text(messages: &[Message]) -> String {
    messages.iter().rev().find(|m| is_external_human(m)).map(Message::text).unwrap_or_default()
}

fn question_count(text: &str) -> usize {
    text.matches('?').count().max(find_all(&QUESTION_START_RE, text).len())
}

fn normalize_requested_final_text(text: &str) -> String {
    let inner = strip_chars(strip_chars(strip(text), "\"'`"), " .!?");
    strip(&sub(&WHITESPACE_RE, " ", inner)).to_owned()
}

fn requested_exact_final_texts(user_text: &str) -> Vec<String> {
    let mut requested = Vec::new();
    for re in [&EXACT_SINGLE_WORD_REPLY_RE, &EXACT_PHRASE_REPLY_RE, &EXACT_ONLY_REPLY_RE] {
        for groups in captures_all(re, user_text) {
            requested.push(normalize_requested_final_text(group(&groups, 1).unwrap_or("")));
        }
    }
    dedupe(requested).into_iter().filter(|text| !text.is_empty()).collect()
}

fn satisfies_exact_final_answer_request(user_text: &str, final_text: &str) -> bool {
    let requested = requested_exact_final_texts(user_text);
    let normalized = normalize_requested_final_text(final_text);
    requested.contains(&normalized)
}

fn is_final_answer(reply: &AiMessage) -> bool {
    reply.name.as_deref() != Some(BUDGET_GUARD_SOURCE)
        && reply.tool_calls().next().is_none()
        && !strip(&reply.text()).is_empty()
}

/// Python's `_nudge_update`: a human message from `source`, marked as added
/// by the harness.
fn nudge_message(content: &str, source: &str) -> Message {
    let message = Message::Human {
        content: vec![ContentBlock::text(content)],
        name: Some(source.to_owned()),
        id: None,
        additional_kwargs: Map::new(),
        response_metadata: Map::new(),
    };
    crate::middleware::add_notification_metadata(message, source, None)
}

fn nudge(content: &str, source: &str, data: &[(&str, Value)]) -> AgentUpdate {
    let mut update = AgentUpdate::messages(vec![nudge_message(content, source)]);
    for (key, value) in data {
        update = update.with_data(*key, value.clone());
    }
    update
}

fn iter_tool_calls(messages: &[Message]) -> Vec<&ToolCall> {
    messages
        .iter()
        .filter_map(|m| match m {
            Message::Ai(reply) => Some(reply.tool_calls()),
            _ => None,
        })
        .flatten()
        .collect()
}

fn tool_name_is_domain(name: &str) -> bool {
    !name.is_empty() && !BUILTIN_NON_DOMAIN_TOOLS.contains(&name) && !name.starts_with("__")
}

fn tool_name_is_mutation(name: &str) -> bool {
    if !tool_name_is_domain(name) {
        return false;
    }
    let tokens: Vec<String> = find_all(&TOOL_NAME_TOKEN_RE, &name.replace('_', " "))
        .iter()
        .map(|t| t.to_lowercase())
        .collect();
    let Some(first) = tokens.first() else { return false };
    if READ_ONLY_TOOL_PREFIXES.contains(&first.as_str()) {
        return false;
    }
    tokens.iter().any(|token| MUTATION_TOOL_VERBS.contains(&token.as_str()))
}

fn messages_since_last_user(messages: &[Message]) -> &[Message] {
    match messages.iter().rposition(is_external_human) {
        Some(index) => &messages[index..],
        None => messages,
    }
}

fn tool_call_for_message<'a>(messages: &'a [Message], call_id: &str) -> Option<&'a ToolCall> {
    iter_tool_calls(messages).into_iter().rev().find(|call| call.id == call_id)
}

fn request_tool_names(request: &ModelRequest) -> Vec<String> {
    request.chat.tools.iter().map(|tool| tool.name.clone()).filter(|n| !n.is_empty()).collect()
}

fn ai_message_count(messages: &[Message]) -> usize {
    messages.iter().filter(|m| matches!(m, Message::Ai(_))).count()
}

fn tool_message_count(messages: &[Message]) -> usize {
    messages.iter().filter(|m| matches!(m, Message::Tool(_))).count()
}

fn tool_call_signature(call: &ToolCall) -> String {
    let args = if langchain::utils::python::truthy(&call.args) {
        call.args.clone()
    } else {
        Value::Object(Map::new())
    };
    format!("{}:{}", call.name, json_sorted(&args))
}

fn max_consecutive_repeated_tool_call_count(messages: &[Message]) -> usize {
    let mut max_count = 0;
    let mut last: Option<String> = None;
    let mut current = 0;
    for call in iter_tool_calls(messages) {
        let signature = tool_call_signature(call);
        if last.as_deref() == Some(signature.as_str()) {
            current += 1;
        } else {
            last = Some(signature);
            current = 1;
        }
        max_count = max_count.max(current);
    }
    max_count
}

fn repair_loop_risk(messages: &[Message]) -> bool {
    ai_message_count(messages) >= MAX_REPAIR_MODEL_CALLS
        || tool_message_count(messages) >= MAX_REPAIR_TOOL_RESULTS
}

fn arg<'a>(call: &'a ToolCall, key: &str) -> Option<&'a Value> {
    call.args.as_object().and_then(|args| args.get(key))
}

fn mutation_literal_values(calls: &[&ToolCall]) -> Vec<String> {
    let mut literals = Vec::new();
    for call in calls {
        if !tool_name_is_mutation(&call.name) {
            continue;
        }
        if let Some(args) = call.args.as_object() {
            for value in args.values() {
                if let Value::String(text) = value {
                    literals.extend(find_all(&VERSION_LITERAL_RE, text));
                }
            }
        }
        for key in MUTATION_LITERAL_KEYS {
            if let Some(Value::String(value)) = arg(call, key) {
                let length = value.chars().count();
                if (MIN_MUTATION_LITERAL_LENGTH..=MAX_MUTATION_LITERAL_LENGTH).contains(&length) {
                    literals.push(value.clone());
                }
            }
        }
    }
    dedupe(literals)
}

/// Python's `_parse_tool_value`: JSON when the text is JSON, the stripped
/// text otherwise, `null` (`None`) when empty.
fn parse_tool_value(text: &str) -> Value {
    let stripped = strip(text);
    if stripped.is_empty() {
        return Value::Null;
    }
    serde_json::from_str(stripped).unwrap_or_else(|_| Value::String(stripped.to_owned()))
}

fn coerce_int(value: Option<&Value>) -> Option<i64> {
    match value? {
        Value::Number(number) => number.as_i64(),
        Value::String(text) => {
            let text = strip(text);
            (!text.is_empty() && text.chars().all(|c| c.is_ascii_digit()))
                .then(|| text.parse().ok())
                .flatten()
        }
        _ => None,
    }
}

/// Python's `_tool_results`: each tool result with the call it answers.
fn tool_results(messages: &[Message]) -> Vec<(ToolCall, Value)> {
    let mut calls: BTreeMap<&str, &ToolCall> = BTreeMap::new();
    for call in iter_tool_calls(messages) {
        calls.insert(call.id.as_str(), call);
    }
    messages
        .iter()
        .filter_map(|m| match m {
            Message::Tool(result) => calls
                .get(result.tool_call_id.as_str())
                .map(|call| ((*call).clone(), parse_tool_value(&result.text()))),
            _ => None,
        })
        .collect()
}

fn last_domain_mutation_result(messages: &[Message]) -> Option<(ToolCall, Value)> {
    tool_results(messages).into_iter().rev().find(|(call, _)| tool_name_is_mutation(&call.name))
}

fn format_budget_value(value: &Value) -> String {
    let text = match value {
        Value::Object(_) | Value::Array(_) => json_sorted(value),
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        other => repr_value(other),
    };
    let text = strip(&sub(&WHITESPACE_RE, " ", &text)).to_owned();
    if text.chars().count() > MAX_BUDGET_RESULT_CHARS {
        let cut: String = text.chars().take(MAX_BUDGET_RESULT_CHARS - 3).collect();
        return format!("{}...", cut.trim_end());
    }
    text
}

fn budget_result_is_informative(value: &Value) -> bool {
    let text = format_budget_value(value).to_lowercase();
    !text.is_empty() && !UNINFORMATIVE_TOOL_RESULT_PREFIXES.iter().any(|p| text.starts_with(p))
}

fn budget_fallback_text(messages: &[Message], reason: &str) -> String {
    let results = tool_results(messages);
    if results.is_empty() {
        return format!(
            "I could not complete this reliably within the harness step budget ({reason})."
        );
    }
    let mut prioritized: Vec<&(ToolCall, Value)> =
        results.iter().filter(|entry| budget_result_is_informative(&entry.1)).collect();
    if prioritized.len() < MAX_BUDGET_RESULTS {
        let rest: Vec<&(ToolCall, Value)> =
            results.iter().filter(|entry| !prioritized.contains(entry)).collect();
        prioritized.extend(rest);
    }
    let mut seen = HashSet::new();
    let mut rows = Vec::new();
    for (call, value) in prioritized.into_iter().take(MAX_BUDGET_RESULTS) {
        let name = if call.name.is_empty() { "tool" } else { call.name.as_str() };
        let text = format_budget_value(value);
        if seen.insert((name.to_owned(), text.clone())) {
            rows.push(format!("- {name}: {text}"));
        }
    }
    format!("Using the tool results gathered so far:\n{}", rows.join("\n"))
}

/// Python's `int(args.get(key) or default)`, the default when that fails.
fn int_arg(call: &ToolCall, key: &str, default: i64) -> i64 {
    match arg(call, key) {
        None | Some(Value::Null) => default,
        Some(Value::Bool(flag)) => {
            if *flag {
                1
            } else {
                default
            }
        }
        Some(Value::Number(number)) => match number.as_i64() {
            Some(0) => default,
            Some(n) => n,
            None => number
                .as_f64()
                .map_or(default, |f| if f == 0.0 { default } else { f.trunc() as i64 }),
        },
        Some(Value::String(text)) if text.is_empty() => default,
        Some(Value::String(text)) => strip(text).parse().unwrap_or(default),
        Some(_) => default,
    }
}

// --- Middleware ------------------------------------------------------------

/// Fixes small slips in Nemotron's file tool calls and results, Python's
/// `NemotronToolCallShim`: `path` becomes `file_path`, `read_file` gets a
/// `limit` of 500, and empty results say so.
pub struct NemotronToolCallShim;

fn tool_output_is_empty(output: &ToolOutput) -> bool {
    if output.content_blocks.is_empty() {
        return output.content.is_empty();
    }
    output
        .content_blocks
        .iter()
        .all(|block| matches!(block, ContentBlock::Text { text, .. } if text.is_empty()))
}

/// Whether a result is a plain tool message, not Python's `Command`.
fn is_plain_result(output: &ToolOutput) -> bool {
    output.goto.is_none() && output.update == AgentUpdate::default()
}

#[async_trait]
impl Middleware for NemotronToolCallShim {
    fn name(&self) -> String {
        "NemotronToolCallShim".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_wrap_tool_call()
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        let mut request = request;
        if FILE_PATH_TOOLS.contains(&request.call.name.as_str()) {
            let mut args = request.call.args.as_object().cloned().unwrap_or_default();
            let mut changed = false;
            if args.contains_key("path") && !args.contains_key("file_path") {
                if let Some(path) = args.shift_remove("path") {
                    args.insert("file_path".into(), path);
                }
                changed = true;
            }
            if request.call.name == "read_file" && !args.contains_key("limit") {
                args.insert("limit".into(), Value::from(DEFAULT_READ_LIMIT));
                changed = true;
            }
            if changed {
                let call = ToolCall { args: Value::Object(args), ..request.call.clone() };
                request = request.with_call(call);
            }
        }
        let mut output = next.run(request).await?;
        if is_plain_result(&output) && tool_output_is_empty(&output) {
            output.content = EMPTY_TOOL_PLACEHOLDER.to_owned();
            output.content_blocks.clear();
            output.list_content = false;
        }
        Ok(output)
    }
}

/// Tells the model when a `read_file` result filled the whole page, so the
/// file likely goes on, Python's `ReadFileContinuationNoticeMiddleware`.
pub struct ReadFileContinuationNotice;

/// Most explanation lines `read_file` puts above its status header.
const MAX_READ_NOTICE_LINES: usize = 2;

#[async_trait]
impl Middleware for ReadFileContinuationNotice {
    fn name(&self) -> String {
        "ReadFileContinuationNoticeMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_wrap_tool_call()
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        let call = request.call.clone();
        let mut output = next.run(request).await?;
        if !is_plain_result(&output) || call.name != "read_file" {
            return Ok(output);
        }
        let content = output.content.clone();
        if content.is_empty() || content.starts_with("Error") {
            return Ok(output);
        }
        let offset = int_arg(&call, "offset", 0);
        let limit = int_arg(&call, "limit", DEFAULT_READ_LIMIT);
        let header = content
            .splitn(MAX_READ_NOTICE_LINES + 2, '\n')
            .take(MAX_READ_NOTICE_LINES + 1)
            .find_map(|row| captures(&READ_STATUS_HEADER_RE, row));
        let lines = match header {
            Some(groups) => {
                let first: i64 = group(&groups, 1).and_then(|g| g.parse().ok()).unwrap_or(0);
                let last: i64 = group(&groups, 2).and_then(|g| g.parse().ok()).unwrap_or(0);
                last - first + 1
            }
            None => {
                let rows = content.split('\n').filter(|row| search(&NUMBERED_ROW_RE, row));
                i64::try_from(rows.count()).unwrap_or(i64::MAX)
            }
        };
        if lines < limit {
            return Ok(output);
        }
        output.content = format!(
            "{content}\n\n[read_file returned {limit} lines starting at offset {offset}, the \
             per-read limit. The file likely continues past this window. To read further, call \
             read_file again with offset={}. Do not assume you have seen the end of the file.]",
            offset + limit
        );
        output.content_blocks.clear();
        output.list_content = false;
        Ok(output)
    }
}

/// Retries model calls that hit a provider's rate limit, after 4 and then 12
/// seconds, Python's `ModelRateLimitRetryMiddleware`.
pub struct ModelRateLimitRetry {
    retry_delays: Vec<Duration>,
}

impl Default for ModelRateLimitRetry {
    fn default() -> Self {
        Self { retry_delays: vec![Duration::from_secs(4), Duration::from_secs(12)] }
    }
}

impl ModelRateLimitRetry {
    /// With these waits between attempts.
    pub fn new(retry_delays: Vec<Duration>) -> Self {
        Self { retry_delays }
    }
}

/// Python's `_is_rate_limit_exception`: status 429 or a message about a
/// rate limit.
fn is_rate_limit_error(error: &Error) -> bool {
    if let Error::Provider { status: Some(HTTP_TOO_MANY_REQUESTS), .. } = error {
        return true;
    }
    let text = error.to_string().to_lowercase();
    text.contains("rate limit") || text.contains("rate-limit")
}

#[async_trait]
impl Middleware for ModelRateLimitRetry {
    fn name(&self) -> String {
        "ModelRateLimitRetryMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE
    }

    async fn wrap_model_call_extended(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<ExtendedModelResponse> {
        let mut delays = self.retry_delays.iter();
        loop {
            match next.call(request.clone()).await {
                Ok(response) => return Ok(response.into()),
                Err(error) => match delays.next() {
                    Some(delay) if is_rate_limit_error(&error) => tokio::time::sleep(*delay).await,
                    _ => return Err(error),
                },
            }
        }
    }
}

/// Copies tool calls and tool names into the fields ChatNVIDIA's payload
/// reads, Python's `ChatNVIDIAMessageCompatibilityMiddleware`: an AI
/// message's calls into `additional_kwargs["tool_calls"]` in OpenAI's form,
/// a tool result's name into `additional_kwargs["name"]`.
pub struct ChatNvidiaMessageCompatibility;

/// LangChain's `_convert_to_openai_tool_calls`.
fn openai_tool_calls<'a>(calls: impl Iterator<Item = &'a ToolCall>) -> Value {
    Value::Array(
        calls
            .map(|call| {
                serde_json::json!({
                    "type": "function",
                    "id": call.id,
                    "function": {"name": call.name, "arguments": json_dumps(&call.args)},
                })
            })
            .collect(),
    )
}

fn repair_nvidia_message(message: &mut Message) {
    match message {
        Message::Ai(reply) => {
            if reply.tool_calls().next().is_some()
                && !reply.additional_kwargs.contains_key("tool_calls")
            {
                let calls = openai_tool_calls(reply.tool_calls());
                reply.additional_kwargs.insert("tool_calls".into(), calls);
            }
        }
        Message::Tool(result)
            if !result.name.is_empty() && !result.additional_kwargs.contains_key("name") =>
        {
            result.additional_kwargs.insert("name".into(), Value::String(result.name.clone()));
        }
        _ => {}
    }
}

#[async_trait]
impl Middleware for ChatNvidiaMessageCompatibility {
    fn name(&self) -> String {
        "ChatNVIDIAMessageCompatibilityMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE
    }

    async fn wrap_model_call_extended(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<ExtendedModelResponse> {
        request.chat.messages.iter_mut().for_each(repair_nvidia_message);
        next.call(request).await.map(ExtendedModelResponse::from)
    }
}

/// Python's `_strip_reasoning_tags`: moves `<think>` blocks out of a reply
/// whose content is text (Python's string content) into
/// `additional_kwargs["reasoning_content"]`.
fn strip_reasoning_tags(reply: &mut AiMessage) {
    let text_only = reply
        .content
        .iter()
        .all(|block| matches!(block, ContentBlock::Text { .. } | ContentBlock::ToolCall(_)));
    if !text_only {
        return;
    }
    let content = reply.text();
    if !content.to_lowercase().contains("</think>") {
        return;
    }
    let reasoning: Vec<String> = captures_all(&THINK_BLOCK_RE, &content)
        .iter()
        .filter_map(|groups| group(groups, 1).map(|g| strip(g).to_owned()))
        .filter(|part| !part.is_empty())
        .collect();
    let clean = strip(&sub(&THINK_BLOCK_RE, "", &content)).to_owned();
    if clean == content {
        return;
    }
    if !reasoning.is_empty() && !reply.additional_kwargs.contains_key("reasoning_content") {
        reply.additional_kwargs.insert("reasoning_content".into(), reasoning.join("\n\n").into());
    }
    set_text(reply, &clean);
}

/// Replaces the text of a reply, keeping its tool calls.
fn set_text(reply: &mut AiMessage, text: &str) {
    let calls: Vec<ContentBlock> = reply
        .content
        .drain(..)
        .filter(|block| matches!(block, ContentBlock::ToolCall(_)))
        .collect();
    if !text.is_empty() {
        reply.content.push(ContentBlock::text(text));
    }
    reply.content.extend(calls);
}

/// Applies `repair` to every AI message of a response.
fn map_replies(mut response: ModelResponse, repair: impl Fn(&mut AiMessage)) -> ModelResponse {
    for message in &mut response.result {
        if let Message::Ai(reply) = message {
            repair(reply);
        }
    }
    response
}

/// Removes `<think>` blocks left in replies, Python's
/// `NemotronReasoningTagCleanupMiddleware`.
pub struct NemotronReasoningTagCleanup;

#[async_trait]
impl Middleware for NemotronReasoningTagCleanup {
    fn name(&self) -> String {
        "NemotronReasoningTagCleanupMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE
    }

    async fn wrap_model_call_extended(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<ExtendedModelResponse> {
        let response = next.call(request).await?;
        Ok(map_replies(response, strip_reasoning_tags).into())
    }
}

/// Turns tool calls the model wrote as text into real ones, Python's
/// `NemotronTextToolCallParser`: `<function=name><parameter=...>` blocks,
/// `<function><name>...` blocks, and a JSON object with `tool` and `args`
/// (or `cmd`), for tools the request offers.
pub struct NemotronTextToolCallParser;

fn parse_text_tool_calls(content: &str, valid: &BTreeSet<String>) -> (Vec<ToolCall>, String) {
    let mut calls = Vec::new();
    for block in captures_all(&FUNCTION_BLOCK_RE, content) {
        let name = strip_chars(group(&block, 1).unwrap_or(""), "\"'").to_owned();
        if !valid.contains(&name) {
            continue;
        }
        let mut args = Map::new();
        for param in captures_all(&PARAMETER_RE, group(&block, 2).unwrap_or("")) {
            let key = strip_chars(group(&param, 1).unwrap_or(""), "\"'").to_owned();
            args.insert(key, Value::String(strip(group(&param, 2).unwrap_or("")).to_owned()));
        }
        calls.push(ToolCall {
            extras: Default::default(),
            id: new_call_id(),
            name,
            args: Value::Object(args),
        });
    }
    if calls.is_empty() {
        return parse_alternate_text_tool_calls(content, valid);
    }
    let leftover = sub(&FUNCTION_BLOCK_RE, "", content).replace("</tool_call>", "");
    (calls, strip(&leftover).to_owned())
}

fn parse_alternate_text_tool_calls(
    content: &str,
    valid: &BTreeSet<String>,
) -> (Vec<ToolCall>, String) {
    let mut calls = Vec::new();
    for block in captures_all(&ALT_FUNCTION_BLOCK_RE, content) {
        let body = group(&block, 1).unwrap_or("");
        let name = alternate_function_name(body);
        if name.is_empty() || !valid.contains(&name) {
            continue;
        }
        calls.push(ToolCall {
            extras: Default::default(),
            id: new_call_id(),
            name,
            args: Value::Object(alternate_function_args(body)),
        });
    }
    if calls.is_empty() {
        return (Vec::new(), content.to_owned());
    }
    let leftover = sub(&ALT_FUNCTION_BLOCK_RE, "", content).replace("</tool_call>", "");
    (calls, strip(&leftover).to_owned())
}

fn alternate_function_name(body: &str) -> String {
    let Some(groups) = captures(&ALT_NAME_RE, body) else { return String::new() };
    let name =
        group(&groups, 1).filter(|g| !g.is_empty()).or_else(|| group(&groups, 2)).unwrap_or("");
    strip_chars(strip(name), "\"'").to_owned()
}

fn alternate_function_args(body: &str) -> Map<String, Value> {
    let mut args = Map::new();
    for found in captures_all(&ALT_PARAMETER_RE, body) {
        let name = strip_chars(strip(group(&found, 1).unwrap_or("")), "\"'").to_owned();
        let raw = strip(group(&found, 2).unwrap_or(""));
        if !name.is_empty() {
            args.insert(name, Value::String(raw.to_owned()));
            continue;
        }
        if let Some(inline) = captures(&ALT_INLINE_ARG_RE, raw) {
            let key = group(&inline, 1).unwrap_or("").to_owned();
            args.insert(key, Value::String(strip(group(&inline, 2).unwrap_or("")).to_owned()));
        }
    }
    args
}

fn first_json_object(content: &str) -> Option<Map<String, Value>> {
    let (start, end) = (content.find('{')?, content.rfind('}')?);
    if end <= start {
        return None;
    }
    match serde_json::from_str(&content[start..=end]) {
        Ok(Value::Object(object)) => Some(object),
        _ => None,
    }
}

fn parse_json_tool_calls(content: &str, valid: &BTreeSet<String>) -> Vec<ToolCall> {
    let Some(object) = first_json_object(content) else { return Vec::new() };
    let Some(Value::String(name)) = object.get("tool") else { return Vec::new() };
    let name = strip(name);
    if name.is_empty() {
        return Vec::new();
    }
    let name = match name.to_lowercase().as_str() {
        "bash" | "sh" | "shell" => "execute".to_owned(),
        _ => name.to_owned(),
    };
    if !valid.contains(&name) {
        return Vec::new();
    }
    let args = match object.get("args") {
        Some(Value::Object(args)) => args.clone(),
        _ => {
            let command = object
                .get("cmd")
                .filter(|v| langchain::utils::python::truthy(v))
                .or_else(|| object.get("command"));
            match command {
                Some(Value::String(command)) => {
                    Map::from_iter([("command".to_owned(), Value::String(command.clone()))])
                }
                _ => Map::new(),
            }
        }
    };
    vec![ToolCall {
        extras: Default::default(),
        id: new_call_id(),
        name,
        args: Value::Object(args),
    }]
}

fn repair_text_tool_calls(reply: &mut AiMessage, valid: &BTreeSet<String>) {
    if reply.tool_calls().next().is_some() {
        return;
    }
    strip_reasoning_tags(reply);
    let text = reply.text();
    let (mut calls, mut leftover) = parse_text_tool_calls(&text, valid);
    if calls.is_empty() {
        let json_calls = parse_json_tool_calls(&text, valid);
        if !json_calls.is_empty() {
            (calls, leftover) = (json_calls, String::new());
        }
    }
    if calls.is_empty() {
        return;
    }
    // Python sets `content=leftover` and `tool_calls=calls`: other blocks go.
    reply.content.clear();
    if !leftover.is_empty() {
        reply.content.push(ContentBlock::text(leftover));
    }
    reply.content.extend(calls.into_iter().map(ContentBlock::ToolCall));
}

#[async_trait]
impl Middleware for NemotronTextToolCallParser {
    fn name(&self) -> String {
        "NemotronTextToolCallParser".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE
    }

    async fn wrap_model_call_extended(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<ExtendedModelResponse> {
        let valid: BTreeSet<String> = request_tool_names(&request).into_iter().collect();
        let response = next.call(request).await?;
        Ok(map_replies(response, |reply| repair_text_tool_calls(reply, &valid)).into())
    }
}

/// Stops a run whose tool use runs away, before another model call, Python's
/// `NemotronProgressBudgetMiddleware`: after 16 model turns, 48 tool results,
/// or 3 identical tool calls in a row since the user's last message, it
/// answers with the tool results gathered so far.
pub struct NemotronProgressBudget {
    /// Model turns allowed.
    pub max_model_calls: usize,
    /// Tool results allowed.
    pub max_tool_results: usize,
    /// Identical consecutive tool calls allowed.
    pub max_repeated_tool_calls: usize,
}

impl Default for NemotronProgressBudget {
    fn default() -> Self {
        Self {
            max_model_calls: MAX_MODEL_CALLS,
            max_tool_results: MAX_TOOL_RESULTS,
            max_repeated_tool_calls: MAX_REPEATED_TOOL_CALLS,
        }
    }
}

impl NemotronProgressBudget {
    fn exceeded_reason(&self, messages: &[Message]) -> Option<String> {
        let ai = ai_message_count(messages);
        if ai >= self.max_model_calls {
            return Some(format!("{ai} model turns"));
        }
        let tools = tool_message_count(messages);
        if tools >= self.max_tool_results {
            return Some(format!("{tools} tool results"));
        }
        let repeats = max_consecutive_repeated_tool_call_count(messages);
        if repeats >= self.max_repeated_tool_calls {
            return Some(format!("{repeats} repeated identical tool calls"));
        }
        None
    }
}

#[async_trait]
impl Middleware for NemotronProgressBudget {
    fn name(&self) -> String {
        "NemotronProgressBudgetMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        let messages = messages_since_last_user(&request.state.messages);
        if let Some(reason) = self.exceeded_reason(messages) {
            let mut reply = AiMessage::new(budget_fallback_text(messages, &reason));
            reply.name = Some(BUDGET_GUARD_SOURCE.to_owned());
            reply
                .response_metadata
                .insert("nemotron_progress_budget_reason".into(), Value::String(reason));
            return Ok(reply);
        }
        next.run(request).await
    }
}

fn flag(state: &AgentState, key: &str) -> bool {
    state.data.get(key).is_some_and(langchain::utils::python::truthy)
}

/// One-shot fields of [`NemotronPolicyNudge`], private to the run.
#[derive(Debug, Default, Serialize, Deserialize, JsonSchema)]
struct PolicyNudgeState {
    nemotron_transition_nudged: Option<bool>,
    nemotron_action_nudged: Option<Vec<String>>,
    nemotron_tool_chain_nudged: Option<bool>,
    nemotron_domain_tool_nudged: Option<bool>,
}

/// Nudges for common misses, Python's `NemotronPolicyNudgeMiddleware`: on
/// the first turn, prefer the task's own tools over the file tools when the
/// request is not about files, and the file tools when it is; once each,
/// compact before a new task, act when the user asks for an action, carry a
/// chained action out after a lookup, and turn to domain tools after a
/// fruitless file search.
pub struct NemotronPolicyNudge;

impl NemotronPolicyNudge {
    fn first_turn_user_text(request: &ModelRequest) -> Option<String> {
        match messages_since_last_user(&request.state.messages) {
            [message @ Message::Human { .. }] => Some(message.text()),
            _ => None,
        }
    }

    fn should_prefer_domain_tools(request: &ModelRequest) -> bool {
        let Some(user_text) = Self::first_turn_user_text(request) else { return false };
        if search(&FILE_TASK_RE, &user_text) {
            return false;
        }
        let names = request_tool_names(request);
        names.iter().any(|n| FILESYSTEM_TOOLS.contains(&n.as_str()))
            && names.iter().any(|n| tool_name_is_domain(n))
    }

    fn should_prefer_filesystem_tools(request: &ModelRequest) -> bool {
        let Some(user_text) = Self::first_turn_user_text(request) else { return false };
        if !search(&FILESYSTEM_ACCESS_REQUEST_RE, &user_text) {
            return false;
        }
        let names = request_tool_names(request);
        names.iter().any(|n| n == "read_file")
    }

    fn should_compact_on_transition(messages: &[Message]) -> bool {
        if messages.len() < TRANSITION_NUDGE_MIN_MESSAGES {
            return false;
        }
        let humans: Vec<usize> =
            (0..messages.len()).filter(|&i| is_external_human(&messages[i])).collect();
        if humans.len() < TRANSITION_NUDGE_MIN_USER_TURNS {
            return false;
        }
        let Some(&latest) = humans.last() else { return false };
        let user_text = messages[latest].text();
        if iter_tool_calls(&messages[latest..]).iter().any(|c| c.name == "compact_conversation") {
            return false;
        }
        let prior_file_work = iter_tool_calls(&messages[..latest])
            .iter()
            .any(|c| FILESYSTEM_TOOLS.contains(&c.name.as_str()));
        let starts_new_task = search(&COMPACT_NEW_TASK_RE, &user_text);
        let follow_on = search(&FOLLOW_ON_WORK_RE, &user_text);
        let large = search(&COMPACT_LARGE_READ_RE, &user_text);
        let references_file = search(&COMPACT_FILE_REFERENCE_RE, &user_text);
        starts_new_task || (prior_file_work && (follow_on || large || references_file))
    }

    fn transition_nudge(state: &AgentState) -> Option<AgentUpdate> {
        if flag(state, "nemotron_transition_nudged")
            || !Self::should_compact_on_transition(&state.messages)
        {
            return None;
        }
        Some(nudge(
            "This is a long conversation and the latest user request appears to start a new \
             task or substantial follow-on file work. If compact_conversation is available, call \
             it before starting the new work so prior context is compressed instead of carried \
             forward verbatim.",
            TRANSITION_NUDGE_SOURCE,
            &[("nemotron_transition_nudged", Value::Bool(true))],
        ))
    }

    fn action_commit_nudge(state: &AgentState) -> Option<AgentUpdate> {
        let messages = &state.messages;
        let last = messages.last()?;
        if !matches!(last, Message::Human { .. }) || is_internal(last) {
            return None;
        }
        let text = last.text();
        if !search(&ACTION_REQUEST_RE, &text) {
            return None;
        }
        if iter_tool_calls(&messages[..messages.len() - 1]).is_empty() {
            return None;
        }
        let key = format!("{}:{}", messages.len(), text.chars().take(200).collect::<String>());
        let mut nudged: Vec<String> = state
            .data
            .get("nemotron_action_nudged")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        if nudged.contains(&key) {
            return None;
        }
        nudged.push(key);
        Some(nudge(
            "The user is asking you to perform an action now. If the conversation or previous \
             tool results already provide the required identifiers, payment/source details, \
             recipients, or parameters, call the relevant state-changing/API tool instead of \
             replying only with policy explanation or another confirmation request. Ask exactly \
             one missing-field question only if a required argument is still unavailable.",
            ACTION_COMMIT_NUDGE_SOURCE,
            &[("nemotron_action_nudged", Value::from(nudged))],
        ))
    }

    fn tool_chain_nudge(state: &AgentState) -> Option<AgentUpdate> {
        if flag(state, "nemotron_tool_chain_nudged") {
            return None;
        }
        if !matches!(state.messages.last()?, Message::Tool(_)) {
            return None;
        }
        let window = messages_since_last_user(&state.messages);
        if !search(&CHAINED_ACTION_RE, &last_external_human_text(window)) {
            return None;
        }
        let calls = iter_tool_calls(window);
        if calls.is_empty() || calls.iter().any(|c| tool_name_is_mutation(&c.name)) {
            return None;
        }
        Some(nudge(
            "The user's request has a chained action after the information lookup. Use the tool \
             results already gathered as the summary source, then call the requested \
             state-changing tool such as email, send, notify, post, create, schedule, book, \
             cancel, or update. Do not repeat the same lookup unless a required argument for the \
             action is still missing.",
            TOOL_CHAIN_NUDGE_SOURCE,
            &[("nemotron_tool_chain_nudged", Value::Bool(true))],
        ))
    }

    fn domain_tool_completion_nudge(state: &AgentState) -> Option<AgentUpdate> {
        if flag(state, "nemotron_domain_tool_nudged") {
            return None;
        }
        let Message::Tool(last) = state.messages.last()? else { return None };
        let text = last.text().to_lowercase();
        if !UNINFORMATIVE_TOOL_RESULT_PREFIXES.iter().any(|p| text.starts_with(p)) {
            return None;
        }
        let window = messages_since_last_user(&state.messages);
        let call = tool_call_for_message(window, &last.tool_call_id)?;
        if !FILESYSTEM_TOOLS.contains(&call.name.as_str()) {
            return None;
        }
        if !iter_tool_calls(window).iter().any(|c| tool_name_is_domain(&c.name)) {
            return None;
        }
        Some(nudge(
            "The filesystem search did not find useful files. Continue with the available \
             non-filesystem API/domain tools instead of grepping or listing more files. For \
             lookup, ranking, counting, or 'most' questions, enumerate or search for candidate \
             entities with domain tools, fetch details or counts with the matching domain tools, \
             compare the observed results, and answer from those results.",
            DOMAIN_TOOL_NUDGE_SOURCE,
            &[("nemotron_domain_tool_nudged", Value::Bool(true))],
        ))
    }
}

#[async_trait]
impl Middleware for NemotronPolicyNudge {
    fn name(&self) -> String {
        "NemotronPolicyNudgeMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_before_model()
    }

    fn state_schema(&self) -> Result<Option<StateSchema>> {
        Ok(Some(
            StateSchema::of::<PolicyNudgeState>()?
                .private("nemotron_transition_nudged")
                .private("nemotron_action_nudged")
                .private("nemotron_tool_chain_nudged")
                .private("nemotron_domain_tool_nudged"),
        ))
    }

    async fn before_model(&self, state: &AgentState, _context: &Context) -> Result<Hook> {
        let mut merged = AgentUpdate::default();
        let updates = [
            Self::transition_nudge(state),
            Self::action_commit_nudge(state),
            Self::tool_chain_nudge(state),
            Self::domain_tool_completion_nudge(state),
        ];
        for update in updates.into_iter().flatten() {
            merged.messages.extend(update.messages);
            merged.data.extend(update.data);
        }
        Ok(merged.into())
    }

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        if Self::should_prefer_domain_tools(&request) {
            let names: Vec<String> = request_tool_names(&request)
                .into_iter()
                .filter(|n| tool_name_is_domain(n))
                .collect();
            let hint = names.iter().take(12).cloned().collect::<Vec<_>>().join(", ");
            let text = format!(
                "This is not a file or repository-content request. Start with the task-specific \
                 non-filesystem tools instead of ls, glob, grep, or read_file. For ranking, \
                 counting, 'which', or 'most' questions, enumerate or search for candidate \
                 entities with the available domain tools, fetch the relevant details or counts, \
                 compare those observed results, and then answer. Relevant task tools include: \
                 {hint}."
            );
            request.chat.messages.push(named_human(&text, DOMAIN_TOOL_PREFERENCE_SOURCE));
        }
        if Self::should_prefer_filesystem_tools(&request) {
            request.chat.messages.push(named_human(
                "The user is asking for file or path content, and filesystem tools are \
                 available. Do not answer that you lack access before trying the tools. If the \
                 user named a file or path, first call read_file with that path and the requested \
                 pagination/limit. If that fails or the location is ambiguous, use ls or glob to \
                 locate the file, then continue reading until the request is satisfied.",
                FILESYSTEM_REQUEST_NUDGE_SOURCE,
            ));
        }
        next.run(request).await
    }
}

/// A human message with a name, without notification metadata.
fn named_human(text: &str, name: &str) -> Message {
    Message::Human {
        content: vec![ContentBlock::text(text)],
        name: Some(name.to_owned()),
        id: None,
        additional_kwargs: Map::new(),
        response_metadata: Map::new(),
    }
}

/// The run's last message as a final answer: a reply with text and no tool
/// calls, not from the budget guard.
fn final_answer(messages: &[Message]) -> Option<&AiMessage> {
    match messages.last()? {
        Message::Ai(reply) if is_final_answer(reply) => Some(reply),
        _ => None,
    }
}

fn jump_to_model(update: AgentUpdate) -> Hook {
    Hook { update, jump: Some(Jump::Model), ..Hook::default() }
}

#[derive(Debug, Default, Serialize, Deserialize, JsonSchema)]
struct FollowupState {
    nemotron_followup_guard_fired: Option<bool>,
}

/// Sends the model back once when its final answer asks follow-up questions
/// the user already answered, Python's `FollowupDisciplineMiddleware`.
pub struct FollowupDiscipline;

impl FollowupDiscipline {
    fn needs_rewrite(user_text: &str, final_text: &str) -> bool {
        let user_lower = user_text.to_lowercase();
        let has_recurrence = search(&RECURRENCE_RE, user_text);
        let asks_schedule = search(&SCHEDULE_QUESTION_RE, final_text);
        let too_many =
            has_recurrence && question_count(final_text) > MAX_REDUNDANT_FOLLOWUP_QUESTIONS;
        let asks_source_scope = search(&SOURCE_SCOPE_QUESTION_RE, final_text);
        let scope_supplied = search(&SOURCE_SCOPE_SUPPLIED_RE, user_text);
        let analysis_needs_goal = search(&ANALYSIS_REQUEST_RE, user_text)
            && user_lower.contains("data")
            && !search(&ANALYSIS_GOAL_RE, final_text);
        let support_needs_domain =
            search(&SUPPORT_REQUEST_RE, user_text) && !search(&SUPPORT_DOMAIN_RE, final_text);
        let delivery_context = search(&DELIVERY_CONTEXT_RE, user_text);
        let asks_delivery_or_source = search(&DELIVERY_QUESTION_RE, final_text)
            || search(&SOURCE_SCOPE_QUESTION_RE, final_text);
        let recurring_needs_delivery =
            delivery_context && has_recurrence && !asks_delivery_or_source;
        (has_recurrence && asks_schedule)
            || too_many
            || (asks_source_scope && scope_supplied)
            || analysis_needs_goal
            || support_needs_domain
            || recurring_needs_delivery
    }
}

#[async_trait]
impl Middleware for FollowupDiscipline {
    fn name(&self) -> String {
        "FollowupDisciplineMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_after_agent()
    }

    fn state_schema(&self) -> Result<Option<StateSchema>> {
        Ok(Some(StateSchema::of::<FollowupState>()?.private("nemotron_followup_guard_fired")))
    }

    fn can_jump_to(&self, hook: HookKind) -> Vec<Jump> {
        if hook == HookKind::AfterAgent { vec![Jump::Model] } else { Vec::new() }
    }

    async fn after_agent(&self, state: &AgentState, _context: &Context) -> Result<Hook> {
        let messages = &state.messages;
        if flag(state, "nemotron_followup_guard_fired") || repair_loop_risk(messages) {
            return Ok(Hook::default());
        }
        let Some(last) = final_answer(messages) else { return Ok(Hook::default()) };
        let user_text = last_external_human_text(&messages[..messages.len() - 1]);
        let final_text = last.text();
        if satisfies_exact_final_answer_request(&user_text, &final_text)
            || !Self::needs_rewrite(&user_text, &final_text)
        {
            return Ok(Hook::default());
        }
        Ok(jump_to_model(nudge(
            "Rewrite your follow-up so it asks for the smallest useful missing information. Do \
             not re-ask about schedule, cadence, source, or scope when those are already \
             supplied. For vague analysis requests, ask for both the data source and the analysis \
             goal. For support or customer-response improvement requests, ask about the \
             product/domain and the current support surface. For recurring briefs, reports, or \
             monitoring requests with a stated cadence, ask for the missing delivery channel or \
             content/source detail, not the day/time again.",
            FOLLOWUP_GUARD_SOURCE,
            &[("nemotron_followup_guard_fired", Value::Bool(true))],
        )))
    }
}

#[derive(Debug, Default, Serialize, Deserialize, JsonSchema)]
struct EntityState {
    nemotron_entity_pre_nudged: Option<bool>,
    nemotron_entity_guard_fired: Option<bool>,
}

/// Sends the model back once when it answers with opaque or mixed-up entity
/// IDs, Python's `EntityResolutionGuardMiddleware`; before that, once,
/// tells it which lookups are missing.
pub struct EntityResolutionGuard;

/// A map that keeps the order keys were first inserted in, as Python's
/// `dict`.
struct Ordered<K, V>(Vec<(K, V)>);

impl<K: PartialEq, V> Ordered<K, V> {
    fn insert(&mut self, key: K, value: V) {
        match self.0.iter_mut().find(|(k, _)| *k == key) {
            Some(slot) => slot.1 = value,
            None => self.0.push((key, value)),
        }
    }

    fn get(&self, key: &K) -> Option<&V> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
}

impl EntityResolutionGuard {
    fn current_entity_ids(messages: &[Message]) -> Ordered<String, i64> {
        let mut current = Ordered(Vec::new());
        for (call, result) in tool_results(messages) {
            let Some(groups) = captures(&CURRENT_ID_TOOL_RE, &call.name) else { continue };
            if let Some(id) = coerce_int(Some(&result)) {
                current.insert(group(&groups, 1).unwrap_or("").to_owned(), id);
            }
        }
        current
    }

    fn relation_bindings(messages: &[Message]) -> Ordered<(String, i64, String), i64> {
        let mut bindings = Ordered(Vec::new());
        for (call, result) in tool_results(messages) {
            if search(&DISPLAY_TOOL_RE, &call.name) {
                continue;
            }
            let Some(groups) = captures(&RELATION_TOOL_RE, &call.name) else { continue };
            let source = group(&groups, 1).unwrap_or("").to_owned();
            let target = group(&groups, 2).unwrap_or("").to_owned();
            let source_id = coerce_int(arg(&call, &format!("{source}_id")));
            if let (Some(source_id), Some(target_id)) = (source_id, coerce_int(Some(&result))) {
                bindings.insert((source, source_id, target), target_id);
            }
        }
        bindings
    }

    fn display_resolved_ids(messages: &[Message]) -> HashSet<(String, i64)> {
        let mut resolved = HashSet::new();
        for call in iter_tool_calls(messages) {
            let Some(groups) = captures(&DISPLAY_TOOL_ENTITY_RE, &call.name) else { continue };
            let entity = group(&groups, 1).unwrap_or("").to_owned();
            if let Some(id) = coerce_int(arg(call, &format!("{entity}_id"))) {
                resolved.insert((entity, id));
            }
        }
        resolved
    }

    fn missing_current_branch_resolutions(
        messages: &[Message],
        user_text: &str,
        final_text: &str,
    ) -> Vec<String> {
        let user_lower = user_text.to_lowercase();
        let current = Self::current_entity_ids(messages);
        if current.0.is_empty() {
            return Vec::new();
        }
        let bindings = Self::relation_bindings(messages);
        let resolved = Self::display_resolved_ids(messages);
        let final_numbers: HashSet<String> =
            find_all(&LONG_NUMBER_RE, final_text).into_iter().collect();
        let mut missing = Vec::new();
        for (source, source_id) in &current.0 {
            if !user_lower.contains(&format!("current {source}")) {
                continue;
            }
            let targets: BTreeSet<&String> = bindings
                .0
                .iter()
                .filter(|((relation_source, _, target), _)| {
                    relation_source == source && word_in(target, &user_lower)
                })
                .map(|((_, _, target), _)| target)
                .collect();
            for target in targets {
                match bindings.get(&(source.clone(), *source_id, target.clone())) {
                    None => {
                        missing.push(format!("{target} lookup for current {source} {source_id}"))
                    }
                    Some(target_id) if !resolved.contains(&(target.clone(), *target_id)) => {
                        missing.push(format!(
                            "{target}_id {target_id} from current {source} {source_id}"
                        ));
                    }
                    Some(_) => {}
                }
            }
        }
        for ((source, source_id, target), target_id) in &bindings.0 {
            if final_numbers.contains(&target_id.to_string())
                && !resolved.contains(&(target.clone(), *target_id))
            {
                missing.push(format!("{target}_id {target_id} from {source} {source_id}"));
            }
        }
        dedupe(missing)
    }

    fn missing_display_resolutions(
        messages: &[Message],
        user_text: &str,
        final_text: &str,
    ) -> Vec<String> {
        let mut missing = Vec::new();
        let resolved = Self::display_resolved_ids(messages);
        let final_numbers: HashSet<String> =
            find_all(&LONG_NUMBER_RE, final_text).into_iter().collect();
        let user_lower = user_text.to_lowercase();
        for call in iter_tool_calls(messages) {
            let Some(groups) = captures(&ENTITY_TOOL_RE, &call.name) else { continue };
            if search(&DISPLAY_TOOL_RE, &call.name) {
                continue;
            }
            let entity = group(&groups, 1).unwrap_or("").to_owned();
            let asks = Regex::new(&format!(
                r"\b(?:which|what)\s+(?:\w+\s+){{0,4}}{}\b",
                fancy_regex::escape(&entity)
            ))
            .ok()
            .is_some_and(|re| re.is_match(&user_lower).unwrap_or(false));
            let reference = [
                format!("that {entity}"),
                format!("{entity} with"),
                format!("{entity} whose"),
                format!("selected {entity}"),
            ]
            .iter()
            .any(|phrase| user_lower.contains(phrase.as_str()));
            if !asks && !reference {
                continue;
            }
            let Some(id) = coerce_int(arg(call, &format!("{entity}_id"))) else { continue };
            let visible = final_numbers.contains(&id.to_string());
            if (visible || reference) && !resolved.contains(&(entity.clone(), id)) {
                missing.push(format!("{entity}_id {id} title/name"));
            }
        }
        dedupe(missing)
    }

    fn resolution_steps(missing: &[String]) -> String {
        let mut steps = Vec::new();
        for item in missing {
            if let Some(groups) = captures(&RELATION_LOOKUP_ITEM_RE, item) {
                let (target, source, id) =
                    (group(&groups, 1), group(&groups, 2), group(&groups, 3));
                let (target, source, id) =
                    (target.unwrap_or(""), source.unwrap_or(""), id.unwrap_or(""));
                steps.push(format!("call get_{source}_{target} with {source}_id={id}"));
                continue;
            }
            let entity_and_id = captures(&RELATION_ITEM_RE, item)
                .or_else(|| captures(&DISPLAY_ITEM_RE, item))
                .map(|groups| {
                    (
                        group(&groups, 1).unwrap_or("").to_owned(),
                        group(&groups, 2).unwrap_or("").to_owned(),
                    )
                });
            if let Some((entity, id)) = entity_and_id {
                steps.push(format!(
                    "call get_{entity}_title or get_{entity}_name with {entity}_id={id}, whichever \
                     tool exists"
                ));
            }
        }
        dedupe(steps).join("; ")
    }

    fn missing_resolutions(messages: &[Message], user_text: &str, final_text: &str) -> Vec<String> {
        let mut missing = Self::missing_current_branch_resolutions(messages, user_text, final_text);
        missing.extend(Self::missing_display_resolutions(messages, user_text, final_text));
        dedupe(missing)
    }
}

/// Python's `re.search(rf"\b{re.escape(word)}\b", text)`.
fn word_in(word: &str, text: &str) -> bool {
    Regex::new(&format!(r"\b{}\b", fancy_regex::escape(word)))
        .ok()
        .is_some_and(|re| re.is_match(text).unwrap_or(false))
}

#[async_trait]
impl Middleware for EntityResolutionGuard {
    fn name(&self) -> String {
        "EntityResolutionGuardMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_before_model().with_after_agent()
    }

    fn state_schema(&self) -> Result<Option<StateSchema>> {
        Ok(Some(
            StateSchema::of::<EntityState>()?
                .private("nemotron_entity_pre_nudged")
                .private("nemotron_entity_guard_fired"),
        ))
    }

    fn can_jump_to(&self, hook: HookKind) -> Vec<Jump> {
        if hook == HookKind::AfterAgent { vec![Jump::Model] } else { Vec::new() }
    }

    async fn before_model(&self, state: &AgentState, _context: &Context) -> Result<Hook> {
        let messages = &state.messages;
        if flag(state, "nemotron_entity_pre_nudged")
            || !matches!(messages.last(), Some(Message::Tool(_)))
        {
            return Ok(Hook::default());
        }
        let user_text = last_external_human_text(messages);
        let missing = Self::missing_resolutions(messages, &user_text, "");
        if missing.is_empty() {
            return Ok(Hook::default());
        }
        let steps = Self::resolution_steps(&missing);
        Ok(nudge(
            &format!(
                "Before answering, resolve each current-entity or ID branch with its own lookup \
                 result instead of reusing another branch's entity. Missing resolution(s): {}. \
                 Required next lookup(s): {steps}.",
                missing.join(", ")
            ),
            ENTITY_GUARD_SOURCE,
            &[("nemotron_entity_pre_nudged", Value::Bool(true))],
        )
        .into())
    }

    async fn after_agent(&self, state: &AgentState, _context: &Context) -> Result<Hook> {
        let messages = &state.messages;
        if flag(state, "nemotron_entity_guard_fired") || repair_loop_risk(messages) {
            return Ok(Hook::default());
        }
        let Some(last) = final_answer(messages) else { return Ok(Hook::default()) };
        let earlier = &messages[..messages.len() - 1];
        let user_text = last_external_human_text(earlier);
        let missing = Self::missing_resolutions(earlier, &user_text, &last.text());
        if missing.is_empty() {
            return Ok(Hook::default());
        }
        let steps = Self::resolution_steps(&missing);
        Ok(jump_to_model(nudge(
            &format!(
                "Your final answer is using or mixing opaque entity IDs before resolving them to \
                 user-facing details. Keep each branch bound to the ID that produced it. Resolve \
                 these before answering: {}. If a matching name/details lookup tool is available, \
                 call it now, then answer from that result. Required next lookup(s): {steps}. Do \
                 not reuse a name or details from a different entity or question branch.",
                missing.join(", ")
            ),
            ENTITY_GUARD_SOURCE,
            &[("nemotron_entity_guard_fired", Value::Bool(true))],
        )))
    }
}

#[derive(Debug, Default, Serialize, Deserialize, JsonSchema)]
struct FinalGuardState {
    nemotron_final_guard_fired: Option<bool>,
}

/// Sends the model back once when its final answer drops the exact literals
/// or the concrete result of a state-changing tool call, Python's
/// `FinalAnswerGuardMiddleware`.
pub struct FinalAnswerGuard;

#[async_trait]
impl Middleware for FinalAnswerGuard {
    fn name(&self) -> String {
        "FinalAnswerGuardMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_after_agent()
    }

    fn state_schema(&self) -> Result<Option<StateSchema>> {
        Ok(Some(StateSchema::of::<FinalGuardState>()?.private("nemotron_final_guard_fired")))
    }

    fn can_jump_to(&self, hook: HookKind) -> Vec<Jump> {
        if hook == HookKind::AfterAgent { vec![Jump::Model] } else { Vec::new() }
    }

    async fn after_agent(&self, state: &AgentState, _context: &Context) -> Result<Hook> {
        let messages = &state.messages;
        if flag(state, "nemotron_final_guard_fired") || repair_loop_risk(messages) {
            return Ok(Hook::default());
        }
        let Some(last) = final_answer(messages) else { return Ok(Hook::default()) };
        let earlier = &messages[..messages.len() - 1];
        let final_text = last.text();
        let user_text = last_external_human_text(earlier);
        if satisfies_exact_final_answer_request(&user_text, &final_text) {
            return Ok(Hook::default());
        }
        let fired = [("nemotron_final_guard_fired", Value::Bool(true))];
        let lower = final_text.to_lowercase();
        let missing: Vec<String> = mutation_literal_values(&iter_tool_calls(earlier))
            .into_iter()
            .filter(|literal| !lower.contains(&literal.to_lowercase()))
            .collect();
        if !missing.is_empty() {
            return Ok(jump_to_model(nudge(
                &format!(
                    "Your final answer omitted exact literal value(s) from the completed tool \
                     action: {}. Answer again and include each literal exactly, along with the \
                     concrete result.",
                    missing.join(", ")
                ),
                FINAL_GUARD_SOURCE,
                &fired,
            )));
        }
        if let Some((call, value)) = last_domain_mutation_result(earlier) {
            let summary = format_budget_value(&value);
            if !summary.is_empty() && search(&VAGUE_COMPLETION_RE, strip(&final_text)) {
                let name = if call.name.is_empty() { "tool" } else { call.name.as_str() };
                return Ok(jump_to_model(nudge(
                    &format!(
                        "Your final answer should communicate the concrete outcome of the \
                         completed state-changing tool call. Latest mutation tool: {name}. \
                         Observed result: {summary}. Answer again from that result, including \
                         what changed and any important status, amount, date/time, identifier, \
                         or remaining caveat present in the tool result."
                    ),
                    FINAL_GUARD_SOURCE,
                    &fired,
                )));
            }
        }
        Ok(Hook::default())
    }
}

// --- Prompts ---------------------------------------------------------------

const READ_FILE_DESCRIPTION_OVERRIDE: &str = "Reads a file from the filesystem.

Use this tool for text files, source files, documents, images, audio, video, and PDFs.
If the user asks to read, inspect, review, or summarize an entire/whole/full file,
keep reading paginated chunks until you reach EOF or a tool result says the offset
exceeds the file length. A result that contains exactly `limit` numbered source
lines is only one page; continue with `offset + limit` before giving a final
whole-file answer. Use smaller `limit` values for large files to allow automatic
conversation summarization to keep context manageable.

Arguments:
- `file_path`: absolute path to the file.
- `offset`: 0-indexed source line to start from; use for pagination.
- `limit`: maximum source lines to read; use for pagination.

Results are returned with line numbers. Lines longer than 5,000 characters may
be split with continuation markers. Always read a file before editing it.";

const SYSTEM_PROMPT_SUFFIX: &str = r#"<approach>
Plan briefly before acting. When several reads or lookups are independent, issue them as parallel tool calls rather than one at a time.
</approach>

<grounding>
Verify state with tools instead of recalling it. Read files before describing
them, use lookup tools for identifiers, and use mutation tools before saying a
requested change is done.
</grounding>

<loop_control>
If a tool call fails, read the error and change the call before retrying; never
re-issue the same failing call unchanged. If a command times out or the same
error repeats, reduce the input, add a termination condition, or switch
approaches before trying again.
</loop_control>

<tool_selection>
Use filesystem tools only for file, path, repository-content, or document
questions. For API, operational, business-object, or other domain questions,
prefer the task-specific non-filesystem tools. For ranking, counting, "which",
or "most" questions over domain entities, enumerate or search candidate
entities with domain tools, fetch the relevant details or counts with matching
domain tools, compare the observed tool results, and answer from that
comparison.
</tool_selection>

<state_changes>
If the user asks to book, cancel, update, send, notify, create, or otherwise
change external state, the change is complete only after the relevant tool call
succeeds. Do not merely describe the intended action or ask the user to assume it
happened. After a successful mutation, use the tool result as the source of truth
for the final answer.
</state_changes>

<final_answer_completeness>
After tool calls succeed, the final answer must include the concrete result, not
just "done". Preserve short exact literals that identify the completed action,
especially versions, titles, and subjects from the user's request or successful
mutation tool arguments/results. If you used an opaque entity ID and an obvious
name or detail lookup tool is available, resolve the ID to human-readable
details before answering. If the user asked multiple questions, answer each one
from its matching tool output; do not substitute an entity from another subtask.
</final_answer_completeness>

<followup_defaults>
Ask follow-up questions only for information needed to proceed safely or
correctly. Do not re-ask for constraints the user already gave. For broad
analysis requests, ask for both the data source and the analysis goal before
using tools. For recurring reports, summaries, monitoring, or support workflows,
treat a stated cadence as sufficient and ask only for missing content, source,
threshold, delivery, or domain details needed to perform the task.
</followup_defaults>

<context_compaction>
If a long conversation switches to a completely unrelated new task and the
compact_conversation tool is available, call compact_conversation before starting
the new task. Also call compact_conversation before reading or summarizing a
large new file after a long conversation.
</context_compaction>"#;
