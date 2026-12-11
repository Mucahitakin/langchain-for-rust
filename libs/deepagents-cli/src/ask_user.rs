//! The `ask_user` tool and its interrupt, Python's `ask_user.py` with the
//! wire types of `_ask_user_types.py`.
//!
//! The tool pauses the run with an interrupt whose value is Python's
//! `AskUserRequest`: `{"type": "ask_user", "questions": [...],
//! "tool_call_id": "..."}`. Resume it with `{"status": "answered",
//! "answers": ["...", ...]}` (one answer per question), `{"status":
//! "cancelled"}`, or `{"status": "error", "error": "..."}`.

use std::sync::Arc;

use async_trait::async_trait;
use langchain::agents::middleware::{
    Hooks, Middleware, ModelRequest, NextModel, NextTool, ToolRequest, system_content_blocks,
};
use langchain::agents::{AgentState, AgentTool, ToolOutput, ToolRuntime};
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::python::repr_value;
use langchain_core::{ContentBlock, Error, Message, Result};
use serde_json::{Map, Value, json};

/// Python's `ASK_USER_TOOL_DESCRIPTION`.
pub const ASK_USER_TOOL_DESCRIPTION: &str = r#"Ask the user one or more questions when you need clarification or input before proceeding.

Each question can be one of:
- "text": Free-form text response from the user
- "multiple_choice": User selects exactly one of the predefined options (an "Other" option is always available)
- "multi_select": User selects one or more of the predefined options (an "Other" free-form option is always available; filling one reveals an "Add another" slot for more custom values)

For "multiple_choice" and "multi_select" questions, provide a list of choices, each with a non-empty "value". For "multiple_choice" the user picks one option or types a custom answer via the "Other" option; for "multi_select" the user toggles one or more of the provided options and may also add one or more custom free-form Other values among the selected values.

A "multi_select" answer is returned as a JSON array of the selected values, e.g. ["a", "b"] (an optional question the user leaves untouched returns []). "multi_select" choice values and custom Other text may themselves contain commas, quotes, and newlines. A "multiple_choice" value is returned on its own with no escaping, so keep that one to a single line.

By default all questions are required. Set "required" to false for optional questions that the user can skip. Do not include "(required)", "(optional)", "- optional", or similar annotations in the question text — the UI renders that separately based on the "required" field.

Use this tool when:
- You need clarification on ambiguous requirements
- You want the user to choose between multiple valid approaches
- You need specific information only the user can provide
- You want to confirm a plan before executing it

Do NOT use this tool for:
- Simple yes/no confirmations (just proceed with your best judgment)
- Questions you can answer yourself from context
- Trivial decisions that don't meaningfully affect the outcome"#;

/// Python's `ASK_USER_SYSTEM_PROMPT`.
pub const ASK_USER_SYSTEM_PROMPT: &str = "## `ask_user`

You have access to the `ask_user` tool to ask the user questions when you need clarification or input.
Use this tool sparingly - only when you genuinely need information from the user that you cannot determine from context.

When using `ask_user`:
- Be concise and specific with your questions
- Use multiple choice when there are clear options and exactly one applies
- Use multi-select when the user may legitimately pick several of the options
- Use text input when you need free-form responses
- Group related questions into a single ask_user call rather than making multiple calls
- Never ask questions you can answer yourself from the available context";

/// Python's `ASK_USER_AUTHORIZATION_METADATA_KEY`.
pub const ASK_USER_AUTHORIZATION_METADATA_KEY: &str = "deepagents_code_ask_user_authorization";
/// Python's `MAX_ASK_USER_AUTHORIZATION_ANSWER_CHARS`.
pub const MAX_ASK_USER_AUTHORIZATION_ANSWER_CHARS: usize = 4000;
/// Python's `MAX_ASK_USER_AUTHORIZATION_QUESTION_CHARS`.
pub const MAX_ASK_USER_AUTHORIZATION_QUESTION_CHARS: usize = 4000;
/// Python's `MAX_ASK_USER_AUTHORIZATION_QUESTION_TOTAL_CHARS`.
pub const MAX_ASK_USER_AUTHORIZATION_QUESTION_TOTAL_CHARS: usize = 8000;
/// Python's `ASK_USER_NO_ANSWER`.
pub const ASK_USER_NO_ANSWER: &str = "(no answer)";
/// Python's `ASK_USER_CANCELLED_ANSWER`.
pub const ASK_USER_CANCELLED_ANSWER: &str = "(cancelled)";
/// Python's `ASK_USER_ERROR_ANSWER_PREFIX`.
pub const ASK_USER_ERROR_ANSWER_PREFIX: &str = "(error: ";
/// Python's `ASK_USER_NOTHING_SELECTED`.
pub const ASK_USER_NOTHING_SELECTED: &str = "(nothing selected)";
/// Python's `USER_PROMPT_METADATA_KEY`: the trusted metadata a client puts
/// on a user message (`additional_kwargs`).
pub const USER_PROMPT_METADATA_KEY: &str = "deepagents_code_user_prompt";
/// Python's `QUESTION_TYPES`.
pub const QUESTION_TYPES: [&str; 3] = ["text", "multiple_choice", "multi_select"];
/// Python's `CHOICE_QUESTION_TYPES`.
pub const CHOICE_QUESTION_TYPES: [&str; 2] = ["multiple_choice", "multi_select"];

const PYDANTIC_DOCS: &str = "https://errors.pydantic.dev/2.14/v/";
/// The schema mismatch prefix the agent's tool node turns into Python's
/// `TOOL_INVOCATION_ERROR_TEMPLATE`.
const SCHEMA_MISMATCH: &str = "arguments do not match the schema";

/// Python's `user_prompt_metadata`: the trusted metadata a client attaches
/// to a user message under [`USER_PROMPT_METADATA_KEY`].
pub fn user_prompt_metadata(
    literal_user_text: &str,
    referenced_paths: &[String],
    turn_id: Option<&str>,
) -> Value {
    json!({
        "literal_user_text": literal_user_text,
        "referenced_paths": referenced_paths,
        "turn_id": turn_id,
    })
}

/// Python's `encode_multi_select_answer`: `json.dumps(values,
/// ensure_ascii=False)`.
pub fn encode_multi_select_answer(values: &[String]) -> String {
    langchain_core::utils::python::json_dumps(&json!(values))
}

/// Python's `decode_multi_select_answer`.
pub fn decode_multi_select_answer(raw: &str) -> Option<Vec<String>> {
    let decoded: Value = crate::skills::pyjson::loads(raw).ok()?;
    decoded.as_array()?.iter().map(|v| v.as_str().map(str::to_owned)).collect()
}

/// Python's `ask_user_answer_is_empty`.
pub fn ask_user_answer_is_empty(answer: &str, question_type: Option<&str>) -> bool {
    if question_type == Some("multi_select") {
        return decode_multi_select_answer(answer).is_none_or(|values| values.is_empty());
    }
    answer.trim().is_empty()
}

/// Python's `format_ask_user_error_answer`.
pub fn format_ask_user_error_answer(detail: &str) -> String {
    format!("{ASK_USER_ERROR_ANSWER_PREFIX}{detail})")
}

/// Python's `format_ask_user_transcript`.
pub fn format_ask_user_transcript(questions: &[Value], answers: &[String]) -> String {
    questions
        .iter()
        .enumerate()
        .map(|(i, question)| {
            let text = question.get("question").and_then(Value::as_str).unwrap_or_default();
            let answer = answers.get(i).map_or(ASK_USER_NO_ANSWER, String::as_str);
            format!("Q: {text}\nA: {answer}")
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// The JSON schema the model is given, Python's tool schema with its
/// references resolved and titles removed (`convert_to_openai_tool`).
pub fn ask_user_parameters() -> Value {
    let choice = json!({
        "description": "A single choice option for a multiple choice or multi-select question.",
        "properties": {
            "value": {
                "description": "The display label for this choice. Also the text returned as the answer when this choice is selected. A 'multi_select' answer is a JSON array, so a value may contain commas, quotes, and newlines; JSON escaping keeps it exact. A 'multiple_choice' value is returned on its own with no escaping, so keep that one to a single line.",
                "type": "string"
            }
        },
        "required": ["value"],
        "type": "object"
    });
    let question = json!({
        "description": "A question to ask the user.",
        "properties": {
            "question": {
                "description": "The question text to display.",
                "minLength": 1,
                "type": "string"
            },
            "type": {
                "description": "Question type. 'text' for free-form input, 'multiple_choice' for picking exactly one predefined option, 'multi_select' for picking one or more predefined options. Both choice types always append an 'Other' free-form option automatically; multi-select can accept multiple custom Other values (filling one reveals another). A 'multi_select' answer comes back as a JSON array of the selected values (including any custom Other text), e.g. [\"a\", \"b\"]; if nothing is selected on an optional question the answer is [].",
                "enum": ["text", "multiple_choice", "multi_select"],
                "type": "string"
            },
            "choices": {
                "description": "Options for 'multiple_choice' and 'multi_select' questions. Every choice needs a non-empty 'value'. An 'Other' free-form option is always appended automatically for both types; multi-select may collect multiple custom Other values. A 'multi_select' answer is a JSON array of the selected values, so values (including custom Other text) may contain commas, quotes, and newlines.",
                "items": choice,
                "type": "array"
            },
            "required": {
                "description": "Whether the user must answer. Defaults to true if omitted.",
                "type": "boolean"
            }
        },
        "required": ["question", "type"],
        "type": "object"
    });
    json!({
        "type": "object",
        "properties": {
            "questions": {
                "description": "Questions to present to the user.",
                "items": question,
                "type": "array"
            }
        },
        "required": ["questions"]
    })
}

/// One Pydantic error.
struct Problem {
    loc: String,
    kind: &'static str,
    message: String,
    input: Value,
}

fn python_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Pydantic's `input_value`: the repr, cut to 25 + `...` + 24 characters
/// past 50.
fn truncated_repr(value: &Value) -> String {
    let repr = repr_value(value);
    let chars: Vec<char> = repr.chars().collect();
    if chars.len() <= 50 {
        return repr;
    }
    let head: String = chars[..25].iter().collect();
    let tail: String = chars[chars.len() - 24..].iter().collect();
    format!("{head}...{tail}")
}

fn validation_error(problems: &[Problem]) -> Error {
    let count = problems.len();
    let mut text =
        format!("{count} validation error{} for _ask_user", if count == 1 { "" } else { "s" });
    for p in problems {
        text.push_str(&format!(
            "\n{}\n  {} [type={}, input_value={}, input_type={}]\n    For further information \
             visit {PYDANTIC_DOCS}{}",
            p.loc,
            p.message,
            p.kind,
            truncated_repr(&p.input),
            python_type(&p.input),
            p.kind
        ));
    }
    Error::InvalidInput(format!("{SCHEMA_MISMATCH}: {text}"))
}

/// Validates the arguments as Python's tool schema does (`ValidatedQuestion`
/// and `_validate_questions`), returning the questions.
///
/// # Errors
///
/// Pydantic's `ValidationError` text, as a schema mismatch.
pub fn validate_questions(args: &Value) -> Result<Vec<Value>> {
    let mut problems = Vec::new();
    let empty = Map::new();
    let object = args.as_object().unwrap_or(&empty);
    let Some(raw) = object.get("questions") else {
        problems.push(Problem {
            loc: "questions".into(),
            kind: "missing",
            message: "Field required".into(),
            input: args.clone(),
        });
        return Err(validation_error(&problems));
    };
    let Some(items) = raw.as_array() else {
        problems.push(Problem {
            loc: "questions".into(),
            kind: "list_type",
            message: "Input should be a valid list".into(),
            input: raw.clone(),
        });
        return Err(validation_error(&problems));
    };
    for (i, item) in items.iter().enumerate() {
        validate_question(&format!("questions.{i}"), item, &mut problems);
    }
    if !problems.is_empty() {
        return Err(validation_error(&problems));
    }
    if items.is_empty() {
        problems.push(Problem {
            loc: "questions".into(),
            kind: "value_error",
            message: "Value error, ask_user requires at least one question".into(),
            input: raw.clone(),
        });
        return Err(validation_error(&problems));
    }
    Ok(items.clone())
}

fn validate_question(loc: &str, item: &Value, problems: &mut Vec<Problem>) {
    let Some(object) = item.as_object() else {
        problems.push(Problem {
            loc: loc.into(),
            kind: "dict_type",
            message: "Input should be a valid dictionary".into(),
            input: item.clone(),
        });
        return;
    };
    let before = problems.len();
    let missing = |field: &str, problems: &mut Vec<Problem>| {
        problems.push(Problem {
            loc: format!("{loc}.{field}"),
            kind: "missing",
            message: "Field required".into(),
            input: item.clone(),
        });
    };
    match object.get("question") {
        None => missing("question", problems),
        Some(Value::String(text)) if text.trim().is_empty() => problems.push(Problem {
            loc: format!("{loc}.question"),
            kind: "value_error",
            message: "Value error, question text must not be blank".into(),
            input: Value::String(text.clone()),
        }),
        Some(Value::String(_)) => {}
        Some(other) => problems.push(Problem {
            loc: format!("{loc}.question"),
            kind: "string_type",
            message: "Input should be a valid string".into(),
            input: other.clone(),
        }),
    }
    match object.get("type") {
        None => missing("type", problems),
        Some(Value::String(kind)) if QUESTION_TYPES.contains(&kind.as_str()) => {}
        Some(other) => problems.push(Problem {
            loc: format!("{loc}.type"),
            kind: "literal_error",
            message: "Input should be 'text', 'multiple_choice' or 'multi_select'".into(),
            input: other.clone(),
        }),
    }
    if let Some(choices) = object.get("choices") {
        match choices.as_array() {
            None => problems.push(Problem {
                loc: format!("{loc}.choices"),
                kind: "list_type",
                message: "Input should be a valid list".into(),
                input: choices.clone(),
            }),
            Some(list) => {
                for (j, choice) in list.iter().enumerate() {
                    validate_choice(&format!("{loc}.choices.{j}"), choice, problems);
                }
            }
        }
    }
    if let Some(required) = object.get("required")
        && !required.is_boolean()
    {
        problems.push(Problem {
            loc: format!("{loc}.required"),
            kind: "bool_type",
            message: "Input should be a valid boolean".into(),
            input: required.clone(),
        });
    }
    if problems.len() > before {
        return;
    }
    // Python's `_validate_question`.
    let kind = object.get("type").and_then(Value::as_str).unwrap_or_default();
    let text = object.get("question").and_then(Value::as_str).unwrap_or_default();
    let has_choices =
        object.get("choices").and_then(Value::as_array).is_some_and(|choices| !choices.is_empty());
    let message = if CHOICE_QUESTION_TYPES.contains(&kind) {
        (!has_choices).then(|| {
            format!(
                "Value error, {kind} question {} requires a non-empty 'choices' list",
                langchain_core::utils::python::repr_str(text)
            )
        })
    } else {
        has_choices.then(|| {
            format!(
                "Value error, {kind} question {} must not define 'choices'",
                langchain_core::utils::python::repr_str(text)
            )
        })
    };
    if let Some(message) = message {
        problems.push(Problem {
            loc: loc.into(),
            kind: "value_error",
            message,
            input: item.clone(),
        });
    }
}

fn validate_choice(loc: &str, choice: &Value, problems: &mut Vec<Problem>) {
    let Some(object) = choice.as_object() else {
        problems.push(Problem {
            loc: loc.into(),
            kind: "dict_type",
            message: "Input should be a valid dictionary".into(),
            input: choice.clone(),
        });
        return;
    };
    match object.get("value") {
        None => problems.push(Problem {
            loc: format!("{loc}.value"),
            kind: "missing",
            message: "Field required".into(),
            input: choice.clone(),
        }),
        Some(Value::String(value)) if value.trim().is_empty() => problems.push(Problem {
            loc: loc.into(),
            kind: "value_error",
            message: format!("Value error, choice has a blank 'value': {}", repr_value(choice)),
            input: choice.clone(),
        }),
        Some(Value::String(_)) => {}
        Some(other) => problems.push(Problem {
            loc: format!("{loc}.value"),
            kind: "string_type",
            message: "Input should be a valid string".into(),
            input: other.clone(),
        }),
    }
}

/// Python's `_active_turn_id`: the `turn_id` of the latest user message
/// that is not a pinned-skill message.
pub fn active_turn_id(state: &AgentState) -> Option<String> {
    for message in state.messages.iter().rev() {
        let Message::Human { additional_kwargs, .. } = message else { continue };
        if additional_kwargs.get("lc_source").and_then(Value::as_str) == Some("pinned_skill") {
            continue;
        }
        let metadata = additional_kwargs.get(USER_PROMPT_METADATA_KEY)?.as_object()?;
        return metadata
            .get("turn_id")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
            .map(str::to_owned);
    }
    None
}

/// Python's `_parse_answers`: the tool's answer for an interrupt response.
/// `thread_id` and `turn_id` are the trusted identities a receipt needs.
pub fn parse_answers(
    response: &Value,
    questions: &[Value],
    tool_call_id: &str,
    thread_id: Option<&str>,
    turn_id: Option<&str>,
) -> ToolOutput {
    let mut status = "answered".to_owned();
    let mut local_error: Option<String> = None;
    let mut client_error: Option<String> = None;
    let mut answers_are_strings = false;
    let mut answers: Vec<String> = Vec::new();
    match response.as_object() {
        None => {
            tracing::error!(
                "ask_user received malformed resume payload (expected dict, got {}); returning \
                 explicit error answers",
                python_type(response)
            );
            status = "error".into();
            local_error = Some("invalid ask_user response payload".into());
        }
        Some(response) => {
            if let Some(Value::String(s)) = response.get("status") {
                status.clone_from(s);
            }
            if status == "error"
                && let Some(Value::String(e)) = response.get("error")
                && !e.is_empty()
            {
                client_error = Some(e.clone());
            }
            match response.get("answers") {
                None => {
                    if status == "answered" {
                        tracing::error!(
                            "ask_user received resume payload without 'answers'; returning \
                             explicit error answers"
                        );
                        status = "error".into();
                        local_error = Some("missing ask_user answers payload".into());
                    }
                }
                Some(Value::Array(raw)) => {
                    answers_are_strings = raw.iter().all(Value::is_string);
                    if !answers_are_strings {
                        let kinds: std::collections::BTreeSet<&str> =
                            raw.iter().filter(|a| !a.is_string()).map(python_type).collect();
                        tracing::warn!(
                            "ask_user received non-string answer element(s) ({}); coercing with \
                             str() and withholding the authorization receipt",
                            kinds.into_iter().collect::<Vec<_>>().join(", ")
                        );
                    }
                    answers = raw
                        .iter()
                        .map(|a| match a {
                            Value::String(s) => s.clone(),
                            other => repr_value(other),
                        })
                        .collect();
                }
                Some(other) => {
                    tracing::error!(
                        "ask_user received non-list 'answers' payload ({}); returning explicit \
                         error answers",
                        python_type(other)
                    );
                    status = "error".into();
                    local_error = Some("invalid ask_user answers payload".into());
                }
            }
            match status.as_str() {
                "cancelled" => {
                    answers = vec![ASK_USER_CANCELLED_ANSWER.to_owned(); questions.len()];
                }
                "answered" => {
                    if answers.len() != questions.len() {
                        tracing::error!(
                            "ask_user answer count mismatch: expected {}, got {}; returning \
                             explicit error answers",
                            questions.len(),
                            answers.len()
                        );
                        local_error = Some(format!(
                            "ask_user answer count mismatch (expected {}, got {})",
                            questions.len(),
                            answers.len()
                        ));
                        status = "error".into();
                    }
                }
                "error" => {}
                other => {
                    tracing::error!(
                        "ask_user received unknown status {}; returning explicit error answers",
                        langchain_core::utils::python::repr_str(other)
                    );
                    answers.clear();
                    status = "error".into();
                    local_error = Some("invalid ask_user response status".into());
                }
            }
        }
    }
    if status == "error" {
        let detail = client_error
            .or(local_error)
            .unwrap_or_else(|| "ask_user interaction failed".to_owned());
        answers = vec![format_ask_user_error_answer(&detail); questions.len()];
    }
    let mut additional_kwargs = Map::new();
    if status == "answered"
        && answers_are_strings
        && answers.len() == questions.len()
        && answers.iter().all(|a| a.chars().count() <= MAX_ASK_USER_AUTHORIZATION_ANSWER_CHARS)
        && let (Some(thread_id), Some(turn_id)) = (thread_id, turn_id)
    {
        additional_kwargs.insert(
            ASK_USER_AUTHORIZATION_METADATA_KEY.into(),
            json!({
                "version": 1,
                "thread_id": thread_id,
                "turn_id": turn_id,
                "tool_call_id": tool_call_id,
                "answers": answers,
            }),
        );
    }
    let text = format_ask_user_transcript(questions, &answers);
    let mut output =
        if status == "error" { ToolOutput::error(text) } else { ToolOutput::from(text) };
    output.additional_kwargs = additional_kwargs;
    output
}

/// The `ask_user` tool.
pub struct AskUserTool {
    definition: ToolDefinition,
}

impl AskUserTool {
    /// The tool with Python's description.
    pub fn new(description: &str) -> Self {
        Self {
            definition: ToolDefinition {
                name: "ask_user".into(),
                description: description.into(),
                parameters: ask_user_parameters(),
            },
        }
    }
}

/// A string field of the run context (typed or a dict).
fn context_string(runtime: &ToolRuntime, name: &str) -> Option<String> {
    let payload = runtime.context.context_any()?;
    let value =
        if let Some(typed) = crate::approvals::mode::CliContext::from_payload(payload.as_ref()) {
            serde_json::to_value(typed).ok()?
        } else {
            payload.downcast_ref::<Value>()?.clone()
        };
    value.get(name).and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_owned)
}

#[async_trait]
impl AgentTool for AskUserTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        let questions = validate_questions(&args)?;
        let request = json!({
            "type": "ask_user",
            "questions": questions,
            "tool_call_id": runtime.call_id,
        });
        let response: Value = runtime.context.interrupt(request)?;
        let execution_thread = runtime.context.thread_id().map(str::to_owned);
        let context_thread = context_string(&runtime, "thread_id");
        let context_turn = context_string(&runtime, "turn_id");
        let active_turn = active_turn_id(&runtime.state);
        let thread_id = execution_thread.filter(|t| Some(t) == context_thread.as_ref());
        let turn_id = context_turn.filter(|t| Some(t) == active_turn.as_ref());
        Ok(parse_answers(
            &response,
            &questions,
            &runtime.call_id,
            thread_id.as_deref(),
            turn_id.as_deref(),
        ))
    }
}

/// Python's `AskUserMiddleware`: the `ask_user` tool and its system prompt.
pub struct AskUser {
    system_prompt: String,
    tool: Arc<AskUserTool>,
}

impl Default for AskUser {
    fn default() -> Self {
        Self::new(ASK_USER_SYSTEM_PROMPT, ASK_USER_TOOL_DESCRIPTION)
    }
}

impl AskUser {
    /// With this prompt and tool description.
    pub fn new(system_prompt: &str, tool_description: &str) -> Self {
        Self {
            system_prompt: system_prompt.to_owned(),
            tool: Arc::new(AskUserTool::new(tool_description)),
        }
    }

    /// The tool, Python's `tools[0]` (the trusted `ask_user` of Auto mode).
    pub fn tool(&self) -> Arc<AskUserTool> {
        Arc::clone(&self.tool)
    }
}

#[async_trait]
impl Middleware for AskUser {
    fn name(&self) -> String {
        "AskUserMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_wrap_tool_call()
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        Ok(vec![Arc::clone(&self.tool) as Arc<dyn AgentTool>])
    }

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<langchain_core::AiMessage> {
        let mut blocks: Vec<ContentBlock> =
            request.system_message.as_ref().map(system_content_blocks).unwrap_or_default();
        let text = if request.system_message.is_some() {
            format!("\n\n{}", self.system_prompt)
        } else {
            self.system_prompt.clone()
        };
        blocks.push(ContentBlock::text(text));
        request.system_message = Some(Message::system_blocks(blocks));
        next.run(request).await
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        let is_ask = request.call.name == "ask_user";
        let output = next.run(request).await?;
        // Python's `_log_rejected_ask_user_call`: only arguments the schema
        // rejected, which never reached the tool.
        if is_ask && output.is_error && output.content.starts_with("Error invoking tool 'ask_user'")
        {
            tracing::warn!("ask_user rejected the model's arguments: {}", output.content);
        }
        Ok(output)
    }
}
