//! Gmail tools, like the Gmail toolkit of LangChain (`GmailSearch`,
//! `GmailGetMessage`, `GmailGetThread`, `GmailCreateDraft`,
//! `GmailSendMessage`), over the Gmail REST API v1.
//!
//! # Auth
//!
//! Requests carry an OAuth 2.0 access token for the user's mailbox from a
//! [`TokenSource`] that your application supplies (for example one backed by
//! your own OAuth flow, refreshing tokens with a
//! [`TokenCache`](langchain_http::TokenCache)), or a fixed token with
//! [`GmailClient::from_access_token`]. The token needs a Gmail scope such as
//! `https://www.googleapis.com/auth/gmail.readonly` for reading,
//! `gmail.compose` for drafts and `gmail.send` for sending. No interactive
//! OAuth flow is built in. `GoogleCredentials` of `langchain-google-vertexai`
//! only issues `cloud-platform` tokens without domain-wide delegation, so it
//! cannot be used for Gmail. Tokens are removed from errors.
//!
//! # Safety
//!
//! Message and thread ids from the model are percent-encoded into one path
//! segment. Outgoing mail is built here as an RFC 2822 message: recipients
//! and the subject are refused if they contain line breaks or other control
//! characters (header injection), a non-ASCII subject is encoded (RFC 2047),
//! and the body is sent base64-encoded as `text/plain; charset=UTF-8`.
//! Drafting and sending require approval by default, and are not retried.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE};
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig, StaticToken, TokenSource};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

use super::common::{
    DEFAULT_MAX_OUTPUT_CHARS, approval_setter, default_config, definition, limit_chars, parse_args,
    path_segment, query_string, required, shorten, strip_html, to_json, tool_setters, visible,
};

const PROVIDER: &str = "gmail";
const ENDPOINT: &str = "https://gmail.googleapis.com";
/// Characters of each message body returned to the model.
const MAX_BODY_CHARS: usize = 5000;
/// Largest outgoing body, in bytes.
const MAX_OUTGOING_BYTES: usize = 1_000_000;
const MAX_SUBJECT_CHARS: usize = 500;
const MAX_RECIPIENTS: usize = 100;
const MAX_ADDRESS_BYTES: usize = 320;

/// The connection to one Gmail mailbox, shared by the Gmail tools. Cloning
/// is cheap.
#[derive(Clone)]
pub struct GmailClient {
    /// For reads, with the configured retries.
    read: HttpClient,
    /// For drafts and sending, without retries.
    write: HttpClient,
    /// The encoded user id, `me` unless set.
    user: String,
}

impl fmt::Debug for GmailClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GmailClient").field("user", &self.user).finish_non_exhaustive()
    }
}

impl GmailClient {
    /// A client whose access tokens come from `tokens`.
    pub fn new(tokens: Arc<dyn TokenSource>) -> Result<Self> {
        Self::with_config(tokens, default_config(ENDPOINT))
    }

    /// A client with one fixed access token, which is never refreshed.
    pub fn from_access_token(token: &SecretString) -> Result<Self> {
        Self::new(Arc::new(StaticToken::new(token.clone())))
    }

    /// Uses another endpoint or limits, for example a test server;
    /// `config.base_url` is the origin, without `/gmail/v1`. Writes never
    /// retry, whatever `config.retry` says.
    pub fn with_config(tokens: Arc<dyn TokenSource>, config: HttpConfig) -> Result<Self> {
        let mut once = config.clone();
        once.retry = langchain_core::utils::RetryPolicy::none();
        let build = |config: HttpConfig| -> Result<HttpClient> {
            Ok(HttpClient::new(PROVIDER, config)?.with_token_source(
                "authorization",
                "Bearer ",
                tokens.clone(),
            ))
        };
        Ok(Self { read: build(config)?, write: build(once)?, user: "me".into() })
    }

    /// Acts for another user id (an address the token may act for) instead
    /// of `me`.
    pub fn with_user_id(mut self, user_id: &str) -> Result<Self> {
        self.user = path_segment("user id", user_id)?;
        Ok(self)
    }

    /// All five tools, sharing this client.
    pub fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![
            Arc::new(GmailSearch::new(self)),
            Arc::new(GmailGetMessage::new(self)),
            Arc::new(GmailGetThread::new(self)),
            Arc::new(GmailCreateDraft::new(self)),
            Arc::new(GmailSendMessage::new(self)),
        ]
    }

    fn path(&self, rest: &str) -> String {
        format!("/gmail/v1/users/{}/{rest}", self.user)
    }

    async fn message(&self, id: &str) -> Result<Value> {
        let path = self.path(&format!("messages/{}?format=full", path_segment("message id", id)?));
        self.read.get_json(&path).await.map_err(visible)
    }
}

// ---------------------------------------------------------------- search --

/// What [`GmailSearch`] lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum GmailResource {
    /// Individual messages, with their text.
    #[default]
    Messages,
    /// Conversations, with a snippet each.
    Threads,
}

/// Arguments of [`GmailSearch`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GmailSearchInput {
    /// The Gmail search query, such as `from:alice@example.com is:unread`.
    pub query: String,
    /// Whether to list `messages` (default) or `threads`.
    #[serde(default)]
    pub resource: Option<GmailResource>,
    /// How many results to return (1 to 50, 10 by default).
    #[serde(default)]
    pub max_results: Option<u32>,
}

/// Searches the mailbox with Gmail's query syntax and returns a JSON array:
/// for messages `{id, threadId, subject, from, to, date, snippet, body}`,
/// for threads `{id, snippet}`.
#[derive(Clone)]
pub struct GmailSearch {
    definition: ToolDefinition,
    client: GmailClient,
    max_output_chars: usize,
}

tool_setters!(GmailSearch);

impl fmt::Debug for GmailSearch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GmailSearch").field("name", &self.definition.name).finish_non_exhaustive()
    }
}

impl GmailSearch {
    /// The tool `search_gmail`.
    pub fn new(client: &GmailClient) -> Self {
        let description = "Use this tool to search for email messages or threads. The input \
             must be a valid Gmail query. The output is a JSON list of the requested resource.";
        Self {
            definition: definition::<GmailSearchInput>("search_gmail", description),
            client: client.clone(),
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        }
    }
}

#[async_trait]
impl Tool for GmailSearch {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: GmailSearchInput = parse_args(args)?;
        let query = shorten(required("query", &input.query)?, 1000);
        let max = input.max_results.unwrap_or(10).clamp(1, 50).to_string();
        let resource = input.resource.unwrap_or_default();
        let kind = match resource {
            GmailResource::Messages => "messages",
            GmailResource::Threads => "threads",
        };
        let list = format!("{kind}?{}", query_string(&[("q", &query), ("maxResults", &max)]));
        let reply: Value =
            self.client.read.get_json(&self.client.path(&list)).await.map_err(visible)?;
        let items = reply.get(kind).and_then(Value::as_array).cloned().unwrap_or_default();
        let mut results = Vec::with_capacity(items.len());
        for item in &items {
            let id = item.get("id").and_then(Value::as_str).unwrap_or_default();
            match resource {
                GmailResource::Threads => results.push(json!({
                    "id": id,
                    "snippet": item.get("snippet").and_then(Value::as_str).unwrap_or_default(),
                })),
                GmailResource::Messages => {
                    let message = self.client.message(id).await?;
                    results.push(summarize_message(&message));
                }
            }
        }
        if results.is_empty() {
            return Ok(format!("No {kind} found for the query."));
        }
        Ok(limit_chars(to_json(&results)?, self.max_output_chars))
    }
}

// ------------------------------------------------------------ get message --

/// Arguments of [`GmailGetMessage`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GmailGetMessageInput {
    /// The id of the message, as search returns it.
    pub message_id: String,
}

/// Fetches one message and returns `{id, threadId, subject, from, to, cc,
/// date, snippet, body}` as JSON.
#[derive(Clone)]
pub struct GmailGetMessage {
    definition: ToolDefinition,
    client: GmailClient,
    max_output_chars: usize,
}

tool_setters!(GmailGetMessage);

impl fmt::Debug for GmailGetMessage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GmailGetMessage")
            .field("name", &self.definition.name)
            .finish_non_exhaustive()
    }
}

impl GmailGetMessage {
    /// The tool `gmail_get_message`.
    pub fn new(client: &GmailClient) -> Self {
        let description = "Use this tool to fetch an email by message ID. Returns the thread \
             ID, snippet, body, subject, sender and recipients.";
        Self {
            definition: definition::<GmailGetMessageInput>("gmail_get_message", description),
            client: client.clone(),
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        }
    }
}

#[async_trait]
impl Tool for GmailGetMessage {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: GmailGetMessageInput = parse_args(args)?;
        let message = self.client.message(input.message_id.trim()).await?;
        Ok(limit_chars(to_json(&summarize_message(&message))?, self.max_output_chars))
    }
}

// ------------------------------------------------------------- get thread --

/// Arguments of [`GmailGetThread`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GmailGetThreadInput {
    /// The id of the thread.
    pub thread_id: String,
}

/// Fetches a thread and returns `{id, messages}` as JSON, each message as
/// [`GmailGetMessage`] returns it.
#[derive(Clone)]
pub struct GmailGetThread {
    definition: ToolDefinition,
    client: GmailClient,
    max_output_chars: usize,
}

tool_setters!(GmailGetThread);

impl fmt::Debug for GmailGetThread {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GmailGetThread")
            .field("name", &self.definition.name)
            .finish_non_exhaustive()
    }
}

impl GmailGetThread {
    /// The tool `gmail_get_thread`.
    pub fn new(client: &GmailClient) -> Self {
        let description = "Use this tool to search for email messages. The input must be a \
             thread ID. The output is a JSON object with the thread's messages.";
        Self {
            definition: definition::<GmailGetThreadInput>("gmail_get_thread", description),
            client: client.clone(),
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        }
    }
}

#[async_trait]
impl Tool for GmailGetThread {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: GmailGetThreadInput = parse_args(args)?;
        let id = path_segment("thread id", input.thread_id.trim())?;
        let path = self.client.path(&format!("threads/{id}?format=full"));
        let thread: Value = self.client.read.get_json(&path).await.map_err(visible)?;
        let messages: Vec<Value> = thread
            .get("messages")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .map(summarize_message)
            .collect();
        let result = json!({"id": thread.get("id"), "messages": messages});
        Ok(limit_chars(to_json(&result)?, self.max_output_chars))
    }
}

// ------------------------------------------------------- draft and send --

/// Arguments of [`GmailCreateDraft`] and [`GmailSendMessage`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GmailMessageInput {
    /// The plain text body of the message.
    pub message: String,
    /// The recipients' addresses.
    pub to: Vec<String>,
    /// The subject.
    pub subject: String,
    /// Carbon copy recipients.
    #[serde(default)]
    pub cc: Option<Vec<String>>,
    /// Blind carbon copy recipients.
    #[serde(default)]
    pub bcc: Option<Vec<String>>,
}

/// Creates a draft in the mailbox and returns its id. Requires approval by
/// default.
#[derive(Clone)]
pub struct GmailCreateDraft {
    definition: ToolDefinition,
    client: GmailClient,
    approval: bool,
    max_output_chars: usize,
}

tool_setters!(GmailCreateDraft);
approval_setter!(GmailCreateDraft);

impl fmt::Debug for GmailCreateDraft {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GmailCreateDraft")
            .field("name", &self.definition.name)
            .field("approval", &self.approval)
            .finish_non_exhaustive()
    }
}

impl GmailCreateDraft {
    /// The tool `create_gmail_draft`.
    pub fn new(client: &GmailClient) -> Self {
        let description = "Use this tool to create a draft email with the provided message \
             fields.";
        Self {
            definition: definition::<GmailMessageInput>("create_gmail_draft", description),
            client: client.clone(),
            approval: true,
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        }
    }
}

#[async_trait]
impl Tool for GmailCreateDraft {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    fn requires_approval(&self) -> bool {
        self.approval
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: GmailMessageInput = parse_args(args)?;
        let raw = raw_message(&input)?;
        let path = self.client.path("drafts");
        let reply: Value = self
            .client
            .write
            .post_json(&path, &json!({"message": {"raw": raw}}))
            .await
            .map_err(visible)?;
        let id = reply.get("id").and_then(Value::as_str).unwrap_or_default();
        Ok(limit_chars(format!("Draft created. Draft Id: {id}"), self.max_output_chars))
    }
}

/// Sends a message from the mailbox and returns its id. Requires approval
/// by default.
#[derive(Clone)]
pub struct GmailSendMessage {
    definition: ToolDefinition,
    client: GmailClient,
    approval: bool,
    max_output_chars: usize,
}

tool_setters!(GmailSendMessage);
approval_setter!(GmailSendMessage);

impl fmt::Debug for GmailSendMessage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GmailSendMessage")
            .field("name", &self.definition.name)
            .field("approval", &self.approval)
            .finish_non_exhaustive()
    }
}

impl GmailSendMessage {
    /// The tool `send_gmail_message`.
    pub fn new(client: &GmailClient) -> Self {
        let description = "Use this tool to send email messages. The input is the message, \
             recipients and subject.";
        Self {
            definition: definition::<GmailMessageInput>("send_gmail_message", description),
            client: client.clone(),
            approval: true,
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        }
    }
}

#[async_trait]
impl Tool for GmailSendMessage {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    fn requires_approval(&self) -> bool {
        self.approval
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: GmailMessageInput = parse_args(args)?;
        let raw = raw_message(&input)?;
        let path = self.client.path("messages/send");
        let reply: Value =
            self.client.write.post_json(&path, &json!({"raw": raw})).await.map_err(visible)?;
        let id = reply.get("id").and_then(Value::as_str).unwrap_or_default();
        Ok(limit_chars(format!("Message sent. Message Id: {id}"), self.max_output_chars))
    }
}

// -------------------------------------------------------------- messages --

/// The fields of a Gmail message the model needs, with the text body cut
/// to a bounded length.
fn summarize_message(message: &Value) -> Value {
    let headers = message
        .pointer("/payload/headers")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let header = |name: &str| {
        headers
            .iter()
            .find(|h| {
                h.get("name").and_then(Value::as_str).is_some_and(|n| n.eq_ignore_ascii_case(name))
            })
            .and_then(|h| h.get("value").and_then(Value::as_str))
            .unwrap_or_default()
    };
    let body = message.get("payload").map(body_text).unwrap_or_default();
    json!({
        "id": message.get("id"),
        "threadId": message.get("threadId"),
        "subject": header("Subject"),
        "from": header("From"),
        "to": header("To"),
        "cc": header("Cc"),
        "date": header("Date"),
        "snippet": message.get("snippet").and_then(Value::as_str).unwrap_or_default(),
        "body": shorten(body.trim(), MAX_BODY_CHARS),
    })
}

/// The first `text/plain` part of a payload, else the first `text/html`
/// part without tags; the MIME tree is walked with a stack, not recursion.
fn body_text(payload: &Value) -> String {
    let mut stack = vec![payload];
    let mut html = None;
    // Bounds the walk over hostile messages.
    let mut budget = 1000;
    while let Some(part) = stack.pop() {
        budget -= 1;
        if budget == 0 {
            break;
        }
        let mime = part.get("mimeType").and_then(Value::as_str).unwrap_or_default();
        let data = part.pointer("/body/data").and_then(Value::as_str);
        match (mime, data) {
            ("text/plain", Some(data)) => return decode_body(data),
            ("text/html", Some(data)) if html.is_none() => html = Some(decode_body(data)),
            _ => {}
        }
        if let Some(parts) = part.get("parts").and_then(Value::as_array) {
            // Reversed, so the first part is visited first.
            stack.extend(parts.iter().rev());
        }
    }
    html.map(|h| strip_html(&h)).unwrap_or_default()
}

/// Decodes base64url data with or without padding.
fn decode_body(data: &str) -> String {
    let engine = GeneralPurpose::new(
        &base64::alphabet::URL_SAFE,
        GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
    );
    engine.decode(data.trim()).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default()
}

/// Refuses header values with line breaks or other control characters.
fn check_header(what: &str, value: &str) -> Result<()> {
    if value.chars().any(char::is_control) {
        return Err(Error::InvalidInput(format!(
            "the {what} must not contain line breaks or control characters"
        )));
    }
    Ok(())
}

/// Checks a list of addresses and joins them for a header.
fn address_list(what: &str, addresses: &[String]) -> Result<String> {
    let mut checked = Vec::with_capacity(addresses.len());
    for address in addresses {
        check_header(what, address)?;
        let address = address.trim();
        let valid = !address.is_empty()
            && address.len() <= MAX_ADDRESS_BYTES
            && address.contains('@')
            && !address.contains([',', ';']);
        if !valid {
            return Err(Error::InvalidInput(format!(
                "`{}` is not a valid {what} address",
                shorten(address, 80)
            )));
        }
        checked.push(address);
    }
    Ok(checked.join(", "))
}

/// An RFC 2047 encoded form of a subject that is not ASCII, in encoded
/// words of at most 45 bytes of text, folded onto separate lines.
fn encode_subject(subject: &str) -> String {
    if subject.is_ascii() {
        return subject.to_owned();
    }
    let mut words = Vec::new();
    let mut chunk = String::new();
    for c in subject.chars() {
        if chunk.len() + c.len_utf8() > 45 {
            words.push(format!("=?UTF-8?B?{}?=", STANDARD.encode(&chunk)));
            chunk.clear();
        }
        chunk.push(c);
    }
    if !chunk.is_empty() {
        words.push(format!("=?UTF-8?B?{}?=", STANDARD.encode(&chunk)));
    }
    words.join("\r\n ")
}

/// Builds the RFC 2822 message of `input`, base64url-encoded as the Gmail
/// API's `raw` field expects.
pub(crate) fn raw_message(input: &GmailMessageInput) -> Result<String> {
    if input.to.is_empty() {
        return Err(Error::InvalidInput("the message needs at least one recipient".into()));
    }
    let cc = input.cc.as_deref().unwrap_or_default();
    let bcc = input.bcc.as_deref().unwrap_or_default();
    if input.to.len() + cc.len() + bcc.len() > MAX_RECIPIENTS {
        return Err(Error::InvalidInput(format!("at most {MAX_RECIPIENTS} recipients")));
    }
    check_header("subject", &input.subject)?;
    let subject = input.subject.trim();
    if subject.chars().count() > MAX_SUBJECT_CHARS {
        return Err(Error::InvalidInput(format!(
            "the subject is longer than {MAX_SUBJECT_CHARS} characters"
        )));
    }
    if input.message.len() > MAX_OUTGOING_BYTES {
        return Err(Error::InvalidInput(format!(
            "the message is larger than {MAX_OUTGOING_BYTES} bytes"
        )));
    }
    let mut message = format!("To: {}\r\n", address_list("recipient", &input.to)?);
    if !cc.is_empty() {
        message.push_str(&format!("Cc: {}\r\n", address_list("cc", cc)?));
    }
    if !bcc.is_empty() {
        message.push_str(&format!("Bcc: {}\r\n", address_list("bcc", bcc)?));
    }
    message.push_str(&format!("Subject: {}\r\n", encode_subject(subject)));
    message.push_str("MIME-Version: 1.0\r\n");
    message.push_str("Content-Type: text/plain; charset=\"UTF-8\"\r\n");
    message.push_str("Content-Transfer-Encoding: base64\r\n\r\n");
    let body = STANDARD.encode(input.message.as_bytes());
    for line in body.as_bytes().chunks(76) {
        message.push_str(&String::from_utf8_lossy(line));
        message.push_str("\r\n");
    }
    Ok(URL_SAFE.encode(message.as_bytes()))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn input(to: &[&str], subject: &str, message: &str) -> GmailMessageInput {
        GmailMessageInput {
            message: message.into(),
            to: to.iter().map(|s| (*s).to_owned()).collect(),
            subject: subject.into(),
            cc: None,
            bcc: None,
        }
    }

    fn decoded(raw: &str) -> String {
        String::from_utf8(URL_SAFE.decode(raw).unwrap()).unwrap()
    }

    #[test]
    fn builds_rfc_2822_messages() {
        let mut message = input(&["a@example.com", "Bob <b@example.com>"], "Hi", "Hello\nthere");
        message.cc = Some(vec!["c@example.com".into()]);
        let text = decoded(&raw_message(&message).unwrap());
        assert!(
            text.starts_with("To: a@example.com, Bob <b@example.com>\r\nCc: c@example.com\r\n")
        );
        assert!(text.contains("Subject: Hi\r\n"));
        let body = text.split("\r\n\r\n").nth(1).unwrap().replace("\r\n", "");
        assert_eq!(STANDARD.decode(body).unwrap(), b"Hello\nthere");
    }

    #[test]
    fn encodes_unicode_subjects() {
        let text = decoded(&raw_message(&input(&["a@x.io"], "Grüße ✓", "x")).unwrap());
        let line = text.lines().find(|l| l.starts_with("Subject:")).unwrap();
        assert!(line.starts_with("Subject: =?UTF-8?B?"), "{line}");
        let long = "ü".repeat(100);
        let text = decoded(&raw_message(&input(&["a@x.io"], &long, "x")).unwrap());
        assert!(text.lines().all(|l| l.len() <= 998));
    }

    #[test]
    fn refuses_header_injection() {
        for (to, subject) in [
            ("a@x.io", "Hi\r\nBcc: evil@x.io"),
            ("a@x.io", "Hi\nBcc: evil@x.io"),
            ("a@x.io\r\nBcc: evil@x.io", "Hi"),
            ("a@x.io, evil@x.io", "Hi"),
            ("not-an-address", "Hi"),
            ("a@x.io\u{0}", "Hi"),
        ] {
            assert!(raw_message(&input(&[to], subject, "x")).is_err(), "{to:?} {subject:?}");
        }
        assert!(raw_message(&input(&[], "Hi", "x")).is_err());
    }

    #[test]
    fn reads_bodies_without_recursion() {
        let data = URL_SAFE.encode("plain text");
        let html = URL_SAFE.encode("<p>html <b>text</b></p>");
        let payload = json!({"mimeType": "multipart/alternative", "parts": [
            {"mimeType": "text/html", "body": {"data": html}},
            {"mimeType": "multipart/mixed", "parts": [
                {"mimeType": "text/plain", "body": {"data": data.trim_end_matches('=')}}
            ]}
        ]});
        assert_eq!(body_text(&payload), "plain text");
        let only_html = json!({"mimeType": "text/html", "body": {"data": html}});
        assert_eq!(body_text(&only_html), "html text");
    }
}
