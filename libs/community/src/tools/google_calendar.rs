//! Google Calendar tools, like `GoogleCalendarCreateTool` and
//! `GoogleCalendarViewTool` of LangChain JS, over the Google Calendar API
//! v3 (events list and insert). Unlike LangChain JS, which asks a model to
//! turn free text into a request, these tools take typed arguments.
//!
//! # Auth
//!
//! As for the Gmail tools: an OAuth 2.0 access token for the user's
//! calendar from a [`TokenSource`] that your application supplies, or a
//! fixed token with [`GoogleCalendarClient::from_access_token`]. Reading
//! needs the `https://www.googleapis.com/auth/calendar.readonly` scope (or
//! `calendar.events.readonly`), creating needs `calendar.events`. No
//! interactive OAuth flow is built in. Tokens are removed from errors.
//!
//! The calendar id is configured, not chosen by the model, and is
//! percent-encoded into the path. Creating events requires approval by
//! default, is not retried, and does not email attendees unless
//! [`GoogleCalendarCreate::with_send_updates`] says so.

use std::fmt;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig, StaticToken, TokenSource};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::common::{
    DEFAULT_MAX_OUTPUT_CHARS, approval_setter, default_config, definition, limit_chars, parse_args,
    path_segment, query_string, required, shorten, to_json, tool_setters, visible,
};

const PROVIDER: &str = "google_calendar";
const ENDPOINT: &str = "https://www.googleapis.com";
const MAX_DESCRIPTION_CHARS: usize = 1000;
const MAX_ATTENDEES: usize = 100;

/// The connection to one Google calendar, shared by the calendar tools.
/// Cloning is cheap.
#[derive(Clone)]
pub struct GoogleCalendarClient {
    read: HttpClient,
    write: HttpClient,
    /// The encoded calendar id, `primary` unless set.
    calendar: String,
}

impl fmt::Debug for GoogleCalendarClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GoogleCalendarClient")
            .field("calendar", &self.calendar)
            .finish_non_exhaustive()
    }
}

impl GoogleCalendarClient {
    /// A client for the user's primary calendar, with access tokens from
    /// `tokens`.
    pub fn new(tokens: Arc<dyn TokenSource>) -> Result<Self> {
        Self::with_config(tokens, default_config(ENDPOINT))
    }

    /// A client with one fixed access token, which is never refreshed.
    pub fn from_access_token(token: &SecretString) -> Result<Self> {
        Self::new(Arc::new(StaticToken::new(token.clone())))
    }

    /// Uses another endpoint or limits, for example a test server;
    /// `config.base_url` is the origin, without `/calendar/v3`. Event
    /// creation never retries, whatever `config.retry` says.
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
        Ok(Self { read: build(config)?, write: build(once)?, calendar: "primary".into() })
    }

    /// Uses another calendar, such as `team@group.calendar.google.com`.
    pub fn with_calendar_id(mut self, calendar_id: &str) -> Result<Self> {
        self.calendar = path_segment("calendar id", calendar_id)?;
        Ok(self)
    }

    /// Both tools, sharing this client.
    pub fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(GoogleCalendarView::new(self)), Arc::new(GoogleCalendarCreate::new(self))]
    }

    fn events_path(&self) -> String {
        format!("/calendar/v3/calendars/{}/events", self.calendar)
    }
}

/// Arguments of [`GoogleCalendarView`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GoogleCalendarViewInput {
    /// Earliest end time of the events, RFC 3339 (`2025-01-31T09:00:00Z`);
    /// now by default.
    #[serde(default)]
    pub time_min: Option<String>,
    /// Latest start time of the events, RFC 3339.
    #[serde(default)]
    pub time_max: Option<String>,
    /// Free text to look for in the events.
    #[serde(default)]
    pub query: Option<String>,
    /// How many events to return (1 to 100, 10 by default).
    #[serde(default)]
    pub max_results: Option<u32>,
}

/// Lists events of the calendar in order of start time and returns a JSON
/// array of `{id, summary, start, end, location, description, status,
/// htmlLink, attendees}`.
#[derive(Clone)]
pub struct GoogleCalendarView {
    definition: ToolDefinition,
    client: GoogleCalendarClient,
    max_output_chars: usize,
}

tool_setters!(GoogleCalendarView);

impl fmt::Debug for GoogleCalendarView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GoogleCalendarView")
            .field("name", &self.definition.name)
            .finish_non_exhaustive()
    }
}

impl GoogleCalendarView {
    /// The tool `google_calendar_view`.
    pub fn new(client: &GoogleCalendarClient) -> Self {
        let description = "A tool to retrieve Google Calendar events and meetings. Give an \
             optional time range (RFC 3339), search text and number of events; upcoming events \
             are listed by default.";
        Self {
            definition: definition::<GoogleCalendarViewInput>("google_calendar_view", description),
            client: client.clone(),
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        }
    }
}

#[async_trait]
impl Tool for GoogleCalendarView {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: GoogleCalendarViewInput = parse_args(args)?;
        let max = input.max_results.unwrap_or(10).clamp(1, 100).to_string();
        let time_min = match input.time_min.as_deref().map(str::trim) {
            Some(time) if !time.is_empty() => time.to_owned(),
            _ => now_rfc3339()?,
        };
        let mut pairs = vec![
            ("singleEvents", "true"),
            ("orderBy", "startTime"),
            ("maxResults", max.as_str()),
            ("timeMin", time_min.as_str()),
        ];
        if let Some(time_max) = input.time_max.as_deref().map(str::trim).filter(|t| !t.is_empty()) {
            pairs.push(("timeMax", time_max));
        }
        if let Some(query) = input.query.as_deref().map(str::trim).filter(|q| !q.is_empty()) {
            pairs.push(("q", query));
        }
        let path = format!("{}?{}", self.client.events_path(), query_string(&pairs));
        let reply: Value = self.client.read.get_json(&path).await.map_err(visible)?;
        let events: Vec<Value> = reply
            .get("items")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .map(summarize_event)
            .collect();
        if events.is_empty() {
            return Ok("No events found.".into());
        }
        Ok(limit_chars(to_json(&events)?, self.max_output_chars))
    }
}

fn summarize_event(event: &Value) -> Value {
    let text = |name: &str| event.get(name).and_then(Value::as_str).unwrap_or_default();
    let attendees: Vec<&str> = event
        .get("attendees")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default()
        .iter()
        .filter_map(|a| a.get("email").and_then(Value::as_str))
        .collect();
    json!({
        "id": text("id"),
        "summary": text("summary"),
        "start": event.get("start"),
        "end": event.get("end"),
        "location": text("location"),
        "description": shorten(text("description"), MAX_DESCRIPTION_CHARS),
        "status": text("status"),
        "htmlLink": text("htmlLink"),
        "attendees": attendees,
    })
}

/// Arguments of [`GoogleCalendarCreate`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GoogleCalendarCreateInput {
    /// The title of the event.
    pub summary: String,
    /// The start: an RFC 3339 date-time (`2025-01-31T09:00:00+01:00`), or a
    /// date (`2025-01-31`) for an all-day event.
    pub start: String,
    /// The end, in the same form as the start (exclusive for all-day events).
    pub end: String,
    /// IANA time zone of the start and end, such as `Europe/Berlin`.
    #[serde(default)]
    pub time_zone: Option<String>,
    /// Details of the event.
    #[serde(default)]
    pub description: Option<String>,
    /// Where it takes place.
    #[serde(default)]
    pub location: Option<String>,
    /// Email addresses of the attendees.
    #[serde(default)]
    pub attendees: Option<Vec<String>>,
}

/// Creates an event in the calendar and returns `{id, htmlLink}` as JSON.
/// Requires approval by default.
#[derive(Clone)]
pub struct GoogleCalendarCreate {
    definition: ToolDefinition,
    client: GoogleCalendarClient,
    approval: bool,
    send_updates: bool,
    max_output_chars: usize,
}

tool_setters!(GoogleCalendarCreate);
approval_setter!(GoogleCalendarCreate);

impl fmt::Debug for GoogleCalendarCreate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GoogleCalendarCreate")
            .field("name", &self.definition.name)
            .field("approval", &self.approval)
            .field("send_updates", &self.send_updates)
            .finish_non_exhaustive()
    }
}

impl GoogleCalendarCreate {
    /// The tool `google_calendar_create`.
    pub fn new(client: &GoogleCalendarClient) -> Self {
        let description = "A tool for creating Google Calendar events and meetings. Give the \
             title, start and end (RFC 3339 date-times, or dates for all-day events), and \
             optionally a time zone, description, location and attendees.";
        Self {
            definition: definition::<GoogleCalendarCreateInput>(
                "google_calendar_create",
                description,
            ),
            client: client.clone(),
            approval: true,
            send_updates: false,
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        }
    }

    /// Whether Google emails invitations to the attendees (`false` by
    /// default).
    #[must_use]
    pub fn with_send_updates(mut self, send: bool) -> Self {
        self.send_updates = send;
        self
    }
}

#[async_trait]
impl Tool for GoogleCalendarCreate {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    fn requires_approval(&self) -> bool {
        self.approval
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: GoogleCalendarCreateInput = parse_args(args)?;
        let body = event_body(&input)?;
        let send = if self.send_updates { "all" } else { "none" };
        let path =
            format!("{}?{}", self.client.events_path(), query_string(&[("sendUpdates", send)]));
        let reply: Value = self.client.write.post_json(&path, &body).await.map_err(visible)?;
        let result = json!({
            "status": "created",
            "id": reply.get("id"),
            "htmlLink": reply.get("htmlLink"),
        });
        Ok(limit_chars(to_json(&result)?, self.max_output_chars))
    }
}

/// The event resource for `input`.
fn event_body(input: &GoogleCalendarCreateInput) -> Result<Value> {
    let summary = required("summary", &input.summary)?;
    let time_zone = input.time_zone.as_deref().map(str::trim).filter(|z| !z.is_empty());
    let when = |what: &str, value: &str| -> Result<Value> {
        let value = required(what, value)?;
        let is_date = value.len() == 10
            && value
                .bytes()
                .enumerate()
                .all(|(i, b)| if i == 4 || i == 7 { b == b'-' } else { b.is_ascii_digit() });
        let mut time = Map::new();
        if is_date {
            time.insert("date".into(), json!(value));
        } else {
            time.insert("dateTime".into(), json!(value));
        }
        if let Some(zone) = time_zone {
            time.insert("timeZone".into(), json!(zone));
        }
        Ok(Value::Object(time))
    };
    let mut event = json!({
        "summary": summary,
        "start": when("start", &input.start)?,
        "end": when("end", &input.end)?,
    });
    if let Some(object) = event.as_object_mut() {
        if let Some(description) = input.description.as_deref().filter(|d| !d.is_empty()) {
            object.insert("description".into(), json!(description));
        }
        if let Some(location) = input.location.as_deref().filter(|l| !l.is_empty()) {
            object.insert("location".into(), json!(location));
        }
        let attendees = input.attendees.as_deref().unwrap_or_default();
        if attendees.len() > MAX_ATTENDEES {
            return Err(Error::InvalidInput(format!("at most {MAX_ATTENDEES} attendees")));
        }
        let mut list = Vec::with_capacity(attendees.len());
        for email in attendees {
            let email = email.trim();
            if !email.contains('@') || email.chars().any(char::is_control) || email.len() > 320 {
                return Err(Error::InvalidInput(format!(
                    "`{}` is not an email address",
                    shorten(email, 80)
                )));
            }
            list.push(json!({"email": email}));
        }
        if !list.is_empty() {
            object.insert("attendees".into(), Value::Array(list));
        }
    }
    Ok(event)
}

/// The current UTC time as `YYYY-MM-DDTHH:MM:SSZ`.
fn now_rfc3339() -> Result<String> {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| Error::Config("the system clock is before 1970".into()))?
        .as_secs();
    Ok(rfc3339(seconds))
}

/// Formats seconds since the epoch, with the civil-from-days algorithm of
/// Howard Hinnant.
fn rfc3339(seconds: u64) -> String {
    let days = i64::try_from(seconds / 86_400).unwrap_or_default();
    let rest = seconds % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn formats_times() {
        assert_eq!(rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(rfc3339(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(rfc3339(1_735_689_599), "2024-12-31T23:59:59Z");
    }

    #[test]
    fn builds_events() {
        let input = GoogleCalendarCreateInput {
            summary: "Lunch".into(),
            start: "2025-01-31".into(),
            end: "2025-02-01T10:00:00Z".into(),
            time_zone: Some("Europe/Berlin".into()),
            description: None,
            location: Some("Cafe".into()),
            attendees: Some(vec!["a@example.com".into()]),
        };
        let body = event_body(&input).unwrap();
        assert_eq!(body["start"], json!({"date": "2025-01-31", "timeZone": "Europe/Berlin"}));
        assert_eq!(body["end"]["dateTime"], "2025-02-01T10:00:00Z");
        assert_eq!(body["attendees"][0]["email"], "a@example.com");
        assert!(body.get("description").is_none());
    }
}
