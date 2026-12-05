//! The Gmail and Google Calendar tools against local mocks of the Google
//! APIs: request shape, parsing, header injection, path encoding, and
//! tokens kept out of errors.

#![cfg(any(feature = "gmail", feature = "google-calendar"))]
#![allow(clippy::unwrap_used)]

use langchain_community::HttpConfig;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Error, SecretString, Tool};
use serde_json::{Value, json};
use wiremock::MockServer;

const TOKEN: &str = "ya29.google-secret-token";

#[allow(dead_code)]
fn config(server: &MockServer) -> HttpConfig {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    config
}

#[allow(dead_code)]
fn bearer() -> String {
    format!("Bearer {TOKEN}")
}

#[cfg(feature = "gmail")]
mod gmail {
    use std::sync::Arc;

    use base64::Engine as _;
    use base64::engine::general_purpose::URL_SAFE;
    use langchain_community::tools::{
        GmailClient, GmailCreateDraft, GmailGetMessage, GmailGetThread, GmailSearch,
        GmailSendMessage,
    };
    use langchain_http::StaticToken;
    use wiremock::matchers::{header, method, path, query_param};
    use wiremock::{Mock, ResponseTemplate};

    use super::*;

    fn client(server: &MockServer) -> GmailClient {
        let tokens = Arc::new(StaticToken::new(SecretString::new(TOKEN)));
        GmailClient::with_config(tokens, config(server)).unwrap()
    }

    fn message(id: &str, subject: &str, body: &str) -> Value {
        json!({
            "id": id, "threadId": "t1", "snippet": "snip",
            "payload": {
                "mimeType": "multipart/alternative",
                "headers": [
                    {"name": "Subject", "value": subject},
                    {"name": "From", "value": "alice@example.com"},
                    {"name": "To", "value": "me@example.com"},
                    {"name": "Date", "value": "Mon, 1 Jan 2024 10:00:00 +0000"},
                ],
                "parts": [{"mimeType": "text/plain", "body": {"data": URL_SAFE.encode(body)}}],
            }
        })
    }

    #[tokio::test]
    async fn searches_messages_and_reads_them() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/gmail/v1/users/me/messages"))
            .and(query_param("q", "from:alice is:unread"))
            .and(query_param("maxResults", "5"))
            .and(header("authorization", bearer().as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "messages": [{"id": "m1", "threadId": "t1"}], "resultSizeEstimate": 1
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/gmail/v1/users/me/messages/m1"))
            .and(query_param("format", "full"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(message("m1", "Hello", "Hi there")),
            )
            .expect(2)
            .mount(&server)
            .await;
        let client = client(&server);
        let search = GmailSearch::new(&client);
        assert_eq!(search.definition().name, "search_gmail");
        assert!(!search.requires_approval());
        let args = json!({"query": "from:alice is:unread", "max_results": 5});
        let text = search.call(args).await.unwrap();
        let results: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(results[0]["subject"], "Hello");
        assert_eq!(results[0]["from"], "alice@example.com");
        assert_eq!(results[0]["body"], "Hi there");

        let get = GmailGetMessage::new(&client);
        let text = get.call(json!({"message_id": "m1"})).await.unwrap();
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap()["threadId"], "t1");
    }

    #[tokio::test]
    async fn lists_threads_and_reads_one() {
        let server = MockServer::start().await;
        Mock::given(path("/gmail/v1/users/me/threads"))
            .and(query_param("q", "label:work"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "threads": [{"id": "t1", "snippet": "first"}]
            })))
            .mount(&server)
            .await;
        Mock::given(path("/gmail/v1/users/me/threads/t1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "t1", "messages": [message("m1", "A", "one"), message("m2", "B", "two")]
            })))
            .mount(&server)
            .await;
        let client = client(&server);
        let text = GmailSearch::new(&client)
            .call(json!({"query": "label:work", "resource": "threads"}))
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap(),
            json!([{"id": "t1", "snippet": "first"}])
        );
        let text = GmailGetThread::new(&client).call(json!({"thread_id": "t1"})).await.unwrap();
        let thread: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(thread["messages"][1]["body"], "two");
    }

    #[tokio::test]
    async fn encodes_ids_into_one_path_segment() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(404).set_body_json(json!({
                "error": {"message": "Not Found"}
            })))
            .mount(&server)
            .await;
        let get = GmailGetMessage::new(&client(&server));
        let error = get.call(json!({"message_id": "../../other/messages"})).await.unwrap_err();
        assert!(matches!(&error, Error::Tool(m) if m.contains("404")), "{error:?}");
        let requests = server.received_requests().await.unwrap();
        assert_eq!(
            requests[0].url.path(),
            "/gmail/v1/users/me/messages/..%2F..%2Fother%2Fmessages"
        );
        for bad in ["..", ".", ""] {
            let error = get.call(json!({"message_id": bad})).await.unwrap_err();
            assert!(matches!(error, Error::InvalidInput(_)), "{bad}: {error:?}");
        }
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
        let other = client(&server).with_user_id("a/b@x.io").unwrap();
        let _ = GmailGetThread::new(&other).call(json!({"thread_id": "t"})).await;
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests[1].url.path(), "/gmail/v1/users/a%2Fb%40x.io/threads/t");
    }

    #[tokio::test]
    async fn drafts_and_sends_rfc_2822_messages() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/gmail/v1/users/me/drafts"))
            .and(header("authorization", bearer().as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id": "d1"})))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/gmail/v1/users/me/messages/send"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id": "s1"})))
            .expect(1)
            .mount(&server)
            .await;
        let client = client(&server);
        let draft = GmailCreateDraft::new(&client);
        let send = GmailSendMessage::new(&client);
        assert!(draft.requires_approval() && send.requires_approval());
        assert!(!send.clone().with_approval(false).requires_approval());
        let args = json!({"message": "Hello Bob", "to": ["bob@example.com"],
                          "subject": "Lunch", "cc": ["carol@example.com"]});
        assert_eq!(draft.call(args.clone()).await.unwrap(), "Draft created. Draft Id: d1");
        assert_eq!(send.call(args).await.unwrap(), "Message sent. Message Id: s1");

        let requests = server.received_requests().await.unwrap();
        let body: Value = requests[0].body_json().unwrap();
        let raw = URL_SAFE.decode(body["message"]["raw"].as_str().unwrap()).unwrap();
        let text = String::from_utf8(raw).unwrap();
        assert!(text.starts_with("To: bob@example.com\r\nCc: carol@example.com\r\n"), "{text}");
        assert!(text.contains("\r\nSubject: Lunch\r\n"), "{text}");
        let body: Value = requests[1].body_json().unwrap();
        assert!(body["raw"].is_string());
    }

    #[tokio::test]
    async fn refuses_header_injection_before_sending() {
        let server = MockServer::start().await;
        let send = GmailSendMessage::new(&client(&server));
        for args in [
            json!({"message": "x", "to": ["a@x.io"], "subject": "Hi\r\nBcc: evil@x.io"}),
            json!({"message": "x", "to": ["a@x.io\nBcc: evil@x.io"], "subject": "Hi"}),
            json!({"message": "x", "to": ["a@x.io"], "subject": "Hi", "bcc": ["e@x.io\r\n"]}),
            json!({"message": "x", "to": [], "subject": "Hi"}),
        ] {
            let error = send.call(args).await.unwrap_err();
            assert!(matches!(error, Error::InvalidInput(_)), "{error:?}");
        }
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn hides_the_token_and_does_not_retry_sends() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(503).set_body_json(json!({
                "error": {"message": format!("token {TOKEN} rejected")}
            })))
            .expect(1)
            .mount(&server)
            .await;
        // The read client would retry; sends never do.
        let mut retrying = config(&server);
        retrying.retry = RetryPolicy::default();
        let tokens = Arc::new(StaticToken::new(SecretString::new(TOKEN)));
        let client = GmailClient::with_config(tokens, retrying).unwrap();
        let send = GmailSendMessage::new(&client);
        let args = json!({"message": "x", "to": ["a@x.io"], "subject": "Hi"});
        let error = send.call(args).await.unwrap_err();
        let shown = format!("{error} {error:?}");
        assert!(matches!(error, Error::Tool(_)) && shown.contains("503"), "{shown}");
        assert!(!shown.contains(TOKEN), "{shown}");
        assert!(!format!("{client:?}").contains(TOKEN));
    }
}

#[cfg(feature = "google-calendar")]
mod calendar {
    use std::sync::Arc;

    use langchain_community::tools::{
        GoogleCalendarClient, GoogleCalendarCreate, GoogleCalendarView,
    };
    use langchain_http::StaticToken;
    use wiremock::matchers::{body_json, header, method, path, query_param};
    use wiremock::{Mock, ResponseTemplate};

    use super::*;

    fn client(server: &MockServer) -> GoogleCalendarClient {
        let tokens = Arc::new(StaticToken::new(SecretString::new(TOKEN)));
        GoogleCalendarClient::with_config(tokens, config(server)).unwrap()
    }

    #[tokio::test]
    async fn lists_events() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/calendar/v3/calendars/primary/events"))
            .and(header("authorization", bearer().as_str()))
            .and(query_param("singleEvents", "true"))
            .and(query_param("orderBy", "startTime"))
            .and(query_param("timeMin", "2025-01-01T00:00:00Z"))
            .and(query_param("timeMax", "2025-01-31T00:00:00Z"))
            .and(query_param("q", "standup"))
            .and(query_param("maxResults", "3"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"items": [{
                "id": "e1", "summary": "Standup", "status": "confirmed",
                "start": {"dateTime": "2025-01-02T09:00:00Z"},
                "end": {"dateTime": "2025-01-02T09:15:00Z"},
                "htmlLink": "https://calendar.google.com/e1",
                "attendees": [{"email": "a@x.io"}]
            }]})))
            .expect(1)
            .mount(&server)
            .await;
        let view = GoogleCalendarView::new(&client(&server));
        let args = json!({"time_min": "2025-01-01T00:00:00Z", "time_max": "2025-01-31T00:00:00Z",
                          "query": "standup", "max_results": 3});
        let text = view.call(args).await.unwrap();
        let events: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(events[0]["summary"], "Standup");
        assert_eq!(events[0]["attendees"], json!(["a@x.io"]));
        assert_eq!(events[0]["start"]["dateTime"], "2025-01-02T09:00:00Z");
    }

    #[tokio::test]
    async fn defaults_to_upcoming_events() {
        let server = MockServer::start().await;
        Mock::given(path("/calendar/v3/calendars/primary/events"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"items": []})))
            .mount(&server)
            .await;
        let view = GoogleCalendarView::new(&client(&server));
        assert_eq!(view.call(json!({})).await.unwrap(), "No events found.");
        let requests = server.received_requests().await.unwrap();
        let time_min = requests[0]
            .url
            .query_pairs()
            .find(|(k, _)| k == "timeMin")
            .map(|(_, v)| v.into_owned())
            .unwrap();
        assert!(time_min.len() == 20 && time_min.ends_with('Z'), "{time_min}");
    }

    #[tokio::test]
    async fn creates_events_in_the_configured_calendar() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/calendar/v3/calendars/team%2Fx%40group.calendar.google.com/events"))
            .and(query_param("sendUpdates", "none"))
            .and(body_json(json!({
                "summary": "Review",
                "start": {"dateTime": "2025-02-01T10:00:00", "timeZone": "Europe/Berlin"},
                "end": {"dateTime": "2025-02-01T11:00:00", "timeZone": "Europe/Berlin"},
                "location": "Room 1",
                "attendees": [{"email": "a@x.io"}],
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "e9", "htmlLink": "https://calendar.google.com/e9"
            })))
            .expect(1)
            .mount(&server)
            .await;
        let client = client(&server).with_calendar_id("team/x@group.calendar.google.com").unwrap();
        let create = GoogleCalendarCreate::new(&client);
        assert!(create.requires_approval());
        let args = json!({"summary": "Review", "start": "2025-02-01T10:00:00",
                          "end": "2025-02-01T11:00:00", "time_zone": "Europe/Berlin",
                          "location": "Room 1", "attendees": ["a@x.io"]});
        let text = create.call(args).await.unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap(),
            json!({"status": "created", "id": "e9", "htmlLink": "https://calendar.google.com/e9"})
        );
        let bad = json!({"summary": "x", "start": "2025-02-01", "end": "2025-02-02",
                         "attendees": ["not an email"]});
        assert!(matches!(create.call(bad).await.unwrap_err(), Error::InvalidInput(_)));
        assert!(client.clone().with_calendar_id("..").is_err());
    }

    #[tokio::test]
    async fn hides_the_token_in_errors() {
        let server = MockServer::start().await;
        Mock::given(path("/calendar/v3/calendars/primary/events"))
            .respond_with(ResponseTemplate::new(403).set_body_json(json!({
                "error": {"message": format!("Insufficient scope for {TOKEN}")}
            })))
            .mount(&server)
            .await;
        let view = GoogleCalendarView::new(&client(&server));
        let error = view.call(json!({})).await.unwrap_err();
        let shown = format!("{error} {error:?}");
        assert!(matches!(error, Error::Tool(_)) && shown.contains("403"), "{shown}");
        assert!(!shown.contains(TOKEN), "{shown}");
    }
}
