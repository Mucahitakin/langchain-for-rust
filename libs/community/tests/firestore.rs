//! The Firestore history against a local mock of the Firestore REST API,
//! authenticated with a fixed test token.

#![cfg(feature = "firestore")]
#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex};

use langchain_community::HttpConfig;
use langchain_community::chat_message_histories::FirestoreChatMessageHistory;
use langchain_community::chat_message_histories::firestore::GoogleCredentials;
use langchain_core::chat_history::ChatMessageHistory;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Message, SecretString};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path, path_regex};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

const TOKEN: &str = "ya29.firestore-test-token-0123";
const DATABASE: &str = "projects/demo/databases/(default)";

/// Documents by full name.
#[derive(Clone, Default)]
struct FakeFirestore(Arc<Mutex<Vec<(String, Value)>>>);

impl Respond for FakeFirestore {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let body: Value = request.body_json().unwrap();
        let mut documents = self.0.lock().unwrap();
        let url_path = request.url.path().to_owned();
        if url_path.ends_with(":commit") {
            for write in body["writes"].as_array().unwrap() {
                if let Some(update) = write.get("update") {
                    assert_eq!(write["currentDocument"], json!({ "exists": false }));
                    let name = update["name"].as_str().unwrap().to_owned();
                    documents.push((name, update["fields"].clone()));
                } else {
                    let name = write["delete"].as_str().unwrap();
                    documents.retain(|(n, _)| n != name);
                }
            }
            return ResponseTemplate::new(200).set_body_json(json!({ "writeResults": [] }));
        }
        // `/{parent}:runQuery`
        let parent = url_path.trim_start_matches('/').trim_end_matches(":runQuery").to_owned();
        let query = &body["structuredQuery"];
        assert_eq!(query["from"], json!([{ "collectionId": "messages" }]));
        assert_eq!(query["orderBy"][0]["field"]["fieldPath"], "seq");
        let prefix = format!("{parent}/messages/");
        let mut hits: Vec<&(String, Value)> =
            documents.iter().filter(|(name, _)| name.starts_with(&prefix)).collect();
        hits.sort_by_key(|(_, fields)| {
            fields["seq"]["integerValue"].as_str().unwrap().parse::<i64>().unwrap()
        });
        let mut items: Vec<Value> = hits
            .into_iter()
            .map(|(name, fields)| json!({ "document": { "name": name, "fields": fields } }))
            .collect();
        items.push(json!({ "readTime": "2026-01-01T00:00:00Z" }));
        ResponseTemplate::new(200).set_body_json(Value::Array(items))
    }
}

async fn setup() -> (MockServer, FakeFirestore) {
    let server = MockServer::start().await;
    let fake = FakeFirestore::default();
    Mock::given(method("POST"))
        .and(header("authorization", format!("Bearer {TOKEN}").as_str()))
        .and(path_regex(r"^/projects/demo/databases/\(default\)/documents"))
        .respond_with(fake.clone())
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/projects/demo/databases/(default)/documents/chats/broken:runQuery"))
        .respond_with(
            ResponseTemplate::new(403)
                .set_body_json(json!({ "error": { "message": format!("denied for {TOKEN}") } })),
        )
        .with_priority(1)
        .mount(&server)
        .await;
    (server, fake)
}

fn history(server: &MockServer, session: &str) -> FirestoreChatMessageHistory {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    let credentials = GoogleCredentials::from_access_token(SecretString::new(TOKEN));
    FirestoreChatMessageHistory::with_config("demo", "chats", session, &credentials, config)
        .unwrap()
}

#[tokio::test]
async fn appends_reads_and_clears() {
    let (server, fake) = setup().await;
    let history = history(&server, "s1");
    assert!(history.get_messages().await.unwrap().is_empty());
    history.add_messages(vec![Message::human("hi"), Message::ai("hello")]).await.unwrap();
    history.add_message(Message::human("again")).await.unwrap();
    let other = history.session("s2").unwrap();
    other.add_message(Message::human("other")).await.unwrap();
    let texts: Vec<String> =
        history.get_messages().await.unwrap().iter().map(Message::text).collect();
    assert_eq!(texts, ["hi", "hello", "again"]);
    {
        let documents = fake.0.lock().unwrap();
        assert_eq!(documents.len(), 4);
        let name = &documents[0].0;
        assert!(name.starts_with(&format!("{DATABASE}/documents/chats/s1/messages/")), "{name}");
        assert!(documents[0].1["message"]["stringValue"].as_str().unwrap().contains("\"hi\""));
    }
    history.clear().await.unwrap();
    assert!(history.get_messages().await.unwrap().is_empty());
    assert_eq!(other.get_messages().await.unwrap().len(), 1);
    assert_eq!(fake.0.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn rejects_bad_ids_and_keeps_tokens_out_of_errors() {
    let (server, _fake) = setup().await;
    assert!(history(&server, "s1").session("a/b").is_err());
    assert!(history(&server, "s1").session("__x__").is_err());
    let error = history(&server, "broken").get_messages().await.unwrap_err().to_string();
    assert!(error.contains("403"), "{error}");
    assert!(!error.contains(TOKEN), "{error}");
    let named = history(&server, "s1").with_database("other-db").unwrap();
    assert!(format!("{named:?}").contains("projects/demo/databases/other-db"));
}
