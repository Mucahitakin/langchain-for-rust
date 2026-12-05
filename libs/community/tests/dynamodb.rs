//! The DynamoDB history against a local mock of the DynamoDB JSON API that
//! checks every request's Signature Version 4.

#![cfg(feature = "dynamodb")]
#![allow(clippy::unwrap_used)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use langchain_community::HttpConfig;
use langchain_community::chat_message_histories::DynamoDBChatMessageHistory;
use langchain_core::chat_history::ChatMessageHistory;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Message, SecretString};
use langchain_http::SignableRequest;
use langchain_http::aws_sigv4::{AwsCredentials, SigV4Signer};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

const SECRET: &str = "dynamo-secret-access-key-0123";
const TOKEN: &str = "dynamo-session-token-4567";

fn signer() -> SigV4Signer {
    let credentials = AwsCredentials::new("AKIDTEST", SecretString::new(SECRET))
        .with_session_token(SecretString::new(TOKEN));
    SigV4Signer::new(credentials, "us-east-1", "dynamodb").unwrap()
}

/// Parses `YYYYMMDDTHHMMSSZ`.
fn amz_time(text: &str) -> SystemTime {
    let n = |range: std::ops::Range<usize>| text[range].parse::<i64>().unwrap();
    let (y, m, d) = (n(0..4), n(4..6), n(6..8));
    // Days from civil, after Howard Hinnant.
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    let seconds = days * 86_400 + n(9..11) * 3600 + n(11..13) * 60 + n(13..15);
    UNIX_EPOCH + Duration::from_secs(u64::try_from(seconds).unwrap())
}

#[derive(Clone, Default)]
struct FakeDynamo {
    items: Arc<Mutex<HashMap<String, Value>>>,
    targets: Arc<Mutex<Vec<String>>>,
}

impl FakeDynamo {
    /// Recomputes the signature of `request` and compares it.
    fn check_signature(request: &Request) {
        let text = |name: &str| request.headers.get(name).unwrap().to_str().unwrap().to_owned();
        let headers = vec![
            ("content-type".to_owned(), text("content-type")),
            ("x-amz-target".to_owned(), text("x-amz-target")),
        ];
        // wiremock reports `localhost`; the client signed the real host.
        let host = text("host");
        let (name, port) = host.split_once(':').unwrap();
        let mut url = request.url.clone();
        url.set_host(Some(name)).unwrap();
        url.set_port(Some(port.parse().unwrap())).unwrap();
        let signable =
            SignableRequest { method: "POST", url: &url, headers: &headers, body: &request.body };
        let expected = signer().sign_at(&signable, amz_time(&text("x-amz-date"))).unwrap();
        assert_eq!(text("x-amz-security-token"), TOKEN);
        assert_eq!(text("authorization"), expected[2].1);
        assert!(expected[2].1.starts_with("AWS4-HMAC-SHA256 Credential=AKIDTEST/"));
        assert!(expected[2].1.contains(
            "/us-east-1/dynamodb/aws4_request, \
             SignedHeaders=content-type;host;x-amz-date;x-amz-security-token;x-amz-target, \
             Signature="
        ));
    }
}

impl Respond for FakeDynamo {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        Self::check_signature(request);
        let target = request.headers.get("x-amz-target").unwrap().to_str().unwrap().to_owned();
        self.targets.lock().unwrap().push(target.clone());
        let body: Value = request.body_json().unwrap();
        if body["TableName"] != "chats" {
            return ResponseTemplate::new(400).set_body_json(json!({
                "__type": "com.amazonaws.dynamodb.v20120810#ResourceNotFoundException",
                "message": "Requested resource not found",
            }));
        }
        let key = body["Key"].to_string();
        let mut items = self.items.lock().unwrap();
        let reply = match target.as_str() {
            "DynamoDB_20120810.GetItem" => {
                assert_eq!(body["ConsistentRead"], true);
                match items.get(&key) {
                    Some(item) => json!({ "Item": item }),
                    None => json!({}),
                }
            }
            "DynamoDB_20120810.UpdateItem" => {
                let attribute = body["ExpressionAttributeNames"]["#m"].as_str().unwrap().to_owned();
                let new =
                    body["ExpressionAttributeValues"][":new"]["L"].as_array().unwrap().clone();
                let item = items.entry(key).or_insert_with(|| body["Key"].clone());
                let list = item
                    .as_object_mut()
                    .unwrap()
                    .entry(attribute)
                    .or_insert_with(|| json!({ "L": [] }));
                list["L"].as_array_mut().unwrap().extend(new);
                if let Some(ttl) = body["ExpressionAttributeValues"].get(":t") {
                    let name = body["ExpressionAttributeNames"]["#t"].as_str().unwrap();
                    item[name] = ttl.clone();
                }
                json!({})
            }
            "DynamoDB_20120810.DeleteItem" => {
                items.remove(&key);
                json!({})
            }
            _ => {
                return ResponseTemplate::new(400)
                    .set_body_json(json!({ "message": "bad target" }));
            }
        };
        ResponseTemplate::new(200)
            .insert_header("content-type", "application/x-amz-json-1.0")
            .set_body_json(reply)
    }
}

async fn setup() -> (MockServer, FakeDynamo) {
    let server = MockServer::start().await;
    let fake = FakeDynamo::default();
    Mock::given(method("POST"))
        .and(path("/"))
        .and(header("content-type", "application/x-amz-json-1.0"))
        .respond_with(fake.clone())
        .mount(&server)
        .await;
    (server, fake)
}

fn history(server: &MockServer, table: &str, session: &str) -> DynamoDBChatMessageHistory {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    DynamoDBChatMessageHistory::with_config(table, session, signer(), config).unwrap()
}

#[tokio::test]
async fn appends_reads_and_clears_with_signed_requests() {
    let (server, fake) = setup().await;
    let history = history(&server, "chats", "s1");
    assert!(history.get_messages().await.unwrap().is_empty());
    history.add_messages(vec![Message::human("hi"), Message::ai("hello")]).await.unwrap();
    history.add_message(Message::human("again")).await.unwrap();
    let other = history.session("s2").unwrap();
    other.add_message(Message::human("other")).await.unwrap();
    let texts: Vec<String> =
        history.get_messages().await.unwrap().iter().map(Message::text).collect();
    assert_eq!(texts, ["hi", "hello", "again"]);
    assert_eq!(other.get_messages().await.unwrap().len(), 1);
    history.clear().await.unwrap();
    assert!(history.get_messages().await.unwrap().is_empty());
    assert_eq!(other.get_messages().await.unwrap().len(), 1);
    let targets = fake.targets.lock().unwrap().clone();
    assert_eq!(targets[0], "DynamoDB_20120810.GetItem");
    assert_eq!(targets[1], "DynamoDB_20120810.UpdateItem");
    assert!(targets.contains(&"DynamoDB_20120810.DeleteItem".to_owned()));
}

#[tokio::test]
async fn custom_keys_and_ttl() {
    let (server, fake) = setup().await;
    let history = history(&server, "chats", "s1")
        .with_partition_key("pk")
        .unwrap()
        .with_sort_key("sk", "history")
        .unwrap()
        .with_message_attribute("log")
        .unwrap()
        .with_ttl("expires_at", Duration::from_secs(3600))
        .unwrap();
    history.add_message(Message::human("hi")).await.unwrap();
    let items = fake.items.lock().unwrap().clone();
    let item = items.values().next().unwrap();
    assert_eq!(item["pk"], json!({ "S": "s1" }));
    assert_eq!(item["sk"], json!({ "S": "history" }));
    assert_eq!(item["log"]["L"].as_array().unwrap().len(), 1);
    let expires: u64 = item["expires_at"]["N"].as_str().unwrap().parse().unwrap();
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
    assert!((now + 3500..=now + 3700).contains(&expires));
    assert_eq!(history.get_messages().await.unwrap().len(), 1);
}

#[tokio::test]
async fn errors_name_the_problem_without_secrets() {
    let (server, _fake) = setup().await;
    let error = history(&server, "missing", "s1").get_messages().await.unwrap_err();
    let text = format!("{error} {error:?}");
    assert!(text.contains("Requested resource not found"), "{text}");
    assert!(!text.contains(SECRET) && !text.contains(TOKEN), "{text}");
    assert!(
        DynamoDBChatMessageHistory::with_config(
            "a/b",
            "s",
            signer(),
            HttpConfig::new(server.uri())
        )
        .is_err()
    );
    let debug = format!("{:?}", history(&server, "chats", "s"));
    assert!(!debug.contains(SECRET) && !debug.contains(TOKEN), "{debug}");
}
