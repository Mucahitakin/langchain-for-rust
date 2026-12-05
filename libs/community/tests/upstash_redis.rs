//! Upstash Redis history, store and cache against a local mock of the REST
//! API that keeps its data in memory.

#![cfg(feature = "upstash-redis")]
#![allow(clippy::unwrap_used)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::TryStreamExt;
use langchain_community::HttpConfig;
use langchain_community::upstash_redis::{
    UpstashRedisCache, UpstashRedisChatMessageHistory, UpstashRedisClient, UpstashRedisStore,
};
use langchain_core::caches::{CacheKey, ChatCache};
use langchain_core::chat_history::ChatMessageHistory;
use langchain_core::stores::KeyValueStore;
use langchain_core::utils::RetryPolicy;
use langchain_core::{AiMessage, ChatRequest, Message};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

const TOKEN: &str = "upstash-redis-secret-token-0123";

#[derive(Default)]
struct Data {
    strings: HashMap<String, String>,
    lists: HashMap<String, Vec<String>>,
    ttls: HashMap<String, String>,
    log: Vec<Vec<String>>,
}

#[derive(Clone, Default)]
struct FakeRedis(Arc<Mutex<Data>>);

/// `prefix*` with backslash escapes, the only patterns the client sends.
fn glob_prefix(pattern: &str) -> String {
    let body = pattern.strip_suffix('*').unwrap();
    let mut out = String::new();
    let mut chars = body.chars();
    while let Some(c) = chars.next() {
        out.push(if c == '\\' { chars.next().unwrap() } else { c });
    }
    out
}

impl FakeRedis {
    fn run(&self, command: &[Value]) -> Value {
        let args: Vec<String> =
            command.iter().map(|v| v.as_str().unwrap_or(&v.to_string()).to_owned()).collect();
        let mut data = self.0.lock().unwrap();
        data.log.push(args.clone());
        let result = match args[0].as_str() {
            "GET" => json!(data.strings.get(&args[1])),
            "SET" => {
                data.strings.insert(args[1].clone(), args[2].clone());
                if args.len() == 5 {
                    assert_eq!(args[3], "PX");
                    data.ttls.insert(args[1].clone(), args[4].clone());
                }
                json!("OK")
            }
            "MGET" => json!(args[1..].iter().map(|k| data.strings.get(k)).collect::<Vec<_>>()),
            "DEL" => {
                let mut n = 0;
                for key in &args[1..] {
                    n += usize::from(data.strings.remove(key).is_some());
                    n += usize::from(data.lists.remove(key).is_some());
                }
                json!(n)
            }
            "RPUSH" => {
                let list = data.lists.entry(args[1].clone()).or_default();
                list.extend(args[2..].iter().cloned());
                json!(list.len())
            }
            "LRANGE" => json!(data.lists.get(&args[1]).cloned().unwrap_or_default()),
            "PEXPIRE" => {
                data.ttls.insert(args[1].clone(), args[2].clone());
                json!(1)
            }
            "SCAN" => {
                assert_eq!((args[2].as_str(), args[4].as_str()), ("MATCH", "COUNT"));
                let prefix = glob_prefix(&args[3]);
                let mut keys: Vec<&String> = data
                    .strings
                    .keys()
                    .chain(data.lists.keys())
                    .filter(|k| k.starts_with(&prefix))
                    .collect();
                keys.sort();
                // Two pages, to exercise the cursor.
                let half = keys.len() / 2;
                if args[1] == "0" { json!(["7", keys[..half]]) } else { json!(["0", keys[half..]]) }
            }
            _ => return json!({ "error": format!("ERR unknown command {}", args.join(" ")) }),
        };
        json!({ "result": result })
    }
}

impl Respond for FakeRedis {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let body: Value = request.body_json().unwrap();
        let reply = if request.url.path() == "/multi-exec" {
            Value::Array(
                body.as_array().unwrap().iter().map(|c| self.run(c.as_array().unwrap())).collect(),
            )
        } else {
            let reply = self.run(body.as_array().unwrap());
            if reply.get("error").is_some() {
                return ResponseTemplate::new(400).set_body_json(reply);
            }
            reply
        };
        ResponseTemplate::new(200).set_body_json(reply)
    }
}

async fn setup() -> (MockServer, FakeRedis, UpstashRedisClient) {
    let server = MockServer::start().await;
    let fake = FakeRedis::default();
    for route in ["/", "/multi-exec"] {
        Mock::given(method("POST"))
            .and(path(route))
            .and(header("authorization", format!("Bearer {TOKEN}").as_str()))
            .respond_with(fake.clone())
            .mount(&server)
            .await;
    }
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    let client = UpstashRedisClient::with_config(config, &TOKEN.into()).unwrap();
    (server, fake, client)
}

#[tokio::test]
async fn history_round_trips_with_ttl() {
    let (_server, fake, client) = setup().await;
    let history = UpstashRedisChatMessageHistory::new(client, "s1")
        .unwrap()
        .with_ttl(Duration::from_secs(60));
    history.add_messages(vec![Message::human("hi"), Message::ai("hello")]).await.unwrap();
    history.add_message(Message::human("again")).await.unwrap();
    let other = history.session("s2").unwrap();
    other.add_message(Message::human("x")).await.unwrap();
    let texts: Vec<String> =
        history.get_messages().await.unwrap().iter().map(Message::text).collect();
    assert_eq!(texts, ["hi", "hello", "again"]);
    assert_eq!(history.key(), "message_store:s1");
    assert_eq!(fake.0.lock().unwrap().ttls["message_store:s1"], "60000");
    history.clear().await.unwrap();
    assert!(history.get_messages().await.unwrap().is_empty());
    assert_eq!(other.get_messages().await.unwrap().len(), 1);
    assert!(history.session("").is_err());
}

#[tokio::test]
async fn store_round_trips_bytes_and_scans_keys() {
    let (_server, fake, client) = setup().await;
    let store = UpstashRedisStore::new(client.clone()).with_namespace("ns*");
    let bytes = vec![0u8, 255, 10, 13];
    store
        .mset(vec![
            ("a1".into(), bytes.clone()),
            ("a2".into(), b"two".to_vec()),
            ("b".into(), vec![]),
        ])
        .await
        .unwrap();
    // Values are stored base64-encoded under the namespace.
    assert_eq!(fake.0.lock().unwrap().strings["ns*/a1"], "AP8KDQ==");
    let got = store.mget(&["a1".into(), "zz".into(), "b".into()]).await.unwrap();
    assert_eq!(got, [Some(bytes), None, Some(vec![])]);
    let mut keys: Vec<String> =
        store.yield_keys(Some("a")).await.unwrap().try_collect().await.unwrap();
    keys.sort();
    assert_eq!(keys, ["a1", "a2"]);
    // The `*` of the namespace is escaped in the pattern.
    let scans: Vec<String> = fake
        .0
        .lock()
        .unwrap()
        .log
        .iter()
        .filter(|c| c[0] == "SCAN")
        .map(|c| c[3].clone())
        .collect();
    assert_eq!(scans[0], r"ns\*/a*");
    store.mdelete(&["a1".into(), "b".into()]).await.unwrap();
    let all: Vec<String> = store.yield_keys(None).await.unwrap().try_collect().await.unwrap();
    assert_eq!(all, ["a2"]);
    assert!(store.mget(&[]).await.unwrap().is_empty());

    // A value written by another client is reported, not misread.
    fake.0.lock().unwrap().strings.insert("raw".into(), "not base64!".into());
    assert!(UpstashRedisStore::new(client).mget(&["raw".into()]).await.is_err());
}

#[tokio::test]
async fn cache_hits_misses_and_clears() {
    let (_server, fake, client) = setup().await;
    let cache = UpstashRedisCache::new(client)
        .with_prefix("c:")
        .unwrap()
        .with_ttl(Duration::from_millis(1500));
    let key = CacheKey::new("model", &ChatRequest::new(vec![Message::human("q")]));
    assert!(cache.lookup(&key).await.unwrap().is_none());
    cache.update(&key, &AiMessage::new("answer")).await.unwrap();
    assert_eq!(cache.lookup(&key).await.unwrap().unwrap().text(), "answer");
    let stored_key = format!("c:{}", key.digest());
    assert_eq!(fake.0.lock().unwrap().ttls[&stored_key], "1500");
    // An entry for another request under the same hash reads as a miss.
    let other = CacheKey::new("model", &ChatRequest::new(vec![Message::human("other")]));
    let planted = fake.0.lock().unwrap().strings[&stored_key].clone();
    fake.0.lock().unwrap().strings.insert(format!("c:{}", other.digest()), planted);
    assert!(cache.lookup(&other).await.unwrap().is_none());
    fake.0.lock().unwrap().strings.insert("unrelated".into(), "x".into());
    cache.clear().await.unwrap();
    assert!(cache.lookup(&key).await.unwrap().is_none());
    assert!(fake.0.lock().unwrap().strings.contains_key("unrelated"));
}

#[tokio::test]
async fn errors_do_not_leak_the_token() {
    let (_server, _fake, client) = setup().await;
    let error = client.command(&[json!("BOGUS"), json!(TOKEN)]).await.unwrap_err().to_string();
    assert!(error.contains("unknown command"), "{error}");
    assert!(!error.contains(TOKEN), "{error}");
    let error =
        client.transaction(&[vec![json!("BOGUS"), json!(TOKEN)]]).await.unwrap_err().to_string();
    assert!(error.contains("unknown command"), "{error}");
    assert!(!error.contains(TOKEN), "{error}");
}
