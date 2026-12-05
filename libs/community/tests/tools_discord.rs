//! The Discord tools against a local mock of the Discord REST API.

#![cfg(feature = "discord")]
#![allow(clippy::unwrap_used)]

use langchain_community::HttpConfig;
use langchain_community::tools::{
    DiscordChannelSearch, DiscordClient, DiscordGetGuilds, DiscordGetMessages,
    DiscordGetTextChannels, DiscordMentions, DiscordSendMessage,
};
use langchain_core::utils::RetryPolicy;
use langchain_core::{Error, SecretString, Tool};
use serde_json::{Value, json};
use wiremock::matchers::{body_json, header, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

const TOKEN: &str = "discord-bot-secret-token";

fn client(server: &MockServer) -> DiscordClient {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    DiscordClient::with_config(&SecretString::new(TOKEN), config).unwrap()
}

fn messages() -> Value {
    json!([
        {"id": "2", "content": "Deploy is DONE", "timestamp": "t2",
         "author": {"username": "bob", "id": "9"}},
        {"id": "1", "content": "starting deploy", "timestamp": "t1",
         "author": {"username": "alice", "id": "8"}},
        {"id": "0", "content": "lunch?", "timestamp": "t0",
         "author": {"username": "carol", "id": "7"}},
    ])
}

#[tokio::test]
async fn reads_and_searches_messages() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/channels/123/messages"))
        .and(header("authorization", format!("Bot {TOKEN}").as_str()))
        .and(query_param("limit", "5"))
        .respond_with(ResponseTemplate::new(200).set_body_json(messages()))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/channels/456/messages"))
        .and(query_param("limit", "100"))
        .respond_with(ResponseTemplate::new(200).set_body_json(messages()))
        .expect(1)
        .mount(&server)
        .await;
    let client = client(&server).with_channel_id("456").unwrap();
    let get = DiscordGetMessages::new(&client);
    assert_eq!(get.definition().name, "discord-get-messages");
    let text = get.call(json!({"channel_id": "123", "limit": 5})).await.unwrap();
    let read: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        read[0],
        json!({"id": "2", "author": "bob", "content": "Deploy is DONE",
                               "timestamp": "t2"})
    );
    let search = DiscordChannelSearch::new(&client);
    let text = search.call(json!({"query": "deploy"})).await.unwrap();
    let found: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(found.as_array().unwrap().len(), 2);
}

#[tokio::test]
async fn lists_guilds_and_text_channels() {
    let server = MockServer::start().await;
    Mock::given(path("/users/@me/guilds"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([
            {"id": "1", "name": "Home", "icon": null}
        ])))
        .mount(&server)
        .await;
    Mock::given(path("/guilds/77/channels"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([
            {"id": "10", "name": "general", "type": 0},
            {"id": "11", "name": "Voice", "type": 2},
            {"id": "12", "name": "news", "type": 5},
        ])))
        .mount(&server)
        .await;
    let client = client(&server);
    let text = DiscordGetGuilds::new(&client).call(json!({})).await.unwrap();
    assert_eq!(text, r#"[{"id":"1","name":"Home"}]"#);
    let text = DiscordGetTextChannels::new(&client).call(json!({"guild_id": "77"})).await.unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!([{"id": "10", "name": "general"}, {"id": "12", "name": "news"}])
    );
}

#[tokio::test]
async fn refuses_ids_that_are_not_snowflakes() {
    let server = MockServer::start().await;
    let client = client(&server);
    let get = DiscordGetMessages::new(&client);
    for bad in ["../guilds/1", "12/messages", "abc", "", "1".repeat(21).as_str()] {
        let error = get.call(json!({"channel_id": bad})).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)), "{bad}: {error:?}");
    }
    let channels = DiscordGetTextChannels::new(&client);
    assert!(channels.call(json!({"guild_id": "1/../../users/@me"})).await.is_err());
    // No default channel either.
    assert!(get.call(json!({})).await.is_err());
    assert!(server.received_requests().await.unwrap().is_empty());
    assert!(client.clone().with_channel_id("..").is_err());
}

#[tokio::test]
async fn sends_without_pinging_everyone() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/channels/42/messages"))
        .and(header("authorization", format!("Bot {TOKEN}").as_str()))
        .and(body_json(json!({"content": "@everyone hello", "allowed_mentions": {"parse": []}})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id": "m1"})))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/channels/42/messages"))
        .and(body_json(json!({"content": "hi <@9>", "allowed_mentions": {"parse": ["users"]}})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id": "m2"})))
        .expect(1)
        .mount(&server)
        .await;
    assert!(DiscordSendMessage::new(&client(&server)).is_err());
    let client = client(&server).with_channel_id("42").unwrap();
    let send = DiscordSendMessage::new(&client).unwrap();
    assert!(send.requires_approval());
    let text = send.call(json!({"message": "@everyone hello"})).await.unwrap();
    assert_eq!(text, "Message sent successfully. Message id: m1");
    let users = send.clone().with_mentions(DiscordMentions::Users);
    users.call(json!({"message": "hi <@9>"})).await.unwrap();
    let long = "x".repeat(2001);
    assert!(matches!(
        send.call(json!({"message": long})).await.unwrap_err(),
        Error::InvalidInput(_)
    ));
    // The model cannot pick another channel.
    assert!(send.call(json!({"message": "x", "channel_id": "1"})).await.is_err());
    assert_eq!(client.tools().len(), 5);
}

#[tokio::test]
async fn hides_the_token_and_does_not_retry_sends() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(500).set_body_json(json!({"message": format!("bad {TOKEN}")})),
        )
        .expect(1)
        .mount(&server)
        .await;
    let config = HttpConfig::new(server.uri());
    let client = DiscordClient::with_config(&SecretString::new(TOKEN), config)
        .unwrap()
        .with_channel_id("42")
        .unwrap();
    let error =
        DiscordSendMessage::new(&client).unwrap().call(json!({"message": "x"})).await.unwrap_err();
    let shown = format!("{error} {error:?} {client:?}");
    assert!(matches!(error, Error::Tool(_)) && shown.contains("500"), "{shown}");
    assert!(!shown.contains(TOKEN), "{shown}");
}
