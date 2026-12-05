//! The YouTube, Confluence, Jira, Notion, Airtable and Firecrawl loaders
//! against local mocks of their APIs.

#![cfg(any(
    feature = "youtube",
    feature = "confluence",
    feature = "jira",
    feature = "notion-api",
    feature = "airtable",
    feature = "firecrawl"
))]
#![allow(clippy::unwrap_used)]

use langchain_community::HttpConfig;
use langchain_core::utils::RetryPolicy;
#[allow(unused_imports)]
use langchain_core::{BaseLoader, Document, Error, SecretString};
#[allow(unused_imports)]
use serde_json::json;
#[allow(unused_imports)]
use wiremock::matchers::{body_partial_json, header, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[allow(dead_code)]
fn config(server: &MockServer) -> HttpConfig {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    config
}

#[allow(dead_code)]
fn texts(documents: &[Document]) -> Vec<&str> {
    documents.iter().map(|d| d.page_content.as_str()).collect()
}

#[allow(dead_code)]
fn assert_hidden(secret: &str, error: &Error, debug: &str) {
    assert!(!error.to_string().contains(secret), "{error}");
    assert!(!format!("{error:?}").contains(secret), "{error:?}");
    assert!(!debug.contains(secret), "{debug}");
}

#[cfg(feature = "youtube")]
mod youtube {
    use langchain_community::document_loaders::YoutubeLoader;

    use super::*;

    const ID: &str = "dQw4w9WgXcQ";

    fn player(tracks: serde_json::Value) -> Mock {
        Mock::given(method("POST"))
            .and(path("/youtubei/v1/player"))
            .and(body_partial_json(
                json!({"videoId": ID, "context": {"client": {"clientName": "ANDROID"}}}),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "playabilityStatus": {"status": "OK"},
                "captions": {"playerCaptionsTracklistRenderer": {"captionTracks": tracks}},
                "videoDetails": {"title": "Never", "author": "Rick", "viewCount": "42",
                    "lengthSeconds": "213", "channelId": "UC1", "shortDescription": "Song"}
            })))
    }

    #[tokio::test]
    async fn loads_the_preferred_track_with_video_info() {
        let server = MockServer::start().await;
        let base = server.uri();
        let tracks = json!([
            {"baseUrl": format!("{base}/api/timedtext?v={ID}&lang=en&kind=asr&fmt=srv3"), "languageCode": "en", "kind": "asr"},
            {"baseUrl": format!("{base}/api/timedtext?v={ID}&lang=de"), "languageCode": "de"},
            {"baseUrl": format!("{base}/api/timedtext?v={ID}&lang=en-GB&fmt=srv3"), "languageCode": "en-GB"}
        ]);
        player(tracks).expect(1).mount(&server).await;
        Mock::given(method("GET"))
            .and(path("/api/timedtext"))
            .and(query_param("lang", "en-GB"))
            .and(query_param("fmt", "json3"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"events": [
                {"segs": [{"utf8": "We're no"}, {"utf8": " strangers"}]},
                {"segs": [{"utf8": "to love"}]}
            ]})))
            .expect(1)
            .mount(&server)
            .await;
        let loader = YoutubeLoader::with_config(&format!("https://youtu.be/{ID}"), config(&server))
            .unwrap()
            .with_language(["fr", "en"])
            .with_video_info(true);
        let documents = loader.load().await.unwrap();
        assert_eq!(texts(&documents), ["We're no strangers to love"]);
        let metadata = &documents[0].metadata;
        assert_eq!(metadata["source"], format!("https://www.youtube.com/watch?v={ID}"));
        assert_eq!(metadata["language"], "en-GB");
        assert_eq!(metadata["generated"], false);
        assert_eq!(metadata["title"], "Never");
        assert_eq!(metadata["author"], "Rick");
        assert_eq!(metadata["view_count"], 42);
    }

    #[tokio::test]
    async fn reports_missing_languages_foreign_hosts_and_unplayable_videos() {
        let server = MockServer::start().await;
        let tracks =
            json!([{"baseUrl": "https://evil.test/api/timedtext?lang=de", "languageCode": "de"}]);
        player(tracks).mount(&server).await;
        let loader = YoutubeLoader::with_config(ID, config(&server)).unwrap();
        let error = loader.load().await.unwrap_err();
        assert!(error.to_string().contains("\"de\""), "{error}");
        let foreign = loader.with_language(["de"]).load().await.unwrap_err();
        assert!(foreign.to_string().contains("another host"), "{foreign}");

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/youtubei/v1/player"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "playabilityStatus": {"status": "LOGIN_REQUIRED", "reason": "Sign in"}
            })))
            .mount(&server)
            .await;
        let error =
            YoutubeLoader::with_config(ID, config(&server)).unwrap().load().await.unwrap_err();
        assert!(error.to_string().contains("LOGIN_REQUIRED"), "{error}");
        for bad in ["../../../etc", "https://www.youtube.com/watch?v=../x/../y12"] {
            assert!(YoutubeLoader::new(bad).is_err(), "{bad}");
        }
    }
}

#[cfg(any(feature = "confluence", feature = "jira"))]
fn basic(user: &str, token: &str) -> String {
    use std::fmt::Write as _;
    // A small base64 encoder, so the test does not trust the code under test.
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let input = format!("{user}:{token}").into_bytes();
    let mut out = String::new();
    for chunk in input.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(char::from(TABLE[(n >> (18 - 6 * i) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    let mut header = String::new();
    let _ = write!(header, "Basic {out}");
    header
}

#[cfg(feature = "confluence")]
mod confluence {
    use langchain_community::document_loaders::{AtlassianAuth, ConfluencePagesLoader};

    use super::*;

    const TOKEN: &str = "atl-secret-token";

    fn page(id: &str, title: &str, html: &str) -> serde_json::Value {
        json!({"id": id, "type": "page", "status": "current", "title": title,
            "body": {"storage": {"value": html, "representation": "storage"}},
            "version": {"number": 3, "when": "2024-05-01T10:00:00.000Z", "by": {"displayName": "Ann"}}})
    }

    #[tokio::test]
    async fn streams_pages_with_basic_auth() {
        let server = MockServer::start().await;
        let auth_header = basic("me@example.com", TOKEN);
        Mock::given(method("GET"))
            .and(path("/wiki/rest/api/content"))
            .and(query_param("spaceKey", "ENG"))
            .and(query_param("expand", "body.storage,version"))
            .and(query_param("limit", "2"))
            .and(query_param("start", "0"))
            .and(header("authorization", auth_header.as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "results": [
                    page("1", "Intro", "<h1>Hello</h1><p>World <script>x()</script></p>"),
                    page("2", "Empty", "")
                ],
                "start": 0, "limit": 2, "size": 2,
                "_links": {"next": "/rest/api/content?spaceKey=ENG&start=2"}
            })))
            .expect(2)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/wiki/rest/api/content"))
            .and(query_param("start", "2"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "results": [page("3", "Last", "<ul><li>one</li><li>two</li></ul>")],
                "start": 2, "limit": 2, "size": 1, "_links": {}
            })))
            .expect(1)
            .mount(&server)
            .await;
        let mut config = config(&server);
        config.base_url = format!("{}/wiki", server.uri());
        let auth = AtlassianAuth::basic("me@example.com", SecretString::new(TOKEN));
        let loader =
            ConfluencePagesLoader::with_config(config, "ENG", &auth).unwrap().with_page_size(2);
        let documents = loader.load().await.unwrap();
        assert_eq!(documents.len(), 3);
        let first = &documents[0];
        assert!(first.page_content.starts_with("Intro\n\n"), "{}", first.page_content);
        assert!(first.page_content.contains("Hello") && first.page_content.contains("World"));
        assert!(!first.page_content.contains("x()"));
        assert_eq!(first.metadata["id"], "1");
        assert_eq!(first.metadata["title"], "Intro");
        assert_eq!(first.metadata["space"], "ENG");
        assert_eq!(first.metadata["version"], 3);
        assert_eq!(first.metadata["updated_by"], "Ann");
        assert_eq!(first.metadata["url"], format!("{}/wiki/spaces/ENG/pages/1", server.uri()));
        assert_eq!(documents[1].page_content, "Empty");
        assert!(
            documents[2].page_content.contains("one") && documents[2].page_content.contains("two")
        );
        // At most one document, from the first listing.
        assert_eq!(loader.clone().with_max_documents(1).load().await.unwrap().len(), 1);
        assert!(!format!("{loader:?}").contains(TOKEN));
    }

    #[tokio::test]
    async fn bearer_tokens_and_errors_hide_the_secret() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/rest/api/content"))
            .and(header("authorization", format!("Bearer {TOKEN}").as_str()))
            .respond_with(ResponseTemplate::new(401).set_body_string(format!("bad token {TOKEN}")))
            .mount(&server)
            .await;
        let auth = AtlassianAuth::bearer(SecretString::new(TOKEN));
        let loader = ConfluencePagesLoader::with_config(config(&server), "ENG", &auth).unwrap();
        let error = loader.load().await.unwrap_err();
        assert!(matches!(error, Error::Provider { status: Some(401), .. }), "{error:?}");
        assert_hidden(TOKEN, &error, &format!("{loader:?} {auth:?}"));
        for bad in ["", "../x", "A B", "a/b"] {
            assert!(
                ConfluencePagesLoader::with_config(config(&server), bad, &auth).is_err(),
                "{bad}"
            );
        }
    }
}

#[cfg(feature = "jira")]
mod jira {
    use langchain_community::document_loaders::{AtlassianAuth, JiraProjectLoader};

    use super::*;

    const TOKEN: &str = "jira-secret-token";

    fn issue(id: &str, key: &str, summary: &str) -> serde_json::Value {
        json!({"id": id, "key": key, "fields": {
            "summary": summary,
            "status": {"name": "In Progress"},
            "priority": {"name": "High"},
            "issuetype": {"name": "Bug"},
            "project": {"key": "PROJ", "name": "Project"},
            "assignee": {"displayName": "Bob"},
            "labels": ["backend", "urgent"],
            "created": "2024-02-01T10:00:00.000+0000",
            "updated": "2024-02-02T10:00:00.000+0000",
            "description": {"type": "doc", "version": 1, "content": [
                {"type": "paragraph", "content": [{"type": "text", "text": "Crash on "},
                    {"type": "inlineCard", "attrs": {"url": "https://x.test/1"}}]},
                {"type": "bulletList", "content": [{"type": "listItem", "content": [
                    {"type": "paragraph", "content": [{"type": "text", "text": "step one"}]}]}]}
            ]},
            "comment": {"comments": [{"author": {"displayName": "Cy"}, "created": "2024-02-03",
                "body": {"type": "doc", "content": [{"type": "paragraph", "content": [{"type": "text", "text": "seen it"}]}]}}]}
        }})
    }

    #[tokio::test]
    async fn pages_with_next_page_tokens_and_converts_rich_text() {
        let server = MockServer::start().await;
        let jql = "project = \"PROJ\" AND created >= \"2024-01-01\" ORDER BY created ASC";
        Mock::given(method("GET"))
            .and(path("/rest/api/3/search/jql"))
            .and(query_param("jql", jql))
            .and(query_param("maxResults", "1"))
            .and(header("authorization", basic("me@example.com", TOKEN).as_str()))
            .and(wiremock::matchers::query_param_is_missing("nextPageToken"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "issues": [issue("10001", "PROJ-1", "First")], "nextPageToken": "tok2", "isLast": false
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/rest/api/3/search/jql"))
            .and(query_param("nextPageToken", "tok2"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "issues": [issue("10002", "PROJ-2", "Second")], "nextPageToken": "tok3", "isLast": true
            })))
            .expect(1)
            .mount(&server)
            .await;
        let auth = AtlassianAuth::basic("me@example.com", SecretString::new(TOKEN));
        let loader = JiraProjectLoader::with_config(config(&server), "PROJ", &auth)
            .unwrap()
            .with_created_after("2024-01-01")
            .unwrap()
            .with_page_size(1)
            .with_comments(true)
            .with_web_url("https://example.atlassian.net");
        assert_eq!(loader.jql(), jql);
        let documents = loader.load().await.unwrap();
        assert_eq!(documents.len(), 2);
        let first = &documents[0];
        let text = &first.page_content;
        assert!(text.starts_with("Issue: First\nKey: PROJ-1\nStatus: In Progress"), "{text}");
        assert!(text.contains("Labels: backend, urgent"), "{text}");
        assert!(text.contains("Assignee: Bob"), "{text}");
        assert!(text.contains("Description:\nCrash on https://x.test/1\n- step one"), "{text}");
        assert!(text.contains("Comments:\n- Cy (2024-02-03): seen it"), "{text}");
        assert_eq!(first.metadata["key"], "PROJ-1");
        assert_eq!(first.metadata["id"], "10001");
        assert_eq!(first.metadata["status"], "In Progress");
        assert_eq!(first.metadata["created"], "2024-02-01T10:00:00.000+0000");
        assert_eq!(first.metadata["url"], "https://example.atlassian.net/browse/PROJ-1");
        let requests = server.received_requests().await.unwrap();
        let fields = requests[0].url.query_pairs().find(|(k, _)| k == "fields").unwrap().1;
        assert!(fields.contains("description") && fields.contains("comment"), "{fields}");
    }

    #[tokio::test]
    async fn checks_keys_and_dates_and_hides_the_token() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(403).set_body_string(format!("nope {TOKEN}")))
            .mount(&server)
            .await;
        let auth = AtlassianAuth::basic("me@example.com", SecretString::new(TOKEN));
        for bad in ["", "P", "proj", "../PROJ", "PROJ\" OR project = \"X", "PR OJ"] {
            assert!(JiraProjectLoader::with_config(config(&server), bad, &auth).is_err(), "{bad}");
        }
        let loader = JiraProjectLoader::with_config(config(&server), "PROJ_2", &auth).unwrap();
        for bad in ["2024-1-01", "2024-01-01\" OR x", "yesterday"] {
            assert!(loader.clone().with_created_after(bad).is_err(), "{bad}");
        }
        let error = loader.load().await.unwrap_err();
        assert_hidden(TOKEN, &error, &format!("{loader:?}"));
        assert!(!error.to_string().contains(&basic("me@example.com", TOKEN)[6..]));
    }
}

#[cfg(feature = "notion-api")]
mod notion {
    use langchain_community::document_loaders::{NotionApiLoader, NotionTarget};

    use super::*;

    const TOKEN: &str = "secret_notion_token";
    const PAGE: &str = "0123456789abcdef0123456789abcdef";
    const PAGE_DASHED: &str = "01234567-89ab-cdef-0123-456789abcdef";

    fn uuid(n: u32) -> String {
        format!("00000000-0000-0000-0000-{n:012x}")
    }

    fn block(id: &str, kind: &str, text: &str, children: bool) -> serde_json::Value {
        json!({"object": "block", "id": id, "type": kind, "has_children": children,
            kind: {"rich_text": [{"plain_text": text}]}})
    }

    fn children(server_block: &str, results: serde_json::Value) -> Mock {
        Mock::given(method("GET"))
            .and(path(format!("/blocks/{server_block}/children")))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(
                    json!({"results": results, "has_more": false, "next_cursor": null}),
                ),
            )
    }

    fn page_json(id: &str, title: &str) -> serde_json::Value {
        json!({"object": "page", "id": id, "url": format!("https://www.notion.so/{title}"),
        "created_time": "2024-01-01T00:00:00.000Z", "last_edited_time": "2024-01-02T00:00:00.000Z",
        "properties": {
            "Name": {"id": "title", "type": "title", "title": [{"plain_text": title}]},
            "Tags": {"type": "multi_select", "multi_select": [{"name": "a"}]},
            "Done": {"type": "checkbox", "checkbox": true}
        }})
    }

    #[tokio::test]
    async fn renders_a_page_with_paginated_and_nested_blocks() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path(format!("/pages/{PAGE_DASHED}")))
            .and(header("notion-version", "2022-06-28"))
            .and(header("authorization", format!("Bearer {TOKEN}").as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_json(page_json(PAGE_DASHED, "Plan")))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("/blocks/{PAGE_DASHED}/children")))
            .and(query_param("page_size", "100"))
            .and(wiremock::matchers::query_param_is_missing("start_cursor"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "results": [
                    block(&uuid(1), "heading_1", "Goals", false),
                    block(&uuid(2), "bulleted_list_item", "ship", true),
                    {"id": uuid(3), "type": "to_do", "has_children": false,
                        "to_do": {"checked": false, "rich_text": [{"plain_text": "test"}]}}
                ],
                "has_more": true, "next_cursor": "cursor-2"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("/blocks/{PAGE_DASHED}/children")))
            .and(query_param("start_cursor", "cursor-2"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "results": [
                    block(&uuid(4), "numbered_list_item", "first", false),
                    block(&uuid(5), "numbered_list_item", "second", false),
                    {"id": uuid(6), "type": "code", "has_children": false,
                        "code": {"language": "rust", "rich_text": [{"plain_text": "fn main() {}"}]}},
                    {"id": uuid(7), "type": "table", "has_children": true, "table": {"table_width": 2}},
                    {"id": uuid(8), "type": "child_page", "has_children": true, "child_page": {"title": "Sub"}}
                ],
                "has_more": false, "next_cursor": null
            })))
            .expect(1)
            .mount(&server)
            .await;
        children(&uuid(2), json!([block(&uuid(20), "paragraph", "nested", false)]))
            .mount(&server)
            .await;
        children(&uuid(7), json!([
            {"id": uuid(70), "type": "table_row", "table_row": {"cells": [[{"plain_text": "a"}], [{"plain_text": "b"}]]}},
            {"id": uuid(71), "type": "table_row", "table_row": {"cells": [[{"plain_text": "1"}], [{"plain_text": "2"}]]}}
        ]))
        .mount(&server)
        .await;
        let loader = NotionApiLoader::with_config(
            NotionTarget::Page,
            PAGE,
            config(&server),
            &SecretString::new(TOKEN),
        )
        .unwrap();
        let documents = loader.load().await.unwrap();
        assert_eq!(documents.len(), 1);
        let document = &documents[0];
        assert_eq!(
            document.page_content,
            "# Goals\n- ship\n  nested\n- [ ] test\n1. first\n2. second\n```rust\nfn main() {}\n```\n\
             | a | b |\n| --- | --- |\n| 1 | 2 |\n[child page: Sub]"
        );
        let metadata = &document.metadata;
        assert_eq!(metadata["id"], PAGE_DASHED);
        assert_eq!(metadata["title"], "Plan");
        assert_eq!(metadata["Name"], "Plan");
        assert_eq!(metadata["Tags"], json!(["a"]));
        assert_eq!(metadata["Done"], true);
        assert_eq!(metadata["source"], "https://www.notion.so/Plan");
        assert!(metadata.get("truncated").is_none());
        assert!(!format!("{loader:?}").contains(TOKEN));
    }

    #[tokio::test]
    async fn deep_nesting_and_many_blocks_are_cut() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path(format!("/pages/{PAGE_DASHED}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(page_json(PAGE_DASHED, "Deep")))
            .mount(&server)
            .await;
        children(PAGE_DASHED, json!([block(&uuid(1), "toggle", "level 0", true)]))
            .mount(&server)
            .await;
        // Every level has a child, without end.
        for n in 1..=20 {
            children(&uuid(n), json!([block(&uuid(n + 1), "toggle", &format!("level {n}"), true)]))
                .mount(&server)
                .await;
        }
        let token = SecretString::new(TOKEN);
        let loader =
            NotionApiLoader::with_config(NotionTarget::Page, PAGE, config(&server), &token)
                .unwrap()
                .with_max_depth(3);
        let document = loader.load().await.unwrap().remove(0);
        assert_eq!(document.metadata["truncated"], true);
        assert_eq!(document.page_content.lines().count(), 4, "{}", document.page_content);
        assert!(document.page_content.ends_with("      - level 3"), "{}", document.page_content);
        // Only the levels it shows were fetched.
        let fetched = server.received_requests().await.unwrap().len();
        assert_eq!(fetched, 1 + 4);

        let few = loader.clone().with_max_depth(100).with_max_blocks(5);
        let document = few.load().await.unwrap().remove(0);
        assert_eq!(document.metadata["truncated"], true);
        assert_eq!(document.page_content.lines().count(), 5);
    }

    #[tokio::test]
    async fn queries_databases_page_by_page() {
        let server = MockServer::start().await;
        let database = "fedcba98-7654-3210-fedc-ba9876543210";
        Mock::given(method("POST"))
            .and(path(format!("/databases/{database}/query")))
            .and(body_partial_json(json!({"page_size": 100})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "results": [page_json(&uuid(100), "One")], "has_more": true, "next_cursor": "c2"
            })))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path(format!("/databases/{database}/query")))
            .and(body_partial_json(json!({"start_cursor": "c2"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "results": [page_json(&uuid(101), "Two")], "has_more": false, "next_cursor": null
            })))
            .mount(&server)
            .await;
        children(&uuid(100), json!([block(&uuid(1), "paragraph", "one body", false)]))
            .mount(&server)
            .await;
        children(&uuid(101), json!([block(&uuid(2), "quote", "two body", false)]))
            .mount(&server)
            .await;
        let token = SecretString::new(TOKEN);
        let loader = NotionApiLoader::with_config(
            NotionTarget::Database,
            "fedcba9876543210fedcba9876543210",
            config(&server),
            &token,
        )
        .unwrap();
        let documents = loader.load().await.unwrap();
        assert_eq!(texts(&documents), ["one body", "> two body"]);
        assert_eq!(documents[1].metadata["title"], "Two");
        for bad in ["../../pages/x", "0123456789abcdef0123456789abcde/", "not-an-id"] {
            let result =
                NotionApiLoader::with_config(NotionTarget::Page, bad, config(&server), &token);
            assert!(result.is_err(), "{bad}");
        }
    }

    #[tokio::test]
    async fn block_ids_from_the_api_are_checked() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path(format!("/pages/{PAGE_DASHED}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(page_json(PAGE_DASHED, "X")))
            .mount(&server)
            .await;
        children(PAGE_DASHED, json!([block("../../users/me", "toggle", "evil", true)]))
            .mount(&server)
            .await;
        let token = SecretString::new(TOKEN);
        let loader =
            NotionApiLoader::with_config(NotionTarget::Page, PAGE, config(&server), &token)
                .unwrap();
        let error = loader.load().await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)), "{error:?}");
    }
}

#[cfg(feature = "airtable")]
mod airtable {
    use langchain_community::document_loaders::AirtableLoader;

    use super::*;

    const TOKEN: &str = "patAirtableSecret";
    const BASE: &str = "appABCDEFGHIJKLMN";

    #[tokio::test]
    async fn lists_records_with_offsets_and_options() {
        let server = MockServer::start().await;
        let record = |id: &str, name: &str| json!({"id": id, "createdTime": "2024-01-01T00:00:00.000Z", "fields": {"Name": name}});
        Mock::given(method("GET"))
            .and(path(format!("/v0/{BASE}/My%20Table")))
            .and(query_param("view", "Grid view"))
            .and(query_param("filterByFormula", "{Done} = 1"))
            .and(query_param("fields[]", "Name"))
            .and(query_param("pageSize", "100"))
            .and(header("authorization", format!("Bearer {TOKEN}").as_str()))
            .and(wiremock::matchers::query_param_is_missing("offset"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "records": [record("rec1", "a"), record("rec2", "b")], "offset": "itr2/rec2"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("/v0/{BASE}/My%20Table")))
            .and(query_param("offset", "itr2/rec2"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"records": [record("rec3", "c")]})),
            )
            .expect(1)
            .mount(&server)
            .await;
        let loader = AirtableLoader::with_config(
            BASE,
            "My Table",
            config(&server),
            &SecretString::new(TOKEN),
        )
        .unwrap()
        .with_view("Grid view")
        .with_filter_by_formula("{Done} = 1")
        .with_fields(["Name"]);
        let documents = loader.load().await.unwrap();
        assert_eq!(documents.len(), 3);
        let record: serde_json::Value = serde_json::from_str(&documents[0].page_content).unwrap();
        assert_eq!(record["fields"]["Name"], "a");
        assert_eq!(documents[0].metadata["source"], format!("{BASE}/My Table"));
        assert_eq!(documents[2].metadata["id"], "rec3");
        assert!(!format!("{loader:?}").contains(TOKEN));
    }

    #[tokio::test]
    async fn checks_ids_and_hides_the_token() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(401).set_body_string(format!("bad {TOKEN}")))
            .mount(&server)
            .await;
        let token = SecretString::new(TOKEN);
        for (base, table) in
            [("../appABCDEFGHIJKL", "t"), ("appABC", "t"), (BASE, ".."), (BASE, "")]
        {
            assert!(
                AirtableLoader::with_config(base, table, config(&server), &token).is_err(),
                "{base} {table}"
            );
        }
        // A slash in a table name stays inside its path segment.
        let loader =
            AirtableLoader::with_config(BASE, "a/../../b", config(&server), &token).unwrap();
        let error = loader.load().await.unwrap_err();
        assert_hidden(TOKEN, &error, &format!("{loader:?}"));
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests[0].url.path(), format!("/v0/{BASE}/a%2F..%2F..%2Fb"));
    }
}

#[cfg(feature = "firecrawl")]
mod firecrawl {
    use std::time::Duration;

    use langchain_community::document_loaders::{FireCrawlLoader, FireCrawlMode};

    use super::*;

    const KEY: &str = "fc-secret-key";

    fn loader(server: &MockServer, mode: FireCrawlMode) -> FireCrawlLoader {
        FireCrawlLoader::with_config(
            "https://example.com",
            mode,
            config(server),
            Some(&SecretString::new(KEY)),
        )
        .unwrap()
        .with_poll_interval(Duration::from_millis(1))
    }

    fn page(url: &str, markdown: &str) -> serde_json::Value {
        json!({"markdown": markdown, "metadata": {"title": "T", "sourceURL": url, "statusCode": 200}})
    }

    #[tokio::test]
    async fn scrapes_and_maps() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/scrape"))
            .and(header("authorization", format!("Bearer {KEY}").as_str()))
            .and(body_partial_json(json!({"url": "https://example.com", "formats": ["markdown"], "onlyMainContent": true})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "success": true, "data": page("https://example.com", "# Hi")
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/map"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "success": true, "links": ["https://example.com/a", "https://example.com/b"]
            })))
            .mount(&server)
            .await;
        let scrape = loader(&server, FireCrawlMode::Scrape)
            .with_params(json!({"onlyMainContent": true}))
            .unwrap();
        let documents = scrape.load().await.unwrap();
        assert_eq!(texts(&documents), ["# Hi"]);
        assert_eq!(documents[0].metadata["source"], "https://example.com");
        assert_eq!(documents[0].metadata["title"], "T");
        let links = loader(&server, FireCrawlMode::Map).load().await.unwrap();
        assert_eq!(texts(&links), ["https://example.com/a", "https://example.com/b"]);
        assert!(loader(&server, FireCrawlMode::Map).with_params(json!([1])).is_err());
        assert!(!format!("{scrape:?}").contains(KEY));
        assert!(
            FireCrawlLoader::with_config(
                "file:///etc/passwd",
                FireCrawlMode::Scrape,
                config(&server),
                None
            )
            .is_err()
        );
    }

    #[tokio::test]
    async fn crawls_until_completed_and_follows_next() {
        let server = MockServer::start().await;
        let id = "123e4567-e89b-12d3-a456-426614174000";
        Mock::given(method("POST"))
            .and(path("/v1/crawl"))
            .and(body_partial_json(json!({"url": "https://example.com", "limit": 3,
                "scrapeOptions": {"formats": ["markdown"]}})))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"success": true, "id": id})),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("/v1/crawl/{id}")))
            .and(wiremock::matchers::query_param_is_missing("skip"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"status": "scraping", "data": []})),
            )
            .up_to_n_times(2)
            .expect(2)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("/v1/crawl/{id}")))
            .and(wiremock::matchers::query_param_is_missing("skip"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "status": "completed", "total": 3, "completed": 3,
                "data": [page("https://example.com", "home"), page("https://example.com/a", "a")],
                "next": format!("{}/v1/crawl/{id}?skip=2", server.uri())
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("/v1/crawl/{id}")))
            .and(query_param("skip", "2"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "status": "completed", "data": [page("https://example.com/b", "b")]
            })))
            .expect(1)
            .mount(&server)
            .await;
        let crawl = loader(&server, FireCrawlMode::Crawl).with_params(json!({"limit": 3})).unwrap();
        let documents = crawl.load().await.unwrap();
        assert_eq!(texts(&documents), ["home", "a", "b"]);
        assert_eq!(documents[2].metadata["source"], "https://example.com/b");
    }

    #[tokio::test]
    async fn failed_slow_and_foreign_crawls_are_errors() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/crawl"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"success": true, "id": "job1"})),
            )
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/crawl/job1"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"status": "failed", "error": "blocked"})),
            )
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/crawl/job1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"status": "scraping"})))
            .up_to_n_times(6)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/crawl/job1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "status": "completed", "data": [], "next": "https://evil.test/v1/crawl/job1?skip=1"
            })))
            .mount(&server)
            .await;
        let crawl = loader(&server, FireCrawlMode::Crawl);
        let failed = crawl.load().await.unwrap_err();
        assert!(
            matches!(&failed, Error::Provider { message, .. } if message.contains("failed: blocked")),
            "{failed:?}"
        );
        // Three checks are not enough.
        let limited = crawl.clone().with_max_polls(3).load().await.unwrap_err();
        assert!(matches!(limited, Error::LimitExceeded(_)), "{limited:?}");
        // The deadline passes before the crawl is done.
        let slow = crawl
            .clone()
            .with_poll_interval(Duration::from_millis(50))
            .with_timeout(Duration::from_millis(60));
        let timeout = slow.load().await.unwrap_err();
        assert!(matches!(timeout, Error::Timeout(_)), "{timeout:?}");
        let foreign = crawl.load().await.unwrap_err();
        assert!(foreign.to_string().contains("another host"), "{foreign}");

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/crawl"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"success": true, "id": "../../admin"})),
            )
            .mount(&server)
            .await;
        let error = loader(&server, FireCrawlMode::Crawl).load().await.unwrap_err();
        assert!(matches!(error, Error::Parse(_)), "{error:?}");
        Mock::given(method("POST"))
            .and(path("/v1/scrape"))
            .respond_with(
                ResponseTemplate::new(402).set_body_string(format!("no credits for {KEY}")),
            )
            .mount(&server)
            .await;
        let scrape = loader(&server, FireCrawlMode::Scrape);
        let error = scrape.load().await.unwrap_err();
        assert_hidden(KEY, &error, &format!("{scrape:?}"));
    }
}
