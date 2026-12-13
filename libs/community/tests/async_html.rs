//! `AsyncHtmlLoader` against local mock servers.

#![cfg(feature = "async-html")]
#![allow(clippy::unwrap_used)]

use std::time::Duration;

use futures::StreamExt;
use langchain_community::document_loaders::AsyncHtmlLoader;
use langchain_core::{BaseLoader, Error};
use serde_json::json;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const PAGE: &str = "<!DOCTYPE html><html lang=\"en\"><head><title>T &amp; t</title>\
    <meta name=\"description\" content=\"About it\"></head><body><p>Hi</p></body></html>";

async fn serve(route: &str, response: ResponseTemplate) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("GET")).and(path(route)).respond_with(response).mount(&server).await;
    server
}

#[tokio::test]
async fn loads_the_raw_page_with_its_metadata() {
    let server = serve("/p", ResponseTemplate::new(200).set_body_raw(PAGE, "text/html")).await;
    let url = format!("{}/p", server.uri());
    let documents = AsyncHtmlLoader::new([url.clone()]).load().await.unwrap();
    assert_eq!(documents.len(), 1);
    assert_eq!(documents[0].page_content, PAGE);
    assert_eq!(
        serde_json::Value::Object(documents[0].metadata.clone()),
        json!({"source": url, "title": "T & t", "description": "About it", "language": "en"})
    );
}

#[tokio::test]
async fn leaves_out_what_the_page_lacks_and_fills_defaults() {
    let server = MockServer::start().await;
    Mock::given(path("/none"))
        .respond_with(ResponseTemplate::new(200).set_body_raw("<p>x</p>", "text/html"))
        .mount(&server)
        .await;
    Mock::given(path("/defaults"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw("<html><title></title><meta name=description></html>", "text/html"),
        )
        .mount(&server)
        .await;
    let (none, defaults) = (format!("{}/none", server.uri()), format!("{}/defaults", server.uri()));
    let documents = AsyncHtmlLoader::new([none.clone(), defaults.clone()]).load().await.unwrap();
    assert_eq!(serde_json::Value::Object(documents[0].metadata.clone()), json!({"source": none}));
    assert_eq!(
        serde_json::Value::Object(documents[1].metadata.clone()),
        json!({
            "source": defaults,
            "title": "",
            "description": "No description found.",
            "language": "No language found.",
        })
    );
}

#[tokio::test]
async fn sends_the_header_template() {
    let server = serve("/", ResponseTemplate::new(200).set_body_string("default")).await;
    let documents = AsyncHtmlLoader::new([server.uri()]).load().await.unwrap();
    assert_eq!(documents[0].page_content, "default");
    let requests = server.received_requests().await.unwrap();
    let sent = |name: &str| requests[0].headers.get(name).map(|v| v.to_str().unwrap().to_owned());
    let agent = std::env::var("USER_AGENT")
        .ok()
        .filter(|a| !a.is_empty())
        .unwrap_or_else(|| "DefaultLangchainUserAgent".into());
    assert_eq!(sent("user-agent"), Some(agent));
    assert_eq!(
        sent("accept").as_deref(),
        Some("text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8")
    );
    assert_eq!(sent("accept-language").as_deref(), Some("en-US,en;q=0.5"));
    assert_eq!(sent("referer").as_deref(), Some("https://www.google.com/"));
    assert_eq!(sent("dnt").as_deref(), Some("1"));
    assert_eq!(sent("connection").as_deref(), Some("keep-alive"));
    assert_eq!(sent("upgrade-insecure-requests").as_deref(), Some("1"));

    let custom = serve("/", ResponseTemplate::new(200).set_body_string("custom")).await;
    let loader = AsyncHtmlLoader::new([custom.uri()]).with_header_template([("X-Test", "1")]);
    assert_eq!(loader.load().await.unwrap()[0].page_content, "custom");
    let requests = custom.received_requests().await.unwrap();
    assert_eq!(requests[0].headers.get("x-test").unwrap(), "1");
    assert!(requests[0].headers.get("referer").is_none());
    assert!(requests[0].headers.get("user-agent").is_none());
}

#[tokio::test]
async fn reads_pages_whatever_their_status() {
    let server =
        serve("/gone", ResponseTemplate::new(404).set_body_string("<title>Nope</title>")).await;
    let documents = AsyncHtmlLoader::new([format!("{}/gone", server.uri())]).load().await.unwrap();
    assert_eq!(documents[0].page_content, "<title>Nope</title>");
    assert_eq!(documents[0].metadata["title"], "Nope");
}

#[tokio::test]
async fn decodes_with_the_declared_charset_and_empties_undecodable_pages() {
    let server = MockServer::start().await;
    Mock::given(path("/latin"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(b"caf\xe9".to_vec(), "text/html; charset=ISO-8859-1"),
        )
        .mount(&server)
        .await;
    Mock::given(path("/bad"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(b"caf\xe9".to_vec(), "text/html"))
        .mount(&server)
        .await;
    Mock::given(path("/sjis"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(b"\x82\xa0".to_vec(), "text/plain; charset=shift_jis"),
        )
        .mount(&server)
        .await;
    let urls = ["latin", "bad", "sjis"].map(|p| format!("{}/{p}", server.uri()));
    let texts = AsyncHtmlLoader::new(urls.clone()).fetch_all(&urls).await.unwrap();
    assert_eq!(texts, ["caf\u{e9}", "", "\u{3042}"]);
}

#[tokio::test]
async fn keeps_the_url_order_or_gives_pages_as_they_come() {
    let server = MockServer::start().await;
    Mock::given(path("/slow"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_string("slow")
                .set_delay(Duration::from_millis(400)),
        )
        .mount(&server)
        .await;
    Mock::given(path("/fast"))
        .respond_with(ResponseTemplate::new(200).set_body_string("fast"))
        .mount(&server)
        .await;
    let urls = [format!("{}/slow", server.uri()), format!("{}/fast", server.uri())];
    let contents = |documents: Vec<langchain_core::Document>| {
        documents.into_iter().map(|d| d.page_content).collect::<Vec<_>>()
    };

    let loader = AsyncHtmlLoader::new(urls.clone());
    let ordered: Vec<_> = loader.alazy_load().map(Result::unwrap).collect().await;
    assert_eq!(contents(ordered), ["slow", "fast"]);

    let loader = AsyncHtmlLoader::new(urls.clone()).with_preserve_order(false);
    let arrived: Vec<_> = loader.alazy_load().map(Result::unwrap).collect().await;
    assert_eq!(contents(arrived), ["fast", "slow"]);
    // `load` keeps the order of the URLs either way.
    assert_eq!(contents(loader.load().await.unwrap()), ["slow", "fast"]);
}

#[tokio::test]
async fn runs_at_most_requests_per_second_at_once() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(
            ResponseTemplate::new(200).set_body_string("x").set_delay(Duration::from_millis(300)),
        )
        .mount(&server)
        .await;
    let urls: Vec<String> = (0..4).map(|i| format!("{}/{i}", server.uri())).collect();
    let start = std::time::Instant::now();
    AsyncHtmlLoader::new(urls.clone()).fetch_all(&urls).await.unwrap();
    // Two at a time: two rounds of 300 ms.
    assert!(start.elapsed() >= Duration::from_millis(600), "{:?}", start.elapsed());
    let start = std::time::Instant::now();
    AsyncHtmlLoader::new(urls.clone()).with_requests_per_second(4).fetch_all(&urls).await.unwrap();
    assert!(start.elapsed() < Duration::from_millis(600), "{:?}", start.elapsed());
}

/// A port nothing listens on.
fn closed_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

#[tokio::test]
async fn tries_three_times_then_fails_or_gives_an_empty_page() {
    let port = closed_port();
    let url = format!("http://127.0.0.1:{port}/x");
    let loader = AsyncHtmlLoader::new([url.clone()]).with_retry_delays(vec![Duration::ZERO; 2]);
    let Err(Error::Transport { message, .. }) = loader.load().await else {
        panic!("expected a connection error");
    };
    assert!(
        message.starts_with(&format!("Cannot connect to host 127.0.0.1:{port} ssl:default [")),
        "{message}"
    );

    let loader = loader.with_ignore_load_errors(true);
    let documents = loader.load().await.unwrap();
    assert_eq!(documents[0].page_content, "");
    assert_eq!(serde_json::Value::Object(documents[0].metadata.clone()), json!({"source": url}));
}

#[tokio::test]
async fn waits_two_then_three_seconds_between_tries() {
    let port = closed_port();
    let loader =
        AsyncHtmlLoader::new([format!("http://127.0.0.1:{port}/")]).with_ignore_load_errors(true);
    let start = std::time::Instant::now();
    loader.load().await.unwrap();
    // On top of the time the refused connections take.
    assert!(start.elapsed() >= Duration::from_secs(5), "{:?}", start.elapsed());
}

#[tokio::test]
async fn a_timeout_is_retried_like_a_connection_error() {
    let server = serve(
        "/slow",
        ResponseTemplate::new(200).set_body_string("late").set_delay(Duration::from_millis(500)),
    )
    .await;
    let loader = AsyncHtmlLoader::new([format!("{}/slow", server.uri())])
        .with_timeout(Duration::from_millis(50))
        .with_retry_delays(vec![Duration::ZERO; 2])
        .with_ignore_load_errors(true);
    assert_eq!(loader.load().await.unwrap()[0].page_content, "");
    assert_eq!(server.received_requests().await.unwrap().len(), 3);
}

#[tokio::test]
async fn refuses_urls_that_are_not_http() {
    for url in ["ftp://example.com/", "not a url"] {
        let loader = AsyncHtmlLoader::new([url]).with_ignore_load_errors(true);
        assert!(matches!(loader.load().await, Err(Error::InvalidInput(u)) if u == url));
    }
}

#[tokio::test]
async fn reads_xml_urls_as_xml() {
    let feed = "<?xml version=\"1.0\"?><rss><channel><title>Feed &amp; &#65;<![CDATA[<b>]]></title>\
        <item><title>Item</title></item></channel></rss>";
    let server =
        serve("/feed.xml", ResponseTemplate::new(200).set_body_raw(feed, "application/xml")).await;
    let url = format!("{}/feed.xml", server.uri());
    let documents = AsyncHtmlLoader::new([url.clone()]).load().await.unwrap();
    assert_eq!(
        serde_json::Value::Object(documents[0].metadata.clone()),
        json!({"source": url, "title": "Feed & A<b>"})
    );
}

#[tokio::test]
async fn checks_the_parser_name_when_a_page_is_read() {
    let server = serve("/", ResponseTemplate::new(200).set_body_string("x")).await;
    let loader = AsyncHtmlLoader::new([server.uri()]).with_default_parser("soup");
    let Err(Error::InvalidInput(message)) = loader.load().await else { panic!() };
    assert_eq!(message, "`parser` must be one of html.parser, lxml, xml, lxml-xml, html5lib.");
}
