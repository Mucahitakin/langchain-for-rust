//! The search tools against local mocks of their APIs: request shape,
//! reply parsing, error mapping, and keys kept out of errors.

#![cfg(any(
    feature = "tavily",
    feature = "duckduckgo",
    feature = "brave-search",
    feature = "serpapi",
    feature = "serper",
    feature = "searxng",
    feature = "wikipedia",
    feature = "wolframalpha",
    feature = "stackexchange"
))]
#![allow(clippy::unwrap_used)]

use langchain_community::HttpConfig;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Error, SecretString};
use wiremock::MockServer;

const KEY: &str = "tool-secret-key-0123";

#[allow(dead_code)]
fn config(server: &MockServer) -> HttpConfig {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    config
}

#[allow(dead_code)]
fn key() -> SecretString {
    SecretString::new(KEY)
}

/// Checks that an error is shown to the model, names `status`, and hides
/// the key.
#[allow(dead_code)]
fn check_error(error: &Error, status: &str) {
    assert!(matches!(error, Error::Tool(_)), "{error:?}");
    let shown = format!("{error} {error:?}");
    assert!(shown.contains(status), "{shown}");
    assert!(!shown.contains(KEY), "{shown}");
}

#[allow(dead_code)]
async fn requests(server: &MockServer) -> Vec<wiremock::Request> {
    server.received_requests().await.unwrap()
}

#[cfg(feature = "tavily")]
mod tavily {
    use langchain_community::tools::{TavilyExtract, TavilySearch};
    use langchain_core::Tool;
    use serde_json::{Value, json};
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, ResponseTemplate};

    use super::*;

    #[tokio::test]
    async fn search_sends_options_and_returns_json() {
        let server = MockServer::start().await;
        let reply = json!({"query": "q", "results": [
            {"title": "Tokio", "url": "https://tokio.rs", "content": "runtime", "score": 0.9}
        ]});
        Mock::given(method("POST"))
            .and(path("/search"))
            .and(header("authorization", format!("Bearer {KEY}").as_str()))
            .and(body_partial_json(json!({
                "query": "tokio",
                "max_results": 3,
                "search_depth": "advanced",
                "include_domains": ["tokio.rs"],
                "topic": "news",
                "time_range": "week",
                "include_answer": true,
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(&reply))
            .expect(1)
            .mount(&server)
            .await;
        let tool = TavilySearch::with_config(&key(), config(&server))
            .unwrap()
            .with_max_results(3)
            .with_include_answer(true);
        assert_eq!(tool.definition().name, "tavily_search");
        let args = json!({"query": "tokio", "search_depth": "advanced",
            "include_domains": ["tokio.rs"], "topic": "news", "time_range": "week"});
        let text = tool.call(args).await.unwrap();
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), reply);
        assert!(tool.call(json!({"query": "x", "bogus": 1})).await.is_err());
        assert!(tool.call(json!({"query": " "})).await.is_err());
    }

    #[tokio::test]
    async fn search_reports_empty_results_and_errors() {
        let server = MockServer::start().await;
        Mock::given(path("/search"))
            .and(body_partial_json(json!({"query": "nothing"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"results": []})))
            .mount(&server)
            .await;
        Mock::given(path("/search"))
            .respond_with(
                ResponseTemplate::new(401).set_body_json(json!({"detail": {"error": KEY}})),
            )
            .mount(&server)
            .await;
        let tool = TavilySearch::with_config(&key(), config(&server)).unwrap();
        let text = tool.call(json!({"query": "nothing"})).await.unwrap();
        assert!(text.starts_with("No search results found"), "{text}");
        check_error(&tool.call(json!({"query": "fail"})).await.unwrap_err(), "401");
        assert!(!format!("{tool:?}").contains(KEY));
    }

    #[tokio::test]
    async fn extract_checks_urls() {
        let server = MockServer::start().await;
        let reply = json!({"results": [{"url": "https://a.io", "raw_content": "page"}],
                           "failed_results": []});
        Mock::given(method("POST"))
            .and(path("/extract"))
            .and(body_partial_json(json!({"urls": ["https://a.io"], "extract_depth": "basic"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(&reply))
            .expect(1)
            .mount(&server)
            .await;
        let tool = TavilyExtract::with_config(&key(), config(&server)).unwrap();
        let text = tool.call(json!({"urls": ["https://a.io"]})).await.unwrap();
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), reply);
        for bad in [json!({"urls": []}), json!({"urls": ["file:///etc/passwd"]})] {
            let error = tool.call(bad).await.unwrap_err();
            assert!(matches!(error, Error::InvalidInput(_)), "{error:?}");
        }
    }
}

#[cfg(feature = "duckduckgo")]
mod duckduckgo {
    use langchain_community::tools::DuckDuckGoSearch;
    use langchain_core::Tool;
    use serde_json::{Value, json};
    use wiremock::matchers::{body_string, header, method, path};
    use wiremock::{Mock, ResponseTemplate};

    use super::*;

    const PAGE: &str = r#"<html><body>
      <div class="result results_links result--ad">
        <a class="result__a" href="https://ads.example/">Ad</a>
        <a class="result__snippet">Buy now</a>
      </div>
      <div class="result results_links">
        <h2><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.rust-lang.org%2F&amp;rut=abc">Rust <b>Programming</b> Language</a></h2>
        <a class="result__snippet" href="x">A language empowering <b>everyone</b> &amp; more.</a>
      </div>
      <div class="result results_links">
        <a class="result__a" href="//duckduckgo.com/l/?uddg=javascript%3Aalert(1)">Bad</a>
      </div>
      <div class="result results_links">
        <a class="result__a" href="https://doc.rust-lang.org/book/">The Book</a>
        <div class="result__snippet">Learn Rust.</div>
      </div>
      <div class="result results_links">
        <a class="result__a" href="https://third.example/">Third</a>
      </div>
    </body></html>"#;

    #[tokio::test]
    async fn posts_the_form_and_parses_results() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/html/"))
            .and(header("content-type", "application/x-www-form-urlencoded"))
            .and(body_string("q=rust%20lang&kl=us-en"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(PAGE, "text/html"))
            .expect(1)
            .mount(&server)
            .await;
        let tool = DuckDuckGoSearch::with_config(config(&server))
            .unwrap()
            .with_max_results(2)
            .with_region("us-en");
        assert_eq!(tool.definition().name, "duckduckgo-search");
        let text = tool.call(json!({"input": "rust lang"})).await.unwrap();
        let results: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            results,
            json!([
                {"title": "Rust Programming Language", "link": "https://www.rust-lang.org/",
                 "snippet": "A language empowering everyone & more."},
                {"title": "The Book", "link": "https://doc.rust-lang.org/book/",
                 "snippet": "Learn Rust."},
            ])
        );
    }

    #[tokio::test]
    async fn reports_rate_limits_and_empty_pages() {
        let server = MockServer::start().await;
        Mock::given(body_string("q=limited"))
            .respond_with(
                ResponseTemplate::new(202)
                    .set_body_raw("<div class=\"anomaly-modal\"></div>", "text/html"),
            )
            .mount(&server)
            .await;
        Mock::given(body_string("q=none"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw("<div class=\"no-results\">No results.</div>", "text/html"),
            )
            .mount(&server)
            .await;
        Mock::given(body_string("q=broken"))
            .respond_with(ResponseTemplate::new(503).set_body_string("down"))
            .mount(&server)
            .await;
        let tool = DuckDuckGoSearch::with_config(config(&server)).unwrap();
        let error = tool.call(json!({"input": "limited"})).await.unwrap_err();
        assert!(matches!(&error, Error::Tool(m) if m.contains("rate limited")), "{error:?}");
        let text = tool.call(json!({"input": "none"})).await.unwrap();
        assert_eq!(text, "No good DuckDuckGo Search Result was found");
        check_error(&tool.call(json!({"input": "broken"})).await.unwrap_err(), "503");
    }
}

#[cfg(feature = "brave-search")]
mod brave {
    use langchain_community::tools::BraveSearch;
    use langchain_core::Tool;
    use serde_json::{Value, json};
    use wiremock::matchers::{header, method, path, query_param};
    use wiremock::{Mock, ResponseTemplate};

    use super::*;

    #[tokio::test]
    async fn sends_the_key_and_maps_results() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/res/v1/web/search"))
            .and(query_param("q", "rust & tokio"))
            .and(query_param("count", "3"))
            .and(header("x-subscription-token", KEY))
            .and(header("accept", "application/json"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"web": {"results": [
                {"title": "Tokio", "url": "https://tokio.rs",
                 "description": "An <strong>async</strong> runtime"}
            ]}})))
            .expect(1)
            .mount(&server)
            .await;
        let tool = BraveSearch::with_config(&key(), config(&server)).unwrap().with_count(3);
        let text = tool.call(json!({"input": "rust & tokio"})).await.unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap(),
            json!([{"title": "Tokio", "link": "https://tokio.rs", "snippet": "An async runtime"}])
        );
    }

    #[tokio::test]
    async fn hides_the_key_in_errors() {
        let server = MockServer::start().await;
        Mock::given(path("/res/v1/web/search"))
            .and(query_param("q", "empty"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"web": {"results": []}})))
            .mount(&server)
            .await;
        Mock::given(path("/res/v1/web/search"))
            .respond_with(ResponseTemplate::new(422).set_body_string(format!("bad token {KEY}")))
            .mount(&server)
            .await;
        let tool = BraveSearch::with_config(&key(), config(&server)).unwrap();
        assert!(tool.call(json!({"input": "empty"})).await.unwrap().starts_with("No good"));
        check_error(&tool.call(json!({"input": "x"})).await.unwrap_err(), "422");
        assert!(!format!("{tool:?}").contains(KEY));
    }
}

#[cfg(feature = "serpapi")]
mod serpapi {
    use langchain_community::tools::SerpApi;
    use langchain_core::Tool;
    use serde_json::{Value, json};
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, ResponseTemplate};

    use super::*;

    async fn serve(query: &str, response: ResponseTemplate) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/search"))
            .and(query_param("q", query))
            .and(query_param("api_key", KEY))
            .and(query_param("engine", "google"))
            .and(query_param("gl", "de"))
            .respond_with(response)
            .expect(1)
            .mount(&server)
            .await;
        server
    }

    fn tool(server: &MockServer) -> SerpApi {
        SerpApi::with_config(&key(), config(server)).unwrap().with_param("gl", "de").unwrap()
    }

    #[tokio::test]
    async fn prefers_the_answer_box() {
        let reply = json!({"answer_box": {"answer": "42", "snippet": "no"},
                           "organic_results": [{"snippet": "later"}]});
        let server =
            serve("meaning of life", ResponseTemplate::new(200).set_body_json(reply)).await;
        let text = tool(&server).call(json!({"input": "meaning of life"})).await.unwrap();
        assert_eq!(text, "42");
    }

    #[tokio::test]
    async fn collects_knowledge_graph_and_organic_snippets() {
        let reply = json!({
            "knowledge_graph": {"title": "Rust", "description": "A language.",
                                "developer": "Rust Foundation", "website": "https://x",
                                "logo_link": "y"},
            "organic_results": [{"snippet": "Fast and safe."}, {"snippet": "second"}],
        });
        let server = serve("rust", ResponseTemplate::new(200).set_body_json(reply)).await;
        let text = tool(&server).call(json!({"input": "rust"})).await.unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap(),
            json!(["A language.", "Rust developer: Rust Foundation", "Fast and safe."])
        );
    }

    #[tokio::test]
    async fn reports_errors_without_the_key() {
        let reply = json!({"error": format!("Invalid API key: {KEY}")});
        let server = serve("q", ResponseTemplate::new(401).set_body_json(reply)).await;
        let tool = tool(&server);
        check_error(&tool.call(json!({"input": "q"})).await.unwrap_err(), "401");
        assert!(!format!("{tool:?}").contains(KEY));

        let reply = json!({"error": "Google hasn't returned any results for this query."});
        let server = serve("none", ResponseTemplate::new(200).set_body_json(reply)).await;
        let error = super::serpapi::tool(&server).call(json!({"input": "none"})).await.unwrap_err();
        assert!(matches!(&error, Error::Tool(m) if m.contains("any results")), "{error:?}");
        assert!(
            SerpApi::with_config(&key(), config(&server))
                .unwrap()
                .with_param("api_key", "x")
                .is_err()
        );
    }
}

#[cfg(feature = "serper")]
mod serper {
    use langchain_community::tools::Serper;
    use langchain_core::Tool;
    use serde_json::json;
    use wiremock::matchers::{body_json, header, method, path};
    use wiremock::{Mock, ResponseTemplate};

    use super::*;

    #[tokio::test]
    async fn posts_the_query_and_reads_the_answer() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/search"))
            .and(header("x-api-key", KEY))
            .and(body_json(json!({"q": "capital of france", "gl": "fr", "hl": "fr", "num": 5})))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"answerBox": {"answer": "Paris"}, "organic": []})),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/search"))
            .and(body_json(json!({"q": "obscure", "gl": "fr", "hl": "fr", "num": 5})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"organic": [
                {"snippet": "one."}, {"snippet": "two."}
            ]})))
            .mount(&server)
            .await;
        let tool = Serper::with_config(&key(), config(&server))
            .unwrap()
            .with_locale("fr", "fr")
            .with_num(5);
        assert_eq!(tool.call(json!({"input": "capital of france"})).await.unwrap(), "Paris");
        assert_eq!(tool.call(json!({"input": "obscure"})).await.unwrap(), "one. two.");
    }

    #[tokio::test]
    async fn hides_the_key_in_errors() {
        let server = MockServer::start().await;
        Mock::given(path("/search"))
            .respond_with(
                ResponseTemplate::new(403)
                    .set_body_json(json!({"message": format!("Unauthorized {KEY}")})),
            )
            .mount(&server)
            .await;
        let tool = Serper::with_config(&key(), config(&server)).unwrap();
        check_error(&tool.call(json!({"input": "q"})).await.unwrap_err(), "403");
    }
}

#[cfg(feature = "searxng")]
mod searxng {
    use langchain_community::tools::SearxngSearch;
    use langchain_core::Tool;
    use serde_json::{Value, json};
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, ResponseTemplate};

    use super::*;

    #[tokio::test]
    async fn asks_for_json_and_maps_results() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/search"))
            .and(query_param("q", "rust"))
            .and(query_param("format", "json"))
            .and(query_param("categories", "it"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": [],
                "results": [
                    {"title": "Rust", "url": "https://rust-lang.org", "content": "A <b>lang</b>"},
                    {"title": "More", "url": "https://x.io", "content": "x"},
                ],
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(query_param("q", "answer"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": ["42"], "results": [{"title": "t", "url": "u", "content": "c"}]
            })))
            .mount(&server)
            .await;
        Mock::given(query_param("q", "nothing"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"results": []})))
            .mount(&server)
            .await;
        let tool = SearxngSearch::with_config(config(&server))
            .unwrap()
            .with_param("categories", "it")
            .unwrap()
            .with_num_results(1);
        let text = tool.call(json!({"input": "rust"})).await.unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap(),
            json!([{"title": "Rust", "link": "https://rust-lang.org", "snippet": "A lang"}])
        );
        assert_eq!(tool.call(json!({"input": "answer"})).await.unwrap(), "[\"42\"]");
        assert_eq!(tool.call(json!({"input": "nothing"})).await.unwrap(), "No good results found.");
        assert!(
            SearxngSearch::with_config(config(&server))
                .unwrap()
                .with_param("format", "html")
                .is_err()
        );
        assert!(SearxngSearch::new("http://searx.example.org").is_err());
    }
}

#[cfg(feature = "wikipedia")]
mod wikipedia {
    use langchain_community::retrievers::{WikipediaAPIWrapper, WikipediaRetriever};
    use langchain_community::tools::WikipediaQueryRun;
    use langchain_core::Retriever;
    use langchain_core::Tool;
    use serde_json::Value;
    use serde_json::json;
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, ResponseTemplate};

    use super::*;

    fn api(server: &MockServer) -> HttpConfig {
        let mut config = config(server);
        config.base_url = format!("{}/w/api.php", server.uri());
        config
    }

    async fn mount_pages(server: &MockServer) {
        Mock::given(method("GET"))
            .and(path("/w/api.php"))
            .and(query_param("list", "search"))
            .and(query_param("srsearch", "rust language"))
            .and(query_param("srlimit", "3"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"query": {"search": [
                {"title": "Rust (programming language)"}, {"title": "Rust"},
                {"title": "Rust (disambiguation)"}
            ]}})))
            .mount(server)
            .await;
        Mock::given(path("/w/api.php"))
            .and(query_param("prop", "info|pageprops|extracts|revisions"))
            .and(query_param("redirects", "1"))
            .and(query_param("titles", "Rust (programming language)"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"query": {"pages": [
                {"pageid": 7, "title": "Rust (programming language)",
                 "fullurl": "https://en.wikipedia.org/wiki/Rust_(programming_language)",
                 "extract": "Rust is a language.\n\nHistory\nLong text.",
                 "revisions": [{"revid": 100, "parentid": 99}]}
            ]}})))
            .mount(server)
            .await;
        Mock::given(path("/w/api.php"))
            .and(query_param("titles", "Rust"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"query": {"pages": [
                {"title": "Rust", "missing": true}
            ]}})))
            .mount(server)
            .await;
        Mock::given(path("/w/api.php"))
            .and(query_param("titles", "Rust (disambiguation)"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"query": {"pages": [
                {"pageid": 8, "title": "Rust (disambiguation)", "pageprops": {"disambiguation": ""}}
            ]}})))
            .mount(server)
            .await;
        Mock::given(path("/w/api.php"))
            .and(query_param("exintro", "1"))
            .and(query_param("pageids", "7"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"query": {"pages": [
                {"pageid": 7, "extract": "Rust is a language."}
            ]}})))
            .mount(server)
            .await;
    }

    #[tokio::test]
    async fn searches_then_reads_summaries() {
        let server = MockServer::start().await;
        mount_pages(&server).await;
        let tool = WikipediaQueryRun::with_config(api(&server)).unwrap();
        assert_eq!(tool.definition().name, "wikipedia");
        let text = tool.call(json!({"query": "rust language"})).await.unwrap();
        assert_eq!(text, "Page: Rust (programming language)\nSummary: Rust is a language.");
        let short = tool.clone().with_max_doc_content_length(10);
        let text = short.call(json!({"query": "rust language"})).await.unwrap();
        assert_eq!(text, "Page: Rust");
    }

    #[tokio::test]
    async fn the_retriever_loads_pages_with_their_metadata() {
        let server = MockServer::start().await;
        mount_pages(&server).await;
        Mock::given(query_param("prop", "categories"))
            .and(query_param("pageids", "7"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"query": {"pages": [
                {"categories": [{"title": "Category:Languages"}]}
            ]}})))
            .mount(&server)
            .await;
        Mock::given(query_param("generator", "images"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"query": {"pages": [
                {"imageinfo": [{"url": "https://u/logo.svg"}]}
            ]}})))
            .mount(&server)
            .await;
        Mock::given(query_param("prop", "links"))
            .and(query_param("plcontinue", "next"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"query": {"pages": [
                {"links": [{"title": "Cargo"}]}
            ]}})))
            .mount(&server)
            .await;
        Mock::given(query_param("prop", "links"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "continue": {"plcontinue": "next", "continue": "||"},
                "query": {"pages": [{"links": [{"title": "Mozilla"}]}]}
            })))
            .mount(&server)
            .await;
        Mock::given(query_param("prop", "extlinks"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"query": {"pages": [
                {"extlinks": [{"url": "//rust-lang.org"}]}
            ]}})))
            .mount(&server)
            .await;
        Mock::given(query_param("action", "parse"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"parse": {
                "sections": [{"line": "History"}]
            }})))
            .mount(&server)
            .await;
        let wrapper = WikipediaAPIWrapper::with_config(api(&server)).unwrap();
        let docs =
            WikipediaRetriever::new(wrapper.clone()).retrieve("rust language").await.unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].page_content, "Rust is a language.\n\nHistory\nLong text.");
        assert_eq!(
            Value::Object(docs[0].metadata.clone()),
            json!({"title": "Rust (programming language)", "summary": "Rust is a language.",
                   "source": "https://en.wikipedia.org/wiki/Rust_(programming_language)"})
        );
        let retriever = WikipediaRetriever::new(
            wrapper.with_load_all_available_meta(true).with_doc_content_chars_max(4),
        );
        let docs = retriever.retrieve("rust language").await.unwrap();
        assert_eq!(docs[0].page_content, "Rust");
        let meta = &docs[0].metadata;
        assert_eq!(meta["categories"], json!(["Languages"]));
        assert_eq!(meta["image_urls"], json!(["https://u/logo.svg"]));
        assert_eq!(meta["related_titles"], json!(["Mozilla", "Cargo"]));
        assert_eq!(meta["references"], json!(["http://rust-lang.org"]));
        assert_eq!(meta["sections"], json!(["History"]));
        assert_eq!(meta["revision_id"], json!(100));
        assert_eq!(meta["parent_id"], json!(99));
        assert_eq!(meta["page_url"], meta["source"]);
    }

    #[tokio::test]
    async fn reports_no_results_and_api_errors() {
        let server = MockServer::start().await;
        Mock::given(query_param("srsearch", "zzz"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"query": {"search": []}})),
            )
            .mount(&server)
            .await;
        Mock::given(query_param("srsearch", "bad"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"error": {"code": "x", "info": "bad request"}})),
            )
            .mount(&server)
            .await;
        let tool = WikipediaQueryRun::with_config(api(&server)).unwrap();
        let text = tool.call(json!({"query": "zzz"})).await.unwrap();
        assert_eq!(text, "No good Wikipedia Search Result was found");
        let error = tool.call(json!({"query": "bad"})).await.unwrap_err();
        assert!(matches!(&error, Error::Tool(m) if m.contains("bad request")), "{error:?}");
        assert!(WikipediaQueryRun::with_language("en.evil.com/x?").is_err());
        assert!(WikipediaQueryRun::with_language("de").is_ok());
    }
}

#[cfg(feature = "wolframalpha")]
mod wolframalpha {
    use langchain_community::tools::WolframAlphaTool;
    use langchain_core::Tool;
    use serde_json::json;
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, ResponseTemplate};

    use super::*;

    #[tokio::test]
    async fn sends_the_app_id_and_returns_text() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/v1/llm-api"))
            .and(query_param("input", "integrate x^2"))
            .and(query_param("appid", KEY))
            .respond_with(ResponseTemplate::new(200).set_body_string("Result: x^3/3 + C"))
            .expect(1)
            .mount(&server)
            .await;
        let tool = WolframAlphaTool::with_config(&key(), config(&server)).unwrap();
        assert_eq!(tool.definition().name, "wolfram_alpha");
        let text = tool.call(json!({"input": "integrate x^2"})).await.unwrap();
        assert_eq!(text, "Result: x^3/3 + C");
        assert!(!format!("{tool:?}").contains(KEY));
    }

    #[tokio::test]
    async fn keeps_the_app_id_out_of_errors() {
        let server = MockServer::start().await;
        Mock::given(path("/api/v1/llm-api"))
            .respond_with(
                ResponseTemplate::new(501)
                    .set_body_string(format!("Could not understand input (appid={KEY})")),
            )
            .mount(&server)
            .await;
        let tool = WolframAlphaTool::with_config(&key(), config(&server)).unwrap();
        check_error(&tool.call(json!({"input": "???"})).await.unwrap_err(), "501");
        assert!(WolframAlphaTool::with_config(&SecretString::new(" "), config(&server)).is_err());
    }
}

#[cfg(feature = "stackexchange")]
mod stackexchange {
    use langchain_core::Tool;
    use serde_json::{Value, json};
    use std::io::Write as _;

    use langchain_community::tools::StackExchangeTool;
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, ResponseTemplate};

    use super::*;

    fn gzip(bytes: &[u8]) -> Vec<u8> {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(bytes).unwrap();
        encoder.finish().unwrap()
    }

    fn reply() -> Value {
        json!({"items": [{
            "title": "How do I use &quot;async&quot;?",
            "body": "<p>I want to <code>await</code> things.</p>",
            "score": 12, "is_answered": true,
            "link": "https://stackoverflow.com/q/1"
        }], "has_more": false})
    }

    #[tokio::test]
    async fn inflates_gzip_replies() {
        let server = MockServer::start().await;
        let body = gzip(reply().to_string().as_bytes());
        Mock::given(method("GET"))
            .and(path("/2.3/search/advanced"))
            .and(query_param("q", "rust async"))
            .and(query_param("site", "superuser"))
            .and(query_param("filter", "withbody"))
            .and(query_param("pagesize", "2"))
            .and(query_param("key", KEY))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-encoding", "gzip")
                    .set_body_raw(body, "application/json"),
            )
            .expect(1)
            .mount(&server)
            .await;
        let tool = StackExchangeTool::with_config(config(&server))
            .unwrap()
            .with_site("superuser")
            .with_key(&key())
            .with_max_results(2);
        let text = tool.call(json!({"query": "rust async"})).await.unwrap();
        assert_eq!(
            text,
            "Question: How do I use \"async\"?\nI want to await things.\nScore: 12, answered: \
             true, link: https://stackoverflow.com/q/1"
        );
        assert!(!format!("{tool:?}").contains(KEY));
    }

    #[tokio::test]
    async fn reads_plain_replies_and_errors() {
        let server = MockServer::start().await;
        Mock::given(query_param("q", "plain"))
            .respond_with(ResponseTemplate::new(200).set_body_json(reply()))
            .mount(&server)
            .await;
        Mock::given(query_param("q", "none"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"items": []})))
            .mount(&server)
            .await;
        Mock::given(query_param("q", "bad"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error_id": 400, "error_name": "bad_parameter",
                "error_message": format!("key {KEY} is invalid")
            })))
            .mount(&server)
            .await;
        let tool = StackExchangeTool::with_config(config(&server)).unwrap().with_key(&key());
        assert!(tool.call(json!({"query": "plain"})).await.unwrap().starts_with("Question: "));
        let text = tool.call(json!({"query": "none"})).await.unwrap();
        assert_eq!(text, "No relevant results found for 'none' on stackoverflow");
        check_error(&tool.call(json!({"query": "bad"})).await.unwrap_err(), "400");
    }
}
