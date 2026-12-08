//! The search tools ported from LangChain Python (Google Scholar, Trends,
//! Lens, Jobs, Finance, Places and Custom Search, and SearchApi.io)
//! against local mocks of their APIs: request shape, auth, Python's output
//! text, error mapping, and keys kept out of errors.

#![cfg(any(
    feature = "google-finance",
    feature = "google-jobs",
    feature = "google-lens",
    feature = "google-places",
    feature = "google-scholar",
    feature = "google-search",
    feature = "google-trends",
    feature = "searchapi"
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

/// A route of SerpApi's `/search` for `engine` that answers `reply`.
#[allow(dead_code)]
async fn serp(server: &MockServer, engine: &str, extra: &[(&str, &str)], reply: serde_json::Value) {
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, ResponseTemplate};
    let mut mock = Mock::given(method("GET"))
        .and(path("/search"))
        .and(query_param("engine", engine))
        .and(query_param("api_key", KEY));
    for (name, value) in extra {
        mock = mock.and(query_param(*name, *value));
    }
    mock.respond_with(ResponseTemplate::new(200).set_body_json(reply)).mount(server).await;
}

/// A reply body with keys in a given order (`json!` sorts them).
#[allow(dead_code)]
fn ordered(body: &str) -> wiremock::ResponseTemplate {
    wiremock::ResponseTemplate::new(200).set_body_raw(body.to_owned(), "application/json")
}

#[cfg(feature = "google-scholar")]
mod scholar {
    use langchain_community::tools::{GoogleScholarAPIWrapper, GoogleScholarQueryRun};
    use langchain_core::Tool;
    use serde_json::json;
    use wiremock::matchers::{path, query_param};
    use wiremock::{Mock, ResponseTemplate};

    use super::*;

    fn paper(i: usize) -> serde_json::Value {
        json!({
            "title": format!("Paper {i}"),
            "publication_info": {"summary": "A Author - 2020", "authors": [{"name": "A"}, {"name": "B"}]},
            "inline_links": {"cited_by": {"total": 42}},
        })
    }

    #[tokio::test]
    async fn formats_results_and_pages() {
        let server = MockServer::start().await;
        let first: Vec<_> = (0..20).map(paper).collect();
        serp(
            &server,
            "google_scholar",
            &[("q", "llm"), ("start", "0"), ("num", "20"), ("hl", "en"), ("lr", "lang_en")],
            json!({"organic_results": first}),
        )
        .await;
        serp(
            &server,
            "google_scholar",
            &[("start", "20"), ("num", "20")],
            json!({"organic_results": [paper(20)]}),
        )
        .await;
        serp(
            &server,
            "google_scholar",
            &[("start", "40"), ("num", "5")],
            json!({"organic_results": [paper(40)]}),
        )
        .await;
        let wrapper = GoogleScholarAPIWrapper::with_config(&key(), config(&server))
            .unwrap()
            .with_top_k_results(45);
        let text = wrapper.run("llm").await.unwrap();
        // Python: pages at 0 and 20 (`while page < 25`), then 5 more at 40.
        assert_eq!(text.split("\n\n").count(), 22);
        assert!(text.starts_with(
            "Title: Paper 0\nAuthors: A,B\nSummary: A Author - 2020\nTotal-Citations: 42\n\nTitle: Paper 1"
        ));
        assert!(text.ends_with(
            "Title: Paper 40\nAuthors: A,B\nSummary: A Author - 2020\nTotal-Citations: 42"
        ));
    }

    #[tokio::test]
    async fn tool_defaults_and_empty_results() {
        let server = MockServer::start().await;
        serp(
            &server,
            "google_scholar",
            &[("num", "10"), ("start", "0")],
            json!({"organic_results": [
                {"title": "Only"}
            ]}),
        )
        .await;
        let tool = GoogleScholarQueryRun::new(
            GoogleScholarAPIWrapper::with_config(&key(), config(&server)).unwrap(),
        );
        assert_eq!(tool.definition().name, "google_scholar");
        let text = tool.call(json!({"query": "x"})).await.unwrap();
        assert_eq!(text, "Title: Only\nAuthors: \nSummary: \nTotal-Citations: ");

        let empty = MockServer::start().await;
        serp(&empty, "google_scholar", &[], json!({"search_metadata": {}})).await;
        let wrapper = GoogleScholarAPIWrapper::with_config(&key(), config(&empty)).unwrap();
        assert_eq!(wrapper.run("x").await.unwrap(), "No good Google Scholar Result was found");

        let failing = MockServer::start().await;
        Mock::given(path("/search"))
            .and(query_param("q", "x"))
            .respond_with(
                ResponseTemplate::new(401).set_body_json(json!({"error": format!("bad {KEY}")})),
            )
            .mount(&failing)
            .await;
        let tool = GoogleScholarQueryRun::new(
            GoogleScholarAPIWrapper::with_config(&key(), config(&failing)).unwrap(),
        );
        check_error(&tool.call(json!({"query": "x"})).await.unwrap_err(), "401");
        assert!(!format!("{tool:?}").contains(KEY));
        assert!(
            GoogleScholarAPIWrapper::with_config(&SecretString::new(" "), config(&failing))
                .is_err()
        );
    }
}

#[cfg(feature = "google-trends")]
mod trends {
    use langchain_community::tools::{GoogleTrendsAPIWrapper, GoogleTrendsQueryRun};
    use langchain_core::Tool;
    use serde_json::json;

    use super::*;

    #[tokio::test]
    async fn summarizes_like_python() {
        let server = MockServer::start().await;
        serp(
            &server,
            "google_trends",
            &[("data_type", "RELATED_QUERIES"), ("q", "rust")],
            json!({
                "related_queries": {
                    "rising": [{"query": "rust game"}, {"query": "rust lang"}],
                    "top": [{"query": "rust"}]
                }
            }),
        )
        .await;
        serp(
            &server,
            "google_trends",
            &[("q", "rust")],
            json!({
                "interest_over_time": {"timeline_data": [
                    {"date": "Dec 4 – 10, 2022", "values": [{"extracted_value": 40}]},
                    {"date": "Dec 11 – 17, 2022", "values": [{"extracted_value": 100}]},
                    {"date": "Dec 18 – 24, 2022", "values": [{"extracted_value": 50}]},
                    {"date": "Dec 25 – 31, 2022", "values": [{"extracted_value": 61}]}
                ]}
            }),
        )
        .await;
        let tool = GoogleTrendsQueryRun::new(
            GoogleTrendsAPIWrapper::with_config(&key(), config(&server)).unwrap(),
        );
        assert_eq!(tool.definition().name, "google_trends");
        let text = tool.call(json!({"query": "rust"})).await.unwrap();
        assert_eq!(
            text,
            "Query: rust\nDate From: Dec 4, 2022\nDate To: Dec 31, 2022\nMin Value: 40\n\
             Max Value: 100\nAverage Value: 62.75\nPercent Change: 52.5%\n\
             Trend values: 40, 100, 50, 61\nRising Related Queries: rust game, rust lang\n\
             Top Related Queries: rust"
        );
    }

    #[tokio::test]
    async fn reports_no_trend() {
        let server = MockServer::start().await;
        serp(&server, "google_trends", &[], json!({"interest_over_time": {"timeline_data": []}}))
            .await;
        let wrapper = GoogleTrendsAPIWrapper::with_config(&key(), config(&server)).unwrap();
        assert_eq!(wrapper.run("x").await.unwrap(), "No good Trend Result was found");
    }
}

#[cfg(feature = "google-lens")]
mod lens {
    use langchain_community::tools::{GoogleLensAPIWrapper, GoogleLensQueryRun};
    use langchain_core::Tool;
    use serde_json::json;
    use wiremock::matchers::path;
    use wiremock::{Mock, ResponseTemplate};

    use super::*;

    #[tokio::test]
    async fn lists_matches_like_python() {
        let server = MockServer::start().await;
        serp(&server, "google_lens", &[("url", "https://img.example/a.png?x=1&y=2")], json!({
            "search_metadata": {"status": "Success"},
            "knowledge_graph": [{"title": "Eiffel Tower", "subtitle": "Tower", "link": "https://k"}],
            "visual_matches": [
                {"title": "Photo", "source": "Site", "link": "https://s", "thumbnail": "https://t"}
            ],
            "reverse_image_search": {"link": "https://r"}
        }))
        .await;
        let tool = GoogleLensQueryRun::new(
            GoogleLensAPIWrapper::with_config(&key(), config(&server)).unwrap(),
        );
        assert_eq!(tool.definition().name, "google_lens");
        let text = tool.call(json!({"query": "https://img.example/a.png?x=1&y=2"})).await.unwrap();
        assert_eq!(
            text,
            "Subject:Eiffel Tower(Tower)\nLink to subject:https://k\n\nRelated Images:\n\n\
             Title: Photo\nSource(Site): https://s\nImage: https://t\n\n\
             Reverse Image SearchLink: https://r\n"
        );
    }

    #[tokio::test]
    async fn failures_become_text() {
        let server = MockServer::start().await;
        Mock::given(path("/search"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({"error": "bad"})))
            .mount(&server)
            .await;
        let wrapper = GoogleLensAPIWrapper::with_config(&key(), config(&server)).unwrap();
        assert_eq!(wrapper.run("https://a").await.unwrap(), "Google Lens search failed");
        let processing = MockServer::start().await;
        serp(&processing, "google_lens", &[], json!({"search_metadata": {"status": "Processing"}}))
            .await;
        let wrapper = GoogleLensAPIWrapper::with_config(&key(), config(&processing)).unwrap();
        assert_eq!(wrapper.run("https://a").await.unwrap(), "Google Lens search failed");
    }
}

#[cfg(feature = "google-jobs")]
mod jobs {
    use langchain_community::tools::{GoogleJobsAPIWrapper, GoogleJobsQueryRun};
    use langchain_core::Tool;
    use serde_json::json;

    use super::*;

    #[tokio::test]
    async fn describes_the_first_job() {
        let server = MockServer::start().await;
        serp(
            &server,
            "google_jobs",
            &[("q", "rust developer")],
            json!({"jobs_results": [
                {"title": "Rustacean", "company_name": "Ferris Inc", "location": "Remote",
                 "description": "Write Rust."},
                {"title": "Other", "company_name": "X", "location": "Y", "description": "Z"}
            ]}),
        )
        .await;
        let tool = GoogleJobsQueryRun::new(
            GoogleJobsAPIWrapper::with_config(&key(), config(&server)).unwrap(),
        );
        assert_eq!(tool.definition().name, "google_jobs");
        let text = tool.call(json!({"query": "rust developer"})).await.unwrap();
        let rule = "_______________________________________________";
        assert_eq!(
            text,
            format!(
                "\n{rule}\nJob Title: Rustacean\nCompany Name: Ferris Inc\nLocation: Remote\n\
                 Description: Write Rust.\n{rule}\n\n"
            )
        );
        let empty = MockServer::start().await;
        serp(&empty, "google_jobs", &[], json!({"error": "none"})).await;
        let tool = GoogleJobsQueryRun::new(
            GoogleJobsAPIWrapper::with_config(&key(), config(&empty)).unwrap(),
        );
        assert!(matches!(tool.call(json!({"query": "x"})).await.unwrap_err(), Error::Tool(_)));
    }
}

#[cfg(feature = "google-finance")]
mod finance {
    use langchain_community::tools::{GoogleFinanceAPIWrapper, GoogleFinanceQueryRun};
    use langchain_core::Tool;
    use serde_json::json;
    use wiremock::Mock;
    use wiremock::matchers::{path, query_param};

    use super::*;

    #[tokio::test]
    async fn summarizes_markets_in_reply_order() {
        let server = MockServer::start().await;
        let body = r#"{
            "futures_chain": [{"stock": "GOOG:NASDAQ", "price": "$140.00",
                "price_movement": {"percentage": 1.5, "movement": "Up"}}],
            "markets": {
                "us": [{"price": 4500.5, "price_movement": {"movement": "Up"}}],
                "europe": [{"price": 400, "price_movement": {"movement": "Down"}}],
                "crypto": [{"price": 1}],
                "asia": [{"price": "30,000", "price_movement": {"movement": "Up"}}]
            }
        }"#;
        Mock::given(path("/search"))
            .and(query_param("engine", "google_finance"))
            .and(query_param("q", "GOOG:NASDAQ"))
            .respond_with(ordered(body))
            .mount(&server)
            .await;
        let tool = GoogleFinanceQueryRun::new(
            GoogleFinanceAPIWrapper::with_config(&key(), config(&server)).unwrap(),
        );
        assert_eq!(tool.definition().name, "google_finance");
        let text = tool.call(json!({"query": "GOOG:NASDAQ"})).await.unwrap();
        assert_eq!(
            text,
            "\nQuery: GOOG:NASDAQ\nstock: GOOG:NASDAQ\nprice: $140.00\npercentage: 1.5\n\
             movement: Up\nus: price = 4500.5, movement = Up\neurope: price = 400, movement = \
             Down\nasia: price = 30,000, movement = Up\n"
        );
        let empty = MockServer::start().await;
        serp(&empty, "google_finance", &[], json!({})).await;
        let wrapper = GoogleFinanceAPIWrapper::with_config(&key(), config(&empty)).unwrap();
        assert_eq!(wrapper.run("X").await.unwrap(), "Nothing was found from the query: X");
        let summary = MockServer::start().await;
        serp(&summary, "google_finance", &[], json!({"markets": {}})).await;
        let wrapper = GoogleFinanceAPIWrapper::with_config(&key(), config(&summary)).unwrap();
        assert_eq!(wrapper.run("X").await.unwrap(), "\nQuery: X\nNo summary information\n");
    }
}

#[cfg(feature = "google-places")]
mod places {
    use langchain_community::tools::{GooglePlacesAPIWrapper, GooglePlacesTool};
    use langchain_core::Tool;
    use serde_json::json;
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, ResponseTemplate};

    use super::*;

    async fn details(server: &MockServer, id: &str, reply: serde_json::Value) {
        Mock::given(method("GET"))
            .and(path("/maps/api/place/details/json"))
            .and(query_param("placeid", id))
            .and(query_param("key", KEY))
            .respond_with(ResponseTemplate::new(200).set_body_json(reply))
            .mount(server)
            .await;
    }

    #[tokio::test]
    async fn prints_place_details() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/maps/api/place/textsearch/json"))
            .and(query_param("query", "coffee in Paris"))
            .and(query_param("key", KEY))
            .respond_with(ResponseTemplate::new(200).set_body_json(
                json!({"status": "OK", "results": [
                    {"place_id": "p1"}, {"place_id": "p2"}, {"place_id": "p3"}, {"place_id": "p4"}
                ]}),
            ))
            .expect(1)
            .mount(&server)
            .await;
        details(
            &server,
            "p1",
            json!({"status": "OK", "result": {
                "name": "Café A", "formatted_address": "1 Rue", "formatted_phone_number": "01 23",
                "website": "https://a.fr", "place_id": "p1"
            }}),
        )
        .await;
        details(&server, "p2", json!({"status": "NOT_FOUND"})).await;
        details(&server, "p3", json!({"status": "OK", "result": {"name": "Café C"}})).await;
        let wrapper = GooglePlacesAPIWrapper::with_config(&key(), config(&server))
            .unwrap()
            .with_top_k_results(3);
        let tool = GooglePlacesTool::new(wrapper);
        assert_eq!(tool.definition().name, "google_places");
        let text = tool.call(json!({"query": "coffee in Paris"})).await.unwrap();
        assert_eq!(
            text,
            "1. Café A\nAddress: 1 Rue\nGoogle place ID: p1\nPhone: 01 23\nWebsite: https://a.fr\n\n\
             \n2. Café C\nAddress: Unknown\nGoogle place ID: Unknown\nPhone: Unknown\nWebsite: Unknown\n\n"
        );
    }

    #[tokio::test]
    async fn no_results_and_errors() {
        let server = MockServer::start().await;
        Mock::given(path("/maps/api/place/textsearch/json"))
            .and(query_param("query", "nowhere"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"status": "ZERO_RESULTS", "results": []})),
            )
            .mount(&server)
            .await;
        Mock::given(path("/maps/api/place/textsearch/json"))
            .and(query_param("query", "denied"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "status": "REQUEST_DENIED", "error_message": format!("The key {KEY} is invalid.")
            })))
            .mount(&server)
            .await;
        let tool = GooglePlacesTool::new(
            GooglePlacesAPIWrapper::with_config(&key(), config(&server)).unwrap(),
        );
        assert_eq!(
            tool.call(json!({"query": "nowhere"})).await.unwrap(),
            "Google Places did not find any places that match the description"
        );
        check_error(&tool.call(json!({"query": "denied"})).await.unwrap_err(), "REQUEST_DENIED");
        assert!(!format!("{tool:?}").contains(KEY));
    }
}

#[cfg(feature = "google-search")]
mod custom_search {
    use langchain_community::tools::{
        GoogleSearchAPIWrapper, GoogleSearchResults, GoogleSearchRun,
    };
    use langchain_core::Tool;
    use serde_json::json;
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, ResponseTemplate};

    use super::*;

    #[tokio::test]
    async fn run_and_results() {
        let server = MockServer::start().await;
        let items = json!({"items": [
            {"title": "Rust", "link": "https://rust-lang.org", "snippet": "A language",
             "pagemap": {"cse_image": [{"src": "https://i"}], "cse_thumbnail": [{"width": "1"}]}},
            {"title": "Ferris", "link": "https://f.org"}
        ]});
        Mock::given(method("GET"))
            .and(path("/customsearch/v1"))
            .and(query_param("q", "rust"))
            .and(query_param("cx", "engine-1"))
            .and(query_param("num", "10"))
            .and(query_param("key", KEY))
            .respond_with(ResponseTemplate::new(200).set_body_json(&items))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/customsearch/v1/siterestrict"))
            .and(query_param("num", "4"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&items))
            .expect(1)
            .mount(&server)
            .await;
        let wrapper =
            GoogleSearchAPIWrapper::with_config(&key(), "engine-1", config(&server)).unwrap();
        let run = GoogleSearchRun::new(wrapper.clone());
        assert_eq!(run.definition().name, "google_search");
        assert_eq!(run.call(json!({"query": "rust"})).await.unwrap(), "A language");
        let results = GoogleSearchResults::new(wrapper.with_siterestrict(true));
        assert_eq!(results.definition().name, "google_search_results_json");
        assert_eq!(
            results.call(json!({"query": "rust"})).await.unwrap(),
            "[{'title': 'Rust', 'link': 'https://rust-lang.org', 'snippet': 'A language', \
             'image': 'https://i', 'thumbnail': None}, {'title': 'Ferris', 'link': 'https://f.org'}]"
        );
    }

    #[tokio::test]
    async fn empty_and_errors() {
        let server = MockServer::start().await;
        Mock::given(path("/customsearch/v1"))
            .and(query_param("q", "none"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"kind": "customsearch#search"})),
            )
            .mount(&server)
            .await;
        Mock::given(path("/customsearch/v1"))
            .and(query_param("q", "fail"))
            .respond_with(
                ResponseTemplate::new(403)
                    .set_body_json(json!({"error": {"message": format!("key {KEY} denied")}})),
            )
            .mount(&server)
            .await;
        let wrapper = GoogleSearchAPIWrapper::with_config(&key(), "cx", config(&server)).unwrap();
        assert_eq!(wrapper.run("none").await.unwrap(), "No good Google Search Result was found");
        assert_eq!(
            GoogleSearchResults::new(wrapper.clone()).call(json!({"query": "none"})).await.unwrap(),
            "[{'Result': 'No good Google Search Result was found'}]"
        );
        check_error(
            &GoogleSearchRun::new(wrapper).call(json!({"query": "fail"})).await.unwrap_err(),
            "403",
        );
    }
}

#[cfg(feature = "searchapi")]
mod searchapi {
    use langchain_community::tools::{SearchApiAPIWrapper, SearchApiResults, SearchApiRun};
    use langchain_core::Tool;
    use serde_json::json;
    use wiremock::matchers::{header, method, path, query_param};
    use wiremock::{Mock, ResponseTemplate};

    use super::*;

    async fn reply(server: &MockServer, query: &str, body: serde_json::Value) {
        Mock::given(method("GET"))
            .and(path("/api/v1/search"))
            .and(header("authorization", format!("Bearer {KEY}").as_str()))
            .and(query_param("engine", "google"))
            .and(query_param("q", query))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(server)
            .await;
    }

    #[tokio::test]
    async fn result_as_string_like_python() {
        let server = MockServer::start().await;
        reply(&server, "answer", json!({"answer_box": {"answer": "42", "snippet": "s"}})).await;
        reply(&server, "snippet", json!({"answer_box": {"snippet": "s"}})).await;
        reply(
            &server,
            "graph",
            json!({"knowledge_graph": {"description": "d"}, "organic_results": []}),
        )
        .await;
        reply(
            &server,
            "organic",
            json!({"organic_results": [{"snippet": "a"}, {"title": "t"}, {"snippet": "b"}]}),
        )
        .await;
        reply(&server, "jobs", json!({"jobs": [{"description": "j1"}, {"description": "j2"}]}))
            .await;
        reply(
            &server,
            "videos",
            json!({"videos": [{"title": "v", "link": "https://v"}, {"link": "x"}]}),
        )
        .await;
        reply(
            &server,
            "images",
            json!({"images": [{"title": "i", "original": {"link": "https://i"}}]}),
        )
        .await;
        reply(&server, "none", json!({"search_metadata": {}})).await;
        let tool =
            SearchApiRun::new(SearchApiAPIWrapper::with_config(&key(), config(&server)).unwrap());
        assert_eq!(tool.definition().name, "searchapi");
        for (query, expected) in [
            ("answer", "42"),
            ("snippet", "s"),
            ("graph", "d"),
            ("organic", "a\nb"),
            ("jobs", "j1\nj2"),
            ("videos", "Title: \"v\" Link: https://v"),
            ("images", "Title: \"i\" Link: https://i"),
            ("none", "No good search result found"),
        ] {
            assert_eq!(tool.call(json!({"query": query})).await.unwrap(), expected, "{query}");
        }
    }

    #[tokio::test]
    async fn results_engine_params_and_errors() {
        let server = MockServer::start().await;
        Mock::given(path("/api/v1/search"))
            .and(query_param("engine", "google_news"))
            .and(query_param("q", "rust"))
            .and(query_param("num", "5"))
            .respond_with(ordered(r#"{"z": 1, "a": [true, null, 1.0, "it's"]}"#))
            .mount(&server)
            .await;
        Mock::given(path("/api/v1/search"))
            .and(query_param("q", "fail"))
            .respond_with(ResponseTemplate::new(401).set_body_json(json!({"error": "Invalid key"})))
            .mount(&server)
            .await;
        let wrapper = SearchApiAPIWrapper::with_config(&key(), config(&server))
            .unwrap()
            .with_engine("google_news");
        assert_eq!(
            wrapper.results_text("rust", &[("num", "5")]).await.unwrap(),
            "{'z': 1, 'a': [True, None, 1.0, \"it's\"]}"
        );
        let tool = SearchApiResults::new(wrapper);
        assert_eq!(tool.definition().name, "searchapi_results_json");
        check_error(&tool.call(json!({"query": "fail"})).await.unwrap_err(), "401");
        assert!(!format!("{tool:?}").contains(KEY));
    }
}
