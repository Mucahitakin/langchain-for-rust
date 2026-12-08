//! The Figma and GitBook loaders against local mock servers. The GitBook
//! mocks listen on 127.0.0.1, so its fetchers allow private networks.

#![cfg(any(feature = "figma", feature = "gitbook"))]
#![allow(clippy::unwrap_used)]

#[cfg(feature = "figma")]
mod figma {
    use langchain_community::HttpConfig;
    use langchain_community::document_loaders::FigmaFileLoader;
    use langchain_core::utils::RetryPolicy;
    use langchain_core::{BaseLoader, SecretString};
    use wiremock::matchers::{header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const TOKEN: &str = "figd_secret-token-0123";

    fn config(server: &MockServer) -> HttpConfig {
        let mut config = HttpConfig::new(server.uri());
        config.retry = RetryPolicy::none();
        config
    }

    #[tokio::test]
    async fn loads_nodes_as_one_stringified_document() {
        let server = MockServer::start().await;
        let body = r#"{"name": "Design", "lastModified": "2024-01-01",
            "nodes": {"1:2": {"document": {"id": "1:2", "visible": true, "children": [
                {"name": "Frame"}, "text"]}}}, "version": 7, "ratio": 1.0, "thumb": null}"#;
        Mock::given(method("GET"))
            .and(path("/v1/files/AbC123/nodes"))
            .and(query_param("ids", "1:2,3:4"))
            .and(header("x-figma-token", TOKEN))
            .respond_with(ResponseTemplate::new(200).set_body_raw(body, "application/json"))
            .expect(1)
            .mount(&server)
            .await;
        let loader = FigmaFileLoader::with_config(
            &SecretString::new(TOKEN),
            "1:2,3:4",
            "AbC123",
            config(&server),
        )
        .unwrap();
        let documents = loader.load().await.unwrap();
        assert_eq!(documents.len(), 1);
        assert_eq!(
            documents[0].page_content,
            "name: Design\nlastModified: 2024-01-01\nnodes: \n1:2: \ndocument: \nid: 1:2\n\
             visible: True\nchildren: \nname: Frame\n\ntext\n\n\n\nversion: 7\nratio: 1.0\n\
             thumb: None\n"
        );
        assert_eq!(
            documents[0].metadata["source"],
            format!("{}/v1/files/AbC123/nodes?ids=1:2,3:4", server.uri()).as_str()
        );
        assert!(!format!("{loader:?}").contains(TOKEN));
    }

    #[tokio::test]
    async fn errors_hide_the_token() {
        let server = MockServer::start().await;
        Mock::given(path("/v1/files/k/nodes"))
            .respond_with(
                ResponseTemplate::new(403)
                    .set_body_json(serde_json::json!({"status": 403, "err": TOKEN})),
            )
            .mount(&server)
            .await;
        let loader =
            FigmaFileLoader::with_config(&SecretString::new(TOKEN), "0:1", "k", config(&server))
                .unwrap();
        let error = loader.load().await.unwrap_err();
        let shown = format!("{error} {error:?}");
        assert!(shown.contains("403") && !shown.contains(TOKEN), "{shown}");
        assert!(FigmaFileLoader::new(&SecretString::new("t"), "0:1", "..").is_err());
        assert!(FigmaFileLoader::new(&SecretString::new(" "), "0:1", "k").is_err());
    }
}

#[cfg(feature = "gitbook")]
mod gitbook {
    use langchain_community::document_loaders::{GitbookLoader, WebFetcher};
    use langchain_core::{BaseLoader, Error};
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn fetcher() -> WebFetcher {
        WebFetcher::builder().allow_private_network(true).build().unwrap()
    }

    async fn serve(server: &MockServer, route: &str, body: String, kind: &str) {
        Mock::given(method("GET"))
            .and(path(route))
            .respond_with(ResponseTemplate::new(200).set_body_raw(body, kind))
            .mount(server)
            .await;
    }

    fn page(title: &str, text: &str) -> String {
        format!(
            "<html><body><nav>Menu</nav><main>\n<h1>{title}</h1>\n<p>{text}</p>\
             <script>track()</script></main></body></html>"
        )
    }

    #[tokio::test]
    async fn loads_one_page() {
        let server = MockServer::start().await;
        serve(&server, "/docs/intro", page("Intro", "Hello"), "text/html").await;
        let url = format!("{}/docs/intro", server.uri());
        let loader = GitbookLoader::new(&url, false, None).unwrap().with_fetcher(fetcher());
        let documents = loader.load().await.unwrap();
        assert_eq!(documents.len(), 1);
        assert_eq!(documents[0].page_content, "Intro\n\n\nHello");
        assert_eq!(documents[0].metadata["title"], "Intro");
        assert_eq!(documents[0].metadata["source"], url.as_str());

        serve(&server, "/plain", "<p>no main</p>".into(), "text/html").await;
        let loader = GitbookLoader::new(&format!("{}/plain", server.uri()), false, None)
            .unwrap()
            .with_fetcher(fetcher());
        assert!(loader.load().await.unwrap().is_empty());
        let selected = GitbookLoader::new(&format!("{}/plain", server.uri()), false, None)
            .unwrap()
            .with_content_selector("p")
            .unwrap()
            .with_fetcher(fetcher());
        assert_eq!(selected.load().await.unwrap()[0].page_content, "no main");
    }

    #[tokio::test]
    async fn loads_all_paths_through_sitemap_indexes() {
        let server = MockServer::start().await;
        let base = server.uri();
        let xml = "application/xml";
        serve(
            &server,
            "/sitemap.xml",
            format!(
                "<sitemapindex xmlns=\"http://www.sitemaps.org/schemas/sitemap/0.9\">\
                 <sitemap><loc>{base}/sitemap-pages.xml</loc></sitemap>\
                 <sitemap><loc>https://elsewhere.example/sitemap.xml</loc></sitemap>\
                 <sitemap><loc>{base}/sitemap.xml</loc></sitemap>\
                 </sitemapindex>"
            ),
            xml,
        )
        .await;
        serve(
            &server,
            "/sitemap-pages.xml",
            format!(
                "<urlset xmlns=\"http://www.sitemaps.org/schemas/sitemap/0.9\">\
                 <url><loc>{base}/a</loc></url><url><loc>https://elsewhere.example/x</loc></url>\
                 <url><loc>{base}/b</loc></url><url><loc>{base}/missing</loc></url></urlset>"
            ),
            xml,
        )
        .await;
        serve(&server, "/a", page("A", "first"), "text/html").await;
        serve(&server, "/b", page("B", "second"), "text/html").await;
        let loader =
            GitbookLoader::new(&format!("{base}/"), true, None).unwrap().with_fetcher(fetcher());
        assert_eq!(loader.start_url(), format!("{base}/sitemap.xml"));
        let error = loader.load().await.unwrap_err();
        assert!(matches!(error, Error::Provider { status: Some(404), .. }), "{error:?}");

        let documents = loader.continue_on_failure(true).load().await.unwrap();
        let sources: Vec<&str> =
            documents.iter().map(|d| d.metadata["source"].as_str().unwrap()).collect();
        assert_eq!(sources, [format!("{base}/a"), format!("{base}/b")]);
        assert_eq!(documents[1].page_content, "B\n\n\nsecond");
        assert!(
            server.received_requests().await.unwrap().iter().all(|r| r.url.path() != "/x"),
            "a page outside the allowed domains was fetched"
        );
    }

    #[test]
    fn refuses_start_urls_outside_allowed_domains() {
        let loader = GitbookLoader::new("https://docs.example.com/page", true, None).unwrap();
        assert_eq!(loader.start_url(), "https://docs.example.com/page/sitemap.xml");
        let error = GitbookLoader::new("https://docs.example.com", true, None)
            .unwrap()
            .with_sitemap_url("https://evil.example/sitemap.xml")
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)), "{error:?}");
        let loader = GitbookLoader::new("https://docs.example.com", true, None)
            .unwrap()
            .with_allowed_domains(["docs.example.com", "cdn.example.com"])
            .unwrap()
            .with_sitemap_url("https://cdn.example.com/sitemap.xml")
            .unwrap();
        assert_eq!(loader.start_url(), "https://cdn.example.com/sitemap.xml");
        assert!(GitbookLoader::new("ftp://docs.example.com", false, None).is_err());
        assert!(
            GitbookLoader::new("https://docs.example.com", false, None)
                .unwrap()
                .with_content_selector("[[")
                .is_err()
        );
    }
}
