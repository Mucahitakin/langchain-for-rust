//! The web loaders against local mock servers. The mocks listen on
//! 127.0.0.1, so the fetchers here allow private networks; the default
//! refusal is checked too (the address rules themselves are unit-tested in
//! the fetcher module).

#![cfg(feature = "web")]
#![allow(clippy::unwrap_used)]

use std::time::Duration;

use futures::StreamExt;
use langchain_community::document_loaders::{WebBaseLoader, WebFetcher};
use langchain_core::{BaseLoader, Error};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn fetcher() -> WebFetcher {
    WebFetcher::builder().allow_private_network(true).build().unwrap()
}

fn html(body: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_raw(body.to_owned(), "text/html; charset=utf-8")
}

async fn serve(server: &MockServer, route: &str, response: ResponseTemplate) {
    Mock::given(method("GET")).and(path(route)).respond_with(response).mount(server).await;
}

/// How many requests reached `route`.
async fn hits(server: &MockServer, route: &str) -> usize {
    server.received_requests().await.unwrap().iter().filter(|r| r.url.path() == route).count()
}

#[tokio::test]
async fn loads_pages_in_order_with_metadata() {
    let server = MockServer::start().await;
    serve(
        &server,
        "/a",
        html(
            "<html lang=\"en\"><head><title> Page  A </title><script>x()</script></head>\
             <body><h1>Hello</h1><p>World</p></body></html>",
        ),
    )
    .await;
    serve(&server, "/b.txt", ResponseTemplate::new(200).set_body_raw("plain", "text/plain")).await;
    let urls = [format!("{}/a", server.uri()), format!("{}/b.txt", server.uri())];
    let loader = WebBaseLoader::new(urls.clone()).unwrap().with_fetcher(fetcher());
    let documents = loader.load().await.unwrap();
    assert_eq!(documents.len(), 2);
    assert_eq!(documents[0].page_content, "Hello\n\nWorld");
    assert_eq!(documents[0].metadata["source"], urls[0].as_str());
    assert_eq!(documents[0].metadata["title"], "Page A");
    assert_eq!(documents[0].metadata["language"], "en");
    assert_eq!(documents[1].page_content, "plain");
    assert_eq!(documents[1].metadata["source"], urls[1].as_str());
}

#[tokio::test]
async fn refuses_private_networks_by_default() {
    let server = MockServer::start().await;
    serve(&server, "/", html("<p>secret</p>")).await;
    let loader = WebBaseLoader::new([server.uri()]).unwrap();
    let error = loader.load().await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput(_)), "{error:?}");
    assert!(error.to_string().contains("not a public address"), "{error}");
    assert_eq!(server.received_requests().await.unwrap().len(), 0);
    // `localhost` resolves to loopback, which is refused as well.
    let port = server.address().port();
    let named = WebBaseLoader::new([format!("http://localhost:{port}/")]).unwrap();
    assert!(named.load().await.is_err());
    assert_eq!(server.received_requests().await.unwrap().len(), 0);
    // So are other schemes and URLs with credentials.
    for url in ["file:///etc/passwd".to_owned(), format!("http://user:pw@127.0.0.1:{port}/")] {
        let loader = WebBaseLoader::new([url]).unwrap().with_fetcher(fetcher());
        assert!(matches!(loader.load().await, Err(Error::InvalidInput(_))));
    }
}

#[tokio::test]
async fn follows_and_checks_redirects() {
    let server = MockServer::start().await;
    let redirect = |to: &str| ResponseTemplate::new(302).insert_header("location", to);
    serve(&server, "/start", redirect("/middle")).await;
    serve(&server, "/middle", redirect("/end")).await;
    serve(&server, "/end", html("<p>landed</p>")).await;
    serve(&server, "/loop", redirect("/loop")).await;
    serve(&server, "/to-file", redirect("file:///etc/passwd")).await;
    let port = server.address().port();
    serve(&server, "/to-credentials", redirect(&format!("http://u:p@127.0.0.1:{port}/end"))).await;
    let fetcher = fetcher();
    let page = fetcher.fetch(&format!("{}/start", server.uri())).await.unwrap();
    assert_eq!(page.url, format!("{}/end", server.uri()));
    assert_eq!(page.body, b"<p>landed</p>");
    let error = fetcher.fetch(&format!("{}/loop", server.uri())).await.unwrap_err();
    assert!(matches!(error, Error::LimitExceeded(_)), "{error:?}");
    assert_eq!(hits(&server, "/loop").await, 6);
    for route in ["/to-file", "/to-credentials"] {
        let error = fetcher.fetch(&format!("{}{route}", server.uri())).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)), "{route}: {error:?}");
    }
    let strict =
        WebFetcher::builder().allow_private_network(true).max_redirects(0).build().unwrap();
    assert!(strict.fetch(&format!("{}/start", server.uri())).await.is_err());
}

#[tokio::test]
async fn enforces_content_types_sizes_and_statuses() {
    let server = MockServer::start().await;
    serve(&server, "/image", ResponseTemplate::new(200).set_body_raw(vec![0u8; 8], "image/png"))
        .await;
    serve(&server, "/big", html(&"x".repeat(5000))).await;
    serve(&server, "/missing", ResponseTemplate::new(404).set_body_string("nope")).await;
    serve(&server, "/ok", html("<p>fine</p>")).await;
    let fetcher = WebFetcher::builder()
        .allow_private_network(true)
        .max_bytes(1000)
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    let fetch = |route: &str| {
        let url = format!("{}{route}", server.uri());
        let fetcher = fetcher.clone();
        async move { fetcher.fetch(&url).await }
    };
    assert!(matches!(fetch("/image").await, Err(Error::InvalidInput(_))));
    assert!(matches!(fetch("/big").await, Err(Error::LimitExceeded(_))));
    let missing = fetch("/missing").await;
    assert!(
        matches!(&missing, Err(Error::Provider { status: Some(404), message, .. }) if message.contains("/missing")),
        "{missing:?}"
    );
    let urls = ["/missing", "/ok", "/image"].map(|route| format!("{}{route}", server.uri()));
    let strict = WebBaseLoader::new(urls.clone()).unwrap().with_fetcher(fetcher.clone());
    let items: Vec<_> = strict.lazy_load().collect().await;
    assert_eq!(items.len(), 1, "the stream ends after the first error");
    assert!(items[0].is_err());
    let lenient = WebBaseLoader::new(urls).unwrap().with_fetcher(fetcher).continue_on_failure(true);
    let documents = lenient.load().await.unwrap();
    assert_eq!(documents.len(), 1);
    assert_eq!(documents[0].page_content, "fine");
}

#[cfg(feature = "sitemap")]
mod sitemap {
    use std::io::Write as _;

    use flate2::Compression;
    use flate2::write::GzEncoder;
    use langchain_community::document_loaders::SitemapLoader;

    use super::*;

    fn xml(body: String) -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_raw(body, "application/xml")
    }

    async fn site() -> MockServer {
        let server = MockServer::start().await;
        let base = server.uri();
        let index = format!(
            "<?xml version=\"1.0\"?><sitemapindex xmlns=\"http://www.sitemaps.org/schemas/sitemap/0.9\">\
             <sitemap><loc>{base}/docs.xml</loc></sitemap>\
             <sitemap><loc>{base}/blog.xml.gz</loc></sitemap>\
             <sitemap><loc>{base}/docs.xml</loc></sitemap></sitemapindex>"
        );
        let docs = format!(
            "<urlset xmlns=\"http://www.sitemaps.org/schemas/sitemap/0.9\">\
             <url><loc>{base}/docs/a</loc><lastmod>2024-05-01</lastmod><priority>0.9</priority></url>\
             <url><loc>{base}/docs/b</loc><changefreq>daily</changefreq></url>\
             <url><loc>{base}/docs/a</loc></url></urlset>"
        );
        let blog = format!(
            "<urlset xmlns=\"http://www.sitemaps.org/schemas/sitemap/0.9\">\
             <url><loc>{base}/blog/post</loc></url></urlset>"
        );
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(blog.as_bytes()).unwrap();
        serve(&server, "/sitemap.xml", xml(index)).await;
        serve(&server, "/docs.xml", xml(docs)).await;
        serve(
            &server,
            "/blog.xml.gz",
            ResponseTemplate::new(200).set_body_raw(gz.finish().unwrap(), "application/gzip"),
        )
        .await;
        serve(&server, "/docs/a", html("<title>A</title><p>Doc A</p>")).await;
        serve(&server, "/docs/b", html("<p>Doc B</p>")).await;
        serve(&server, "/blog/post", html("<p>Post</p>")).await;
        server
    }

    #[tokio::test]
    async fn loads_an_index_of_sitemaps() {
        let server = site().await;
        let base = server.uri();
        let loader =
            SitemapLoader::new(format!("{base}/sitemap.xml")).unwrap().with_fetcher(fetcher());
        let documents = loader.load().await.unwrap();
        let sources: Vec<_> = documents.iter().map(|d| d.metadata["source"].clone()).collect();
        assert_eq!(
            sources,
            [format!("{base}/docs/a"), format!("{base}/docs/b"), format!("{base}/blog/post")]
        );
        assert_eq!(documents[0].page_content, "Doc A");
        assert_eq!(documents[0].metadata["title"], "A");
        assert_eq!(documents[0].metadata["lastmod"], "2024-05-01");
        assert_eq!(documents[0].metadata["priority"], "0.9");
        assert_eq!(documents[1].metadata["changefreq"], "daily");
        assert_eq!(hits(&server, "/docs.xml").await, 1, "child sitemaps are read once");
        assert_eq!(hits(&server, "/docs/a").await, 1, "URLs are deduplicated");
    }

    #[tokio::test]
    async fn filters_and_lists_urls_without_fetching() {
        let server = site().await;
        let base = server.uri();
        let loader = SitemapLoader::new(format!("{base}/sitemap.xml"))
            .unwrap()
            .with_fetcher(fetcher())
            .with_filter_urls(["/docs/"])
            .unwrap()
            .only_urls(true);
        let documents = loader.load().await.unwrap();
        assert_eq!(documents.len(), 2);
        assert!(documents.iter().all(|d| d.page_content.is_empty()));
        assert_eq!(documents[0].metadata["lastmod"], "2024-05-01");
        assert_eq!(hits(&server, "/docs/a").await, 0, "no page was fetched");
        let prefixed = SitemapLoader::new(format!("{base}/sitemap.xml"))
            .unwrap()
            .with_fetcher(fetcher())
            .with_url_prefixes([format!("{base}/blog/")])
            .with_max_urls(5)
            .only_urls(true);
        let documents = prefixed.load().await.unwrap();
        assert_eq!(documents.len(), 1);
        assert_eq!(documents[0].metadata["source"], format!("{base}/blog/post").as_str());
        let capped = SitemapLoader::new(format!("{base}/sitemap.xml"))
            .unwrap()
            .with_fetcher(fetcher())
            .with_max_urls(1)
            .only_urls(true);
        assert_eq!(capped.load().await.unwrap().len(), 1);
        assert!(SitemapLoader::new("x").unwrap().with_filter_urls(["("]).is_err());
    }

    #[tokio::test]
    async fn reports_malformed_sitemaps() {
        let server = MockServer::start().await;
        serve(&server, "/bad.xml", xml("<urlset><url><loc>x</url>".into())).await;
        serve(&server, "/html", html("<html></html>")).await;
        for route in ["/bad.xml", "/html"] {
            let loader = SitemapLoader::new(format!("{}{route}", server.uri()))
                .unwrap()
                .with_fetcher(fetcher());
            assert!(loader.load().await.is_err(), "{route}");
        }
    }
}

#[cfg(feature = "recursive-url")]
mod crawl {
    use langchain_community::document_loaders::RecursiveUrlLoader;

    use super::*;

    async fn site() -> MockServer {
        let server = MockServer::start().await;
        let base = server.uri();
        serve(
            &server,
            "/docs/",
            html(&format!(
                "<title>Home</title><a href=\"a.html\">A</a> <a href=\"a.html#x\">A again</a> \
                 <a href=\"/blog/\">outside the scope</a> \
                 <a href=\"{base}/docs/private/x\">excluded</a> <a href=\"missing\">broken</a>"
            )),
        )
        .await;
        serve(
            &server,
            "/docs/a.html",
            html("<p>A</p><a href=\"b/\">B</a><a href=\"/docs/\">home</a>"),
        )
        .await;
        serve(&server, "/docs/b/", html("<p>B</p><a href=\"c\">C</a>")).await;
        serve(&server, "/docs/b/c", html("<p>C</p>")).await;
        serve(&server, "/blog/", html("<p>blog</p>")).await;
        serve(&server, "/docs/private/x", html("<p>private</p>")).await;
        server
    }

    fn texts(documents: &[langchain_core::Document]) -> Vec<String> {
        documents
            .iter()
            .map(|d| d.page_content.lines().next().unwrap_or_default().to_owned())
            .collect()
    }

    #[tokio::test]
    async fn crawls_breadth_first_within_scope() {
        let server = site().await;
        let loader = RecursiveUrlLoader::new(format!("{}/docs/", server.uri()))
            .unwrap()
            .with_fetcher(fetcher())
            .with_exclude_dirs([format!("{}/docs/private/", server.uri())]);
        let documents = loader.load().await.unwrap();
        // Depth 0, 1 and 2; `c` is at depth 3.
        assert_eq!(texts(&documents)[1..], ["A", "B"]);
        assert_eq!(documents[0].metadata["title"], "Home");
        assert_eq!(
            documents[1].metadata["source"],
            format!("{}/docs/a.html", server.uri()).as_str()
        );
        assert_eq!(
            hits(&server, "/docs/a.html").await,
            1,
            "fragments are stripped, pages visited once"
        );
        assert_eq!(hits(&server, "/docs/").await, 1);
        assert_eq!(hits(&server, "/blog/").await, 0);
        assert_eq!(hits(&server, "/docs/private/x").await, 0);
        assert_eq!(hits(&server, "/docs/b/c").await, 0);
        assert_eq!(hits(&server, "/docs/missing").await, 1, "broken links are skipped");
    }

    #[tokio::test]
    async fn depth_pages_and_outside_links() {
        let server = site().await;
        let start = format!("{}/docs/", server.uri());
        let only_start =
            RecursiveUrlLoader::new(&start).unwrap().with_fetcher(fetcher()).with_max_depth(0);
        assert_eq!(texts(&only_start.load().await.unwrap()).len(), 1);
        let deep = RecursiveUrlLoader::new(&start)
            .unwrap()
            .with_fetcher(fetcher())
            .with_max_depth(5)
            .with_max_pages(3);
        assert_eq!(deep.load().await.unwrap().len(), 3);
        let open = RecursiveUrlLoader::new(&start)
            .unwrap()
            .with_fetcher(fetcher())
            .with_max_depth(1)
            .prevent_outside(false);
        let documents = open.load().await.unwrap();
        assert!(texts(&documents).contains(&"blog".to_owned()));
        assert!(texts(&documents).contains(&"private".to_owned()));
        let strict = RecursiveUrlLoader::new(&start)
            .unwrap()
            .with_fetcher(fetcher())
            .continue_on_failure(false);
        assert!(strict.load().await.is_err(), "the broken link ends the crawl");
    }
}
