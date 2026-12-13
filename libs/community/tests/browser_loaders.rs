//! The loaders built on a browser. The HTTP APIs (Browserless, Browserbase)
//! run against mock servers; the loaders that drive Chromium run only with
//! `LANGCHAIN_TEST_BROWSER=1`, on pages served by a mock server, with the
//! Chromium they find (Playwright's, or an installed Chrome or Edge).
//! Browserbase's browser is a Chromium started here, from
//! `LANGCHAIN_TEST_CHROMIUM`.

#![allow(clippy::unwrap_used)]

use serde_json::json;
#[allow(unused_imports)]
use wiremock::matchers::{body_json, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[cfg(feature = "browserless")]
mod browserless {
    use super::*;
    use langchain_community::document_loaders::BrowserlessLoader;
    use langchain_core::{BaseLoader, SecretString};

    #[tokio::test]
    async fn scrape_gives_the_text_of_body() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/scrape"))
            .and(query_param("token", "t0k"))
            .and(body_json(json!({"url": "https://a.example", "elements": [{"selector": "body"}]})))
            .respond_with(ResponseTemplate::new(200).set_body_json(
                json!({"data": [{"selector": "body", "results": [{"text": "Hello", "html": "<b>Hello</b>"}]}]}),
            ))
            .mount(&server)
            .await;
        let loader = BrowserlessLoader::new(&SecretString::new("t0k"), ["https://a.example"])
            .with_base_url(server.uri());
        let docs = loader.load().await.unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].page_content, "Hello");
        assert_eq!(
            docs[0].metadata,
            json!({"source": "https://a.example"}).as_object().unwrap().clone()
        );
    }

    #[tokio::test]
    async fn content_keeps_any_reply() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/content"))
            .and(body_json(json!({"url": "https://b.example"})))
            .respond_with(ResponseTemplate::new(500).set_body_string("<html>oops</html>"))
            .mount(&server)
            .await;
        let loader = BrowserlessLoader::new(&SecretString::new("t0k"), ["https://b.example"])
            .with_base_url(server.uri())
            .with_text_content(false);
        let docs = loader.load().await.unwrap();
        assert_eq!(docs[0].page_content, "<html>oops</html>");
    }

    #[tokio::test]
    async fn a_scrape_without_results_fails_without_the_token() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/scrape"))
            .respond_with(ResponseTemplate::new(401).set_body_json(json!({"error": "no"})))
            .mount(&server)
            .await;
        let loader =
            BrowserlessLoader::new(&SecretString::new("s3cret-token"), ["https://a.example"])
                .with_base_url(server.uri());
        let error = loader.load().await.unwrap_err().to_string();
        assert!(!error.contains("s3cret-token"), "{error}");
    }
}

#[cfg(feature = "browserbase")]
mod browserbase {
    use super::*;
    use langchain_community::document_loaders::BrowserbaseLoader;
    use langchain_core::{BaseLoader, SecretString};
    use langchain_http::HttpConfig;

    fn loader(server: &MockServer) -> BrowserbaseLoader {
        BrowserbaseLoader::with_config(
            ["https://a.example"],
            &SecretString::new("bb-key"),
            HttpConfig::new(server.uri()),
        )
        .unwrap()
    }

    #[tokio::test]
    async fn a_new_session_needs_a_project() {
        let server = MockServer::start().await;
        let error = loader(&server).load().await.unwrap_err();
        assert_eq!(error.to_string(), "project_id is required to create a session");
    }

    #[tokio::test]
    async fn proxy_fails_as_in_python() {
        let server = MockServer::start().await;
        let error = loader(&server).with_project_id("p").with_proxy(true).load().await.unwrap_err();
        assert_eq!(
            error.to_string(),
            "Sessions.create() got an unexpected keyword argument 'proxy'"
        );
    }

    #[tokio::test]
    async fn sessions_are_created_and_connected_to() {
        let Some(chromium) = std::env::var_os("LANGCHAIN_TEST_CHROMIUM") else {
            eprintln!("skipped: LANGCHAIN_TEST_CHROMIUM is not set");
            return;
        };
        let pages = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/doc"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                "<!DOCTYPE html><html><body><p>Hi <b>there</b></p><script>document.body.append('!')</script></body></html>",
                "text/html",
            ))
            .mount(&pages)
            .await;
        let url = format!("{}/doc", pages.uri());
        // Each session is a browser of its own, as on Browserbase.
        let load = |text_content: bool| {
            let url = url.clone();
            let chromium = chromium.clone();
            async move {
                let browser = super::chromium::start(&chromium).await;
                let api = MockServer::start().await;
                Mock::given(method("POST"))
                    .and(path("/v1/sessions"))
                    .and(body_json(json!({"projectId": "proj"})))
                    .and(wiremock::matchers::header("x-bb-api-key", "bb-key"))
                    .respond_with(
                        ResponseTemplate::new(201)
                            .set_body_json(json!({"id": "s1", "connectUrl": browser.ws_url})),
                    )
                    .expect(1)
                    .mount(&api)
                    .await;
                BrowserbaseLoader::with_config(
                    [url],
                    &SecretString::new("bb-key"),
                    HttpConfig::new(api.uri()),
                )
                .unwrap()
                .with_project_id("proj")
                .with_text_content(text_content)
                .load()
                .await
                .unwrap()
            }
        };
        let docs = load(false).await;
        assert_eq!(
            docs[0].page_content,
            "<!DOCTYPE html><html><head></head><body><p>Hi <b>there</b></p><script>document.body.append('!')</script>!</body></html>"
        );
        assert_eq!(docs[0].metadata, json!({"url": url}).as_object().unwrap().clone());
        let docs = load(true).await;
        assert_eq!(docs[0].page_content, "Hi there\n\n!");
    }
}

/// A Chromium started for a test, as Browserbase would run one.
#[cfg(feature = "browserbase")]
mod chromium {
    use std::process::Stdio;

    use tokio::io::{AsyncBufReadExt, BufReader};
    use tokio::process::{Child, Command};

    pub struct Running {
        pub ws_url: String,
        child: Child,
        dir: std::path::PathBuf,
    }

    impl Drop for Running {
        fn drop(&mut self) {
            let _ = self.child.start_kill();
            // The profile stays locked until the browser's processes end.
            for _ in 0..50 {
                if std::fs::remove_dir_all(&self.dir).is_ok() || !self.dir.exists() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
        }
    }

    pub async fn start(executable: &std::ffi::OsStr) -> Running {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("lc-bb-test-{}-{n}", std::process::id()));
        let mut child = Command::new(executable)
            .args(["--headless", "--no-sandbox", "--remote-debugging-port=0", "about:blank"])
            .arg(format!("--user-data-dir={}", dir.display()))
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
        let ws_url = loop {
            let line = lines.next_line().await.unwrap().unwrap();
            if let Some(at) = line.find("ws://") {
                break line[at..].trim().to_owned();
            }
        };
        tokio::spawn(async move { while let Ok(Some(_)) = lines.next_line().await {} });
        Running { ws_url, child, dir }
    }
}

/// The address of a local port nothing listens on.
#[cfg(any(feature = "playwright", feature = "chromium"))]
fn closed_url() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    format!("http://127.0.0.1:{port}/")
}

/// Whether the tests that drive Chromium run.
#[cfg(any(feature = "playwright", feature = "chromium"))]
fn browser_tests() -> bool {
    let on = std::env::var("LANGCHAIN_TEST_BROWSER").is_ok_and(|v| v == "1");
    if !on {
        eprintln!("skipped: LANGCHAIN_TEST_BROWSER is not 1");
    }
    on
}

#[cfg(any(feature = "playwright", feature = "chromium"))]
async fn html_server(pages: &[(&str, &str)]) -> MockServer {
    let server = MockServer::start().await;
    for (route, html) in pages {
        Mock::given(method("GET"))
            .and(path(*route))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw(html.as_bytes().to_vec(), "text/html; charset=utf-8"),
            )
            .mount(&server)
            .await;
    }
    server
}

#[cfg(feature = "playwright")]
mod playwright {
    use std::sync::Arc;

    use super::*;
    use async_trait::async_trait;
    use langchain_community::document_loaders::{
        Browser, Page, PageResponse, PlaywrightEvaluator, PlaywrightUrlLoader,
    };
    use langchain_core::{BaseLoader, Result};

    const REMOVE: &str = "<!DOCTYPE html><html><head><title>T</title></head><body>\
        <p class=\"ad\">Ad one</p><p class=\"ad\">Ad two</p><p class=\"ad\">Ad three</p>\
        <p class=\"ad\" style=\"display:none\">Hidden ad</p>\
        <h1>Heading</h1><p>Body text here.</p>\
        <div id=\"late\"></div>\
        <script>document.getElementById('late').textContent = 'Rendered by script.'</script>\
        </body></html>";

    #[tokio::test]
    async fn pages_are_rendered_and_parsed() {
        if !browser_tests() {
            return;
        }
        let server = html_server(&[("/remove", REMOVE)]).await;
        let url = format!("{}/remove", server.uri());
        let loader =
            PlaywrightUrlLoader::new([url.clone()]).with_remove_selectors([".ad"]).unwrap();
        let docs = loader.load().await.unwrap();
        assert_eq!(docs.len(), 1);
        // `locator.all()` then `nth(i)`: "Ad two" moves to index 0 after
        // "Ad one" is removed, and is skipped; the hidden one stays.
        assert_eq!(
            docs[0].page_content,
            "Ad two\n\nHidden ad\n\nHeading\n\nBody text here.\n\nRendered by script."
        );
        assert_eq!(docs[0].metadata, json!({"source": url}).as_object().unwrap().clone());
    }

    #[tokio::test]
    async fn failures_are_skipped_or_returned() {
        if !browser_tests() {
            return;
        }
        let server = html_server(&[("/ok", "<html><body><p>Fine.</p></body></html>")]).await;
        let ok = format!("{}/ok", server.uri());
        let refused = super::closed_url();
        let loader = PlaywrightUrlLoader::new([refused.clone(), ok.clone()]);
        let docs = loader.load().await.unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].page_content, "Fine.");
        let error = loader.with_continue_on_failure(false).load().await.unwrap_err().to_string();
        assert!(
            error.contains(&format!(
                "Page.goto: net::ERR_CONNECTION_REFUSED at {refused}\nCall log:\n  - navigating to \"{refused}\", waiting until \"load\"\n"
            )),
            "{error}"
        );
    }

    #[tokio::test]
    async fn wait_until_values() {
        if !browser_tests() {
            return;
        }
        let server = html_server(&[("/ok", "<html><body><p>Fine.</p></body></html>")]).await;
        let ok = format!("{}/ok", server.uri());
        for state in ["load", "domcontentloaded", "networkidle", "commit", "networkidle0"] {
            let loader = PlaywrightUrlLoader::new([ok.clone()]).with_wait_until(Some(state));
            let docs = loader.load().await.unwrap();
            assert_eq!(docs.len(), 1, "{state}");
        }
        let loader = PlaywrightUrlLoader::new([ok.clone()])
            .with_wait_until(Some("idle"))
            .with_continue_on_failure(false);
        let error = loader.load().await.unwrap_err().to_string();
        assert!(
            error.ends_with(
                ": wait_until: expected one of (load|domcontentloaded|networkidle|commit)"
            ) && !error.contains("Page.goto"),
            "{error}"
        );
        // `page.goto("about:blank")` gives no response.
        let error = PlaywrightUrlLoader::new(["about:blank"])
            .with_continue_on_failure(false)
            .load()
            .await
            .unwrap_err()
            .to_string();
        assert_eq!(error, "page.goto() returned None for url about:blank");
    }

    #[tokio::test]
    async fn a_session_file_restores_cookies_and_local_storage() {
        if !browser_tests() {
            return;
        }
        let page = "<html><body><p id=\"c\"></p><p id=\"l\"></p><script>\
            document.getElementById('c').textContent = 'cookie=' + document.cookie;\
            document.getElementById('l').textContent = 'local=' + localStorage.getItem('k');\
            </script></body></html>";
        let server = html_server(&[("/s", page)]).await;
        let origin = server.uri();
        let host = origin.trim_start_matches("http://").split(':').next().unwrap().to_owned();
        let state = json!({
            "cookies": [{"name": "sid", "value": "42", "domain": host, "path": "/", "expires": -1,
                         "httpOnly": false, "secure": false, "sameSite": "Lax"}],
            "origins": [{"origin": origin, "localStorage": [{"name": "k", "value": "v"}]}],
        });
        let file = std::env::temp_dir().join(format!("lc-state-{}.json", std::process::id()));
        std::fs::write(&file, state.to_string()).unwrap();
        let loader = PlaywrightUrlLoader::new([format!("{origin}/s")]).with_browser_session(&file);
        let docs = loader.load().await.unwrap();
        let _ = std::fs::remove_file(&file);
        assert_eq!(docs[0].page_content, "cookie=sid=42\n\nlocal=v");
        // A missing file is ignored.
        let loader = PlaywrightUrlLoader::new([format!("{origin}/s")])
            .with_browser_session(std::env::temp_dir().join("lc-no-such-state.json"));
        let docs = loader.load().await.unwrap();
        assert_eq!(docs[0].page_content, "cookie=\n\nlocal=null");
    }

    struct Status;

    #[async_trait]
    impl PlaywrightEvaluator for Status {
        async fn evaluate(
            &self,
            page: &Page,
            browser: &Browser,
            response: &PageResponse,
        ) -> Result<String> {
            let width = page.evaluate("() => window.innerWidth").await?;
            let version = browser.version().await?;
            Ok(format!(
                "{} {} {} {} {}",
                response.status,
                response.headers["content-type"],
                page.title().await?,
                width,
                !version.is_empty()
            ))
        }
    }

    #[tokio::test]
    async fn a_custom_evaluator_gets_the_response() {
        if !browser_tests() {
            return;
        }
        let server =
            html_server(&[("/t", "<html><head><title>Tt</title></head><body>x</body></html>")])
                .await;
        let loader = PlaywrightUrlLoader::new([format!("{}/t", server.uri())])
            .with_evaluator(Arc::new(Status))
            .unwrap();
        let docs = loader.load().await.unwrap();
        assert_eq!(docs[0].page_content, "200 text/html; charset=utf-8 Tt 1280 true");
        assert!(loader.with_remove_selectors(["p"]).is_err());
    }
}

/// The same pages and calls as Python's Playwright, whose outputs are in
/// `data/playwright_reference.json`.
#[cfg(feature = "playwright")]
mod playwright_reference {
    use std::sync::Arc;

    use super::*;
    use async_trait::async_trait;
    use langchain_community::document_loaders::{
        Browser, Page, PageResponse, PlaywrightEvaluator, PlaywrightUrlLoader,
        UnstructuredHtmlEvaluator,
    };
    use langchain_core::{BaseLoader, Result};
    use serde_json::Value;

    const SELECTORS_PAGE: &str = "<!DOCTYPE html><html><head><title>S</title></head><body>\
        <div class='box'><p>Keep me</p><button>Buy now</button></div>\
        <p class='ad'>Sponsored one</p><p class='ad'>Sponsored two</p>\
        <section id='s'><span data-testid='promo'>Promo</span><span>Stay</span></section>\
        <nav role='navigation'><a href='#'>Nav link</a></nav>\
        <div id='host'></div>\
        <svg><text>Vector</text></svg>\
        <script>const r = document.getElementById('host').attachShadow({mode:'open'});\
        r.innerHTML = '<p class=\"ad\">Shadow ad</p><p>Shadow keep</p>';</script>\
        </body></html>";

    const IDB_PAGE: &str = "<html><body><p id='o'></p><script>\
        const req = indexedDB.open('db1', 3);\
        req.onsuccess = () => { const db = req.result; const tx = db.transaction('store', 'readonly');\
        const all = tx.objectStore('store').getAll(); all.onsuccess = () => {\
        document.getElementById('o').textContent = 'v' + db.version + ' ' + JSON.stringify(all.result); }; };\
        req.onupgradeneeded = () => { document.getElementById('o').textContent = 'upgrade'; };\
        </script></body></html>";

    fn reference() -> Value {
        serde_json::from_str(include_str!("data/playwright_reference.json")).unwrap()
    }

    /// Removes as `UnstructuredHtmlEvaluator` does, then gives
    /// `page.content()`.
    struct RemoveThenContent(String);

    #[async_trait]
    impl PlaywrightEvaluator for RemoveThenContent {
        async fn evaluate(
            &self,
            page: &Page,
            browser: &Browser,
            response: &PageResponse,
        ) -> Result<String> {
            UnstructuredHtmlEvaluator::new([self.0.clone()])
                .evaluate(page, browser, response)
                .await?;
            page.content().await
        }
    }

    /// `page.inner_text(selector)`.
    struct InnerText(&'static str);

    #[async_trait]
    impl PlaywrightEvaluator for InnerText {
        async fn evaluate(&self, page: &Page, _: &Browser, _: &PageResponse) -> Result<String> {
            page.inner_text(self.0).await
        }
    }

    /// The text of `#o` once the page's script has set it.
    struct Output;

    #[async_trait]
    impl PlaywrightEvaluator for Output {
        async fn evaluate(&self, page: &Page, _: &Browser, _: &PageResponse) -> Result<String> {
            let text = page
                .evaluate(
                    "() => new Promise(done => { const tick = () => { \
                     const t = document.getElementById('o').textContent; \
                     if (t) done(t); else setTimeout(tick, 20); }; tick(); })",
                )
                .await?;
            Ok(text.as_str().unwrap_or_default().to_owned())
        }
    }

    async fn run(url: &str, evaluator: Arc<dyn PlaywrightEvaluator>) -> Result<String> {
        let loader = PlaywrightUrlLoader::new([url])
            .with_continue_on_failure(false)
            .with_evaluator(evaluator)
            .unwrap();
        Ok(loader.load().await?.remove(0).page_content)
    }

    #[tokio::test]
    async fn selectors_remove_what_python_removes() {
        if !browser_tests() {
            return;
        }
        let server = html_server(&[("/sel", SELECTORS_PAGE)]).await;
        let url = format!("{}/sel", server.uri());
        let reference = reference();
        let removed = reference["remove"].as_object().unwrap();
        assert_eq!(removed.len(), 12);
        for (selector, html) in removed {
            let got = run(&url, Arc::new(RemoveThenContent(selector.clone()))).await.unwrap();
            assert_eq!(&got, html.as_str().unwrap(), "{selector}");
        }
    }

    #[tokio::test]
    async fn errors_read_as_python_s() {
        if !browser_tests() {
            return;
        }
        let server = html_server(&[("/sel", SELECTORS_PAGE)]).await;
        let url = format!("{}/sel", server.uri());
        let errors = &reference()["errors"];
        for selector in ["div[", "foo=bar", ">> p"] {
            let error = run(&url, Arc::new(RemoveThenContent(selector.into()))).await.unwrap_err();
            assert_eq!(
                error.to_string(),
                format!("transport error: {}", errors[format!("all {selector}")].as_str().unwrap()),
            );
        }
        // Matching nothing removes nothing.
        let html = run(&url, Arc::new(RemoveThenContent("nth=x".into()))).await.unwrap();
        assert!(html.contains("Sponsored one"));
        for selector in ["p", "body"] {
            let text = run(&url, Arc::new(InnerText(selector))).await.unwrap();
            assert_eq!(
                text,
                errors[format!("inner_text {selector}")].as_str().unwrap(),
                "{selector}"
            );
        }
        let error = run(&url, Arc::new(InnerText("svg"))).await.unwrap_err();
        assert_eq!(
            error.to_string(),
            format!("transport error: {}", errors["inner_text svg"].as_str().unwrap()),
        );
    }

    // The pages Python's Playwright gave `playwright_frames/reference.json`
    // for.
    const FRAMES_PAGE: &str = include_str!("data/playwright_frames/frames.html");
    const CHILD_PAGE: &str = include_str!("data/playwright_frames/child.html");

    const ENTER: &str = " >> internal:control=enter-frame >> ";

    /// Removes as `UnstructuredHtmlEvaluator` does, then gives
    /// `page.content()` and the text of each frame.
    struct RemoveInFrames(String);

    #[async_trait]
    impl PlaywrightEvaluator for RemoveInFrames {
        async fn evaluate(
            &self,
            page: &Page,
            browser: &Browser,
            response: &PageResponse,
        ) -> Result<String> {
            UnstructuredHtmlEvaluator::new([self.0.clone()])
                .evaluate(page, browser, response)
                .await?;
            let mut frames = Vec::new();
            for path in [
                format!("#same{ENTER}body"),
                format!("#cross{ENTER}body"),
                format!("#hidden{ENTER}body"),
                format!("#same{ENTER}#inner{ENTER}body"),
                format!("#cross{ENTER}#inner{ENTER}body"),
            ] {
                frames.push(page.inner_text(&path).await?);
            }
            Ok(json!({"ok": page.content().await?, "frames": frames}).to_string())
        }
    }

    /// `page.inner_text(selector)`, owned.
    struct InnerTextOf(String);

    #[async_trait]
    impl PlaywrightEvaluator for InnerTextOf {
        async fn evaluate(&self, page: &Page, _: &Browser, _: &PageResponse) -> Result<String> {
            page.inner_text(&self.0).await
        }
    }

    #[tokio::test]
    async fn selectors_enter_frames_as_python_s() {
        if !browser_tests() {
            return;
        }
        let server = html_server(&[("/frames", FRAMES_PAGE), ("/child", CHILD_PAGE)]).await;
        let port = server.address().port().to_string();
        let url = format!("{}/frames", server.uri());
        let reference: Value =
            serde_json::from_str(include_str!("data/playwright_frames/reference.json")).unwrap();
        let removed = reference["remove"].as_object().unwrap();
        assert_eq!(removed.len(), 23);
        for (selector, expected) in removed {
            let got = match run(&url, Arc::new(RemoveInFrames(selector.clone()))).await {
                Ok(json) => serde_json::from_str::<Value>(&json.replace(&port, "PORT")).unwrap(),
                Err(error) => json!({"error": error.to_string().replace(&port, "PORT")}),
            };
            let expected = match expected.get("error") {
                Some(error) => {
                    json!({"error": format!("transport error: {}", error.as_str().unwrap())})
                }
                None => expected.clone(),
            };
            assert_eq!(got, expected, "{selector}");
        }
        for (selector, expected) in reference["inner_text"].as_object().unwrap() {
            let got = run(&url, Arc::new(InnerTextOf(selector.clone()))).await;
            match expected.get("error") {
                Some(error) => assert_eq!(
                    got.unwrap_err().to_string(),
                    format!("transport error: {}", error.as_str().unwrap()),
                    "{selector}"
                ),
                None => assert_eq!(got.unwrap(), expected["ok"].as_str().unwrap(), "{selector}"),
            }
        }
    }

    #[tokio::test]
    async fn indexed_db_is_restored() {
        if !browser_tests() {
            return;
        }
        let server = html_server(&[("/idb", IDB_PAGE)]).await;
        let reference = reference();
        let dir = std::env::temp_dir().join(format!("lc-pw-idb-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let state = dir.join("state.json");
        std::fs::write(
            &state,
            json!({
                "cookies": [],
                "origins": [{
                    "origin": server.uri(), "localStorage": [],
                    "indexedDB": reference["indexed_db"],
                }],
            })
            .to_string(),
        )
        .unwrap();
        let loader = PlaywrightUrlLoader::new([format!("{}/idb", server.uri())])
            .with_continue_on_failure(false)
            .with_browser_session(&state)
            .with_evaluator(Arc::new(Output))
            .unwrap();
        let text = loader.load().await.unwrap().remove(0).page_content;
        assert_eq!(text, reference["idb_read"].as_str().unwrap());

        std::fs::write(
            &state,
            json!({"cookies": [], "origins": [{"origin": "not a url", "localStorage": []}]})
                .to_string(),
        )
        .unwrap();
        let error = PlaywrightUrlLoader::new([format!("{}/idb", server.uri())])
            .with_browser_session(&state)
            .load()
            .await
            .unwrap_err();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            error.to_string(),
            format!("transport error: {}", reference["bad_origin"].as_str().unwrap())
        );
    }
}

#[cfg(feature = "chromium")]
mod chromium_loader {
    use super::*;
    use langchain_community::document_loaders::AsyncChromiumLoader;
    use langchain_core::BaseLoader;

    #[tokio::test]
    async fn the_rendered_html_and_errors() {
        if !browser_tests() {
            return;
        }
        let server = html_server(&[(
            "/r",
            "<!DOCTYPE html><html><body><div id=\"x\"></div><script>document.getElementById('x').textContent = navigator.userAgent</script></body></html>",
        )])
        .await;
        let ok = format!("{}/r", server.uri());
        let refused = &super::closed_url();
        let loader =
            AsyncChromiumLoader::new([ok.clone(), refused.clone()]).with_user_agent("my-agent/1.0");
        let docs = loader.load().await.unwrap();
        assert_eq!(
            docs[0].page_content,
            "<!DOCTYPE html><html><head></head><body><div id=\"x\">my-agent/1.0</div><script>document.getElementById('x').textContent = navigator.userAgent</script></body></html>"
        );
        assert_eq!(docs[0].metadata, json!({"source": ok}).as_object().unwrap().clone());
        assert_eq!(
            docs[1].page_content,
            format!(
                "Error: Page.goto: net::ERR_CONNECTION_REFUSED at {refused}\nCall log:\n  - navigating to \"{refused}\", waiting until \"load\"\n"
            )
        );
        let requests = server.received_requests().await.unwrap();
        assert!(requests.iter().all(|r| r.headers["user-agent"] == "my-agent/1.0"));
    }
}

#[cfg(feature = "selenium")]
mod selenium {
    use super::*;
    use langchain_community::document_loaders::{SeleniumBrowser, SeleniumUrlLoader};
    use langchain_core::BaseLoader;

    /// The chromedriver the real-browser tests use, from
    /// `LANGCHAIN_TEST_CHROMEDRIVER`.
    fn chromedriver() -> Option<std::path::PathBuf> {
        std::env::var_os("LANGCHAIN_TEST_CHROMEDRIVER").map(Into::into)
    }

    async fn pages() -> MockServer {
        let server = MockServer::start().await;
        for (route, html) in [
            (
                "/full",
                "<html lang=\"en\"><head><title>Sel T</title><meta name=\"description\" content=\"A page.\"></head>\
                 <body><h1>Head</h1><p>Para one.</p><div id=\"x\"></div>\
                 <script>document.getElementById('x').textContent = 'By script.'</script></body></html>",
            ),
            ("/bare", "<html><body><p>Only text.</p></body></html>"),
            (
                "/empty-meta",
                "<html lang=\"\"><head><meta name=\"description\"></head><body><p>E.</p></body></html>",
            ),
        ] {
            Mock::given(method("GET"))
                .and(path(route))
                .respond_with(
                    ResponseTemplate::new(200).set_body_raw(html, "text/html; charset=utf-8"),
                )
                .mount(&server)
                .await;
        }
        server
    }

    #[test]
    fn browsers() {
        assert_eq!(SeleniumBrowser::parse("Chrome").unwrap(), SeleniumBrowser::Chrome);
        assert_eq!(SeleniumBrowser::parse("FIREFOX").unwrap(), SeleniumBrowser::Firefox);
        assert_eq!(
            SeleniumBrowser::parse("opera").unwrap_err().to_string(),
            "Invalid browser specified. Use 'chrome' or 'firefox'."
        );
    }

    #[tokio::test]
    async fn a_missing_driver_is_not_found() {
        let missing = std::env::temp_dir().join("lc-no-such-driver.exe");
        let error = SeleniumUrlLoader::new(["https://example.com"])
            .with_executable_path(&missing)
            .load()
            .await
            .unwrap_err()
            .to_string();
        assert_eq!(
            error,
            "transport error: Message: Unable to obtain driver for chrome; For documentation on this error, \
             please visit: https://www.selenium.dev/documentation/webdriver/troubleshooting/errors/driver_location\n"
        );
    }

    #[tokio::test]
    async fn pages_metadata_and_failures() {
        let Some(driver) = chromedriver() else { return };
        let server = pages().await;
        let full = format!("{}/full", server.uri());
        let bare = format!("{}/bare", server.uri());
        let empty = format!("{}/empty-meta", server.uri());
        let docs =
            SeleniumUrlLoader::new([full.clone(), "not a url".into(), bare.clone(), empty.clone()])
                .with_executable_path(&driver)
                .load()
                .await
                .unwrap();
        assert_eq!(docs.len(), 3);
        assert_eq!(docs[0].page_content, "Head\n\nPara one.\n\nBy script.");
        assert_eq!(
            docs[0].metadata,
            json!({"source": full, "title": "Sel T", "description": "A page.", "language": "en"})
                .as_object()
                .unwrap()
                .clone()
        );
        assert_eq!(docs[1].page_content, "Only text.");
        assert_eq!(
            docs[1].metadata,
            json!({
                "source": bare, "title": "No title found.",
                "description": "No description found.", "language": "No language found.",
            })
            .as_object()
            .unwrap()
            .clone()
        );
        assert_eq!(docs[2].metadata["description"], "No description found.");
        assert_eq!(docs[2].metadata["language"], "No language found.");

        let error = SeleniumUrlLoader::new(["not a url"])
            .with_executable_path(&driver)
            .with_continue_on_failure(false)
            .load()
            .await
            .unwrap_err()
            .to_string();
        assert!(
            error.starts_with(
                "transport error: Message: invalid argument\n  (Session info: chrome="
            ),
            "{error}"
        );
        assert!(error.contains(")\nStacktrace:\n"), "{error}");

        let error = SeleniumUrlLoader::new([full])
            .with_executable_path(&driver)
            .with_arguments(["--window-size=800,600", ""])
            .load()
            .await
            .unwrap_err()
            .to_string();
        assert!(error.ends_with("argument can not be null"), "{error}");
    }

    fn geckodriver() -> Option<std::path::PathBuf> {
        std::env::var_os("LANGCHAIN_TEST_GECKODRIVER").map(Into::into)
    }

    /// Firefox through a real `geckodriver` (`LANGCHAIN_TEST_GECKODRIVER`),
    /// which finds the installed Firefox itself.
    #[tokio::test]
    async fn firefox_pages_metadata_and_failures() {
        let Some(driver) = geckodriver() else { return };
        let server = pages().await;
        let full = format!("{}/full", server.uri());
        let bare = format!("{}/bare", server.uri());
        let empty = format!("{}/empty-meta", server.uri());
        let firefox = || {
            SeleniumUrlLoader::new([full.clone(), "not a url".into(), bare.clone(), empty.clone()])
                .with_browser(SeleniumBrowser::Firefox)
                .with_executable_path(&driver)
        };
        let docs = firefox().load().await.unwrap();
        assert_eq!(docs.len(), 3);
        assert_eq!(docs[0].page_content, "Head\n\nPara one.\n\nBy script.");
        assert_eq!(
            docs[0].metadata,
            json!({"source": full, "title": "Sel T", "description": "A page.", "language": "en"})
                .as_object()
                .unwrap()
                .clone()
        );
        assert_eq!(docs[1].page_content, "Only text.");
        assert_eq!(
            docs[1].metadata,
            json!({
                "source": bare, "title": "No title found.",
                "description": "No description found.", "language": "No language found.",
            })
            .as_object()
            .unwrap()
            .clone()
        );
        assert_eq!(docs[2].metadata["description"], "No description found.");
        assert_eq!(docs[2].metadata["language"], "No language found.");

        // geckodriver's own words; Selenium adds the stack trace it sends.
        let error = firefox().with_continue_on_failure(false).load().await.unwrap_err().to_string();
        assert!(
            error.starts_with(
                "transport error: Message: Expected \"url\" to be a valid URL, got not a url\n\
                 Stacktrace:\nRemoteError@chrome://remote/content/shared/RemoteError.sys.mjs:"
            ),
            "{error}"
        );

        // A Firefox that is not there: geckodriver's `invalid argument`,
        // which has no stack trace.
        let error = firefox()
            .with_binary_location("C:/nowhere/firefox.exe")
            .load()
            .await
            .unwrap_err()
            .to_string();
        assert_eq!(error, "transport error: Message: binary is not a Firefox executable\n");
    }

    /// The loader run with `SE_MANAGER_PATH` naming a stand-in for Selenium
    /// Manager, in a process of its own (the variable is the process's).
    #[test]
    fn selenium_manager_finds_the_driver() {
        let dir = std::env::temp_dir().join(format!("lc-se-manager-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let args_file = dir.join("args.txt");
        let (driver, browser) = match chromedriver() {
            Some(driver) => (
                driver.display().to_string(),
                std::env::var("LANGCHAIN_TEST_CHROME").unwrap_or_default(),
            ),
            None => (dir.join("none.exe").display().to_string(), String::new()),
        };
        let result = json!({
            "logs": [{"level": "INFO", "timestamp": 1, "message": "found"}],
            "result": {"code": 0, "message": driver, "driver_path": driver, "browser_path": browser},
        });
        let manager = if cfg!(windows) {
            let path = dir.join("selenium-manager.cmd");
            std::fs::write(
                &path,
                format!(
                    "@echo off\r\necho %* > \"{}\"\r\necho {}\r\n",
                    args_file.display(),
                    result
                ),
            )
            .unwrap();
            path
        } else {
            let path = dir.join("selenium-manager");
            std::fs::write(
                &path,
                format!("#!/bin/sh\necho \"$@\" > '{}'\necho '{}'\n", args_file.display(), result),
            )
            .unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
            }
            path
        };
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "selenium::with_selenium_manager", "--ignored", "--nocapture"])
            .env("SE_MANAGER_PATH", &manager)
            .env("LANGCHAIN_TEST_SE_EXPECT_DRIVER", if browser.is_empty() { "0" } else { "1" })
            .env_remove("SE_CHROMEDRIVER")
            .status()
            .unwrap();
        let args = std::fs::read_to_string(&args_file).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(status.success());
        // `echo` of cmd.exe keeps the quotes of an argument with spaces.
        assert_eq!(
            args.trim().replace('"', ""),
            "--browser chrome --browser-path C:/no/such/chrome.exe --language-binding python --output json"
                .replace(
                    "C:/no/such/chrome.exe",
                    if browser.is_empty() { "C:/no/such/chrome.exe" } else { &browser }
                )
        );
    }

    #[tokio::test]
    #[ignore = "run by selenium_manager_finds_the_driver"]
    async fn with_selenium_manager() {
        let expect_driver = std::env::var("LANGCHAIN_TEST_SE_EXPECT_DRIVER").unwrap() == "1";
        let server = pages().await;
        let url = format!("{}/bare", server.uri());
        let binary = std::env::var("LANGCHAIN_TEST_CHROME")
            .ok()
            .filter(|_| expect_driver)
            .unwrap_or_else(|| "C:/no/such/chrome.exe".into());
        let loaded = SeleniumUrlLoader::new([url]).with_binary_location(binary).load().await;
        if expect_driver {
            assert_eq!(loaded.unwrap()[0].page_content, "Only text.");
        } else {
            assert_eq!(
                loaded.unwrap_err().to_string(),
                "transport error: Message: Unable to obtain driver for chrome; For documentation on this \
                 error, please visit: https://www.selenium.dev/documentation/webdriver/troubleshooting/errors/driver_location\n"
            );
        }
    }
}
