//! Shared code of the document loaders: parsing fetched files, streams that
//! end after an error, pagination and URL encoding.

// Each helper is compiled only for the loaders that use it.
#![cfg_attr(not(feature = "all"), allow(dead_code, unused_imports))]

use std::fmt::Write as _;
use std::future::{Future, ready};
use std::sync::Arc;
use std::time::Duration;

use futures::stream::{self, BoxStream, Stream, StreamExt, TryStreamExt};
use langchain_core::{Document, Error, Result};
use langchain_document_loaders::{Input, Limits, loader_for_extension};

/// Documents a loader returns unless set otherwise.
pub(crate) const DEFAULT_MAX_DOCUMENTS: usize = 10_000;
/// Requests a loader runs at once unless set otherwise.
pub(crate) const DEFAULT_CONCURRENCY: usize = 4;
/// Largest number of requests a loader may run at once.
pub(crate) const MAX_CONCURRENCY: usize = 64;

/// How the bytes of a fetched file become documents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParseMode {
    /// The loader for the file's extension; other files are read as UTF-8
    /// text when they decode, and skipped otherwise. For object stores.
    ByExtension,
    /// Text files as they are (source code, for example); other files with
    /// the loader for their extension, or skipped. For Git repositories.
    TextFirst,
}

/// The extension of the last path segment of `name`, without the dot.
pub(crate) fn extension(name: &str) -> Option<&str> {
    let file = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let (stem, extension) = file.rsplit_once('.')?;
    (!stem.is_empty() && !extension.is_empty()).then_some(extension)
}

/// `data` as text, when it is UTF-8 without NUL bytes (which mark binary
/// files).
fn as_text(data: &[u8]) -> Option<&str> {
    let data = data.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(data);
    if data.contains(&0) {
        return None;
    }
    std::str::from_utf8(data).ok()
}

/// Parses a file called `name` whose `source` metadata is `source`, on
/// Tokio's blocking pool. Files without a parser that are not text yield no
/// documents.
pub(crate) async fn parse_file(
    source: String,
    name: String,
    data: Vec<u8>,
    limits: Limits,
    mode: ParseMode,
) -> Result<Vec<Document>> {
    tokio::task::spawn_blocking(move || parse_file_now(source, &name, data, limits, mode))
        .await
        .map_err(|error| Error::InvalidInput(format!("the parser task failed: {error}")))?
}

fn parse_file_now(
    source: String,
    name: &str,
    data: Vec<u8>,
    limits: Limits,
    mode: ParseMode,
) -> Result<Vec<Document>> {
    if data.len() as u64 > limits.max_bytes {
        return Err(Error::LimitExceeded(format!(
            "{source} is larger than {} bytes",
            limits.max_bytes
        )));
    }
    let has_parser = extension(name)
        .is_some_and(|ext| loader_for_extension(ext, Input::bytes(Vec::new()), limits).is_some());
    let text_document =
        |text: &str, source: String| vec![Document::new(text).with_metadata("source", source)];
    if mode == ParseMode::TextFirst
        && let Some(text) = as_text(&data)
    {
        return Ok(text_document(text, source));
    }
    if has_parser && let Some(ext) = extension(name) {
        let input = Input::Bytes { data, name: source };
        return match loader_for_extension(ext, input, limits) {
            Some(loader) => loader.load().map_err(Into::into),
            None => Ok(Vec::new()),
        };
    }
    match (mode, as_text(&data)) {
        (ParseMode::ByExtension, Some(text)) => Ok(text_document(text, source)),
        _ => Ok(Vec::new()),
    }
}

/// Ends `stream` after its first error, as
/// [`BaseLoader::lazy_load`](langchain_core::BaseLoader::lazy_load)
/// promises, and after `max` documents.
pub(crate) fn finish<'a, S>(stream: S, max: usize) -> BoxStream<'a, Result<Document>>
where
    S: Stream<Item = Result<Document>> + Send + 'a,
{
    stream
        .scan(false, |failed, item| {
            if *failed {
                return ready(None);
            }
            *failed = item.is_err();
            ready(Some(item))
        })
        .take(max)
        .boxed()
}

/// Turns a stream of per-item results that each hold several documents into
/// a stream of documents.
pub(crate) fn flatten_documents<'a, S>(
    stream: S,
) -> impl Stream<Item = Result<Document>> + Send + 'a
where
    S: Stream<Item = Result<Vec<Document>>> + Send + 'a,
{
    stream.map_ok(|documents| stream::iter(documents.into_iter().map(Ok))).try_flatten()
}

/// The items of a paginated listing, one page at a time: `fetch` gets the
/// token of the page (`None` for the first) and returns its items and the
/// token of the next page. A listing that repeats a token is an error.
pub(crate) fn paginate<'a, T, F, Fut>(fetch: F) -> BoxStream<'a, Result<T>>
where
    T: Send + 'a,
    F: Fn(Option<String>) -> Fut + Send + Sync + 'a,
    Fut: Future<Output = Result<(Vec<T>, Option<String>)>> + Send + 'a,
{
    let fetch = Arc::new(fetch);
    stream::unfold(Some(None::<String>), move |state| {
        let fetch = Arc::clone(&fetch);
        async move {
            let token = state?;
            match fetch(token.clone()).await {
                Ok((items, next)) => {
                    let next = match next.filter(|next| !next.is_empty()) {
                        Some(next) if token.as_ref() == Some(&next) => {
                            let error = Error::Parse("the listing repeated its page token".into());
                            return Some((Err(error), None));
                        }
                        Some(next) => Some(Some(next)),
                        None => None,
                    };
                    Some((Ok(items), next))
                }
                Err(error) => Some((Err(error), None)),
            }
        }
    })
    .map_ok(|items: Vec<T>| stream::iter(items.into_iter().map(Ok)))
    .try_flatten()
    .boxed()
}

/// Percent-encodes everything but ASCII letters, digits and `-._~`, and `/`
/// when `keep_slash` is set.
pub(crate) fn percent_encode(text: &str, keep_slash: bool) -> String {
    let mut encoded = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric()
            || matches!(byte, b'-' | b'.' | b'_' | b'~')
            || (keep_slash && byte == b'/')
        {
            encoded.push(char::from(byte));
        } else {
            let _ = write!(encoded, "%{byte:02X}");
        }
    }
    encoded
}

/// A query string, `a=1&b=2`, with names and values percent-encoded.
pub(crate) fn query_string(pairs: &[(&str, &str)]) -> String {
    pairs
        .iter()
        .map(|(name, value)| {
            format!("{}={}", percent_encode(name, false), percent_encode(value, false))
        })
        .collect::<Vec<_>>()
        .join("&")
}

/// An object key or blob name as a URL path, `/` kept. Empty names and `.`
/// or `..` segments (which URL parsers resolve, even encoded) are refused,
/// so a name cannot reach another object.
pub(crate) fn object_path(what: &str, name: &str) -> Result<String> {
    if name.is_empty() || name.len() > 4096 || name.split('/').any(|s| s == "." || s == "..") {
        return Err(Error::InvalidInput(format!("the {what} {name:?} is not supported")));
    }
    Ok(percent_encode(name, true))
}

/// A value as one URL path segment. Empty values and `.` / `..` are refused.
pub(crate) fn path_segment(what: &str, value: &str) -> Result<String> {
    if value.is_empty() || value == "." || value == ".." || value.len() > 4096 {
        return Err(Error::InvalidInput(format!("the {what} is not valid")));
    }
    Ok(percent_encode(value, false))
}

/// Requests at once, between 1 and [`MAX_CONCURRENCY`].
pub(crate) fn concurrency(requested: usize) -> usize {
    requested.clamp(1, MAX_CONCURRENCY)
}

/// How a loader waits for a job of a service (a crawl, a transcript): the
/// first wait, the longest wait (waits grow by half after each check), a
/// deadline for the whole wait and a number of checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Polling {
    pub(crate) interval: Duration,
    pub(crate) max_interval: Duration,
    pub(crate) timeout: Duration,
    pub(crate) max_polls: usize,
}

impl Polling {
    /// Waits starting at `interval`, up to `timeout` in all.
    pub(crate) const fn new(interval: Duration, timeout: Duration) -> Self {
        Self { interval, max_interval: Duration::from_secs(30), timeout, max_polls: 1_000 }
    }
}

/// Calls `check` until it returns a value, sleeping between calls as
/// `polling` says. Ends with [`Error::Timeout`] at the deadline and with
/// [`Error::LimitExceeded`] after `max_polls` checks; errors of `check` end
/// it at once.
pub(crate) async fn poll<T, F, Fut>(polling: Polling, what: &str, mut check: F) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<Option<T>>>,
{
    let start = tokio::time::Instant::now();
    let deadline = start + polling.timeout;
    let mut interval = polling.interval.max(Duration::from_millis(1));
    for _ in 0..polling.max_polls.max(1) {
        if let Some(value) = check().await? {
            return Ok(value);
        }
        let now = tokio::time::Instant::now();
        if now >= deadline {
            return Err(Error::Timeout(polling.timeout));
        }
        tokio::time::sleep(interval.min(deadline - now)).await;
        interval = (interval + interval / 2).min(polling.max_interval.max(interval));
    }
    Err(Error::LimitExceeded(format!("{what} did not finish after {} checks", polling.max_polls)))
}

/// The visible text of an HTML fragment, parsed on Tokio's blocking pool
/// with the HTML loader of `langchain-document-loaders` (scripts dropped,
/// block elements as line breaks, nesting bounded by `limits`).
pub(crate) async fn html_to_text(html: String, limits: Limits) -> Result<String> {
    if html.trim().is_empty() {
        return Ok(String::new());
    }
    tokio::task::spawn_blocking(move || -> Result<String> {
        use langchain_document_loaders::{DocumentLoader as _, HtmlLoader};
        let documents = HtmlLoader::from_bytes(html).with_limits(limits).load()?;
        Ok(documents.into_iter().map(|d| d.page_content).collect::<Vec<_>>().join("\n"))
    })
    .await
    .map_err(|error| Error::InvalidInput(format!("the parser task failed: {error}")))?
}

/// Reads a local file of at most `max` bytes on Tokio's blocking pool;
/// `what` names it in errors.
pub(crate) async fn read_file(
    path: std::path::PathBuf,
    max: u64,
    what: &'static str,
) -> Result<Vec<u8>> {
    tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
        use std::io::Read as _;
        let file = std::fs::File::open(&path)
            .map_err(|e| Error::InvalidInput(format!("cannot open {}: {e}", path.display())))?;
        let mut data = Vec::new();
        file.take(max.saturating_add(1))
            .read_to_end(&mut data)
            .map_err(|e| Error::InvalidInput(format!("cannot read {}: {e}", path.display())))?;
        if data.len() as u64 > max {
            return Err(Error::LimitExceeded(format!("the {what} is larger than {max} bytes")));
        }
        Ok(data)
    })
    .await
    .map_err(|error| Error::InvalidInput(format!("the reading task failed: {error}")))?
}

/// Whether `id` is made only of ASCII letters, digits, `-` and `_` and has
/// a length in `lengths`; for identifiers that go into URL paths.
pub(crate) fn is_simple_id(id: &str, lengths: std::ops::RangeInclusive<usize>) -> bool {
    lengths.contains(&id.len())
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn encodes_names() {
        assert_eq!(percent_encode("a b/é", true), "a%20b/%C3%A9");
        assert_eq!(percent_encode("a b/é", false), "a%20b%2F%C3%A9");
        assert_eq!(query_string(&[("prefix", "a/b c"), ("n", "1")]), "prefix=a%2Fb%20c&n=1");
        assert_eq!(object_path("key", "dir/file name.txt").unwrap(), "dir/file%20name.txt");
        for bad in ["", "..", "a/../b", "./a", "a/."] {
            assert!(object_path("key", bad).is_err(), "{bad}");
        }
        assert!(path_segment("name", "..").is_err());
        assert_eq!(path_segment("name", "a/b").unwrap(), "a%2Fb");
        assert_eq!(extension("dir.d/file.PDF"), Some("PDF"));
        assert_eq!(extension("dir.d/.gitignore"), None);
        assert_eq!(extension("Makefile"), None);
    }

    #[test]
    fn parses_by_extension_or_as_text() {
        let limits = Limits::default();
        let parse = |name: &str, data: &[u8], mode| {
            parse_file_now(format!("src/{name}"), name, data.to_vec(), limits, mode).unwrap()
        };
        let csv = parse("a.csv", b"x,y\n1,2\n3,4\n", ParseMode::ByExtension);
        assert_eq!(csv.len(), 2);
        assert_eq!(csv[0].metadata["source"], "src/a.csv");
        // Text first keeps the file as it is.
        let raw = parse("a.csv", b"x,y\n1,2\n", ParseMode::TextFirst);
        assert_eq!(raw[0].page_content, "x,y\n1,2\n");
        let unknown = parse("main.rs", b"fn main() {}", ParseMode::ByExtension);
        assert_eq!(unknown[0].page_content, "fn main() {}");
        assert!(parse("logo.png", b"\x89PNG\0\0", ParseMode::TextFirst).is_empty());
        assert!(parse("blob", b"\xff\xfe\0", ParseMode::ByExtension).is_empty());
        let tight = Limits::default().with_max_bytes(2);
        let error =
            parse_file_now("s".into(), "a.txt", b"abc".to_vec(), tight, ParseMode::TextFirst);
        assert!(matches!(error, Err(Error::LimitExceeded(_))));
    }

    #[tokio::test(start_paused = true)]
    async fn polls_until_done_or_the_deadline_or_the_limit() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let polling = Polling::new(Duration::from_secs(1), Duration::from_secs(60));
        let calls = AtomicUsize::new(0);
        let start = tokio::time::Instant::now();
        let done = poll(polling, "job", || async {
            let n = calls.fetch_add(1, Ordering::SeqCst);
            Ok((n == 3).then_some(n))
        })
        .await
        .unwrap();
        assert_eq!(done, 3);
        // Waits of 1, 1.5 and 2.25 seconds.
        assert_eq!(start.elapsed(), Duration::from_millis(4750));

        let start = tokio::time::Instant::now();
        let never = poll(polling, "job", || async { Ok(None::<()>) }).await;
        assert!(matches!(never, Err(Error::Timeout(_))), "{never:?}");
        assert!(start.elapsed() <= Duration::from_secs(60));

        let few = Polling { max_polls: 2, ..polling };
        let limited = poll(few, "job", || async { Ok(None::<()>) }).await;
        assert!(matches!(limited, Err(Error::LimitExceeded(_))), "{limited:?}");

        let failing =
            poll(polling, "job", || async { Err::<Option<()>, _>(Error::Parse("x".into())) });
        assert!(matches!(failing.await, Err(Error::Parse(_))));
    }

    #[tokio::test]
    async fn html_fragments_become_text() {
        let text =
            html_to_text("<p>One</p><script>x()</script><p>Two</p>".into(), Limits::default())
                .await
                .unwrap();
        assert!(text.contains("One") && text.contains("Two") && !text.contains("x()"), "{text}");
        assert!(is_simple_id("abc-_1", 1..=10));
        assert!(!is_simple_id("../x", 1..=10));
    }

    #[tokio::test]
    async fn streams_end_after_errors_and_pages_chain() {
        let items = vec![
            Ok(Document::new("a")),
            Err(Error::InvalidInput("x".into())),
            Ok(Document::new("b")),
        ];
        let out: Vec<_> = finish(stream::iter(items), 10).collect().await;
        assert_eq!(out.len(), 2);
        assert!(out[1].is_err());
        let pages = paginate(|token: Option<String>| async move {
            Ok(match token.as_deref() {
                None => (vec![1, 2], Some("p2".to_owned())),
                Some("p2") => (vec![3], None),
                Some(_) => (vec![], None),
            })
        });
        let all: Vec<i32> = pages.try_collect().await.unwrap();
        assert_eq!(all, [1, 2, 3]);
        let looping = paginate(|_| async { Ok((vec![1], Some("same".to_owned()))) });
        let result: Result<Vec<i32>> = looping.try_collect().await;
        assert!(result.is_err());
    }
}
