//! Behaviour of the public loaders.

#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use langchain_document_loaders::{
    CsvLoader, DirectoryLoader, DocumentLoader, Error, HtmlLoader, JsonLoader, Limits,
    MarkdownLoader, TextLoader, UnknownExtension, load_async,
};
use serde_json::json;

/// A temporary directory removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let nanos =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!(
            "lc-doc-loaders-{}-{}-{nanos}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn write(&self, relative: &str, contents: impl AsRef<[u8]>) -> PathBuf {
        let path = self.0.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, contents).unwrap();
        path
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn source_of(path: &Path) -> serde_json::Value {
    json!(path.to_string_lossy())
}

#[test]
fn text_from_file_and_bytes() {
    let dir = TempDir::new();
    let path = dir.write("a.txt", "hello\nworld");
    let docs = TextLoader::new(&path).load().unwrap();
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0].page_content, "hello\nworld");
    assert_eq!(docs[0].metadata["source"], source_of(&path));

    let docs = TextLoader::from_bytes("hi").with_source_name("mem").load().unwrap();
    assert_eq!(docs[0].page_content, "hi");
    assert_eq!(docs[0].metadata["source"], "mem");
    let docs = TextLoader::from_bytes("hi").load().unwrap();
    assert_eq!(docs[0].metadata["source"], "<bytes>");
}

#[test]
fn text_invalid_utf8() {
    let bytes = b"ok \xff\xfe bad".to_vec();
    let error = TextLoader::from_bytes(bytes.clone()).load().unwrap_err();
    assert!(matches!(error, Error::InvalidUtf8 { offset: 3, .. }), "{error}");
    let docs = TextLoader::from_bytes(bytes).lossy().load().unwrap();
    assert_eq!(docs[0].page_content, "ok \u{fffd}\u{fffd} bad");
}

#[test]
fn size_cap_applies_to_files_and_bytes() {
    let dir = TempDir::new();
    let path = dir.write("big.txt", "x".repeat(101));
    let limits = Limits::default().with_max_bytes(100);
    let error = TextLoader::new(&path).with_limits(limits).load().unwrap_err();
    assert!(matches!(error, Error::LimitExceeded(_)), "{error}");
    let error = TextLoader::from_bytes("x".repeat(101)).with_limits(limits).load().unwrap_err();
    assert!(matches!(error, Error::LimitExceeded(_)), "{error}");
    // Exactly at the limit is fine.
    let path = dir.write("ok.txt", "x".repeat(100));
    assert_eq!(TextLoader::new(&path).with_limits(limits).load().unwrap().len(), 1);
}

#[test]
fn missing_file_is_io_error() {
    let error = TextLoader::new("definitely/not/here.txt").load().unwrap_err();
    assert!(matches!(error, Error::Io { .. }), "{error}");
    let core: langchain_core::Error = error.into();
    assert!(matches!(core, langchain_core::Error::InvalidInput(_)));
}

const MARKDOWN: &str = "Intro text.\n\n# Guide\n\nWelcome.\n\n## Install\n\nRun it.\n\n```sh\n# not a heading\n```\n\n## Empty\n### Deep\n\nDeep text.\n\n# Other ##\nMore.\n";

#[test]
fn markdown_whole_and_split() {
    let docs = MarkdownLoader::from_bytes(MARKDOWN).load().unwrap();
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0].page_content, MARKDOWN);

    let docs = MarkdownLoader::from_bytes(MARKDOWN).split_by_headings().load().unwrap();
    let paths: Vec<_> = docs.iter().map(|d| d.metadata["headings"].clone()).collect();
    assert_eq!(
        paths,
        vec![
            json!([]),
            json!(["Guide"]),
            json!(["Guide", "Install"]),
            json!(["Guide", "Empty", "Deep"]),
            json!(["Other"]),
        ]
    );
    assert_eq!(docs[0].page_content, "Intro text.");
    assert!(docs[0].metadata.get("heading").is_none());
    assert_eq!(docs[2].page_content, "## Install\n\nRun it.\n\n```sh\n# not a heading\n```");
    assert_eq!(docs[3].metadata["heading"], "Deep");
    assert_eq!(docs[3].metadata["heading_level"], 3);
    assert_eq!(docs[4].metadata["heading"], "Other");
    assert!(docs.iter().all(|d| d.metadata["source"] == "<bytes>"));
}

#[test]
fn markdown_max_level_keeps_deeper_headings_inside() {
    let docs = MarkdownLoader::from_bytes(MARKDOWN)
        .with_mode(langchain_document_loaders::MarkdownMode::Headings { max_level: 1 })
        .load()
        .unwrap();
    assert_eq!(docs.len(), 3);
    assert!(docs[1].page_content.contains("## Install"));
    assert!(docs[1].page_content.contains("Deep text."));
}

const CSV: &str = "name, age ,city\nAda,36,London\n\"Grace, H\",85,\"New\nYork\"\nShort,1\n";

#[test]
fn csv_rows() {
    let dir = TempDir::new();
    let path = dir.write("people.csv", CSV);
    let docs = CsvLoader::new(&path).load().unwrap();
    assert_eq!(docs.len(), 3);
    assert_eq!(docs[0].page_content, "name: Ada\nage: 36\ncity: London");
    assert_eq!(docs[1].page_content, "name: Grace, H\nage: 85\ncity: New\nYork");
    assert_eq!(docs[2].page_content, "name: Short\nage: 1\ncity: ");
    assert_eq!(docs[1].metadata["row"], 1);
    assert_eq!(docs[1].metadata["source"], source_of(&path));
}

#[test]
fn csv_content_and_metadata_columns() {
    let loader = CsvLoader::from_bytes(CSV).with_metadata_columns(["city"]);
    let docs = loader.load().unwrap();
    assert_eq!(docs[0].page_content, "name: Ada\nage: 36");
    assert_eq!(docs[0].metadata["city"], "London");

    let docs = CsvLoader::from_bytes(CSV)
        .with_content_columns(["age", "name"])
        .with_metadata_columns(["name"])
        .load()
        .unwrap();
    assert_eq!(docs[0].page_content, "age: 36\nname: Ada");
    assert_eq!(docs[0].metadata["name"], "Ada");

    let error = CsvLoader::from_bytes(CSV).with_content_columns(["nope"]).load().unwrap_err();
    assert!(matches!(error, Error::Config(_)), "{error}");
}

#[test]
fn csv_limits_and_streaming() {
    let limits = Limits::default().with_max_documents(2);
    let mut iter = CsvLoader::from_bytes(CSV).with_limits(limits).load_iter().collect::<Vec<_>>();
    assert_eq!(iter.len(), 3);
    assert!(matches!(iter.pop().unwrap(), Err(Error::LimitExceeded(_))));
    assert!(iter.iter().all(Result::is_ok));

    let big = format!("a\n{}\n", "x".repeat(50));
    let limits = Limits::default().with_max_field_bytes(10);
    let error = CsvLoader::from_bytes(big).with_limits(limits).load().unwrap_err();
    assert!(matches!(error, Error::LimitExceeded(_)), "{error}");

    let error = CsvLoader::from_bytes(b"a\n\xff\n".to_vec()).load().unwrap_err();
    assert!(matches!(error, Error::Parse { format: "csv", .. }), "{error}");
}

#[test]
fn tsv_delimiter() {
    let docs = CsvLoader::from_bytes("a\tb\n1\t2\n").with_delimiter(b'\t').load().unwrap();
    assert_eq!(docs[0].page_content, "a: 1\nb: 2");
}

const JSON: &str = r#"{"items": [{"text": "first", "id": 1}, {"text": "second", "id": 2, "tags": ["x"]}], "title": "T"}"#;

#[test]
fn json_pointer_and_content() {
    let docs = JsonLoader::from_bytes(JSON)
        .with_pointer("/items")
        .with_content_pointer("/text")
        .with_metadata_field("id", "/id")
        .with_metadata_field("tags", "/tags")
        .load()
        .unwrap();
    assert_eq!(docs.len(), 2);
    assert_eq!(docs[0].page_content, "first");
    assert_eq!(docs[1].metadata["seq_num"], 2);
    assert_eq!(docs[1].metadata["id"], 2);
    assert_eq!(docs[1].metadata["tags"], json!(["x"]));
    assert!(docs[0].metadata.get("tags").is_none());

    let docs = JsonLoader::from_bytes(JSON).with_pointer("/title").load().unwrap();
    assert_eq!(docs[0].page_content, "T");
    let docs = JsonLoader::from_bytes(JSON).with_pointer("/items/0").load().unwrap();
    // Key order depends on whether serde_json's `preserve_order` is enabled
    // somewhere in the build, so compare the parsed value.
    let parsed: serde_json::Value = serde_json::from_str(&docs[0].page_content).unwrap();
    assert_eq!(parsed, json!({"id": 1, "text": "first"}));
    let docs = JsonLoader::from_bytes(JSON).load().unwrap();
    assert_eq!(docs.len(), 1);
}

#[test]
fn json_errors() {
    let error = JsonLoader::from_bytes(JSON).with_pointer("/missing").load().unwrap_err();
    assert!(matches!(error, Error::Parse { format: "json", .. }), "{error}");
    let error = JsonLoader::from_bytes(JSON).with_pointer("items").load().unwrap_err();
    assert!(matches!(error, Error::Config(_)), "{error}");
    let error = JsonLoader::from_bytes(JSON)
        .with_pointer("/items")
        .with_content_pointer("/nope")
        .load()
        .unwrap_err();
    assert!(matches!(error, Error::Parse { .. }), "{error}");
    let error = JsonLoader::from_bytes("{not json").load().unwrap_err();
    assert!(matches!(error, Error::Parse { .. }), "{error}");
    // Deep nesting hits serde_json's recursion limit instead of overflowing the stack.
    let deep = format!("{}{}", "[".repeat(100_000), "]".repeat(100_000));
    let error = JsonLoader::from_bytes(deep).load().unwrap_err();
    assert!(error.to_string().contains("recursion limit"), "{error}");
}

#[test]
fn json_lines() {
    let dir = TempDir::new();
    let path = dir.write("a.jsonl", "{\"t\": \"a\"}\n\n{\"t\": \"b\"}\r\n");
    let docs = JsonLoader::new(&path).json_lines().with_content_pointer("/t").load().unwrap();
    let contents: Vec<_> = docs.iter().map(|d| d.page_content.as_str()).collect();
    assert_eq!(contents, ["a", "b"]);
    assert_eq!(docs[1].metadata["seq_num"], 2);

    let error = JsonLoader::from_bytes("{}\n{bad\n").json_lines().load().unwrap_err();
    assert!(error.to_string().contains("line 2"), "{error}");
}

const HTML: &str = r#"<!DOCTYPE html>
<html lang="en"><head><title> My   Page </title><style>body { color: red }</style>
<script>alert("x")</script></head>
<body><h1>Heading</h1><p>First <b>bold</b>
paragraph.</p><div>Line one<br>Line two</div>
<script>var hidden = 1;</script><noscript>Enable JS</noscript>
<ul><li>One</li><li>Two</li></ul></body></html>"#;

#[test]
fn html_text_and_title() {
    let docs = HtmlLoader::from_bytes(HTML).load().unwrap();
    assert_eq!(docs.len(), 1);
    let doc = &docs[0];
    assert_eq!(doc.metadata["title"], "My Page");
    assert_eq!(doc.metadata["language"], "en");
    assert_eq!(
        doc.page_content,
        "Heading\n\nFirst bold paragraph.\n\nLine one\nLine two\n\nOne\nTwo"
    );
    assert!(!doc.page_content.contains("alert"));
    assert!(!doc.page_content.contains("color"));
}

#[test]
fn html_deep_nesting_and_no_title() {
    let nested = |depth: usize| format!("{}text{}", "<div>".repeat(depth), "</div>".repeat(depth));
    let docs = HtmlLoader::from_bytes(nested(400)).load().unwrap();
    assert_eq!(docs[0].page_content, "text");
    assert!(docs[0].metadata.get("title").is_none());
    let error = HtmlLoader::from_bytes(nested(50_000)).load().unwrap_err();
    assert!(matches!(error, Error::LimitExceeded(_)), "{error}");
}

#[test]
fn directory_loader_picks_loaders_and_skips_hidden() {
    let dir = TempDir::new();
    dir.write("a.txt", "alpha");
    dir.write("b.MD", "# B\n\nbody");
    dir.write("sub/c.csv", "k\nv\n");
    dir.write("sub/deeper/d.json", r#"{"x": 1}"#);
    dir.write("sub/e.html", "<p>page</p>");
    dir.write("sub/f.bin", [0xffu8, 0xfe]);
    dir.write(".hidden.txt", "secret");
    dir.write(".git/config.txt", "secret");

    let docs = DirectoryLoader::new(dir.path()).load().unwrap();
    let contents: Vec<_> = docs.iter().map(|d| d.page_content.as_str()).collect();
    // Sorted by path: `sub/deeper/d.json` comes before `sub/e.html`.
    assert_eq!(contents, ["alpha", "# B\n\nbody", "k: v", r#"{"x":1}"#, "page"]);
    assert!(docs.iter().all(|d| d.metadata.contains_key("source")));
    assert_eq!(docs[2].metadata["source"], source_of(&dir.path().join("sub").join("c.csv")));

    let docs = DirectoryLoader::new(dir.path()).include_hidden(true).load().unwrap();
    assert_eq!(docs.len(), 7);

    let docs = DirectoryLoader::new(dir.path()).recursive(false).load().unwrap();
    assert_eq!(docs.len(), 2);

    let docs = DirectoryLoader::new(dir.path()).with_glob("**/*.txt").load().unwrap();
    assert_eq!(docs.len(), 1);
    let docs = DirectoryLoader::new(dir.path()).with_glob("*.csv").load().unwrap();
    assert!(docs.is_empty(), "`*` must not cross directories");
    let docs = DirectoryLoader::new(dir.path()).with_glob("sub/*.csv").load().unwrap();
    assert_eq!(docs.len(), 1);

    let error = DirectoryLoader::new(dir.path())
        .on_unknown_extension(UnknownExtension::Error)
        .load()
        .unwrap_err();
    assert!(matches!(error, Error::Config(_)), "{error}");
    // f.bin is not UTF-8, so loading it as text fails unless errors are silenced.
    let error = DirectoryLoader::new(dir.path())
        .on_unknown_extension(UnknownExtension::Text)
        .load()
        .unwrap_err();
    assert!(matches!(error, Error::InvalidUtf8 { .. }), "{error}");
    let docs = DirectoryLoader::new(dir.path())
        .on_unknown_extension(UnknownExtension::Text)
        .silent_errors(true)
        .load()
        .unwrap();
    assert_eq!(docs.len(), 5);
}

#[test]
fn directory_custom_loader_and_limits() {
    let dir = TempDir::new();
    dir.write("a.md", "# A\nx\n# B\ny\n");
    dir.write("b.txt", "b");
    dir.write("c.txt", "c");
    let split: langchain_document_loaders::LoaderFactory = std::sync::Arc::new(|input, limits| {
        Box::new(MarkdownLoader::from_input(input).split_by_headings().with_limits(limits))
    });
    let docs = DirectoryLoader::new(dir.path()).with_loader(".MD", split).load().unwrap();
    assert_eq!(docs.len(), 4);
    let docs = DirectoryLoader::new(dir.path()).without_loader("txt").load().unwrap();
    assert_eq!(docs.len(), 1);

    let limits = Limits::default().with_max_files(2);
    let error = DirectoryLoader::new(dir.path()).with_limits(limits).load().unwrap_err();
    assert!(matches!(error, Error::LimitExceeded(_)), "{error}");

    let limits = Limits::default().with_max_documents(2);
    let error = DirectoryLoader::new(dir.path()).with_limits(limits).load().unwrap_err();
    assert!(matches!(error, Error::LimitExceeded(_)), "{error}");

    dir.write("x/y/z.txt", "deep");
    let limits = Limits::default().with_max_depth(1);
    let error = DirectoryLoader::new(dir.path()).with_limits(limits).load().unwrap_err();
    assert!(matches!(error, Error::LimitExceeded(_)), "{error}");

    let error = DirectoryLoader::new(dir.path()).with_glob("[").files().unwrap_err();
    assert!(matches!(error, Error::Config(_)), "{error}");
    let error = DirectoryLoader::new(dir.path().join("b.txt")).files().unwrap_err();
    assert!(matches!(error, Error::Config(_)), "{error}");
}

#[test]
fn directory_does_not_follow_links() {
    let outside = TempDir::new();
    outside.write("secret.txt", "outside");
    let dir = TempDir::new();
    dir.write("inside.txt", "inside");
    let link = dir.path().join("link");
    if !make_dir_link(outside.path(), &link) {
        eprintln!("skipping: could not create a directory link");
        return;
    }
    assert!(std::fs::read_dir(&link).is_ok(), "link should resolve");
    let docs = DirectoryLoader::new(dir.path()).load().unwrap();
    let contents: Vec<_> = docs.iter().map(|d| d.page_content.as_str()).collect();
    assert_eq!(contents, ["inside"]);
    // Remove the link before the temp dirs are dropped.
    #[cfg(windows)]
    let _ = std::fs::remove_dir(&link);
    #[cfg(not(windows))]
    let _ = std::fs::remove_file(&link);
}

#[cfg(windows)]
fn make_dir_link(target: &Path, link: &Path) -> bool {
    // Junctions need no privileges, unlike symbolic links.
    std::process::Command::new("cmd")
        .arg("/C")
        .arg("mklink")
        .arg("/J")
        .arg(link)
        .arg(target)
        .output()
        .is_ok_and(|output| output.status.success())
}

#[cfg(unix)]
fn make_dir_link(target: &Path, link: &Path) -> bool {
    std::os::unix::fs::symlink(target, link).is_ok()
}

#[test]
fn trait_objects_and_iter() {
    let loaders: Vec<Box<dyn DocumentLoader>> =
        vec![Box::new(TextLoader::from_bytes("t")), Box::new(CsvLoader::from_bytes("a\n1\n2\n"))];
    let total: usize = loaders.iter().map(|l| l.load_iter().count()).sum();
    assert_eq!(total, 3);
}

#[tokio::test]
async fn async_load() {
    let docs = load_async(TextLoader::from_bytes("async")).await.unwrap();
    assert_eq!(docs[0].page_content, "async");
}

#[test]
fn loader_for_extension_parses_buffers_like_a_directory() {
    use langchain_document_loaders::{Input, loader_for_extension};
    let input = |data: &str, name: &str| Input::Bytes { data: data.into(), name: name.into() };
    let csv = loader_for_extension("CSV", input("a,b\n1,2\n3,4\n", "x.csv"), Limits::default())
        .unwrap()
        .load()
        .unwrap();
    assert_eq!(csv.len(), 2);
    assert_eq!(csv[0].metadata["source"], "x.csv");
    let html =
        loader_for_extension(".html", input("<title>T</title><p>Hi</p>", "p"), Limits::default())
            .unwrap()
            .load()
            .unwrap();
    assert_eq!((html[0].page_content.as_str(), &html[0].metadata["title"]), ("Hi", &json!("T")));
    let tight = Limits::default().with_max_bytes(3);
    let error = loader_for_extension("txt", input("long text", "t"), tight).unwrap().load();
    assert!(matches!(error, Err(Error::LimitExceeded(_))));
    assert!(loader_for_extension("bin", Input::bytes(vec![0u8]), Limits::default()).is_none());
}
