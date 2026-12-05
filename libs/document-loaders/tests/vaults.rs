//! Notion exports and Obsidian vaults.

#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use langchain_document_loaders::{
    Document, DocumentLoader, Error, Limits, NotionLoader, ObsidianLoader,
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
            "lc-doc-loaders-vaults-{}-{}-{nanos}",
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

fn by_name<'a>(docs: &'a [Document], name: &str) -> &'a Document {
    docs.iter().find(|doc| doc.metadata["source"].as_str().unwrap().ends_with(name)).unwrap()
}

#[test]
fn notion_export() {
    let dir = TempDir::new();
    dir.write("Home 0123456789abcdef0123456789abcdef.md", "# Home\n\nWelcome.");
    dir.write(
        "Home 0123456789abcdef0123456789abcdef/Child page fedcba9876543210fedcba9876543210.md",
        "Child body",
    );
    dir.write(
        "Home 0123456789abcdef0123456789abcdef/Tasks 00112233445566778899aabbccddeeff.csv",
        "a,b\n1,2",
    );
    dir.write("Plain.md", "No id");
    dir.write("image.png", [0u8, 1, 2]);

    let docs = NotionLoader::new(dir.path()).load().unwrap();
    assert_eq!(docs.len(), 3);
    let home = by_name(&docs, "Home 0123456789abcdef0123456789abcdef.md");
    assert_eq!(home.page_content, "# Home\n\nWelcome.");
    assert_eq!(home.metadata["title"], json!("Home"));
    let child = by_name(&docs, "Child page fedcba9876543210fedcba9876543210.md");
    assert_eq!(child.page_content, "Child body");
    assert_eq!(child.metadata["title"], json!("Child page"));
    assert_eq!(by_name(&docs, "Plain.md").metadata["title"], json!("Plain"));
}

#[test]
fn notion_limits_and_errors() {
    let dir = TempDir::new();
    dir.write("a.md", "a");
    dir.write("b.md", "b");
    dir.write("bad.md", [0xffu8, 0xfe]);
    let error = NotionLoader::new(dir.path()).load().unwrap_err();
    assert!(matches!(error, Error::InvalidUtf8 { .. }), "{error}");
    let docs = NotionLoader::new(dir.path()).silent_errors(true).load().unwrap();
    assert_eq!(docs.len(), 2);
    let limits = Limits::default().with_max_documents(1);
    let error =
        NotionLoader::new(dir.path()).silent_errors(true).with_limits(limits).load().unwrap_err();
    assert!(matches!(error, Error::LimitExceeded(_)), "{error}");
}

const NOTE: &str = "---
title: \"Project: Alpha\"
tags: [project, \"#active\"]
aliases:
  - Alpha
  - A
priority: 2
score: 4.5
draft: false
source: should not win
nested:
  child: ignored
---
# Project Alpha #heading-tag

Some text with #inline/nested and #project again, but not#this or #2024.
Links: [[Other Note]], [[Folder/Deep Note|alias]], ![[diagram.png]], [[Other Note#Section]].
status:: in progress
Meeting with [person:: Bob] about (topic:: budget).

```python
# not a heading, #not-a-tag, [[Not A Link]]
key:: not a field
```

Inline `#code-tag [[Code Link]]` is ignored.
";

#[test]
fn obsidian_vault() {
    let dir = TempDir::new();
    dir.write("Projects/Alpha.md", NOTE);
    let note_path = dir.path().join("Projects").join("Alpha.md");
    dir.write("Plain.md", "Just text #simple");
    dir.write(".obsidian/workspace.md", "hidden config");
    dir.write(".trash/Old.md", "deleted note");
    dir.write("Canvas.canvas", "{}");

    let docs = ObsidianLoader::new(dir.path()).load().unwrap();
    assert_eq!(docs.len(), 2);

    let alpha = by_name(&docs, "Alpha.md");
    assert!(alpha.page_content.starts_with("# Project Alpha #heading-tag\n"));
    assert!(!alpha.page_content.contains("aliases"));
    let meta = &alpha.metadata;
    assert_eq!(meta["source"], json!(note_path.to_string_lossy()));
    assert_eq!(meta["title"], json!("Project: Alpha"));
    assert_eq!(meta["aliases"], json!(["Alpha", "A"]));
    assert_eq!(meta["priority"], json!(2));
    assert_eq!(meta["score"], json!(4.5));
    assert_eq!(meta["draft"], json!(false));
    assert!(!meta.contains_key("nested"));
    assert_eq!(meta["tags"], json!(["project", "active", "heading-tag", "inline/nested"]));
    assert_eq!(meta["wikilinks"], json!(["Other Note", "Folder/Deep Note", "diagram.png"]));
    assert_eq!(meta["status"], json!("in progress"));
    assert_eq!(meta["person"], json!("Bob"));
    assert_eq!(meta["topic"], json!("budget"));
    assert!(!meta.contains_key("key"));
    assert!(meta["last_modified"].is_u64());
    if cfg!(any(windows, target_os = "macos")) {
        assert!(meta["created"].is_u64());
    }

    let plain = by_name(&docs, "Plain.md");
    assert_eq!(plain.page_content, "Just text #simple");
    assert_eq!(plain.metadata["tags"], json!(["simple"]));
    assert_eq!(plain.metadata["wikilinks"], json!([]));
}

#[test]
fn front_matter_edge_cases() {
    let dir = TempDir::new();
    dir.write("unclosed.md", "---\ntitle: x\nno closing line\n");
    dir.write("empty.md", "---\n---\nBody");
    dir.write(
        "crlf.md",
        "\u{feff}---\r\ntags: one, two\r\ncreated: 2024-01-02\r\n...\r\n\r\nBody\r\n",
    );
    dir.write("late.md", "Intro\n---\ntitle: not front matter\n---\n");
    dir.write("garbage.md", "---\n: : :\n[unclosed\n- stray\n  indented: x\nok: yes\n---\nText");
    dir.write("tag.md", "---\ntag: single\n---\n");

    let docs = ObsidianLoader::new(dir.path()).load().unwrap();
    let unclosed = by_name(&docs, "unclosed.md");
    assert_eq!(unclosed.page_content, "---\ntitle: x\nno closing line\n");
    assert!(!unclosed.metadata.contains_key("title"));

    assert_eq!(by_name(&docs, "empty.md").page_content, "Body");

    let crlf = by_name(&docs, "crlf.md");
    assert_eq!(crlf.page_content, "Body\r\n");
    assert_eq!(crlf.metadata["tags"], json!(["one", "two"]));
    // A front matter field overrides the file time.
    assert_eq!(crlf.metadata["created"], json!("2024-01-02"));

    let late = by_name(&docs, "late.md");
    assert!(late.page_content.starts_with("Intro\n---"));
    assert!(!late.metadata.contains_key("title"));

    let garbage = by_name(&docs, "garbage.md");
    assert_eq!(garbage.page_content, "Text");
    assert_eq!(garbage.metadata["ok"], json!("yes"));

    assert_eq!(by_name(&docs, "tag.md").metadata["tags"], json!(["single"]));
}
