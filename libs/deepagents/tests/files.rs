//! File tools on every backend.

#![allow(clippy::unwrap_used)]

mod common;

use std::sync::Arc;

use common::*;
use deepagents::backends::*;
use deepagents::*;
use langchain::Message;
use langchain::agents::Finish;
use langgraph::{InMemoryStore, RunConfig};
use serde_json::{Value, json};

/// Runs each step as one turn and returns all results.
async fn steps(
    builder_backend: Arc<dyn Backend>,
    rules: Permissions,
    steps: &[(&str, Value)],
) -> Vec<String> {
    let mut replies: Vec<_> = steps.iter().map(|step| calls(std::slice::from_ref(step))).collect();
    replies.push(says("done"));
    let agent = create_deep_agent(fake(replies))
        .backend(builder_backend)
        .permissions(rules)
        .store(Arc::new(InMemoryStore::new()))
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    results(outcome.messages())
}

#[tokio::test]
async fn all_backends_behave_the_same() {
    let dir = TempDir::new();
    let store = || Arc::new(StoreBackend::new(|_| Ok(vec!["user".into()])));
    let backends: [Arc<dyn Backend>; 4] = [
        Arc::new(StateBackend),
        store(),
        Arc::new(FilesystemBackend::new(&dir.0).unwrap()),
        Arc::new(CompositeBackend::new(Arc::new(StateBackend)).route("/src", store()).unwrap()),
    ];
    for backend in backends {
        let results = steps(
            backend,
            Permissions::default(),
            &[
                ("write_file", json!({"file_path": "/src/a.rs", "content": "one\ntwo\ntwo\n"})),
                ("write_file", json!({"file_path": "/src/a.rs", "content": "again"})),
                ("write_file", json!({"file_path": "notes/ş.md", "content": "two"})),
                ("edit_file", json!({"file_path": "/src/a.rs", "old_string": "two", "new_string": "2"})),
                ("edit_file", json!({"file_path": "/src/a.rs", "old_string": "two", "new_string": "2", "replace_all": true})),
                ("read_file", json!({"file_path": "/src/a.rs", "offset": 1, "limit": 1})),
                ("ls", json!({})),
                ("glob", json!({"pattern": "**/*.rs"})),
                ("glob", json!({"pattern": "*.rs", "path": "/src"})),
                ("grep", json!({"pattern": "2", "output_mode": "content"})),
                ("grep", json!({"pattern": "two", "output_mode": "count"})),
                ("delete", json!({"file_path": "/src/a.rs"})),
                ("read_file", json!({"file_path": "/src/a.rs"})),
                ("delete", json!({"file_path": "/src/a.rs"})),
                ("grep", json!({"pattern": "two"})),
            ],
        )
        .await;
        assert_eq!(
            results,
            [
                "created /src/a.rs",
                "! the file already exists",
                "created /notes/ş.md",
                "! `old_string` occurs 2 times; include more text or set `replace_all`",
                "replaced 2 in /src/a.rs",
                "     2\t2\n[more lines follow; continue with offset 2]",
                "/notes/\n/src/\n",
                "/src/a.rs\n",
                "/src/a.rs\n",
                "/src/a.rs:2: 2\n/src/a.rs:3: 2\n",
                "/notes/ş.md: 1\n",
                "deleted /src/a.rs",
                "! there is no file /src/a.rs",
                "! there is no such file",
                "/notes/ş.md\n",
            ]
        );
    }
}

#[cfg(unix)]
fn link(target: &std::path::Path, link: &std::path::Path) {
    std::os::unix::fs::symlink(target, link).unwrap();
}

/// A junction, which needs no special rights.
#[cfg(windows)]
fn link(target: &std::path::Path, link: &std::path::Path) {
    let made = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .args([link, target])
        .output()
        .unwrap();
    assert!(made.status.success());
}

#[tokio::test]
async fn the_filesystem_backend_cannot_be_left() {
    let (dir, outside) = (TempDir::new(), TempDir::new());
    std::fs::write(outside.0.join("secret.txt"), "hunter2").unwrap();
    std::fs::create_dir(dir.0.join("private")).unwrap();
    std::fs::write(dir.0.join("private/key.txt"), "hunter2").unwrap();
    std::fs::write(dir.0.join("binary"), [0xff, 0xfe]).unwrap();
    link(&outside.0, &dir.0.join("out"));
    link(&dir.0.join("private"), &dir.0.join("alias"));

    let name = outside.0.file_name().unwrap().to_str().unwrap();
    let absolute = outside.0.join("secret.txt");
    let read = |path: &str| ("read_file", json!({ "file_path": path }));
    let rules = Permissions::new([Permission::new(
        Access::Deny,
        &[Operation::Read, Operation::Write],
        ["/private/**"],
    )]);
    let results = steps(
        Arc::new(FilesystemBackend::new(&dir.0).unwrap()),
        rules.unwrap(),
        &[
            read(&format!("../{name}/secret.txt")),
            read(absolute.to_str().unwrap()),
            read("/out/secret.txt"),
            read("/alias/key.txt"),
            read("/private/key.txt"),
            read("/PRIVATE/KEY.TXT"),
            read("/PRIVAT~1/key.txt"),
            read("/binary"),
            ("write_file", json!({"file_path": "/out/new.txt", "content": "x"})),
            ("delete", json!({"file_path": "/out"})),
            ("delete", json!({"file_path": "/private"})),
            ("delete", json!({"file_path": "/"})),
            ("grep", json!({"pattern": "hunter2"})),
            ("ls", json!({"path": "/out"})),
        ],
    )
    .await;
    for (i, result) in results.iter().enumerate() {
        let refused = result.starts_with("! ") || (i == 12 && result == "no matches");
        assert!(refused, "step {i}: {result}");
        assert!(!result.contains("hunter2") && !result.contains(name) || i == 0, "{result}");
    }
    assert!(outside.0.join("secret.txt").exists() && !outside.0.join("new.txt").exists());
    assert!(dir.0.join("private/key.txt").exists());
}

#[tokio::test]
async fn asking_rules_need_approval_and_hide_files_from_searches() {
    let rules = || {
        Permissions::new([Permission::new(
            Access::Ask,
            &[Operation::Read, Operation::Write],
            ["/k/**"],
        )])
        .unwrap()
    };
    let write = ("write_file", json!({"file_path": "/k/a", "content": "x"}));
    let results = steps(Arc::new(StateBackend), rules(), std::slice::from_ref(&write)).await;
    assert!(results[0].starts_with("! denied"));

    let model = fake(vec![
        calls(&[write]),
        calls(&[("grep", json!({"pattern": "x"})), ("delete", json!({"file_path": "/k"}))]),
        says("done"),
    ]);
    let agent =
        create_deep_agent(model).permissions(rules()).approver(Arc::new(Yes)).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    let found = self::results(outcome.messages());
    assert_eq!(found[..2], ["created /k/a", "no matches"]);
    assert!(found[2].starts_with("! "));
}

struct Yes;

#[async_trait::async_trait]
impl langchain::agents::ToolApprover for Yes {
    async fn review(
        &self,
        _: &langchain::ToolCall,
    ) -> langchain::Result<langchain::agents::Approval> {
        Ok(langchain::agents::Approval::Allow)
    }
}

#[tokio::test]
async fn two_changes_to_one_file_do_not_overwrite_each_other() {
    let write =
        |path: &str, content: &str| ("write_file", json!({"file_path": path, "content": content}));
    let model =
        fake(vec![calls(&[write("/a", "1"), write("a", "2"), write("/b", "3")]), says("ok")]);
    let outcome = create_deep_agent(model).build().unwrap().run("go").await.unwrap();
    assert_eq!(outcome.state.data["files"], json!({"/a": "1", "/b": "3"}));
    // The denied call is answered in the hook's step, before the others run,
    // like a rejection of Python's `HumanInTheLoopMiddleware`.
    let found = results(outcome.messages());
    assert!(found[0].starts_with("! not run"), "{found:?}");
    assert_eq!(found.len(), 3);
}

#[tokio::test]
async fn store_files_belong_to_the_user_of_the_run() {
    let store = Arc::new(InMemoryStore::new());
    let backend = StoreBackend::new(|context| {
        let user: Option<&&str> = context.context();
        user.map(|user| vec![(*user).to_owned()])
            .ok_or_else(|| langchain::Error::Config("no user".into()))
    });
    let model = fake(vec![
        calls(&[("write_file", json!({"file_path": "/m", "content": "mine"}))]),
        says("ok"),
        calls(&[("read_file", json!({"file_path": "/m"}))]),
        says("ok"),
    ]);
    let agent = create_deep_agent(model).backend(Arc::new(backend)).store(store).build().unwrap();
    for (user, expected) in [("ada", "created /m"), ("bob", "! there is no file /m")] {
        let config = RunConfig::default().with_context(user);
        let outcome = agent.invoke(vec![Message::human("go")], &config).await.unwrap();
        assert_eq!(results(outcome.messages()), [expected]);
    }
}

#[tokio::test]
async fn images_are_shown_after_the_tool_results() {
    let dir = TempDir::new();
    let png = [&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A][..], b"rest"].concat();
    std::fs::write(dir.0.join("pic.png"), &png).unwrap();
    std::fs::write(dir.0.join("fake.png"), "not an image").unwrap();
    let model = fake(vec![
        calls(&[
            ("read_file", json!({"file_path": "/pic.png"})),
            ("read_file", json!({"file_path": "/fake.png"})),
        ]),
        says("a picture"),
    ]);
    let agent = create_deep_agent(model.clone())
        .without_general_purpose()
        .backend(Arc::new(FilesystemBackend::new(&dir.0).unwrap()))
        .build()
        .unwrap();
    let outcome = agent.run("look").await.unwrap();
    let results = results(outcome.messages());
    assert!(results[0].contains("shown in the next message"), "{results:?}");
    assert!(results[1].starts_with("! ") && results[1].contains("not a PNG"), "{results:?}");

    let sent = &model.requests()[1].messages;
    let Message::Human { content, .. } = sent.last().unwrap() else { panic!("expected the image") };
    let image = content.iter().find_map(|block| match block {
        langchain::ContentBlock::Image(data) => Some(data.clone()),
        _ => None,
    });
    let expected = langchain::messages::DataContent::from_base64("image/png", "iVBORw0KGgpyZXN0");
    assert_eq!(image, Some(expected));
    // Shown once, not again on later calls.
    assert!(outcome.state.data.get("images").is_none_or(|v| v.as_object().unwrap().is_empty()));
}
