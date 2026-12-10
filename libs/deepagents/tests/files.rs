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
                // As in Python, an existing file is replaced.
                ("write_file", json!({"file_path": "/src/a.rs", "content": "one\ntwo\ntwo\n"})),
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
                "Updated file /src/a.rs",
                "Updated file /src/a.rs",
                "Updated file /notes/ş.md",
                "! Error: String 'two' appears 2 times in file. Use replace_all=True to replace \
                 all instances, or provide a more specific string with surrounding context.",
                "Successfully replaced 2 instance(s) of the string in '/src/a.rs'",
                "     2\t2\n[more lines follow; continue with offset 2]",
                "/notes/\n/src/\n",
                "/src/a.rs\n",
                "/src/a.rs\n",
                "/src/a.rs:2: 2\n/src/a.rs:3: 2\n",
                "/notes/ş.md: 1\n",
                "Deleted /src/a.rs",
                "! Error: File '/src/a.rs' not found",
                "! Error: File '/src/a.rs' not found",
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
async fn asking_rules_need_approval_for_the_calls_that_reach_them() {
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
        calls(std::slice::from_ref(&write)),
        calls(&[("grep", json!({"pattern": "x"})), ("delete", json!({"file_path": "/k"}))]),
        says("done"),
    ]);
    let agent =
        create_deep_agent(model).permissions(rules()).approver(Arc::new(Yes)).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    let found = self::results(outcome.messages());
    // As in Python, an approved search sees what the rule asks about, and the
    // approved delete covers everything below the path.
    assert_eq!(found, ["Updated file /k/a", "/k/a\n", "Deleted /k"]);

    // A delete asks when an asking rule lies below or above the path, as
    // Python's bulk predicate does.
    let model =
        fake(vec![calls(&[write]), calls(&[("delete", json!({"file_path": "/"}))]), says("done")]);
    let agent = create_deep_agent(model).permissions(rules()).build().unwrap();
    let found = self::results(agent.run("go").await.unwrap().messages());
    assert!(found.iter().all(|r| r.starts_with("! denied")), "{found:?}");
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
    assert_eq!(found[0], "! Error: parallel file mutations to the same path are not allowed.");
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
    for (user, expected) in [("ada", "Updated file /m"), ("bob", "! Error: File '/m' not found")] {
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

#[tokio::test]
async fn deletes_are_refused_with_the_deny_rules_like_python() {
    use Operation::Write;
    let rules = Permissions::new([
        Permission::new(Access::Allow, &[Write], ["/work/keep.txt"]),
        Permission::new(Access::Deny, &[Write], ["/work/*.txt", "/other/**"]),
    ])
    .unwrap();
    let dir = TempDir::new();
    std::fs::create_dir_all(dir.0.join("work")).unwrap();
    std::fs::create_dir_all(dir.0.join("other")).unwrap();
    for file in ["work/keep.txt", "work/a.txt", "work/b.md", "other/x"] {
        std::fs::write(dir.0.join(file), "x").unwrap();
    }
    let delete = |path: &str| ("delete", json!({"file_path": path}));
    let results = steps(
        Arc::new(FilesystemBackend::new(&dir.0).unwrap()),
        rules,
        &[delete("/work/keep.txt"), delete("/work"), delete("/work/b.md"), delete("/other")],
    )
    .await;
    assert_eq!(
        results,
        [
            // A file: the first rule decides.
            "Deleted /work/keep.txt",
            // A directory: any rule denying something in it.
            "! Error: permission denied for write on /work (matches deny rule(s): /work/*.txt)",
            "Deleted /work/b.md",
            "! Error: permission denied for write on /other (matches deny rule(s): /other/**)",
        ]
    );

    // Python's `_wildcard_delete_overlap` and subtree checks.
    let rules = Permissions::new([
        Permission::new(Access::Deny, &[Write], ["/w/*", "/x/*/secrets", "/lit/deep"]),
        Permission::new(Access::Deny, &[Write], ["/logs/*.log"]),
    ])
    .unwrap();
    let dir = TempDir::new();
    for file in
        ["w/app/child/f", "x/y/z", "lit/deep/f", "lit/other", "logs/notes.txt", "logs/a.log"]
    {
        let path = dir.0.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, "x").unwrap();
    }
    let results = steps(
        Arc::new(FilesystemBackend::new(&dir.0).unwrap()),
        rules,
        &[
            delete("/w/app/child"),
            delete("/x/y"),
            delete("/lit"),
            delete("/lit/other"),
            delete("/logs/notes.txt"),
            delete("/logs"),
        ],
    )
    .await;
    assert_eq!(
        results,
        [
            // Inside `/w/app`, which `/w/*` denies.
            "! Error: permission denied for write on /w/app/child (matches deny rule(s): /w/*)",
            // `/x/*/secrets` could match below it.
            "! Error: permission denied for write on /x/y (matches deny rule(s): /x/*/secrets)",
            // It contains the denied `/lit/deep`.
            "! Error: permission denied for write on /lit (matches deny rule(s): /lit/deep)",
            "Deleted /lit/other",
            // A sibling of what `/logs/*.log` denies.
            "Deleted /logs/notes.txt",
            "! Error: permission denied for write on /logs (matches deny rule(s): /logs/*.log)",
        ]
    );
}

#[tokio::test]
async fn edit_errors_read_like_python() {
    let edit =
        |old: &str| ("edit_file", json!({"file_path": "/a", "old_string": old, "new_string": "x"}));
    let results = steps(
        Arc::new(StateBackend),
        Permissions::default(),
        &[
            ("write_file", json!({"file_path": "/a", "content": "one\ntwo"})),
            edit(""),
            edit("three"),
            edit("two\n"),
            edit("one"),
            ("edit_file", json!({"file_path": "/b", "old_string": "a", "new_string": "b"})),
            ("read_file", json!({"file_path": "/a", "offset": 5})),
        ],
    )
    .await;
    assert_eq!(
        results[1..],
        [
            "! Error: old_string cannot be empty. Provide the exact text to replace.",
            "! Error: String not found in file: 'three'",
            "! Error: old_string ends with a newline, but the file does not end with a newline. \
             Retry with the trailing newline removed from old_string (and from new_string if it \
             also ends with a newline).",
            "Successfully replaced 1 instance(s) of the string in '/a'",
            "! Error: File '/b' not found",
            "! Error: Line offset 5 exceeds file length (2 lines)",
        ]
    );
}

#[tokio::test]
async fn searches_reaching_asking_rules_pause_like_python() {
    use langchain::agents::Decision;
    use langchain::agents::DecisionKind;
    let rules =
        || Permissions::new([Permission::new(Access::Ask, &[Operation::Read], ["/k/**"])]).unwrap();
    // Python's `_make_bulk_when_predicate`: which calls pause.
    let script = vec![
        calls(&[("ls", json!({"path": "/other"}))]),
        calls(&[("glob", json!({"pattern": "*.txt", "path": "/other"}))]),
        calls(&[("ls", json!({"path": "/"}))]),
        calls(&[("ls", json!({"path": "."}))]),
        calls(&[("grep", json!({"pattern": "x"}))]),
        calls(&[("grep", json!({"pattern": "x", "path": "/k/sub"}))]),
        calls(&[("glob", json!({"pattern": "/k/**", "path": "/other"}))]),
        calls(&[("glob", json!({"pattern": "../k/*", "path": "/other"}))]),
        says("done"),
    ];
    let model = fake(script);
    let agent = create_deep_agent(model)
        .permissions(rules())
        .approve_by_interrupt()
        .checkpointer(Arc::new(langgraph::InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let mut outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    let mut paused = Vec::new();
    while let [(id, request)] = &outcome.approvals()[..] {
        let action = &request.action_requests[0];
        paused.push((action.name.clone(), action.args.clone()));
        // Python's `allowed_decisions` for permission interrupts.
        assert_eq!(
            request.review_configs[0].allowed_decisions,
            [
                DecisionKind::Approve,
                DecisionKind::Edit,
                DecisionKind::Reject,
                DecisionKind::Respond
            ]
        );
        outcome = agent.decide([(id.clone(), vec![Decision::Approve])], &thread).await.unwrap();
    }
    assert_eq!(outcome.text(), "done");
    assert_eq!(
        paused,
        [
            ("ls".to_owned(), json!({"path": "/"})),
            ("ls".to_owned(), json!({"path": "."})),
            ("grep".to_owned(), json!({"pattern": "x"})),
            ("grep".to_owned(), json!({"pattern": "x", "path": "/k/sub"})),
            ("glob".to_owned(), json!({"pattern": "/k/**", "path": "/other"})),
            ("glob".to_owned(), json!({"pattern": "../k/*", "path": "/other"})),
        ]
    );
}

/// Files where `/alias` is a second name for `/k/secret`, like a link.
struct Aliased(FilesystemBackend);

#[async_trait::async_trait]
impl Backend for Aliased {
    async fn list(&self, dir: &VirtualPath, run: Run<'_>) -> langchain::Result<Vec<Entry>> {
        self.0.list(dir, run).await
    }
    async fn files(
        &self,
        dir: &VirtualPath,
        limit: usize,
        run: Run<'_>,
    ) -> langchain::Result<Vec<VirtualPath>> {
        self.0.files(dir, limit, run).await
    }
    async fn read(&self, path: &VirtualPath, run: Run<'_>) -> langchain::Result<Option<String>> {
        self.0.read(&self.real_path(path)?, run).await
    }
    async fn write(
        &self,
        path: &VirtualPath,
        content: String,
        replace: bool,
        run: Run<'_>,
    ) -> langchain::Result<langchain::agents::AgentUpdate> {
        self.0.write(&self.real_path(path)?, content, replace, run).await
    }
    async fn delete(
        &self,
        path: &VirtualPath,
        run: Run<'_>,
    ) -> langchain::Result<langchain::agents::AgentUpdate> {
        self.0.delete(&self.real_path(path)?, run).await
    }
    fn real_path(&self, path: &VirtualPath) -> langchain::Result<VirtualPath> {
        match path.as_str() {
            "/alias" => VirtualPath::parse("/k/secret"),
            "/broken" => Err(langchain::Error::Tool("a loop".into())),
            _ => Ok(path.clone()),
        }
    }
}

#[tokio::test]
async fn permissions_apply_to_the_name_a_path_resolves_to_like_python() {
    let dir = TempDir::new();
    std::fs::create_dir_all(dir.0.join("k")).unwrap();
    std::fs::write(dir.0.join("k/secret"), "hunter2").unwrap();
    std::fs::write(dir.0.join("open"), "x").unwrap();
    let aliased = || Arc::new(Aliased(FilesystemBackend::new(&dir.0).unwrap()));
    let deny = Permissions::new([Permission::new(
        Access::Deny,
        &[Operation::Read, Operation::Write],
        ["/k/**"],
    )])
    .unwrap();
    let read = |path: &str| ("read_file", json!({"file_path": path}));
    let found = steps(
        aliased(),
        deny,
        &[
            read("/alias"),
            ("write_file", json!({"file_path": "/alias", "content": "y"})),
            ("delete", json!({"file_path": "/alias"})),
            read("/broken"),
            ("ls", json!({"path": "/k"})),
        ],
    )
    .await;
    // Python's `_resolved_permission_error` and `_delete_permission_error`.
    assert_eq!(found[0], "! Error: permission denied for read on /alias (resolves to /k/secret)");
    assert_eq!(found[1], "! Error: permission denied for write on /alias (resolves to /k/secret)");
    assert_eq!(found[2], "! Error: permission denied for write on /alias (resolves to /k/secret)");
    assert_eq!(found[3], "! Error: cannot resolve /broken");
    assert_eq!(found[4], "no files");
    assert_eq!(std::fs::read_to_string(dir.0.join("k/secret")).unwrap(), "hunter2");

    // Python's `_candidate_paths`: a call asks when either name asks, and
    // not when one is denied or the path cannot be resolved.
    let rules = Permissions::new([
        Permission::new(Access::Deny, &[Operation::Read], ["/k/deny"]),
        Permission::new(Access::Ask, &[Operation::Read], ["/k/**"]),
    ])
    .unwrap();
    let script = vec![
        calls(&[read("/open")]),
        calls(&[read("/broken")]),
        calls(&[read("/alias")]),
        calls(&[("ls", json!({"path": "/alias"}))]),
        says("done"),
    ];
    let agent = create_deep_agent(fake(script))
        .backend(aliased())
        .permissions(rules)
        .approve_by_interrupt()
        .checkpointer(Arc::new(langgraph::InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let mut outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    let mut paused = Vec::new();
    while let [(id, request)] = &outcome.approvals()[..] {
        let action = &request.action_requests[0];
        paused.push((action.name.clone(), action.args.clone()));
        let approve = langchain::agents::Decision::Approve;
        outcome = agent.decide([(id.clone(), vec![approve])], &thread).await.unwrap();
    }
    assert_eq!(
        paused,
        [
            ("read_file".to_owned(), json!({"file_path": "/alias"})),
            ("ls".to_owned(), json!({"path": "/alias"})),
        ]
    );
    assert_eq!(self::results(outcome.messages())[2], "     1\thunter2\n");
}

#[cfg(unix)]
#[tokio::test]
async fn links_in_a_directory_cannot_be_resolved() {
    let dir = TempDir::new();
    std::fs::create_dir_all(dir.0.join("k")).unwrap();
    std::fs::write(dir.0.join("k/secret"), "hunter2").unwrap();
    std::os::unix::fs::symlink(dir.0.join("k/secret"), dir.0.join("link")).unwrap();
    let rules =
        Permissions::new([Permission::new(Access::Ask, &[Operation::Read], ["/k/**"])]).unwrap();
    // Links are refused by `FilesystemBackend`, so the path has no other
    // name to check: the call does not ask and fails.
    let found = steps(
        Arc::new(FilesystemBackend::new(&dir.0).unwrap()),
        rules,
        &[("read_file", json!({"file_path": "/link"}))],
    )
    .await;
    assert_eq!(found, ["! Error: cannot resolve /link"]);
}
