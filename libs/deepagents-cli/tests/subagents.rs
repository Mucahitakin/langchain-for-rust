//! Custom subagents from `agents/{name}/AGENTS.md`, Python's
//! `subagents.py`.
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use deepagents_cli::subagents::{list_subagents, parse_subagent_file, project_agents_dir};

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dcode-subagents-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn define(dir: &Path, folder: &str, content: &str) {
    std::fs::create_dir_all(dir.join(folder)).unwrap();
    std::fs::write(dir.join(folder).join("AGENTS.md"), content).unwrap();
}

#[test]
fn frontmatter_is_parsed_like_python() {
    let dir = temp_dir("parse");
    let file = dir.join("a.md");
    std::fs::write(
        &file,
        "---\ndescription: \"  Research things \"\nmodel: openai:gpt-5.5\n---\n\n  You research.\n\n",
    )
    .unwrap();
    let parsed = parse_subagent_file(&file, Some("researcher")).unwrap();
    assert_eq!(parsed.name, "researcher");
    assert_eq!(parsed.description, "Research things");
    assert_eq!(parsed.system_prompt, "You research.");
    assert_eq!(parsed.model.as_deref(), Some("openai:gpt-5.5"));

    for bad in [
        "no frontmatter",
        "---\n- a list\n---\nbody",
        "---\nname: \"  \"\ndescription: d\n---\nbody",
        "---\ndescription: 3\n---\nbody",
        "---\ndescription: d\nmodel: [x]\n---\nbody",
        "---\ndescription: [unclosed\n---\nbody",
    ] {
        std::fs::write(&file, bad).unwrap();
        assert!(parse_subagent_file(&file, Some("x")).is_none(), "{bad}");
    }
    std::fs::write(&file, "---\nname: explicit\ndescription: d\n---").unwrap();
    let parsed = parse_subagent_file(&file, Some("x")).unwrap();
    assert_eq!((parsed.name.as_str(), parsed.system_prompt.as_str()), ("explicit", ""));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn project_subagents_override_user_ones() {
    let root = temp_dir("list");
    let user = root.join("user");
    let project = root.join("project");
    define(&user, "shared", "---\ndescription: user version\n---\nU");
    define(&user, "only-user", "---\ndescription: mine\n---\nM");
    define(&project, "shared", "---\ndescription: project version\n---\nP");
    std::fs::write(user.join("stray.md"), "---\ndescription: d\n---\n").unwrap();
    std::fs::create_dir_all(user.join("empty")).unwrap();
    std::fs::write(user.join("empty").join("agent.md"), "x").unwrap();

    let all = list_subagents(Some(&user), Some(&project));
    let mut names: Vec<(&str, &str, &str)> =
        all.iter().map(|s| (s.name.as_str(), s.description.as_str(), s.source.as_str())).collect();
    names.sort_unstable();
    assert_eq!(
        names,
        vec![("only-user", "mine", "user"), ("shared", "project version", "project")]
    );
    assert!(list_subagents(Some(&root.join("missing")), None).is_empty());
    assert_eq!(
        project_agents_dir(Some(Path::new("/p"))),
        Some(Path::new("/p").join(".deepagents").join("agents"))
    );
    let _ = std::fs::remove_dir_all(&root);
}
