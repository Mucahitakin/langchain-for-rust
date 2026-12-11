//! `dcode skills`: create, list, info, delete and trust, against temporary
//! profiles, with the texts and JSON of Python's `skills/commands.py`.
#![allow(clippy::unwrap_used)]

use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use deepagents_cli::env::Env;
use deepagents_cli::model::ModelFactory;
use deepagents_cli::paths::Paths;
use deepagents_cli::skills::invocation::{
    build_skill_invocation_envelope, normalize_skill_name, pinned_skill_body,
};
use deepagents_cli::skills::load::{SkillDirs, list_skills};
use deepagents_cli::skills::trust::TrustStore;
use deepagents_cli::stream::Io;
use deepagents_cli::{Cli, Stdin};
use serde_json::{Value, json};

#[derive(Clone, Default)]
struct Buffer(Arc<Mutex<Vec<u8>>>);

impl Write for Buffer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Buffer {
    fn text(&self) -> String {
        String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
    }
}

struct Sandbox {
    root: PathBuf,
}

impl Sandbox {
    fn new(name: &str) -> Self {
        let nanos =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir()
            .join(format!("dcode-skills-{name}-{:x}{nanos:x}", std::process::id()));
        std::fs::create_dir_all(root.join("home")).unwrap();
        std::fs::create_dir_all(root.join("project")).unwrap();
        let root = dunce::canonicalize(&root).unwrap();
        Self { root }
    }

    fn home(&self) -> PathBuf {
        self.root.join("home")
    }

    fn project(&self) -> PathBuf {
        self.root.join("project")
    }

    fn env(&self) -> Env {
        let home = self.home().display().to_string();
        Env::from_pairs([
            ("HOME", home.clone()),
            ("USERPROFILE", home),
            ("DEEPAGENTS_CODE_UI_CHARSET_MODE", "ascii".into()),
        ])
    }

    fn cli(&self) -> Cli {
        let factory: ModelFactory = Arc::new(|_| Err("no model".into()));
        Cli {
            env: self.env(),
            cwd: self.project(),
            model_factory: factory,
            prog: "dcode".into(),
            stdout_is_terminal: false,
        }
    }

    fn paths(&self) -> Paths {
        Paths::resolve(&self.env()).unwrap()
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

async fn run(cli: &Cli, argv: &[&str], stdin: Stdin) -> (i32, String, String) {
    let (out, err) = (Buffer::default(), Buffer::default());
    let mut io = Io { stdout: Box::new(out.clone()), stderr: Box::new(err.clone()), quiet: false };
    let argv: Vec<String> = argv.iter().map(|s| (*s).to_owned()).collect();
    let reader = tokio::io::BufReader::new(std::io::Cursor::new(Vec::new()));
    let code = cli.run(&argv, stdin, &mut io, reader, None).await;
    (code, out.text(), err.text())
}

fn data(out: &str) -> Value {
    let envelope: Value = serde_json::from_str(out.trim()).unwrap();
    envelope["data"].clone()
}

#[tokio::test]
async fn create_list_info_delete() {
    let sandbox = Sandbox::new("crud");
    let cli = sandbox.cli();
    let skills_dir = sandbox.home().join(".deepagents").join("agent").join("skills");

    let (code, out, _) = run(&cli, &["skills", "create", "my-skill"], Stdin::Terminal).await;
    assert_eq!(code, 0);
    let skill_md = skills_dir.join("my-skill").join("SKILL.md");
    let sep = std::path::MAIN_SEPARATOR;
    assert!(out.starts_with("\n[OK] Skill 'my-skill' created successfully!\n"), "{out}");
    assert!(
        out.contains(&format!("Location: ~{sep}.deepagents{sep}agent{sep}skills{sep}my-skill\n\n"))
    );
    let template = std::fs::read_to_string(&skill_md).unwrap();
    assert!(template.starts_with("---\nname: my-skill\ndescription: \"TODO: Explain"));
    assert!(template.contains("\n# My Skill\n"));

    let (code, out, _) = run(&cli, &["skills", "create", "my-skill"], Stdin::Terminal).await;
    assert_eq!(code, 0);
    assert_eq!(
        out,
        format!("Skill 'my-skill' already exists at {}\n", skills_dir.join("my-skill").display())
    );
    let (_, out, _) = run(&cli, &["skills", "create", "my-skill", "--json"], Stdin::Terminal).await;
    assert_eq!(
        data(&out),
        json!({"name": "my-skill", "path": skills_dir.join("my-skill").display().to_string(),
               "project": false, "already_existed": true})
    );

    let (code, out, _) = run(&cli, &["skills", "create", "Bad_Name"], Stdin::Terminal).await;
    assert_eq!(code, 1);
    assert_eq!(
        out,
        "Error: Invalid skill name: must be lowercase alphanumeric with single hyphens only\n\
         Per Agent Skills spec: names must be lowercase alphanumeric with hyphens only.\n\
         Examples: web-research, code-review, data-analysis\n"
    );
    let (code, out, _) =
        run(&cli, &["skills", "list", "--agent", "bad name"], Stdin::Terminal).await;
    assert_eq!(code, 1);
    assert_eq!(
        out,
        "Error: Invalid agent name: must be lowercase alphanumeric with single hyphens only\n\
         Agent names must only contain letters, numbers, hyphens, and underscores.\n"
    );

    // JSON: built-in skills first, then the user skill, in Python's key order.
    let (code, out, _) = run(&cli, &["skills", "list", "--json"], Stdin::Terminal).await;
    assert_eq!(code, 0);
    let list = data(&out);
    let names: Vec<&str> =
        list.as_array().unwrap().iter().map(|s| s["name"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        [
            "deepagents-plugin-discovery",
            "deepagents-thread-inspector",
            "remember",
            "skill-creator",
            "my-skill"
        ]
    );
    let mine = &list[4];
    let keys: Vec<&String> = mine.as_object().unwrap().keys().collect();
    assert_eq!(
        keys,
        [
            "name",
            "description",
            "path",
            "metadata",
            "license",
            "compatibility",
            "allowed_tools",
            "source"
        ]
    );
    assert_eq!(mine["source"], "user");
    let posix = skill_md.display().to_string().replace('\\', "/");
    assert_eq!(mine["path"], posix);
    assert_eq!(list[0]["source"], "built-in");
    assert_eq!(list[0]["metadata"]["deepagents-code-version"], deepagents_cli::VERSION);

    let (_, out, _) = run(&cli, &["skills", "list"], Stdin::Terminal).await;
    assert!(out.starts_with("\nAvailable Skills:\n\nUser Skills:\n  - my-skill\n"), "{out}");
    assert!(
        out.contains(&format!(
            "    {}/\n\n    TODO: Explain",
            skills_dir.join("my-skill").display()
        ))
    );
    assert!(out.contains("\n\nBuilt-in Skills:\n  - deepagents-plugin-discovery\n\n    "));

    let (code, out, _) = run(&cli, &["skills", "info", "my-skill"], Stdin::Terminal).await;
    assert_eq!(code, 0);
    assert!(out.starts_with("\nSkill: my-skill (User Skill)\n\n"), "{out}");
    assert!(out.contains("Full SKILL.md Content:\n\n---\nname: my-skill"));
    // Rich markup in the content is rendered: `[TODO: ...]` stays.
    assert!(out.contains("[TODO: 1-2 sentences explaining what this skill enables]"));

    let (code, out, _) = run(&cli, &["skills", "info", "nope"], Stdin::Terminal).await;
    assert_eq!(code, 1);
    assert!(out.starts_with(
        "Error: Skill 'nope' not found.\n\nAvailable skills:\n  - deepagents-plugin-discovery\n"
    ));

    let dir_text = skills_dir.join("my-skill").display().to_string();
    let (code, out, _) =
        run(&cli, &["skills", "delete", "my-skill", "--dry-run"], Stdin::Terminal).await;
    assert_eq!(code, 0);
    assert_eq!(out, format!("Would delete skill 'my-skill' at {dir_text}\nNo changes made.\n"));

    let (code, out, _) =
        run(&cli, &["skills", "delete", "my-skill"], Stdin::Piped("no\n".into())).await;
    assert_eq!(code, 0);
    assert_eq!(
        out,
        format!(
            "\nSkill: my-skill (User Skill)\nLocation: {dir_text}/\nFiles: 1 file(s) will be \
             deleted\n\nAre you sure you want to delete this skill? (y/N) Cancelled.\n"
        )
    );
    let (_, out, _) =
        run(&cli, &["skills", "delete", "my-skill"], Stdin::Piped(String::new())).await;
    assert!(out.ends_with("(y/N) \nCancelled.\n"));
    assert!(skill_md.exists());

    let (code, out, _) =
        run(&cli, &["skills", "delete", "my-skill", "-f", "--json"], Stdin::Terminal).await;
    assert_eq!(code, 0);
    assert_eq!(data(&out), json!({"name": "my-skill", "path": dir_text, "deleted": true}));
    assert!(!skill_md.exists());

    let (code, out, _) = run(&cli, &["skills", "delete", "my-skill"], Stdin::Terminal).await;
    assert_eq!(code, 1);
    assert_eq!(out, "Error: Skill 'my-skill' not found.\n\nAvailable skills:\n");
}

#[tokio::test]
async fn project_skills() {
    let sandbox = Sandbox::new("project");
    let cli = sandbox.cli();
    let (code, out, _) = run(&cli, &["skills", "list", "--project"], Stdin::Terminal).await;
    assert_eq!(code, 0);
    assert_eq!(
        out,
        "Not in a project directory.\nProject skills require a .git directory in the project root.\n"
    );
    let (code, out, _) = run(&cli, &["skills", "create", "x", "--project"], Stdin::Terminal).await;
    assert_eq!(code, 1);
    assert!(out.starts_with("Error: Not in a project directory.\n"));

    std::fs::create_dir_all(sandbox.project().join(".git")).unwrap();
    let (_, out, _) = run(&cli, &["skills", "list", "--project"], Stdin::Terminal).await;
    let dir = sandbox.project().join(".deepagents").join("skills");
    assert_eq!(
        out,
        format!(
            "No project skills found.\nProject skills will be created in {} when you add \
             them.\n\nCreate a project skill:\n  dcode skills create my-skill --project\n",
            dir.display()
        )
    );
    let (code, _, _) =
        run(&cli, &["skills", "create", "proj-skill", "--project"], Stdin::Terminal).await;
    assert_eq!(code, 0);
    let (_, out, _) = run(&cli, &["skills", "list", "--project"], Stdin::Terminal).await;
    assert!(out.starts_with("\nProject Skills:\n\nProject Skills:\n  - proj-skill\n"), "{out}");
    let (_, out, _) = run(&cli, &["skills", "list", "--project", "--json"], Stdin::Terminal).await;
    assert_eq!(data(&out)[0]["source"], "project");
}

#[tokio::test]
async fn trust_commands() {
    let sandbox = Sandbox::new("trust");
    let cli = sandbox.cli();
    let (code, out, _) = run(&cli, &["skills", "trust", "list"], Stdin::Terminal).await;
    assert_eq!(code, 0);
    assert_eq!(
        out,
        "\nNo trusted skill directories.\nDirectories are trusted when you approve a skill that \
         resolves outside the standard skill roots.\n\n"
    );
    let paths = sandbox.paths();
    let env = sandbox.env();
    let cwd = sandbox.project();
    let store = TrustStore::new(&paths, &env, &cwd);
    let target = sandbox.root.join("elsewhere");
    std::fs::create_dir_all(&target).unwrap();
    let target_text = target.display().to_string();
    assert!(store.trust(&target_text));
    let saved: Value = serde_json::from_str(
        &std::fs::read_to_string(paths.state_dir().join("skill_trust.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(saved["version"], 1);
    assert!(saved["dirs"][&target_text]["trusted_at"].as_str().unwrap().ends_with("+00:00"));
    assert!(store.is_trusted(&target_text));
    assert_eq!(store.load_trusted(), vec![target.clone()]);

    let (_, out, _) = run(&cli, &["skills", "trust", "list"], Stdin::Terminal).await;
    assert!(
        out.starts_with(&format!("\nTrusted skill directories:\n\n  {target_text}\n    trusted "))
    );
    let (_, out, _) = run(&cli, &["skills", "trust", "list", "--json"], Stdin::Terminal).await;
    assert_eq!(data(&out)[0]["dir"], target_text);

    let (code, out, _) =
        run(&cli, &["skills", "trust", "revoke", &target_text], Stdin::Terminal).await;
    assert_eq!(code, 0);
    assert_eq!(out, format!("[OK] Revoked trust for: {target_text}\n"));
    let (_, out, _) =
        run(&cli, &["skills", "trust", "revoke", &target_text, "--json"], Stdin::Terminal).await;
    assert_eq!(data(&out), json!({"dir": target_text, "result": "not_found"}));
    let (_, out, _) = run(&cli, &["skills", "trust", "clear"], Stdin::Terminal).await;
    assert_eq!(out, "[OK] Cleared all trusted skill directories.\n");

    std::fs::write(paths.state_dir().join("skill_trust.json"), "{\"version\": 9}").unwrap();
    let (code, out, _) = run(&cli, &["skills", "trust", "list"], Stdin::Terminal).await;
    assert_eq!(code, 1);
    assert!(out.contains(
        "has an unrecognized schema version 9 (this build understands <= 1); refusing to read it"
    ));
    std::fs::write(paths.state_dir().join("skill_trust.json"), "{").unwrap();
    let (_, out, _) = run(&cli, &["skills", "trust", "list"], Stdin::Terminal).await;
    assert_eq!(
        out,
        "Error: Could not read the skill trust store: Expecting property name enclosed in double \
         quotes: line 1 column 2 (char 1)\n"
    );
}

#[test]
fn invocation_helpers() {
    assert_eq!(normalize_skill_name("  Review "), Some("review".into()));
    assert_eq!(normalize_skill_name("  "), None);
    let envelope = build_skill_invocation_envelope("review", "check main.rs");
    assert_eq!(
        envelope.prompt,
        "I'm invoking the skill `review`.\n\n**User request:** check main.rs"
    );
    assert_eq!(
        Value::Object(envelope.additional_kwargs),
        json!({"__skill": {"name": "review", "args": "check main.rs", "pinned": true}})
    );
    assert_eq!(build_skill_invocation_envelope("x", "").prompt, "I'm invoking the skill `x`.");
    assert_eq!(pinned_skill_body("x", Some("---\nname: x\n---\nDo it.\n\n")).unwrap(), "Do it.");
    assert_eq!(
        pinned_skill_body("x", Some("---\nname: x\n---\n  \n")).unwrap_err(),
        "Skill 'x' has no instructions after its frontmatter."
    );
    assert!(pinned_skill_body("x", None).unwrap_err().starts_with("Could not read instructions"));
}

#[test]
fn namespaced_and_ordered_skills() {
    let sandbox = Sandbox::new("namespaced");
    let plugin = sandbox.root.join("plugin-skills");
    let nested = plugin.join("tools").join("review");
    std::fs::create_dir_all(&nested).unwrap();
    std::fs::write(
        nested.join("SKILL.md"),
        "---\nname: review\ndescription: Reviews.\nmetadata:\n  zeta: \"1\"\n  alpha: \"2\"\n---\nBody\n",
    )
    .unwrap();
    let user = sandbox.root.join("user-skills");
    std::fs::create_dir_all(user.join("review")).unwrap();
    std::fs::write(
        user.join("review").join("SKILL.md"),
        "---\nname: review\ndescription: Mine.\n---\nB\n",
    )
    .unwrap();
    let dirs = SkillDirs {
        plugins: vec![(plugin, "Demo@Local".into())],
        user: Some(user),
        ..SkillDirs::default()
    };
    let skills = list_skills(&dirs, &sandbox.project());
    assert_eq!(skills.len(), 2);
    assert_eq!(skills[0].name, "demo@local:tools:review");
    assert_eq!(skills[0].source, "plugin");
    assert_eq!(skills[0].metadata, vec![("zeta".into(), "1".into()), ("alpha".into(), "2".into())]);
    assert_eq!(skills[1].name, "review");
    assert_eq!(skills[1].description, "Mine.");
}
