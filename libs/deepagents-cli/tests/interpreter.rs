//! The JS interpreter flags and `--allow-fs-tools`: Python's messages and
//! exit codes (recorded from the Python implementation), the resolver-backed
//! enablement under a sandbox, the PTC allow-list, and agents built with
//! `js_eval` and a restricted `FilesystemMiddleware` on fake models.
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;
use std::sync::Arc;

use deepagents::backends::FilesystemBackend;
use deepagents::create_deep_agent;
use deepagents_cli::args::{Namespace, parse_args};
use deepagents_cli::configuration::{
    CLI_RANK, ConfigSources, MANAGED_RANK, Resolver, TomlSnapshot, parse_toml,
};
use deepagents_cli::env::Env;
use deepagents_cli::interpreter::*;
use langchain::testing::FakeChatModel;
use langchain::{AiMessage, ContentBlock, Message, ToolCall};
use serde_json::{Value, json};

fn ns(argv: &[&str]) -> Namespace {
    let argv: Vec<String> = argv.iter().map(|s| (*s).to_owned()).collect();
    parse_args(&argv).ok().unwrap().main
}

fn resolver<'a>(
    env: &'a Env,
    cli: Option<&'a Namespace>,
    managed: &str,
    user: &str,
) -> Resolver<'a> {
    Resolver::new(ConfigSources {
        managed: TomlSnapshot::from_table("managed config", parse_toml(managed).unwrap()),
        user: TomlSnapshot::from_table("config.toml", parse_toml(user).unwrap()),
        env,
        cli,
        cwd: PathBuf::from("."),
        state_dir: None,
    })
}

fn fs_flag(raw: &str) -> (Result<Option<Vec<String>>, i32>, String) {
    let mut err = Vec::new();
    let result = parse_allow_fs_tools_flag(Some(raw), &mut err);
    (result, String::from_utf8(err).unwrap())
}

fn tools_flag(raw: &str) -> (Result<Option<Ptc>, i32>, String) {
    let mut err = Vec::new();
    let result = parse_interpreter_tools_flag(Some(raw), &mut err);
    (result, String::from_utf8(err).unwrap())
}

#[test]
fn allow_fs_tools_matches_python() {
    let usage = "Error: --allow-fs-tools requires a value: 'all', or a comma-separated list of filesystem \
                 tool names.\n";
    assert_eq!(fs_flag(""), (Err(2), usage.to_owned()));
    assert_eq!(fs_flag("  "), (Err(2), usage.to_owned()));
    assert_eq!(fs_flag("all"), (Ok(None), String::new()));
    assert_eq!(fs_flag("ALL"), (Ok(None), String::new()));
    assert_eq!(
        fs_flag(",,"),
        (
            Err(2),
            "Error: --allow-fs-tools list must contain at least one non-empty tool name.\n".into()
        )
    );
    assert_eq!(
        fs_flag("read_file,all"),
        (
            Err(2),
            "Error: --allow-fs-tools 'all' cannot be combined with other tool names; pass 'all' on its own.\n"
                .into()
        )
    );
    assert_eq!(
        fs_flag("ls,foo,Bar"),
        (
            Err(2),
            "Error: --allow-fs-tools has unknown tool name(s): foo, bar. Valid names: delete, edit_file, \
             execute, glob, grep, ls, read_file, write_file.\n"
                .into()
        )
    );
    assert_eq!(
        fs_flag("ls,glob"),
        (
            Err(2),
            "Error: --allow-fs-tools list must include 'read_file'; it is required by FilesystemMiddleware.\n"
                .into()
        )
    );
    assert_eq!(
        fs_flag(" READ_FILE , ls ,"),
        (Ok(Some(vec!["read_file".into(), "ls".into()])), String::new())
    );
    let mut err = Vec::new();
    assert_eq!(parse_allow_fs_tools_flag(None, &mut err), Ok(None));
}

#[test]
fn interpreter_tools_flag_matches_python() {
    let usage = "Error: --interpreter-tools requires a value: 'safe', 'all', or a comma-separated list of tool names.\n";
    assert_eq!(tools_flag(""), (Err(2), usage.to_owned()));
    assert_eq!(tools_flag(" "), (Err(2), usage.to_owned()));
    assert_eq!(tools_flag("safe"), (Ok(Some(Ptc::Safe)), String::new()));
    assert_eq!(tools_flag("ALL"), (Ok(Some(Ptc::All)), String::new()));
    assert_eq!(
        tools_flag(","),
        (
            Err(2),
            "Error: --interpreter-tools list must contain at least one non-empty tool name.\n"
                .into()
        )
    );
    assert_eq!(
        tools_flag("safe,task"),
        (Ok(Some(Ptc::Names(vec!["safe".into(), "task".into()]))), String::new())
    );
    assert_eq!(
        tools_flag("a,All"),
        (
            Err(2),
            "Error: --interpreter-tools 'all' cannot be combined with other tools; use 'all' on its own or list \
             explicit tool names (optionally with the 'safe' preset).\n"
                .into()
        )
    );
    assert_eq!(
        tools_flag(" x , y "),
        (Ok(Some(Ptc::Names(vec!["x".into(), "y".into()]))), String::new())
    );
}

#[test]
fn sandbox_conflict_texts_match_python() {
    assert_eq!(
        interpreter_sandbox_conflict("daytona", MANAGED_RANK),
        "the JS interpreter is not supported with the daytona sandbox in this release. Managed policy \
         requires the JS interpreter, so this sandbox cannot be used. Drop --sandbox or ask your \
         administrator to unset interpreter.enable_interpreter."
    );
    assert_eq!(
        interpreter_sandbox_conflict("modal", CLI_RANK),
        "the JS interpreter is not supported with the modal sandbox in this release. Drop --sandbox or \
         drop --interpreter."
    );
}

#[test]
fn suppression_matches_python() {
    let cases = [
        (None, "modal", true, true),
        (Some(false), "modal", true, false),
        (None, "none", true, false),
        (None, "", true, false),
        (None, "modal", false, false),
        (Some(true), "modal", true, false),
    ];
    for (flag, sandbox, default, expected) in cases {
        assert_eq!(interpreter_suppressed_by_sandbox(flag, Some(sandbox), default), expected);
    }
    assert!(!interpreter_suppressed_by_sandbox(None, None, true));
}

fn enabled(
    argv: &[&str],
    managed: &str,
    user: &str,
    sandbox: Option<&str>,
    strict: bool,
) -> (Result<bool, i32>, String, String) {
    let env = Env::default();
    let cli = ns(argv);
    let resolver = resolver(&env, Some(&cli), managed, user);
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let result = resolve_interpreter_enabled(&resolver, sandbox, strict, &mut out, &mut err, 300);
    (result, String::from_utf8(out).unwrap(), String::from_utf8(err).unwrap())
}

#[test]
fn interpreter_is_on_by_default_and_off_under_a_sandbox() {
    assert_eq!(enabled(&[], "", "", None, true).0, Ok(true));
    assert_eq!(enabled(&[], "", "", Some("none"), true).0, Ok(true));
    // A remote sandbox outranks the default and config.toml.
    assert_eq!(enabled(&[], "", "", Some("modal"), true).0, Ok(false));
    assert_eq!(
        enabled(&[], "", "[interpreter]\nenable_interpreter = true\n", Some("modal"), true).0,
        Ok(false)
    );
    assert_eq!(
        enabled(&[], "", "[interpreter]\nenable_interpreter = false\n", None, true).0,
        Ok(false)
    );
    assert_eq!(enabled(&["--no-interpreter"], "", "", None, true).0, Ok(false));
    assert_eq!(enabled(&["--no-interpreter"], "", "", Some("modal"), true).0, Ok(false));
}

#[test]
fn an_enabling_flag_or_policy_conflicts_with_a_sandbox() {
    let (result, out, err) = enabled(&["--interpreter"], "", "", Some("modal"), true);
    assert_eq!(result, Err(1));
    assert_eq!(
        out,
        "Error: the JS interpreter is not supported with the modal sandbox in this release. Drop --sandbox or \
         drop --interpreter.\n"
    );
    assert_eq!(err, "");

    let (result, out, err) = enabled(&["--interpreter"], "", "", Some("modal"), false);
    assert_eq!(result, Ok(false));
    assert_eq!(out, "");
    assert_eq!(
        err,
        "Warning: the JS interpreter is not supported with the modal sandbox in this release. Drop --sandbox \
         or drop --interpreter.\n"
    );

    let managed = "[interpreter]\nenable_interpreter = true\n";
    let (result, out, _) = enabled(&[], managed, "", Some("daytona"), true);
    assert_eq!(result, Err(1));
    assert!(out.contains("Managed policy requires the JS interpreter"), "{out}");
    // Managed policy outranks the flag.
    let (result, _, _) = enabled(&["--no-interpreter"], managed, "", None, true);
    assert_eq!(result, Ok(true));
}

#[test]
fn headless_warnings_match_python() {
    let env = Env::default();
    let cli = ns(&[]);
    let resolver = resolver(&env, Some(&cli), "", "");
    let mut err = Vec::new();
    warn_if_interpreter_disabled_by_sandbox(&resolver, None, Some("modal"), &mut err, 80);
    // Rich wraps the console line at the width.
    assert_eq!(
        String::from_utf8(err).unwrap(),
        "Warning: JS interpreter (`js_eval`) is unavailable under a remote sandbox; it \nruns in local mode \
         only.\n"
    );
    let mut err = Vec::new();
    warn_if_interpreter_disabled_by_sandbox(&resolver, Some(false), Some("modal"), &mut err, 80);
    warn_if_interpreter_disabled_by_sandbox(&resolver, None, None, &mut err, 80);
    assert!(err.is_empty());

    let mut err = Vec::new();
    warn_if_interpreter_tools_without_interpreter(Some("safe"), false, &mut err, 80);
    assert_eq!(
        String::from_utf8(err).unwrap(),
        "Warning: --interpreter-tools has no effect when the interpreter is disabled.\n"
    );
    let mut err = Vec::new();
    warn_if_interpreter_tools_without_interpreter(Some("safe"), true, &mut err, 80);
    warn_if_interpreter_tools_without_interpreter(None, false, &mut err, 80);
    assert!(err.is_empty());
}

#[test]
fn interpreter_config_reads_the_resolver() {
    let env = Env::default();
    let mut err = Vec::new();
    let r = resolver(&env, None, "", "");
    assert_eq!(
        InterpreterConfig::from_resolver(&r, None, false, &mut err),
        InterpreterConfig::default()
    );

    let user = "[interpreter]\ntimeout_seconds = 2.5\nmemory_limit_mb = 8\nmax_ptc_calls = 3\n\
                max_result_chars = 100\nptc = [\"ls\"]\nptc_acknowledge_unsafe = true\n";
    let r = resolver(&env, None, "", user);
    let config = InterpreterConfig::from_resolver(&r, Some(Ptc::All), false, &mut err);
    assert_eq!(
        config,
        InterpreterConfig {
            timeout_seconds: 2.5,
            memory_limit_mb: 8,
            max_ptc_calls: 3,
            max_result_chars: 100,
            ptc: Ptc::All,
            ptc_acknowledge_unsafe: true,
        }
    );
    // A managed allow-list drops the invocation's.
    let r = resolver(&env, None, "[interpreter]\nptc = \"safe\"\n", "");
    let config = InterpreterConfig::from_resolver(&r, Some(Ptc::All), true, &mut err);
    assert_eq!((config.ptc, config.ptc_acknowledge_unsafe), (Ptc::Safe, true));
    let r = resolver(&env, None, "[interpreter]\nptc_acknowledge_unsafe = false\n", "");
    let config = InterpreterConfig::from_resolver(&r, None, true, &mut err);
    assert!(!config.ptc_acknowledge_unsafe);
}

#[test]
fn ptc_resolution_matches_python() {
    let names = |list: &[&str]| list.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
    assert_eq!(resolve_ptc_option(&Ptc::Disabled, &[], false, false), Ok(None));
    assert_eq!(
        resolve_ptc_option(&Ptc::Safe, &[], false, false),
        Ok(Some(names(&["glob", "grep", "read_file"])))
    );
    assert_eq!(
        resolve_ptc_option(&Ptc::All, &names(&["b", "a"]), false, false),
        Err("interpreter_ptc='all' exposes every host tool to PTC calls that bypass HITL approval. Set \
             interpreter_ptc_acknowledge_unsafe=True (or use auto_approve=True) to opt in."
            .into())
    );
    assert_eq!(
        resolve_ptc_option(&Ptc::All, &names(&["b", "a"]), true, false),
        Ok(Some(names(&["a", "b"])))
    );
    assert_eq!(
        resolve_ptc_option(&Ptc::All, &names(&["x", "execute"]), false, true),
        Ok(Some(names(&["execute", "x"])))
    );
    assert_eq!(
        resolve_ptc_option(
            &Ptc::Names(names(&["task", "safe", "grep", "task"])),
            &[],
            false,
            false
        ),
        Ok(Some(names(&["task", "glob", "grep", "read_file"])))
    );
    assert_eq!(
        resolve_ptc_option(&Ptc::Names(names(&["x", "ALL"])), &[], false, false),
        Err("interpreter_ptc list entries cannot include 'all'; use 'all' as a standalone value or list \
             explicit tool names (optionally with the 'safe' preset)."
            .into())
    );
    assert_eq!(resolve_ptc_option(&Ptc::Names(Vec::new()), &[], false, false), Ok(None));
}

#[test]
fn fs_tool_guidance_matches_python() {
    let both = "IMPORTANT: Use specialized tools instead of shell commands:\n\n- `edit_file` over `sed`/`awk`\n- \
                `write_file` over `echo`/heredoc";
    assert_eq!(build_fs_tool_prompt_guidance(None), both);
    let list = |l: &[&str]| l.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
    assert_eq!(build_fs_tool_prompt_guidance(Some(&list(&["read_file", "ls"]))), "");
    assert_eq!(
        build_fs_tool_prompt_guidance(Some(&list(&["read_file", "edit_file"]))),
        "IMPORTANT: Use specialized tools instead of shell commands:\n\n- `edit_file` over `sed`/`awk`"
    );
    assert_eq!(
        build_fs_tool_prompt_guidance(Some(&list(&["write_file", "read_file", "edit_file"]))),
        both
    );
}

#[test]
fn sandbox_and_settings_are_checked() {
    assert!(check_interpreter_sandbox(true, false).is_ok());
    assert!(check_interpreter_sandbox(false, true).is_ok());
    assert_eq!(
        check_interpreter_sandbox(true, true),
        Err("enable_interpreter=True is not supported with a remote sandbox in this release. Disable the \
             sandbox or unset enable_interpreter."
            .into())
    );
    let bad = InterpreterConfig { timeout_seconds: 0.0, ..InterpreterConfig::default() };
    assert_eq!(
        code_interpreter_middleware(&bad, None).err().unwrap(),
        "`timeout` must be > 0 or None"
    );
    let bad = InterpreterConfig { max_ptc_calls: 0, ..InterpreterConfig::default() };
    assert_eq!(
        code_interpreter_middleware(&bad, None).err().unwrap(),
        "`max_ptc_calls` must be >= 1 or None"
    );
}

fn call(name: &str, args: Value) -> langchain::Result<AiMessage> {
    Ok(AiMessage {
        content: vec![ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: "c0".into(),
            name: name.into(),
            args,
        })],
        ..Default::default()
    })
}

fn tool_results(messages: &[Message]) -> Vec<String> {
    messages
        .iter()
        .filter_map(|m| match m {
            Message::Tool(result) => Some(result.content.clone()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn the_agent_gets_js_eval() {
    let model = Arc::new(FakeChatModel::new(vec![
        call("js_eval", json!({"code": "6 * 7"})),
        Ok(AiMessage::new("done")),
    ]));
    let config = InterpreterConfig::default();
    let ptc = resolve_ptc_option(&config.ptc, &[], false, false).unwrap();
    let agent = create_deep_agent(model.clone())
        .middleware(code_interpreter_middleware(&config, ptc).unwrap())
        .build()
        .unwrap();
    let outcome = agent.run("compute").await.unwrap();
    let results = tool_results(outcome.messages());
    assert!(results[0].contains("42"), "{results:?}");
    let request = &model.requests()[0];
    assert!(request.tools.iter().any(|tool| tool.name == "js_eval"));
}

#[tokio::test]
async fn allow_fs_tools_restricts_the_file_tools() {
    let dir = std::env::temp_dir().join(format!("dcode-fs-tools-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("a.txt"), "hello").unwrap();
    let backend: Arc<dyn deepagents::Backend> =
        Arc::new(FilesystemBackend::new(&dir).unwrap().with_virtual_mode(true));
    let model = Arc::new(FakeChatModel::new(vec![
        call("task", json!({"subagent_type": "general-purpose", "description": "write b"})),
        Ok(AiMessage::new("sub done")),
        Ok(AiMessage::new("done")),
    ]));
    let allowed = vec!["read_file".to_owned(), "ls".to_owned()];
    let descriptions = harness_tool_descriptions(model.as_ref());
    let agent = create_deep_agent(model.clone())
        .backend(Arc::clone(&backend))
        .backend_middleware(move |backend| {
            Arc::new(restricted_filesystem(backend, &allowed, &descriptions))
        })
        .build()
        .unwrap();
    let outcome = agent.run("write").await.unwrap();
    assert_eq!(tool_results(outcome.messages()), ["sub done"]);
    let requests = model.requests();
    // The main agent, then the general-purpose subagent: both restricted.
    for request in &requests[..2] {
        let names: Vec<String> = request.tools.iter().map(|t| t.name.clone()).collect();
        assert!(
            names.contains(&"read_file".to_owned()) && names.contains(&"ls".to_owned()),
            "{names:?}"
        );
        for hidden in ["write_file", "edit_file", "glob", "grep", "delete", "execute"] {
            assert!(!names.contains(&hidden.to_owned()), "{hidden} in {names:?}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
