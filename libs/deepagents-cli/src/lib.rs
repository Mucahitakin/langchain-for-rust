//! Deep Agents Code (`dcode`), the Deep Agents command line, ported from
//! Python's `deepagents-code` package.
//!
//! What is here: the argument parser and help screens, the profile layout
//! (`~/.deepagents` or `DEEPAGENTS_HOME`), `config.toml` model and thread
//! settings, model selection (`provider:model`, provider detection,
//! credential checks), the agent setup of `create_cli_agent` (local shell or
//! file tools, `AGENTS.md` memory, skills directories, approvals or the
//! headless shell allow-list, threads in `.state/sessions.db`),
//! non-interactive runs (`-n`), `agents list|reset`, `threads list|delete`,
//! a line-based interactive session, and `--acp`.
#![deny(missing_docs)]

pub mod agent;
pub mod approvals;
pub mod argparse;
pub mod args;
pub mod ask_user;
pub mod auth;
pub mod auth_ui;
pub mod auto_mode;
pub mod btw;
pub mod btw_cost;
pub mod cli;
pub mod cold_cache;
pub mod commands;
pub mod completion;
pub mod config;
pub mod config_cmd;
pub mod configurable_model;
pub mod configuration;
pub mod context_doctor;
pub mod cost_tracking;
pub mod doctor;
pub mod dotenv;
pub mod env;
pub mod fetch;
pub mod glyphs;
pub mod goal;
pub mod headless;
pub mod help;
pub mod hooks;
pub mod interactive;
pub mod interpreter;
pub mod mcp;
pub mod memory_guard;
pub mod model;
pub mod model_retry;
pub mod notifications;
pub mod offload;
pub mod offload_operation;
pub mod openai_codex;
pub mod optional_tools;
pub mod output;
pub mod paths;
pub mod plugin;
pub mod plugin_manager;
pub mod pricing;
pub mod prompt;
pub mod reasoning_effort;
pub mod reload;
pub mod resume_policy;
pub mod rubric;
pub mod sandbox;
pub mod session_stats;
pub mod shell;
pub mod skills;
pub mod skills_cmd;
pub mod stream;
pub mod subagents;
pub mod summarization;
pub mod thread_names;
pub mod thread_ownership;
pub mod threads;
pub mod tools;
pub mod tools_cmd;
pub mod tui;
pub mod update;

pub use cli::{Cli, Stdin, VERSION};

/// The stack of the thread the binaries run on, and of tokio's workers:
/// unoptimized builds of the agent graph nest deeper than a default
/// thread's stack.
pub const MAIN_STACK_SIZE: usize = 64 * 1024 * 1024;

/// Runs [`cli_main`] on a thread with [`MAIN_STACK_SIZE`] of stack and a
/// multi-threaded tokio runtime, for the binaries.
///
/// # Errors
///
/// When the thread or runtime cannot start, or [`cli_main`] fails.
pub fn run_main(prog: &'static str) -> Result<i32, String> {
    let thread = std::thread::Builder::new()
        .name("main".into())
        .stack_size(MAIN_STACK_SIZE)
        .spawn(move || {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .thread_stack_size(MAIN_STACK_SIZE)
                .build()
                .map_err(|e| e.to_string())?
                .block_on(cli_main(prog))
        })
        .map_err(|e| e.to_string())?;
    thread.join().map_err(|_| "the main thread panicked".to_owned())?
}

/// Runs the command line of this process, for the binaries.
///
/// # Errors
///
/// When the working directory cannot be read.
pub async fn cli_main(prog: &str) -> Result<i32, String> {
    use std::io::{IsTerminal, Read};

    let cli = Cli::from_process(prog)?;
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let acp = argv.iter().any(|a| a == "--acp");
    let stdin = if acp || std::io::stdin().is_terminal() {
        Stdin::Terminal
    } else {
        let mut bytes = Vec::new();
        let limit = u64::try_from(cli::MAX_STDIN_BYTES + 1).unwrap_or(u64::MAX);
        match std::io::stdin().take(limit).read_to_end(&mut bytes) {
            Ok(_) if bytes.len() > cli::MAX_STDIN_BYTES => Stdin::TooLarge,
            Ok(_) => String::from_utf8(bytes).map_or(Stdin::Invalid, Stdin::Piped),
            Err(_) => Stdin::Invalid,
        }
    };
    let quiet = false;
    let mut io = stream::Io::std(quiet);
    let input = tokio::io::BufReader::new(tokio::io::stdin());
    Ok(cli.run(&argv, stdin, &mut io, input, None).await)
}
