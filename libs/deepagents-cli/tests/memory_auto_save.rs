//! `memory.auto_save`, Python's `is_memory_auto_save_enabled` and the
//! memory prompt `create_cli_agent` picks from it.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::time::SystemTime;

use deepagents_cli::agent::{CliAgentOptions, create_cli_agent, memory_template};
use deepagents_cli::paths::Paths;
use langchain_core::testing::FakeChatModel;

async fn system_text(interactive: bool, auto_save: bool) -> String {
    let nanos = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos();
    let root = std::env::temp_dir()
        .join(format!("dcode-memory-{interactive}-{auto_save}-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(root.join("project")).unwrap();
    let model = Arc::new(FakeChatModel::new([Ok(langchain_core::AiMessage::new("ok"))]));
    let mut options = CliAgentOptions::new(
        Arc::clone(&model) as Arc<dyn langchain::language_models::ChatModel>,
        "agent",
        Paths::at(root.join("home"), None),
        root.join("project"),
    );
    options.interactive = interactive;
    options.memory_auto_save = auto_save;
    let agent = create_cli_agent(&options).unwrap();
    let _outcome = agent
        .invoke(vec![langchain::Message::human("hi")], &langgraph::RunConfig::default())
        .await
        .unwrap();
    let request = model.requests().into_iter().next().unwrap();
    let text = request.messages.iter().map(langchain::Message::text).collect::<Vec<_>>().join("\n");
    let _ = std::fs::remove_dir_all(&root);
    text
}

/// The compiled agent needs more stack than a test thread has.
fn on_big_stack(test: impl std::future::Future<Output = ()> + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(move || {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(test);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn auto_save_off_uses_the_read_only_memory_prompt() {
    on_big_stack(async {
        check_prompts().await;
    });
}

async fn check_prompts() {
    let off = system_text(true, false).await;
    assert!(off.contains("**Automatic memory saving is disabled:**"), "{off}");
    let on = system_text(true, true).await;
    assert!(!on.contains("Automatic memory saving is disabled"), "{on}");
    let headless = system_text(false, true).await;
    assert!(headless.contains("**Saving durable knowledge:**"), "{headless}");
    let headless_off = system_text(false, false).await;
    assert!(headless_off.contains("Automatic memory saving is disabled"), "{headless_off}");
}

#[test]
fn template_follows_python_selection() {
    let model = Arc::new(FakeChatModel::new([]));
    let mut options = CliAgentOptions::new(
        model as Arc<dyn langchain::language_models::ChatModel>,
        "agent",
        Paths::at(std::env::temp_dir(), None),
        std::env::temp_dir(),
    );
    assert!(memory_template(&options).is_none());
    options.memory_auto_save = false;
    assert_eq!(
        memory_template(&options),
        Some(deepagents_cli::prompt::MEMORY_READONLY_SYSTEM_PROMPT)
    );
}
