//! Harness profiles and the middleware of the default stack.

#![allow(clippy::unwrap_used, clippy::panic)]

mod common;

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use base64::Engine;
use common::*;
use deepagents::backends::FilesystemBackend;
use deepagents::middleware::{Completion, patch_tool_calls};
use deepagents::*;
use langchain::agents::Finish;
use langchain::agents::middleware::{Middleware, ModelRequest, NextModel};
use langchain::{AiMessage, ContentBlock, Message, ToolMessage};
use langgraph::RunConfig;
use serde_json::json;

fn system(request: &langchain::ChatRequest) -> String {
    request.messages[0].text()
}

fn tools(request: &langchain::ChatRequest) -> Vec<String> {
    request.tools.iter().map(|tool| tool.name.clone()).collect()
}

struct Note(&'static str);

#[async_trait]
impl Middleware for Note {
    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> langchain::Result<AiMessage> {
        request.append_system_prompt(self.0);
        next.run(request).await
    }
}

#[tokio::test]
async fn profiles_apply_by_provider_and_model() {
    register_harness_profile(
        "prof-a",
        HarnessProfile {
            system_prompt_suffix: Some("SUFFIX-A".into()),
            excluded_tools: BTreeSet::from(["grep".to_owned()]),
            extra_middleware: vec![Arc::new(Note("EXTRA-A"))],
            general_purpose_subagent: GeneralPurposeSubAgent {
                description: Some("GP-DESCRIPTION".into()),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    register_harness_profile(
        "prof-a:m1",
        HarnessProfile { base_system_prompt: Some("BASE-M1".into()), ..Default::default() },
    )
    .unwrap();
    let model = fake(vec![says("ok")]);
    let wrapped = Arc::new(Wrapped::new(model.clone()).named("prof-a", "m1"));
    let agent = create_deep_agent(wrapped).system("USER").build().unwrap();
    let _ = agent.run("go").await.unwrap();
    let request = &model.requests()[0];
    let prompt = system(request);
    // USER, BASE, SUFFIX as Python assembles them; middleware adds after that.
    assert!(prompt.starts_with("USER\n\nBASE-M1\n\nSUFFIX-A\n\n"), "{prompt}");
    assert!(prompt.trim_end().ends_with("EXTRA-A"), "{prompt}");
    let names = tools(request);
    assert!(names.contains(&"ls".to_owned()) && !names.contains(&"grep".to_owned()));
    let task = request.tools.iter().find(|tool| tool.name == "task").unwrap();
    assert!(task.description.contains("GP-DESCRIPTION"));

    // Another model of the provider gets the provider's profile only.
    let model = fake(vec![says("ok")]);
    let wrapped = Arc::new(Wrapped::new(model.clone()).named("prof-a", "m2"));
    let _ = create_deep_agent(wrapped).build().unwrap().run("go").await.unwrap();
    let prompt = system(&model.requests()[0]);
    assert!(prompt.starts_with("SUFFIX-A\n\n") && !prompt.contains("BASE-M1"), "{prompt}");
}

#[tokio::test]
async fn without_instructions_the_prompt_is_empty_as_in_python() {
    let model = fake(vec![says("ok")]);
    let _ = create_deep_agent(model.clone()).build().unwrap().run("go").await.unwrap();
    let request = &model.requests()[0];
    // Python's `create_agent(system_prompt="")` sends `SystemMessage(content="")`.
    assert!(
        matches!(&request.messages[0], Message::System { content, .. } if content.is_empty()),
        "{:?}",
        request.messages[0]
    );

    let model = fake(vec![says("ok")]);
    let agent = create_deep_agent(model.clone()).system("Be brief.").build().unwrap();
    let _ = agent.run("go").await.unwrap();
    assert_eq!(system(&model.requests()[0]), "Be brief.");
}

#[tokio::test]
async fn subagents_get_the_profile_prompts_over_their_own() {
    register_harness_profile(
        "prof-sub",
        HarnessProfile {
            base_system_prompt: Some("BASE-S".into()),
            system_prompt_suffix: Some("SUFFIX-S".into()),
            ..Default::default()
        },
    )
    .unwrap();
    let task = |to: &str| calls(&[("task", json!({"subagent_type": to, "description": "x"}))]);
    let model =
        fake(vec![task("general-purpose"), says("gp"), task("helper"), says("h"), says("ok")]);
    let wrapped = Arc::new(Wrapped::new(model.clone()).named("prof-sub", "m"));
    let helper = SubAgent::new("helper", "Helps.", "OWN");
    let agent = create_deep_agent(wrapped).subagent(helper).build().unwrap();
    let _ = agent.run("go").await.unwrap();
    let requests = model.requests();
    // `base_system_prompt` replaces the prompt of every subagent.
    assert!(system(&requests[1]).starts_with("BASE-S\n\nSUFFIX-S"), "{}", system(&requests[1]));
    assert!(system(&requests[3]).starts_with("BASE-S\n\nSUFFIX-S"), "{}", system(&requests[3]));

    // Without a profile: the general-purpose subagent has Python's prompt.
    let model = fake(vec![task("general-purpose"), says("gp"), says("ok")]);
    let _ = create_deep_agent(model.clone()).build().unwrap().run("go").await.unwrap();
    let gp = system(&model.requests()[1]);
    assert!(gp.starts_with("In order to complete the objective that the user asks of you, you have access to a number of standard tools.\n\nThe calling agent only sees your final assistant message"), "{gp}");
}

#[tokio::test]
async fn profiles_can_drop_parts_but_not_the_file_system() {
    let excluded = |names: &[&str]| HarnessProfile {
        excluded_middleware: names.iter().map(|n| (*n).to_owned()).collect(),
        ..Default::default()
    };
    let agent = || create_deep_agent(fake(vec![says("ok")]));
    assert!(agent().harness_profile(excluded(&["FilesystemMiddleware"])).build().is_err());
    assert!(agent().harness_profile(excluded(&["no_such_thing"])).build().is_err());

    let model = fake(vec![says("ok")]);
    let no_gp = HarnessProfile {
        general_purpose_subagent: GeneralPurposeSubAgent {
            enabled: Some(false),
            ..Default::default()
        },
        ..excluded(&["TodoListMiddleware", "PatchToolCallsMiddleware"])
    };
    let built = create_deep_agent(model.clone()).planning().harness_profile(no_gp).build();
    let _ = built.unwrap().run("go").await.unwrap();
    let names = tools(&model.requests()[0]);
    assert!(!names.contains(&"task".to_owned()) && !names.contains(&"write_todos".to_owned()));
    assert!(names.contains(&"read_file".to_owned()));
}

#[tokio::test]
async fn anthropic_models_get_prompt_caching() {
    let model = fake(vec![says("ok")]);
    let claude = Arc::new(Wrapped::new(model.clone()).named("anthropic", "claude-test"));
    let _ = create_deep_agent(claude).build().unwrap().run("go").await.unwrap();
    assert!(format!("{:?}", model.requests()[0]).contains("cache_control"));

    let model = fake(vec![says("ok")]);
    let _ = create_deep_agent(model.clone()).build().unwrap().run("go").await.unwrap();
    assert!(!format!("{:?}", model.requests()[0]).contains("cache_control"));
}

#[test]
fn open_tool_calls_get_results() {
    let call = |id: &str| {
        ContentBlock::ToolCall(langchain::ToolCall {
            extras: Default::default(),
            id: id.into(),
            name: "ls".into(),
            args: json!({}),
        })
    };
    let reply =
        Message::Ai(AiMessage { content: vec![call("a"), call("b")], ..Default::default() });
    let result = Message::Tool(ToolMessage {
        tool_call_id: "a".into(),
        name: "ls".into(),
        content: "x".into(),
        content_blocks: Vec::new(),
        is_error: false,
        artifact: None,
        ..ToolMessage::default()
    });
    let messages = vec![Message::human("hi"), reply, result, Message::human("later")];
    let patched = patch_tool_calls(&messages).unwrap();
    assert_eq!(patched.len(), 5);
    let Message::Tool(added) = &patched[3] else { panic!("{patched:?}") };
    assert_eq!((added.tool_call_id.as_str(), added.is_error), ("b", true));
    assert!(added.content.contains("cancelled"));
    assert!(matches!(&patched[4], Message::Human { .. }));
    assert!(patch_tool_calls(&patched).is_none());
}

#[tokio::test]
async fn the_completion_callback_hears_the_end() {
    let seen: Arc<Mutex<Vec<Completion>>> = Arc::default();
    let sink = Arc::clone(&seen);
    let agent = create_deep_agent(fake(vec![says("all done")]))
        .on_complete(move |completion| {
            let sink = Arc::clone(&sink);
            async move { sink.lock().unwrap().push(completion) }
        })
        .build()
        .unwrap();
    let _ = agent.run("go").await.unwrap();
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].status, Finish::Completed);
    assert_eq!(seen[0].message.as_ref().unwrap().text(), "all done");
}

fn media(request: &langchain::ChatRequest) -> Vec<ContentBlock> {
    let blocks = request.messages.iter().flat_map(|message| match message {
        Message::Human { content, .. } => content.clone(),
        Message::Tool(result) => result.content_blocks.clone(),
        _ => Vec::new(),
    });
    blocks.filter(|block| block.data().is_some()).collect()
}

#[tokio::test]
async fn audio_is_read_or_described_by_what_the_model_accepts() {
    // As in Python, `read_file` sends the file's bytes in a block of the tool
    // message; a model that cannot read it gets a note instead.
    let dir = TempDir::new();
    std::fs::write(dir.0.join("song.mp3"), "ID3 fake").unwrap();
    let backend = || Arc::new(FilesystemBackend::new(&dir.0).unwrap());
    let script = || vec![calls(&[("read_file", json!({"file_path": "/song.mp3"}))]), says("ok")];
    let model = fake(script());
    let _ = create_deep_agent(model.clone())
        .backend(backend())
        .build()
        .unwrap()
        .run("go")
        .await
        .unwrap();
    let request = &model.requests()[1];
    assert!(media(request).is_empty());
    let texts: Vec<String> = request.messages.iter().map(Message::text).collect();
    let note = "[audio/mpeg content of 8 bytes was left out: this model cannot read it]";
    assert!(texts.iter().any(|t| t.contains(note)), "{texts:?}");

    let model = fake(script());
    let listener = Arc::new(Wrapped::new(model.clone()).accepting("audio/mpeg"));
    let _ =
        create_deep_agent(listener).backend(backend()).build().unwrap().run("go").await.unwrap();
    let found = media(&model.requests()[1]);
    let data = base64::engine::general_purpose::STANDARD.encode("ID3 fake");
    assert_eq!(found, [ContentBlock::from_base64("audio/mpeg", data)]);
}

#[tokio::test]
async fn binary_content_moves_to_blobs() {
    let dir = TempDir::new();
    let png = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 7, 7, 7];
    std::fs::write(dir.0.join("img.png"), png).unwrap();
    let encode = |bytes: &[u8]| base64::engine::general_purpose::STANDARD.encode(bytes);
    let model = fake(vec![calls(&[("read_file", json!({"file_path": "/img.png"}))]), says("ok")]);
    let seeing =
        Arc::new(Wrapped::new(model.clone()).accepting("image/png").accepting("audio/wav"));
    let agent = create_deep_agent(seeing)
        .backend(Arc::new(FilesystemBackend::new(&dir.0).unwrap()))
        .offload_binary_content()
        .build()
        .unwrap();
    let audio = ContentBlock::from_base64("audio/wav", encode(b"RIFFwav"));
    let input = Message::human_blocks(vec![ContentBlock::text("listen"), audio.clone()]);
    let outcome = agent.invoke(vec![input], &RunConfig::default()).await.unwrap();

    // The model got everything.
    assert_eq!(media(&model.requests()[0]), [audio]);
    let image = ContentBlock::image_base64("image/png", encode(&png));
    assert!(media(&model.requests()[1]).contains(&image));

    // The saved conversation holds references only.
    let saved = serde_json::to_string(&outcome.state).unwrap();
    assert!(!saved.contains(&encode(&png)) && !saved.contains(&encode(b"RIFFwav")));
    assert_eq!(saved.matches("\"blob\":\"/blobs/").count(), 2, "{saved}");
    assert_eq!(std::fs::read_dir(dir.0.join("blobs")).unwrap().count(), 2);
}
