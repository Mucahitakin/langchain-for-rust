//! Lookup and guarded execution.

use std::collections::BTreeMap;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Duration;

use futures::FutureExt;

use serde_json::{Map, Value};

use super::{Tool, ToolCommand, ToolDefinition, ToolRuntime};
use crate::messages::{ContentBlock, ToolCall, ToolMessage, text_of};
use crate::{Error, Result};

/// Bounds on each tool call.
///
/// By default there are none, as in LangChain, where a tool runs as long as
/// it takes and its whole output goes to the model; see
/// [`bounded`](Self::bounded) for limits to opt into.
#[derive(Debug, Clone, Copy)]
pub struct ToolLimits {
    /// Longest a call may run; [`Duration::MAX`] for no limit. Blocking code
    /// that never awaits cannot be interrupted.
    pub timeout: Duration,
    /// Longest output shown to the model, in bytes; [`usize::MAX`] for no limit.
    pub max_output_bytes: usize,
}

impl Default for ToolLimits {
    fn default() -> Self {
        Self::unlimited()
    }
}

impl ToolLimits {
    /// No timeout and no truncation, LangChain's behavior and the default.
    pub const fn unlimited() -> Self {
        Self { timeout: Duration::MAX, max_output_bytes: usize::MAX }
    }

    /// A 60 second timeout and output cut at 100 000 bytes, the defaults of
    /// earlier versions, for agents that want a safety net.
    pub const fn bounded() -> Self {
        Self { timeout: Duration::from_secs(60), max_output_bytes: 100_000 }
    }

    /// Runs a tool call, turning a panic or a timeout into an error.
    pub async fn guard<T>(&self, call: impl Future<Output = Result<T>>) -> Result<T> {
        let call = AssertUnwindSafe(call).catch_unwind();
        let finished = if self.timeout == Duration::MAX {
            Ok(call.await)
        } else {
            tokio::time::timeout(self.timeout, call).await
        };
        match finished {
            Ok(Ok(result)) => result,
            Ok(Err(_)) => Err(Error::Tool("the tool crashed".into())),
            Err(_) => Err(Error::Tool("the tool timed out".into())),
        }
    }

    /// Shortens output that is too long.
    pub fn truncate(&self, mut text: String) -> String {
        if text.len() > self.max_output_bytes {
            text.truncate(text.floor_char_boundary(self.max_output_bytes));
            text.push_str("\n[output truncated]");
        }
        text
    }

    /// Shortens the text blocks of a multimodal answer that are too long
    /// together; text past the limit is cut and later text blocks dropped.
    /// Other blocks, such as images, are kept.
    pub fn truncate_blocks(&self, blocks: Vec<ContentBlock>) -> Vec<ContentBlock> {
        let mut left = self.max_output_bytes;
        let mut cut = false;
        let mut out = Vec::with_capacity(blocks.len());
        for block in blocks {
            match block {
                ContentBlock::Text { .. } if cut => {}
                ContentBlock::Text { mut text, annotations, id, index, extras }
                    if text.len() > left =>
                {
                    text.truncate(text.floor_char_boundary(left));
                    text.push_str(
                        "
[output truncated]",
                    );
                    cut = true;
                    out.push(ContentBlock::Text { text, annotations, id, index, extras });
                }
                block @ ContentBlock::Text { .. } => {
                    left -= block.as_text().map_or(0, str::len);
                    out.push(block);
                }
                other => out.push(other),
            }
        }
        out
    }

    /// Shortens the answer of a tool that is too long: its text, or the text
    /// blocks of a multimodal answer (see [`truncate_blocks`](Self::truncate_blocks)).
    pub fn truncate_command(&self, mut command: ToolCommand) -> ToolCommand {
        if command.content_blocks.is_empty() {
            command.content = self.truncate(command.content);
        } else {
            command.content_blocks = self.truncate_blocks(command.content_blocks);
            command.content = text_of(&command.content_blocks);
        }
        command
    }
}

/// The set of tools a model may use.
#[derive(Clone, Default)]
pub struct ToolRegistry {
    tools: BTreeMap<String, Arc<dyn Tool>>,
    limits: ToolLimits,
}

impl ToolRegistry {
    /// Creates an empty registry.
    pub fn new(limits: ToolLimits) -> Self {
        Self { tools: BTreeMap::new(), limits }
    }

    /// Adds a tool. Duplicate names are an error.
    pub fn register(&mut self, tool: Arc<dyn Tool>) -> Result<()> {
        tool.definition().validate()?;
        let name = tool.definition().name.clone();
        if self.tools.contains_key(&name) {
            return Err(Error::InvalidInput(format!("tool `{name}` is already registered")));
        }
        self.tools.insert(name, tool);
        Ok(())
    }

    /// Finds a tool by exact name.
    pub fn get(&self, name: &str) -> Option<&Arc<dyn Tool>> {
        self.tools.get(name)
    }

    /// The registered tools, by name.
    pub fn tools(&self) -> impl Iterator<Item = &Arc<dyn Tool>> {
        self.tools.values()
    }

    /// Bounds applied to each call.
    pub fn limits(&self) -> ToolLimits {
        self.limits
    }

    /// Definitions in a stable order, which keeps provider prompt caches valid.
    pub fn definitions(&self) -> Vec<ToolDefinition> {
        self.tools.values().map(|t| t.definition().clone()).collect()
    }

    /// The [`extras`](Tool::extras) of the tools that have any, by name, for
    /// [`ChatRequest::tool_extras`](crate::ChatRequest::tool_extras).
    pub fn extras(&self) -> BTreeMap<String, Map<String, Value>> {
        self.tools
            .iter()
            .filter_map(|(name, tool)| Some((name.clone(), tool.extras()?.clone())))
            .collect()
    }

    /// Runs a call, through [`Tool::call_with_runtime`] with an empty
    /// runtime, so that a multimodal answer and an artifact are kept (changes
    /// to a state are dropped). Every failure, including a panic, becomes an
    /// error message for the model. Approval is the caller's job; see
    /// [`Tool::requires_approval`].
    pub async fn execute(&self, call: &ToolCall) -> ToolMessage {
        let outcome = match self.tools.get(&call.name) {
            None => Err(Error::Tool("unknown tool".into())),
            Some(tool) => {
                let runtime =
                    ToolRuntime { tool_call_id: call.id.clone(), ..ToolRuntime::default() };
                self.limits.guard(tool.call_with_runtime(call.args.clone(), runtime)).await
            }
        };
        let command = match outcome {
            Ok(command) => self.limits.truncate_command(command),
            Err(error) => self.limits.truncate_command(ToolCommand::error(visible_error(error))),
        };
        command.to_message(call.id.clone(), call.name.clone())
    }
}

/// Text of an error that is safe to show to a model.
pub fn visible_error(error: Error) -> String {
    match error {
        Error::Tool(text) | Error::InvalidInput(text) => text,
        _ => "the tool failed".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use schemars::JsonSchema;
    use serde::Deserialize;
    use serde_json::{Value, json};

    use super::*;
    use crate::tools::FnTool;

    #[derive(Deserialize, JsonSchema)]
    struct Args {
        mode: String,
    }

    fn registry() -> ToolRegistry {
        let mut registry =
            ToolRegistry::new(ToolLimits { timeout: Duration::from_secs(1), max_output_bytes: 5 });
        let tool = FnTool::new("t", "test", |args: Args| async move {
            match args.mode.as_str() {
                "panic" => panic!("boom"),
                "hang" => futures::future::pending().await,
                "leak" => Err(Error::Config("password=hunter2".into())),
                other => Ok(other.to_owned()),
            }
        });
        registry.register(Arc::new(tool.unwrap())).unwrap();
        registry
    }

    async fn run(name: &str, args: Value) -> ToolMessage {
        let call = ToolCall { extras: Default::default(), id: "1".into(), name: name.into(), args };
        registry().execute(&call).await
    }

    #[tokio::test(start_paused = true)]
    async fn contains_every_kind_of_failure() {
        assert!(!run("t", json!({"mode": "ok"})).await.is_error);
        for (args, expected) in [
            (json!({"mode": "panic"}), "the t"),
            (json!({"mode": "hang"}), "the t"),
            (json!({"mode": "leak"}), "the t"),
            (json!({"mode": 3}), "argum"),
        ] {
            let message = run("t", args).await;
            assert!(message.is_error);
            assert_eq!(message.content, format!("{expected}\n[output truncated]"));
        }
        assert!(run("missing", json!({})).await.is_error);
    }

    #[test]
    fn has_no_limits_by_default_like_langchain() {
        let limits = ToolLimits::default();
        assert_eq!(limits.timeout, Duration::MAX);
        assert_eq!(limits.max_output_bytes, usize::MAX);
        let long = "x".repeat(200_000);
        assert_eq!(limits.truncate(long.clone()), long);
        assert_eq!(ToolLimits::bounded().max_output_bytes, 100_000);
    }

    #[tokio::test]
    async fn runs_without_a_timeout_by_default() {
        let value = ToolLimits::default().guard(async { Ok::<_, Error>(7) }).await.unwrap();
        assert_eq!(value, 7);
    }

    #[tokio::test]
    async fn truncates_on_a_character_boundary() {
        let message = run("t", json!({"mode": "şşşş"})).await;
        assert_eq!(message.content, "şş\n[output truncated]");
    }

    #[tokio::test]
    async fn keeps_content_blocks_and_truncates_their_text() {
        let image = ContentBlock::image_base64("image/png", "AAAA");
        let shown = image.clone();
        let tool = FnTool::with_runtime("img", "", move |_: Args, _: ToolRuntime| {
            let image = shown.clone();
            async move { Ok(vec![ContentBlock::text("abc"), ContentBlock::text("defg"), image]) }
        })
        .unwrap()
        .with_extras(Map::from_iter([("defer_loading".to_owned(), Value::Bool(true))]));
        let mut registry =
            ToolRegistry::new(ToolLimits { timeout: Duration::from_secs(1), max_output_bytes: 5 });
        registry.register(Arc::new(tool)).unwrap();
        let call = ToolCall {
            extras: Default::default(),
            id: "1".into(),
            name: "img".into(),
            args: json!({"mode": "x"}),
        };
        let message = registry.execute(&call).await;
        assert_eq!(
            message.content_blocks,
            [
                ContentBlock::text("abc"),
                ContentBlock::text(
                    "de
[output truncated]"
                ),
                image
            ]
        );
        assert_eq!(
            message.content,
            "abcde
[output truncated]"
        );
        assert_eq!(registry.extras()["img"]["defer_loading"], json!(true));
    }

    #[test]
    fn rejects_duplicates_and_bad_names() {
        let mut registry = registry();
        let again = FnTool::new("t", "", |_: Args| async { Ok(String::new()) }).unwrap();
        assert!(registry.register(Arc::new(again)).is_err());
        assert!(FnTool::new("a b", "", |_: Args| async { Ok(String::new()) }).is_err());
    }
}
