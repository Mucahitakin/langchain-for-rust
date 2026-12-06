//! Lookup and guarded execution.

use std::collections::BTreeMap;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Duration;

use futures::FutureExt;

use super::{Tool, ToolDefinition};
use crate::messages::{ToolCall, ToolMessage};
use crate::{Error, Result};

/// Bounds on each tool call.
#[derive(Debug, Clone, Copy)]
pub struct ToolLimits {
    /// Longest a call may run. Blocking code that never awaits cannot be interrupted.
    pub timeout: Duration,
    /// Longest output shown to the model, in bytes.
    pub max_output_bytes: usize,
}

impl Default for ToolLimits {
    fn default() -> Self {
        Self { timeout: Duration::from_secs(60), max_output_bytes: 100_000 }
    }
}

impl ToolLimits {
    /// Runs a tool call, turning a panic or a timeout into an error.
    pub async fn guard<T>(&self, call: impl Future<Output = Result<T>>) -> Result<T> {
        match tokio::time::timeout(self.timeout, AssertUnwindSafe(call).catch_unwind()).await {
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

    /// Runs a call. Every failure, including a panic, becomes an error message
    /// for the model. Approval is the caller's job; see [`Tool::requires_approval`].
    pub async fn execute(&self, call: &ToolCall) -> ToolMessage {
        let outcome = match self.tools.get(&call.name) {
            None => Err(Error::Tool("unknown tool".into())),
            Some(tool) => self.limits.guard(tool.call(call.args.clone())).await,
        };
        let (content, is_error) = match outcome {
            Ok(text) => (text, false),
            Err(error) => (visible_error(error), true),
        };
        ToolMessage {
            tool_call_id: call.id.clone(),
            name: call.name.clone(),
            content: self.limits.truncate(content),
            is_error,
            artifact: None,
        }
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
        let call = ToolCall { id: "1".into(), name: name.into(), args };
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

    #[tokio::test]
    async fn truncates_on_a_character_boundary() {
        let message = run("t", json!({"mode": "şşşş"})).await;
        assert_eq!(message.content, "şş\n[output truncated]");
    }

    #[test]
    fn rejects_duplicates_and_bad_names() {
        let mut registry = registry();
        let again = FnTool::new("t", "", |_: Args| async { Ok(String::new()) }).unwrap();
        assert!(registry.register(Arc::new(again)).is_err());
        assert!(FnTool::new("a b", "", |_: Args| async { Ok(String::new()) }).is_err());
    }
}
