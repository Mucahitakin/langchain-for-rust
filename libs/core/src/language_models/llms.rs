//! Text-in, text-out models. Python's `langchain_core.language_models.llms`
//! and `langchain_core.outputs`.

use std::marker::PhantomData;
use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::{self, BoxStream};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::prompts::PromptValue;
use crate::runnables::{Runnable, StreamRunnable};
use crate::{Error, Result};

/// One generated text. Python's `Generation`, and as a streamed piece its
/// `GenerationChunk`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Generation {
    /// The text.
    pub text: String,
    /// Provider details, such as the finish reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation_info: Option<Map<String, Value>>,
}

impl Generation {
    /// A generation without details.
    pub fn new(text: impl Into<String>) -> Self {
        Self { text: text.into(), generation_info: None }
    }

    /// Appends a streamed piece. Python's `GenerationChunk.__add__`: texts
    /// join and details merge, strings in both concatenating and other
    /// values taking the later one unless it is `null`.
    #[must_use]
    pub fn concat(mut self, other: Generation) -> Self {
        self.text.push_str(&other.text);
        self.generation_info = match (self.generation_info, other.generation_info) {
            (None, right) => right,
            (left, None) => left,
            (Some(mut left), Some(right)) => {
                for (key, value) in right {
                    let merged = match (left.remove(&key), value) {
                        (None | Some(Value::Null), value) => value,
                        (Some(old), Value::Null) => old,
                        (Some(Value::String(a)), Value::String(b)) => Value::String(a + &b),
                        (Some(_), value) => value,
                    };
                    left.insert(key, merged);
                }
                Some(left)
            }
        };
        self
    }
}

/// The result of generating for several prompts. Python's `LLMResult`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct LlmResult {
    /// One list of candidates per prompt.
    pub generations: Vec<Vec<Generation>>,
    /// Provider details for the whole call, such as token usage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llm_output: Option<Map<String, Value>>,
}

/// Streamed pieces of one generation.
pub type GenerationStream = BoxStream<'static, Result<Generation>>;

fn first_text(result: LlmResult) -> Result<String> {
    result
        .generations
        .into_iter()
        .next()
        .and_then(|candidates| candidates.into_iter().next())
        .map(|generation| generation.text)
        .ok_or_else(|| Error::Parse("the model returned no generation".into()))
}

/// A model that continues text. Python's `BaseLLM`.
///
/// Implement [`generate`](Self::generate) (Python's `_generate`) and, for
/// real streaming, [`stream`](Self::stream) (Python's `_stream`). Simple
/// models implement [`Llm`] instead. Use [`LlmRunnable`] to put a model in a
/// chain.
#[async_trait]
pub trait BaseLlm: Send + Sync {
    /// Model type for logging, such as `openai`. Python's `_llm_type`.
    fn llm_type(&self) -> &str;

    /// Generates for every prompt. Python's `generate`.
    async fn generate(&self, prompts: &[String], stop: Option<&[String]>) -> Result<LlmResult>;

    /// Streams one generation. The default yields the whole text once, as
    /// Python does for models without `_stream`.
    async fn stream(&self, prompt: &str, stop: Option<&[String]>) -> Result<GenerationStream> {
        let text = self.invoke(prompt, stop).await?;
        Ok(stream::iter([Ok(Generation::new(text))]).boxed())
    }

    /// The first generation's text for one prompt. Python's `invoke`.
    async fn invoke(&self, prompt: &str, stop: Option<&[String]>) -> Result<String> {
        first_text(self.generate(&[prompt.to_owned()], stop).await?)
    }
}

/// A model that answers one prompt at a time. Python's `LLM`: implement
/// [`call`](Self::call) (Python's `_call`) and get [`BaseLlm`].
#[async_trait]
pub trait Llm: Send + Sync {
    /// Model type for logging. Python's `_llm_type`.
    fn llm_type(&self) -> &str;

    /// Answers one prompt. Python's `_call`.
    async fn call(&self, prompt: &str, stop: Option<&[String]>) -> Result<String>;

    /// Streams one answer; `None`, the default, means the model does not
    /// stream. Python's `_stream`.
    async fn stream_call(
        &self,
        prompt: &str,
        stop: Option<&[String]>,
    ) -> Result<Option<GenerationStream>> {
        let _ = (prompt, stop);
        Ok(None)
    }
}

#[async_trait]
impl<T: Llm> BaseLlm for T {
    fn llm_type(&self) -> &str {
        Llm::llm_type(self)
    }

    /// Calls the model once per prompt, in order. Python's `LLM._generate`.
    async fn generate(&self, prompts: &[String], stop: Option<&[String]>) -> Result<LlmResult> {
        let mut generations = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            generations.push(vec![Generation::new(self.call(prompt, stop).await?)]);
        }
        Ok(LlmResult { generations, llm_output: None })
    }

    async fn stream(&self, prompt: &str, stop: Option<&[String]>) -> Result<GenerationStream> {
        if let Some(stream) = self.stream_call(prompt, stop).await? {
            return Ok(stream);
        }
        let text = self.call(prompt, stop).await?;
        Ok(stream::iter([Ok(Generation::new(text))]).boxed())
    }

    async fn invoke(&self, prompt: &str, stop: Option<&[String]>) -> Result<String> {
        self.call(prompt, stop).await
    }
}

/// Runs a text model in a chain: the input (text, or messages rendered as
/// `Human: ...` lines) becomes the prompt, the output is the text. Python's
/// `BaseLLM` used as a runnable.
pub struct LlmRunnable<I = String> {
    llm: Arc<dyn BaseLlm>,
    stop: Option<Vec<String>>,
    input: PhantomData<fn(I)>,
}

impl<I> Clone for LlmRunnable<I> {
    fn clone(&self) -> Self {
        Self { llm: Arc::clone(&self.llm), stop: self.stop.clone(), input: PhantomData }
    }
}

impl<I> std::fmt::Debug for LlmRunnable<I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlmRunnable")
            .field("llm_type", &self.llm.llm_type())
            .field("stop", &self.stop)
            .finish()
    }
}

impl<I: Into<PromptValue>> LlmRunnable<I> {
    /// Wraps a model.
    pub fn new(llm: Arc<dyn BaseLlm>) -> Self {
        Self { llm, stop: None, input: PhantomData }
    }

    /// Sends these stop sequences with every call. Python's
    /// `llm.bind(stop=[...])`.
    #[must_use]
    pub fn with_stop<S: Into<String>>(mut self, stop: impl IntoIterator<Item = S>) -> Self {
        self.stop = Some(stop.into_iter().map(Into::into).collect());
        self
    }
}

impl<I: Into<PromptValue> + Send> Runnable for LlmRunnable<I> {
    type Input = I;
    type Output = String;

    async fn invoke(&self, input: I) -> Result<String> {
        let prompt = input.into().to_string();
        self.llm.invoke(&prompt, self.stop.as_deref()).await
    }
}

impl<I: Into<PromptValue> + Send> StreamRunnable for LlmRunnable<I> {
    type Chunk = String;

    async fn stream(&self, input: I) -> Result<BoxStream<'static, Result<String>>> {
        let prompt = input.into().to_string();
        let chunks = self.llm.stream(&prompt, self.stop.as_deref()).await?;
        Ok(chunks.map(|chunk| chunk.map(|generation| generation.text)).boxed())
    }
}
