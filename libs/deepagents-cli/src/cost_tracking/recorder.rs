//! Python's `_SessionCostRecorder`: every model request's usage, kept per
//! thread until the cost middleware drains and prices it.
//!
//! Python attaches the recorder to every callback manager and reads the
//! thread and checkpoint namespace from the run's config. Here the model
//! factory wraps each model in a [`RecordingChatModel`], and the request's
//! thread and namespace come from the [`CostScope`] that the cost
//! middleware (or [`CostScoped`]) sets around the graph step making it.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::task::{Context as TaskContext, Poll};

use async_trait::async_trait;
use futures::{Stream, StreamExt};
use langchain::agents::middleware::{
    ExtendedModelResponse, Hook, HookKind, Hooks, Jump, Middleware, ModelRequest, NextModel,
    NextTool, ToolRequest,
};
use langchain::agents::{AgentState, AgentTool, StateSchema, ToolOutput};
use langchain_core::language_models::{
    ChatModel, ChatRequest, ChunkStream, ModelProfile, StructuredOutputStyle, current_run_id,
    generation_message_id, needs_reply_id, stream_message_id,
};
use langchain_core::messages::{AiMessage, MessageAccumulator};
use langchain_core::utils::uuid4;
use langgraph::{Context, StreamTransformerFactory};
use serde_json::{Value, json};

use super::estimate::resolve_message_model;
use super::{MODEL_USAGE_EVENT_TYPE, MODEL_USAGE_EVENT_VERSION, SUMMARIZATION_STARTED_EVENT_TYPE};

/// Python's `_MAX_TRACKED_THREADS`.
const MAX_TRACKED_THREADS: usize = 64;

/// Python's `_MAX_RECORDS_PER_THREAD`.
const MAX_RECORDS_PER_THREAD: usize = 1024;

/// Python's `_ModelCallRecord`: one request's usage.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelCallRecord {
    /// The reply's message id, so a request is not charged twice.
    pub message_id: Option<String>,
    /// LangChain's `usage_metadata`, as JSON.
    pub usage_metadata: Value,
    /// The model the reply names, or the configured one.
    pub model_name: String,
    /// The provider the reply names, or the configured one.
    pub provider: String,
    /// The checkpoint namespace of the graph that owns the request.
    pub scope: String,
    /// The model run id.
    pub invocation_id: String,
}

/// Where the requests of a graph step are charged, Python's
/// `_ModelCallContext` without the model.
#[derive(Clone)]
pub struct CostScope {
    /// The thread; empty when the run is not saved, and its requests are
    /// then not recorded.
    pub thread_id: String,
    /// The checkpoint namespace of the graph that owns the requests.
    pub scope: String,
    /// The step, to stream events with.
    pub context: Option<Context>,
}

tokio::task_local! {
    static SCOPE: CostScope;
    static SUMMARIZING: bool;
}

/// Python's `_parent_checkpoint_scope`: the namespace without its last
/// part.
pub(crate) fn parent_checkpoint_scope(namespace: &str) -> String {
    namespace.rsplit_once('|').map_or_else(String::new, |(parent, _)| parent.to_owned())
}

/// Python's `_owning_checkpoint_scope`: the namespace of the graph that ran
/// the one at `scope`.
pub(crate) fn owning_checkpoint_scope(scope: &str) -> String {
    let mut parts: Vec<&str> =
        if scope.is_empty() { Vec::new() } else { scope.split('|').collect() };
    let digits = |part: &str| !part.is_empty() && part.chars().all(|c| c.is_ascii_digit());
    while parts.last().is_some_and(|p| digits(p)) {
        parts.pop();
    }
    parts.pop();
    while parts.last().is_some_and(|p| digits(p)) {
        parts.pop();
    }
    parts.join("|")
}

/// The scope of the requests a graph step makes.
pub(crate) fn scope_of(context: &Context) -> CostScope {
    CostScope {
        thread_id: context.thread_id().unwrap_or_default().to_owned(),
        scope: parent_checkpoint_scope(&context.checkpoint_ns()),
        context: Some(context.clone()),
    }
}

/// Runs `future` with the requests it makes charged to the thread and
/// graph of `context`.
pub async fn with_cost_scope<F: Future>(context: &Context, future: F) -> F::Output {
    SCOPE.scope(scope_of(context), future).await
}

/// Runs `future` with the requests it makes charged to `thread_id` at the
/// top-level graph, for work outside a graph run (such as `/offload`).
pub async fn with_thread_scope<F: Future>(thread_id: &str, future: F) -> F::Output {
    let scope = CostScope { thread_id: thread_id.to_owned(), scope: String::new(), context: None };
    SCOPE.scope(scope, future).await
}

#[derive(Default)]
struct Records {
    threads: VecDeque<(String, Vec<ModelCallRecord>)>,
}

impl Records {
    fn position(&self, thread_id: &str) -> Option<usize> {
        self.threads.iter().position(|(id, _)| id == thread_id)
    }

    /// The thread's records, made the most recent.
    fn entry(&mut self, thread_id: &str) -> &mut Vec<ModelCallRecord> {
        let entry = match self.position(thread_id) {
            Some(index) => self.threads.remove(index).unwrap_or_default(),
            None => {
                while self.threads.len() >= MAX_TRACKED_THREADS {
                    self.threads.pop_front();
                    tracing::debug!("Dropped undrained cost records for an inactive thread");
                }
                (thread_id.to_owned(), Vec::new())
            }
        };
        self.threads.push_back(entry);
        let last = self.threads.len() - 1;
        &mut self.threads[last].1
    }
}

static RECORDS: LazyLock<Mutex<Records>> = LazyLock::new(Mutex::default);

fn records() -> std::sync::MutexGuard<'static, Records> {
    RECORDS.lock().unwrap_or_else(PoisonError::into_inner)
}

fn record(thread_id: &str, record: ModelCallRecord) {
    let mut records = records();
    let list = records.entry(thread_id);
    list.push(record);
    if list.len() > MAX_RECORDS_PER_THREAD {
        let dropped = list.len() - MAX_RECORDS_PER_THREAD;
        list.drain(..dropped);
        tracing::warn!(
            "Dropped {dropped} undrained cost record(s) for an active thread; their cost is \
             missing from the session total."
        );
    }
}

/// Python's `drain`: the thread's records, or with `scope` only those of
/// that graph.
pub fn drain_recorded_costs(thread_id: Option<&str>, scope: Option<&str>) -> Vec<ModelCallRecord> {
    let Some(thread_id) = thread_id.filter(|id| !id.is_empty()) else { return Vec::new() };
    let mut records = records();
    let Some(index) = records.position(thread_id) else { return Vec::new() };
    let Some(scope) = scope else {
        return records.threads.remove(index).map(|(_, list)| list).unwrap_or_default();
    };
    let list = std::mem::take(&mut records.threads[index].1);
    let (claimed, remaining): (Vec<_>, Vec<_>) = list.into_iter().partition(|r| r.scope == scope);
    if remaining.is_empty() {
        records.threads.remove(index);
    } else {
        records.threads[index].1 = remaining;
    }
    claimed
}

/// Python's `_restore_recorded_costs`: puts drained records back in front;
/// `false` when there is no thread to put them under.
pub fn restore_recorded_costs(thread_id: Option<&str>, restored: Vec<ModelCallRecord>) -> bool {
    if restored.is_empty() {
        return true;
    }
    let Some(thread_id) = thread_id.filter(|id| !id.is_empty()) else { return false };
    let mut records = records();
    let list = records.entry(thread_id);
    let mut combined = restored;
    combined.append(list);
    if combined.len() > MAX_RECORDS_PER_THREAD {
        let dropped = combined.len() - MAX_RECORDS_PER_THREAD;
        combined.drain(..dropped);
        tracing::warn!(
            "Dropped {dropped} restored cost record(s) to keep the active thread bounded; their \
             cost is missing from the session total."
        );
    }
    *list = combined;
    true
}

/// Python's `_emit_model_usage`: nested and summarization requests are
/// streamed as provisional usage.
fn emit_model_usage(record: &ModelCallRecord, scope: &CostScope, summarization: bool) {
    if (scope.scope.is_empty() && !summarization) || record.message_id.is_none() {
        return;
    }
    let Some(context) = &scope.context else { return };
    let mut event = serde_json::Map::new();
    event.insert("type".into(), MODEL_USAGE_EVENT_TYPE.into());
    if summarization {
        event.insert("lc_source".into(), "summarization".into());
    }
    event.insert("version".into(), MODEL_USAGE_EVENT_VERSION.into());
    event.insert("request_id".into(), record.message_id.clone().into());
    event.insert("usage_metadata".into(), record.usage_metadata.clone());
    event.insert("model_name".into(), record.model_name.clone().into());
    event.insert("provider".into(), record.provider.clone().into());
    event.insert("thread_id".into(), scope.thread_id.clone().into());
    event.insert("scope".into(), scope.scope.clone().into());
    event.insert("invocation_id".into(), record.invocation_id.clone().into());
    if let Err(error) = context.emit(Value::Object(event)) {
        tracing::debug!("Could not emit nested model usage: {error}");
    }
}

/// One request in flight: where it is charged and what it ran as.
struct Call {
    scope: Option<CostScope>,
    summarization: bool,
    run_id: Option<String>,
    configured_model: String,
    configured_provider: String,
}

impl Call {
    /// Python's `on_chat_model_start`.
    fn start(model: &RecordingChatModel) -> Self {
        let scope = SCOPE.try_with(Clone::clone).ok().filter(|s| !s.thread_id.is_empty());
        let summarization = SUMMARIZING.try_with(|s| *s).unwrap_or(false);
        if summarization
            && let Some(context) = scope.as_ref().and_then(|s| s.context.as_ref())
            && let Err(error) = context.emit(json!({"type": SUMMARIZATION_STARTED_EVENT_TYPE}))
        {
            tracing::debug!("Could not emit summarization start: {error}");
        }
        Self {
            scope,
            summarization,
            run_id: current_run_id(),
            configured_model: model.configured_model.clone(),
            configured_provider: model.configured_provider.clone(),
        }
    }

    /// Python's `on_llm_end`: records the reply's usage. `streamed` says
    /// which id the reply gets when the provider gave none.
    fn end(self, reply: &AiMessage, streamed: bool) {
        let Some(scope) = self.scope else {
            tracing::debug!(
                "Completed request has no thread to attribute its cost to; the middleware prices \
                 the main response from state instead."
            );
            return;
        };
        let Some(usage) = &reply.usage else { return };
        let usage_metadata = serde_json::to_value(usage).unwrap_or(Value::Null);
        let (model_name, provider) = resolve_message_model(
            &reply.response_metadata,
            &self.configured_model,
            &self.configured_provider,
            true,
        );
        let message_id = match (&reply.id, &self.run_id) {
            (id, Some(run)) if needs_reply_id(id.as_deref()) => {
                Some(if streamed { stream_message_id(run) } else { generation_message_id(run, 0) })
            }
            (id, _) => id.clone().filter(|id| !id.is_empty()),
        };
        let record_value = ModelCallRecord {
            message_id,
            usage_metadata,
            model_name,
            provider,
            scope: scope.scope.clone(),
            invocation_id: self.run_id.clone().unwrap_or_else(uuid4),
        };
        record(&scope.thread_id, record_value.clone());
        emit_model_usage(&record_value, &scope, self.summarization);
    }
}

/// A model whose requests are recorded for cost tracking, Python's
/// recorder callback with `_set_configured_model_metadata`: the configured
/// model and provider price replies that name none.
pub struct RecordingChatModel {
    inner: Arc<dyn ChatModel>,
    configured_model: String,
    configured_provider: String,
}

/// Wraps a model built for `model_name` of `provider` so that its requests
/// are recorded.
pub fn record_model(
    model: Arc<dyn ChatModel>,
    model_name: &str,
    provider: &str,
) -> Arc<dyn ChatModel> {
    let configured_model =
        if model_name.is_empty() { model.model_name().to_owned() } else { model_name.to_owned() };
    let configured_provider =
        if provider.is_empty() { model.provider().to_owned() } else { provider.to_owned() };
    Arc::new(RecordingChatModel { inner: model, configured_model, configured_provider })
}

struct RecordingStream {
    inner: ChunkStream,
    accumulator: Option<MessageAccumulator>,
    call: Option<Call>,
}

impl Stream for RecordingStream {
    type Item = langchain_core::Result<langchain_core::messages::AiMessageChunk>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        match this.inner.poll_next_unpin(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                if let Some(accumulator) = &mut this.accumulator
                    && accumulator.push(chunk.clone()).is_err()
                {
                    this.accumulator = None;
                }
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(error))) => {
                this.accumulator = None;
                this.call = None;
                Poll::Ready(Some(Err(error)))
            }
            Poll::Ready(None) => {
                if let (Some(accumulator), Some(call)) = (this.accumulator.take(), this.call.take())
                {
                    call.end(&accumulator.finish(), true);
                }
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

#[async_trait]
impl ChatModel for RecordingChatModel {
    fn provider(&self) -> &str {
        self.inner.provider()
    }

    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn profile(&self) -> Option<ModelProfile> {
        self.inner.profile()
    }

    fn supports_native_structured_output(&self) -> bool {
        self.inner.supports_native_structured_output()
    }

    fn structured_output_style(&self, request: &ChatRequest) -> StructuredOutputStyle {
        self.inner.structured_output_style(request)
    }

    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        self.inner.llm_string(call, settings)
    }

    fn supports_media(&self, media_type: &str) -> bool {
        self.inner.supports_media(media_type)
    }

    async fn generate(&self, request: &ChatRequest) -> langchain_core::Result<AiMessage> {
        let call = Call::start(self);
        let reply = self.inner.generate(request).await?;
        call.end(&reply, false);
        Ok(reply)
    }

    async fn stream(&self, request: &ChatRequest) -> langchain_core::Result<ChunkStream> {
        let call = Call::start(self);
        let inner = self.inner.stream(request).await?;
        Ok(RecordingStream {
            inner,
            accumulator: Some(MessageAccumulator::default()),
            call: Some(call),
        }
        .boxed())
    }
}

/// The summary model, Python's model with `lc_source: summarization`
/// metadata: its requests are streamed as summarization usage.
pub struct SummarizationModel {
    inner: Arc<dyn ChatModel>,
}

impl SummarizationModel {
    /// Marks `inner`'s requests as summarization.
    pub fn wrap(inner: Arc<dyn ChatModel>) -> Arc<dyn ChatModel> {
        Arc::new(Self { inner })
    }
}

#[async_trait]
impl ChatModel for SummarizationModel {
    fn provider(&self) -> &str {
        self.inner.provider()
    }

    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn profile(&self) -> Option<ModelProfile> {
        self.inner.profile()
    }

    fn supports_native_structured_output(&self) -> bool {
        self.inner.supports_native_structured_output()
    }

    fn structured_output_style(&self, request: &ChatRequest) -> StructuredOutputStyle {
        self.inner.structured_output_style(request)
    }

    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        self.inner.llm_string(call, settings)
    }

    fn supports_media(&self, media_type: &str) -> bool {
        self.inner.supports_media(media_type)
    }

    async fn generate(&self, request: &ChatRequest) -> langchain_core::Result<AiMessage> {
        SUMMARIZING.scope(true, self.inner.generate(request)).await
    }

    async fn stream(&self, request: &ChatRequest) -> langchain_core::Result<ChunkStream> {
        SUMMARIZING.scope(true, self.inner.stream(request)).await
    }
}

/// Middleware whose model calls are charged to the thread and graph of the
/// step that runs them: the requests Python's recorder sees through the
/// run's config. It behaves as the middleware it wraps otherwise.
pub struct CostScoped<M> {
    inner: M,
}

impl<M: Middleware> CostScoped<M> {
    /// Wraps `inner`.
    pub fn new(inner: M) -> Self {
        Self { inner }
    }
}

#[async_trait]
impl<M: Middleware + 'static> Middleware for CostScoped<M> {
    fn name(&self) -> String {
        self.inner.name()
    }

    fn hooks(&self) -> Hooks {
        self.inner.hooks()
    }

    fn tools(&self) -> langchain_core::Result<Vec<Arc<dyn AgentTool>>> {
        self.inner.tools()
    }

    fn transformers(&self) -> Vec<StreamTransformerFactory> {
        self.inner.transformers()
    }

    fn state_schema(&self) -> langchain_core::Result<Option<StateSchema>> {
        self.inner.state_schema()
    }

    fn can_jump_to(&self, hook: HookKind) -> Vec<Jump> {
        self.inner.can_jump_to(hook)
    }

    async fn before_agent(
        &self,
        state: &AgentState,
        context: &Context,
    ) -> langchain_core::Result<Hook> {
        with_cost_scope(context, self.inner.before_agent(state, context)).await
    }

    async fn before_model(
        &self,
        state: &AgentState,
        context: &Context,
    ) -> langchain_core::Result<Hook> {
        with_cost_scope(context, self.inner.before_model(state, context)).await
    }

    async fn after_model(
        &self,
        state: &AgentState,
        context: &Context,
    ) -> langchain_core::Result<Hook> {
        with_cost_scope(context, self.inner.after_model(state, context)).await
    }

    async fn after_agent(
        &self,
        state: &AgentState,
        context: &Context,
    ) -> langchain_core::Result<Hook> {
        with_cost_scope(context, self.inner.after_agent(state, context)).await
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> langchain_core::Result<AiMessage> {
        let context = request.context.clone();
        with_cost_scope(&context, self.inner.wrap_model_call(request, next)).await
    }

    async fn wrap_model_call_extended(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> langchain_core::Result<ExtendedModelResponse> {
        let context = request.context.clone();
        with_cost_scope(&context, self.inner.wrap_model_call_extended(request, next)).await
    }

    async fn wrap_tool_call(
        &self,
        request: ToolRequest,
        next: NextTool<'_>,
    ) -> langchain_core::Result<ToolOutput> {
        let context = request.context.clone();
        with_cost_scope(&context, self.inner.wrap_tool_call(request, next)).await
    }
}

/// Middleware that only charges the model calls of the agent it is on to
/// that agent's thread and graph, for agents without
/// [`CostTrackingMiddleware`](super::CostTrackingMiddleware) whose spend
/// the enclosing agent prices (such as the rubric grader).
#[derive(Debug, Default)]
pub struct CostScopeMiddleware;

#[async_trait]
impl Middleware for CostScopeMiddleware {
    fn name(&self) -> String {
        "CostScopeMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_wrap_tool_call()
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> langchain_core::Result<AiMessage> {
        let context = request.context.clone();
        with_cost_scope(&context, next.run(request)).await
    }

    async fn wrap_tool_call(
        &self,
        request: ToolRequest,
        next: NextTool<'_>,
    ) -> langchain_core::Result<ToolOutput> {
        let context = request.context.clone();
        with_cost_scope(&context, next.run(request)).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scopes_match_python() {
        assert_eq!(parent_checkpoint_scope("model:1"), "");
        assert_eq!(parent_checkpoint_scope("tools:1|model:2"), "tools:1");
        assert_eq!(owning_checkpoint_scope("tools:1"), "");
        assert_eq!(owning_checkpoint_scope("tools:1|2"), "");
        assert_eq!(owning_checkpoint_scope("a:1|tools:2"), "a:1");
        assert_eq!(owning_checkpoint_scope(""), "");
    }

    #[test]
    fn drains_by_thread_and_scope() {
        let make = |scope: &str| ModelCallRecord {
            message_id: None,
            usage_metadata: Value::Null,
            model_name: String::new(),
            provider: String::new(),
            scope: scope.into(),
            invocation_id: String::new(),
        };
        record("t-drain", make(""));
        record("t-drain", make("tools:1"));
        assert_eq!(drain_recorded_costs(Some("t-drain"), Some("tools:1")).len(), 1);
        assert!(restore_recorded_costs(Some("t-drain"), vec![make("x")]));
        let rest = drain_recorded_costs(Some("t-drain"), None);
        assert_eq!(rest.iter().map(|r| r.scope.as_str()).collect::<Vec<_>>(), ["x", ""]);
        assert!(!restore_recorded_costs(None, vec![make("")]));
    }
}
