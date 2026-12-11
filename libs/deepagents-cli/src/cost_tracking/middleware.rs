//! Python's `CostTrackingMiddleware`, `CostState` and
//! `prepare_operation_cost`.

use std::collections::BTreeMap;

use async_trait::async_trait;
use langchain::agents::middleware::{
    Hook, Hooks, Middleware, ModelRequest, NextModel, NextTool, ToolRequest,
};
use langchain::agents::{AgentState, AgentUpdate, StateSchema, ToolOutput, register_reducer};
use langchain_core::messages::{AiMessage, Message};
use langgraph::Context;
use serde_json::{Map, Value, json};

use super::breakdown::{
    COST_BREAKDOWN_VERSION, CostBreakdown, breakdown_for_estimate, empty_cost_breakdown,
    merge_cost_breakdowns,
};
use super::estimate::{
    estimate_cost_detail, pricing_data_available, resolve_message_model, resolve_pricing_provider,
    warm_pricing,
};
use super::recorder::{
    ModelCallRecord, drain_recorded_costs, owning_checkpoint_scope, parent_checkpoint_scope,
    restore_recorded_costs, with_cost_scope,
};
use super::{SESSION_COST_EVENT_TYPE, SESSION_COST_EVENT_VERSION};

/// Python's `CostState._session_cost_usd`: the thread's cumulative
/// estimated USD cost, private and additive.
pub const COST_USD_KEY: &str = "_session_cost_usd";

/// Python's `CostState._session_cost_breakdown`: the thread-wide
/// structured estimate, private and merged.
pub const COST_BREAKDOWN_KEY: &str = "_session_cost_breakdown";

/// Python's `CostState._session_cost_transfers`: completed nested totals
/// waiting for the graph that owns them, keyed by the nested graph's scope.
pub const COST_TRANSFERS_KEY: &str = "_session_cost_transfers";

/// Python's `ResumeState._model_spec`, the checkpointed `provider:model`.
const MODEL_SPEC_KEY: &str = "_model_spec";

fn add_cost(prior: Option<Value>, value: Value) -> Value {
    let prior = prior.and_then(|v| v.as_f64()).unwrap_or(0.0);
    match value.as_f64() {
        Some(value) => Value::from(prior + value),
        None => value,
    }
}

fn merge_breakdown(prior: Option<Value>, value: Value) -> Value {
    merge_cost_breakdowns(prior.as_ref(), Some(&value)).to_value()
}

fn or_transfers(prior: Option<Value>, value: Value) -> Value {
    let mut merged = prior.and_then(|v| v.as_object().cloned()).unwrap_or_default();
    if let Value::Object(entries) = value {
        merged.extend(entries);
    }
    Value::Object(merged)
}

/// Gives the cost channels their reducers (`operator.add`,
/// `_merge_cost_breakdowns` and `operator.or_`).
pub fn register_reducers() {
    register_reducer(COST_USD_KEY, add_cost);
    register_reducer(COST_BREAKDOWN_KEY, merge_breakdown);
    register_reducer(COST_TRANSFERS_KEY, or_transfers);
}

fn finite_number(value: Option<&Value>) -> Option<f64> {
    value.filter(|v| v.is_number()).and_then(Value::as_f64).filter(|v| v.is_finite())
}

/// Python's `_checkpointed_model_spec`: `(model, provider)` of the
/// checkpointed `_model_spec`.
fn checkpointed_model_spec(data: &BTreeMap<String, Value>) -> (String, String) {
    let Some(spec) = data.get(MODEL_SPEC_KEY).and_then(Value::as_str).filter(|s| !s.is_empty())
    else {
        return (String::new(), String::new());
    };
    match spec.split_once(':') {
        Some((provider, model)) => (model.to_owned(), provider.to_owned()),
        None => (spec.to_owned(), String::new()),
    }
}

/// Python's `_pricing_target`, with the session's model as the last
/// resort (Python's `runtime_state`).
fn pricing_target(
    model_name: &str,
    provider: &str,
    fallback: &(String, String),
    runtime: &(String, String),
) -> (String, String) {
    let mut model = if model_name.is_empty() { fallback.0.clone() } else { model_name.to_owned() };
    let mut provider = if provider.is_empty() { fallback.1.clone() } else { provider.to_owned() };
    if model.is_empty() {
        model = runtime.0.clone();
        if provider.is_empty() {
            provider = runtime.1.clone();
        }
    }
    (model, provider)
}

/// Python's `_has_legacy_cost_history`: whether the thread has spend from
/// before breakdowns were kept.
fn has_legacy_cost_history(state: &AgentState, current: Option<usize>) -> bool {
    let breakdown = state.data.get(COST_BREAKDOWN_KEY);
    if breakdown.and_then(|b| b.get("version")).and_then(Value::as_u64)
        == Some(COST_BREAKDOWN_VERSION)
    {
        return false;
    }
    finite_number(state.data.get(COST_USD_KEY)).is_some_and(|cost| cost > 0.0)
        || state
            .messages
            .iter()
            .enumerate()
            .any(|(index, message)| matches!(message, Message::Ai(_)) && Some(index) != current)
}

fn latest_ai_message(messages: &[Message]) -> Option<(usize, &AiMessage)> {
    messages.iter().enumerate().rev().find_map(|(index, message)| match message {
        Message::Ai(ai) => Some((index, ai)),
        _ => None,
    })
}

fn usage_value(message: &AiMessage) -> Option<Value> {
    message.usage.as_ref().and_then(|usage| serde_json::to_value(usage).ok())
}

/// What a charge writes, before it becomes a state update.
#[derive(Default)]
struct Charge {
    breakdown: Option<CostBreakdown>,
    transfers: Option<Map<String, Value>>,
    cost_usd: Option<f64>,
}

impl Charge {
    fn into_hook(self) -> langchain_core::Result<Hook> {
        let mut hook = Hook::default();
        if let Some(breakdown) = self.breakdown {
            hook = hook.set(COST_BREAKDOWN_KEY, breakdown.to_value())?;
        }
        if let Some(cost) = self.cost_usd {
            hook = hook.set(COST_USD_KEY, cost)?;
        }
        if let Some(transfers) = self.transfers {
            hook.update = hook.update.overwrite(COST_TRANSFERS_KEY, Value::Object(transfers))?;
        }
        Ok(hook)
    }
}

/// Python's `CostTrackingMiddleware`: prices the thread's recorded
/// requests after each model step and at the end of the run, adds them to
/// the checkpointed totals and streams `session_cost` events. A nested one
/// (on a subagent) zeroes its totals at the start and hands them to the
/// graph that ran it when it ends.
pub struct CostTrackingMiddleware {
    nested: bool,
    runtime_model: (String, String),
}

impl CostTrackingMiddleware {
    /// The main agent's, with the session's model and provider as Python's
    /// `runtime_state` fallback.
    pub fn new(model_name: &str, provider: &str) -> Self {
        register_reducers();
        Self { nested: false, runtime_model: (model_name.to_owned(), provider.to_owned()) }
    }

    /// A subagent's, Python's `CostTrackingMiddleware(nested=True)`.
    pub fn nested(model_name: &str, provider: &str) -> Self {
        Self { nested: true, ..Self::new(model_name, provider) }
    }

    /// Python's `_charge`.
    fn charge(
        &self,
        state: &AgentState,
        context: &Context,
        price_latest_message: bool,
    ) -> Option<Charge> {
        let thread_id = context.thread_id().filter(|id| !id.is_empty()).map(str::to_owned);
        let fallback = checkpointed_model_spec(&state.data);
        let latest = if price_latest_message { latest_ai_message(&state.messages) } else { None };
        let message = latest.map(|(_, message)| message);
        let main_message_id = message.and_then(|m| m.id.clone());
        let owner_scope = parent_checkpoint_scope(&context.checkpoint_ns());

        let mut transferred_usd = 0.0;
        let mut transferred_breakdown =
            empty_cost_breakdown(!has_legacy_cost_history(state, latest.map(|(i, _)| i)));
        let transfers = state
            .data
            .get(COST_TRANSFERS_KEY)
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let mut remaining_transfers = transfers.clone();
        let mut claimed_transfer = false;
        for (source_scope, transfer) in &transfers {
            let Some(transfer) = transfer.as_object() else { continue };
            let cost = finite_number(transfer.get("cost_usd")).filter(|c| *c >= 0.0);
            let owned = transfer.get("owner_scope").and_then(Value::as_str) == Some(&owner_scope);
            let breakdown = transfer.get("breakdown").filter(|b| b.is_object());
            let Some(cost) = cost.filter(|c| owned && (*c > 0.0 || breakdown.is_some())) else {
                continue;
            };
            transferred_usd += cost;
            let fallback_breakdown = empty_cost_breakdown(false).to_value();
            transferred_breakdown = merge_cost_breakdowns(
                Some(&transferred_breakdown.to_value()),
                Some(breakdown.unwrap_or(&fallback_breakdown)),
            );
            remaining_transfers.remove(source_scope);
            claimed_transfer = true;
        }

        let mut delta_usd = 0.0;
        let mut breakdown = empty_cost_breakdown(true);
        let mut represented_ids: Vec<String> = Vec::new();
        let mut represented_count = 0usize;
        let mut pricing_attempted = false;
        let scope = self.nested.then(|| owner_scope.clone());
        let drained = drain_recorded_costs(thread_id.as_deref(), scope.as_deref());
        for record in &drained {
            let mut provider = record.provider.clone();
            if main_message_id.is_some() && record.message_id == main_message_id {
                provider = resolve_pricing_provider(Some(&provider), &fallback.1, true);
            }
            pricing_attempted = true;
            let (model, target_provider) =
                pricing_target(&record.model_name, &provider, &fallback, &self.runtime_model);
            let estimate =
                estimate_cost_detail(Some(&record.usage_metadata), &model, &target_provider);
            let defer_to_message = price_latest_message
                && main_message_id.is_some()
                && record.message_id == main_message_id
                && estimate.is_none();
            if !defer_to_message {
                let one = breakdown_for_estimate(
                    estimate.as_ref(),
                    Some(&record.usage_metadata),
                    &target_provider,
                    true,
                );
                breakdown =
                    merge_cost_breakdowns(Some(&breakdown.to_value()), Some(&one.to_value()));
                represented_count += 1;
                if let Some(id) = &record.message_id {
                    represented_ids.push(id.clone());
                }
            }
            match estimate {
                Some(estimate) => delta_usd += estimate.total_cost_usd,
                None => tracing::debug!(
                    "Dropping an unpriceable request from the session total: model={} provider={}",
                    crate::paths::py_repr(&record.model_name),
                    crate::paths::py_repr(&provider)
                ),
            }
        }
        if price_latest_message && let Some(message) = message {
            let already_represented = match &message.id {
                Some(id) => represented_ids.contains(id),
                None => represented_count > 0,
            };
            if message.id.is_none() && already_represented {
                tracing::debug!(
                    "Not pricing an unidentified main response from state; a drained record may \
                     already cover it."
                );
            }
            if !already_represented {
                let (model_name, provider) = resolve_message_model(
                    &message.response_metadata,
                    &fallback.0,
                    &fallback.1,
                    true,
                );
                pricing_attempted = true;
                let usage = usage_value(message);
                let (model, target_provider) =
                    pricing_target(&model_name, &provider, &fallback, &self.runtime_model);
                let estimate = estimate_cost_detail(usage.as_ref(), &model, &target_provider);
                let one = breakdown_for_estimate(
                    estimate.as_ref(),
                    usage.as_ref(),
                    &target_provider,
                    true,
                );
                breakdown =
                    merge_cost_breakdowns(Some(&breakdown.to_value()), Some(&one.to_value()));
                if let Some(estimate) = estimate {
                    delta_usd += estimate.total_cost_usd;
                }
            }
        }
        delta_usd += transferred_usd;
        let breakdown = merge_cost_breakdowns(
            Some(&transferred_breakdown.to_value()),
            Some(&breakdown.to_value()),
        );
        let has_breakdown = breakdown.request_count > 0;
        if !self.nested && (delta_usd > 0.0 || pricing_attempted || has_breakdown) {
            let pricing_ok = pricing_data_available();
            if delta_usd > 0.0 || has_breakdown || !pricing_ok {
                emit_total(state, context, delta_usd, &breakdown, pricing_ok);
            }
        }
        if delta_usd <= 0.0 && !claimed_transfer && !has_breakdown {
            return None;
        }
        Some(Charge {
            breakdown: (has_breakdown || claimed_transfer).then_some(breakdown),
            transfers: claimed_transfer.then_some(remaining_transfers),
            cost_usd: (delta_usd > 0.0).then_some(delta_usd),
        })
    }

    /// Python's `_after_agent_update`.
    fn after_agent_charge(&self, state: &AgentState, context: &Context) -> Option<Charge> {
        let mut charge = self.charge(state, context, false);
        if !self.nested {
            return charge;
        }
        let prior_usd = finite_number(state.data.get(COST_USD_KEY)).unwrap_or(0.0);
        let delta_usd = charge.as_ref().and_then(|c| c.cost_usd).unwrap_or(0.0);
        let total_usd = prior_usd.max(0.0) + delta_usd;
        let delta_breakdown =
            charge.as_ref().and_then(|c| c.breakdown.as_ref()).map(CostBreakdown::to_value);
        let total_breakdown =
            merge_cost_breakdowns(state.data.get(COST_BREAKDOWN_KEY), delta_breakdown.as_ref());
        let scope = parent_checkpoint_scope(&context.checkpoint_ns());
        let has_breakdown = total_breakdown.request_count > 0;
        if !scope.is_empty() && (total_usd > 0.0 || has_breakdown) {
            let mut transfers = match charge.as_ref().and_then(|c| c.transfers.clone()) {
                Some(pending) => pending,
                None => state
                    .data
                    .get(COST_TRANSFERS_KEY)
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default(),
            };
            transfers.insert(
                scope.clone(),
                json!({
                    "owner_scope": owning_checkpoint_scope(&scope),
                    "cost_usd": total_usd,
                    "breakdown": total_breakdown.to_value(),
                }),
            );
            charge.get_or_insert_with(Charge::default).transfers = Some(transfers);
        }
        charge
    }
}

/// Python's `_emit_total`: the thread's absolute total, as a custom stream
/// event.
fn emit_total(
    state: &AgentState,
    context: &Context,
    delta_usd: f64,
    breakdown: &CostBreakdown,
    pricing_ok: bool,
) {
    let prior_usd = finite_number(state.data.get(COST_USD_KEY)).unwrap_or(0.0);
    let absolute =
        merge_cost_breakdowns(state.data.get(COST_BREAKDOWN_KEY), Some(&breakdown.to_value()));
    let event = json!({
        "type": SESSION_COST_EVENT_TYPE,
        "version": SESSION_COST_EVENT_VERSION,
        "total": prior_usd.max(0.0) + delta_usd,
        "breakdown": absolute.to_value(),
        "thread_id": context.thread_id().unwrap_or_default(),
        "pricing_ok": pricing_ok,
    });
    if let Err(error) = context.emit(event) {
        tracing::debug!("Could not emit the session cost event: {error}");
    }
}

/// The cost channels of the state, Python's `CostState`.
fn cost_state_schema() -> langchain_core::Result<StateSchema> {
    Ok(StateSchema::from_json_schema(json!({
        "type": "object",
        "properties": {
            COST_USD_KEY: {"type": "number"},
            COST_BREAKDOWN_KEY: {"type": "object"},
            COST_TRANSFERS_KEY: {"type": "object"},
        }
    }))?
    .private(COST_USD_KEY)
    .private(COST_BREAKDOWN_KEY)
    .omit_from_input(COST_TRANSFERS_KEY))
}

#[async_trait]
impl Middleware for CostTrackingMiddleware {
    fn name(&self) -> String {
        "CostTrackingMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_before_agent().with_after_model().with_after_agent().with_wrap_tool_call()
    }

    fn state_schema(&self) -> langchain_core::Result<Option<StateSchema>> {
        cost_state_schema().map(Some)
    }

    async fn before_agent(
        &self,
        _state: &AgentState,
        _context: &Context,
    ) -> langchain_core::Result<Hook> {
        warm_pricing();
        if !self.nested {
            return Ok(Hook::default());
        }
        Ok(Hook {
            update: AgentUpdate::default()
                .overwrite(COST_USD_KEY, 0.0)?
                .overwrite(COST_BREAKDOWN_KEY, empty_cost_breakdown(true).to_value())?,
            ..Hook::default()
        })
    }

    async fn after_model(
        &self,
        state: &AgentState,
        context: &Context,
    ) -> langchain_core::Result<Hook> {
        match self.charge(state, context, true).map(Charge::into_hook) {
            None => Ok(Hook::default()),
            Some(Ok(hook)) => Ok(hook),
            Some(Err(error)) => {
                tracing::warn!("Cost tracking failed to charge a model step: {error}");
                Ok(Hook::default())
            }
        }
    }

    async fn after_agent(
        &self,
        state: &AgentState,
        context: &Context,
    ) -> langchain_core::Result<Hook> {
        match self.after_agent_charge(state, context).map(Charge::into_hook) {
            None => Ok(Hook::default()),
            Some(Ok(hook)) => Ok(hook),
            Some(Err(error)) => {
                tracing::warn!("Cost tracking failed to charge the completed agent run: {error}");
                Ok(Hook::default())
            }
        }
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

/// Python's `PreparedOperationCost`: the priced spend of an operation run
/// outside a turn (such as `/offload`), to write with its checkpoint
/// update and then [`commit`](Self::commit), or
/// [`rollback`](Self::rollback) to return its records.
pub struct PreparedOperationCost {
    /// The thread.
    pub thread_id: String,
    /// The drained records.
    pub records: Vec<ModelCallRecord>,
    /// The spend in USD.
    pub delta_usd: f64,
    /// Its breakdown.
    pub breakdown: CostBreakdown,
    settled: bool,
}

impl PreparedOperationCost {
    /// Python's `update`: the cost channels to write.
    pub fn update(&self) -> Map<String, Value> {
        let mut update = Map::new();
        if self.breakdown.request_count > 0 {
            update.insert(COST_BREAKDOWN_KEY.into(), self.breakdown.to_value());
        }
        if self.delta_usd > 0.0 {
            update.insert(COST_USD_KEY.into(), self.delta_usd.into());
        }
        update
    }

    /// Returns the records to the recorder after a failed checkpoint
    /// update.
    pub fn rollback(&mut self) {
        if self.settled {
            return;
        }
        self.settled = true;
        if !restore_recorded_costs(Some(&self.thread_id), std::mem::take(&mut self.records)) {
            tracing::warn!(
                "Could not restore operation cost record(s) after a failed checkpoint update; \
                 ${:.6} is dropped from the thread total",
                self.delta_usd
            );
        }
    }

    /// Marks the spend as written.
    pub fn commit(&mut self) {
        self.settled = true;
    }
}

impl Drop for PreparedOperationCost {
    fn drop(&mut self) {
        if !self.settled {
            tracing::warn!(
                "Operation cost prepare for thread {} was abandoned without commit or rollback; \
                 ${:.6} across {} record(s) is lost from the thread total",
                self.thread_id,
                self.delta_usd,
                self.records.len()
            );
        }
    }
}

/// Python's `prepare_operation_cost`: drains and prices the thread's
/// records for an operation outside a turn.
pub fn prepare_operation_cost(
    state: &AgentState,
    thread_id: &str,
    runtime_model: (&str, &str),
) -> PreparedOperationCost {
    let records = drain_recorded_costs(Some(thread_id), None);
    let fallback = checkpointed_model_spec(&state.data);
    let runtime = (runtime_model.0.to_owned(), runtime_model.1.to_owned());
    let mut delta_usd = 0.0;
    let mut breakdown = empty_cost_breakdown(!has_legacy_cost_history(state, None));
    for record in &records {
        let (model, provider) =
            pricing_target(&record.model_name, &record.provider, &fallback, &runtime);
        let estimate = estimate_cost_detail(Some(&record.usage_metadata), &model, &provider);
        let one = breakdown_for_estimate(
            estimate.as_ref(),
            Some(&record.usage_metadata),
            &provider,
            true,
        );
        breakdown = merge_cost_breakdowns(Some(&breakdown.to_value()), Some(&one.to_value()));
        match estimate {
            Some(estimate) => delta_usd += estimate.total_cost_usd,
            None => tracing::warn!(
                "No pricing for operation model call {} (provider {}); its cost is omitted from \
                 the thread total",
                crate::paths::py_repr(&record.model_name),
                crate::paths::py_repr(&record.provider)
            ),
        }
    }
    PreparedOperationCost {
        thread_id: thread_id.to_owned(),
        records,
        delta_usd,
        breakdown,
        settled: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_spec_splits_like_python_partition() {
        let mut data = BTreeMap::new();
        data.insert(MODEL_SPEC_KEY.to_owned(), json!("anthropic:claude-x"));
        assert_eq!(checkpointed_model_spec(&data), ("claude-x".into(), "anthropic".into()));
        data.insert(MODEL_SPEC_KEY.to_owned(), json!("solo"));
        assert_eq!(checkpointed_model_spec(&data), ("solo".into(), String::new()));
    }

    #[test]
    fn reducers_add_merge_and_union() {
        assert_eq!(add_cost(Some(json!(1.5)), json!(2.0)), json!(3.5));
        assert_eq!(add_cost(None, json!(2.0)), json!(2.0));
        let merged = or_transfers(Some(json!({"a": 1})), json!({"b": 2}));
        assert_eq!(merged, json!({"a": 1, "b": 2}));
    }
}
