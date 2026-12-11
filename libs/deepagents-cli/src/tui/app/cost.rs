//! Session cost: Python's `_set_session_cost`, provisional spend, the
//! footer total, `/cost` (`_format_cost_summary` and the breakdown modal)
//! and the session cost warning.

use std::collections::{HashMap, HashSet};

use crossterm::event::{KeyCode, KeyEvent};
use serde_json::{Map, Value};

use super::{App, Effect, Modal, Severity};
use crate::cost_tracking::{CostBreakdown, SessionCost, SessionCostTracker};
use crate::session_stats::{
    Fallback, Ledger, RecordedUsage, SessionStats, USAGE_KIND_ORDER, UsageMessage,
    classify_usage_kind, finalize_recorded_requests, format_cost, is_model_usage_event,
    record_message_usage, record_model_usage_event,
};

/// Python's `_PRICING_UNAVAILABLE_MESSAGE`.
const PRICING_UNAVAILABLE_MESSAGE: &str = "We couldn't calculate costs because the pricing \
     data failed to load. Reinstalling Deep Agents Code should restore cost estimates; see the \
     debug log for details. Untracked usage may still count toward subscription limits or incur \
     charges.";

/// The active thread's cost and usage details.
#[derive(Debug, Clone, Default)]
pub struct CostState {
    /// Python's `_thread_stats`: requests since this thread was loaded.
    pub thread_stats: SessionStats,
    /// Python's `_inflight_turn_stats` and `_inflight_thread_id`.
    pub inflight: Option<(String, SessionStats)>,
    /// Python's `recorded_usage_requests` of the running stream.
    pub ledger: Ledger,
    /// Python's `_session_cost_usd`.
    pub session_cost_usd: f64,
    /// Python's `_provisional_cost_usd`.
    pub provisional_cost_usd: f64,
    pub(super) provisional_by_request: HashMap<String, f64>,
    pub(super) settled: HashSet<String>,
    /// Python's `_session_cost_breakdown`.
    pub breakdown: Option<Value>,
    pub(super) restored_cost_usd: f64,
    pub(super) restored_side_cost_usd: f64,
    pub(super) has_restored_usage: bool,
    /// Python's `_thread_has_completed_turn`.
    pub has_completed_turn: bool,
    /// Python's `_server_pricing_ok`.
    pub server_pricing_ok: Option<bool>,
    pub(super) warning_shown: bool,
    /// Python's `_session_cost_warning_threshold_usd`.
    pub warning_threshold: f64,
    /// Python's `RemoteAgent._session_costs`: graph and side spend per
    /// thread.
    pub trackers: HashMap<String, SessionCostTracker>,
}

fn coerce(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 { value } else { 0.0 }
}

impl App {
    /// Python's `_displayed_cost_usd`.
    pub fn displayed_cost_usd(&self) -> f64 {
        self.cost.session_cost_usd + self.cost.provisional_cost_usd
    }

    fn has_unknown_restored_usage(&self) -> bool {
        self.cost.has_restored_usage && self.cost.restored_cost_usd <= 0.0
    }

    fn breakdown_has_unpriced_requests(&self) -> bool {
        let Some(breakdown) = self.cost.breakdown.as_ref().and_then(Value::as_object) else {
            return false;
        };
        let count = |key: &str| breakdown.get(key).filter(|v| v.is_i64() || v.is_u64())?.as_i64();
        matches!((count("request_count"), count("priced_request_count")), (Some(r), Some(p)) if p < r)
    }

    /// Python's `_thread_cost_is_partial`: the footer's warning marker.
    pub fn cost_is_partial(&self) -> bool {
        let stats = &self.cost.thread_stats;
        stats.priced_request_count < stats.request_count
            || self.has_unknown_restored_usage()
            || self.breakdown_has_unpriced_requests()
    }

    /// Python's `_set_session_cost`.
    pub fn set_session_cost(
        &mut self,
        cost_usd: f64,
        thread_id: &str,
        pricing_ok: Option<bool>,
        breakdown: Option<Value>,
        preserve_provisional: bool,
    ) {
        if !thread_id.is_empty() && thread_id != self.thread_id {
            tracing::debug!(
                "Ignoring a session cost total for thread {thread_id:?}; {:?} is active.",
                self.thread_id
            );
            return;
        }
        if pricing_ok.is_some() {
            self.cost.server_pricing_ok = pricing_ok;
        }
        self.cost.session_cost_usd = coerce(cost_usd);
        if breakdown.is_some() {
            self.cost.breakdown = breakdown;
        }
        if !preserve_provisional {
            self.cost.provisional_cost_usd = 0.0;
            let held: Vec<String> =
                self.cost.provisional_by_request.drain().map(|(k, _)| k).collect();
            self.cost.settled.extend(held);
        }
        let threshold = self.cost.warning_threshold;
        if !self.cost.warning_shown && 0.0 < threshold && threshold < self.cost.session_cost_usd {
            self.cost.warning_shown = true;
            self.modal =
                Some(Modal::CostWarning { cost_usd: self.cost.session_cost_usd, threshold });
        }
    }

    /// Python's `_reset_thread_usage`.
    pub fn reset_thread_usage(
        &mut self,
        cost_usd: f64,
        has_restored_model_usage: bool,
        breakdown: Option<Value>,
        side_cost_usd: f64,
    ) {
        self.cost.thread_stats = SessionStats::default();
        self.cost.breakdown = breakdown;
        self.cost.restored_cost_usd = coerce(cost_usd);
        self.cost.restored_side_cost_usd = coerce(side_cost_usd);
        self.cost.has_restored_usage =
            has_restored_model_usage || self.cost.restored_cost_usd > 0.0;
        self.cost.has_completed_turn = false;
        let threshold = self.cost.warning_threshold;
        self.cost.warning_shown = 0.0 < threshold && threshold < self.cost.restored_cost_usd;
        self.cost.settled.clear();
        let restored = self.cost.restored_cost_usd;
        self.reset_cache_state();
        self.set_session_cost(restored, "", None, None, false);
    }

    fn apply_provisional_delta(&mut self, delta: f64) {
        self.cost.provisional_cost_usd = (self.cost.provisional_cost_usd + delta).max(0.0);
    }

    /// Python's `_add_provisional_cost`.
    pub fn add_provisional_cost(
        &mut self,
        cost_usd: f64,
        request_id: Option<&str>,
        is_correction: bool,
    ) {
        if !cost_usd.is_finite() || cost_usd == 0.0 {
            return;
        }
        let Some(request_id) = request_id else {
            self.apply_provisional_delta(cost_usd);
            return;
        };
        let held = self.cost.provisional_by_request.get(request_id).copied().unwrap_or(0.0);
        let settled = self.cost.settled.contains(request_id);
        if held <= 0.0 && (cost_usd < 0.0 || (is_correction && settled)) {
            tracing::debug!("Dropping a stale provisional delta for {request_id:?}");
            return;
        }
        let applied = if cost_usd < 0.0 { cost_usd.max(-held) } else { cost_usd };
        let remaining = held + applied;
        if remaining > 0.0 {
            self.cost.provisional_by_request.insert(request_id.to_owned(), remaining);
        } else {
            self.cost.provisional_by_request.remove(request_id);
        }
        self.apply_provisional_delta(applied);
    }

    /// Python's `_apply_recorded_usage`.
    fn apply_recorded_usage(&mut self, recorded: Option<RecordedUsage>) {
        let Some(recorded) = recorded else { return };
        if let Some(cost) = recorded.cost_usd
            && cost != 0.0
        {
            self.add_provisional_cost(cost, recorded.request_id.as_deref(), recorded.is_correction);
        }
    }

    /// The turn's stats: Python's `turn_stats`, with the invocation.
    pub(super) fn begin_turn_stats(&mut self) {
        if self.cost.inflight.is_none() {
            let mut stats = SessionStats::default();
            stats.record_invocation(&self.model, &self.provider);
            self.cost.inflight = Some((self.thread_id.clone(), stats));
            self.cost.ledger.clear();
        }
    }

    /// Python's merge of `turn_stats` into `_thread_stats` at turn end.
    pub(super) fn end_turn_stats(&mut self, completed: bool) {
        finalize_recorded_requests(&mut self.cost.ledger);
        if let Some((thread_id, stats)) = self.cost.inflight.take()
            && thread_id == self.thread_id
        {
            self.cost.thread_stats.merge(&stats);
            if completed {
                self.cost.has_completed_turn = true;
            }
        }
    }

    /// Python's `record_message_usage` for one streamed message; returns
    /// the request's running token total for a visible main-agent reply.
    pub(super) fn record_stream_usage(
        &mut self,
        message: &UsageMessage,
        metadata: Option<&Map<String, Value>>,
        main: bool,
    ) -> Option<i64> {
        message.usage.as_ref()?;
        let kind = classify_usage_kind(main, metadata);
        let (model, provider) = (self.model.clone(), self.provider.clone());
        let fallback =
            Fallback { model: &model, provider: &provider, request_metadata: metadata, kind };
        let recorded = match &mut self.cost.inflight {
            Some((_, stats)) => {
                record_message_usage(stats, message, fallback, &mut self.cost.ledger, None, None)
            }
            None => None,
        };
        let tokens = recorded.as_ref().map(|r| r.request_tokens);
        self.apply_recorded_usage(recorded);
        tokens
    }

    /// The cost events of the custom stream; `true` when consumed.
    pub(super) fn on_cost_event(&mut self, data: &Value, main: bool) -> bool {
        if is_model_usage_event(data) {
            let (model, provider, thread) =
                (self.model.clone(), self.provider.clone(), self.thread_id.clone());
            let recorded = match &mut self.cost.inflight {
                Some((_, stats)) => record_model_usage_event(
                    stats,
                    data,
                    &thread,
                    &model,
                    &provider,
                    &mut self.cost.ledger,
                ),
                None => None,
            };
            self.apply_recorded_usage(recorded);
            return true;
        }
        if !main
            || data.get("type").and_then(Value::as_str)
                != Some(crate::cost_tracking::SESSION_COST_EVENT_TYPE)
        {
            return false;
        }
        let Some(total) = data.get("total").filter(|t| t.is_number()).and_then(Value::as_f64)
        else {
            return false;
        };
        if !total.is_finite() || total < 0.0 {
            return false;
        }
        let thread_id =
            data.get("thread_id").and_then(Value::as_str).unwrap_or_default().to_owned();
        let pricing_ok = data.get("pricing_ok").and_then(Value::as_bool);
        let breakdown = (data.get("version").and_then(Value::as_u64)
            == Some(crate::cost_tracking::SESSION_COST_EVENT_VERSION))
        .then(|| data.get("breakdown"))
        .flatten()
        .filter(|b| b.get("version").and_then(Value::as_u64) == Some(1))
        .cloned();
        // Python's `RemoteAgent` stream: the graph total joins the side
        // subtotal before it reaches the app.
        let owner = if thread_id.is_empty() { self.thread_id.clone() } else { thread_id.clone() };
        let tracker = self.cost.trackers.entry(owner).or_default();
        tracker.update_graph(&Value::from(total), breakdown.as_ref());
        let (total, breakdown) = match tracker.snapshot(false) {
            Some(cost) => (cost.total, cost.breakdown.map(|b| b.to_value())),
            None => (total, breakdown),
        };
        self.set_session_cost(total, &thread_id, pricing_ok, breakdown, false);
        true
    }

    fn snapshot_cost(cost: Option<SessionCost>) -> Option<(f64, Option<Value>, bool)> {
        cost.map(|c| (c.total, c.breakdown.map(|b| b.to_value()), c.cached))
    }

    /// Python's thread-load payload with `aget_session_cost`, then
    /// `_reset_thread_usage`.
    pub(super) fn restore_thread_usage(
        &mut self,
        thread_id: &str,
        values: &std::collections::BTreeMap<String, Value>,
        has_usage: bool,
        side: Option<CostBreakdown>,
    ) {
        let raw = values.get(crate::cost_tracking::COST_USD_KEY).cloned().unwrap_or(Value::Null);
        let raw_breakdown = values.get(crate::cost_tracking::COST_BREAKDOWN_KEY).cloned();
        let tracker = self.cost.trackers.entry(thread_id.to_owned()).or_default();
        tracker.update_graph(&raw, raw_breakdown.as_ref());
        tracker.update_side(side);
        let side_total = tracker.side_breakdown.as_ref().map_or(0.0, |s| s.total_cost_usd);
        let (cost, breakdown) = match Self::snapshot_cost(tracker.snapshot(false)) {
            Some((total, breakdown, _)) => (total, breakdown),
            None => (raw.as_f64().unwrap_or(0.0), raw_breakdown.filter(Value::is_object)),
        };
        self.reset_thread_usage(cost, has_usage || cost > 0.0, breakdown, side_total);
    }

    /// Python's `aget_session_cost` after a turn.
    pub(super) fn sync_session_cost(
        &mut self,
        thread_id: &str,
        values: &std::collections::BTreeMap<String, Value>,
        side: Option<CostBreakdown>,
    ) {
        let raw = values.get(crate::cost_tracking::COST_USD_KEY).cloned().unwrap_or(Value::Null);
        let raw_breakdown = values.get(crate::cost_tracking::COST_BREAKDOWN_KEY).cloned();
        let tracker = self.cost.trackers.entry(thread_id.to_owned()).or_default();
        let settled = tracker.update_graph(&raw, raw_breakdown.as_ref());
        tracker.update_side(side);
        let snapshot = Self::snapshot_cost(tracker.snapshot(!settled));
        if thread_id != self.thread_id {
            return;
        }
        match snapshot {
            Some((total, breakdown, cached)) => {
                self.set_session_cost(total, "", None, breakdown, cached);
            }
            None => self.sync_session_cost_from_state(values),
        }
    }

    /// Python's `_refresh_side_cost`, then `get_cached_session_cost`.
    pub(super) fn side_cost_refreshed(
        &mut self,
        thread_id: &str,
        breakdown: Option<CostBreakdown>,
    ) {
        let tracker = self.cost.trackers.entry(thread_id.to_owned()).or_default();
        tracker.update_side(breakdown);
        if let Some((total, breakdown, _)) = Self::snapshot_cost(tracker.snapshot(false)) {
            self.set_session_cost(total, thread_id, None, breakdown, true);
        }
    }

    /// Python's `_sync_session_cost_from_state`.
    pub(super) fn sync_session_cost_from_state(
        &mut self,
        values: &std::collections::BTreeMap<String, Value>,
    ) {
        let Some(cost) = values.get(crate::cost_tracking::COST_USD_KEY) else { return };
        let breakdown =
            values.get(crate::cost_tracking::COST_BREAKDOWN_KEY).filter(|b| b.is_object()).cloned();
        self.set_session_cost(cost.as_f64().unwrap_or(0.0), "", None, breakdown, false);
    }

    fn pricing_is_broken(&self) -> bool {
        match self.cost.server_pricing_ok {
            Some(ok) => !ok,
            None => !crate::cost_tracking::pricing_data_available(),
        }
    }

    /// Python's `_current_side_cost_usd`: side-question and naming spend
    /// since this thread was loaded.
    fn current_side_cost_usd(&self) -> f64 {
        let side = self
            .cost
            .trackers
            .get(&self.thread_id)
            .and_then(|t| t.side_breakdown.as_ref())
            .map_or(0.0, |s| s.total_cost_usd);
        (coerce(side) - self.cost.restored_side_cost_usd).max(0.0)
    }

    fn priced_agent_request_line(&self) -> String {
        let stats = &self.cost.thread_stats;
        let mut line = format!(
            "Priced agent requests: {} of {}.",
            stats.priced_request_count, stats.request_count
        );
        if self.current_side_cost_usd() > 0.0 {
            line.push_str(" Side questions and thread names are counted separately.");
        }
        line
    }

    fn unpriced_request_lines(&self) -> Vec<String> {
        let stats = &self.cost.thread_stats;
        let mut lines = vec!["Pricing was unavailable for:".to_owned()];
        let mut named = 0;
        for (_, model) in &stats.per_model {
            let count = model.request_count - model.priced_request_count;
            if count <= 0 {
                continue;
            }
            named += count;
            let label = if model.provider.is_empty() {
                model.model_name.clone()
            } else {
                format!("{}:{}", model.provider, model.model_name)
            };
            let noun = if count == 1 { "request" } else { "requests" };
            lines.push(format!("- {label} \u{2014} {count} {noun}"));
        }
        let unknown = stats.request_count - stats.priced_request_count - named;
        if unknown > 0 {
            let noun = if unknown == 1 { "request" } else { "requests" };
            lines.push(format!("- Unknown model \u{2014} {unknown} {noun}"));
        }
        lines
    }

    /// Python's `_format_cost_summary`.
    pub fn format_cost_summary(&self) -> String {
        let displayed = self.displayed_cost_usd();
        let stats = &self.cost.thread_stats;
        let (requests, priced) = (stats.request_count, stats.priced_request_count);
        let unknown_restored = self.has_unknown_restored_usage();
        if displayed <= 0.0 && priced == 0 {
            if requests == 0 {
                if unknown_restored {
                    return "Cost estimate unavailable\n\nEarlier model usage was restored for this \
                            thread, but its request and pricing details were not persisted. This \
                            does not mean the usage was free."
                        .into();
                }
                if self.cost.has_completed_turn {
                    return "We couldn't track the requests so far because the provider didn't \
                            report token usage. Requests from providers that report usage will \
                            appear here."
                        .into();
                }
                return "No model usage recorded for this thread yet.".into();
            }
            let mut lines = vec![if self.pricing_is_broken() {
                PRICING_UNAVAILABLE_MESSAGE.to_owned()
            } else {
                "We couldn't calculate costs for the requests so far because pricing isn't \
                 available for the models used. Unpriced usage may still count toward \
                 subscription limits or incur charges."
                    .to_owned()
            }];
            if unknown_restored {
                lines.push(String::new());
                lines.push(
                    "Earlier restored model usage also has no persisted request or pricing details."
                        .into(),
                );
            }
            return lines.join("\n");
        }
        let has_unpriced = priced < requests;
        let partial = self.cost_is_partial();
        let heading =
            if partial { "Estimated cost for priced requests" } else { "Estimated thread cost" };
        let mut lines = vec![format!("{heading}: {}", format_cost(displayed))];
        if has_unpriced {
            lines.push(String::new());
            lines.push(self.priced_agent_request_line());
            lines.push(String::new());
            lines.extend(self.unpriced_request_lines());
        }
        if unknown_restored {
            lines.push(String::new());
            lines.push(
                "Earlier restored model usage has no persisted request or pricing details.".into(),
            );
        }
        if has_unpriced && self.pricing_is_broken() {
            lines.push(String::new());
            lines.push(PRICING_UNAVAILABLE_MESSAGE.into());
        }
        if partial {
            lines.push("The full thread cost may be higher.".into());
        }
        let priced_kinds: Vec<_> = USAGE_KIND_ORDER
            .iter()
            .filter_map(|kind| stats.per_kind.get(kind).map(|s| (*kind, s)))
            .filter(|(_, s)| s.priced_request_count > 0)
            .collect();
        let side = self.current_side_cost_usd();
        if !priced_kinds.is_empty() || side > 0.0 {
            lines.push(String::new());
            lines.push("By type since this thread was loaded:".into());
            for (kind, kind_stats) in &priced_kinds {
                lines.push(format!("- {}: {}", kind.label(), format_cost(kind_stats.cost_usd)));
            }
            if side > 0.0 {
                lines.push(format!("- Side questions and thread names: {}", format_cost(side)));
            }
        }
        let priced_models: Vec<_> =
            stats.per_model.iter().map(|(_, m)| m).filter(|m| m.priced_request_count > 0).collect();
        if !priced_models.is_empty() {
            lines.push(String::new());
            lines.push("By model since this thread was loaded:".into());
            for model in &priced_models {
                let label = if model.provider.is_empty() {
                    model.model_name.clone()
                } else {
                    format!("{}:{}", model.provider, model.model_name)
                };
                lines.push(format!("- {label}: {}", format_cost(model.cost_usd)));
            }
        } else if displayed > 0.0 && priced_kinds.is_empty() && self.cost.restored_cost_usd > 0.0 {
            lines.push("Per-type and per-model details are unavailable for restored usage.".into());
        }
        if (!priced_kinds.is_empty() || !priced_models.is_empty())
            && self.cost.restored_cost_usd > 0.0
        {
            lines.push("Restored usage is included only in the total above.".into());
        }
        let current = (self.cost.session_cost_usd - self.cost.restored_cost_usd).max(0.0);
        let gap = current - side - stats.total_cost_usd;
        if gap > (current * 1e-6).max(1e-9) {
            lines.push(
                "Some current-session usage is included only in the total because detailed usage \
                 metadata was unavailable."
                    .into(),
            );
        }
        if displayed <= 0.0 && !has_unpriced && !unknown_restored {
            let summary = if priced == 1 {
                "The recorded request was priced at $0.00.".to_owned()
            } else {
                format!("All {priced} recorded requests were priced at $0.00.")
            };
            lines.push(format!(
                "{summary} Your provider's bill may still differ due to subscriptions, credits, \
                 or fees not represented here."
            ));
        }
        lines.join("\n")
    }

    /// Python's `_format_cost_modal`.
    pub fn format_cost_modal(&self) -> String {
        let table = crate::tui::cost_breakdown::format_cost_breakdown_table(
            self.cost.session_cost_usd,
            self.cost.breakdown.as_ref(),
        );
        let summary = self
            .format_cost_summary()
            .lines()
            .map(super::tools::escape_markdown)
            .collect::<Vec<_>>()
            .join("  \n");
        if table.is_empty() { summary } else { format!("{table}\n\n{summary}") }
    }

    /// Python's `action_open_cost_breakdown`.
    pub(super) fn open_cost_breakdown(&mut self) -> Vec<Effect> {
        if matches!(self.modal, Some(Modal::CostBreakdown)) {
            return Vec::new();
        }
        if self.format_cost_modal().is_empty() {
            self.notify("No cost details to show for this session yet.", Severity::Information, 5);
            return Vec::new();
        }
        self.modal = Some(Modal::CostBreakdown);
        Vec::new()
    }

    /// Keys of the breakdown and warning modals.
    pub(super) fn cost_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        match (&self.modal, key.code) {
            (Some(Modal::CostBreakdown), KeyCode::Esc)
            | (Some(Modal::CostWarning { .. }), KeyCode::Esc | KeyCode::Enter) => {
                self.modal = None;
                Vec::new()
            }
            (Some(Modal::CostBreakdown), KeyCode::Char('c')) => {
                let text = self.format_cost_modal();
                self.notify("Token and cost breakdown copied", Severity::Information, 2);
                vec![Effect::Copy(text)]
            }
            _ => Vec::new(),
        }
    }
}
