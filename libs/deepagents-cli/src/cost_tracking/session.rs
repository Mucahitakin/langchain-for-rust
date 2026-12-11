//! Python's `client/session_cost.py`: the session's displayed total, from
//! the main task's checkpointed cost and the side questions' subtotal.

use serde_json::Value;

use super::breakdown::{CostBreakdown, merge_cost_breakdowns};

/// Python's `SessionCost`: what the status bar and `/cost` show.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionCost {
    /// Main-task and side-question spend in USD.
    pub total: f64,
    /// The combined breakdown, if any source reported one.
    pub breakdown: Option<CostBreakdown>,
    /// No fresh checkpoint was available to settle provisional usage.
    pub cached: bool,
}

/// Python's `SessionCostTracker`: each source kept on its own, so a late
/// update cannot erase spend.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionCostTracker {
    /// The highest main-task spend accepted, `None` before any.
    pub graph_total: Option<f64>,
    /// The breakdown that came with it.
    pub graph_breakdown: Option<Value>,
    /// The newest cumulative side-question breakdown.
    pub side_breakdown: Option<CostBreakdown>,
}

impl SessionCostTracker {
    /// Python's `update_graph`: adopts a main-task total (from a checkpoint
    /// or a `session_cost` event) unless it is lower than one already
    /// seen; `false` when `total` is not a finite number.
    pub fn update_graph(&mut self, total: &Value, breakdown: Option<&Value>) -> bool {
        let Some(total) = total.as_f64().filter(|t| total.is_number() && t.is_finite()) else {
            return false;
        };
        if self.graph_total.is_none_or(|current| total >= current) {
            self.graph_total = Some(total.max(0.0));
            self.graph_breakdown = breakdown.filter(|b| b.is_object()).cloned();
        }
        true
    }

    /// Python's `update_side`: keeps the newest cumulative side usage.
    pub fn update_side(&mut self, incoming: Option<CostBreakdown>) {
        let Some(incoming) = incoming else { return };
        let newer = self.side_breakdown.as_ref().is_none_or(|current| {
            (incoming.request_count, incoming.total_cost_usd)
                >= (current.request_count, current.total_cost_usd)
        });
        if newer {
            self.side_breakdown = Some(incoming);
        }
    }

    /// Python's `snapshot`: the combined total, `None` before any usage.
    pub fn snapshot(&self, cached: bool) -> Option<SessionCost> {
        if self.graph_total.is_none() && self.side_breakdown.is_none() {
            return None;
        }
        let side = self.side_breakdown.as_ref();
        let graph_breakdown = || {
            self.graph_breakdown
                .as_ref()
                .and_then(|b| serde_json::from_value::<CostBreakdown>(b.clone()).ok())
        };
        Some(SessionCost {
            total: self.graph_total.unwrap_or(0.0) + side.map_or(0.0, |s| s.total_cost_usd),
            breakdown: match side {
                Some(side) => Some(merge_cost_breakdowns(
                    self.graph_breakdown.as_ref(),
                    Some(&side.to_value()),
                )),
                None => graph_breakdown(),
            },
            cached,
        })
    }
}
