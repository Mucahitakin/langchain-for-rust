//! Python's `cost_tracking`: estimated USD spend of each model request,
//! priced with the vendored genai-prices catalog (see [`crate::pricing`]),
//! summed into the thread's checkpoint and streamed to clients.
//!
//! Requests are recorded by [`RecordingChatModel`], which the model factory
//! puts around every model it builds (Python's process-wide callback
//! handler), and charged by [`CostTrackingMiddleware`].

mod breakdown;
mod estimate;
mod middleware;
mod recorder;
mod session;

pub use breakdown::{
    COST_BREAKDOWN_VERSION, CostBreakdown, PricedCostComplete, breakdown_for_estimate,
    empty_cost_breakdown, merge_cost_breakdowns,
};
pub use estimate::{
    CostEstimate, cache_token_counts, configure, estimate_cost, estimate_cost_detail,
    pricing_data_available, resolve_message_model, warm_pricing,
};
pub use middleware::{
    COST_BREAKDOWN_KEY, COST_TRANSFERS_KEY, COST_USD_KEY, CostTrackingMiddleware,
    PreparedOperationCost, prepare_operation_cost, register_reducers,
};
pub use recorder::{
    CostScope, CostScopeMiddleware, CostScoped, ModelCallRecord, RecordingChatModel,
    SummarizationModel, drain_recorded_costs, record_model, restore_recorded_costs,
    with_cost_scope, with_thread_scope,
};
pub use session::{SessionCost, SessionCostTracker};

/// Python's `MODEL_USAGE_EVENT_TYPE`: custom-stream event carrying
/// provisional nested model usage.
pub const MODEL_USAGE_EVENT_TYPE: &str = "model_usage";

/// Python's `MODEL_USAGE_EVENT_VERSION`.
pub const MODEL_USAGE_EVENT_VERSION: u64 = 1;

/// Python's `SUMMARIZATION_STARTED_EVENT_TYPE`: custom-stream event marking
/// the start of a summarization model call.
pub const SUMMARIZATION_STARTED_EVENT_TYPE: &str = "summarization_started";

/// Python's `SESSION_COST_EVENT_TYPE`: custom-stream event carrying the
/// thread's absolute cumulative cost, `{"type", "version", "total",
/// "breakdown", "thread_id", "pricing_ok"}`. `total` is the whole thread's
/// estimate, never a delta; `pricing_ok` says whether the price data loaded
/// in the process that priced it.
pub const SESSION_COST_EVENT_TYPE: &str = "session_cost";

/// Python's `SESSION_COST_EVENT_VERSION`.
pub const SESSION_COST_EVENT_VERSION: u64 = 2;

/// Python's `_MODEL_INVOCATION_METADATA_KEY`: the model run id carried by
/// the messages stream metadata.
pub const MODEL_INVOCATION_METADATA_KEY: &str = "deepagents_code_model_invocation_id";
