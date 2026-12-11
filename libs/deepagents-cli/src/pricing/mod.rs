//! A port of Python's `genai-prices` 0.3.0 (MIT, Pydantic Services Inc.),
//! which the Python CLI prices requests with: its catalog (vendored under
//! `data/genai_prices`, see its README), units, model matching, tiered and
//! conditional prices, the price calculation, and the hourly background
//! refresh.

mod decimal;
mod snapshot;
mod types;
mod units;
mod update;

pub use decimal::Decimal;
pub use snapshot::{DataSnapshot, bundled_snapshot, calc_price, get_snapshot, set_custom_snapshot};
pub use types::{
    CalcPrice, Clause, ConditionalPrice, Constraint, ModelInfo, ModelPrice, PriceCalculation,
    PriceError, PriceValue, PriceVariant, Prices, Provider, ResolvedPrice, Tier, Usage,
    calc_unit_price, collect_resolved_model_prices, compute_registry_priced_counts,
    find_provider_by_id, normalize_compact_dated_ref, providers_from_raw, validate_priced_units,
};
pub use units::{UnitDef, UnitRegistry, is_descendant_or_self, registry};
pub use update::{Guard, UPDATE_INTERVAL, USER_AGENT, UpdatePrices};
