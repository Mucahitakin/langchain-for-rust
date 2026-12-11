//! Python's `genai_prices.units`: the usage units prices are given for.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, OnceLock};

use serde_json::Value;

/// The unit table bundled with genai-prices 0.3.0 (`data_units.py`).
const UNITS_JSON: &str = include_str!("../../data/genai_prices/units.json");

/// Python's `UnitDef`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitDef {
    /// The usage key, such as `input_tokens`.
    pub usage_key: String,
    /// The price key, such as `input_mtok`.
    pub price_key: String,
    /// How many units a price is for.
    pub per: u64,
    /// The dimensions, such as `{"family": "tokens", "direction": "input"}`.
    pub dimensions: BTreeMap<String, String>,
}

impl UnitDef {
    /// Python's `is_compatible_with`: no conflicting dimension.
    pub fn is_compatible_with(&self, other: &Self) -> bool {
        self.dimensions
            .iter()
            .all(|(key, value)| other.dimensions.get(key).is_none_or(|v| v == value))
    }
}

/// Python's `decompose.is_descendant_or_self`.
pub fn is_descendant_or_self(ancestor: &UnitDef, descendant: &UnitDef) -> bool {
    ancestor.dimensions.iter().all(|(key, value)| descendant.dimensions.get(key) == Some(value))
}

/// Python's `UnitRegistry`.
#[derive(Debug, Default)]
pub struct UnitRegistry {
    units: Vec<Arc<UnitDef>>,
    by_usage_key: HashMap<String, Arc<UnitDef>>,
    by_price_key: HashMap<String, Arc<UnitDef>>,
    by_dimensions: HashMap<BTreeMap<String, String>, Arc<UnitDef>>,
    ancestors: HashMap<String, BTreeSet<String>>,
}

impl UnitRegistry {
    /// Parses raw unit dictionaries, as Python's constructor does.
    pub fn from_value(raw: &Value) -> Self {
        let mut registry = Self::default();
        for (usage_key, raw_unit) in raw.as_object().into_iter().flatten() {
            let dimensions: BTreeMap<String, String> = raw_unit
                .get("dimensions")
                .and_then(Value::as_object)
                .into_iter()
                .flatten()
                .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_owned())))
                .collect();
            let unit = Arc::new(UnitDef {
                usage_key: usage_key.clone(),
                price_key: raw_unit
                    .get("price_key")
                    .and_then(Value::as_str)
                    .unwrap_or(usage_key)
                    .to_owned(),
                per: raw_unit.get("per").and_then(Value::as_u64).unwrap_or(1),
                dimensions: dimensions.clone(),
            });
            registry.by_usage_key.insert(usage_key.clone(), Arc::clone(&unit));
            registry.by_price_key.insert(unit.price_key.clone(), Arc::clone(&unit));
            registry.by_dimensions.insert(dimensions, Arc::clone(&unit));
            registry.units.push(unit);
        }
        for unit in &registry.units {
            let ancestors = registry
                .units
                .iter()
                .filter(|other| {
                    other.usage_key != unit.usage_key && is_descendant_or_self(other, unit)
                })
                .map(|other| other.usage_key.clone())
                .collect();
            registry.ancestors.insert(unit.usage_key.clone(), ancestors);
        }
        registry
    }

    /// The registered units, in table order.
    pub fn units(&self) -> &[Arc<UnitDef>] {
        &self.units
    }

    /// The unit of a usage key.
    pub fn unit(&self, usage_key: &str) -> Option<&Arc<UnitDef>> {
        self.by_usage_key.get(usage_key)
    }

    /// Python's `unit_for_price_key`.
    pub fn unit_for_price_key(&self, price_key: &str) -> Option<&Arc<UnitDef>> {
        self.by_price_key.get(price_key)
    }

    /// Python's `ancestor_usage_keys`.
    pub fn ancestor_usage_keys(&self, usage_key: &str) -> BTreeSet<String> {
        self.ancestors.get(usage_key).cloned().unwrap_or_default()
    }

    /// Python's `find_join`.
    pub fn find_join(&self, a: &UnitDef, b: &UnitDef) -> Option<&Arc<UnitDef>> {
        if !a.is_compatible_with(b) {
            return None;
        }
        let mut union = a.dimensions.clone();
        union.extend(b.dimensions.clone());
        self.by_dimensions.get(&union)
    }

    /// Python's `_reported_usage_keys`: every usage key but `requests`.
    pub fn is_reported_usage_key(&self, key: &str) -> bool {
        key != "requests" && self.by_usage_key.contains_key(key)
    }
}

/// Python's `_get_registry`: the bundled registry.
pub fn registry() -> &'static UnitRegistry {
    static REGISTRY: OnceLock<UnitRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let raw = serde_json::from_str(UNITS_JSON).unwrap_or(Value::Null);
        UnitRegistry::from_value(&raw)
    })
}
