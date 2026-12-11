//! Python's `genai_prices.types`: providers, models, their prices and the
//! price calculation, parsed from the raw provider array of `data.json`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::{Arc, LazyLock};

use chrono::{DateTime, NaiveDate, NaiveTime, Timelike, Utc};
use fancy_regex::Regex;
use serde_json::{Map, Value};

use super::decimal::Decimal;
use super::units::{UnitDef, UnitRegistry, is_descendant_or_self, registry};

/// An error of a price lookup or calculation, standing in for Python's
/// exception classes: [`Lookup`](Self::Lookup) is `LookupError`, which
/// sends pricing to the override catalog; the rest are `ValueError`s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PriceError {
    /// No provider or model matched, Python's `LookupError`.
    Lookup(String),
    /// Invalid usage, prices or data, Python's `ValueError`.
    Value(String),
}

impl fmt::Display for PriceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lookup(message) | Self::Value(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for PriceError {}

/// Python's `warnings.warn`, which shows each message once.
fn warn_once(message: String) {
    static SHOWN: LazyLock<std::sync::Mutex<BTreeSet<String>>> = LazyLock::new(Default::default);
    let first =
        SHOWN.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(message.clone());
    if first {
        tracing::warn!(target: "genai-prices", "{message}");
    }
}

fn value_error(message: impl Into<String>) -> PriceError {
    PriceError::Value(message.into())
}

/// Python's `MatchLogic`: the clauses that match a model or provider name.
#[derive(Debug, Clone)]
pub enum Clause {
    /// `starts_with`, case-insensitive.
    StartsWith(String),
    /// `ends_with`, case-insensitive.
    EndsWith(String),
    /// `contains`, case-insensitive.
    Contains(String),
    /// `regex`, Python's `re.search`; `None` when the pattern does not
    /// compile.
    Regex(String, Option<Arc<Regex>>),
    /// `equals`, case-insensitive.
    Equals(String),
    /// `or`.
    Or(Vec<Clause>),
    /// `and`.
    And(Vec<Clause>),
}

impl Clause {
    /// Parses one clause, as pydantic's discriminated union does: by its
    /// first key.
    pub fn parse(raw: &Value) -> Result<Self, String> {
        let object = raw.as_object().ok_or("a match clause must be an object")?;
        let (key, value) = object.iter().next().ok_or("a match clause must not be empty")?;
        let text =
            || value.as_str().map(str::to_owned).ok_or_else(|| format!("`{key}` must be a string"));
        let list = || -> Result<Vec<Self>, String> {
            value
                .as_array()
                .ok_or_else(|| format!("`{key}` must be a list"))?
                .iter()
                .map(Self::parse)
                .collect()
        };
        Ok(match key.as_str() {
            "starts_with" => Self::StartsWith(text()?),
            "ends_with" => Self::EndsWith(text()?),
            "contains" => Self::Contains(text()?),
            "equals" => Self::Equals(text()?),
            "regex" => {
                let pattern = text()?;
                let compiled = Regex::new(&pattern).ok().map(Arc::new);
                Self::Regex(pattern, compiled)
            }
            "or" => Self::Or(list()?),
            "and" => Self::And(list()?),
            other => return Err(format!("unknown match clause `{other}`")),
        })
    }

    /// Python's `is_match`.
    pub fn is_match(&self, text: &str) -> bool {
        match self {
            Self::StartsWith(prefix) => text.to_lowercase().starts_with(&prefix.to_lowercase()),
            Self::EndsWith(suffix) => text.to_lowercase().ends_with(&suffix.to_lowercase()),
            Self::Contains(part) => text.to_lowercase().contains(&part.to_lowercase()),
            Self::Equals(other) => text.to_lowercase() == other.to_lowercase(),
            Self::Regex(pattern, compiled) => match compiled {
                Some(regex) => regex.is_match(text).unwrap_or(false),
                None => {
                    tracing::debug!(target: "genai-prices", "invalid model regex {pattern:?}");
                    false
                }
            },
            Self::Or(clauses) => clauses.iter().any(|clause| clause.is_match(text)),
            Self::And(clauses) => clauses.iter().all(|clause| clause.is_match(text)),
        }
    }
}

/// Python's `StartDateConstraint` and `TimeOfDateConstraint`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Constraint {
    /// Active from this UTC date on.
    StartDate(NaiveDate),
    /// Active between two UTC times of day, across midnight when the end is
    /// before the start.
    TimeOfDay {
        /// The start, in UTC.
        start: NaiveTime,
        /// The end, in UTC.
        end: NaiveTime,
    },
}

impl Constraint {
    fn parse(raw: &Value) -> Result<Option<Self>, String> {
        if raw.is_null() {
            return Ok(None);
        }
        let object = raw.as_object().ok_or("a constraint must be an object")?;
        if let Some(date) = object.get("start_date") {
            let text = date.as_str().ok_or("`start_date` must be a date")?;
            let date = NaiveDate::parse_from_str(text, "%Y-%m-%d")
                .map_err(|e| format!("invalid `start_date` {text:?}: {e}"))?;
            return Ok(Some(Self::StartDate(date)));
        }
        let start = object.get("start_time").ok_or("a constraint needs `start_date` or times")?;
        let end = object.get("end_time").ok_or("a time constraint needs `end_time`")?;
        Ok(Some(Self::TimeOfDay { start: parse_utc_time(start)?, end: parse_utc_time(end)? }))
    }

    /// Python's `active`.
    pub fn active(&self, timestamp: DateTime<Utc>) -> bool {
        match self {
            Self::StartDate(start) => timestamp.date_naive() >= *start,
            Self::TimeOfDay { start, end } => {
                let time = timestamp.time();
                if end < start {
                    time >= *start || time < *end
                } else {
                    *start <= time && time < *end
                }
            }
        }
    }
}

/// Parses a pydantic time, `HH:MM[:SS[.ffffff]]` with an optional `Z` or
/// `±HH[:]MM` offset, converted to UTC (a time without one is UTC).
fn parse_utc_time(raw: &Value) -> Result<NaiveTime, String> {
    let text = raw.as_str().ok_or("a time must be a string")?;
    let (clock, offset_seconds) = if let Some(clock) = text.strip_suffix(['Z', 'z']) {
        (clock, 0)
    } else if let Some(at) = text.rfind(['+', '-']) {
        let (clock, offset) = text.split_at(at);
        let sign = if offset.starts_with('-') { -1 } else { 1 };
        let digits: String = offset[1..].chars().filter(char::is_ascii_digit).collect();
        if digits.len() != 4 {
            return Err(format!("invalid time offset in {text:?}"));
        }
        let hours: i64 = digits[..2].parse().map_err(|_| format!("invalid time {text:?}"))?;
        let minutes: i64 = digits[2..].parse().map_err(|_| format!("invalid time {text:?}"))?;
        (clock, sign * (hours * 3600 + minutes * 60))
    } else {
        (text, 0)
    };
    let time = ["%H:%M:%S%.f", "%H:%M:%S", "%H:%M"]
        .iter()
        .find_map(|format| NaiveTime::parse_from_str(clock, format).ok())
        .ok_or_else(|| format!("invalid time {text:?}"))?;
    let seconds = i64::from(time.num_seconds_from_midnight()) - offset_seconds;
    let seconds = u32::try_from(seconds.rem_euclid(86_400)).unwrap_or(0);
    NaiveTime::from_num_seconds_from_midnight_opt(seconds, time.nanosecond())
        .ok_or_else(|| format!("invalid time {text:?}"))
}

/// One tier of Python's `TieredPrices`.
#[derive(Debug, Clone, PartialEq)]
pub struct Tier {
    /// Input tokens above which the price applies.
    pub start: i64,
    /// The price.
    pub price: Decimal,
}

/// A price: a flat rate or Python's `TieredPrices`.
#[derive(Debug, Clone, PartialEq)]
pub enum PriceValue {
    /// A rate per unit.
    Flat(Decimal),
    /// A base rate and tiers, sorted by start: crossing a tier prices every
    /// unit at its rate.
    Tiered {
        /// The base rate.
        base: Decimal,
        /// The tiers.
        tiers: Vec<Tier>,
    },
}

fn parse_decimal(raw: &Value) -> Result<Decimal, String> {
    let text = match raw {
        Value::String(text) => text.clone(),
        // Python's pydantic reads a float as `Decimal(str(value))`, the
        // shortest text that reads back as it, which `Display` writes.
        Value::Number(number) => match (number.as_i64(), number.as_u64(), number.as_f64()) {
            (Some(int), _, _) => int.to_string(),
            (_, Some(int), _) => int.to_string(),
            (_, _, Some(float)) => float.to_string(),
            _ => return Err("invalid number".into()),
        },
        other => return Err(format!("expected a decimal, got {other}")),
    };
    Decimal::parse(&text).ok_or_else(|| format!("invalid decimal {text:?}"))
}

impl PriceValue {
    fn parse(raw: &Value) -> Result<Option<Self>, String> {
        match raw {
            Value::Null => Ok(None),
            Value::Object(object) => {
                let base = parse_decimal(object.get("base").ok_or("tiered prices need `base`")?)?;
                let mut tiers = object
                    .get("tiers")
                    .and_then(Value::as_array)
                    .ok_or("tiered prices need `tiers`")?
                    .iter()
                    .map(|tier| {
                        let start = tier
                            .get("start")
                            .and_then(Value::as_i64)
                            .ok_or("a tier needs an integer `start`")?;
                        let price =
                            parse_decimal(tier.get("price").ok_or("a tier needs `price`")?)?;
                        Ok(Tier { start, price })
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                tiers.sort_by_key(|tier| tier.start);
                Ok(Some(Self::Tiered { base, tiers }))
            }
            other => parse_decimal(other).map(|value| Some(Self::Flat(value))),
        }
    }

    fn is_tiered(&self) -> bool {
        matches!(self, Self::Tiered { .. })
    }
}

/// Python's `ModelPrice`: prices by price key, in the order given.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelPrice {
    entries: Vec<(String, Option<PriceValue>)>,
}

impl ModelPrice {
    fn parse(raw: &Value) -> Result<Self, String> {
        let object = raw.as_object().ok_or("prices must be an object")?;
        let entries = object
            .iter()
            .map(|(key, value)| Ok((key.clone(), PriceValue::parse(value)?)))
            .collect::<Result<_, String>>()?;
        Ok(Self { entries })
    }

    /// The price of a key, if set.
    pub fn get(&self, key: &str) -> Option<&PriceValue> {
        self.entries.iter().find(|(k, _)| k == key).and_then(|(_, v)| v.as_ref())
    }

    /// The prices that are set, in order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &PriceValue)> {
        self.entries.iter().filter_map(|(k, v)| Some((k.as_str(), v.as_ref()?)))
    }

    fn set(&mut self, key: &str, value: PriceValue) {
        match self.entries.iter_mut().find(|(k, _)| k == key) {
            Some(entry) => entry.1 = Some(value),
            None => self.entries.push((key.to_owned(), Some(value))),
        }
    }

    /// Python's `ModelPrice.calc_price`: the price of `usage` in USD.
    pub fn calc_price(&self, usage: &Usage) -> Result<CalcPrice, PriceError> {
        let registry = registry();
        let resolved = collect_resolved_model_prices(self, registry)?;
        validate_priced_units(resolved.iter().map(|(unit, _)| unit.as_ref()), registry)?;
        let counts = compute_registry_priced_counts(&resolved, usage)?;
        let total_input_tokens = if resolved.iter().any(|(_, price)| price.is_tiered()) {
            usage.get("input_tokens")?
        } else {
            0
        };
        let mut result = CalcPrice::default();
        for (unit, price) in &resolved {
            let count = counts.get(&unit.usage_key).copied();
            let unit_price = calc_unit_price(Some(price), count, total_input_tokens, unit.per);
            result.total_price = result.total_price.plus(unit_price);
            match unit.dimensions.get("direction").map(String::as_str) {
                Some("input") => result.input_price = result.input_price.plus(unit_price),
                Some("output") => result.output_price = result.output_price.plus(unit_price),
                _ => {}
            }
        }
        Ok(result)
    }
}

/// Python's `CalcPrice`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CalcPrice {
    /// Input cost.
    pub input_price: Decimal,
    /// Output cost.
    pub output_price: Decimal,
    /// Total cost.
    pub total_price: Decimal,
}

/// Python's `calc_unit_price`.
pub fn calc_unit_price(
    price: Option<&PriceValue>,
    count: Option<i128>,
    total_input_tokens: i128,
    per: u64,
) -> Decimal {
    let (Some(price), Some(count)) = (price, count) else { return Decimal::ZERO };
    let count = Decimal::from_int(count);
    let rate = match price {
        PriceValue::Flat(rate) => *rate,
        PriceValue::Tiered { base, tiers } => tiers
            .iter()
            .rev()
            .find(|tier| total_input_tokens > i128::from(tier.start))
            .map_or(*base, |tier| tier.price),
    };
    rate.times(count).div_int(per)
}

/// A priced unit and its price.
pub type ResolvedPrice = (Arc<UnitDef>, PriceValue);

fn is_valid_price(value: Decimal) -> bool {
    !value.is_negative()
}

/// Python's `_collect_resolved_model_prices`: the prices with a registered
/// unit, checked; unknown keys are warned about and skipped.
pub fn collect_resolved_model_prices(
    prices: &ModelPrice,
    registry: &UnitRegistry,
) -> Result<Vec<ResolvedPrice>, PriceError> {
    let unknown: BTreeSet<&str> = prices
        .iter()
        .map(|(key, _)| key)
        .filter(|key| registry.unit_for_price_key(key).is_none())
        .collect();
    if !unknown.is_empty() {
        let keys: Vec<&str> = unknown.iter().copied().collect();
        warn_once(format!("Unsupported price key for standard pricing: {}", keys.join(", ")));
    }
    let mut resolved = Vec::new();
    for (key, value) in prices.iter() {
        let Some(unit) = registry.unit_for_price_key(key) else { continue };
        let valid = match value {
            PriceValue::Flat(rate) => is_valid_price(*rate),
            PriceValue::Tiered { base, tiers } => {
                let mut previous = -1;
                let tiers_ok = tiers.iter().all(|tier| {
                    let ok =
                        tier.start >= 0 && tier.start >= previous && is_valid_price(tier.price);
                    previous = tier.start;
                    ok
                });
                tiers_ok && is_valid_price(*base)
            }
        };
        if !valid {
            return Err(value_error(format!(
                "Invalid price value for {key}: expected a finite non-negative Decimal or valid \
                 tiered prices"
            )));
        }
        resolved.push((Arc::clone(unit), value.clone()));
    }
    Ok(resolved)
}

/// Python's `validate_priced_units`: every ancestor of a priced unit, and
/// the join of every two compatible priced units, must be priced too.
pub fn validate_priced_units<'a>(
    units: impl Iterator<Item = &'a UnitDef>,
    registry: &UnitRegistry,
) -> Result<(), PriceError> {
    let units: Vec<&UnitDef> = units.collect();
    let keys: BTreeSet<&str> = units.iter().map(|unit| unit.usage_key.as_str()).collect();
    for key in &keys {
        let missing: Vec<String> = registry
            .ancestor_usage_keys(key)
            .into_iter()
            .filter(|ancestor| !keys.contains(ancestor.as_str()))
            .collect();
        if !missing.is_empty() {
            return Err(value_error(format!(
                "Missing ancestor price for {key}: {}",
                missing.join(", ")
            )));
        }
    }
    let mut ordered = units.clone();
    ordered.sort_by(|a, b| a.usage_key.cmp(&b.usage_key));
    for (index, first) in ordered.iter().enumerate() {
        for second in &ordered[index + 1..] {
            if !first.is_compatible_with(second) {
                continue;
            }
            let Some(join) = registry.find_join(first, second) else {
                return Err(value_error(format!(
                    "Missing registered join unit for priced units {} and {}",
                    first.usage_key, second.usage_key
                )));
            };
            if !keys.contains(join.usage_key.as_str()) {
                return Err(value_error(format!(
                    "Missing join price for {} and {}: {}",
                    first.usage_key, second.usage_key, join.usage_key
                )));
            }
        }
    }
    Ok(())
}

/// Python's `_compute_registry_priced_counts`.
pub fn compute_registry_priced_counts(
    resolved: &[ResolvedPrice],
    usage: &Usage,
) -> Result<HashMap<String, i128>, PriceError> {
    let mut by_key: HashMap<String, Arc<UnitDef>> = HashMap::new();
    for (unit, _) in resolved {
        if unit.usage_key != "requests" {
            by_key.insert(unit.usage_key.clone(), Arc::clone(unit));
        }
    }
    let mut counts = compute_leaf_values(&by_key, usage)?;
    if resolved.iter().any(|(unit, _)| unit.usage_key == "requests") {
        counts.insert("requests".into(), 1);
    }
    Ok(counts)
}

/// Python's `decompose.compute_leaf_values`: each priced unit counts what
/// its more specific priced units do not.
fn compute_leaf_values(
    units: &HashMap<String, Arc<UnitDef>>,
    usage: &Usage,
) -> Result<HashMap<String, i128>, PriceError> {
    let mut priced: Vec<&Arc<UnitDef>> = units.values().collect();
    priced.sort_by(|a, b| {
        b.dimensions.len().cmp(&a.dimensions.len()).then_with(|| a.usage_key.cmp(&b.usage_key))
    });
    let mut leaves: HashMap<String, i128> = HashMap::new();
    for unit in &priced {
        let descendants: i128 = priced
            .iter()
            .filter(|other| other.usage_key != unit.usage_key && is_descendant_or_self(unit, other))
            .map(|other| leaves.get(&other.usage_key).copied().unwrap_or(0))
            .sum();
        let value = usage.get(&unit.usage_key)?;
        let leaf = value - descendants;
        if leaf < 0 {
            return Err(value_error(negative_leaf_message(unit, &priced, usage, leaf)?));
        }
        leaves.insert(unit.usage_key.clone(), leaf);
    }
    Ok(leaves)
}

fn negative_leaf_message(
    unit: &UnitDef,
    priced: &[&Arc<UnitDef>],
    usage: &Usage,
    leaf: i128,
) -> Result<String, PriceError> {
    let unit_value = usage.get(&unit.usage_key)?;
    let mut descendants = Vec::new();
    for other in priced {
        if other.usage_key != unit.usage_key && is_descendant_or_self(unit, other) {
            let value = usage.get(&other.usage_key)?;
            if value > 0 {
                descendants.push((other.usage_key.as_str(), value));
            }
        }
    }
    for (key, value) in &descendants {
        if *value > unit_value {
            return Ok(format!(
                "Invalid usage data: {key} ({value}) cannot exceed {} ({unit_value})",
                unit.usage_key
            ));
        }
    }
    let keys: Vec<&str> = descendants.iter().map(|(key, _)| *key).collect();
    Ok(format!(
        "Invalid usage data: more-specific usage for {} totals {}, which exceeds {} ({unit_value})",
        keys.join(", "),
        unit_value - leaf,
        unit.usage_key
    ))
}

/// Python's `Usage`: counts by usage key, where a key not given is `0`
/// unless a more specific count that it contains was given.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Usage {
    values: BTreeMap<String, i128>,
}

impl Usage {
    /// Usage with these counts; `None` counts are left out, as Python's
    /// keyword arguments set to `None`. Unknown keys are warned about.
    pub fn new<'a>(counts: impl IntoIterator<Item = (&'a str, Option<i128>)>) -> Self {
        let registry = registry();
        let mut values = BTreeMap::new();
        let mut unknown = BTreeSet::new();
        for (key, value) in counts {
            if !registry.is_reported_usage_key(key) {
                unknown.insert(key);
            }
            if let Some(value) = value {
                values.insert(key.to_owned(), value);
            }
        }
        if !unknown.is_empty() {
            let keys: Vec<&str> = unknown.into_iter().collect();
            warn_once(format!("Unsupported usage key for standard pricing: {}", keys.join(", ")));
        }
        Self { values }
    }

    /// Sets a count, Python's attribute assignment.
    pub fn set(&mut self, key: &str, value: Option<i128>) {
        match value {
            Some(value) => {
                self.values.insert(key.to_owned(), value);
            }
            None => {
                self.values.remove(key);
            }
        }
    }

    /// The count given for a key, without inference.
    pub fn reported(&self, key: &str) -> Option<i128> {
        self.values.get(key).copied()
    }

    /// Python's attribute read: the count given, or `0` inferred for a key
    /// whose more specific counts were not given either.
    ///
    /// # Errors
    ///
    /// Python's `Missing usage for ...` `ValueError`s.
    pub fn get(&self, key: &str) -> Result<i128, PriceError> {
        if let Some(value) = self.values.get(key) {
            return Ok(*value);
        }
        let registry = registry();
        let Some(requested) = registry.unit(key) else { return Ok(0) };
        let reported: Vec<&Arc<UnitDef>> = self
            .values
            .iter()
            .filter(|(k, v)| **v > 0 && registry.is_reported_usage_key(k))
            .filter_map(|(k, _)| registry.unit(k))
            .collect();
        let mut descendants: Vec<&str> = reported
            .iter()
            .filter(|unit| unit.usage_key != requested.usage_key)
            .filter(|unit| is_descendant_or_self(requested, unit))
            .map(|unit| unit.usage_key.as_str())
            .collect();
        if descendants.is_empty() {
            let mut sorted = reported.clone();
            sorted.sort_by(|a, b| a.usage_key.cmp(&b.usage_key));
            for (index, left) in sorted.iter().enumerate() {
                for right in &sorted[index + 1..] {
                    if !left.is_compatible_with(right)
                        || is_descendant_or_self(left, right)
                        || is_descendant_or_self(right, left)
                    {
                        continue;
                    }
                    let mut union = left.dimensions.clone();
                    union.extend(right.dimensions.clone());
                    if requested.dimensions == union {
                        return Err(value_error(format!(
                            "Missing usage for {key}: reported overlapping usage keys {}, {} \
                             require explicit {key}",
                            left.usage_key, right.usage_key
                        )));
                    }
                }
            }
            return Ok(0);
        }
        descendants.sort_unstable();
        Err(value_error(format!(
            "Missing usage for {key}: reported descendant usage keys {} require explicit {key}",
            descendants.join(", ")
        )))
    }
}

/// Python's `ConditionalPrice`.
#[derive(Debug, Clone)]
pub struct ConditionalPrice {
    /// When the prices apply; always when `None`.
    pub constraint: Option<Constraint>,
    /// The prices.
    pub prices: ModelPrice,
}

/// Python's `ModelInfo.prices`.
#[derive(Debug, Clone)]
pub enum Prices {
    /// One set of prices.
    Single(ModelPrice),
    /// Prices tried last to first; the first when none is active.
    Conditional(Vec<ConditionalPrice>),
}

/// Python's `PriceVariant`.
#[derive(Debug, Clone)]
pub struct PriceVariant {
    /// The request context it applies to.
    pub when: Vec<(String, String)>,
    /// Its prices, overriding the standard ones key by key.
    pub prices: ModelPrice,
    /// When it applies.
    pub constraint: Option<Constraint>,
}

/// Python's `ModelInfo`.
#[derive(Debug, Clone)]
pub struct ModelInfo {
    /// The model id.
    pub id: String,
    /// The names it matches.
    pub matcher: Clause,
    /// Its prices.
    pub prices: Prices,
    /// Request-specific prices.
    pub price_variants: Vec<PriceVariant>,
}

impl ModelInfo {
    fn parse(raw: &Value) -> Result<Self, String> {
        let object = raw.as_object().ok_or("a model must be an object")?;
        let id = required_str(object, "id")?;
        let matcher = Clause::parse(object.get("match").ok_or("a model needs `match`")?)?;
        let prices = match object.get("prices") {
            None => Prices::Conditional(Vec::new()),
            Some(Value::Array(list)) => Prices::Conditional(
                list.iter()
                    .map(|item| {
                        let item =
                            item.as_object().ok_or("a conditional price must be an object")?;
                        Ok(ConditionalPrice {
                            constraint: Constraint::parse(
                                item.get("constraint").unwrap_or(&Value::Null),
                            )?,
                            prices: ModelPrice::parse(
                                item.get("prices").ok_or("a conditional price needs `prices`")?,
                            )?,
                        })
                    })
                    .collect::<Result<_, String>>()?,
            ),
            Some(other) => Prices::Single(ModelPrice::parse(other)?),
        };
        let mut price_variants = Vec::new();
        for variant in object.get("price_variants").and_then(Value::as_array).into_iter().flatten()
        {
            let when: Vec<(String, String)> = variant
                .get("when")
                .and_then(Value::as_object)
                .into_iter()
                .flatten()
                .map(|(k, v)| Ok((k.clone(), v.as_str().ok_or("bad `when`")?.to_owned())))
                .collect::<Result<_, String>>()
                .map_err(|_: String| {
                    "Price variant when must contain at least one string value".to_owned()
                })?;
            if when.is_empty() {
                return Err("Price variant when must contain at least one string value".into());
            }
            price_variants.push(PriceVariant {
                when,
                prices: ModelPrice::parse(
                    variant.get("prices").ok_or("a price variant needs `prices`")?,
                )?,
                constraint: Constraint::parse(variant.get("constraint").unwrap_or(&Value::Null))?,
            });
        }
        Ok(Self { id, matcher, prices, price_variants })
    }

    /// Python's `is_match`.
    pub fn is_match(&self, model_ref: &str) -> bool {
        self.matcher.is_match(&model_ref.to_lowercase())
    }

    /// Python's `get_prices`.
    pub fn get_prices(
        &self,
        timestamp: DateTime<Utc>,
        context: Option<&BTreeMap<String, String>>,
    ) -> Result<ModelPrice, PriceError> {
        let standard = match &self.prices {
            Prices::Single(prices) => prices,
            Prices::Conditional(list) => {
                let first = list.first().ok_or_else(|| value_error("list index out of range"))?;
                list.iter()
                    .rev()
                    .find(|c| c.constraint.as_ref().is_none_or(|c| c.active(timestamp)))
                    .map_or(&first.prices, |c| &c.prices)
            }
        };
        let Some(context) = context.filter(|c| !c.is_empty()) else { return Ok(standard.clone()) };
        let mut overrides: Vec<(&str, &PriceValue)> = Vec::new();
        for variant in &self.price_variants {
            if variant.constraint.as_ref().is_some_and(|c| !c.active(timestamp)) {
                continue;
            }
            if !variant.when.iter().all(|(k, v)| context.get(k) == Some(v)) {
                continue;
            }
            for (key, price) in variant.prices.iter() {
                if !overrides.iter().any(|(k, _)| *k == key) {
                    overrides.push((key, price));
                }
            }
        }
        let mut resolved = standard.clone();
        for (key, price) in overrides {
            resolved.set(key, price.clone());
        }
        Ok(resolved)
    }

    /// Python's `ModelInfo.calc_price`.
    pub fn calc_price(
        &self,
        usage: &Usage,
        provider: &Provider,
        timestamp: Option<DateTime<Utc>>,
        context: Option<&BTreeMap<String, String>>,
    ) -> Result<PriceCalculation, PriceError> {
        let timestamp = timestamp.unwrap_or_else(Utc::now);
        let own = provider.models.iter().any(|model| std::ptr::eq(model.as_ref(), self));
        let model_price = if context.is_some_and(|c| !c.is_empty()) && !own {
            self.get_prices(timestamp, None)?
        } else {
            self.get_prices(timestamp, context)?
        };
        let mut usage = usage.clone();
        if provider.id == "groq"
            && matches!(self.id.as_str(), "whisper-large-v3" | "whisper-large-v3-turbo")
        {
            let reported = usage
                .reported("audio_seconds")
                .filter(|s| *s != 0)
                .or(usage.reported("input_audio_seconds"));
            if let Some(seconds) = reported {
                let billed = if seconds > 0 { seconds.max(10) } else { 0 };
                usage.set("audio_seconds", Some(billed));
                usage.set("input_audio_seconds", Some(billed));
            }
        }
        let price = model_price.calc_price(&usage)?;
        Ok(PriceCalculation {
            input_price: price.input_price,
            output_price: price.output_price,
            total_price: price.total_price,
            model_price,
            model_id: self.id.clone(),
            provider_id: provider.id.clone(),
        })
    }
}

/// Python's `PriceCalculation`.
#[derive(Debug, Clone)]
pub struct PriceCalculation {
    /// Input cost in USD.
    pub input_price: Decimal,
    /// Output cost in USD.
    pub output_price: Decimal,
    /// Total cost in USD.
    pub total_price: Decimal,
    /// The prices used.
    pub model_price: ModelPrice,
    /// The model priced.
    pub model_id: String,
    /// Its provider.
    pub provider_id: String,
}

/// Python's `Provider`.
#[derive(Debug, Clone)]
pub struct Provider {
    /// The provider id.
    pub id: String,
    /// Its name.
    pub name: String,
    /// Its API URL pattern, Python's `re.match`.
    pub api_pattern: String,
    api_regex: Option<Arc<Regex>>,
    /// Model names that identify it.
    pub model_match: Option<Clause>,
    /// Provider ids that identify it.
    pub provider_match: Option<Clause>,
    /// Providers whose models it also serves.
    pub fallback_model_providers: Vec<String>,
    /// Its models.
    pub models: Vec<Arc<ModelInfo>>,
}

fn required_str(object: &Map<String, Value>, key: &str) -> Result<String, String> {
    object
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("missing or invalid `{key}`"))
}

static COMPACT_DATE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(-)(20\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?=-|:|$)").ok());

/// Python's `_normalize_compact_dated_ref`: `-20251211` becomes
/// `-2025-12-11` where that is a real date.
pub fn normalize_compact_dated_ref(model_ref: &str) -> String {
    let Some(regex) = COMPACT_DATE.as_ref() else { return model_ref.to_owned() };
    let mut out = String::new();
    let mut last = 0;
    for captures in regex.captures_iter(model_ref).flatten() {
        let Some(whole) = captures.get(0) else { continue };
        out.push_str(&model_ref[last..whole.start()]);
        let part = |i: usize| captures.get(i).map_or("", |m| m.as_str());
        let (year, month, day) = (part(2), part(3), part(4));
        let valid = match (year.parse::<i32>(), month.parse::<u32>(), day.parse::<u32>()) {
            (Ok(y), Ok(m), Ok(d)) => NaiveDate::from_ymd_opt(y, m, d).is_some(),
            _ => false,
        };
        if valid {
            out.push_str(&format!("{}{year}-{month}-{day}", part(1)));
        } else {
            out.push_str(whole.as_str());
        }
        last = whole.end();
    }
    out.push_str(&model_ref[last..]);
    out
}

impl Provider {
    /// Parses one raw provider of `data.json`.
    pub fn parse(raw: &Value) -> Result<Self, String> {
        let object = raw.as_object().ok_or("a provider must be an object")?;
        let id = required_str(object, "id")?;
        let name = required_str(object, "name")?;
        let api_pattern = required_str(object, "api_pattern")?;
        let clause = |key: &str| -> Result<Option<Clause>, String> {
            match object.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(raw) => Clause::parse(raw).map(Some),
            }
        };
        let models = match object.get("models") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(list)) => list
                .iter()
                .map(|m| ModelInfo::parse(m).map(Arc::new))
                .collect::<Result<_, String>>()
                .map_err(|e| format!("provider {id}: {e}"))?,
            Some(_) => return Err(format!("provider {id}: `models` must be a list")),
        };
        if let Some(extractors) = object.get("extractors")
            && !extractors.is_null()
            && !extractors.is_array()
        {
            return Err(format!("provider {id}: `extractors` must be a list"));
        }
        Ok(Self {
            api_regex: Regex::new(&format!(r"\A(?:{api_pattern})")).ok().map(Arc::new),
            model_match: clause("model_match")?,
            provider_match: clause("provider_match")?,
            fallback_model_providers: object
                .get("fallback_model_providers")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect(),
            id,
            name,
            api_pattern,
            models,
        })
    }

    /// Whether the API URL matches its pattern, Python's `re.match`.
    pub fn matches_api_url(&self, url: &str) -> bool {
        self.api_regex.as_ref().is_some_and(|regex| regex.is_match(url).unwrap_or(false))
    }

    /// Python's `find_model`.
    pub fn find_model(
        &self,
        model_ref: &str,
        all: Option<&[Arc<Provider>]>,
    ) -> Option<Arc<ModelInfo>> {
        let model_ref = model_ref.to_lowercase();
        if let Some(model) = self.match_model(&model_ref, all) {
            return Some(model);
        }
        let normalized = normalize_compact_dated_ref(&model_ref);
        if normalized != model_ref {
            return self.match_model(&normalized, all);
        }
        None
    }

    fn match_model(
        &self,
        model_ref: &str,
        all: Option<&[Arc<Provider>]>,
    ) -> Option<Arc<ModelInfo>> {
        if let Some(model) = self.models.iter().find(|m| m.is_match(model_ref)) {
            return Some(Arc::clone(model));
        }
        let all = all.filter(|_| !self.fallback_model_providers.is_empty())?;
        for id in &self.fallback_model_providers {
            if let Some(provider) = all.iter().find(|p| &p.id == id)
                && let Some(model) = provider.match_model(model_ref, None)
            {
                return Some(model);
            }
        }
        None
    }
}

/// Python's `_providers_from_raw`: the providers of a raw `data.json`
/// provider array.
///
/// # Errors
///
/// When the payload does not fit the schema, as pydantic's validation
/// error does.
pub fn providers_from_raw(raw: &Value) -> Result<Vec<Arc<Provider>>, String> {
    raw.as_array()
        .ok_or("Expected a provider array")?
        .iter()
        .map(|provider| Provider::parse(provider).map(Arc::new))
        .collect()
}

/// Python's `find_provider_by_id`: by id, then by `provider_match`.
pub fn find_provider_by_id(
    providers: &[Arc<Provider>],
    provider_id: &str,
) -> Option<Arc<Provider>> {
    let normalized = provider_id.to_lowercase().trim().to_owned();
    providers
        .iter()
        .find(|p| p.id == normalized)
        .or_else(|| {
            providers
                .iter()
                .find(|p| p.provider_match.as_ref().is_some_and(|m| m.is_match(&normalized)))
        })
        .cloned()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use serde_json::json;

    #[test]
    fn compact_dates_are_normalized_like_python() {
        assert_eq!(normalize_compact_dated_ref("gpt-5.2-20251211"), "gpt-5.2-2025-12-11");
        assert_eq!(normalize_compact_dated_ref("gpt-5.2-20251399"), "gpt-5.2-20251399");
        assert_eq!(normalize_compact_dated_ref("x-20250230-y"), "x-20250230-y");
    }

    #[test]
    fn tiered_prices_are_a_cliff() {
        let model = ModelInfo::parse(&json!({
            "id": "m", "match": {"equals": "m"},
            "prices": {"input_mtok": {"base": "1", "tiers": [{"start": 200000, "price": "2"}]},
                       "output_mtok": "3"}
        }))
        .unwrap();
        let provider =
            Provider::parse(&json!({"id": "p", "name": "P", "api_pattern": "x"})).unwrap();
        let usage = Usage::new([("input_tokens", Some(200_001)), ("output_tokens", Some(1000))]);
        let price = model.calc_price(&usage, &provider, None, None).unwrap();
        assert_eq!(price.input_price.to_string(), "0.400002");
        assert_eq!(price.output_price.to_string(), "0.003");
        let usage = Usage::new([("input_tokens", Some(200_000)), ("output_tokens", Some(0))]);
        let price = model.calc_price(&usage, &provider, None, None).unwrap();
        assert_eq!(price.total_price.to_string(), "0.2");
    }

    #[test]
    fn missing_counts_are_inferred_or_rejected() {
        let usage = Usage::new([("cache_read_tokens", Some(5))]);
        assert_eq!(usage.get("output_tokens").unwrap(), 0);
        assert_eq!(
            usage.get("input_tokens").unwrap_err().to_string(),
            "Missing usage for input_tokens: reported descendant usage keys cache_read_tokens \
             require explicit input_tokens"
        );
        let usage = Usage::new([
            ("input_tokens", Some(10)),
            ("cache_read_tokens", Some(5)),
            ("input_audio_tokens", Some(2)),
        ]);
        assert!(
            usage.get("cache_audio_read_tokens").unwrap_err().to_string().contains("overlapping")
        );
    }
}
