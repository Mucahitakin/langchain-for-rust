//! Pricing one request: Python's `_estimate_cost`, the override catalog
//! (`bundled_prices.json` and the user's `prices.json`) and the background
//! catalog refresh.

use std::collections::HashSet;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use serde_json::{Map, Value};

use crate::env::Env;
use crate::paths::{Paths, py_repr};
use crate::pricing::{
    DataSnapshot, ModelInfo, PriceCalculation, PriceError, Provider, ResolvedPrice, UnitDef,
    UpdatePrices, Usage, bundled_snapshot, calc_price, calc_unit_price,
    collect_resolved_model_prices, compute_registry_priced_counts, find_provider_by_id,
    providers_from_raw, registry,
};

/// The maintainer-curated overrides, Python's package resource
/// `bundled_prices.json`.
const BUNDLED_OVERRIDES: &str = include_str!("../../data/bundled_prices.json");

/// Python's `_BUNDLED_OVERRIDES_RESOURCE`.
const BUNDLED_OVERRIDES_RESOURCE: &str = "bundled_prices.json";

/// Python's `_USER_OVERRIDES_FILENAME`.
const USER_OVERRIDES_FILENAME: &str = "prices.json";

/// The catalog the hourly refresh fetches, the URL Python passes to
/// `UpdatePrices`.
pub const PRICES_URL: &str = "https://raw.githubusercontent.com/pydantic/genai-prices/refs/heads/main/prices/new_data/v2/data.json";

/// Python's `_PROVIDER_ALIASES`: LangChain provider names and the
/// genai-prices ids.
const PROVIDER_ALIASES: [(&str, &str); 7] = [
    ("azure_openai", "azure"),
    ("bedrock", "aws"),
    ("google_anthropic_vertex", "google"),
    ("google_genai", "google"),
    ("google_vertexai", "google"),
    ("mistralai", "mistral"),
    ("xai", "x-ai"),
];

/// Python's `_UNPRICEABLE_PROVIDERS`.
const UNPRICEABLE_PROVIDERS: [&str; 1] = ["openai_codex"];

fn alias(provider_key: &str) -> Option<&'static str> {
    PROVIDER_ALIASES.iter().find(|(name, _)| *name == provider_key).map(|(_, id)| *id)
}

/// Python's `_CostEstimate`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(missing_docs)]
pub struct CostEstimate {
    pub total_cost_usd: f64,
    pub input_cost_usd: f64,
    pub output_cost_usd: f64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_creation_tokens: Option<u64>,
    pub cache_read_tokens: Option<u64>,
    pub reasoning_tokens: Option<u64>,
    pub cache_creation_cost_usd: Option<f64>,
    pub cache_read_cost_usd: Option<f64>,
    pub reasoning_cost_usd: Option<f64>,
}

/// What pricing reads from the session: the profile directory (for
/// `prices.json`) and what resolves `[update].prices_auto_update`.
struct Settings {
    config_dir: Option<PathBuf>,
    env: Env,
    cwd: PathBuf,
    state_dir: Option<PathBuf>,
    config_file: Option<PathBuf>,
}

static SETTINGS: LazyLock<Mutex<Settings>> = LazyLock::new(|| {
    Mutex::new(Settings {
        config_dir: None,
        env: Env::default(),
        cwd: PathBuf::new(),
        state_dir: None,
        config_file: None,
    })
});

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Sets what pricing reads from the session, Python's
/// `DEFAULT_CONFIG_DIR` and the process's configuration resolver. The
/// agent builder calls it.
pub fn configure(paths: &Paths, env: &Env, cwd: &Path) {
    let mut settings = lock(&SETTINGS);
    settings.config_dir = Some(paths.root.clone());
    settings.env = env.clone();
    settings.cwd = cwd.to_path_buf();
    settings.state_dir = Some(paths.state_dir());
    settings.config_file = Some(paths.config_file());
}

/// Python's `_token_count`: a positive integer, else `0`.
pub(crate) fn token_count(value: Option<&Value>) -> u64 {
    value.and_then(Value::as_u64).unwrap_or(0)
}

/// Python's `_cache_write_counts`: generic, five-minute and one-hour cache
/// writes.
fn cache_write_counts(details: &Map<String, Value>) -> (u64, u64, u64) {
    let five_minute = token_count(details.get("ephemeral_5m_input_tokens"));
    let one_hour = token_count(details.get("ephemeral_1h_input_tokens"));
    if five_minute > 0 || one_hour > 0 {
        return (0, five_minute, one_hour);
    }
    let generic = match token_count(details.get("cache_creation")) {
        0 => token_count(details.get("cache_write")),
        count => count,
    };
    (generic, 0, 0)
}

fn clamp_cache_counts(
    input_tokens: u64,
    cache_read: u64,
    writes: (u64, u64, u64),
) -> (u64, (u64, u64, u64)) {
    let read = cache_read.min(input_tokens);
    let mut remaining = input_tokens - read;
    let mut clamp = |count: u64| {
        let clamped = count.min(remaining);
        remaining -= clamped;
        clamped
    };
    let generic = clamp(writes.0);
    let five = clamp(writes.1);
    let hour = clamp(writes.2);
    (read, (generic, five, hour))
}

/// Python's `cache_token_counts`: cache reads and (generic, 5m, 1h) cache
/// writes of a LangChain `usage_metadata`, clamped to the input total.
pub fn cache_token_counts(usage_metadata: Option<&Value>) -> (u64, (u64, u64, u64)) {
    let Some(usage) = usage_metadata.and_then(Value::as_object).filter(|u| !u.is_empty()) else {
        return (0, (0, 0, 0));
    };
    let input_tokens = token_count(usage.get("input_tokens"));
    let Some(details) = usage.get("input_token_details").and_then(Value::as_object) else {
        return (0, (0, 0, 0));
    };
    clamp_cache_counts(
        input_tokens,
        token_count(details.get("cache_read")),
        cache_write_counts(details),
    )
}

fn clamped_detail(
    value: Option<&Value>,
    total: u64,
    field: &str,
    model: &str,
    provider: &str,
) -> u64 {
    let count = token_count(value);
    if count <= total {
        return count;
    }
    tracing::warn!(
        "Detail token count exceeds the total containing it; clamping for pricing. model={} \
         provider={} field={field} reported={count} clamped={total}",
        py_repr(model),
        py_repr(provider)
    );
    total
}

static PRICING_UNAVAILABLE: AtomicBool = AtomicBool::new(false);
static PRICING_CONTRACT_BROKEN: AtomicBool = AtomicBool::new(false);
static AUDIO_CACHE_OVERLAP_REPORTED: AtomicBool = AtomicBool::new(false);
static TRUNCATED_CATALOG_REPORTED: AtomicBool = AtomicBool::new(false);
static PRICE_UPDATER_LOCK: Mutex<UpdaterState> =
    Mutex::new(UpdaterState { attempted: false, warmup: false });

struct UpdaterState {
    attempted: bool,
    warmup: bool,
}

/// Python's `pricing_data_available`: whether the price data loaded.
pub fn pricing_data_available() -> bool {
    !(PRICING_UNAVAILABLE.load(Ordering::Relaxed)
        || PRICING_CONTRACT_BROKEN.load(Ordering::Relaxed))
}

/// Python's `_prices_auto_update_enabled`: `update.prices_auto_update`
/// through the ranked resolver (`DEEPAGENTS_CODE_PRICES_AUTO_UPDATE`,
/// `config.toml`, managed policy).
async fn prices_auto_update_enabled() -> bool {
    use crate::configuration::{
        ConfigSources, Resolver, TomlSnapshot, get_option, load_config_table, load_managed_snapshot,
    };
    let Some(option) = get_option("update.prices_auto_update") else { return true };
    let (env, cwd, state_dir, config_file) = {
        let settings = lock(&SETTINGS);
        (
            settings.env.clone(),
            settings.cwd.clone(),
            settings.state_dir.clone(),
            settings.config_file.clone(),
        )
    };
    let managed = load_managed_snapshot().await;
    let user = match &config_file {
        Some(path) => TomlSnapshot::from_table("config.toml", load_config_table(path)),
        None => TomlSnapshot::from_table("config.toml", crate::configuration::PyValue::None),
    };
    let resolver =
        Resolver::new(ConfigSources { managed, user, env: &env, cli: None, cwd, state_dir });
    let resolved = resolver.get(option);
    resolver.emit_diagnostics(option, &resolved, true);
    resolved.value.truthy()
}

/// Python's `_build_price_updater`: refuses a fetched catalog with fewer
/// providers than the bundled one.
fn build_price_updater(bundled_count: usize) -> Result<UpdatePrices, String> {
    let guard = Box::new(move |snapshot: &DataSnapshot| {
        let fetched = snapshot.providers.len();
        if fetched >= bundled_count {
            return Ok(());
        }
        if !TRUNCATED_CATALOG_REPORTED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "Refusing an upstream pricing catalog listing {fetched} providers against \
                 {bundled_count} bundled with the installed package; continuing with the catalog \
                 already in use. Upstream data.json may be mid-publish."
            );
        }
        Err(format!("Refused pricing catalog with {fetched} providers ({bundled_count} bundled)"))
    });
    UpdatePrices::new(PRICES_URL, Some(guard))
}

/// Python's `_start_price_updater`: once per process, unless offline or
/// turned off, starts the hourly refresh.
fn start_price_updater(bundled_count: usize) {
    let env = lock(&SETTINGS).env.clone();
    if crate::configuration::is_env_truthy(&env, "DEEPAGENTS_CODE_OFFLINE") {
        return;
    }
    {
        let mut state = lock(&PRICE_UPDATER_LOCK);
        if state.attempted {
            return;
        }
        state.attempted = true;
    }
    // The option is resolved on a thread of its own: reading the managed
    // policy is async, and this runs both inline and on the warm-up thread.
    let spawned =
        std::thread::Builder::new().name("dcode-pricing-updater".into()).spawn(move || {
            let enabled = match tokio::runtime::Builder::new_current_thread().enable_all().build() {
                Ok(runtime) => runtime.block_on(prices_auto_update_enabled()),
                Err(_) => true,
            };
            if !enabled {
                return;
            }
            if let Err(error) = build_price_updater(bundled_count).and_then(UpdatePrices::start) {
                tracing::warn!(
                    "Could not start the genai-prices background updater ({error}); cost estimates \
                 will use whichever pricing catalog is already installed, which is the data \
                 bundled with the package unless another component started an updater first."
                );
            }
        });
    if let Err(error) = spawned {
        tracing::warn!(
            "Could not start the genai-prices background updater ({error}); cost estimates will \
             use whichever pricing catalog is already installed, which is the data bundled with \
             the package unless another component started an updater first."
        );
    }
}

/// Python's `_load_pricing`: loads the bundled catalog and starts the
/// refresh; `false` when the catalog cannot load.
fn load_pricing() -> bool {
    match bundled_snapshot() {
        Ok(snapshot) => {
            PRICING_UNAVAILABLE.store(false, Ordering::Relaxed);
            start_price_updater(snapshot.providers.len());
            true
        }
        Err(error) => {
            if !PRICING_UNAVAILABLE.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    "Could not load genai-prices; cost estimates are unavailable for this \
                     session. ({error})"
                );
            }
            false
        }
    }
}

/// Python's `_warm_pricing`: loads the catalog on a thread of its own
/// before the first request needs it.
pub fn warm_pricing() {
    {
        let mut state = lock(&PRICE_UPDATER_LOCK);
        if state.warmup || state.attempted {
            return;
        }
        state.warmup = true;
    }
    let _ = std::thread::Builder::new().name("dcode-pricing-warmup".into()).spawn(|| {
        load_pricing();
    });
}

// ----- the override catalog --------------------------------------------------

static OVERRIDES: Mutex<Option<Vec<Arc<Provider>>>> = Mutex::new(None);
static USER_OVERRIDE_ENTRIES: AtomicUsize = AtomicUsize::new(0);
static USER_OVERRIDE_LABEL: Mutex<Option<String>> = Mutex::new(None);
static OVERRIDE_REPORTED: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(Mutex::default);

fn source_label(path: Option<&Path>) -> String {
    match path {
        None => format!("package resource {}", py_repr(BUNDLED_OVERRIDES_RESOURCE)),
        Some(path) => format!("override file {}", py_repr(&path.display().to_string())),
    }
}

/// Python's `_report_override_once`.
fn report_once(key: String) -> bool {
    lock(&OVERRIDE_REPORTED).insert(key)
}

fn transient(error: &std::io::Error) -> bool {
    if matches!(
        error.kind(),
        ErrorKind::Interrupted
            | ErrorKind::WouldBlock
            | ErrorKind::TimedOut
            | ErrorKind::OutOfMemory
            | ErrorKind::ResourceBusy
            | ErrorKind::StaleNetworkFileHandle
    ) {
        return true;
    }
    // EIO, ENFILE and EMFILE, which have no kind of their own.
    cfg!(unix) && matches!(error.raw_os_error(), Some(5 | 23 | 24))
}

/// Python's `_read_override_source`: the raw provider array of one source
/// (`None` for the bundled one), and whether a failure may pass.
fn read_override_source(path: Option<&Path>) -> (Option<Value>, bool) {
    let resource = path.is_none();
    let label = source_label(path);
    let bytes = match path {
        None => BUNDLED_OVERRIDES.as_bytes().to_vec(),
        Some(path) => match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == ErrorKind::NotFound => return (None, false),
            Err(error) => {
                if report_once(format!("read:{label}")) {
                    tracing::warn!(
                        "Could not read the pricing overrides in {label}; ignoring that source: \
                         {error}"
                    );
                }
                return (None, transient(&error));
            }
        },
    };
    let Ok(text) = String::from_utf8(bytes) else {
        if report_once(format!("decode:{label}")) {
            tracing::warn!(
                "Could not decode the pricing overrides in {label} as UTF-8 text; ignoring that \
                 source"
            );
        }
        return (None, false);
    };
    if text.trim().is_empty() {
        if resource && report_once(format!("empty:{label}")) {
            tracing::warn!(
                "The pricing overrides in {label} are empty; this build shipped truncated package \
                 data"
            );
        }
        return (None, false);
    }
    let payload: Value = match serde_json::from_str(&text) {
        Ok(payload) => payload,
        Err(error) => {
            if report_once(format!("json:{label}")) {
                tracing::warn!(
                    "Could not parse the pricing overrides in {label} as JSON; ignoring that \
                     source: {error}"
                );
            }
            return (None, false);
        }
    };
    if !payload.is_array() {
        if report_once(format!("shape:{label}")) {
            tracing::warn!(
                "Ignoring the pricing overrides in {label}: the payload must be an array of \
                 providers, the same schema as upstream's data.json"
            );
        }
        return (None, false);
    }
    (Some(payload), false)
}

/// Python's `_merge_override_providers`: per provider id, the user's
/// models first, then the bundled ones it does not have.
fn merge_override_providers(
    user: &[Arc<Provider>],
    bundled: &[Arc<Provider>],
) -> Vec<Arc<Provider>> {
    let mut merged: Vec<Arc<Provider>> = Vec::new();
    for provider in user.iter().chain(bundled) {
        match merged.iter_mut().find(|p| p.id == provider.id) {
            None => merged.push(Arc::clone(provider)),
            Some(existing) => {
                let ids: HashSet<String> = existing.models.iter().map(|m| m.id.clone()).collect();
                let mut combined = (**existing).clone();
                combined.models.extend(
                    provider.models.iter().filter(|m| !ids.contains(&m.id)).map(Arc::clone),
                );
                *existing = Arc::new(combined);
            }
        }
    }
    merged
}

/// Parses one override source; an invalid payload counts as empty.
fn parse_override_source(path: Option<&Path>, retryable: &mut bool) -> Vec<Arc<Provider>> {
    let (raw, transient) = read_override_source(path);
    *retryable |= transient;
    let Some(raw) = raw else { return Vec::new() };
    match providers_from_raw(&raw) {
        Ok(providers) => providers,
        Err(error) => {
            let label = source_label(path);
            if report_once(format!("schema:{label}")) {
                tracing::warn!(
                    "Ignoring the pricing overrides in {label}: the entries failed validation \
                     against the genai-prices provider schema: {error}"
                );
            }
            Vec::new()
        }
    }
}

/// Python's `_build_price_overrides`.
fn build_price_overrides() -> (Vec<Arc<Provider>>, bool) {
    let user_path =
        lock(&SETTINGS).config_dir.as_ref().map(|dir| dir.join(USER_OVERRIDES_FILENAME));
    if let Some(path) = &user_path {
        *lock(&USER_OVERRIDE_LABEL) = Some(source_label(Some(path)));
    }
    let mut retryable = false;
    let user = match &user_path {
        Some(path) => parse_override_source(Some(path), &mut retryable),
        None => Vec::new(),
    };
    let bundled = parse_override_source(None, &mut retryable);
    USER_OVERRIDE_ENTRIES.store(user.iter().map(|p| p.models.len()).sum(), Ordering::Relaxed);
    (merge_override_providers(&user, &bundled), retryable)
}

/// Python's `_price_overrides`: built once, unless a read failed in a way
/// a later request could get past.
fn price_overrides() -> Vec<Arc<Provider>> {
    let mut cached = lock(&OVERRIDES);
    if let Some(providers) = cached.as_ref() {
        return providers.clone();
    }
    let (merged, retryable) = build_price_overrides();
    if !retryable {
        *cached = Some(merged.clone());
    }
    merged
}

/// Python's `_find_override_model`.
fn find_override_model(
    providers: &[Arc<Provider>],
    provider_id: Option<&str>,
    model_ref: &str,
) -> Option<(Arc<Provider>, Arc<ModelInfo>)> {
    let claimed = provider_id.and_then(|id| find_provider_by_id(providers, id));
    let candidates: Vec<Arc<Provider>> = match &claimed {
        Some(claimed) => vec![Arc::clone(claimed)],
        None => {
            let key = model_ref.to_lowercase();
            let matching: Vec<Arc<Provider>> = providers
                .iter()
                .filter(|p| p.model_match.as_ref().is_some_and(|m| m.is_match(&key)))
                .cloned()
                .collect();
            if matching.is_empty() { providers.to_vec() } else { matching }
        }
    };
    for provider in candidates {
        if let Some(model) = provider.find_model(model_ref, Some(providers)) {
            if claimed.is_none()
                && let Some(id) = provider_id
                && provider.id != id
                && report_once(format!("mismatch:{id}:{}:{model_ref}", provider.id))
            {
                tracing::warn!(
                    "Priced model={} from override provider {}, but the request ran against \
                     provider {}: no override provider claims that id, so the catalog was swept \
                     by model id alone and these rates may belong to a different provider's copy \
                     of the model. Give the entry the provider id {} (or a matching \
                     `provider_match`) to pin it.",
                    py_repr(model_ref),
                    py_repr(&provider.id),
                    py_repr(id),
                    py_repr(id)
                );
            }
            return Some((provider, model));
        }
    }
    None
}

fn repr_opt(value: Option<&str>) -> String {
    value.map_or_else(|| "None".to_owned(), py_repr)
}

/// Python's `_report_override_miss`.
fn report_override_miss(providers: &[Arc<Provider>], model_ref: &str, provider_id: Option<&str>) {
    let entries = USER_OVERRIDE_ENTRIES.load(Ordering::Relaxed);
    if entries > 0 && report_once(format!("miss:{model_ref}:{}", repr_opt(provider_id))) {
        let label = lock(&USER_OVERRIDE_LABEL)
            .clone()
            .unwrap_or_else(|| format!("override file {}", py_repr(USER_OVERRIDES_FILENAME)));
        tracing::warn!(
            "No pricing override matched model={} provider_id={}, though {label} contributed \
             {entries} model {}. Entries must match on the genai-prices provider id and model \
             id; the provider named here is the one the lookup searched on, after alias \
             resolution.",
            py_repr(model_ref),
            repr_opt(provider_id),
            if entries == 1 { "entry" } else { "entries" }
        );
        return;
    }
    tracing::debug!(
        "No pricing override matched model={} provider_id={}; the override catalog contributed \
         {} model entries",
        py_repr(model_ref),
        repr_opt(provider_id),
        providers.iter().map(|p| p.models.len()).sum::<usize>()
    );
}

/// The request's token counts, as `_override_price` and
/// `_estimate_from_price` take them.
#[derive(Clone, Copy)]
struct Tokens {
    input: u64,
    output: u64,
    cache_creation: Option<u64>,
    cache_read: Option<u64>,
    reasoning: Option<u64>,
}

/// Python's `_override_price`.
fn override_price(
    usage: &Usage,
    model_ref: &str,
    provider_id: Option<&str>,
    tokens: Tokens,
) -> Option<CostEstimate> {
    let providers = price_overrides();
    let found = if providers.is_empty() {
        None
    } else {
        find_override_model(&providers, provider_id, model_ref)
    };
    let Some((provider, model)) = found else {
        report_override_miss(&providers, model_ref, provider_id);
        return None;
    };
    let estimate = model
        .calc_price(usage, &provider, None, None)
        .and_then(|price| estimate_from_price(&price, usage, tokens));
    let estimate = match estimate {
        Ok(estimate) => estimate,
        Err(error) => {
            if report_once(format!("price:{model_ref}")) {
                tracing::warn!(
                    "Could not price model={} provider_id={} from the override catalog; its \
                     entry matched but its rates were rejected: {error}",
                    py_repr(model_ref),
                    repr_opt(provider_id)
                );
            }
            return None;
        }
    };
    let cost = estimate.total_cost_usd;
    if !cost.is_finite() || cost < 0.0 {
        tracing::warn!(
            "Ignoring the pricing override for model={} provider_id={}: its rates produced \
             {cost}, not a finite non-negative cost",
            py_repr(model_ref),
            repr_opt(provider_id)
        );
        return None;
    }
    tracing::debug!(
        "Priced model={} provider_id={} from override provider {}; upstream genai-prices has no \
         rates for it",
        py_repr(model_ref),
        repr_opt(provider_id),
        py_repr(&provider.id)
    );
    Some(estimate)
}

/// Python's `_category_prices`: the cache and reasoning prices, falling
/// back to the rate of the closest priced ancestor.
fn category_prices(
    resolved: &[ResolvedPrice],
    usage: &Usage,
) -> Result<Vec<ResolvedPrice>, PriceError> {
    let registry = registry();
    let categories = ["cache_write", "cache_read", "reasoning"];
    let mut prices: Vec<ResolvedPrice> = resolved
        .iter()
        .filter(|(unit, _)| {
            unit.dimensions.get("token_type").is_some_and(|t| categories.contains(&t.as_str()))
        })
        .cloned()
        .collect();
    for key in ["cache_write_tokens", "cache_read_tokens", "output_reasoning_tokens"] {
        // Python's `getattr(usage, key, None)`, which can raise.
        usage.get(key)?;
        if prices.iter().any(|(unit, _)| unit.usage_key == key) {
            continue;
        }
        let ancestors = registry.ancestor_usage_keys(key);
        let mut best: Option<&ResolvedPrice> = None;
        for entry in resolved.iter().filter(|(unit, _)| ancestors.contains(&unit.usage_key)) {
            if best.is_none_or(|b| entry.0.dimensions.len() > b.0.dimensions.len()) {
                best = Some(entry);
            }
        }
        if let (Some((parent, rate)), Some(unit)) = (best, registry.unit(key)) {
            let unit = UnitDef { per: parent.per, ..UnitDef::clone(unit) };
            prices.push((Arc::new(unit), rate.clone()));
        }
    }
    Ok(prices)
}

/// Python's `_category_costs`: cache-write, cache-read and reasoning costs,
/// `None` for a category the model has no price for.
fn category_costs(price: &PriceCalculation, usage: &Usage) -> Result<[Option<f64>; 3], PriceError> {
    let resolved = collect_resolved_model_prices(&price.model_price, registry())?;
    let prices = category_prices(&resolved, usage)?;
    let counts = compute_registry_priced_counts(&prices, usage)?;
    let tiered =
        resolved.iter().any(|(_, rate)| matches!(rate, crate::pricing::PriceValue::Tiered { .. }));
    let total_input_tokens = if tiered { usage.get("input_tokens")? } else { 0 };
    let mut costs = [0.0_f64; 3];
    let mut seen = [false; 3];
    for (unit, rate) in &prices {
        let index = match unit.dimensions.get("token_type").map(String::as_str) {
            Some("cache_write") => 0,
            Some("cache_read") => 1,
            Some("reasoning") => 2,
            _ => continue,
        };
        seen[index] = true;
        let count = counts.get(&unit.usage_key).copied();
        costs[index] += calc_unit_price(Some(rate), count, total_input_tokens, unit.per).to_f64();
    }
    Ok([0, 1, 2].map(|i| seen[i].then_some(costs[i])))
}

/// Python's `_estimate_from_price`.
fn estimate_from_price(
    price: &PriceCalculation,
    usage: &Usage,
    tokens: Tokens,
) -> Result<CostEstimate, PriceError> {
    let [cache_creation, cache_read, reasoning] = category_costs(price, usage)?;
    Ok(CostEstimate {
        total_cost_usd: price.total_price.to_f64(),
        input_cost_usd: price.input_price.to_f64(),
        output_cost_usd: price.output_price.to_f64(),
        input_tokens: tokens.input,
        output_tokens: tokens.output,
        cache_creation_tokens: tokens.cache_creation,
        cache_read_tokens: tokens.cache_read,
        reasoning_tokens: tokens.reasoning,
        cache_creation_cost_usd: tokens.cache_creation.and(cache_creation),
        cache_read_cost_usd: tokens.cache_read.and(cache_read),
        reasoning_cost_usd: tokens.reasoning.and(reasoning),
    })
}

fn nonzero(count: u64) -> Option<i128> {
    (count > 0).then_some(i128::from(count))
}

/// Python's `_estimate_cost`: the estimate for one request's LangChain
/// `usage_metadata` (as JSON), or `None` when it cannot be priced.
pub fn estimate_cost_detail(
    usage_metadata: Option<&Value>,
    model_name: &str,
    provider: &str,
) -> Option<CostEstimate> {
    let model_ref = model_name.trim();
    let provider_key = provider.trim().to_lowercase();
    let usage_metadata = usage_metadata.and_then(Value::as_object).filter(|u| !u.is_empty())?;
    if model_ref.is_empty() {
        return None;
    }
    if UNPRICEABLE_PROVIDERS.contains(&provider_key.as_str()) {
        tracing::debug!(
            "Cost estimate unavailable for non-API provider={} model={}",
            py_repr(provider),
            py_repr(model_ref)
        );
        return None;
    }
    let input_tokens = token_count(usage_metadata.get("input_tokens"));
    let mut output_tokens = token_count(usage_metadata.get("output_tokens"));
    if input_tokens == 0 && output_tokens == 0 {
        tracing::debug!(
            "Usage reports only a combined token total, which cannot be priced: model={} \
             provider={}",
            py_repr(model_ref),
            py_repr(provider)
        );
        return None;
    }
    let input_details = usage_metadata.get("input_token_details").and_then(Value::as_object);
    let cache_details_reported = input_details.is_some();
    let (original_cache_read, original_writes, mut input_audio_tokens) = match input_details {
        Some(details) => (
            token_count(details.get("cache_read")),
            cache_write_counts(details),
            clamped_detail(details.get("audio"), input_tokens, "input audio", model_ref, provider),
        ),
        None => (0, (0, 0, 0), 0),
    };
    let output_details = usage_metadata.get("output_token_details").and_then(Value::as_object);
    let reasoning_details_reported = output_details.is_some();
    let (output_audio_tokens, output_reasoning_tokens) = match output_details {
        Some(details) => {
            let reasoning = token_count(details.get("reasoning"));
            if provider_key == "perplexity" {
                output_tokens += reasoning;
            }
            let audio = clamped_detail(
                details.get("audio"),
                output_tokens,
                "output audio",
                model_ref,
                provider,
            );
            let reasoning_value = Value::from(reasoning);
            let reasoning = clamped_detail(
                Some(&reasoning_value),
                output_tokens,
                "output reasoning",
                model_ref,
                provider,
            );
            (audio, reasoning)
        }
        None => (0, 0),
    };
    let full = Value::Object(usage_metadata.clone());
    let (cache_read_tokens, cache_writes) = cache_token_counts(Some(&full));
    if cache_read_tokens != original_cache_read || cache_writes != original_writes {
        tracing::warn!(
            "Cache token counts exceed the inclusive input total; clamping for pricing. model={} \
             provider={} input={input_tokens} cache_read={original_cache_read}->{cache_read_tokens} \
             cache_write generic={}->{} 5m={}->{} 1h={}->{}",
            py_repr(model_ref),
            py_repr(provider),
            original_writes.0,
            cache_writes.0,
            original_writes.1,
            cache_writes.1,
            original_writes.2,
            cache_writes.2
        );
    }
    let (generic_write, write_5m, write_1h) = cache_writes;
    let cache_write_tokens = if generic_write > 0 { generic_write } else { write_5m + write_1h };
    if input_audio_tokens > 0
        && (cache_read_tokens > 0 || generic_write > 0 || write_5m > 0 || write_1h > 0)
    {
        if !AUDIO_CACHE_OVERLAP_REPORTED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "Pricing audio input at the ordinary input rate because the catalog wants an \
                 audio/cache intersection, which LangChain does not report. This understates \
                 requests that mix audio with prompt caching. model={} provider={} \
                 audio={input_audio_tokens}",
                py_repr(model_ref),
                py_repr(provider)
            );
        }
        input_audio_tokens = 0;
    }
    if !load_pricing() {
        return None;
    }
    let provider_id = alias(&provider_key).unwrap_or(&provider_key);
    let provider_id = (!provider_id.is_empty()).then_some(provider_id);
    let usage = Usage::new([
        ("input_tokens", Some(i128::from(input_tokens))),
        ("output_tokens", Some(i128::from(output_tokens))),
        ("cache_read_tokens", nonzero(cache_read_tokens)),
        ("cache_write_tokens", nonzero(cache_write_tokens)),
        ("cache_write_5m_tokens", nonzero(write_5m)),
        ("cache_write_1h_tokens", nonzero(write_1h)),
        ("input_audio_tokens", nonzero(input_audio_tokens)),
        ("output_audio_tokens", nonzero(output_audio_tokens)),
        ("output_reasoning_tokens", nonzero(output_reasoning_tokens)),
    ]);
    PRICING_CONTRACT_BROKEN.store(false, Ordering::Relaxed);
    let tokens = Tokens {
        input: input_tokens,
        output: output_tokens,
        cache_creation: cache_details_reported.then_some(cache_write_tokens),
        cache_read: cache_details_reported.then_some(cache_read_tokens),
        reasoning: reasoning_details_reported.then_some(output_reasoning_tokens),
    };
    let estimate = calc_price(&usage, model_ref, provider_id)
        .and_then(|price| estimate_from_price(&price, &usage, tokens));
    let estimate = match estimate {
        Ok(estimate) => estimate,
        Err(PriceError::Lookup(error)) => {
            if let Some(estimate) = override_price(&usage, model_ref, provider_id, tokens) {
                return Some(estimate);
            }
            tracing::debug!(
                "Cost estimate unavailable for model={} provider={}: {error}",
                py_repr(model_ref),
                py_repr(provider)
            );
            return None;
        }
        Err(error) => {
            tracing::debug!(
                "Cost estimate unavailable for model={} provider={}: {error}",
                py_repr(model_ref),
                py_repr(provider)
            );
            return None;
        }
    };
    let values = [estimate.total_cost_usd, estimate.input_cost_usd, estimate.output_cost_usd];
    values.iter().all(|v| v.is_finite() && *v >= 0.0).then_some(estimate)
}

/// Python's `estimate_cost`: the estimated USD cost of one request, or
/// `None` when it cannot be priced.
pub fn estimate_cost(
    usage_metadata: Option<&Value>,
    model_name: &str,
    provider: &str,
) -> Option<f64> {
    estimate_cost_detail(usage_metadata, model_name, provider).map(|e| e.total_cost_usd)
}

/// Python's `_resolve_pricing_provider`.
pub(crate) fn resolve_pricing_provider(
    provider: Option<&str>,
    fallback_provider: &str,
    prefer_fallback_provider: bool,
) -> String {
    let explicit = provider.filter(|p| !p.is_empty()).unwrap_or("");
    let resolved = if explicit.is_empty() { fallback_provider } else { explicit };
    if !explicit.is_empty() && !prefer_fallback_provider {
        return explicit.to_owned();
    }
    let fallback_key = fallback_provider.trim().to_lowercase();
    if alias(&fallback_key).is_some() || UNPRICEABLE_PROVIDERS.contains(&fallback_key.as_str()) {
        return fallback_provider.to_owned();
    }
    resolved.to_owned()
}

/// Python's `resolve_message_model`: the model and provider a reply's
/// `response_metadata` names, with fallbacks.
pub fn resolve_message_model(
    response_metadata: &Map<String, Value>,
    fallback_model: &str,
    fallback_provider: &str,
    prefer_fallback_provider: bool,
) -> (String, String) {
    let truthy = |key: &str| response_metadata.get(key).filter(|v| super::breakdown::truthy(v));
    let model = truthy("model_name").or_else(|| truthy("model"));
    let model = match model {
        Some(Value::String(name)) => name.clone(),
        _ => fallback_model.to_owned(),
    };
    let provider = truthy("model_provider").or_else(|| truthy("provider")).and_then(Value::as_str);
    let provider = resolve_pricing_provider(provider, fallback_provider, prefer_fallback_provider);
    (model, provider)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use serde_json::json;

    #[test]
    fn prices_a_known_model_with_cache_categories() {
        let usage = json!({
            "input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100,
            "input_token_details": {"cache_read": 400},
            "output_token_details": {"reasoning": 20}
        });
        let estimate = estimate_cost_detail(Some(&usage), "gpt-4o", "openai").unwrap();
        assert!(estimate.total_cost_usd > 0.0);
        assert_eq!(estimate.cache_read_tokens, Some(400));
        assert!(estimate.cache_read_cost_usd.is_some());
        assert_eq!(estimate.reasoning_tokens, Some(20));
        assert!(estimate.reasoning_cost_usd.is_some());
        assert_eq!(estimate_cost(Some(&usage), "no-such-model-xyz", "openai"), None);
        assert_eq!(estimate_cost(Some(&usage), "gpt-4o", "openai_codex"), None);
    }

    #[test]
    fn bundled_overrides_price_their_models() {
        let usage = json!({"input_tokens": 1_000_000, "output_tokens": 0});
        let cost = estimate_cost(Some(&usage), "glm-4-7", "baseten").unwrap();
        assert!((cost - 0.6).abs() < 1e-12);
    }

    #[test]
    fn cache_counts_clamp_to_input() {
        let usage = json!({"input_tokens": 10, "input_token_details": {
            "cache_read": 8, "ephemeral_5m_input_tokens": 5}});
        assert_eq!(cache_token_counts(Some(&usage)), (8, (0, 2, 0)));
    }
}
