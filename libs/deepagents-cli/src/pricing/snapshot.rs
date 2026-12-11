//! Python's `genai_prices.data_snapshot`: the catalog in use, the bundled
//! one or the last one the background refresh fetched.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};

use chrono::{DateTime, Utc};

use super::types::{
    ModelInfo, PriceCalculation, PriceError, Provider, Usage, find_provider_by_id,
    providers_from_raw,
};

/// The catalog bundled with genai-prices 0.3.0.
const BUNDLED_JSON: &str = include_str!("../../data/genai_prices/data.json");

type ProviderKey = (Option<String>, Option<String>, Option<String>);
type LookupKey = (Option<String>, Option<String>, String);
type Found = (Arc<Provider>, Arc<ModelInfo>);

/// Python's `DataSnapshot`.
#[derive(Debug)]
pub struct DataSnapshot {
    /// The providers.
    pub providers: Vec<Arc<Provider>>,
    /// Whether the refresh fetched it.
    pub from_auto_update: bool,
    /// When it was made.
    pub timestamp: DateTime<Utc>,
    lookups: Mutex<HashMap<LookupKey, Found>>,
    provider_cache: Mutex<HashMap<ProviderKey, Arc<Provider>>>,
    provider_misses: Mutex<HashSet<ProviderKey>>,
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl DataSnapshot {
    /// A snapshot of these providers.
    pub fn new(providers: Vec<Arc<Provider>>, from_auto_update: bool) -> Self {
        Self {
            providers,
            from_auto_update,
            timestamp: Utc::now(),
            lookups: Mutex::default(),
            provider_cache: Mutex::default(),
            provider_misses: Mutex::default(),
        }
    }

    /// Python's `calc`.
    pub fn calc(
        &self,
        usage: &Usage,
        model_ref: &str,
        provider_id: Option<&str>,
        provider_api_url: Option<&str>,
        timestamp: Option<DateTime<Utc>>,
        price_context: Option<&BTreeMap<String, String>>,
    ) -> Result<PriceCalculation, PriceError> {
        let timestamp = timestamp.unwrap_or_else(Utc::now);
        let (provider, model) =
            self.find_provider_model(model_ref, None, provider_id, provider_api_url)?;
        model.calc_price(usage, &provider, Some(timestamp), price_context)
    }

    /// Python's `find_provider_model`.
    pub fn find_provider_model(
        &self,
        model_ref: &str,
        provider: Option<&Arc<Provider>>,
        provider_id: Option<&str>,
        provider_api_url: Option<&str>,
    ) -> Result<(Arc<Provider>, Arc<ModelInfo>), PriceError> {
        let mut model_ref = model_ref.to_lowercase();
        let mut provider_id = provider_id.map(str::to_owned);
        if let Some(id) = &provider_id
            && id.to_lowercase() == "litellm"
            && let Some((actual_provider, actual_model)) = model_ref.split_once('/')
            && !actual_provider.is_empty()
            && find_provider_by_id(&self.providers, actual_provider).is_some()
        {
            let (actual_provider, actual_model) =
                (actual_provider.to_owned(), actual_model.to_owned());
            provider_id = Some(actual_provider);
            model_ref = actual_model;
        }
        let (key, provider) = match provider {
            Some(provider) => {
                let key = (Some(provider.id.clone()), None, model_ref.clone());
                if let Some(found) = lock(&self.lookups).get(&key) {
                    return Ok(found.clone());
                }
                (key, Arc::clone(provider))
            }
            None => {
                let key =
                    (provider_id.clone(), provider_api_url.map(str::to_owned), model_ref.clone());
                if let Some(found) = lock(&self.lookups).get(&key) {
                    return Ok(found.clone());
                }
                let provider =
                    self.find_provider(Some(&model_ref), provider_id.as_deref(), provider_api_url)?;
                (key, provider)
            }
        };
        match provider.find_model(&model_ref, Some(&self.providers)) {
            Some(model) => {
                let found = (provider, model);
                lock(&self.lookups).insert(key, found.clone());
                Ok(found)
            }
            None => Err(PriceError::Lookup(format!(
                "Unable to find model with model_ref={} in {}",
                crate::paths::py_repr(&model_ref),
                provider.id
            ))),
        }
    }

    /// Python's `find_provider`.
    pub fn find_provider(
        &self,
        model_ref: Option<&str>,
        provider_id: Option<&str>,
        provider_api_url: Option<&str>,
    ) -> Result<Arc<Provider>, PriceError> {
        let key: ProviderKey = (
            model_ref.map(str::to_owned),
            provider_id.map(str::to_owned),
            provider_api_url.map(str::to_owned),
        );
        if let Some(provider) = lock(&self.provider_cache).get(&key) {
            return Ok(Arc::clone(provider));
        }
        let miss = |snapshot: &Self| {
            lock(&snapshot.provider_misses).insert(key.clone());
            lookup_error(model_ref, provider_id, provider_api_url)
        };
        if lock(&self.provider_misses).contains(&key) {
            return Err(lookup_error(model_ref, provider_id, provider_api_url));
        }
        let hit = |provider: &Arc<Provider>| {
            lock(&self.provider_cache).insert(key.clone(), Arc::clone(provider));
            Ok(Arc::clone(provider))
        };
        if let Some(id) = provider_id {
            if let Some(provider) = find_provider_by_id(&self.providers, id) {
                return hit(&provider);
            }
            if id.to_lowercase() != "litellm" {
                return Err(miss(self));
            }
        }
        if let Some(url) = provider_api_url {
            return match self.providers.iter().find(|p| p.matches_api_url(url)) {
                Some(provider) => hit(provider),
                None => Err(miss(self)),
            };
        }
        if let Some(model_ref) = model_ref.filter(|m| !m.is_empty())
            && let Some(provider) = self
                .providers
                .iter()
                .find(|p| p.model_match.as_ref().is_some_and(|m| m.is_match(model_ref)))
        {
            return hit(provider);
        }
        Err(miss(self))
    }
}

fn lookup_error(
    model_ref: Option<&str>,
    provider_id: Option<&str>,
    provider_api_url: Option<&str>,
) -> PriceError {
    let repr = |text: Option<&str>| text.map_or_else(|| "None".to_owned(), crate::paths::py_repr);
    if let Some(id) = provider_id.filter(|id| id.to_lowercase() != "litellm") {
        return PriceError::Lookup(format!(
            "Unable to find provider provider_id={}",
            crate::paths::py_repr(id)
        ));
    }
    if let Some(url) = provider_api_url {
        return PriceError::Lookup(format!(
            "Unable to find provider provider_api_url={}",
            crate::paths::py_repr(url)
        ));
    }
    PriceError::Lookup(format!("Unable to find provider with model matching {}", repr(model_ref)))
}

/// The bundled catalog, parsed once; an error if it does not parse.
pub fn bundled_snapshot() -> Result<Arc<DataSnapshot>, String> {
    static BUNDLED: OnceLock<Result<Arc<DataSnapshot>, String>> = OnceLock::new();
    BUNDLED
        .get_or_init(|| {
            let raw: serde_json::Value =
                serde_json::from_str(BUNDLED_JSON).map_err(|e| e.to_string())?;
            let providers = providers_from_raw(&raw)?;
            Ok(Arc::new(DataSnapshot::new(providers, false)))
        })
        .clone()
}

static CUSTOM: RwLock<Option<Arc<DataSnapshot>>> = RwLock::new(None);

/// Python's `set_custom_snapshot`.
pub fn set_custom_snapshot(snapshot: Option<Arc<DataSnapshot>>) {
    *CUSTOM.write().unwrap_or_else(PoisonError::into_inner) = snapshot;
}

/// Python's `get_snapshot`: the fetched catalog, or the bundled one.
pub fn get_snapshot() -> Result<Arc<DataSnapshot>, String> {
    if let Some(custom) = CUSTOM.read().unwrap_or_else(PoisonError::into_inner).as_ref() {
        return Ok(Arc::clone(custom));
    }
    bundled_snapshot()
}

/// Python's `genai_prices.calc_price`.
///
/// # Errors
///
/// [`PriceError::Lookup`] when no provider or model matches, otherwise
/// [`PriceError::Value`].
pub fn calc_price(
    usage: &Usage,
    model_ref: &str,
    provider_id: Option<&str>,
) -> Result<PriceCalculation, PriceError> {
    get_snapshot().map_err(PriceError::Value)?.calc(usage, model_ref, provider_id, None, None, None)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn bundled_catalog_prices_known_models() {
        let snapshot = bundled_snapshot().unwrap();
        assert_eq!(snapshot.providers.len(), 47);
        let usage = Usage::new([("input_tokens", Some(1_000_000)), ("output_tokens", Some(0))]);
        let price = snapshot.calc(&usage, "gpt-4o", Some("openai"), None, None, None).unwrap();
        assert!(price.total_price > super::super::decimal::Decimal::ZERO);
        let missing = snapshot.calc(&usage, "no-such-model", Some("openai"), None, None, None);
        assert!(matches!(missing, Err(PriceError::Lookup(_))));
        let provider = snapshot.find_provider(None, Some("nope"), None);
        assert_eq!(provider.unwrap_err().to_string(), "Unable to find provider provider_id='nope'");
    }
}
