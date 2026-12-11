//! The registries of profiles, with the built-in profiles registered on first
//! use, as Python's lazy `_ensure_builtin_profiles_loaded`.

use std::collections::HashMap;
use std::sync::{LazyLock, PoisonError, RwLock};

use langchain::{ChatModel, Result};

use super::harness::{HarnessProfile, HarnessProfileConfig, merge_profiles};
use super::keys::validate_profile_key;
use super::provider::{ProviderProfile, merge_provider_profiles};

/// Both registries, keyed by `provider` or `provider:model`.
#[derive(Default)]
pub(crate) struct Registry {
    pub(crate) harness: HashMap<String, HarnessProfile>,
    pub(crate) provider: HashMap<String, ProviderProfile>,
}

impl Registry {
    /// Python's `_register_harness_profile_impl` without the key check:
    /// merges over an earlier registration.
    pub(crate) fn add_harness(&mut self, key: &str, profile: HarnessProfile) {
        let merged = match self.harness.get(key) {
            Some(existing) => merge_profiles(existing, &profile),
            None => profile,
        };
        self.harness.insert(key.to_owned(), merged);
    }

    /// Python's `_register_provider_profile_impl` without the key check.
    pub(crate) fn add_provider(&mut self, key: &str, profile: ProviderProfile) {
        let merged = match self.provider.get(key) {
            Some(existing) => merge_provider_profiles(existing, &profile),
            None => profile,
        };
        self.provider.insert(key.to_owned(), merged);
    }
}

static REGISTRY: LazyLock<RwLock<Registry>> = LazyLock::new(|| {
    let mut registry = Registry::default();
    super::builtin::register(&mut registry);
    RwLock::new(registry)
});

pub(crate) fn with_registry<T>(f: impl FnOnce(&Registry) -> T) -> T {
    f(&REGISTRY.read().unwrap_or_else(PoisonError::into_inner))
}

pub(crate) fn with_registry_mut<T>(f: impl FnOnce(&mut Registry) -> T) -> T {
    f(&mut REGISTRY.write().unwrap_or_else(PoisonError::into_inner))
}

/// Python's `_get_harness_profile` / `get_provider_profile` lookup: the exact
/// spec merged over its provider, either alone, or `None`.
pub(crate) fn lookup<P: Clone>(
    profiles: &HashMap<String, P>,
    spec: &str,
    merge: impl Fn(&P, &P) -> P,
) -> Option<P> {
    if spec.is_empty() {
        return None;
    }
    let provider = match spec.split_once(':') {
        Some((provider, model)) if provider.is_empty() || model.is_empty() => return None,
        Some((provider, _)) => profiles.get(provider),
        None => None,
    };
    match (profiles.get(spec), provider) {
        (Some(exact), Some(base)) => Some(merge(base, exact)),
        (Some(exact), None) => Some(exact.clone()),
        (None, base) => base.cloned(),
    }
}

/// Registers a harness profile for a provider (`"my_provider"`) or one model
/// (`"my_provider:my-model:tag"`; only the first colon separates the
/// provider), Python's `register_harness_profile`. A model's settings inherit
/// those of its provider. Registering a key again merges the new profile
/// over the old one (see [`merge_profiles`]), also over the built-in profiles.
/// Register before building agents. Fails when the key is malformed (see
/// [`validate_profile_key`](super::validate_profile_key)) or the profile is
/// invalid (see [`HarnessProfile::validate`]).
pub fn register_harness_profile(key: &str, profile: HarnessProfile) -> Result<()> {
    validate_profile_key(key)?;
    profile.validate()?;
    with_registry_mut(|registry| registry.add_harness(key, profile));
    Ok(())
}

/// Registers a declarative profile, which Python's
/// `register_harness_profile` accepts too: it is turned into a
/// [`HarnessProfile`] first.
pub fn register_harness_profile_config(key: &str, config: &HarnessProfileConfig) -> Result<()> {
    config.validate()?;
    register_harness_profile(key, config.to_harness_profile())
}

/// The harness profile registered for a spec, Python's `_get_harness_profile`:
/// that of the exact spec merged over that of its provider, either alone, or
/// `None`.
pub fn get_harness_profile(spec: &str) -> Option<HarnessProfile> {
    with_registry(|registry| lookup(&registry.harness, spec, merge_profiles))
}

/// The harness profile of a model, Python's `_harness_profile_for_model`.
///
/// With the spec the model was built from, that spec's profile. Otherwise,
/// from the model's [provider](ChatModel::provider) and
/// [name](ChatModel::model_name): first an exact registration of
/// `provider:name`, then of the name itself when it contains a colon (a name
/// that already says its provider); then the provider's profile, or, when
/// the model reports no provider, that of the names' provider part. An
/// empty profile when nothing matches.
pub fn harness_profile_for_model(model: &dyn ChatModel, spec: Option<&str>) -> HarnessProfile {
    if let Some(spec) = spec {
        return get_harness_profile(spec).unwrap_or_default();
    }
    let identifier = super::get_model_identifier(model);
    let provider = super::get_model_provider(model);
    let mut candidates = Vec::new();
    if let (Some(provider), Some(identifier)) = (&provider, &identifier) {
        candidates.push(format!("{provider}:{identifier}"));
    }
    if let Some(identifier) = identifier.as_ref().filter(|id| id.contains(':')) {
        candidates.push(identifier.clone());
    }
    for candidate in &candidates {
        let registered = with_registry(|registry| registry.harness.contains_key(candidate));
        if registered && let Some(profile) = get_harness_profile(candidate) {
            return profile;
        }
    }
    let fallback = match provider {
        Some(provider) => vec![provider],
        None => candidates,
    };
    fallback.iter().find_map(|key| get_harness_profile(key)).unwrap_or_default()
}

/// [`harness_profile_for_model`] of a model built by you.
pub fn harness_profile_for(model: &dyn ChatModel) -> HarnessProfile {
    harness_profile_for_model(model, None)
}
