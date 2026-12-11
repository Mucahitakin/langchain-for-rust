//! Provider profiles, Python's `profiles/provider/provider_profiles.py`.

use std::fmt;
use std::sync::Arc;

use langchain::Result;
use serde_json::{Map, Value};

use super::keys::validate_profile_key;
use super::registry::{lookup, with_registry, with_registry_mut};

/// Runs with the raw model spec before the model is built; failing stops the
/// build. Python's `pre_init`.
pub type PreInit = Arc<dyn Fn(&str) -> Result<()> + Send + Sync>;

/// Makes arguments for `init_chat_model` when a model is built, such as ones
/// read from the environment. Python's `init_kwargs_factory`.
pub type InitKwargsFactory = Arc<dyn Fn() -> Result<Map<String, Value>> + Send + Sync>;

/// How to build a chat model for a provider or a model, Python's
/// `ProviderProfile`: arguments for
/// [`init_chat_model`](langchain::chat_models::InitChatModel::kwarg), a check
/// run before, and arguments made at build time. Used by
/// [`resolve_model`](super::resolve_model) for `provider:model` strings; a
/// model built by you is used as it is. How the agent works with the model
/// belongs in a [`HarnessProfile`](super::HarnessProfile).
#[derive(Clone, Default)]
pub struct ProviderProfile {
    /// Arguments passed to `init_chat_model`. Those of
    /// [`init_kwargs_factory`](Self::init_kwargs_factory) win over them.
    pub init_kwargs: Map<String, Value>,
    /// Runs with the spec before the factory and the build.
    pub pre_init: Option<PreInit>,
    /// Makes more arguments at every build.
    pub init_kwargs_factory: Option<InitKwargsFactory>,
}

impl fmt::Debug for ProviderProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProviderProfile")
            .field("init_kwargs", &self.init_kwargs)
            .field("pre_init", &self.pre_init.is_some())
            .field("init_kwargs_factory", &self.init_kwargs_factory.is_some())
            .finish()
    }
}

/// Registers a provider profile for a provider (`"my_provider"`) or one
/// model (`"my_provider:my-model:tag"`, the first colon separates the
/// provider), Python's `register_provider_profile`. Registering a key again
/// merges the new profile over the old one (see [`merge_provider_profiles`]),
/// also over the built-in profiles of `openai`, `openrouter`, and `nvidia`.
/// Register before building models. Fails when the key is malformed (see
/// [`validate_profile_key`](super::validate_profile_key)).
pub fn register_provider_profile(key: &str, profile: ProviderProfile) -> Result<()> {
    validate_profile_key(key)?;
    with_registry_mut(|registry| registry.add_provider(key, profile));
    Ok(())
}

/// The provider profile for a spec, Python's `get_provider_profile`: that of
/// the exact spec merged over that of its provider (the part before the
/// first colon), either alone, or `None`. Empty specs and specs with an
/// empty half match nothing. To build a model use
/// [`apply_provider_profile`] or [`resolve_model`](super::resolve_model).
pub fn get_provider_profile(spec: &str) -> Option<ProviderProfile> {
    with_registry(|registry| lookup(&registry.provider, spec, merge_provider_profiles))
}

/// The arguments to build `spec` with, Python's `apply_provider_profile`:
/// those of the matching profile, then its factory's, then `kwargs`, each
/// winning over the ones before. Runs the profile's `pre_init` first unless
/// `run_pre_init` is false. Without a profile, `kwargs` alone.
pub fn apply_provider_profile(
    spec: &str,
    kwargs: Option<&Map<String, Value>>,
    run_pre_init: bool,
) -> Result<Map<String, Value>> {
    let base = kwargs.cloned().unwrap_or_default();
    let Some(profile) = get_provider_profile(spec) else {
        return Ok(base);
    };
    if run_pre_init && let Some(pre_init) = &profile.pre_init {
        pre_init(spec)?;
    }
    let mut merged = profile.init_kwargs.clone();
    if let Some(factory) = &profile.init_kwargs_factory {
        merged.extend(factory()?);
    }
    merged.extend(base);
    Ok(merged)
}

/// Layers `over` on `base`, Python's `_merge_provider_profiles`: arguments
/// merge with `over` winning per key; `pre_init` checks and factories chain,
/// those of `base` first (a failure stops the chain), the factories' outputs
/// merging with `over` winning; a field set on one side only is taken as it
/// is.
pub fn merge_provider_profiles(base: &ProviderProfile, over: &ProviderProfile) -> ProviderProfile {
    let pre_init = match (&base.pre_init, &over.pre_init) {
        (Some(first), Some(second)) => {
            let (first, second) = (Arc::clone(first), Arc::clone(second));
            let chained: PreInit = Arc::new(move |spec: &str| {
                first(spec)?;
                second(spec)
            });
            Some(chained)
        }
        (first, second) => second.clone().or_else(|| first.clone()),
    };
    let init_kwargs_factory = match (&base.init_kwargs_factory, &over.init_kwargs_factory) {
        (Some(first), Some(second)) => {
            let (first, second) = (Arc::clone(first), Arc::clone(second));
            let chained: InitKwargsFactory = Arc::new(move || {
                let mut result = first()?;
                result.extend(second()?);
                Ok(result)
            });
            Some(chained)
        }
        (first, second) => second.clone().or_else(|| first.clone()),
    };
    let mut init_kwargs = base.init_kwargs.clone();
    init_kwargs.extend(over.init_kwargs.clone());
    ProviderProfile { init_kwargs, pre_init, init_kwargs_factory }
}
