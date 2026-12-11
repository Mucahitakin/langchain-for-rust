//! Swaps the model or its settings from the run context, Python's
//! `ConfigurableModelMiddleware` (`configurable_model.py`) as subagents use
//! it (`persist_model_state=False`).
//!
//! The run context may carry `model`, a `provider:model` spec, and
//! `model_params`, extra model settings. A spec the model does not already
//! match is resolved (after the `[models] allowed` policy check, whose
//! denial fails the call) and built with the model factory; a spec that
//! cannot be built leaves the current model, as Python's non-strict
//! resolution does. Python merges `model_params` into the call's settings;
//! here they are constructor parameters of a rebuilt model, which is how
//! this port passes model settings. The `### Model Identity` section of the
//! system prompt is patched for a swapped model.
//!
//! Differences that remain: the OpenAI `prompt_cache_key` and Fireworks
//! session settings are not injected (the main agent of this port does not
//! inject them either), and no resume metadata is written, as for Python's
//! subagent instances. The main agent's `persist_model_state=True` half is
//! [`ModelStateRecorder`]: this port rebuilds the main agent on a model
//! switch, so its model and settings are fixed per agent. Anthropic-only settings need no stripping on a
//! cross-provider swap: they travel in the `anthropic` provider options,
//! which other providers ignore.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use langchain::agents::middleware::{Hooks, Middleware, ModelRequest, NextModel};
use langchain::language_models::ChatModel;
use langchain_core::messages::AiMessage;
use serde_json::{Map, Value};

use crate::approvals::mode::ContextView;
use crate::config::Config;
use crate::env::Env;
use crate::model::ModelFactory;

/// Most models kept built at once.
const CACHE_SIZE: usize = 8;

/// Python's `ConfigurableModelMiddleware(persist_model_state=False)`.
pub struct ConfigurableModel {
    factory: Option<ModelFactory>,
    env: Env,
    config: Config,
    cache: Mutex<HashMap<String, Arc<dyn ChatModel>>>,
}

impl ConfigurableModel {
    /// A middleware building swapped models with `factory`.
    pub fn new(factory: Option<ModelFactory>, env: Env, config: Config) -> Self {
        Self { factory, env, config, cache: Mutex::new(HashMap::new()) }
    }

    /// Python's `create_model(spec, profile_overrides=...)` with the
    /// context's `model_params`; `Ok(None)` when it cannot be built.
    fn build(
        &self,
        spec: &str,
        params: &Map<String, Value>,
        profile_overrides: &Map<String, Value>,
    ) -> langchain::Result<Option<(Arc<dyn ChatModel>, crate::model::ModelChoice)>> {
        crate::model::require_model_allowed(&self.config, spec)
            .map_err(langchain::Error::Config)?;
        let Some(factory) = &self.factory else { return Ok(None) };
        let mut choice = match crate::model::resolve_model(spec, &self.env, &self.config) {
            Ok(choice) => choice,
            Err(message) => {
                tracing::error!(
                    "Failed to resolve runtime model override '{spec}'; continuing with current \
                     model: {message}"
                );
                return Ok(None);
            }
        };
        choice.params.extend(params.clone());
        choice.profile_overrides.extend(profile_overrides.clone());
        let key = serde_json::json!([spec, choice.params, choice.profile_overrides]).to_string();
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(model) = cache.get(&key) {
            return Ok(Some((Arc::clone(model), choice)));
        }
        match factory(&choice) {
            Ok(model) => {
                if cache.len() >= CACHE_SIZE {
                    cache.clear();
                }
                cache.insert(key, Arc::clone(&model));
                Ok(Some((model, choice)))
            }
            Err(message) => {
                tracing::error!(
                    "Failed to resolve runtime model override '{spec}'; continuing with current \
                     model: {message}"
                );
                Ok(None)
            }
        }
    }
}

/// Python's `MODEL_IDENTITY_RE.sub(new_identity, prompt, count=1)`: the
/// section from `### Model Identity\n\n` up to the next `###` or the end.
pub fn patch_model_identity(prompt: &str, section: &str) -> Option<String> {
    const HEADING: &str = "### Model Identity\n\n";
    let start = prompt.find(HEADING)?;
    let body = start + HEADING.len();
    let end = prompt[body..].find("###").map_or(prompt.len(), |i| body + i);
    Some(format!("{}{section}{}", &prompt[..start], &prompt[end..]))
}

fn object(view: &ContextView, name: &str) -> Map<String, Value> {
    match view.get(name) {
        Some(Value::Object(map)) => map.clone(),
        _ => Map::new(),
    }
}

#[async_trait]
impl Middleware for ConfigurableModel {
    fn name(&self) -> String {
        "ConfigurableModelMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> langchain::Result<AiMessage> {
        // Python's `cache_request.set(None)`: a non-persisting middleware's
        // requests are no main-model cache activity.
        crate::cold_cache::CACHE_REQUEST.scope(None, self.swap_and_run(request, next)).await
    }
}

impl ConfigurableModel {
    /// The model swap of [`Middleware::wrap_model_call`].
    async fn swap_and_run(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> langchain::Result<AiMessage> {
        let view = ContextView::of(&request.context);
        if !view.present || view.unexpected_type.is_some() {
            return next.run(request).await;
        }
        let params = object(&view, "model_params");
        let profile_overrides = object(&view, "profile_overrides");
        let requested = view.str("model").filter(|spec| !spec.is_empty()).map(str::to_owned);
        let swap = requested
            .as_deref()
            .filter(|spec| !deepagents::profiles::model_matches_spec(request.model.as_ref(), spec));
        let spec = match swap {
            Some(spec) => Some(spec.to_owned()),
            // Settings alone rebuild the current model with them.
            None if !params.is_empty() => {
                Some(format!("{}:{}", request.model.provider(), request.model.model_name()))
            }
            None => None,
        };
        let Some(spec) = spec else { return next.run(request).await };
        let swapped = swap.is_some();
        let built = self.build(&spec, &params, &profile_overrides)?;
        let Some((model, choice)) = built else { return next.run(request).await };
        request.model = Arc::clone(&model);
        if swapped && let Some(prompt) = request.system_prompt() {
            let section = crate::prompt::build_model_identity_section(
                Some(&choice.model_name),
                Some(&choice.provider),
                crate::model::context_limit(model.as_ref()),
            );
            match patch_model_identity(&prompt, &section) {
                Some(patched) if patched != prompt => {
                    request = request.with_system_prompt(Some(patched));
                }
                _ if prompt.contains("### Model Identity") => tracing::warn!(
                    "System prompt contains '### Model Identity' but regex did not match; \
                     identity section was NOT updated for model '{}'.",
                    choice.model_name
                ),
                _ => {}
            }
        }
        next.run(request).await
    }
}

/// Python's `ConfigurableModelMiddleware(persist_model_state=True)` of the
/// main agent: after every successful model call, the private resume and
/// cold-cache channels (`_last_model_request_at`, `_last_cache_model_spec`,
/// `_last_cache_endpoint`, `_model_spec`, `_model_params`,
/// `_last_cache_params`, `_last_cache_write`, `_last_cache_use`, Python's
/// `_checkpoint_command`). The request runs inside the
/// [`CACHE_REQUEST`](crate::cold_cache::CACHE_REQUEST) scope, so the
/// `model_attempt` events of [`CodeModelRetry`](crate::model_retry::CodeModelRetry)
/// carry the cache activity and stamp each attempt's start on it; the
/// checkpoint records the last attempt's.
#[derive(Debug, Clone)]
pub struct ModelStateRecorder {
    model: crate::cold_cache::EffectiveModel,
    endpoint: String,
    cache_params: Option<Map<String, Value>>,
}

impl ModelStateRecorder {
    /// The recorder of a main model's effective settings.
    pub fn new(model: crate::cold_cache::EffectiveModel) -> Self {
        let endpoint = model.endpoint_identity();
        let cache_params = model.cache_params();
        Self { model, endpoint, cache_params }
    }

    /// Python's `_checkpoint_command` (with `_cache_activity_update`).
    fn checkpoint_update(
        &self,
        requested_at: &str,
        response: &langchain::agents::middleware::ModelResponse,
    ) -> langchain::agents::AgentUpdate {
        use crate::cold_cache::{CacheActivity, cache_identity_params};
        let mut update = langchain::agents::AgentUpdate::default();
        let data = &mut update.replace_data;
        let spec = &self.model.spec;
        if spec.is_empty() {
            tracing::debug!("Not recording prompt-cache state: no model spec could be derived");
        } else {
            data.insert("_last_model_request_at".into(), Value::from(requested_at));
            data.insert("_last_cache_model_spec".into(), Value::from(spec.as_str()));
            data.insert("_last_cache_endpoint".into(), Value::from(self.endpoint.as_str()));
            data.insert("_model_spec".into(), Value::from(spec.as_str()));
        }
        let overrides = (!self.model.overrides.is_empty()).then(|| self.model.overrides.clone());
        data.insert("_model_params".into(), overrides.clone().map_or(Value::Null, Value::Object));
        let cache_params = self.cache_params.clone().or_else(|| {
            let projected = cache_identity_params(overrides.as_ref(), Some(spec));
            (!projected.is_empty()).then_some(projected)
        });
        data.insert("_last_cache_params".into(), cache_params.map_or(Value::Null, Value::Object));
        if !spec.is_empty() {
            let activity = CacheActivity {
                requested_at: requested_at.to_owned(),
                model_spec: spec.clone(),
                endpoint: self.endpoint.clone(),
                params: self.cache_params.clone(),
            };
            for message in &response.result {
                let langchain_core::messages::Message::Ai(reply) = message else { continue };
                let Some(usage) = reply.usage.as_ref().and_then(|u| serde_json::to_value(u).ok())
                else {
                    continue;
                };
                let (reads, writes) = crate::cost_tracking::cache_token_counts(Some(&usage));
                let wrote = writes != (0, 0, 0);
                if wrote {
                    data.insert("_last_cache_write".into(), activity.to_value());
                }
                if reads > 0 || wrote {
                    data.insert("_last_cache_use".into(), activity.to_value());
                }
            }
        }
        update
    }
}

/// Python's `cache_token_counts` over a response: any reads, any writes.
pub(crate) fn response_cache_use(
    response: &langchain::agents::middleware::ModelResponse,
) -> (bool, bool) {
    let mut read = false;
    let mut write = false;
    for message in &response.result {
        let langchain_core::messages::Message::Ai(reply) = message else { continue };
        let usage = reply.usage.as_ref().and_then(|u| serde_json::to_value(u).ok());
        let (reads, writes) = crate::cost_tracking::cache_token_counts(usage.as_ref());
        read |= reads > 0;
        write |= writes != (0, 0, 0);
    }
    (read, write)
}

#[async_trait]
impl Middleware for ModelStateRecorder {
    fn name(&self) -> String {
        "ModelStateRecorder".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE
    }

    async fn wrap_model_call_extended(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> langchain::Result<langchain::agents::middleware::ExtendedModelResponse> {
        use crate::cold_cache::{CACHE_REQUEST, CacheActivity, iso_utc};
        let activity = std::sync::Arc::new(std::sync::Mutex::new(CacheActivity {
            requested_at: iso_utc(chrono::Utc::now()),
            model_spec: self.model.spec.clone(),
            endpoint: self.endpoint.clone(),
            params: self.cache_params.clone(),
        }));
        let response =
            CACHE_REQUEST.scope(Some(std::sync::Arc::clone(&activity)), next.call(request)).await?;
        // Python reads `activity["requested_at"]` after the handler: the
        // retry middleware stamped the last attempt's start on it.
        let requested_at =
            activity.lock().unwrap_or_else(std::sync::PoisonError::into_inner).requested_at.clone();
        let update = self.checkpoint_update(&requested_at, &response);
        Ok(langchain::agents::middleware::ExtendedModelResponse::new(response, update))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn identity_section_is_replaced_up_to_the_next_heading() {
        let prompt = "intro\n### Model Identity\n\nold\n\n### Next\nrest";
        assert_eq!(
            patch_model_identity(prompt, "NEW\n\n").unwrap(),
            "intro\nNEW\n\n### Next\nrest"
        );
        assert_eq!(patch_model_identity("x", "NEW").as_deref(), None);
    }
}
