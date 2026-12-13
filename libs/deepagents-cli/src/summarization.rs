//! `--summarization-model`, Python's `_resolve_summarization_model` of
//! `main.py` and the dedicated summary model of
//! `_create_cli_compaction_middleware` (`offload_middleware.py`), whose
//! `_LazySummaryModel` builds the model at the first summary and falls back
//! to the main agent model when it cannot be built or fails.
//!
//! The command line resolves the spec once with
//! [`resolve_summarization_model`]; `create_cli_agent` gives the builder
//! [`summarization_middleware`] through `DeepAgentBuilder::backend_middleware`
//! when the spec is a non-blank string. Its name is
//! `SummarizationMiddleware`, so it replaces the SDK's automatic
//! summarization in place, as Python's `CLICompactionMiddleware` (named after
//! its summarizer) does.

use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use deepagents::Backend;
use deepagents::middleware::Summarization;
use langchain::language_models::{ChatModel, ChatRequest, ModelProfile};
use langchain::messages::AiMessage;

use crate::config::Config;
use crate::configuration::{PyValue, Resolver, get_option};
use crate::env::Env;
use crate::model::{ModelFactory, resolve_model};

/// Python's `_resolve_summarization_model`: the `--summarization-model`
/// value when given (a blank one means "use the main model" and overrides
/// the configured default), otherwise `[models].summarization_default`, or
/// `None` for the main model.
pub fn resolve_summarization_model(flag: Option<&str>, resolver: &Resolver<'_>) -> Option<String> {
    if let Some(spec) = flag {
        return Some(spec.to_owned());
    }
    let option = get_option("models.summarization_default")?;
    match resolver.get(option).value {
        // Python's `_toml_model_spec`: only a string is a spec.
        PyValue::Str(spec) => Some(spec),
        _ => None,
    }
}

/// The spec a summary model is built from, `None` when summaries use the
/// main model (Python's `not summary_model_spec`).
pub fn effective_summary_spec(spec: Option<&str>) -> Option<&str> {
    spec.filter(|s| !s.is_empty())
}

/// Builds a model from a spec as `create_model` does.
type Build = Arc<dyn Fn() -> Result<Arc<dyn ChatModel>, String> + Send + Sync>;

/// The dedicated summary model, Python's `_LazySummaryModel`: built at the
/// first summary; when it cannot be built, or a summary with it fails, the
/// summary is written by the main model, a warning is logged once, and the
/// next summary tries it again.
pub struct LazySummaryModel {
    spec: String,
    main: Arc<dyn ChatModel>,
    build: Build,
    configured: Mutex<Option<Arc<dyn ChatModel>>>,
    warned: Mutex<bool>,
}

impl LazySummaryModel {
    /// A summary model for `spec`, built with the CLI's model resolution
    /// (`resolve_model` and the factory), with `main` as the fallback.
    pub fn new(
        spec: impl Into<String>,
        main: Arc<dyn ChatModel>,
        env: Env,
        config: Config,
        factory: ModelFactory,
    ) -> Self {
        let spec = spec.into();
        let build_spec = spec.clone();
        let build: Build = Arc::new(move || {
            let choice = resolve_model(&build_spec, &env, &config)?;
            factory(&choice)
        });
        Self::with_builder(spec, main, build)
    }

    /// A summary model built by `build`.
    pub fn with_builder(spec: impl Into<String>, main: Arc<dyn ChatModel>, build: Build) -> Self {
        Self {
            spec: spec.into(),
            main,
            build,
            configured: Mutex::new(None),
            warned: Mutex::new(false),
        }
    }

    /// Whether this is the first warning.
    fn first_warning(&self) -> bool {
        let mut warned = self.warned.lock().unwrap_or_else(PoisonError::into_inner);
        !std::mem::replace(&mut *warned, true)
    }

    /// Python's `_configure`: the dedicated model, or `None` for the main.
    fn configure(&self) -> Option<Arc<dyn ChatModel>> {
        let mut configured = self.configured.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(model) = &*configured {
            return Some(Arc::clone(model));
        }
        match (self.build)() {
            Ok(model) => {
                *configured = Some(Arc::clone(&model));
                Some(model)
            }
            Err(error) => {
                drop(configured);
                if self.first_warning() {
                    tracing::warn!(
                        "Could not build the summarization model {}; compaction summaries use the main \
                         agent model instead. Run `/offload model clear` to stop trying it.\n{error}",
                        crate::paths::py_repr(&self.spec)
                    );
                }
                None
            }
        }
    }

    /// Python's `_degrade_to_main_model`.
    fn degrade(&self, error: &langchain::Error) {
        *self.configured.lock().unwrap_or_else(PoisonError::into_inner) = None;
        if self.first_warning() {
            tracing::warn!(
                "The summarization model {} failed to generate a summary; compaction summaries use the \
                 main agent model instead. Run `/offload model clear` to stop trying it.\n{error}",
                crate::paths::py_repr(&self.spec)
            );
        }
    }
}

#[async_trait]
impl ChatModel for LazySummaryModel {
    fn provider(&self) -> &str {
        self.main.provider()
    }

    fn model_name(&self) -> &str {
        self.main.model_name()
    }

    /// The main model's: the window that matters is the main agent's.
    fn profile(&self) -> Option<ModelProfile> {
        self.main.profile()
    }

    /// The dedicated model's, or the main one's.
    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        self.configure().unwrap_or_else(|| Arc::clone(&self.main)).llm_string(call, settings)
    }

    async fn generate(&self, request: &ChatRequest) -> langchain::Result<AiMessage> {
        let Some(model) = self.configure() else {
            return self.main.generate(request).await;
        };
        match model.generate(request).await {
            Ok(reply) => Ok(reply),
            Err(error) => {
                self.degrade(&error);
                self.main.generate(request).await
            }
        }
    }
}

/// Python's `INHERIT_SUMMARIZATION_MODEL`: the session's summaries use the
/// main agent model (`/offload model clear`).
pub const INHERIT_SUMMARIZATION_MODEL: &str = "__dcode_inherit_summarization__";

/// The session's `/offload model` choice, Python's
/// `_summarization_model_override`: `None` keeps the launch setting,
/// [`INHERIT_SUMMARIZATION_MODEL`] uses the main model, otherwise a spec.
pub type SummaryOverride = Arc<Mutex<Option<String>>>;

/// The summary model of a session with `/offload model`, Python's
/// `_summarization_for_runtime` with the run's `summarization_model`: the
/// override's model (built lazily, with the main model as the fallback, as
/// [`LazySummaryModel`]), the main model for
/// [`INHERIT_SUMMARIZATION_MODEL`], else the launch summary model.
pub struct RoutedSummaryModel {
    main: Arc<dyn ChatModel>,
    launch: Option<Arc<dyn ChatModel>>,
    choice: SummaryOverride,
    env: Env,
    config: Config,
    factory: Option<ModelFactory>,
    built: Mutex<Option<(String, Arc<dyn ChatModel>)>>,
}

impl RoutedSummaryModel {
    /// Summaries by `launch` (or `main`) until `choice` is set.
    pub fn new(
        main: Arc<dyn ChatModel>,
        launch: Option<Arc<dyn ChatModel>>,
        choice: SummaryOverride,
        env: Env,
        config: Config,
        factory: Option<ModelFactory>,
    ) -> Self {
        Self { main, launch, choice, env, config, factory, built: Mutex::new(None) }
    }

    /// The model summaries use now.
    fn current(&self) -> Arc<dyn ChatModel> {
        let choice = self.choice.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let Some(spec) = choice else {
            return self.launch.clone().unwrap_or_else(|| Arc::clone(&self.main));
        };
        if spec == INHERIT_SUMMARIZATION_MODEL || spec.is_empty() {
            return Arc::clone(&self.main);
        }
        let mut built = self.built.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((cached, model)) = &*built
            && *cached == spec
        {
            return Arc::clone(model);
        }
        let model: Arc<dyn ChatModel> = match &self.factory {
            Some(factory) => Arc::new(LazySummaryModel::new(
                spec.clone(),
                Arc::clone(&self.main),
                self.env.clone(),
                self.config.clone(),
                Arc::clone(factory),
            )),
            None => {
                let missing: Build = Arc::new(|| Err("no model factory".to_owned()));
                Arc::new(LazySummaryModel::with_builder(
                    spec.clone(),
                    Arc::clone(&self.main),
                    missing,
                ))
            }
        };
        *built = Some((spec, Arc::clone(&model)));
        model
    }
}

#[async_trait]
impl ChatModel for RoutedSummaryModel {
    fn provider(&self) -> &str {
        self.main.provider()
    }

    fn model_name(&self) -> &str {
        self.main.model_name()
    }

    /// The main model's: the window that matters is the main agent's.
    fn profile(&self) -> Option<ModelProfile> {
        self.main.profile()
    }

    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        self.current().llm_string(call, settings)
    }

    async fn generate(&self, request: &ChatRequest) -> langchain::Result<AiMessage> {
        self.current().generate(request).await
    }
}

/// Python's compaction middleware with `summarization_model_spec`: the
/// SDK's summarization settings for `model` over `backend`, with summaries
/// written by `summary` when given. Thresholds and token counting follow
/// the main model, as in Python.
pub fn summarization_middleware(
    model: Arc<dyn ChatModel>,
    backend: Arc<dyn Backend>,
    summary: Option<Arc<dyn ChatModel>>,
) -> Summarization {
    // Python's `lc_source: summarization` metadata: the summary request is
    // streamed as summarization usage.
    use crate::cost_tracking::SummarizationModel;
    use crate::model_retry::RetryingModel;
    // Python's `_install_summary_model_retries`: the summary call runs under
    // dcode's retry policy instead of LangChain's `with_retry`.
    match summary {
        Some(summary) => {
            let summary = SummarizationModel::wrap(summary);
            Summarization::new(model, backend, None)
                .with_summarizer(Arc::clone(&summary))
                .with_summary_model(Arc::new(RetryingModel(summary)))
        }
        None => {
            let model = SummarizationModel::wrap(model);
            Summarization::new(Arc::clone(&model), backend, None)
                .with_summary_model(Arc::new(RetryingModel(model)))
        }
    }
}
