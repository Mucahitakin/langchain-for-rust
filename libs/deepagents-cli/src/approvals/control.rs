//! The live approval mode of an interactive session: Python's
//! `_write_live_approval_mode` and the `/auto model` switch, against the
//! Store the agent reads the mode from.

use std::sync::{Arc, Mutex, PoisonError};

use langgraph::{InMemoryStore, Store};

use super::mode::{ApprovalMode, CliContext, write_approval_mode};
use crate::config::Config;
use crate::env::Env;
use crate::tui::app::ClassifierChange;
use crate::tui::runtime::ApprovalControl;

/// The live approval mode and classifier of a session. Give
/// [`store`](Self::store) to the agent
/// ([`CliAgentOptions::store`](crate::agent::CliAgentOptions::store)) and run
/// each turn with [`context`](Self::context).
pub struct LiveApproval {
    store: Arc<dyn Store>,
    env: Env,
    config: Config,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    modes: std::collections::BTreeMap<String, ApprovalMode>,
    classifier: Option<String>,
}

impl LiveApproval {
    /// A session with an in-memory Store, as Python's local server Store.
    pub fn new(env: Env, config: Config) -> Self {
        Self::with_store(Arc::new(InMemoryStore::new()), env, config)
    }

    /// A session over `store`.
    pub fn with_store(store: Arc<dyn Store>, env: Env, config: Config) -> Self {
        Self { store, env, config, state: Mutex::new(State::default()) }
    }

    /// The Store holding the live mode.
    pub fn store(&self) -> Arc<dyn Store> {
        Arc::clone(&self.store)
    }

    /// The run context of a turn on `thread_id`, Python's
    /// `CLIContext(approval_mode=..., approval_mode_key=..., thread_id=...)`
    /// with the classifier chosen by `/auto model`.
    pub fn context(&self, thread_id: &str) -> CliContext {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let mode = state.modes.get(thread_id).copied().unwrap_or(ApprovalMode::Manual);
        let mut context = CliContext::for_thread(thread_id, mode);
        context.classifier_model.clone_from(&state.classifier);
        context
    }

    /// The classifier chosen by `/auto model`, `None` for the default.
    pub fn classifier(&self) -> Option<String> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).classifier.clone()
    }
}

impl ApprovalControl for LiveApproval {
    fn set_mode(&self, thread_id: &str, mode: ApprovalMode) -> Result<(), String> {
        futures::executor::block_on(write_approval_mode(&*self.store, thread_id, mode))
            .map_err(|e| e.to_string())?;
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .modes
            .insert(thread_id.to_owned(), mode);
        Ok(())
    }

    fn set_classifier(&self, spec: Option<&str>) -> Result<ClassifierChange, String> {
        let spec = spec.map(str::trim).filter(|s| !s.is_empty());
        crate::auto_mode::require_classifier_model_allowed(spec, &self.config)?;
        if let Some(spec) = spec
            && let Some(problem) =
                crate::auto_mode::auto_classifier_spec_problem(spec, &self.env, &self.config)
        {
            return Err(problem);
        }
        let no_structured_output = spec.is_some_and(|spec| {
            crate::model::resolve_model(spec, &self.env, &self.config).ok().is_some_and(|choice| {
                choice.profile_overrides.get("structured_output")
                    == Some(&serde_json::Value::Bool(false))
            })
        });
        self.state.lock().unwrap_or_else(PoisonError::into_inner).classifier =
            spec.map(str::to_owned);
        Ok(ClassifierChange { display: spec.map(str::to_owned), no_structured_output })
    }
}
