//! The agent's skills middleware, Python's `PluginSkillsMiddleware`: the
//! SDK's `SkillsMiddleware` with plugin skills (walked recursively and
//! namespaced as `plugin_id:sub:name`), a reload per process, and pinned
//! (`--skill` / `/skill:`) skills read only inside trusted roots, asking the
//! user to trust another directory.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};

use async_trait::async_trait;
use deepagents::Backend;
use deepagents::middleware::{PINNED_SKILLS_KEY, SKILLS_LOAD_ERRORS_KEY, SkillSource, Skills};
use langchain::agents::middleware::{
    ExtendedModelResponse, Hook, Hooks, Middleware, ModelRequest, NextModel, NextTool, ToolRequest,
};
use langchain::agents::{AgentState, AgentUpdate, StateSchema, ToolOutput};
use langchain::{Error, Message, Result};
use langgraph::Context;
use serde_json::{Map, Value, json};

use super::invocation::{pinned_skill_body, skills_load_errors_event};
use super::load::{ContentError, ExtendedSkill, list_source, load_namespaced_skills, merge_skill};
use super::util::{path_str, resolve};

const SKILLS_KEY: &str = "skills_metadata";
const LOADED_BY_KEY: &str = "skills_loaded_by";
const HIDDEN_SOURCES: [&str; 6] = [
    "goal_control",
    "goal_state",
    "goal_state_superseded",
    "rubric_grader",
    "local_context",
    "summarization",
];

/// Python's `_PROCESS_ID`: a thread whose skills another process loaded
/// rescans them.
static PROCESS_ID: LazyLock<String> = LazyLock::new(|| uuid::Uuid::now_v7().simple().to_string());

/// A skill directory of the agent, Python's `CodeSkillSource`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeSkillSource {
    /// The directory on this machine.
    pub path: PathBuf,
    /// Its label in the prompt.
    pub label: String,
    /// The plugin id of a plugin's skills: walked recursively, names
    /// prefixed.
    pub namespace: Option<String>,
}

/// Host path to the path the agent's file tools take (`None` when it has
/// none): `crate::paths::host_tool_path(path, cwd)` for the local backend.
pub type ToTool = Arc<dyn Fn(&Path) -> Option<String> + Send + Sync>;
/// The extra roots of [`super::invocation::extra_skill_roots`], computed per
/// pin (the trust store changes).
pub type ExtraRoots = Arc<dyn Fn() -> Vec<PathBuf> + Send + Sync>;
/// Saves trust for a directory, Python's `trust_skill_dir`.
pub type TrustDir = Arc<dyn Fn(&str) -> bool + Send + Sync>;

/// Python's `PluginSkillsMiddleware`.
pub struct PluginSkills {
    inner: Skills,
    sources: Vec<CodeSkillSource>,
    allowed_roots: Vec<PathBuf>,
    to_tool: ToTool,
    extra_roots: ExtraRoots,
    trust: TrustDir,
    cwd: PathBuf,
    config_display: String,
    /// Tool path of each loaded `SKILL.md` to its path on this machine.
    host_paths: Mutex<HashMap<String, PathBuf>>,
}

impl PluginSkills {
    /// The middleware over `backend` (the agent's local file backend,
    /// which the SDK part uses to read skills the model asks for).
    ///
    /// # Errors
    ///
    /// When the SDK middleware cannot be built.
    pub fn new(
        backend: Arc<dyn Backend>,
        sources: Vec<CodeSkillSource>,
        to_tool: ToTool,
        extra_roots: ExtraRoots,
        trust: TrustDir,
        cwd: PathBuf,
        config_display: String,
    ) -> Result<Self> {
        let sdk: Vec<SkillSource> = sources
            .iter()
            .filter_map(|s| Some(SkillSource::labeled(to_tool(&s.path)?, s.label.clone())))
            .collect();
        let inner = Skills::new(backend, sdk)?;
        let allowed_roots = sources.iter().map(|s| resolve(&s.path, &cwd)).collect();
        Ok(Self {
            inner,
            sources,
            allowed_roots,
            to_tool,
            extra_roots,
            trust,
            cwd,
            config_display,
            host_paths: Mutex::new(HashMap::new()),
        })
    }

    /// The SDK middleware inside, to adjust its prompt or tools.
    pub fn map_inner(mut self, f: impl FnOnce(Skills) -> Result<Skills>) -> Result<Self> {
        self.inner = f(self.inner)?;
        Ok(self)
    }

    fn load_source(&self, source: &CodeSkillSource) -> (Vec<ExtendedSkill>, Vec<String>) {
        let shown = (self.to_tool)(&source.path).unwrap_or_else(|| path_str(&source.path));
        match &source.namespace {
            None => {
                let (skills, error) = list_source(&shown, &resolve(&source.path, &self.cwd));
                (skills, error.into_iter().collect())
            }
            Some(namespace) => {
                let mut errors = Vec::new();
                let root = path_str(&resolve(&source.path, &self.cwd));
                let skills = load_namespaced_skills(&root, namespace, &self.cwd, &mut errors);
                (skills, errors)
            }
        }
    }

    fn load(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        let mut all: Vec<ExtendedSkill> = Vec::new();
        let mut errors = Vec::new();
        let mut unreadable = Vec::new();
        let mut hosts = HashMap::new();
        for source in &self.sources {
            let (found, source_errors) = self.load_source(source);
            if !source_errors.is_empty() && source.path.exists() {
                unreadable.extend(source_errors.iter().cloned());
            }
            errors.extend(source_errors);
            for mut skill in found {
                let host = PathBuf::from(&skill.path);
                if let Some(tool) = (self.to_tool)(&host) {
                    skill.path = tool;
                }
                hosts.insert(skill.path.clone(), host);
                merge_skill(&mut all, skill);
            }
        }
        if let Ok(mut map) = self.host_paths.lock() {
            map.extend(hosts);
        }
        let skills: Vec<Value> =
            all.iter().map(|s| serde_json::to_value(s.to_sdk()).unwrap_or(Value::Null)).collect();
        let mut update = AgentUpdate::default()
            .set(SKILLS_KEY, &skills)?
            .set(SKILLS_LOAD_ERRORS_KEY, &errors)?
            .set(LOADED_BY_KEY, PROCESS_ID.as_str())?;
        if let Some(pins) = pending_pin_update(state) {
            update = update.overwrite(PINNED_SKILLS_KEY, pins)?;
        }
        if !errors.is_empty() {
            tracing::warn!("Skills load errors: {errors:?}");
        }
        if !unreadable.is_empty() && context.emit(skills_load_errors_event(&unreadable)).is_err() {
            tracing::debug!("Could not stream skill load errors");
        }
        Ok(update.into())
    }

    fn host_path(&self, skill_path: &str) -> PathBuf {
        self.host_paths
            .lock()
            .ok()
            .and_then(|m| m.get(skill_path).cloned())
            .unwrap_or_else(|| PathBuf::from(skill_path))
    }

    /// Python's `_read_skill`.
    fn read_skill(
        &self,
        name: &str,
        host: &Path,
        roots: &[PathBuf],
        context: &Context,
    ) -> Result<String> {
        if roots.is_empty() {
            return Err(Error::Value(format!(
                "Skill '{name}' cannot run: no trusted skill directories exist."
            )));
        }
        let host_text = path_str(host);
        let read = |roots: &[PathBuf]| {
            super::load::load_skill_content(&host_text, roots, &self.cwd, &self.config_display)
        };
        let content = match read(roots) {
            Ok(content) => content,
            Err(ContentError::Outside(denied)) => {
                let resolved = resolve(host, &self.cwd);
                let directory = resolved.parent().map(path_str).unwrap_or_default();
                let answer: Value = context.interrupt(json!({
                    "type": super::trust::SKILL_TRUST_INTERRUPT_TYPE,
                    "skill": name,
                    "directory": directory,
                }))?;
                if answer.get("approved") != Some(&Value::Bool(true)) {
                    return Err(Error::Value(denied));
                }
                if !(self.trust)(&directory) {
                    return Err(Error::Value(format!(
                        "Could not save trust for {directory}, so skill '{name}' cannot run. \
                         Check that the state directory is writable, or add the directory to \
                         [skills].extra_allowed_dirs."
                    )));
                }
                let mut widened = roots.to_vec();
                widened.push(PathBuf::from(&directory));
                read(&widened).map_err(|_| {
                    Error::Value(format!(
                        "Skill '{name}' changed location after you approved it, so it was not \
                         read."
                    ))
                })?
            }
        };
        content.ok_or_else(|| {
            Error::Value(format!(
                "Could not read instructions for skill '{name}'. Check that its SKILL.md exists, \
                 is UTF-8, and is not too large."
            ))
        })
    }
}

fn skill_invocation(state: &AgentState) -> Option<Map<String, Value>> {
    for message in state.messages.iter().rev() {
        let Message::Human { additional_kwargs, .. } = message else { continue };
        let source = additional_kwargs.get("lc_source").and_then(Value::as_str);
        if source == Some("goal_control") {
            return None;
        }
        let hidden = source.is_some_and(|s| HIDDEN_SOURCES.contains(&s))
            || message.text().starts_with("[SYSTEM]");
        if !hidden {
            return additional_kwargs.get("__skill").and_then(Value::as_object).cloned();
        }
    }
    None
}

fn invoked_name(state: &AgentState) -> Option<String> {
    skill_invocation(state)?.get("name")?.as_str().map(str::to_owned)
}

fn pinned_names(state: &AgentState) -> Vec<String> {
    match state.data.get(PINNED_SKILLS_KEY) {
        Some(Value::Array(names)) => {
            names.iter().filter_map(|n| n.as_str().map(str::to_owned)).collect()
        }
        _ => Vec::new(),
    }
}

/// Python's `_pending_pin_update`: only this turn's `/skill:` selection.
fn pending_pin_update(state: &AgentState) -> Option<Vec<String>> {
    let names = pinned_names(state);
    let selected: Vec<String> =
        invoked_name(state).filter(|name| names.contains(name)).into_iter().collect();
    (selected != names).then_some(selected)
}

fn loaded_names(state: &AgentState) -> Option<Vec<String>> {
    match state.data.get(SKILLS_KEY) {
        Some(Value::Array(items)) => Some(
            items
                .iter()
                .filter_map(|s| s.get("name").and_then(Value::as_str).map(str::to_owned))
                .collect(),
        ),
        _ => None,
    }
}

/// Python's `_needs_load`.
fn needs_load(state: &AgentState) -> bool {
    let Some(loaded) = loaded_names(state) else { return true };
    if state.data.get(LOADED_BY_KEY).and_then(Value::as_str) != Some(PROCESS_ID.as_str()) {
        return true;
    }
    match invoked_name(state) {
        Some(name) if pinned_names(state).contains(&name) => !loaded.contains(&name),
        _ => false,
    }
}

#[async_trait]
impl Middleware for PluginSkills {
    fn name(&self) -> String {
        "PluginSkillsMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        self.inner.hooks()
    }

    fn state_schema(&self) -> Result<Option<StateSchema>> {
        let Some(inner) = self.inner.state_schema()? else { return Ok(None) };
        let mut properties = Map::new();
        for field in inner.fields() {
            properties.insert(field.to_owned(), inner.field(field).cloned().unwrap_or(Value::Null));
        }
        properties.insert(LOADED_BY_KEY.into(), json!({"type": "string"}));
        let mut schema =
            StateSchema::from_json_schema(json!({"type": "object", "properties": properties}))?;
        for field in inner.fields() {
            let omit = inner.omitted(field);
            schema = match (omit.input, omit.output) {
                (true, true) => schema.private(field),
                (true, false) => schema.omit_from_input(field),
                (false, true) => schema.omit_from_output(field),
                (false, false) => schema,
            };
        }
        Ok(Some(schema.omit_from_output(LOADED_BY_KEY)))
    }

    async fn before_agent(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        if needs_load(state) {
            return self.load(state, context);
        }
        match pending_pin_update(state) {
            None => Ok(Hook::default()),
            Some(pins) => {
                let loaded = state.data.get(SKILLS_KEY).cloned().unwrap_or(json!([]));
                let update = AgentUpdate::default()
                    .set(SKILLS_KEY, loaded)?
                    .overwrite(PINNED_SKILLS_KEY, pins)?;
                Ok(update.into())
            }
        }
    }

    async fn before_model(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        let names = pinned_names(state);
        if names.is_empty() {
            return Ok(Hook::default());
        }
        let skills: Vec<deepagents::middleware::Skill> = state
            .data
            .get(SKILLS_KEY)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let mut roots = self.allowed_roots.clone();
        roots.extend((self.extra_roots)());
        let mut seen: Vec<String> = Vec::new();
        let mut messages = Vec::new();
        for name in names {
            if seen.contains(&name) {
                continue;
            }
            seen.push(name.clone());
            let Some(skill) = skills.iter().find(|s| s.name == name) else {
                return Err(Error::Value(format!(
                    "Skill '{name}' was not found. Check the name, or run /reload if you just \
                     added it."
                )));
            };
            let content = self.read_skill(&name, &self.host_path(&skill.path), &roots, context)?;
            let body = pinned_skill_body(&name, Some(&content)).map_err(Error::Value)?;
            messages.push(pinned_skill_message(skill, &body));
        }
        let mut update =
            AgentUpdate::default().overwrite(PINNED_SKILLS_KEY, Vec::<String>::new())?;
        update.messages = messages;
        Ok(update.into())
    }

    async fn wrap_model_call_extended(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<ExtendedModelResponse> {
        self.inner.wrap_model_call_extended(request, next).await
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        self.inner.wrap_tool_call(request, next).await
    }
}

fn html_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#x27;")
}

/// The SDK's `_pinned_skill_message`.
pub fn pinned_skill_message(skill: &deepagents::middleware::Skill, body: &str) -> Message {
    let mut message = Message::human(format!(
        "<skill name=\"{}\" path=\"{}\">\n{body}\n</skill>",
        html_escape(&skill.name),
        html_escape(&skill.path)
    ));
    if let Message::Human { additional_kwargs, .. } = &mut message {
        additional_kwargs.insert(
            "skill".into(),
            json!({"name": skill.name, "path": skill.path, "description": skill.description}),
        );
        additional_kwargs.insert("lc_source".into(), "pinned_skill".into());
    }
    message
}
