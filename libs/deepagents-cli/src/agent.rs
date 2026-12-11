//! Building the agent, Python's `create_cli_agent`, and the agent commands
//! `agents list` and `agents reset`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use deepagents::backends::{CompositeBackend, FilesystemBackend, LocalShellBackend};
use deepagents::middleware::Memory;
use deepagents::{Backend, create_deep_agent};
use langchain::agents::middleware::{Hooks, Middleware, NextTool, ToolRequest};
use langchain::agents::{Agent, ToolOutput};
use langchain::language_models::ChatModel;
use langgraph::CheckpointSaver;
use serde_json::json;

use crate::config::Config;
use crate::env::Env;
use crate::glyphs::Glyphs;
use crate::paths::{
    DEFAULT_AGENT_NAME, Paths, drive_route, find_project_agent_md, find_project_root,
    host_tool_path,
};
use crate::prompt::{
    DEFAULT_AGENT_PROMPT, MEMORY_HEADLESS_SYSTEM_PROMPT, MEMORY_READONLY_SYSTEM_PROMPT,
    PromptOptions, get_system_prompt,
};
use crate::shell::{ShellAllowList, is_shell_command_allowed};

/// Python's `FORKED_SUBAGENTS` variable.
const FORKED_SUBAGENTS_ENV: &str = "DEEPAGENTS_CODE_FORKED_SUBAGENTS";

/// Python's `DEFAULT_GENERAL_PURPOSE_DESCRIPTION`.
const GENERAL_PURPOSE_DESCRIPTION: &str = "General-purpose agent for researching complex \
    questions, searching for files and content, and executing multi-step tasks. When you are \
    searching for a keyword or file and are not confident that you will find the right match in \
    the first few tries use this agent to perform the search for you. This agent has access to \
    all tools as the main agent.";

/// Python's `DEFAULT_SUBAGENT_PROMPT`.
const GENERAL_PURPOSE_PROMPT: &str = "In order to complete the objective that the user asks of \
    you, you have access to a number of standard tools.

The calling agent only sees your final assistant message, not your intermediate work, tool \
    results, or status tracking. Ensure your final
response contains the complete answer.";

/// Settings of [`create_cli_agent`], the arguments of Python's
/// `create_cli_agent` the port supports.
#[derive(Clone)]
pub struct CliAgentOptions {
    /// The model.
    pub model: Arc<dyn ChatModel>,
    /// The model name and provider, for the prompt's model identity.
    pub model_name: Option<String>,
    /// The provider of the model.
    pub provider: Option<String>,
    /// The agent, Python's `assistant_id`.
    pub assistant_id: String,
    /// The profile.
    pub paths: Paths,
    /// The working directory.
    pub cwd: PathBuf,
    /// Whether a person approves tool calls (the TUI or ACP).
    pub interactive: bool,
    /// No approvals at all, Python's `auto_approve`.
    pub auto_approve: bool,
    /// The `ask_user` tool, Python's `enable_ask_user` (off in headless
    /// runs, which have nobody to answer).
    pub enable_ask_user: bool,
    /// Python's `memory_auto_save` (`memory.auto_save`): `false` keeps
    /// loading memory but tells the agent not to save to it.
    pub memory_auto_save: bool,
    /// Whether `auto` may bypass approvals, Python's `auto_mode_enabled`;
    /// off under a sandbox.
    pub auto_mode_enabled: bool,
    /// The Auto classifier model, Python's `auto_classifier_model`: a
    /// `provider:model` spec, the
    /// [inherit sentinel](crate::configuration::INHERIT_CLASSIFIER_MODEL),
    /// or `None` to review with the main model.
    pub auto_classifier_model: Option<String>,
    /// Seconds one Auto review may take, Python's
    /// `resolve_auto_classifier_timeout()`.
    pub auto_classifier_timeout: f64,
    /// The Store of the live approval mode, Python's `store`; see
    /// [`LiveApproval`](crate::approvals::control::LiveApproval).
    pub store: Option<Arc<dyn langgraph::Store>>,
    /// Whether the agent gets a shell, Python's `enable_shell`.
    pub enable_shell: bool,
    /// Checked by middleware instead of approvals in headless mode, Python's
    /// `interrupt_shell_only` with `shell_allow_list`.
    pub shell_allow_list: Option<ShellAllowList>,
    /// Saves the threads.
    pub checkpointer: Option<Arc<dyn CheckpointSaver>>,
    /// The command name for the prompt.
    pub cli_name: String,
    /// Environment of shell commands.
    pub shell_env: Vec<(String, String)>,
    /// A remote sandbox and its working directory, Python's `sandbox` and
    /// `sandbox_type`: file tools and `execute` run there.
    pub sandbox: Option<(Arc<dyn Backend>, String)>,
    /// The Tavily key, Python's `credentials.tavily_api_key`: adds
    /// `web_search`.
    pub tavily_api_key: Option<String>,
    /// `--rubric-model`, resolved; `None` grades with the main model.
    pub rubric_model: Option<Arc<dyn ChatModel>>,
    /// `--rubric-max-iterations`.
    pub rubric_max_iterations: Option<u32>,
    /// The environment snapshot (plugins, skill trust, extra roots).
    pub env: Env,
    /// The configuration (`config.toml`).
    pub config: Config,
    /// The JS interpreter (`js_eval`), Python's `enable_interpreter`.
    pub enable_interpreter: bool,
    /// Its settings, Python's `interpreter_config`.
    pub interpreter: crate::interpreter::InterpreterConfig,
    /// `--allow-fs-tools`: the filesystem tools allowed; `None` for all.
    pub fs_tools: Option<Vec<String>>,
    /// `--summarization-model` (or `[models].summarization_default`).
    pub summarization_model: Option<String>,
    /// Builds models from specs (summary and classifier models).
    pub model_factory: Option<crate::model::ModelFactory>,
    /// MCP tools, Python's `mcp_tools` (skill-only tools left out).
    pub mcp_tools: Vec<crate::mcp::McpAgentTool>,
    /// Skill-only MCP tools, Python's `skill_tools`: disclosed by the skills
    /// middleware once a skill naming them is read.
    pub skill_tools: Vec<crate::mcp::McpAgentTool>,
    /// `resolve_mcp_tool_timeout()`, for the MCP tool middleware.
    pub mcp_tool_timeout: f64,
    /// Provider-side tool search over the MCP tools.
    pub mcp_provider_tool_search: bool,
    /// The hooks runtime and session identity, Python's
    /// `ServerHooksMiddleware`.
    pub hooks:
        Option<(Arc<crate::hooks::engine::HooksRuntime>, crate::hooks::session::SharedIdentity)>,
    /// Python's `BtwOperation` of interactive sessions, last middleware.
    pub btw: Option<crate::btw::BtwOperation>,
    /// Receives the agent's `/offload` operation (Python's
    /// `attach_offload_operation`); `None` publishes none.
    pub offload: Option<crate::offload_operation::OffloadSlot>,
    /// The session's `/offload model` choice; `None` keeps the launch
    /// summary model for the agent's lifetime.
    pub summarization_override: Option<crate::summarization::SummaryOverride>,
    /// The main model's effective settings: with them the agent records
    /// its model state and prompt-cache activity after every model call
    /// (Python's `ConfigurableModelMiddleware(persist_model_state=True)`);
    /// `None` records nothing.
    pub model_state: Option<crate::cold_cache::EffectiveModel>,
    /// The model-node retry budget (`--max-retries` and `[retries]`),
    /// Python's `model_retries`.
    pub retry_budget: crate::model_retry::RetryBudget,
}

impl CliAgentOptions {
    /// Options with Python's defaults: interactive, approvals on, a shell,
    /// no sandbox, no checkpointer, empty environment and configuration.
    /// Prefer this over a struct literal, so new fields do not break callers.
    pub fn new(
        model: Arc<dyn ChatModel>,
        assistant_id: impl Into<String>,
        paths: Paths,
        cwd: PathBuf,
    ) -> Self {
        Self {
            model,
            model_name: None,
            provider: None,
            assistant_id: assistant_id.into(),
            paths,
            cwd,
            interactive: true,
            auto_approve: false,
            enable_ask_user: true,
            memory_auto_save: true,
            auto_mode_enabled: false,
            auto_classifier_model: None,
            auto_classifier_timeout: crate::configuration::AUTO_CLASSIFIER_TIMEOUT_SECONDS_DEFAULT,
            store: None,
            enable_shell: true,
            shell_allow_list: None,
            checkpointer: None,
            cli_name: "dcode".into(),
            shell_env: Vec::new(),
            sandbox: None,
            tavily_api_key: None,
            rubric_model: None,
            rubric_max_iterations: None,
            env: Env::default(),
            config: Config::default(),
            enable_interpreter: false,
            interpreter: crate::interpreter::InterpreterConfig::default(),
            fs_tools: None,
            summarization_model: None,
            model_factory: None,
            mcp_tools: Vec::new(),
            skill_tools: Vec::new(),
            mcp_tool_timeout: 0.0,
            mcp_provider_tool_search: false,
            hooks: None,
            btw: None,
            offload: None,
            summarization_override: None,
            model_state: None,
            retry_budget: crate::model_retry::RetryBudget::new(
                crate::model_retry::RetryConfig::default(),
                None,
                "",
            ),
        }
    }
}

/// Python's `narrow_allow_list`: the configured shell commands (the
/// option, `DEEPAGENTS_CODE_SHELL_ALLOW_LIST`, then `config.toml`), empty
/// for `all` or none.
fn narrow_shell_allow_list(options: &CliAgentOptions) -> Vec<String> {
    let configured = match &options.shell_allow_list {
        Some(list) => Some(list.clone()),
        None => match options.env.get("DEEPAGENTS_CODE_SHELL_ALLOW_LIST").filter(|v| !v.is_empty())
        {
            Some(value) => crate::shell::parse_shell_allow_list(Some(value)).ok().flatten(),
            None => options.config.shell_allow_list.as_ref().and_then(|items| {
                crate::shell::parse_shell_allow_list_items(
                    &items.iter().map(String::as_str).collect::<Vec<_>>(),
                )
                .ok()
                .flatten()
            }),
        },
    };
    match configured {
        Some(ShellAllowList::Commands(list)) => list,
        _ => Vec::new(),
    }
}

/// The settings of Python's `AutoModeHITLMiddleware(...)` in
/// `create_cli_agent`.
fn auto_mode_settings(
    options: &CliAgentOptions,
    worktree_root: PathBuf,
) -> crate::approvals::auto::middleware::AutoModeSettings {
    use crate::approvals::auto::middleware::{AutoModeSettings, known_credential_values};
    let mut settings = AutoModeSettings::new(worktree_root);
    settings.shell_allow_list = narrow_shell_allow_list(options);
    settings.classifier_timeout_seconds = options.auto_classifier_timeout;
    settings.classifier_model.clone_from(&options.auto_classifier_model);
    if let Some(factory) = &options.model_factory {
        let factory = Arc::clone(factory);
        let env = options.env.clone();
        let config = options.config.clone();
        settings.classifier_builder = Some(Arc::new(move |spec: &str| {
            let choice = crate::model::resolve_model(spec, &env, &config)?;
            factory(&choice)
        }));
    }
    settings.known_secrets = known_credential_values(&options.env, &options.paths);
    if options.enable_ask_user {
        let tool = crate::ask_user::AskUser::default().tool();
        settings.trusted_ask_user_tool =
            Some(langchain::agents::AgentTool::definition(tool.as_ref()).clone());
    }
    // The built-in `compact_conversation`, as installed below.
    let compaction = deepagents::middleware::create_summarization_tool_middleware(
        Arc::clone(&options.model),
        Arc::new(deepagents::backends::StateBackend),
        None,
    );
    if let Ok(tools) = langchain::agents::middleware::Middleware::tools(&compaction) {
        settings.trusted_compaction_tool = tools.first().map(|tool| tool.definition().clone());
    }
    for tool in &options.mcp_tools {
        if let Some(metadata) = langchain_core::tools::Tool::metadata(tool) {
            let name = langchain_core::tools::Tool::definition(tool).name.clone();
            settings.mcp_metadata.insert(name, metadata.clone());
        }
    }
    settings
}

/// The memory files, Python's `memory_sources`: the agent's `AGENTS.md`,
/// then the project's.
pub fn memory_sources(
    paths: &Paths,
    assistant_id: &str,
    project_root: Option<&Path>,
) -> Result<Vec<PathBuf>, String> {
    let mut sources = vec![paths.agent_md(assistant_id)?];
    if let Some(root) = project_root {
        sources.extend(find_project_agent_md(root));
    }
    Ok(sources)
}

/// Rejects shell commands outside the allow-list without pausing, Python's
/// `ShellAllowListMiddleware`.
pub struct ShellAllowListMiddleware {
    allow_list: Vec<String>,
}

impl ShellAllowListMiddleware {
    /// A middleware for a restrictive list.
    ///
    /// # Errors
    ///
    /// When the list is empty, as in Python.
    pub fn new(allow_list: Vec<String>) -> Result<Self, String> {
        if allow_list.is_empty() {
            return Err("allow_list must not be empty; disable shell access instead".into());
        }
        Ok(Self { allow_list })
    }
}

#[async_trait]
impl Middleware for ShellAllowListMiddleware {
    fn name(&self) -> String {
        "ShellAllowListMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_wrap_tool_call()
    }

    async fn wrap_tool_call(
        &self,
        request: ToolRequest,
        next: NextTool<'_>,
    ) -> langchain::Result<ToolOutput> {
        if request.call.name != "execute" {
            return next.run(request).await;
        }
        let command = request
            .call
            .args
            .get("command")
            .and_then(|c| c.as_str())
            .unwrap_or_default()
            .to_owned();
        let list = ShellAllowList::Commands(self.allow_list.clone());
        if is_shell_command_allowed(&command, Some(&list)) {
            return next.run(request).await;
        }
        Ok(ToolOutput::error(format!(
            "Shell command rejected: `{command}` is not in the allow-list. Allowed commands: {}. Please \
             use an allowed command or try another approach.",
            self.allow_list.join(", ")
        )))
    }
}

/// Builds the agent, Python's `create_cli_agent` for local mode.
///
/// # Errors
///
/// When a directory cannot be created or the agent cannot be built.
pub fn create_cli_agent(options: &CliAgentOptions) -> Result<Agent, String> {
    let paths = &options.paths;
    let agent_dir = paths.agent_dir(&options.assistant_id)?;
    std::fs::create_dir_all(&agent_dir).map_err(|e| e.to_string())?;
    let agent_md = agent_dir.join("AGENTS.md");
    if !agent_md.exists() {
        std::fs::write(&agent_md, "").map_err(|e| e.to_string())?;
    }
    let project_root = find_project_root(&options.cwd);
    // Where pricing finds `prices.json` and `[update].prices_auto_update`.
    crate::cost_tracking::configure(paths, &options.env, &options.cwd);
    let to_tool = |path: &Path| host_tool_path(path, &options.cwd);

    let backend: Arc<dyn Backend> = if let Some((sandbox, _)) = &options.sandbox {
        Arc::clone(sandbox)
    } else if options.enable_shell {
        let mut shell = LocalShellBackend::new(&options.cwd)
            .map_err(|e| e.to_string())?
            .with_virtual_mode(false)
            .inherit_env();
        for (name, value) in &options.shell_env {
            shell = shell.env(name.clone(), value.clone());
        }
        Arc::new(shell.env("GIT_TERMINAL_PROMPT", "0").env("DEEPAGENTS_CODE", "1"))
    } else {
        Arc::new(
            FilesystemBackend::new(&options.cwd)
                .map_err(|e| e.to_string())?
                .with_virtual_mode(false),
        )
    };

    // Python's local-mode `CompositeBackend`: conversation history and
    // large results below the artifacts root.
    let backend = if options.sandbox.is_none() {
        crate::offload::local_artifact_backend(backend, paths, &options.env, &options.cwd)?
    } else {
        backend
    };

    // Memory and skills are read from this machine, also with a sandbox,
    // Python's `FilesystemBackend(virtual_mode=False)`. Another Windows drive
    // than the working directory's is routed below `/mnt`.
    let memory_paths = memory_sources(paths, &options.assistant_id, project_root.as_deref())?;
    // Python's `get_skill_sources`: built-in, plugin, user and project skills.
    let plugin_state = crate::skills::plugin_skill_state(paths, &options.env, &options.cwd);
    for broken in
        crate::skills::plugins::discovery::claim_broken_install_notices(&plugin_state.broken)
    {
        tracing::warn!("{}", broken.message());
    }
    let skill_sources = crate::skills::agent_skill_sources(
        paths,
        &options.assistant_id,
        project_root.as_deref(),
        &plugin_state,
    )?;
    let mut drives: Vec<(String, PathBuf)> = memory_paths
        .iter()
        .chain(skill_sources.iter().map(|s| &s.path))
        .filter_map(|p| drive_route(p, &options.cwd))
        .collect();
    drives.sort();
    drives.dedup();
    let local: Arc<dyn Backend> = Arc::new(
        FilesystemBackend::new(&options.cwd).map_err(|e| e.to_string())?.with_virtual_mode(false),
    );
    let local: Arc<dyn Backend> = if drives.is_empty() {
        local
    } else {
        let mut composite = CompositeBackend::new(local);
        for (dir, root) in drives {
            let drive = FilesystemBackend::new(&root).map_err(|e| e.to_string())?;
            composite = composite.route(&dir, Arc::new(drive)).map_err(|e| e.to_string())?;
        }
        Arc::new(composite)
    };

    let skills_path = paths.display(&paths.agent_skills_dir(&options.assistant_id)?);
    let system = get_system_prompt(&PromptOptions {
        interactive: options.interactive,
        cwd: &options.cwd,
        skills_path: &skills_path,
        cli_name: &options.cli_name,
        model_name: options.model_name.as_deref(),
        provider: options.provider.as_deref(),
        context_limit: crate::model::context_limit(options.model.as_ref()),
        has_tavily: options.tavily_api_key.is_some(),
        sandbox_working_dir: options.sandbox.as_ref().map(|(_, dir)| dir.as_str()),
    });

    let mut builder = create_deep_agent(Arc::clone(&options.model))
        .system(system.clone())
        .backend(Arc::clone(&backend))
        .planning();
    // Python's `tools = [fetch_url, get_current_thread_id]`, then `web_search`.
    builder = builder
        .tool(crate::fetch::fetch_url_tool().map_err(|e| e.to_string())?)
        .tool(crate::tools::current_thread_id_tool().map_err(|e| e.to_string())?);
    if let Some(key) = &options.tavily_api_key {
        builder = builder.tool(crate::tools::web_search_tool(key).map_err(|e| e.to_string())?);
    }
    for tool in &options.mcp_tools {
        builder = builder.tool(tool.clone());
    }
    if let Some(saver) = &options.checkpointer {
        builder = builder.checkpointer(Arc::clone(saver));
    }

    // Python's `AskUserMiddleware`, early so its tool is available.
    if options.enable_ask_user {
        builder = builder.middleware(crate::ask_user::AskUser::default());
    }

    let memory: Vec<String> = memory_paths.iter().filter_map(|p| to_tool(p)).collect();
    let memory_refs: Vec<&str> = memory.iter().map(String::as_str).collect();
    // Loading memory stays on either way; a read-only prompt drops the
    // "proactively persist learnings" guidance when auto-save is disabled.
    let memory_prompt = memory_template(options);
    let memory_middleware = Memory::new(Arc::clone(&local), memory_refs)
        .and_then(|m| match memory_prompt {
            Some(prompt) => m.with_system_prompt(Some(prompt.to_owned())),
            None => Ok(m),
        })
        .map_err(|e| e.to_string())?;
    let memory_middleware: Arc<dyn langchain::agents::middleware::Middleware> =
        Arc::new(memory_middleware);
    builder = builder.shared_middleware(Arc::clone(&memory_middleware));
    // Python's `ManagedMemoryGuardMiddleware` over the user `AGENTS.md`.
    let memory_guard: Arc<dyn langchain::agents::middleware::Middleware> =
        Arc::new(crate::memory_guard::ManagedMemoryGuard::new(
            std::slice::from_ref(&agent_md),
            options.env.clone(),
        ));
    builder = builder.shared_middleware(Arc::clone(&memory_guard));

    // Python's `PluginSkillsMiddleware(..., tools=skill_tools)`.
    let plugin_skills = || -> Result<crate::skills::middleware::PluginSkills, String> {
        let skills = crate::skills::plugin_skills_middleware(
            Arc::clone(&local),
            skill_sources.clone(),
            paths,
            &options.config,
            &options.env,
            &options.cwd,
        )
        .map_err(|e| e.to_string())?;
        if options.skill_tools.is_empty() {
            return Ok(skills);
        }
        let tools: Vec<Arc<dyn langchain::agents::AgentTool>> = options
            .skill_tools
            .iter()
            .map(|tool| {
                Arc::new(langchain::agents::PlainTool::new(Arc::new(tool.clone())))
                    as Arc<dyn langchain::agents::AgentTool>
            })
            .collect();
        skills.map_inner(|inner| inner.with_tools(tools)).map_err(|e| e.to_string())
    };
    let skills_middleware: Arc<dyn langchain::agents::middleware::Middleware> =
        Arc::new(plugin_skills()?);
    builder = builder.shared_middleware(Arc::clone(&skills_middleware));
    // Python's `BtwOperation(system_prompt, instruction_middleware)`.
    if let Some(btw) = &options.btw {
        btw.set_instructions(system, vec![memory_middleware, skills_middleware]);
    }

    if options.mcp_provider_tool_search && !options.mcp_tools.is_empty() {
        builder = builder.middleware(crate::mcp::McpProviderToolSearch::new(&options.mcp_tools));
    }
    crate::interpreter::check_interpreter_sandbox(
        options.enable_interpreter,
        options.sandbox.is_some(),
    )?;
    if options.enable_interpreter {
        let mut names: Vec<String> = vec!["fetch_url".into(), "get_current_thread_id".into()];
        if options.tavily_api_key.is_some() {
            names.push("web_search".into());
        }
        names.extend(
            options
                .mcp_tools
                .iter()
                .map(|t| langchain_core::tools::Tool::definition(t).name.clone()),
        );
        let ptc = crate::interpreter::resolve_ptc_option(
            &options.interpreter.ptc,
            &names,
            options.interpreter.ptc_acknowledge_unsafe,
            options.auto_approve,
        )?;
        builder = builder.middleware(crate::interpreter::code_interpreter_middleware(
            &options.interpreter,
            ptc,
        )?);
    }

    // Python's `HeadlessMCPGuardMiddleware`, for runs without an approval UI.
    if !options.interactive && !options.mcp_tools.is_empty() {
        let names = crate::approvals::hitl::gated_mcp_tool_names(&options.mcp_tools);
        if !names.is_empty() {
            builder = builder.middleware(crate::approvals::hitl::HeadlessMcpGuard::new(names));
        }
    }
    // Python's `ResumeStateMiddleware`, `CostTrackingMiddleware` and
    // `GoalToolsMiddleware`.
    let runtime_model = (
        options.model_name.clone().unwrap_or_default(),
        options.provider.clone().unwrap_or_default(),
    );
    builder = builder.middleware(crate::goal::ResumeStateMiddleware);
    if let Some(model) = &options.model_state {
        builder =
            builder.middleware(crate::configurable_model::ModelStateRecorder::new(model.clone()));
    }
    builder = builder.middleware(crate::cost_tracking::CostTrackingMiddleware::new(
        &runtime_model.0,
        &runtime_model.1,
    ));
    builder = builder.middleware(crate::goal::GoalToolsMiddleware::default());
    let restrictive = match &options.shell_allow_list {
        Some(ShellAllowList::Commands(list))
            if !options.interactive && options.enable_shell && !list.is_empty() =>
        {
            Some(list.clone())
        }
        _ => None,
    };
    let hitl_active = !options.auto_approve && restrictive.is_none();
    let mut gp_hitl = None;
    if hitl_active {
        // Python's `_add_interrupt_on`: `AutoModeHITLMiddleware` on the main
        // agent when Auto is available, otherwise
        // `AsyncApprovalHITLMiddleware`; subagents always get the latter
        // (Python's `_subagent_cli_middleware`).
        let auto_mode_enabled = crate::auto_mode::effective_auto_mode(
            options.auto_mode_enabled,
            options.sandbox.is_some(),
        );
        let interrupt_on = crate::approvals::hitl::interrupt_on(
            &options.mcp_tools,
            auto_mode_enabled,
            Glyphs::detect(&options.env),
            options.cwd.clone(),
        );
        let hitl: Arc<dyn langchain::agents::middleware::Middleware> = Arc::new(
            crate::approvals::hitl::AsyncApprovalHitl::new(interrupt_on.clone())
                .map_err(|e| e.to_string())?,
        );
        let main_hitl = if auto_mode_enabled {
            crate::auto_mode::require_classifier_model_allowed(
                options.auto_classifier_model.as_deref(),
                &options.config,
            )?;
            let root = project_root.clone().unwrap_or_else(|| options.cwd.clone());
            let auto = crate::approvals::auto::middleware::AutoModeHitl::new(
                interrupt_on,
                auto_mode_settings(options, root),
            )
            .map_err(|e| e.to_string())?;
            Arc::new(auto) as Arc<dyn langchain::agents::middleware::Middleware>
        } else {
            Arc::clone(&hitl)
        };
        builder = builder.shared_middleware(main_hitl).approve_by_interrupt();
        if let Some(store) = &options.store {
            builder = builder.store(Arc::clone(store));
        }
        gp_hitl = Some(hitl);
    }
    // Python's `_subagent_cli_middleware`: what each CLI subagent runs with
    // (a fork's replace the main agent's of the same name).
    let headless_mcp_names = if !options.interactive && !options.mcp_tools.is_empty() {
        crate::approvals::hitl::gated_mcp_tool_names(&options.mcp_tools)
    } else {
        Default::default()
    };
    let subagent_cli_middleware = |has_explicit_model: bool| -> Result<
        Vec<Arc<dyn langchain::agents::middleware::Middleware>>,
        String,
    > {
        let mut stack: Vec<Arc<dyn langchain::agents::middleware::Middleware>> = Vec::new();
        if !headless_mcp_names.is_empty() {
            stack.push(Arc::new(crate::approvals::hitl::HeadlessMcpGuard::new(
                headless_mcp_names.clone(),
            )));
        }
        if let Some(hitl) = &gp_hitl {
            stack.push(Arc::clone(hitl));
        }
        if !has_explicit_model {
            stack.push(Arc::new(crate::configurable_model::ConfigurableModel::new(
                options.model_factory.clone(),
                options.env.clone(),
                options.config.clone(),
            )));
        }
        // Python's `CostTrackingMiddleware(nested=True)`: checkpoints the
        // subagent's spend and hands it to the graph that ran it.
        stack.push(Arc::new(crate::cost_tracking::CostTrackingMiddleware::nested(
            &runtime_model.0,
            &runtime_model.1,
        )));
        // Python's `CodeModelRetryMiddleware(max_retries=model_retries)`.
        stack.push(Arc::new(crate::model_retry::CodeModelRetry::new(options.retry_budget.clone())));
        if let Some(list) = &restrictive {
            stack.push(Arc::new(ShellAllowListMiddleware::new(list.clone())?));
        }
        if let Some((runtime, identity)) = &options.hooks {
            stack.push(Arc::new(
                crate::hooks::middleware::HooksMiddleware::new(
                    Arc::clone(runtime),
                    Arc::clone(identity),
                )
                .emit_stop(false),
            ));
        }
        if !options.mcp_tools.is_empty() {
            stack.push(Arc::new(crate::mcp::McpToolMiddleware::new(options.mcp_tool_timeout)));
        }
        stack.push(Arc::clone(&memory_guard));
        if !options.skill_tools.is_empty() {
            stack.insert(0, Arc::new(plugin_skills()?));
        }
        if options.mcp_provider_tool_search && !options.mcp_tools.is_empty() {
            stack.push(Arc::new(crate::mcp::McpProviderToolSearch::new(&options.mcp_tools)));
        }
        Ok(stack)
    };
    // Python's custom subagents from `agents/{name}/AGENTS.md` of the
    // profile and the project, each checked against the model policy.
    let custom = crate::subagents::list_subagents(
        Some(&agent_dir.join("agents")),
        crate::subagents::project_agents_dir(project_root.as_deref()).as_deref(),
    );
    let mut has_general = false;
    for meta in custom {
        has_general |= meta.name == "general-purpose";
        let mut subagent =
            deepagents::SubAgent::new(&meta.name, &meta.description, &meta.system_prompt);
        if let Some(spec) = meta.model.as_deref().filter(|m| !m.is_empty()) {
            crate::model::require_model_allowed(&options.config, spec).map_err(|message| {
                format!("subagent {} ({}): {message}", crate::paths::py_repr(&meta.name), meta.path)
            })?;
            let built = options.model_factory.as_ref().and_then(|factory| {
                crate::model::resolve_model(spec, &options.env, &options.config)
                    .and_then(|choice| factory(&choice))
                    .ok()
            });
            subagent = match built {
                Some(model) => subagent.with_model(model),
                None => subagent.with_model_spec(spec),
            };
        }
        let has_explicit_model = meta.model.as_deref().is_some_and(|m| !m.is_empty());
        for middleware in subagent_cli_middleware(has_explicit_model)? {
            subagent = subagent.with_middleware(middleware);
        }
        builder = builder.subagent(subagent);
    }
    // Python's CLI `general-purpose` subagent, unless a custom one takes
    // the name: a fork of the main agent unless
    // `DEEPAGENTS_CODE_FORKED_SUBAGENTS` is off, then with
    // `ForkGoalToolsMiddleware`.
    if !has_general {
        let forked = options
            .env
            .get(FORKED_SUBAGENTS_ENV)
            .and_then(crate::configuration::classify_env_bool)
            .unwrap_or(true);
        let mut general = deepagents::SubAgent::new(
            "general-purpose",
            GENERAL_PURPOSE_DESCRIPTION,
            GENERAL_PURPOSE_PROMPT,
        );
        for middleware in subagent_cli_middleware(false)? {
            general = general.with_middleware(middleware);
        }
        if forked {
            general = general
                .with_fork()
                .with_middleware(Arc::new(crate::goal::GoalToolsMiddleware::fork()));
        }
        builder = builder.subagent(general);
    }
    if let Some(list) = restrictive.clone() {
        builder = builder.middleware(ShellAllowListMiddleware::new(list)?);
    }
    // Python's `ServerHooksMiddleware`, after approvals, then the MCP tool
    // timeout inside it.
    if let Some((runtime, identity)) = &options.hooks {
        builder = builder.middleware(crate::hooks::middleware::HooksMiddleware::new(
            Arc::clone(runtime),
            Arc::clone(identity),
        ));
    }
    if !options.mcp_tools.is_empty() {
        builder = builder.middleware(crate::mcp::McpToolMiddleware::new(options.mcp_tool_timeout));
    }
    // Python's `BtwOperation`, after the prompt and settings middleware.
    if let Some(btw) = &options.btw {
        builder = builder.middleware(btw.clone());
    }
    if let Some(list) = options.fs_tools.clone() {
        let descriptions = crate::interpreter::harness_tool_descriptions(options.model.as_ref());
        builder = builder.backend_middleware(move |b| {
            Arc::new(crate::interpreter::restricted_filesystem(b, &list, &descriptions))
        });
    }
    let summary_model: Option<Arc<dyn ChatModel>> = match (
        crate::summarization::effective_summary_spec(options.summarization_model.as_deref()),
        &options.model_factory,
    ) {
        (Some(spec), Some(factory)) => Some(Arc::new(crate::summarization::LazySummaryModel::new(
            spec,
            Arc::clone(&options.model),
            options.env.clone(),
            options.config.clone(),
            Arc::clone(factory),
        ))),
        _ => None,
    };
    // Python's `_summarization_for_runtime` with the session's
    // `/offload model` choice.
    let summary_model: Option<Arc<dyn ChatModel>> = match &options.summarization_override {
        Some(choice) => Some(Arc::new(crate::summarization::RoutedSummaryModel::new(
            Arc::clone(&options.model),
            summary_model,
            Arc::clone(choice),
            options.env.clone(),
            options.config.clone(),
            options.model_factory.clone(),
        ))),
        None => summary_model,
    };
    // Python's CLI summarization middleware (the SDK's default when no
    // summary model is set, which it equals), charged to the thread like
    // Python's recorder does.
    {
        let main = Arc::clone(&options.model);
        let summary = summary_model.clone();
        builder = builder.backend_middleware(move |b| {
            Arc::new(crate::cost_tracking::CostScoped::new(
                crate::summarization::summarization_middleware(
                    Arc::clone(&main),
                    b,
                    summary.clone(),
                ),
            ))
        });
    }
    // Python's `CLICompactionMiddleware` (`_create_cli_compaction_middleware`):
    // the SDK's `compact_conversation` tool over the CLI's summarization.
    {
        let main = Arc::clone(&options.model);
        let slot = options.offload.clone();
        let hooks = options.hooks.clone();
        builder = builder.backend_middleware(move |b| {
            let compaction = crate::summarization::summarization_middleware(
                Arc::clone(&main),
                b,
                summary_model.clone(),
            );
            // Python's `attach_offload_operation`: `/offload` compacts with
            // the agent's own settings and hooks.
            if let Some(slot) = &slot {
                let hooks = hooks.as_ref().map(|(runtime, identity)| {
                    crate::hooks::middleware::HooksMiddleware::new(
                        Arc::clone(runtime),
                        Arc::clone(identity),
                    )
                });
                let operation = crate::offload_operation::OffloadOperation::new(
                    compaction.clone(),
                    hooks,
                    Arc::new(crate::offload::offload_storage_is_ephemeral),
                );
                *slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
                    Some(Arc::new(operation));
            }
            Arc::new(deepagents::middleware::SummarizationTool::new(compaction))
        });
    }
    // Python's `CodeModelRetryMiddleware`, inside the side-effecting
    // compaction so a failed attempt repeats only the model handler; kept
    // with a zero budget, since a switched model may carry another.
    builder =
        builder.middleware(crate::model_retry::CodeModelRetry::new(options.retry_budget.clone()));
    // Python's `ReliableRubricMiddleware`, last in the stack; it grades only
    // runs whose input sets `rubric`.
    let mut context_tools: Vec<Arc<dyn langchain::agents::AgentTool>> =
        vec![Arc::new(langchain::agents::PlainTool::new(Arc::new(
            crate::fetch::fetch_url_tool().map_err(|e| e.to_string())?,
        )))];
    if let Some(key) = &options.tavily_api_key {
        context_tools.push(Arc::new(langchain::agents::PlainTool::new(Arc::new(
            crate::tools::web_search_tool(key).map_err(|e| e.to_string())?,
        ))));
    }
    // Python's `_criteria_context_tools`: MCP tools explicitly read-only.
    for tool in &options.mcp_tools {
        if crate::approvals::auto::rules::mcp_tool_is_coherently_read_only(
            langchain_core::tools::Tool::metadata(tool),
        ) {
            context_tools.push(Arc::new(langchain::agents::PlainTool::new(Arc::new(tool.clone()))));
        }
    }
    let repository = match &options.sandbox {
        Some((sandbox, working_dir)) => crate::rubric::GraderRepository::Sandbox {
            backend: Arc::clone(sandbox),
            working_dir: working_dir.clone(),
        },
        None => crate::rubric::GraderRepository::Local(options.cwd.clone()),
    };
    builder =
        builder.rubric(crate::rubric::build_rubric_middleware(crate::rubric::RubricOptions {
            model: options.rubric_model.clone().unwrap_or_else(|| Arc::clone(&options.model)),
            max_iterations: options.rubric_max_iterations,
            backend: Arc::clone(&backend),
            repository,
            context_tools,
            fs_tools: options.fs_tools.clone(),
            retry_budget: options.retry_budget.clone(),
            approvals: hitl_active.then(|| {
                (
                    options.auto_mode_enabled && options.sandbox.is_none(),
                    Glyphs::detect(&options.env),
                    options.cwd.clone(),
                )
            }),
        })?);
    builder.build().map_err(|e| e.to_string())
}

/// `agents list`, Python's `list_agents`.
///
/// # Errors
///
/// When the output cannot be written.
pub fn list_agents(
    paths: &Paths,
    glyphs: &Glyphs,
    json_output: bool,
    out: &mut dyn Write,
) -> std::io::Result<()> {
    let names = paths.available_agent_names();
    if json_output {
        let data: Vec<_> = names
            .iter()
            .map(|name| {
                let path = paths.root.join(name);
                json!({
                    "name": name,
                    "path": path.display().to_string(),
                    "has_agents_md": path.join("AGENTS.md").is_file(),
                    "is_default": name == DEFAULT_AGENT_NAME,
                })
            })
            .collect();
        return crate::output::write_json(out, "list", json!(data));
    }
    if names.is_empty() {
        writeln!(out, "No agents found.")?;
        writeln!(
            out,
            "Agents will be created in {} when you first use them.",
            paths.display(&paths.root)
        )?;
        return Ok(());
    }
    writeln!(out, "\nAvailable Agents:\n")?;
    for name in &names {
        let default = if name == DEFAULT_AGENT_NAME { " (default)" } else { "" };
        writeln!(out, "  {} {name}{default}", glyphs.bullet)?;
        writeln!(out, "    {}", paths.root.join(name).display())?;
    }
    writeln!(out)
}

/// `agents reset`, Python's `reset_agent`. Returns the exit code.
///
/// # Errors
///
/// When the output cannot be written.
pub fn reset_agent(
    paths: &Paths,
    glyphs: &Glyphs,
    agent_name: &str,
    source_agent: Option<&str>,
    dry_run: bool,
    json_output: bool,
    out: &mut dyn Write,
) -> std::io::Result<i32> {
    let agent_dir = paths.root.join(agent_name);
    let (content, action) = match source_agent.filter(|s| !s.is_empty()) {
        Some(source) => {
            let source_md = paths.root.join(source).join("AGENTS.md");
            match std::fs::read_to_string(&source_md) {
                Ok(content) => (content, format!("contents of agent '{source}'")),
                Err(_) => {
                    writeln!(
                        out,
                        "Error: Source agent '{source}' not found or has no AGENTS.md\n  Available agents: dcode agents list"
                    )?;
                    return Ok(1);
                }
            }
        }
        None => (DEFAULT_AGENT_PROMPT.to_owned(), "default".to_owned()),
    };
    let reset_to = source_agent.unwrap_or("default");
    if dry_run {
        if json_output {
            crate::output::write_json(
                out,
                "reset",
                json!({"agent": agent_name, "reset_to": reset_to, "path": agent_dir.display().to_string(), "dry_run": true}),
            )?;
            return Ok(0);
        }
        let verb = if agent_dir.exists() { "remove and recreate" } else { "create" };
        writeln!(out, "Would {verb} {} with {action} prompt.", agent_dir.display())?;
        writeln!(out, "No changes made.")?;
        return Ok(0);
    }
    if agent_dir.exists() {
        std::fs::remove_dir_all(&agent_dir)?;
        if !json_output {
            writeln!(out, "Removed existing agent directory: {}", agent_dir.display())?;
        }
    }
    std::fs::create_dir_all(&agent_dir)?;
    std::fs::write(agent_dir.join("AGENTS.md"), content)?;
    if json_output {
        crate::output::write_json(
            out,
            "reset",
            json!({"agent": agent_name, "reset_to": reset_to, "path": agent_dir.display().to_string()}),
        )?;
        return Ok(0);
    }
    writeln!(out, "{} Agent '{agent_name}' reset to {action}", glyphs.checkmark)?;
    writeln!(out, "Location: {}\n", agent_dir.display())?;
    Ok(0)
}

/// The memory prompt Python's `create_cli_agent` passes to
/// `MemoryMiddleware`: `None` (the default, auto-saving prompt) for an
/// interactive agent with `memory.auto_save` on, the headless prompt for a
/// non-interactive one, the read-only prompt when auto-save is off.
pub fn memory_template(options: &CliAgentOptions) -> Option<&'static str> {
    if options.memory_auto_save && options.interactive {
        None
    } else if options.memory_auto_save {
        Some(MEMORY_HEADLESS_SYSTEM_PROMPT)
    } else {
        Some(MEMORY_READONLY_SYSTEM_PROMPT)
    }
}

/// `(system prompt, memory files as (path, text), skill sources as (path, label))`.
pub type DoctorParts = (String, Vec<(String, String)>, Vec<(String, String)>);

/// What `/context-doctor` estimates for a fresh session of these options:
/// the base system prompt, the memory files read (path, text), and the
/// skill sources as `(path, label)`.
///
/// # Errors
///
/// When the agent directories cannot be resolved.
pub fn context_doctor_parts(options: &CliAgentOptions) -> Result<DoctorParts, String> {
    let paths = &options.paths;
    let project_root = find_project_root(&options.cwd);
    let memory_paths = memory_sources(paths, &options.assistant_id, project_root.as_deref())?;
    let memory = memory_paths
        .iter()
        .filter(|p| p.is_file())
        .filter_map(|p| Some((p.display().to_string(), std::fs::read_to_string(p).ok()?)))
        .collect();
    let plugin_state = crate::skills::plugin_skill_state(paths, &options.env, &options.cwd);
    let sources = crate::skills::agent_skill_sources(
        paths,
        &options.assistant_id,
        project_root.as_deref(),
        &plugin_state,
    )?
    .into_iter()
    .map(|s| (s.path.display().to_string(), s.label))
    .collect();
    let skills_path = paths.display(&paths.agent_skills_dir(&options.assistant_id)?);
    let system = get_system_prompt(&PromptOptions {
        interactive: options.interactive,
        cwd: &options.cwd,
        skills_path: &skills_path,
        cli_name: &options.cli_name,
        model_name: options.model_name.as_deref(),
        provider: options.provider.as_deref(),
        context_limit: crate::model::context_limit(options.model.as_ref()),
        has_tavily: options.tavily_api_key.is_some(),
        sandbox_working_dir: options.sandbox.as_ref().map(|(_, dir)| dir.as_str()),
    });
    Ok((system, memory, sources))
}
