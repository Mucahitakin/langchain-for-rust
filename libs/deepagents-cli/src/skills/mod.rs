//! Skills and plugins, Python's `deepagents_code.skills` and
//! `deepagents_code.plugins`: built-in skills, skill listing and merging,
//! the trust store, skill invocation (`--skill`, `/skill:`), the agent's
//! skills middleware, and plugin marketplaces and installs.

pub mod builtin;
pub mod invocation;
pub mod load;
pub mod middleware;
pub mod plugins;
pub mod pyjson;
pub mod trust;
pub mod util;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::config::Config;
use crate::env::Env;
use crate::paths::Paths;
use middleware::CodeSkillSource;
use plugins::PluginContext;
use plugins::adapters::{PluginSkillState, discover_plugin_skill_state};

/// The agent's skill directories, lowest precedence first, Python's
/// `get_skill_sources`: built-in, the enabled plugins' (namespaced), then
/// user, user agents, project, project agents, user Claude (when it exists)
/// and project Claude. Creates the agent's skills directory and writes the
/// built-in skills.
///
/// # Errors
///
/// An invalid agent name, or the agent's skills directory cannot be made.
pub fn agent_skill_sources(
    paths: &Paths,
    assistant_id: &str,
    project_root: Option<&Path>,
    plugin_state: &PluginSkillState,
) -> Result<Vec<CodeSkillSource>, String> {
    let source = |path: PathBuf, label: &str| CodeSkillSource {
        path,
        label: label.to_owned(),
        namespace: None,
    };
    let mut sources = vec![source(builtin::ensure_built_in_skills(paths), "Built-in")];
    for (path, plugin_id) in &plugin_state.sources {
        sources.push(CodeSkillSource {
            path: path.clone(),
            label: format!("Plugin: {plugin_id}"),
            namespace: Some(plugin_id.clone()),
        });
    }
    let user = paths.agent_skills_dir(assistant_id)?;
    std::fs::create_dir_all(&user).map_err(|e| e.to_string())?;
    sources.push(source(user, "User Deepagents"));
    if let Some(dir) = paths.user_agent_skills_dir() {
        sources.push(source(dir, "User Agents"));
    }
    if let Some(root) = project_root {
        sources.push(source(root.join(".deepagents").join("skills"), "Project Deepagents"));
        sources.push(source(root.join(".agents").join("skills"), "Project Agents"));
    }
    if let Some(dir) = paths.user_claude_skills_dir().filter(|d| d.exists()) {
        sources.push(source(dir, "User Claude"));
    }
    if let Some(root) = project_root {
        sources.push(source(root.join(".claude").join("skills"), "Project Claude"));
    }
    Ok(sources)
}

/// The enabled plugins' skill directories, Python's
/// `discover_plugin_skill_state` (broken installs are in `broken`; show
/// [`plugins::BrokenPluginInstall::message`] of those
/// [`plugins::discovery::claim_broken_install_notices`] returns).
pub fn plugin_skill_state(paths: &Paths, env: &Env, cwd: &Path) -> PluginSkillState {
    discover_plugin_skill_state(&PluginContext { paths, env, cwd })
}

/// The agent's skills middleware for the local backend, ready to add with
/// `builder.middleware(...)`: [`agent_skill_sources`], tool paths through
/// [`crate::paths::host_tool_path`], extra roots from the configuration and
/// the trust store, and trust saved in the profile's store.
///
/// # Errors
///
/// When the SDK middleware cannot be built.
pub fn plugin_skills_middleware(
    backend: Arc<dyn deepagents::Backend>,
    sources: Vec<CodeSkillSource>,
    paths: &Paths,
    config: &Config,
    env: &Env,
    cwd: &Path,
) -> langchain::Result<middleware::PluginSkills> {
    let tool_cwd = cwd.to_path_buf();
    let to_tool: middleware::ToTool =
        Arc::new(move |path: &Path| crate::paths::host_tool_path(path, &tool_cwd));
    let (roots_paths, roots_config, roots_env, roots_cwd) =
        (paths.clone(), config.clone(), env.clone(), cwd.to_path_buf());
    let extra_roots: middleware::ExtraRoots = Arc::new(move || {
        invocation::extra_skill_roots(&roots_paths, &roots_config, &roots_env, &roots_cwd)
    });
    let (trust_paths, trust_env, trust_cwd) = (paths.clone(), env.clone(), cwd.to_path_buf());
    let trust: middleware::TrustDir = Arc::new(move |dir: &str| {
        trust::TrustStore::new(&trust_paths, &trust_env, &trust_cwd).trust(dir)
    });
    middleware::PluginSkills::new(
        backend,
        sources,
        to_tool,
        extra_roots,
        trust,
        cwd.to_path_buf(),
        paths.display(&paths.config_file()),
    )
}
