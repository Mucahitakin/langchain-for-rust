//! Invoking a skill, Python's `skills/invocation.py` and
//! `skills/load_errors.py`.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::load::{ExtendedSkill, SkillDirs, list_skills};
use super::trust::TrustStore;
use super::util::{expanduser, resolve};
use crate::config::Config;
use crate::env::Env;
use crate::paths::Paths;

/// The prompt and message fields of a skill invocation, Python's
/// `SkillInvocationEnvelope`.
#[derive(Debug, Clone, PartialEq)]
pub struct SkillInvocationEnvelope {
    /// The user message text.
    pub prompt: String,
    /// `additional_kwargs` of the user message: `{"__skill": {...}}`.
    pub additional_kwargs: serde_json::Map<String, Value>,
    /// The invoked skill; put `[name]` in the run input's `pinned_skills`.
    pub skill_name: String,
}

/// Python's `build_skill_invocation_envelope`. `name` is the normalized
/// (stripped, lowercased) skill name.
pub fn build_skill_invocation_envelope(name: &str, args: &str) -> SkillInvocationEnvelope {
    let mut prompt = format!("I'm invoking the skill `{name}`.");
    if !args.is_empty() {
        prompt.push_str(&format!("\n\n**User request:** {args}"));
    }
    let mut additional_kwargs = serde_json::Map::new();
    additional_kwargs.insert("__skill".into(), json!({"name": name, "args": args, "pinned": true}));
    SkillInvocationEnvelope { prompt, additional_kwargs, skill_name: name.to_owned() }
}

/// How `--skill NAME` is normalized: stripped and lowercased; `None` when
/// empty.
pub fn normalize_skill_name(raw: &str) -> Option<String> {
    let name = raw.trim().to_lowercase();
    (!name.is_empty()).then_some(name)
}

/// Python's `pinned_skill_body`: the `SKILL.md` body after the frontmatter.
///
/// # Errors
///
/// Python's messages for an unreadable, too large, or empty skill.
pub fn pinned_skill_body(name: &str, content: Option<&str>) -> Result<String, String> {
    let unreadable = || {
        format!(
            "Could not read instructions for skill '{name}'. Check that its SKILL.md exists, is \
             UTF-8, and is not too large."
        )
    };
    let content = content.filter(|c| !c.is_empty()).ok_or_else(unreadable)?;
    if content.len() > deepagents::middleware::MAX_SKILL_FILE_SIZE {
        return Err(unreadable());
    }
    static FRONTMATTER: std::sync::LazyLock<Option<regex::Regex>> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"(?s)\A---\s*\n(.*?)\n---\s*\n").ok());
    let end = FRONTMATTER.as_ref().and_then(|re| re.find(content)).map_or(0, |m| m.end());
    let body = content[end..]
        .trim_end_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c));
    if body.is_empty() {
        return Err(format!("Skill '{name}' has no instructions after its frontmatter."));
    }
    Ok(body.to_owned())
}

/// Python's `_parse_extra_skills_dirs`: `DEEPAGENTS_CODE_EXTRA_SKILLS_DIRS`
/// (which wins) or `[skills].extra_allowed_dirs`, resolved against
/// `path_base`; `None` when neither is configured.
pub fn configured_extra_skill_dirs(
    config: &Config,
    env: &Env,
    path_base: &Path,
) -> Option<Vec<PathBuf>> {
    let resolve_one = |raw: &str| {
        let path = expanduser(raw, env);
        let path = if path.is_absolute() { path } else { path_base.join(path) };
        resolve(&path, path_base)
    };
    let sep = if cfg!(windows) { ';' } else { ':' };
    let dirs: Vec<PathBuf> = match env.resolve("DEEPAGENTS_CODE_EXTRA_SKILLS_DIRS") {
        Some(raw) => {
            raw.split(sep).map(str::trim).filter(|p| !p.is_empty()).map(resolve_one).collect()
        }
        None => match config.document.pointer("/skills/extra_allowed_dirs") {
            Some(Value::Array(items)) => items
                .iter()
                .filter_map(Value::as_str)
                .filter(|p| !p.trim().is_empty())
                .map(resolve_one)
                .collect(),
            _ => return None,
        },
    };
    (!dirs.is_empty()).then_some(dirs)
}

/// Python's `extra_skill_roots`: `[skills].extra_allowed_dirs` (or
/// `DEEPAGENTS_CODE_EXTRA_SKILLS_DIRS`, which wins) resolved against
/// `path_base`, then the trusted directories.
pub fn extra_skill_roots(
    paths: &Paths,
    config: &Config,
    env: &Env,
    path_base: &Path,
) -> Vec<PathBuf> {
    let mut roots = configured_extra_skill_dirs(config, env, path_base).unwrap_or_default();
    roots.extend(TrustStore::new(paths, env, path_base).load_trusted());
    roots
}

/// Python's `discover_skills_and_roots`: every skill an agent sees and the
/// resolved roots skill content may be read from.
pub fn discover_skills_and_roots(
    paths: &Paths,
    config: &Config,
    env: &Env,
    cwd: &Path,
    assistant_id: &str,
    project_root: Option<&Path>,
    plugins: &super::plugins::adapters::PluginSkillState,
) -> (Vec<ExtendedSkill>, Vec<PathBuf>) {
    let dirs = SkillDirs {
        built_in: Some(super::builtin::ensure_built_in_skills(paths)),
        plugins: plugins.sources.clone(),
        user: paths.agent_skills_dir(assistant_id).ok(),
        user_agent: paths.user_agent_skills_dir(),
        project: project_root.map(|r| r.join(".deepagents").join("skills")),
        project_agent: project_root.map(|r| r.join(".agents").join("skills")),
        user_claude: paths.user_claude_skills_dir(),
        project_claude: project_root.map(|r| r.join(".claude").join("skills")),
    };
    let skills = list_skills(&dirs, cwd);
    let mut roots: Vec<PathBuf> = [dirs.built_in.clone()]
        .into_iter()
        .flatten()
        .chain(plugins.roots.iter().cloned())
        .chain(
            [
                dirs.user,
                dirs.project,
                dirs.user_agent,
                dirs.project_agent,
                dirs.user_claude,
                dirs.project_claude,
            ]
            .into_iter()
            .flatten(),
        )
        .map(|p| resolve(&p, cwd))
        .collect();
    roots.extend(extra_skill_roots(paths, config, env, cwd));
    (skills, roots)
}

/// Custom stream event `type` carrying unreadable skill sources.
pub const SKILLS_LOAD_ERRORS_EVENT: &str = "skills_load_errors";

/// Python's `skills_load_errors_event`.
pub fn skills_load_errors_event(errors: &[String]) -> Value {
    json!({"type": SKILLS_LOAD_ERRORS_EVENT, "errors": errors})
}

/// Python's `skills_load_errors_from_event`.
pub fn skills_load_errors_from_event(data: &Value) -> Option<Vec<String>> {
    if data.get("type").and_then(Value::as_str) != Some(SKILLS_LOAD_ERRORS_EVENT) {
        return None;
    }
    Some(match data.get("errors") {
        Some(Value::Array(items)) => {
            items.iter().filter_map(Value::as_str).map(str::to_owned).collect()
        }
        _ => Vec::new(),
    })
}

/// Python's `format_skills_load_errors`.
pub fn format_skills_load_errors(errors: &[String]) -> String {
    let lines: Vec<String> = errors.iter().map(|e| format!("  - {e}")).collect();
    format!("Some skills could not be loaded, so the agent cannot use them:\n{}", lines.join("\n"))
}

/// The message headless mode prints when a skill's directory is not
/// trusted, Python's `_deny_skill_trust`; answer the interrupt with
/// `{"approved": false}`.
pub fn headless_trust_denied_message(request: &super::trust::SkillTrustRequest) -> String {
    format!(
        "Skill '{}' is in {}, which is not trusted. Non-interactive mode cannot ask; add the \
         directory to [skills].extra_allowed_dirs to allow it.",
        request.skill, request.directory
    )
}
