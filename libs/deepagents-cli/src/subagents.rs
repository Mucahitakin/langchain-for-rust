//! Custom subagents from the filesystem, Python's `subagents.py`: each is
//! `agents/{name}/AGENTS.md`, YAML frontmatter with a `description` (and
//! optionally `name` and `model`) and the system prompt as the body. The
//! profile's agents directory is read first, then the project's
//! `.deepagents/agents`, whose definitions win by name.

use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use yaml_rust2::{Yaml, YamlLoader};

/// A custom subagent, Python's `SubagentMetadata`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubagentMetadata {
    /// The name the `task` tool uses.
    pub name: String,
    /// When the main agent delegates to it.
    pub description: String,
    /// Its instructions, the body of the file.
    pub system_prompt: String,
    /// A `provider:model` override.
    pub model: Option<String>,
    /// `user` or `project`.
    pub source: String,
    /// The definition file.
    pub path: String,
}

static FRONTMATTER: LazyLock<Option<regex::Regex>> =
    LazyLock::new(|| regex::Regex::new(r"(?s)\A---\s*\n(.*?)\n---\s*\n?(.*)\z").ok());

/// Python's `str.strip()` whitespace.
fn py_strip(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// A non-empty string field, stripped.
fn non_empty(value: Option<&Yaml>) -> Option<String> {
    match value {
        Some(Yaml::String(text)) => Some(py_strip(text).to_owned()).filter(|t| !t.is_empty()),
        _ => None,
    }
}

/// Python's `_parse_subagent_file`: the subagent a file defines, or `None`
/// (with a warning) when it cannot be read or its frontmatter is invalid.
/// `fallback_name` is used only when `name` is absent.
pub fn parse_subagent_file(
    file_path: &Path,
    fallback_name: Option<&str>,
) -> Option<SubagentMetadata> {
    let shown = file_path.display();
    let content = match std::fs::read(file_path).map(String::from_utf8) {
        Ok(Ok(content)) => content,
        Ok(Err(error)) => {
            tracing::warn!("Skipping subagent {shown}: could not read file ({error})");
            return None;
        }
        Err(error) => {
            tracing::warn!("Skipping subagent {shown}: could not read file ({error})");
            return None;
        }
    };
    let Some(captures) = FRONTMATTER.as_ref().and_then(|re| re.captures(&content)) else {
        tracing::warn!(
            "Skipping subagent {shown}: missing YAML frontmatter. The file must start with a \
             '---' delimited block containing at least 'description'."
        );
        return None;
    };
    let frontmatter = captures.get(1).map_or("", |m| m.as_str());
    let body = captures.get(2).map_or("", |m| m.as_str());
    let docs = match YamlLoader::load_from_str(frontmatter) {
        Ok(docs) => docs,
        Err(error) => {
            tracing::warn!("Skipping subagent {shown}: invalid YAML frontmatter ({error})");
            return None;
        }
    };
    let Some(Yaml::Hash(map)) = docs.into_iter().next() else {
        tracing::warn!(
            "Skipping subagent {shown}: frontmatter must be a mapping with a 'description' field."
        );
        return None;
    };
    let get = |key: &str| map.get(&Yaml::String(key.to_owned()));
    let has_name = get("name").is_some();
    let name = if has_name {
        non_empty(get("name"))
    } else {
        fallback_name.map(py_strip).filter(|n| !n.is_empty()).map(str::to_owned)
    };
    let description = non_empty(get("description"));
    let (model, model_valid) = match get("model") {
        None | Some(Yaml::Null) => (None, true),
        Some(Yaml::String(model)) => (Some(model.clone()), true),
        Some(_) => (None, false),
    };
    let (Some(name), Some(description), true) = (name.clone(), description.clone(), model_valid)
    else {
        let mut invalid = Vec::new();
        if name.is_none() {
            invalid.push("name (non-empty string required)");
        }
        if description.is_none() {
            invalid.push("description (non-empty string required)");
        }
        if !model_valid {
            invalid.push("model (string required when present)");
        }
        tracing::warn!(
            "Skipping subagent {shown}: invalid or missing frontmatter field(s): {}",
            invalid.join(", ")
        );
        return None;
    };
    if !has_name {
        tracing::debug!(
            "Subagent {shown}: 'name' omitted from frontmatter; using folder name {}.",
            crate::paths::py_repr(&name)
        );
    }
    Some(SubagentMetadata {
        name,
        description,
        system_prompt: py_strip(body).to_owned(),
        model,
        source: String::new(),
        path: file_path.to_string_lossy().into_owned(),
    })
}

/// Python's `_load_subagents_from_dir`: `agents_dir/{name}/AGENTS.md`, in
/// directory order, a later definition of a name replacing an earlier one.
pub fn load_subagents_from_dir(agents_dir: &Path, source: &str) -> Vec<SubagentMetadata> {
    let mut subagents: Vec<SubagentMetadata> = Vec::new();
    if !agents_dir.is_dir() {
        return subagents;
    }
    let Ok(entries) = std::fs::read_dir(agents_dir) else { return subagents };
    for entry in entries.flatten() {
        let entry = entry.path();
        if !entry.is_dir() {
            let markdown = entry
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("md"));
            if markdown {
                tracing::warn!(
                    "Ignoring {source} subagent file {}: subagents must be defined at \
                     {}/{{subagent-name}}/AGENTS.md, not as a file directly in the agents \
                     directory.",
                    entry.display(),
                    agents_dir.display()
                );
            }
            continue;
        }
        let file = entry.join("AGENTS.md");
        if !file.exists() {
            let mut stray: Vec<String> = std::fs::read_dir(&entry)
                .map(|items| {
                    items
                        .flatten()
                        .map(|i| i.file_name().to_string_lossy().into_owned())
                        .filter(|n| n.ends_with(".md"))
                        .collect()
                })
                .unwrap_or_default();
            if !stray.is_empty() {
                stray.sort();
                tracing::warn!(
                    "Ignoring {source} subagent folder {}: expected an AGENTS.md file but found \
                     {}. Rename the definition to AGENTS.md.",
                    entry.display(),
                    stray.join(", ")
                );
            }
            continue;
        }
        let folder = entry.file_name().map(|n| n.to_string_lossy().into_owned());
        let Some(mut subagent) = parse_subagent_file(&file, folder.as_deref()) else { continue };
        subagent.source = source.to_owned();
        if let Some(existing) = subagents.iter_mut().find(|s| s.name == subagent.name) {
            tracing::warn!(
                "Subagent name collision in {}: {} and {} both resolve to name={}. Using {}; \
                 give each subagent a unique folder or frontmatter 'name'.",
                agents_dir.display(),
                existing.path,
                subagent.path,
                crate::paths::py_repr(&subagent.name),
                subagent.path
            );
            *existing = subagent;
        } else {
            subagents.push(subagent);
        }
    }
    subagents
}

/// Python's `list_subagents`: the user's subagents, then the project's,
/// which replace user ones of the same name in place.
pub fn list_subagents(
    user_agents_dir: Option<&Path>,
    project_agents_dir: Option<&Path>,
) -> Vec<SubagentMetadata> {
    let mut all: Vec<SubagentMetadata> = Vec::new();
    let sources = [(user_agents_dir, "user"), (project_agents_dir, "project")];
    for (dir, source) in sources {
        let Some(dir) = dir else { continue };
        for subagent in load_subagents_from_dir(dir, source) {
            match all.iter_mut().find(|s| s.name == subagent.name) {
                Some(existing) => *existing = subagent,
                None => all.push(subagent),
            }
        }
    }
    all
}

/// Python's `get_project_agents_dir`: `.deepagents/agents` of the project.
pub fn project_agents_dir(project_root: Option<&Path>) -> Option<PathBuf> {
    project_root.map(|root| root.join(".deepagents").join("agents"))
}
