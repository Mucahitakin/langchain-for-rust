//! Finding skills on this machine, Python's `skills/load.py` with the SDK's
//! `_list_skills` over a `FilesystemBackend(virtual_mode=False)`, the plugin
//! walker of `plugins/adapters/skills_middleware.py`, and `skills/merge.py`.

use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use serde_json::{Map, Value, json};

use super::util::{is_relative_to, path_str, resolve};

/// A skill with where it came from, Python's `ExtendedSkillMetadata`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtendedSkill {
    /// The name; plugin skills are `plugin_id:sub:name`.
    pub name: String,
    /// What it does.
    pub description: String,
    /// Its `SKILL.md`, as the SDK spells it (`/`-separated).
    pub path: String,
    /// `metadata`, in file order.
    pub metadata: Vec<(String, String)>,
    /// `license`.
    pub license: Option<String>,
    /// `compatibility`.
    pub compatibility: Option<String>,
    /// `allowed-tools`.
    pub allowed_tools: Vec<String>,
    /// `built-in`, `plugin`, `user`, `project` or `claude (experimental)`.
    pub source: String,
}

impl ExtendedSkill {
    /// `dict(skill)` as JSON, in Python's key order.
    pub fn to_json(&self) -> Value {
        let mut metadata = Map::new();
        for (k, v) in &self.metadata {
            metadata.insert(k.clone(), Value::String(v.clone()));
        }
        json!({
            "name": self.name,
            "description": self.description,
            "path": self.path,
            "metadata": metadata,
            "license": self.license,
            "compatibility": self.compatibility,
            "allowed_tools": self.allowed_tools,
            "source": self.source,
        })
    }

    /// The SDK's skill.
    pub fn to_sdk(&self) -> deepagents::middleware::Skill {
        deepagents::middleware::Skill {
            name: self.name.clone(),
            description: self.description.clone(),
            path: self.path.clone(),
            metadata: self.metadata.iter().cloned().collect(),
            license: self.license.clone(),
            compatibility: self.compatibility.clone(),
            allowed_tools: self.allowed_tools.clone(),
        }
    }
}

/// The directories of [`list_skills`], lowest precedence first.
#[derive(Debug, Clone, Default)]
pub struct SkillDirs {
    /// `<package>/built_in_skills/`.
    pub built_in: Option<PathBuf>,
    /// Plugin skill directories with their namespace (the plugin id).
    pub plugins: Vec<(PathBuf, String)>,
    /// `~/.deepagents/{agent}/skills/`.
    pub user: Option<PathBuf>,
    /// `~/.agents/skills/`.
    pub user_agent: Option<PathBuf>,
    /// `.deepagents/skills/`.
    pub project: Option<PathBuf>,
    /// `.agents/skills/`.
    pub project_agent: Option<PathBuf>,
    /// `~/.claude/skills/` (experimental).
    pub user_claude: Option<PathBuf>,
    /// `.claude/skills/` (experimental).
    pub project_claude: Option<PathBuf>,
}

/// Python's `list_skills`: skills of every directory, a later one replacing
/// a skill of the same name.
pub fn list_skills(dirs: &SkillDirs, cwd: &Path) -> Vec<ExtendedSkill> {
    let mut sources: Vec<(Option<&PathBuf>, &str, Option<&str>)> =
        vec![(dirs.built_in.as_ref(), "built-in", None)];
    for (path, namespace) in &dirs.plugins {
        sources.push((Some(path), "plugin", Some(namespace)));
    }
    sources.extend([
        (dirs.user.as_ref(), "user", None),
        (dirs.user_agent.as_ref(), "user", None),
        (dirs.project.as_ref(), "project", None),
        (dirs.project_agent.as_ref(), "project", None),
        (dirs.user_claude.as_ref(), "claude (experimental)", None),
        (dirs.project_claude.as_ref(), "claude (experimental)", None),
    ]);
    let mut all: Vec<ExtendedSkill> = Vec::new();
    for (dir, label, namespace) in sources {
        let Some(dir) = dir.filter(|d| d.exists()) else { continue };
        let found = match namespace {
            Some(namespace) => {
                let root = path_str(&resolve(dir, cwd));
                load_namespaced_skills(&root, namespace, cwd, &mut Vec::new())
            }
            None => list_source(".", &resolve(dir, cwd)).0,
        };
        for mut skill in found {
            skill.source = label.to_owned();
            if label == "built-in" {
                let version = crate::cli::VERSION.to_owned();
                match skill.metadata.iter_mut().find(|(k, _)| k == "deepagents-code-version") {
                    Some(slot) => slot.1 = version,
                    None => skill.metadata.push(("deepagents-code-version".into(), version)),
                }
            }
            merge_skill(&mut all, skill);
        }
    }
    all
}

/// Python's `merge_skill`: replaces a skill of the same name in place, or
/// adds it.
pub fn merge_skill(merged: &mut Vec<ExtendedSkill>, skill: ExtendedSkill) {
    match merged.iter_mut().find(|s| s.name == skill.name) {
        Some(slot) => {
            tracing::debug!(
                "Skill {} override: {} replaced by {}",
                crate::paths::py_repr(&skill.name),
                slot.path,
                skill.path
            );
            *slot = skill;
        }
        None => merged.push(skill),
    }
}

/// `to_posix_path` then `str(PurePosixPath(...))`.
pub fn posix_path(path: &str) -> String {
    let text = path.replace('\\', "/");
    let leading = if text.starts_with("//") && !text.starts_with("///") {
        "//"
    } else if text.starts_with('/') {
        "/"
    } else {
        ""
    };
    let parts: Vec<&str> = text.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    let joined = format!("{leading}{}", parts.join("/"));
    if joined.is_empty() { ".".into() } else { joined }
}

/// `PurePosixPath(to_posix_path(path)).name`.
fn posix_name(path: &str) -> String {
    let posix = posix_path(path);
    if posix == "." {
        return String::new();
    }
    posix.rsplit('/').next().unwrap_or_default().to_owned()
}

/// `str(PurePosixPath(to_posix_path(dir)) / "SKILL.md")`.
pub fn skill_md_path(dir: &str) -> String {
    let posix = posix_path(dir);
    if posix == "." {
        "SKILL.md".into()
    } else if posix.ends_with('/') {
        format!("{posix}SKILL.md")
    } else {
        format!("{posix}/SKILL.md")
    }
}

/// One entry of `FilesystemBackend.ls`.
struct Entry {
    path: String,
    is_dir: bool,
}

/// `FilesystemBackend(virtual_mode=False).ls`: children of `dir` with
/// absolute paths (directories end in `/`), sorted; or the error.
fn ls(source: &str, dir: &Path) -> Result<Vec<Entry>, String> {
    if !dir.exists() {
        return Err(format!("Path '{source}': path_not_found"));
    }
    if !dir.is_dir() {
        return Err(format!("Path '{source}': not_a_directory"));
    }
    let reader = std::fs::read_dir(dir).map_err(|e| {
        format!("Listing of '{source}' aborted: {}", super::util::py_os_error(&e, dir))
    })?;
    let base = path_str(dir);
    let sep = if cfg!(windows) { "\\" } else { "/" };
    let mut entries = Vec::new();
    for child in reader.filter_map(Result::ok) {
        let path = child.path();
        let name = child.file_name().to_string_lossy().into_owned();
        let abs = if base.ends_with(sep) {
            format!("{base}{name}")
        } else {
            format!("{base}{sep}{name}")
        };
        if path.is_file() {
            entries.push(Entry { path: abs, is_dir: false });
        } else if path.is_dir() {
            entries.push(Entry { path: format!("{abs}/"), is_dir: true });
        }
    }
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(entries)
}

/// The SDK's `_list_skills_with_errors(backend, source)` with `source`
/// found at `dir` on this machine: the skills and the source's error.
pub fn list_source(source: &str, dir: &Path) -> (Vec<ExtendedSkill>, Option<String>) {
    let (entries, error) = match ls(source, dir) {
        Ok(entries) => (entries, None),
        Err(error) => {
            let message = format!("Cannot load skills from '{source}': {error}");
            tracing::warn!("{message}");
            (Vec::new(), Some(message))
        }
    };
    let is_skill = entries.iter().any(|e| !e.is_dir && posix_name(&e.path) == "SKILL.md");
    let skill_dirs: Vec<(String, PathBuf)> = if is_skill {
        vec![(source.to_owned(), dir.to_path_buf())]
    } else {
        entries
            .iter()
            .filter(|e| e.is_dir)
            .map(|e| (e.path.clone(), PathBuf::from(e.path.trim_end_matches('/'))))
            .collect()
    };
    let skills = skill_dirs
        .iter()
        .filter_map(|(dir_text, host)| {
            read_skill(&skill_md_path(dir_text), &posix_name(dir_text), &host.join("SKILL.md"))
        })
        .collect();
    (skills, error)
}

/// The SDK's `_skill_metadata_from_response` for a `SKILL.md` on this
/// machine.
fn read_skill(skill_md: &str, directory_name: &str, host: &Path) -> Option<ExtendedSkill> {
    let meta = std::fs::symlink_metadata(host).ok()?;
    if cfg!(unix) && meta.file_type().is_symlink() {
        // `O_NOFOLLOW` refuses the link.
        tracing::warn!("Cannot load SKILL.md at {skill_md}: invalid_path; skipping");
        return None;
    }
    if host.is_dir() {
        tracing::warn!("Cannot load SKILL.md at {skill_md}: is_directory; skipping");
        return None;
    }
    if !host.is_file() {
        return None;
    }
    let bytes = match std::fs::read(host) {
        Ok(bytes) => bytes,
        Err(error) => {
            tracing::warn!("Cannot load SKILL.md at {skill_md}: {error}; skipping");
            return None;
        }
    };
    let content = match String::from_utf8(bytes) {
        Ok(content) => content,
        Err(error) => {
            tracing::warn!("Error decoding {skill_md}: {error}");
            return None;
        }
    };
    let Some(skill) =
        deepagents::middleware::parse_skill_metadata(&content, skill_md, directory_name)
    else {
        tracing::warn!("Skill at {skill_md} failed metadata parse or name validation; skipping");
        return None;
    };
    let metadata = ordered_metadata(&content, skill.metadata);
    Some(ExtendedSkill {
        name: skill.name,
        description: skill.description,
        path: skill.path,
        metadata,
        license: skill.license,
        compatibility: skill.compatibility,
        allowed_tools: skill.allowed_tools,
        source: String::new(),
    })
}

static FRONTMATTER: LazyLock<Option<regex::Regex>> =
    LazyLock::new(|| regex::Regex::new(r"(?s)\A---\s*\n(.*?)\n---\s*\n").ok());

/// The metadata in the order of the file, as Python's dict keeps it.
fn ordered_metadata(
    content: &str,
    metadata: std::collections::BTreeMap<String, String>,
) -> Vec<(String, String)> {
    let mut remaining = metadata;
    let mut ordered = Vec::new();
    let frontmatter = FRONTMATTER
        .as_ref()
        .and_then(|re| re.captures(content))
        .and_then(|caps| caps.get(1).map(|m| m.as_str().to_owned()));
    if let Some(text) = frontmatter
        && let Ok(docs) = yaml_rust2::YamlLoader::load_from_str(&text)
        && let Some(yaml_rust2::Yaml::Hash(map)) = docs.first().map(|d| &d["metadata"])
    {
        for key in map.keys() {
            let key = match key {
                yaml_rust2::Yaml::String(s) | yaml_rust2::Yaml::Real(s) => s.clone(),
                yaml_rust2::Yaml::Integer(i) => i.to_string(),
                yaml_rust2::Yaml::Boolean(true) => "True".into(),
                yaml_rust2::Yaml::Boolean(false) => "False".into(),
                yaml_rust2::Yaml::Null => "None".into(),
                _ => continue,
            };
            if let Some(value) = remaining.remove(&key) {
                ordered.push((key, value));
            }
        }
    }
    ordered.extend(remaining);
    ordered
}

/// Python's `discover_skill_dirs`: directories under `source` that hold a
/// `SKILL.md`, with the directory names between (depth first, as Python's
/// stack visits them).
pub fn discover_skill_dirs(
    source: &str,
    cwd: &Path,
    errors: &mut Vec<String>,
) -> Vec<(String, Vec<String>)> {
    let root = resolve(Path::new(source), cwd);
    let mut found = Vec::new();
    let mut visited: Vec<PathBuf> = Vec::new();
    let mut stack: Vec<(PathBuf, Vec<String>)> = vec![(root.clone(), Vec::new())];
    while let Some((current, segments)) = stack.pop() {
        let resolved = resolve(&current, cwd);
        if !is_relative_to(&resolved, &root)
            || visited.iter().any(|v| super::util::same_path(v, &resolved))
        {
            continue;
        }
        visited.push(resolved.clone());
        let text = path_str(&resolved);
        let entries = match ls(&text, &resolved) {
            Ok(entries) => entries,
            Err(error) => {
                errors.push(format!("Cannot load skills from '{text}': {error}"));
                Vec::new()
            }
        };
        let root_posix = posix_path(&text);
        let has_skill = entries.iter().any(|e| {
            let posix = posix_path(&e.path);
            posix_name(&e.path) == "SKILL.md"
                && posix.rsplit_once('/').map(|(parent, _)| parent) == Some(root_posix.as_str())
        });
        if has_skill {
            let mut parents = segments.clone();
            parents.pop();
            found.push((text, parents));
            continue;
        }
        for entry in entries.iter().filter(|e| e.is_dir) {
            if posix_path(&entry.path) == root_posix {
                continue;
            }
            let mut next = segments.clone();
            next.push(posix_name(&entry.path));
            stack.push((PathBuf::from(entry.path.trim_end_matches('/')), next));
        }
    }
    found
}

/// Python's `namespaced_skill_name`.
pub fn namespaced_skill_name(namespace: &str, name: &str, subfolders: &[String]) -> String {
    let mut parts = vec![namespace.to_owned()];
    parts.extend(subfolders.iter().cloned());
    parts.push(name.to_owned());
    parts.join(":").to_lowercase()
}

/// Python's `load_namespaced_skills`.
pub fn load_namespaced_skills(
    source: &str,
    namespace: &str,
    cwd: &Path,
    errors: &mut Vec<String>,
) -> Vec<ExtendedSkill> {
    discover_skill_dirs(source, cwd, errors)
        .into_iter()
        .filter_map(|(dir, segments)| {
            let md = skill_md_path(&dir);
            let mut skill = read_skill(&md, &posix_name(&dir), &Path::new(&dir).join("SKILL.md"))?;
            skill.name = namespaced_skill_name(namespace, &skill.name, &segments);
            Some(skill)
        })
        .collect()
}

/// Why [`load_skill_content`] did not read a skill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContentError {
    /// Python's `PermissionError`: outside every allowed root.
    Outside(String),
}

/// Python's `load_skill_content`: the whole `SKILL.md`, `Ok(None)` when it
/// cannot be read.
///
/// # Errors
///
/// [`ContentError::Outside`] when roots are given and the resolved path is
/// below none of them.
pub fn load_skill_content(
    skill_path: &str,
    allowed_roots: &[PathBuf],
    cwd: &Path,
    config_display: &str,
) -> Result<Option<String>, ContentError> {
    let path = resolve(Path::new(skill_path), cwd);
    if !allowed_roots.is_empty() && !allowed_roots.iter().any(|root| is_relative_to(&path, root)) {
        tracing::warn!("Skill path {skill_path} is outside all allowed roots, refusing to read");
        return Err(ContentError::Outside(format!(
            "Skill path {skill_path} resolves outside all allowed skill directories. If this is a \
             symlink, add the target directory to DEEPAGENTS_CODE_EXTRA_SKILLS_DIRS or \
             [skills].extra_allowed_dirs in {config_display}."
        )));
    }
    match std::fs::read(&path).map(String::from_utf8) {
        Ok(Ok(text)) => Ok(Some(text)),
        _ => {
            tracing::warn!("Could not read skill content from {skill_path}");
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn posix_paths() {
        assert_eq!(posix_path("C:\\a\\b/"), "C:/a/b");
        assert_eq!(skill_md_path("."), "SKILL.md");
        assert_eq!(skill_md_path("/a/b/"), "/a/b/SKILL.md");
        assert_eq!(posix_name("/a/b/"), "b");
        assert_eq!(namespaced_skill_name("P@M", "Rev", &["Sub".into()]), "p@m:sub:rev");
    }
}
