//! Where the command line keeps its files, Python's `deepagents_code._paths`.

use std::path::{Component, Path, PathBuf};

use crate::env::Env;

/// Selects the profile directory, Python's `DEEPAGENTS_HOME_ENV`.
pub const DEEPAGENTS_HOME_ENV: &str = "DEEPAGENTS_HOME";
/// Name of the default profile directory in the home directory.
pub const DEFAULT_PROFILE_DIR_NAME: &str = ".deepagents";
/// The default agent, Python's `DEFAULT_AGENT_NAME`.
pub const DEFAULT_AGENT_NAME: &str = "agent";
/// Directory names under the profile the application owns, Python's
/// `reserved_agent_dir_names`.
pub const RESERVED_AGENT_DIR_NAMES: [&str; 3] = ["bin", "plugins", "conversation_history"];

/// The profile and its files, Python's `ProfilePaths` with the parts of
/// `DeepAgentsPathSnapshot` the command line uses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Paths {
    /// The profile directory, `~/.deepagents` by default.
    pub root: PathBuf,
    /// Whether `DEEPAGENTS_HOME` was not set.
    pub uses_default_profile: bool,
    /// The user's home directory, if known.
    pub launch_home: Option<PathBuf>,
}

impl Paths {
    /// Resolves the profile from `DEEPAGENTS_HOME`, Python's
    /// `_resolve_profile_root`.
    ///
    /// # Errors
    ///
    /// Python's `DeepAgentsHomeError` messages.
    pub fn resolve(env: &Env) -> Result<Self, String> {
        let launch_home = env.home();
        let configured = env.get(DEEPAGENTS_HOME_ENV).filter(|v| !v.is_empty());
        let home_required = || -> Result<PathBuf, String> {
            let home = launch_home.clone().ok_or_else(|| {
                "Could not determine the home directory: set $HOME, or set DEEPAGENTS_HOME to an \
                 absolute profile path."
                    .to_owned()
            })?;
            if !home.is_absolute() {
                return Err(format!(
                    "Home directory is not absolute: {}. Set $HOME to an absolute path, or set \
                     DEEPAGENTS_HOME to an absolute profile path.",
                    home.display()
                ));
            }
            Ok(normalize(&home))
        };
        let (root, uses_default) = match configured {
            None => (home_required()?.join(DEFAULT_PROFILE_DIR_NAME), true),
            Some(value) if value.starts_with("~/") => {
                (normalize(&home_required()?.join(value[2..].trim_start_matches('/'))), false)
            }
            Some(value) if value.starts_with('~') => {
                return Err(
                    "Invalid DEEPAGENTS_HOME: only an absolute path or a leading '~/' path is \
                            supported; '~user' forms are not allowed."
                        .into(),
                );
            }
            Some(value) => {
                let path = Path::new(value);
                if !path.is_absolute() {
                    return Err(format!(
                        "Invalid DEEPAGENTS_HOME {}: use an absolute path or a path beginning with '~/'.",
                        py_repr(value)
                    ));
                }
                (normalize(path), false)
            }
        };
        let paths = Self { root, uses_default_profile: uses_default, launch_home };
        paths.check_root()?;
        Ok(paths)
    }

    /// A profile at this directory, for tests and embedding.
    pub fn at(root: impl Into<PathBuf>, launch_home: Option<PathBuf>) -> Self {
        Self { root: root.into(), uses_default_profile: false, launch_home }
    }

    /// Python's `_reject_degenerate_root`, without the permission checks.
    fn check_root(&self) -> Result<(), String> {
        let root = &self.root;
        let shown = py_repr(&root.display().to_string());
        if root.exists() && !root.is_dir() {
            return Err(format!("Invalid DEEPAGENTS_HOME {shown}: exists but is not a directory."));
        }
        if root.parent().is_none() {
            return Err(format!(
                "Invalid DEEPAGENTS_HOME {shown}: the filesystem root cannot be a profile. Use a \
                 dedicated directory."
            ));
        }
        if let Some(home) = &self.launch_home
            && same_directory(root, home)
        {
            return Err(format!(
                "Invalid DEEPAGENTS_HOME {shown}: the home directory itself cannot be a profile, \
                     because its '.env' would be loaded as trusted configuration. Use a subdirectory \
                     such as '~/.deepagents'."
            ));
        }
        Ok(())
    }

    /// `config.toml`.
    pub fn config_file(&self) -> PathBuf {
        self.root.join("config.toml")
    }

    /// `.state`.
    pub fn state_dir(&self) -> PathBuf {
        self.root.join(".state")
    }

    /// `.state/sessions.db`, the threads.
    pub fn sessions_file(&self) -> PathBuf {
        self.state_dir().join("sessions.db")
    }

    /// The directory of an agent, Python's `get_agent_dir`.
    ///
    /// # Errors
    ///
    /// When the name is not allowed.
    pub fn agent_dir(&self, name: &str) -> Result<PathBuf, String> {
        validate_agent_name(name)?;
        Ok(self.root.join(name))
    }

    /// The agent's `AGENTS.md`, Python's `get_user_agent_md_path`.
    ///
    /// # Errors
    ///
    /// When the name is not allowed.
    pub fn agent_md(&self, name: &str) -> Result<PathBuf, String> {
        Ok(self.agent_dir(name)?.join("AGENTS.md"))
    }

    /// The agent's skills, Python's `get_user_skills_dir`.
    ///
    /// # Errors
    ///
    /// When the name is not allowed.
    pub fn agent_skills_dir(&self, name: &str) -> Result<PathBuf, String> {
        Ok(self.agent_dir(name)?.join("skills"))
    }

    /// `~/.agents/skills`, Python's `get_user_agent_skills_dir`.
    pub fn user_agent_skills_dir(&self) -> Option<PathBuf> {
        self.launch_home.as_ref().map(|home| home.join(".agents").join("skills"))
    }

    /// `~/.claude/skills`, Python's `get_user_claude_skills_dir`.
    pub fn user_claude_skills_dir(&self) -> Option<PathBuf> {
        self.launch_home.as_ref().map(|home| home.join(".claude").join("skills"))
    }

    /// A path for display, Python's `DeepAgentsPathSnapshot.display`: under
    /// the default profile with a leading `~/.deepagents`.
    pub fn display(&self, path: &Path) -> String {
        if !self.uses_default_profile {
            return path.display().to_string();
        }
        match path.strip_prefix(&self.root) {
            Ok(relative) => {
                let base = Path::new("~").join(DEFAULT_PROFILE_DIR_NAME);
                if relative.as_os_str().is_empty() {
                    base.display().to_string()
                } else {
                    base.join(relative).display().to_string()
                }
            }
            Err(_) => path.display().to_string(),
        }
    }

    /// Names of the agents, sorted, Python's `get_available_agent_names`:
    /// directories with an `AGENTS.md` file that are not hidden, reserved,
    /// or links.
    pub fn available_agent_names(&self) -> Vec<String> {
        let Ok(entries) = std::fs::read_dir(&self.root) else { return Vec::new() };
        let mut names: Vec<String> = entries
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let name = entry.file_name().into_string().ok()?;
                if name.starts_with('.') || RESERVED_AGENT_DIR_NAMES.contains(&name.as_str()) {
                    return None;
                }
                let meta = std::fs::symlink_metadata(entry.path()).ok()?;
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return None;
                }
                let marker = std::fs::symlink_metadata(entry.path().join("AGENTS.md")).ok()?;
                (marker.is_file() && !marker.file_type().is_symlink()).then_some(name)
            })
            .collect();
        names.sort();
        names
    }
}

/// Checks an agent name, Python's `_validate_agent_name`.
///
/// # Errors
///
/// Python's messages for unsafe and reserved names.
pub fn validate_agent_name(name: &str) -> Result<(), String> {
    // Python's `[a-zA-Z0-9_\-\s]` with `re.fullmatch` on `str`: `\s` is
    // Unicode whitespace, letters and digits are ASCII only.
    let allowed = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c.is_whitespace();
    if name.is_empty() || name.trim().is_empty() || !name.chars().all(allowed) {
        return Err(format!(
            "Invalid agent name: {}. Agent names can only contain letters, numbers, hyphens, \
             underscores, and spaces.",
            py_repr(name)
        ));
    }
    if RESERVED_AGENT_DIR_NAMES.contains(&name) {
        return Err(format!(
            "Invalid agent name: {} is reserved for dcode's own state.",
            py_repr(name)
        ));
    }
    Ok(())
}

/// The project of a directory: the closest directory with `.git`, Python's
/// `find_project_root`.
pub fn find_project_root(start: &Path) -> Option<PathBuf> {
    let mut current = Some(start);
    while let Some(dir) = current {
        if dir.join(".git").exists() {
            return Some(dir.to_path_buf());
        }
        current = dir.parent();
    }
    None
}

/// The project's `AGENTS.md` files that exist, inside the project, Python's
/// `find_project_agent_md`: `.deepagents/AGENTS.md`, then `AGENTS.md`.
pub fn find_project_agent_md(project_root: &Path) -> Vec<PathBuf> {
    let root = project_root.canonicalize().unwrap_or_else(|_| project_root.to_path_buf());
    [root.join(".deepagents").join("AGENTS.md"), root.join("AGENTS.md")]
        .into_iter()
        .filter_map(|candidate| {
            let resolved = candidate.canonicalize().ok()?;
            resolved
                .starts_with(&root)
                .then(|| if resolved == candidate { candidate } else { resolved })
        })
        .collect()
}

/// A path without `.` and `..` parts, Python's `os.path.normpath` as used by
/// `_normalize_absolute`.
pub fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn same_directory(left: &Path, right: &Path) -> bool {
    match (left.canonicalize(), right.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => normalize(left) == normalize(right),
    }
}

/// Python's `repr` of a string.
pub fn py_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// The directory under which other Windows drives are reached by the file
/// tools: `D:\\x` is `/mnt/d/x`, as in WSL. The tools see the working
/// directory's drive as `/`, so another drive needs a route of its own.
pub const DRIVE_MOUNT: &str = "/mnt";

/// The Windows drive of a path, lowercased (`"d:"`), if it has one.
fn drive_of(path: &Path) -> Option<String> {
    path.components().find_map(|c| match c {
        Component::Prefix(prefix) => Some(prefix.as_os_str().to_string_lossy().to_lowercase()),
        _ => None,
    })
}

/// The route of a path on another drive than `cwd`: the tool directory
/// (`/mnt/d`) and the drive's root (`D:\\`). `None` on the same drive, or
/// for a prefix that is not a plain drive letter (UNC shares).
pub fn drive_route(path: &Path, cwd: &Path) -> Option<(String, PathBuf)> {
    let drive = drive_of(path)?;
    if Some(&drive) == drive_of(cwd).as_ref() {
        return None;
    }
    let letter = drive
        .strip_suffix(':')
        .filter(|l| l.len() == 1 && l.chars().all(|c| c.is_ascii_alphabetic()))?;
    Some((format!("{DRIVE_MOUNT}/{letter}"), PathBuf::from(format!("{}\\", drive.to_uppercase()))))
}

/// A host path as the path the file tools use with `virtual_mode=False`:
/// `/`-separated, without a Windows drive (the tools use the drive of the
/// working directory). A path on another drive is below its
/// [`drive_route`]; `None` when it has none (a UNC share).
pub fn host_tool_path(path: &Path, cwd: &Path) -> Option<String> {
    let mut out = String::new();
    if drive_of(path) != drive_of(cwd) {
        out = drive_route(path, cwd)?.0;
    }
    let base = out.len();
    for component in path.components() {
        match component {
            Component::Normal(part) => {
                out.push('/');
                out.push_str(&part.to_string_lossy());
            }
            Component::ParentDir => {
                if let Some(at) = out.rfind('/').filter(|at| *at >= base) {
                    out.truncate(at);
                }
            }
            _ => {}
        }
    }
    if out.is_empty() {
        out.push('/');
    }
    Some(out)
}
