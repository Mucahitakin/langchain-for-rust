//! The skills that ship with the command line, Python's `built_in_skills`
//! package directory.
//!
//! Python reads them from its installed package; the port carries them in
//! the binary and writes them to `<profile>/.state/built_in_skills` the
//! first time they are needed (and again when a file changed), so the agent
//! can read them, and run their scripts, from the file system.

use std::path::{Path, PathBuf};

use crate::paths::Paths;

/// Files of the built-in skills, relative to the skills directory.
pub const BUILT_IN_SKILL_FILES: &[(&str, &str)] = &[
    (
        "deepagents-plugin-discovery/SKILL.md",
        include_str!("built_in_skills/deepagents-plugin-discovery/SKILL.md"),
    ),
    (
        "deepagents-thread-inspector/SKILL.md",
        include_str!("built_in_skills/deepagents-thread-inspector/SKILL.md"),
    ),
    (
        "deepagents-thread-inspector/scripts/inspect_sessions.py",
        include_str!("built_in_skills/deepagents-thread-inspector/scripts/inspect_sessions.py"),
    ),
    ("remember/SKILL.md", include_str!("built_in_skills/remember/SKILL.md")),
    ("skill-creator/SKILL.md", include_str!("built_in_skills/skill-creator/SKILL.md")),
    (
        "skill-creator/scripts/init_skill.py",
        include_str!("built_in_skills/skill-creator/scripts/init_skill.py"),
    ),
    (
        "skill-creator/scripts/quick_validate.py",
        include_str!("built_in_skills/skill-creator/scripts/quick_validate.py"),
    ),
];

/// Where the built-in skills live, Python's `get_built_in_skills_dir`.
pub fn built_in_skills_dir(paths: &Paths) -> PathBuf {
    paths.state_dir().join("built_in_skills")
}

/// [`built_in_skills_dir`] with the files written. A file that cannot be
/// written is left out (its skill then does not load).
pub fn ensure_built_in_skills(paths: &Paths) -> PathBuf {
    let dir = built_in_skills_dir(paths);
    write_files(&dir);
    dir
}

fn write_files(dir: &Path) {
    for (relative, content) in BUILT_IN_SKILL_FILES {
        let path = dir.join(relative);
        if std::fs::read(&path).is_ok_and(|current| current == content.as_bytes()) {
            continue;
        }
        if let Some(parent) = path.parent()
            && std::fs::create_dir_all(parent).is_err()
        {
            continue;
        }
        if let Err(error) = std::fs::write(&path, content) {
            tracing::warn!("Could not write built-in skill file {}: {error}", path.display());
        }
    }
}
