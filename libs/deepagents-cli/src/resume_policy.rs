//! Thread-resume policy shared by the TUI and non-interactive mode, Python's
//! `resume_policy.py`.

use std::path::{Path, PathBuf};

use chrono::{DateTime, Duration, Utc};

use crate::configuration::{ConfigSources, PyValue, resolve_option};

/// The cutoff, the config source that set it, and whether it is rolling.
pub type ResumeCutoff = (DateTime<Utc>, String, bool);

/// How a thread's stored cwd compares with the current one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CwdMatch {
    /// The stored cwd is the current one.
    Match,
    /// Relative, malformed, or a directory that no longer exists.
    Unavailable,
    /// A real directory other than the current one.
    Mismatch(PathBuf),
}

/// Python's `resume_cutoff_explanation`.
pub fn resume_cutoff_explanation(source: &str) -> String {
    let owner = match source {
        "managed config" => "Your administrator set this policy through managed config",
        "config.toml" => "This policy was set in your config.toml",
        _ => "This policy was set by active configuration",
    };
    format!(
        "{owner} to keep older threads from restoring stale context after model or policy \
         changes."
    )
}

/// Python's `parse_duration_seconds` of a normalized duration (`7d`).
fn duration_seconds(text: &str) -> Option<i64> {
    let unit = text.chars().last()?;
    let count: i64 = text.get(..text.len() - 1)?.parse().ok()?;
    let per = match unit {
        's' => 1,
        'm' => 60,
        'h' => 3600,
        'd' => 86_400,
        'w' => 604_800,
        _ => return None,
    };
    count.checked_mul(per)
}

/// Python's `resume_cutoff`: the strictest configured cutoff.
pub fn resume_cutoff(sources: &ConfigSources<'_>) -> Option<ResumeCutoff> {
    let mut cutoffs: Vec<ResumeCutoff> = Vec::new();
    if let Some(resolved) = resolve_option(sources, "threads.resume_after") {
        let source = resolved.source();
        if let PyValue::Str(value) = &resolved.value
            && let Ok(at) = DateTime::parse_from_rfc3339(value)
        {
            cutoffs.push((at.with_timezone(&Utc), source, false));
        }
    }
    if let Some(resolved) = resolve_option(sources, "threads.max_resume_age") {
        let source = resolved.source();
        if let PyValue::Str(value) = &resolved.value
            && let Some(seconds) = duration_seconds(value)
        {
            let cutoff = Duration::try_seconds(seconds)
                .and_then(|age| Utc::now().checked_sub_signed(age))
                .unwrap_or(DateTime::<Utc>::MIN_UTC);
            cutoffs.push((cutoff, source, true));
        }
    }
    cutoffs.into_iter().max()
}

/// The newest `updated_at` of a thread, Python's `get_thread_updated_at`.
fn thread_updated_at(db: &Path, thread_id: &str) -> Option<String> {
    let conn = rusqlite::Connection::open(db).ok()?;
    conn.query_row(
        "SELECT MAX(json_extract(metadata, '$.updated_at')) FROM checkpoints WHERE thread_id = ?",
        [thread_id],
        |row| row.get::<_, Option<String>>(0),
    )
    .ok()
    .flatten()
    .filter(|v| !v.is_empty())
}

/// Python's `thread_resume_block`: why `policy` blocks resuming a thread.
pub fn thread_resume_block(
    db: &Path,
    thread_id: &str,
    policy: Option<&ResumeCutoff>,
) -> Option<String> {
    let (cutoff, source, rolling) = policy?;
    let explanation = resume_cutoff_explanation(source);
    let updated = thread_updated_at(db, thread_id)
        .and_then(|raw| crate::configuration::normalize_iso_datetime(&PyValue::Str(raw)))
        .and_then(|normalized| DateTime::parse_from_rfc3339(&normalized).ok());
    let Some(updated) = updated else {
        return Some(format!(
            "Thread {thread_id} cannot be resumed because its last-updated time could not be \
             verified.\n\n{explanation}"
        ));
    };
    if updated.with_timezone(&Utc) >= *cutoff {
        return None;
    }
    let reason = if *rolling {
        "it is older than the configured maximum age".to_owned()
    } else {
        format!("it was last updated before {}", cutoff.to_rfc3339())
    };
    Some(format!("Thread {thread_id} cannot be resumed because {reason}.\n\n{explanation}"))
}

/// The cwd a thread was last used in, Python's `get_thread_cwd`.
pub fn thread_cwd(db: &Path, thread_id: &str) -> Option<String> {
    let conn = rusqlite::Connection::open(db).ok()?;
    conn.query_row(
        "SELECT json_extract(metadata, '$.cwd') FROM checkpoints WHERE thread_id = ? AND \
         json_extract(metadata, '$.cwd') IS NOT NULL ORDER BY checkpoint_id DESC LIMIT 1",
        [thread_id],
        |row| row.get::<_, Option<String>>(0),
    )
    .ok()
    .flatten()
    .filter(|v| !v.is_empty())
}

/// Python's `classify_thread_cwd`.
pub fn classify_thread_cwd(raw: &str, current_cwd: &Path, home: Option<&Path>) -> CwdMatch {
    let target = match (raw.strip_prefix('~'), home) {
        (Some(rest), Some(home)) if rest.is_empty() || rest.starts_with(['/', '\\']) => {
            home.join(rest.trim_start_matches(['/', '\\']))
        }
        _ => PathBuf::from(raw),
    };
    if !target.is_absolute() || !target.is_dir() {
        return CwdMatch::Unavailable;
    }
    let resolve = |p: &Path| dunce_canonical(p).unwrap_or_else(|| p.to_path_buf());
    let (current, resolved) = (resolve(current_cwd), resolve(&target));
    if current == resolved { CwdMatch::Match } else { CwdMatch::Mismatch(resolved) }
}

fn dunce_canonical(path: &Path) -> Option<PathBuf> {
    let canonical = std::fs::canonicalize(path).ok()?;
    // Windows' verbatim prefix (`\\?\`) would never equal a plain path.
    let text = canonical.to_string_lossy();
    Some(match text.strip_prefix(r"\\?\") {
        Some(rest) if !rest.starts_with("UNC\\") => PathBuf::from(rest),
        _ => canonical,
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn explanations_and_durations_follow_python() {
        assert!(resume_cutoff_explanation("managed config").starts_with("Your administrator"));
        assert_eq!(duration_seconds("7d"), Some(604_800));
        let dir = std::env::temp_dir();
        assert_eq!(classify_thread_cwd("relative/dir", &dir, None), CwdMatch::Unavailable);
        assert_eq!(classify_thread_cwd(dir.to_str().unwrap(), &dir, None), CwdMatch::Match);
    }
}
