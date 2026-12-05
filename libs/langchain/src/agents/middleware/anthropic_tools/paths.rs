//! Checking the paths the model names.

/// The normal form of a path: parts separated by `/`, starting with `/`,
/// without `.` or empty parts. Rejects `..`, a leading `~`, encoded dots and
/// separators, control characters, and `:` (drive letters and Windows
/// streams), so that the result can be joined to a root directory safely.
pub(super) fn normalize(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Error: the path is empty".into());
    }
    let refuse = |why: &str| Err(format!("Error: the path {raw} is not allowed: {why}"));
    if trimmed.starts_with('~') {
        return refuse("it may not start with `~`");
    }
    if trimmed.chars().any(char::is_control) {
        return refuse("it contains control characters");
    }
    let lower = trimmed.to_ascii_lowercase();
    if ["%2e", "%2f", "%5c", "%00"].iter().any(|encoded| lower.contains(encoded)) {
        return refuse("it contains encoded dots or separators");
    }
    let mut parts = Vec::new();
    for part in trimmed.split(['/', '\\']) {
        match part {
            "" | "." => {}
            ".." => return refuse("it may not contain `..`"),
            part if part.contains(':') => return refuse("it may not contain `:`"),
            part => parts.push(part),
        }
    }
    Ok(format!("/{}", parts.join("/")))
}

/// Whether a normal path is `prefix` or below it.
pub(super) fn under(path: &str, prefix: &str) -> bool {
    prefix == "/"
        || path == prefix
        || path.strip_prefix(prefix).is_some_and(|rest| rest.starts_with('/'))
}

/// Checks a normal path against the allowed prefixes.
pub(super) fn allowed(path: &str, prefixes: &[String]) -> Result<(), String> {
    if prefixes.iter().any(|prefix| under(path, prefix)) {
        return Ok(());
    }
    Err(format!("Error: the path {path} is outside the allowed paths ({})", prefixes.join(", ")))
}

/// A child of a normal directory path.
pub(super) fn join(dir: &str, name: &str) -> String {
    if dir == "/" { format!("/{name}") } else { format!("{dir}/{name}") }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn paths_are_normalized_or_rejected() {
        assert_eq!(normalize("notes.md").unwrap(), "/notes.md");
        assert_eq!(normalize("/a//b/./c/").unwrap(), "/a/b/c");
        assert_eq!(normalize("\\a\\b").unwrap(), "/a/b");
        assert_eq!(normalize("/").unwrap(), "/");
        for bad in ["", "/a/../b", "..", "~/x", "/a/%2e%2e/b", "C:/x", "/a/b:c", "/a\0b", "/a\nb"] {
            assert!(normalize(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn prefixes_match_whole_parts() {
        let prefixes = vec!["/memories".to_owned()];
        assert!(allowed("/memories", &prefixes).is_ok());
        assert!(allowed("/memories/a", &prefixes).is_ok());
        assert!(allowed("/memories2", &prefixes).is_err());
        assert!(allowed("/other", &prefixes).is_err());
        assert!(allowed("/anything", &["/".to_owned()]).is_ok());
    }
}
