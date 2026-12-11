//! Python behaviours the skill and plugin modules rely on: `pathlib` path
//! strings, `Path.resolve()`, `os.path.expanduser`, `shutil.which`, `str()`
//! of `OSError`, and Rich's markup removal.

use std::path::{Component, Path, PathBuf};

use crate::env::Env;

/// `str(Path(raw))` on this platform: separators collapsed, `.` parts
/// dropped, no trailing separator, backslashes on Windows; `.` when empty.
pub fn pathlib_str(raw: &str) -> String {
    let sep = if cfg!(windows) { '\\' } else { '/' };
    let text = if cfg!(windows) { raw.replace('/', "\\") } else { raw.to_owned() };
    let (drive, rest) = split_drive(&text);
    let mut out = drive.to_owned();
    let rooted = rest.starts_with(sep);
    if rooted {
        out.push(sep);
    }
    let parts: Vec<&str> = rest.split(sep).filter(|p| !p.is_empty() && *p != ".").collect();
    out.push_str(&parts.join(&sep.to_string()));
    if out.is_empty() { ".".to_owned() } else { out }
}

/// The Windows drive (`C:` or `\\server\share`) and the rest.
fn split_drive(text: &str) -> (&str, &str) {
    if !cfg!(windows) {
        return ("", text);
    }
    let bytes = text.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
        return text.split_at(2);
    }
    if let Some(unc) = text.strip_prefix("\\\\") {
        let mut end = 2;
        let mut seen = 0;
        for (i, c) in unc.char_indices() {
            if c == '\\' {
                seen += 1;
                if seen == 2 {
                    end = 2 + i;
                    break;
                }
            }
            end = 2 + i + c.len_utf8();
        }
        return text.split_at(end);
    }
    ("", text)
}

/// `str()` of a path the way Python prints it: on Windows, forward slashes
/// become backslashes (`WindowsPath` normalizes them).
pub fn path_str(path: &Path) -> String {
    let text = path.display().to_string();
    if cfg!(windows) { pathlib_str(&text) } else { text }
}

/// `str(Path(path).parent)`.
pub fn parent_str(path: &str) -> String {
    let normalized = pathlib_str(path);
    let sep = if cfg!(windows) { '\\' } else { '/' };
    let (drive, rest) = split_drive(&normalized);
    let rooted = rest.starts_with(sep);
    match rest.rfind(sep) {
        Some(0) if rooted => format!("{drive}{sep}"),
        Some(at) => format!("{drive}{}", &rest[..at]),
        None if !drive.is_empty() => drive.to_owned(),
        None => ".".to_owned(),
    }
}

/// Drops the `\\?\` prefix `canonicalize` gives on Windows.
pub fn strip_verbatim(path: PathBuf) -> PathBuf {
    let text = path.to_string_lossy();
    if let Some(rest) = text.strip_prefix("\\\\?\\UNC\\") {
        return PathBuf::from(format!("\\\\{rest}"));
    }
    if let Some(rest) = text.strip_prefix("\\\\?\\") {
        return PathBuf::from(rest);
    }
    path
}

/// `Path(path).resolve()` (not strict), relative paths taken from `cwd`:
/// symlinks of the existing part followed, `..` applied, the rest kept.
pub fn resolve(path: &Path, cwd: &Path) -> PathBuf {
    let joined = if path.is_absolute() { path.to_path_buf() } else { cwd.join(path) };
    let mut out = PathBuf::new();
    let mut exists = true;
    for component in joined.components() {
        match component {
            Component::Prefix(_) | Component::RootDir => out.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(part) => {
                out.push(part);
                if exists {
                    match std::fs::canonicalize(&out) {
                        Ok(real) => out = strip_verbatim(real),
                        Err(_) => exists = false,
                    }
                }
            }
        }
    }
    out
}

/// `os.path.expanduser`: a leading `~` is the home directory.
pub fn expanduser(raw: &str, env: &Env) -> PathBuf {
    let rest = if raw == "~" {
        Some("")
    } else if let Some(rest) = raw.strip_prefix("~/") {
        Some(rest)
    } else if cfg!(windows) {
        raw.strip_prefix("~\\")
    } else {
        None
    };
    match (rest, env.home()) {
        (Some(""), Some(home)) => home,
        (Some(rest), Some(home)) => home.join(rest),
        _ => PathBuf::from(raw),
    }
}

/// `str(Path(raw).expanduser())`.
pub fn expanduser_str(raw: &str, env: &Env) -> String {
    pathlib_str(&expanduser(raw, env).display().to_string())
}

/// Whether `path` is `base` or below it, Python's `is_relative_to` (case
/// is ignored on Windows).
pub fn is_relative_to(path: &Path, base: &Path) -> bool {
    let norm = |p: &Path| -> Vec<String> {
        p.components()
            .filter(|c| !matches!(c, Component::CurDir))
            .map(|c| {
                let text = c.as_os_str().to_string_lossy().into_owned();
                if cfg!(windows) { text.to_lowercase() } else { text }
            })
            .collect()
    };
    let (path, base) = (norm(path), norm(base));
    path.len() >= base.len() && path[..base.len()] == base[..]
}

/// Whether two paths are equal as Python compares them.
pub fn same_path(a: &Path, b: &Path) -> bool {
    is_relative_to(a, b) && is_relative_to(b, a)
}

/// `shutil.which(name)` on the snapshot's `PATH`.
pub fn which(name: &str, env: &Env) -> Option<PathBuf> {
    let path = env.get("PATH")?;
    let sep = if cfg!(windows) { ';' } else { ':' };
    let exts: Vec<String> = if cfg!(windows) {
        let raw = env.get("PATHEXT").unwrap_or(".COM;.EXE;.BAT;.CMD");
        let mut exts: Vec<String> =
            raw.split(';').filter(|e| !e.is_empty()).map(str::to_lowercase).collect();
        if exts.is_empty() {
            exts.push(".exe".into());
        }
        exts
    } else {
        Vec::new()
    };
    for dir in path.split(sep).filter(|d| !d.is_empty()) {
        let base = Path::new(dir).join(name);
        if cfg!(windows) {
            let lower = name.to_lowercase();
            if exts.iter().any(|e| lower.ends_with(e.as_str())) && base.is_file() {
                return Some(base);
            }
            for ext in &exts {
                let candidate = Path::new(dir).join(format!("{name}{ext}"));
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        } else if is_executable(&base) {
            return Some(base);
        }
    }
    None
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}

/// `str()` of the `OSError` Python raises for `err` on `path`.
pub fn py_os_error(err: &std::io::Error, path: &Path) -> String {
    let filename = crate::paths::py_repr(&path_str(path));
    let (errno, text) = match err.kind() {
        std::io::ErrorKind::NotFound => (2, "No such file or directory"),
        std::io::ErrorKind::PermissionDenied => (13, "Permission denied"),
        std::io::ErrorKind::AlreadyExists => (17, "File exists"),
        std::io::ErrorKind::NotADirectory => (20, "Not a directory"),
        std::io::ErrorKind::IsADirectory => {
            if cfg!(windows) {
                (13, "Permission denied")
            } else {
                (21, "Is a directory")
            }
        }
        std::io::ErrorKind::DirectoryNotEmpty => (39, "Directory not empty"),
        _ => return format!("{err}: {filename}"),
    };
    format!("[Errno {errno}] {text}: {filename}")
}

/// Rich's markup rendering as plain text: `[style]` tags removed, escaped
/// `\[` kept as `[`.
pub fn render_plain(markup: &str) -> String {
    let chars: Vec<char> = markup.chars().collect();
    let mut out = String::with_capacity(markup.len());
    let mut i = 0;
    while i < chars.len() {
        // Find a tag: backslashes, then `[` + [a-z#/@] + non-`[` chars + `]`.
        let start = i;
        let mut j = i;
        while j < chars.len() && chars[j] == '\\' {
            j += 1;
        }
        if j < chars.len()
            && chars[j] == '['
            && j + 1 < chars.len()
            && matches!(chars[j + 1], 'a'..='z' | '#' | '/' | '@')
        {
            let mut k = j + 1;
            while k < chars.len() && chars[k] != '[' && chars[k] != ']' {
                k += 1;
            }
            if k < chars.len() && chars[k] == ']' {
                let escapes = j - start;
                let backslashes = escapes / 2;
                out.extend(std::iter::repeat_n('\\', backslashes));
                if escapes % 2 == 1 {
                    out.extend(&chars[j..=k]);
                }
                i = k + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// `datetime.now(UTC).isoformat()`.
pub fn utc_now_iso() -> String {
    let now = chrono::Utc::now();
    let micros = now.timestamp_subsec_micros();
    if micros == 0 {
        now.format("%Y-%m-%dT%H:%M:%S+00:00").to_string()
    } else {
        format!("{}.{micros:06}+00:00", now.format("%Y-%m-%dT%H:%M:%S"))
    }
}

/// Writes `text` to `path` through a temporary file in the same directory,
/// as Python's `mkstemp` + `Path.replace`.
///
/// # Errors
///
/// When the file cannot be written or moved into place.
pub fn atomic_write(path: &Path, prefix: &str, text: &str) -> std::io::Result<()> {
    use std::io::Write;
    let dir = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!("{prefix}{}.tmp", random_suffix()));
    let result = (|| {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// Eight random-looking lowercase characters, as `tempfile` names use.
pub fn random_suffix() -> String {
    const CHARS: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789_";
    let seed = uuid::Uuid::now_v7().as_u128() ^ u128::from(std::process::id());
    let mut value = seed.rotate_left(41) ^ seed;
    let mut out = String::with_capacity(8);
    for _ in 0..8 {
        let index = usize::try_from(value % CHARS.len() as u128).unwrap_or(0);
        out.push(char::from(CHARS[index]));
        value /= CHARS.len() as u128;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_markup() {
        assert_eq!(render_plain("[bold red]Error:[/bold red] x"), "Error: x");
        assert_eq!(render_plain("[TODO: x] [link](y)"), "[TODO: x] (y)");
        assert_eq!(render_plain("\\[bold]x"), "[bold]x");
        assert_eq!(render_plain("a [b"), "a [b");
    }

    #[test]
    fn pathlib_strings() {
        if cfg!(windows) {
            assert_eq!(pathlib_str("C:/a//b/./c/"), "C:\\a\\b\\c");
            assert_eq!(parent_str("C:/a/b/SKILL.md"), "C:\\a\\b");
        } else {
            assert_eq!(pathlib_str("/a//b/./c/"), "/a/b/c");
            assert_eq!(parent_str("/a/b/SKILL.md"), "/a/b");
            assert_eq!(parent_str("/SKILL.md"), "/");
        }
        assert_eq!(pathlib_str("./"), ".");
        assert_eq!(parent_str("SKILL.md"), ".");
    }
}
