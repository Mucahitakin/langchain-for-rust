//! Path safety and size limits of read-only repository inspection, Python's
//! `_repository_bounds`, shared by the rubric grader's tools and the goal
//! criteria agent.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use base64::Engine as _;
use deepagents::Backend;
use deepagents::backends::Run;
use serde_json::{Map, Value, json};

use crate::output::py_dumps;
use crate::paths::py_repr;

/// Python's `REPOSITORY_TOOL_CALL_LIMIT`.
pub const REPOSITORY_TOOL_CALL_LIMIT: usize = 25;
/// Python's `REPOSITORY_READ_LINE_LIMIT`.
pub const REPOSITORY_READ_LINE_LIMIT: i64 = 120;
/// Python's `REPOSITORY_READ_BYTE_LIMIT`.
pub const REPOSITORY_READ_BYTE_LIMIT: u64 = 256_000;
/// Python's `REPOSITORY_DIRECTORY_ENTRY_LIMIT`.
pub const REPOSITORY_DIRECTORY_ENTRY_LIMIT: usize = 200;
/// Python's `REPOSITORY_GLOB_MATCH_LIMIT`.
pub const REPOSITORY_GLOB_MATCH_LIMIT: usize = 200;
/// Python's `REPOSITORY_GREP_MATCH_LIMIT`.
pub const REPOSITORY_GREP_MATCH_LIMIT: i64 = 100;
/// Python's `REPOSITORY_TOOL_RESULT_LIMIT`.
pub const REPOSITORY_TOOL_RESULT_LIMIT: usize = 12_000;
/// Python's `REPOSITORY_TOOL_NAMES`.
pub const REPOSITORY_TOOL_NAMES: [&str; 4] = ["ls", "read_file", "glob", "grep"];
/// Python's `REPOSITORY_PATH_RESULT_PREFIX`.
pub const REPOSITORY_PATH_RESULT_PREFIX: &str = "__DEEPAGENTS_REPOSITORY_PATH__";
/// Python's `REPOSITORY_PATH_ERROR`.
pub const REPOSITORY_PATH_ERROR: &str = "Repository path is unavailable.";
/// Python's `REPOSITORY_UNAVAILABLE_ERROR`.
pub const REPOSITORY_UNAVAILABLE_ERROR: &str =
    "Repository is temporarily unavailable; the path could not be verified.";
/// Python's `REPOSITORY_SIZE_ERROR`.
pub const REPOSITORY_SIZE_ERROR: &str = "Repository file exceeds the size limit.";
/// Python's `REPOSITORY_LISTING_ERROR`.
pub const REPOSITORY_LISTING_ERROR: &str = "Repository directory exceeds the listing limit.";
/// Python's `REPOSITORY_READ_ONLY_ERROR`.
pub const REPOSITORY_READ_ONLY_ERROR: &str = "Repository inspection is limited to read-only tools.";

/// Python's `PurePosixPath(path).parts` without the root, and whether it
/// had one.
fn posix_parts(path: &str) -> (bool, Vec<&str>) {
    let rooted = path.starts_with('/');
    (rooted, path.split('/').filter(|p| !p.is_empty() && *p != ".").collect())
}

/// Python's `str(PurePosixPath(path))`.
pub fn posix_str(path: &str) -> String {
    let (rooted, parts) = posix_parts(path);
    let joined = parts.join("/");
    match (rooted, joined.is_empty()) {
        (true, _) => format!("/{joined}"),
        (false, true) => ".".to_owned(),
        (false, false) => joined,
    }
}

/// Python's `str(PurePosixPath(path).parent)`.
fn posix_parent(path: &str) -> String {
    let (rooted, mut parts) = posix_parts(path);
    parts.pop();
    let joined = parts.join("/");
    match (rooted, joined.is_empty()) {
        (true, _) => format!("/{joined}"),
        (false, true) => ".".to_owned(),
        (false, false) => joined,
    }
}

/// A local working directory the repository backend reads, for the
/// canonical (link-resolving) containment check Python makes for a
/// `FilesystemBackend`.
#[derive(Debug, Clone)]
pub struct LocalRepository {
    /// The backend's root directory.
    pub dir: PathBuf,
    /// Whether backend paths are below `dir` (Python's `virtual_mode`).
    pub virtual_mode: bool,
}

/// Python's `Path.resolve(strict=False)`: links of the existing part
/// resolved, `..` of the rest applied.
fn resolve_lenient(path: &Path) -> PathBuf {
    let mut existing = path.to_path_buf();
    let mut rest: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if let Ok(canonical) = dunce::canonicalize(&existing) {
            let mut out = canonical;
            for part in rest.iter().rev() {
                if part == ".." {
                    out.pop();
                } else if part != "." {
                    out.push(part);
                }
            }
            return out;
        }
        match (existing.file_name().map(std::ffi::OsStr::to_os_string), existing.parent()) {
            (Some(name), Some(parent)) => {
                rest.push(name);
                existing = parent.to_path_buf();
            }
            _ => return path.to_path_buf(),
        }
    }
}

/// Python's `RepositoryBounds`.
#[derive(Clone)]
pub struct RepositoryBounds {
    backend: Arc<dyn Backend>,
    root: String,
    local: Option<LocalRepository>,
    local_root: Option<PathBuf>,
}

impl RepositoryBounds {
    /// Bounds rooted at an absolute backend path. Give `local` when the
    /// backend is a local `FilesystemBackend`; a sandbox backend is checked
    /// with a command, any other backend lexically only.
    ///
    /// # Errors
    ///
    /// Python's `ValueError` when `root` is not an absolute contained path.
    pub fn new(
        backend: Arc<dyn Backend>,
        root: &str,
        local: Option<LocalRepository>,
    ) -> Result<Self, String> {
        let normalized = root.replace('\\', "/");
        let (_, parts) = posix_parts(&normalized);
        if !normalized.starts_with('/') || parts.contains(&"..") || root.contains('~') {
            return Err(format!(
                "Repository root must be an absolute contained path: {}",
                py_repr(root)
            ));
        }
        let root = posix_str(&normalized);
        let local = if backend.as_sandbox().is_some() { None } else { local };
        let local_root = local.as_ref().map(|local| Self::resolve_local(local, &root));
        Ok(Self { backend, root, local, local_root })
    }

    /// The path that bounds repository reads.
    pub fn root(&self) -> &str {
        &self.root
    }

    fn resolve_local(local: &LocalRepository, raw: &str) -> PathBuf {
        if local.virtual_mode {
            resolve_lenient(&local.dir.join(raw.trim_start_matches('/')))
        } else {
            resolve_lenient(Path::new(raw))
        }
    }

    /// Python's `safe_path`.
    pub fn safe_path(&self, raw_path: &str) -> bool {
        let normalized = raw_path.replace('\\', "/");
        let (_, parts) = posix_parts(&normalized);
        let (_, root) = posix_parts(&self.root);
        raw_path.starts_with('/')
            && !parts.contains(&"..")
            && !raw_path.contains('~')
            && (root.is_empty() || parts.starts_with(&root))
    }

    /// Python's `safe_pattern`.
    pub fn safe_pattern(pattern: &str) -> bool {
        let normalized = pattern.replace('\\', "/");
        let (_, parts) = posix_parts(&normalized);
        !parts.contains(&"..") && !pattern.contains('~')
    }

    fn containment_command(&self, raw_path: &str) -> String {
        let payload = py_dumps(&json!([self.root, raw_path]));
        let payload = base64::engine::general_purpose::STANDARD.encode(payload.as_bytes());
        format!(
            "python3 -c \"import base64,json,os;values=json.loads(base64.b64decode('{payload}'));\
             root=os.path.realpath(values[0]);path=os.path.realpath(values[1]);\
             contained=os.path.commonpath([root,path])==root;\
             print('{REPOSITORY_PATH_RESULT_PREFIX}'+str(int(contained)))\""
        )
    }

    /// Python's `asandbox_contains`.
    pub async fn contains(&self, raw_path: &str) -> bool {
        if let Some(sandbox) = self.backend.as_sandbox() {
            return match sandbox.execute(&self.containment_command(raw_path), None).await {
                Ok(result) => {
                    result.exit_code.is_none_or(|code| code == 0)
                        && result
                            .output
                            .lines()
                            .any(|line| line == format!("{REPOSITORY_PATH_RESULT_PREFIX}1"))
                }
                Err(error) => {
                    tracing::warning_log(&error.to_string());
                    false
                }
            };
        }
        let (Some(local), Some(root)) = (&self.local, &self.local_root) else { return true };
        let resolved = Self::resolve_local(local, raw_path);
        resolved == *root || resolved.starts_with(root)
    }

    fn validate_search_paths(&self, name: &str, args: &Map<String, Value>) -> Option<&'static str> {
        match args.get("path") {
            None | Some(Value::Null) => {}
            Some(Value::String(path)) if self.safe_path(path) => {}
            Some(_) => return Some(REPOSITORY_PATH_ERROR),
        }
        let key = if name == "glob" { "pattern" } else { "glob" };
        match args.get(key) {
            None | Some(Value::Null) => None,
            Some(Value::String(pattern)) if Self::safe_pattern(pattern) => None,
            Some(_) => Some(REPOSITORY_PATH_ERROR),
        }
    }

    /// Python's `entry_size`.
    fn entry_size(entries: &[deepagents::backends::FileInfo], normalized: &str) -> Option<u64> {
        entries.iter().find(|item| posix_str(&item.path) == normalized).and_then(|item| item.size)
    }

    /// Python's `apreflight`: an error text, or `None` when the call may run.
    pub async fn preflight(
        &self,
        name: &str,
        args: &Map<String, Value>,
        run: Run<'_>,
    ) -> Option<&'static str> {
        if !REPOSITORY_TOOL_NAMES.contains(&name) {
            return Some(REPOSITORY_READ_ONLY_ERROR);
        }
        if name == "glob" || name == "grep" {
            if let Some(error) = self.validate_search_paths(name, args) {
                return Some(error);
            }
            let raw = match args.get("path") {
                None | Some(Value::Null) => self.root.clone(),
                Some(Value::String(path)) => path.clone(),
                Some(_) => return Some(REPOSITORY_PATH_ERROR),
            };
            return if self.contains(&raw).await { None } else { Some(REPOSITORY_PATH_ERROR) };
        }
        let key = if name == "read_file" { "file_path" } else { "path" };
        let Some(Value::String(raw)) = args.get(key) else { return None };
        let normalized = raw.replace('\\', "/");
        if !self.safe_path(raw) || !self.contains(raw).await {
            return Some(REPOSITORY_PATH_ERROR);
        }
        let listed = if name == "ls" { raw.clone() } else { posix_parent(&normalized) };
        let result = match self.backend.ls(&listed, run).await {
            Ok(result) => result,
            Err(_) => return Some(REPOSITORY_UNAVAILABLE_ERROR),
        };
        if result.error.is_some() {
            return Some(REPOSITORY_PATH_ERROR);
        }
        let entries = result.entries.unwrap_or_default();
        if name == "ls" {
            if entries.len() > REPOSITORY_DIRECTORY_ENTRY_LIMIT {
                return Some(REPOSITORY_LISTING_ERROR);
            }
        } else if Self::entry_size(&entries, &posix_str(&normalized))
            .is_some_and(|size| size > REPOSITORY_READ_BYTE_LIMIT)
        {
            return Some(REPOSITORY_SIZE_ERROR);
        }
        None
    }

    /// Python's `clamp_args`.
    pub fn clamp_args(&self, name: &str, args: &Map<String, Value>) -> Map<String, Value> {
        let mut clamped = args.clone();
        if name == "read_file" {
            let limit = match clamped.get("limit") {
                None => REPOSITORY_READ_LINE_LIMIT,
                Some(Value::Number(n)) => n.as_i64().unwrap_or(REPOSITORY_READ_LINE_LIMIT),
                Some(_) => REPOSITORY_READ_LINE_LIMIT,
            };
            clamped.insert("limit".into(), json!(limit.clamp(1, REPOSITORY_READ_LINE_LIMIT)));
        } else if (name == "glob" || name == "grep")
            && clamped.get("path").is_none_or(Value::is_null)
        {
            clamped.insert("path".into(), json!(self.root));
        }
        if name == "grep" {
            let count = match clamped.get("max_count") {
                Some(Value::Number(n)) => n.as_i64().filter(|c| *c > 0),
                _ => None,
            }
            .unwrap_or(REPOSITORY_GREP_MATCH_LIMIT);
            clamped.insert("max_count".into(), json!(count.min(REPOSITORY_GREP_MATCH_LIMIT)));
        }
        clamped
    }

    /// Python's `bounded_glob_content`.
    pub fn bounded_glob_content(content: &str) -> String {
        let (body, notes) = match content.split_once("\n\n") {
            Some((body, notes)) => (body, Some(notes)),
            None => (content, None),
        };
        let Some(paths) = parse_py_str_list(body) else { return content.to_owned() };
        if paths.len() <= REPOSITORY_GLOB_MATCH_LIMIT {
            return content.to_owned();
        }
        let marker =
            format!("[Glob results limited to the first {REPOSITORY_GLOB_MATCH_LIMIT} matches.]");
        let bounded: Vec<String> =
            paths[..REPOSITORY_GLOB_MATCH_LIMIT].iter().map(|p| py_repr(p)).collect();
        let suffix = match notes {
            Some(notes) if !notes.is_empty() => format!("\n\n{notes}"),
            _ => String::new(),
        };
        format!("[{}]\n\n{marker}{suffix}", bounded.join(", "))
    }

    /// Python's `bound_text`.
    pub fn bound_text(&self, name: &str, content: &str) -> String {
        let content =
            if name == "glob" { Self::bounded_glob_content(content) } else { content.to_owned() };
        if content.chars().count() > REPOSITORY_TOOL_RESULT_LIMIT {
            let marker = "\n[Repository tool result shortened to the context limit.]";
            let keep = REPOSITORY_TOOL_RESULT_LIMIT - marker.chars().count();
            let head: String = content.chars().take(keep).collect();
            return format!("{head}{marker}");
        }
        content
    }
}

/// `ast.literal_eval` of a list of string literals, as `str(list)` writes it.
fn parse_py_str_list(text: &str) -> Option<Vec<String>> {
    let mut chars = text.trim_matches(|c: char| c == ' ' || c == '\t').chars().peekable();
    let skip = |chars: &mut std::iter::Peekable<std::str::Chars<'_>>| {
        while chars.peek().is_some_and(|c| c.is_whitespace()) {
            chars.next();
        }
    };
    if chars.next()? != '[' {
        return None;
    }
    let mut items = Vec::new();
    loop {
        skip(&mut chars);
        match chars.peek()? {
            ']' => {
                chars.next();
                break;
            }
            '\'' | '"' => {}
            _ => return None,
        }
        let quote = chars.next()?;
        let mut item = String::new();
        loop {
            match chars.next()? {
                c if c == quote => break,
                '\\' => match chars.next()? {
                    'n' => item.push('\n'),
                    't' => item.push('\t'),
                    'r' => item.push('\r'),
                    '0' => item.push('\0'),
                    'x' => item.push(hex(&mut chars, 2)?),
                    'u' => item.push(hex(&mut chars, 4)?),
                    'U' => item.push(hex(&mut chars, 8)?),
                    other @ ('\\' | '\'' | '"') => item.push(other),
                    other => {
                        item.push('\\');
                        item.push(other);
                    }
                },
                c => item.push(c),
            }
        }
        items.push(item);
        skip(&mut chars);
        match chars.next()? {
            ',' => {}
            ']' => break,
            _ => return None,
        }
    }
    skip(&mut chars);
    if chars.next().is_some() {
        return None;
    }
    Some(items)
}

fn hex(chars: &mut impl Iterator<Item = char>, digits: usize) -> Option<char> {
    let text: String = chars.take(digits).collect();
    if text.len() != digits {
        return None;
    }
    char::from_u32(u32::from_str_radix(&text, 16).ok()?)
}

mod tracing {
    /// Python's `logger.warning(...)` of a failed containment check.
    pub fn warning_log(error: &str) {
        ::tracing::warn!(
            "Repository containment check failed; treating the path as unavailable: {error}"
        );
    }
}
