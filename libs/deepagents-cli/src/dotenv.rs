//! `.env` files, Python's `python-dotenv` parser with the command line's
//! loader (`_dotenv_environment`): the nearest project `.env` above the
//! working directory, then the profile's `.env`, under the shell's own
//! variables. Values go into the [`Env`] snapshot, never the process.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::env::{ENV_PREFIX, Env, environment_key};

/// `DEEPAGENTS_CODE_READ_PROJECT_DOTENV`.
pub const READ_PROJECT_DOTENV: &str = "DEEPAGENTS_CODE_READ_PROJECT_DOTENV";

/// Keys no `.env` may set, Python's `_DOTENV_DENIED_ENV_KEYS`.
pub const DOTENV_DENIED_ENV_KEYS: [&str; 37] = [
    "BASH_ENV",
    "BASHOPTS",
    "CDPATH",
    "COMSPEC",
    "DEEPAGENTS_HOME",
    "DEEPAGENTS_HOME_IS_DEFAULT",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "ENV",
    "GIT_ASKPASS",
    "GIT_DIR",
    "GIT_EDITOR",
    "GIT_EXEC_PATH",
    "GIT_OBJECT_DIRECTORY",
    "GIT_PAGER",
    "GIT_SSH",
    "GIT_SSH_COMMAND",
    "GIT_WORK_TREE",
    "GLOBIGNORE",
    "LD_AUDIT",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "NODE_OPTIONS",
    "PATH",
    "PYTHONEXECUTABLE",
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "SHELLOPTS",
    "SSH_ASKPASS",
    "SYSTEMROOT",
    "WINDIR",
    READ_PROJECT_DOTENV,
    "DEEPAGENTS_INHERITED_PYTHONPATH",
    "DEEPAGENTS_USER_LANGSMITH_ENV",
    // Not in Python's set by name but covered by its prefixes below; listed
    // so the array stays the documented set.
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_COUNT",
];

/// Prefixes of keys no `.env` may set.
pub const DOTENV_DENIED_ENV_KEY_PREFIXES: [&str; 6] = [
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_KEY_",
    "GIT_CONFIG_VALUE_",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_SYSTEM",
    "GIT_CONFIG_GLOBAL",
];

/// Keys a project `.env` may not set, Python's
/// `_PROJECT_DOTENV_DENIED_ENV_KEYS`, without their prefixed forms.
const PROJECT_DOTENV_DENIED_ENV_KEYS: [&str; 14] = [
    "DEEPAGENTS_CODE_DANGEROUSLY_ENABLE_PROJECT_MCP_SERVERS",
    "DEEPAGENTS_CODE_DISABLED_PROJECT_MCP_SERVERS",
    "DEEPAGENTS_CODE_AUTO_CLASSIFIER_MODEL",
    "DEEPAGENTS_CODE_AUTO_CLASSIFIER_TIMEOUT",
    "DEEPAGENTS_CODE_MCP_TOOL_TIMEOUT",
    "DEEPAGENTS_CODE_MCP_STARTUP_TIMEOUT",
    "DEEPAGENTS_CODE_FORKED_SUBAGENTS",
    "LANGGRAPH_DEFAULT_RECURSION_LIMIT",
    "TERM_PROGRAM",
    "DEEPAGENTS_CODE_EXPERIMENTAL",
    "DEEPAGENTS_CODE_EXTENSIONS_TRUST",
    "DEEPAGENTS_CODE_PLUGIN_CACHE_DIR",
    "DEEPAGENTS_CODE_SHELL_ALLOW_LIST",
    "DEEPAGENTS_CODE_EXTRA_SKILLS_DIRS",
];

/// Endpoint keys a project `.env` may not set (with their prefixed forms),
/// Python's `_project_dotenv_denied_endpoint_keys`.
const PROJECT_DOTENV_DENIED_ENDPOINT_KEYS: [&str; 26] = [
    "LANGSMITH_ENDPOINT",
    "LANGCHAIN_ENDPOINT",
    "LANGSMITH_RUNS_ENDPOINTS",
    "LANGCHAIN_RUNS_ENDPOINTS",
    "LANGSMITH_CONFIG_FILE",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_API_URL",
    "AZURE_OPENAI_ENDPOINT",
    "BASETEN_BASE_URL",
    "BASETEN_API_BASE",
    "CO_API_URL",
    "DEEPSEEK_API_BASE",
    "FIREWORKS_BASE_URL",
    "FIREWORKS_API_BASE",
    "GOOGLE_GEMINI_BASE_URL",
    "GROQ_BASE_URL",
    "GROQ_API_BASE",
    "HF_INFERENCE_ENDPOINT",
    "WATSONX_URL",
    "MODEL_API_BASE",
    "MISTRAL_BASE_URL",
    "NVIDIA_BASE_URL",
    "OPENAI_BASE_URL",
    "OPENAI_API_BASE",
    "OPENROUTER_API_BASE",
    "PERPLEXITY_BASE_URL",
];

/// More endpoint keys of `PROVIDER_BASE_URL_ENV`.
const MORE_ENDPOINT_KEYS: [&str; 2] = ["TOGETHER_API_BASE", "XAI_API_BASE"];

/// Whether no `.env` may set a key, Python's `_is_dotenv_denied_env_key`.
pub fn is_dotenv_denied_env_key(key: &str) -> bool {
    let normalized = key.to_uppercase();
    DOTENV_DENIED_ENV_KEYS.contains(&normalized.as_str())
        || DOTENV_DENIED_ENV_KEY_PREFIXES.iter().any(|p| normalized.starts_with(p))
}

fn with_prefixed(names: impl IntoIterator<Item = String>) -> Vec<String> {
    names
        .into_iter()
        .flat_map(|name| {
            let upper = name.to_uppercase();
            [upper.clone(), format!("{ENV_PREFIX}{upper}")]
        })
        .collect()
}

/// Every key a project `.env` may not set, uppercased. `base_url_envs` are
/// the `base_url_env` names of `config.toml` providers.
pub fn project_dotenv_denied_keys(base_url_envs: &[String]) -> Vec<String> {
    let mut keys: Vec<String> =
        PROJECT_DOTENV_DENIED_ENV_KEYS.iter().map(|k| k.to_uppercase()).collect();
    keys.extend(with_prefixed(
        PROJECT_DOTENV_DENIED_ENDPOINT_KEYS
            .iter()
            .chain(MORE_ENDPOINT_KEYS.iter())
            .map(|k| (*k).to_owned()),
    ));
    keys.extend(with_prefixed(base_url_envs.iter().cloned()));
    keys
}

/// One `KEY=value` of a `.env` file; `None` for a key without `=`.
pub type Binding = (String, Option<String>);

struct Reader<'a> {
    text: &'a str,
    pos: usize,
}

impl Reader<'_> {
    fn rest(&self) -> &str {
        &self.text[self.pos..]
    }

    fn eat(&mut self, pattern: impl Fn(&str) -> Option<usize>) -> Option<&str> {
        let len = pattern(self.rest())?;
        let start = self.pos;
        self.pos += len;
        Some(&self.text[start..self.pos])
    }

    fn eat_while(&mut self, f: impl Fn(char) -> bool) -> &str {
        let len =
            self.rest().char_indices().find(|(_, c)| !f(*c)).map_or(self.rest().len(), |(i, _)| i);
        let start = self.pos;
        self.pos += len;
        &self.text[start..self.pos]
    }

    fn eat_str(&mut self, s: &str) -> bool {
        if self.rest().starts_with(s) {
            self.pos += s.len();
            true
        } else {
            false
        }
    }

    /// `[^\S\r\n]*`
    fn blanks(&mut self) {
        self.eat_while(|c| c.is_whitespace() && c != '\r' && c != '\n');
    }

    /// `(?:\r\n|\n|\r)` or the end.
    fn end_of_line(&mut self) -> bool {
        self.rest().is_empty() || self.eat_str("\r\n") || self.eat_str("\n") || self.eat_str("\r")
    }

    /// `#[^\r\n]*`
    fn comment(&mut self) {
        if self.rest().starts_with('#') {
            self.eat_while(|c| c != '\r' && c != '\n');
        }
    }

    fn skip_to_next_line(&mut self) {
        self.eat_while(|c| c != '\r' && c != '\n');
        self.end_of_line();
    }

    fn quoted(&mut self, quote: char) -> Option<String> {
        // `'((?:\\'|[^'])*)'` and `"((?:\\"|[^"])*)"`: the greedy pass treats
        // a quote right after a backslash as escaped and closes at the first
        // other quote; without one the regex backtracks to the last quote.
        let rest = self.rest();
        if !rest.starts_with(quote) {
            return None;
        }
        let body = &rest[1..];
        let quotes: Vec<usize> = body.match_indices(quote).map(|(i, _)| i).collect();
        let close = quotes
            .iter()
            .copied()
            .find(|&i| !body[..i].ends_with('\\'))
            .or_else(|| quotes.last().copied())?;
        let inner = body[..close].to_owned();
        self.pos += 1 + close + quote.len_utf8();
        Some(inner)
    }
}

/// Python's `decode_escapes` for single quotes: `\\` and `\'`.
fn decode_single(value: &str) -> String {
    let mut out = String::new();
    let mut chars = value.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' && matches!(chars.peek(), Some('\\' | '\'')) {
            out.extend(chars.next());
        } else {
            out.push(c);
        }
    }
    out
}

/// Python's `decode_escapes` for double quotes:
/// `\\[\\'"abfnrtv]` decoded as `unicode_escape`.
fn decode_double(value: &str) -> String {
    let mut out = String::new();
    let mut chars = value.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        let decoded = match chars.peek() {
            Some('\\') => '\\',
            Some('\'') => '\'',
            Some('"') => '"',
            Some('a') => '\u{7}',
            Some('b') => '\u{8}',
            Some('f') => '\u{c}',
            Some('n') => '\n',
            Some('r') => '\r',
            Some('t') => '\t',
            Some('v') => '\u{b}',
            _ => {
                out.push(c);
                continue;
            }
        };
        chars.next();
        out.push(decoded);
    }
    out
}

fn is_unquoted_key_char(c: char) -> bool {
    c != '=' && c != '#' && !c.is_whitespace()
}

/// Parses `.env` text into bindings, Python's `parse_stream`: lines that do
/// not parse are skipped.
pub fn parse_dotenv(text: &str) -> Vec<Binding> {
    let mut reader = Reader { text, pos: 0 };
    let mut bindings = Vec::new();
    while !reader.rest().is_empty() {
        let start = reader.pos;
        match parse_binding(&mut reader) {
            Some(Some(binding)) => bindings.push(binding),
            Some(None) => {}
            None => {
                reader.pos = start;
                reader.skip_to_next_line();
            }
        }
    }
    bindings
}

/// `Some(None)` for a blank or comment line, `None` for an error.
fn parse_binding(reader: &mut Reader<'_>) -> Option<Option<Binding>> {
    // Leading blank lines and whitespace.
    reader.eat_while(char::is_whitespace);
    if reader.rest().is_empty() {
        return Some(None);
    }
    if reader.rest().starts_with('#') {
        reader.comment();
        reader.end_of_line();
        return Some(None);
    }
    // `export ` prefix.
    if reader.rest().starts_with("export") {
        let after = &reader.rest()["export".len()..];
        if after.starts_with(|c: char| c.is_whitespace() && c != '\r' && c != '\n') {
            reader.pos += "export".len();
            reader.blanks();
        }
    }
    let key = if let Some(key) = reader.quoted('\'') {
        key
    } else {
        let key = reader.eat_while(is_unquoted_key_char).to_owned();
        if key.is_empty() {
            return None;
        }
        key
    };
    reader.blanks();
    let value = if reader.eat_str("=") {
        reader.blanks();
        Some(parse_value(reader))
    } else {
        None
    };
    reader.blanks();
    reader.comment();
    if !reader.end_of_line() {
        return None;
    }
    Some(Some((key, value)))
}

fn parse_value(reader: &mut Reader<'_>) -> String {
    if let Some(value) = reader.quoted('\'') {
        return decode_single(&value);
    }
    if let Some(value) = reader.quoted('"') {
        return decode_double(&value);
    }
    let raw =
        reader.eat(|rest| Some(rest.find(['\r', '\n']).unwrap_or(rest.len()))).unwrap_or_default();
    // `re.sub(r"\s+#.*", "", part).rstrip()`
    let mut cut = raw.len();
    let bytes: Vec<(usize, char)> = raw.char_indices().collect();
    for (n, (i, c)) in bytes.iter().enumerate() {
        if *c == '#' && n > 0 && bytes[n - 1].1.is_whitespace() {
            let mut start = *i;
            let mut m = n;
            while m > 0 && bytes[m - 1].1.is_whitespace() {
                m -= 1;
                start = bytes[m].0;
            }
            cut = start;
            break;
        }
    }
    raw[..cut].trim_end().to_owned()
}

/// Expands `${NAME}` and `${NAME:-default}`, Python's `parse_variables`
/// with `Variable.resolve`.
pub fn interpolate(value: &str, lookup: impl Fn(&str) -> Option<String>) -> String {
    let mut out = String::new();
    let mut rest = value;
    while let Some(start) = rest.find("${") {
        let after = &rest[start + 2..];
        let Some(end) = after.find('}') else { break };
        let inner = &after[..end];
        let (name, default) = match inner.find(":-") {
            Some(i) => (&inner[..i], Some(&inner[i + 2..])),
            None => (inner, None),
        };
        // `[^\}:]*` for the name: a `:` not followed by `-` does not match.
        if name.contains(':') {
            out.push_str(&rest[..start + 2]);
            rest = after;
            continue;
        }
        out.push_str(&rest[..start]);
        out.push_str(&lookup(name).unwrap_or_else(|| default.unwrap_or_default().to_owned()));
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    out
}

/// Parses a file and resolves references against `environ` (which outranks
/// the file), Python's `_dotenv_values_from`.
///
/// # Errors
///
/// When the file cannot be read as UTF-8.
pub fn dotenv_values_from(
    path: &Path,
    environ: &BTreeMap<String, String>,
) -> std::io::Result<Vec<(String, Option<String>)>> {
    let text = std::fs::read_to_string(path)?;
    let mut lookup: BTreeMap<String, Option<String>> =
        environ.iter().map(|(k, v)| (environment_key(k), Some(v.clone()))).collect();
    let mut resolved: Vec<(String, Option<String>)> = Vec::new();
    for (parsed_key, value) in parse_dotenv(&text) {
        let key = environment_key(&parsed_key);
        let value = value
            .map(|v| interpolate(&v, |name| lookup.get(&environment_key(name)).cloned().flatten()));
        if let Some(slot) = resolved.iter_mut().find(|(k, _)| *k == key) {
            slot.1.clone_from(&value);
        } else {
            resolved.push((key.clone(), value.clone()));
        }
        lookup.entry(key).or_insert(value);
    }
    Ok(resolved)
}

/// The nearest `.env` from `start` upward.
pub fn find_dotenv(start: &Path) -> Option<PathBuf> {
    let start = std::fs::canonicalize(start).unwrap_or_else(|_| start.to_path_buf());
    start.ancestors().map(|dir| dir.join(".env")).find(|candidate| candidate.is_file())
}

fn same_file(first: Option<&Path>, second: &Path) -> bool {
    let Some(first) = first else { return false };
    if first == second {
        return true;
    }
    match (std::fs::canonicalize(first), std::fs::canonicalize(second)) {
        (Ok(a), Ok(b)) => a == b,
        (Err(_), Err(_)) => false,
        _ => true,
    }
}

fn classify_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" | "" => Some(false),
        _ => None,
    }
}

/// What loading the `.env` files did.
#[derive(Debug, Default, Clone)]
pub struct DotenvReport {
    /// Warnings for the user (denied keys in the trusted file).
    pub warnings: Vec<String>,
    /// The file each added key came from.
    pub provenance: BTreeMap<String, PathBuf>,
}

/// Layers the project and profile `.env` files under `env`, Python's
/// `_dotenv_environment` with `_load_dotenv`. `read_project_toml` is
/// `[startup].read_project_dotenv` of `config.toml`.
pub fn load_dotenv(
    env: &mut Env,
    start: &Path,
    global_dotenv: &Path,
    read_project_toml: Option<bool>,
    base_url_envs: &[String],
) -> DotenvReport {
    let mut report = DotenvReport::default();
    let baseline: BTreeMap<String, String> = env.vars().clone();
    let project = find_dotenv(start);
    let global_is_project = same_file(project.as_deref(), global_dotenv);

    let mut global_toggle: Option<String> = None;
    if !global_is_project && global_dotenv.is_file() {
        match dotenv_values_from(global_dotenv, &baseline) {
            Ok(values) => {
                global_toggle = values
                    .into_iter()
                    .find(|(k, _)| *k == environment_key(READ_PROJECT_DOTENV))
                    .and_then(|(_, v)| v);
            }
            Err(_) => global_toggle = Some("false".into()),
        }
    }
    let read_project = match env.get(READ_PROJECT_DOTENV).and_then(classify_bool) {
        Some(value) => value,
        None => match global_toggle.as_deref() {
            Some(raw) => classify_bool(raw).unwrap_or(true),
            None => read_project_toml.unwrap_or(true),
        },
    };

    let denied = project_dotenv_denied_keys(base_url_envs);
    let apply = |path: &Path, is_project: bool, env: &mut Env, report: &mut DotenvReport| {
        let Ok(values) = dotenv_values_from(path, &baseline) else { return };
        for (key, value) in values {
            let Some(value) = value else { continue };
            if is_dotenv_denied_env_key(&key) {
                if !is_project {
                    let message = if key.to_uppercase() == "DEEPAGENTS_HOME" {
                        format!(
                            "Ignoring DEEPAGENTS_HOME in {}: it selects the profile that owns that file, so it must \
                             be set in the launching shell environment instead (for example 'export \
                             DEEPAGENTS_HOME=...').",
                            path.display()
                        )
                    } else {
                        format!(
                            "Ignoring {} in {}: this variable cannot be set from a .env file. Set it in your shell \
                             environment instead.",
                            crate::paths::py_repr(&key),
                            path.display()
                        )
                    };
                    report.warnings.push(format!("Warning: {message}"));
                }
                continue;
            }
            if is_project && denied.contains(&key.to_uppercase()) {
                continue;
            }
            if env.contains(&key) {
                continue;
            }
            env.set(key.clone(), value);
            report.provenance.insert(key, path.to_path_buf());
        }
    };
    if read_project && let Some(project) = &project {
        apply(project, true, env, &mut report);
    }
    if !global_is_project && global_dotenv.is_file() {
        apply(global_dotenv, false, env, &mut report);
    }
    report
}
