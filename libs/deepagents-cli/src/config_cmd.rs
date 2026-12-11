//! `dcode config`: every option's effective value and source, Python's
//! `client/commands/config.py`.
//!
//! Bare `config` resolves the whole manifest, `config get <key>` one option
//! (or every option under a dotted section such as `credentials`), and
//! `config path` lists the on-disk configuration locations. `-v/--verbose`
//! adds each option's description and where it can be set; `--json` prints
//! the machine-readable payload. Secrets are never printed by value.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};
use unicode_width::UnicodeWidthStr;

use crate::commands::CommandContext;
use crate::configuration::{
    ConfigOption, ConfigSources, ManagedHealth, OptionKind, PyValue, Resolver, TomlSnapshot,
    get_config_options, get_option, iter_groups, load_config_table, load_managed_snapshot,
    managed_config_path, managed_snapshot_health, option_keys, options_with_key_prefix,
    resolve_auto_classifier_model_with_source, resolve_auto_classifier_timeout_with_source,
    resolve_mcp_startup_timeout_with_source, resolve_mcp_tool_timeout_with_source,
    resolve_read_project_dotenv, resolve_startup_mode_with_source,
};
use crate::env::{ENV_PREFIX, Env};
use crate::glyphs::UNICODE_GLYPHS;
use crate::output::write_json;
use crate::stream::Io;

const STORE_UNREADABLE_HINT: &str = "credential store unreadable; showing env/config.toml resolution instead. \
                                     Re-add keys via /auth (or delete a corrupt auth.json).";
const GET_KEY_EXAMPLE: &str = "interpreter.memory_limit_mb";
const LANGGRAPH_DEFAULT_RECURSION_LIMIT_ENV: &str = "LANGGRAPH_DEFAULT_RECURSION_LIMIT";

/// Python modules a credential's provider integration needs that this build
/// compiles in: the `langchain` features enabled in this crate's
/// `Cargo.toml` (`anthropic`, `cohere`, `deepseek`, `google-genai`, `groq`,
/// `mistralai`, `ollama`, `openai`, `openrouter`, `xai`). Python's
/// `importlib.util.find_spec(option.dependency_module)`.
const AVAILABLE_DEPENDENCY_MODULES: [&str; 10] = [
    "langchain_anthropic",
    "langchain_cohere",
    "langchain_deepseek",
    "langchain_google_genai",
    "langchain_groq",
    "langchain_mistralai",
    "langchain_ollama",
    "langchain_openai",
    "langchain_openrouter",
    "langchain_xai",
];

// --- Rich console rendering -------------------------------------------------

/// The width Rich's console renders at: `COLUMNS` when it is all digits,
/// else the terminal's, else 80.
pub(crate) fn rich_width(env: &Env) -> usize {
    if let Some(columns) = env.get("COLUMNS")
        && !columns.is_empty()
        && columns.bytes().all(|b| b.is_ascii_digit())
        && let Ok(width) = columns.parse::<usize>()
    {
        return width;
    }
    crossterm::terminal::size().ok().map(|(w, _)| usize::from(w)).filter(|w| *w > 0).unwrap_or(80)
}

fn cell_len(text: &str) -> usize {
    UnicodeWidthStr::width(text)
}

/// Rich's `divide_line` and `Text.wrap` for one line without styles: words
/// keep their trailing whitespace, overlong words fold at `width`, and only
/// whitespace beyond `width` is trimmed.
pub(crate) fn rich_wrap(line: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut words: Vec<(usize, &str)> = Vec::new();
    let bytes: Vec<(usize, char)> = line.char_indices().collect();
    let mut index = 0;
    while index < bytes.len() {
        let start = index;
        while index < bytes.len() && bytes[index].1.is_whitespace() {
            index += 1;
        }
        if index == bytes.len() {
            break;
        }
        while index < bytes.len() && !bytes[index].1.is_whitespace() {
            index += 1;
        }
        while index < bytes.len() && bytes[index].1.is_whitespace() {
            index += 1;
        }
        let begin = bytes[start].0;
        let end = bytes.get(index).map_or(line.len(), |(i, _)| *i);
        words.push((begin, &line[begin..end]));
    }
    let mut breaks: Vec<usize> = Vec::new();
    let mut offset = 0usize;
    for (start, word) in words {
        let word_length = cell_len(word.trim_end());
        let remaining = width.saturating_sub(offset);
        if remaining >= word_length {
            offset += cell_len(word);
        } else if word_length > width {
            let mut start = start;
            let chunks = chop_cells(word, width);
            let last_index = chunks.len().saturating_sub(1);
            for (i, chunk) in chunks.iter().enumerate() {
                if start > 0 {
                    breaks.push(start);
                }
                if i == last_index {
                    offset = cell_len(chunk);
                } else {
                    start += chunk.len();
                }
            }
        } else if offset > 0 && start > 0 {
            breaks.push(start);
            offset = cell_len(word);
        }
    }
    let mut lines = Vec::new();
    let mut previous = 0;
    for position in breaks.into_iter().chain(std::iter::once(line.len())) {
        if position < previous {
            continue;
        }
        lines.push(line[previous..position].to_owned());
        previous = position;
    }
    lines
        .into_iter()
        .map(|mut text| {
            let length = cell_len(&text);
            if length > width {
                let trailing = text.len() - text.trim_end().len();
                let crop = trailing.min(length - width);
                text.truncate(text.len() - crop);
            }
            text
        })
        .collect()
}

/// Rich's `chop_cells`: splits text into pieces at most `width` cells wide.
fn chop_cells(text: &str, width: usize) -> Vec<String> {
    let mut pieces = vec![String::new()];
    let mut current = 0;
    for c in text.chars() {
        let w = unicode_width::UnicodeWidthChar::width(c).unwrap_or(0);
        if current + w > width && !pieces.last().is_some_and(String::is_empty) {
            pieces.push(String::new());
            current = 0;
        }
        if let Some(last) = pieces.last_mut() {
            last.push(c);
        }
        current += w;
    }
    pieces
}

/// Rich's markup rendered without styles: `[tag]`s are dropped, and
/// backslash-escaped ones kept literally (Rich's `render`, minus styling).
pub(crate) fn render_markup(markup: &str) -> String {
    static TAGS: std::sync::LazyLock<Option<regex::Regex>> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"(\\*)\[([a-z#/@][^\[]*?)\]").ok());
    let Some(tags) = TAGS.as_ref() else { return markup.to_owned() };
    let mut out = String::with_capacity(markup.len());
    let mut position = 0;
    for found in tags.captures_iter(markup) {
        let (Some(full), Some(escapes)) = (found.get(0), found.get(1)) else { continue };
        out.push_str(&markup[position..full.start()]);
        position = full.end();
        let count = escapes.as_str().len();
        if count > 0 {
            out.push_str(&"\\".repeat(count / 2));
            if count % 2 == 1 {
                out.push_str(&full.as_str()[count..]);
            }
        }
    }
    out.push_str(&markup[position..]);
    out
}

/// `console.print` of a markup string: tags dropped, then wrapped.
pub(crate) fn console_print_markup(out: &mut dyn Write, markup: &str, width: usize) {
    console_print(out, &render_markup(markup), width);
}

/// Writes text the way `console.print` does: each line wrapped at `width`.
pub(crate) fn console_print(out: &mut dyn Write, text: &str, width: usize) {
    for line in text.split('\n') {
        for piece in rich_wrap(line, width) {
            let _ = writeln!(out, "{piece}");
        }
    }
}

/// Rich's `ratio_reduce`.
fn ratio_reduce(
    total: usize,
    ratios: &[usize],
    maximums: &[usize],
    values: &[usize],
) -> Vec<usize> {
    let ratios: Vec<usize> =
        ratios.iter().zip(maximums).map(|(r, m)| if *m > 0 { *r } else { 0 }).collect();
    let mut total_ratio: usize = ratios.iter().sum();
    if total_ratio == 0 {
        return values.to_vec();
    }
    let mut remaining = total;
    let mut result = Vec::with_capacity(values.len());
    for ((ratio, maximum), value) in ratios.iter().zip(maximums).zip(values) {
        if *ratio > 0 && total_ratio > 0 {
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss
            )]
            let share = ((*ratio as f64) * (remaining as f64) / (total_ratio as f64))
                .round_ties_even() as usize;
            let distributed = (*maximum).min(share);
            result.push(value.saturating_sub(distributed));
            remaining = remaining.saturating_sub(distributed);
            total_ratio -= ratio;
        } else {
            result.push(*value);
        }
    }
    result
}

/// Rich's `Table._collapse_widths` with every column wrappable.
fn collapse_widths(mut widths: Vec<usize>, max_width: usize) -> Vec<usize> {
    let mut total: usize = widths.iter().sum();
    let mut excess = total.saturating_sub(max_width);
    while total > 0 && excess > 0 {
        let max_column = widths.iter().copied().max().unwrap_or(0);
        let second = widths.iter().copied().filter(|w| *w != max_column).max().unwrap_or(0);
        let difference = max_column - second;
        let ratios: Vec<usize> = widths.iter().map(|w| usize::from(*w == max_column)).collect();
        if difference == 0 {
            break;
        }
        let max_reduce = vec![excess.min(difference); widths.len()];
        widths = ratio_reduce(excess, &ratios, &max_reduce, &widths);
        total = widths.iter().sum();
        excess = total.saturating_sub(max_width);
    }
    widths
}

/// Renders `Table.grid(padding=(0, 2))` rows: columns separated by two
/// spaces, every cell padded to its column's width, cells wrapped when the
/// table is wider than the console.
pub(crate) fn render_grid(rows: &[Vec<String>], max_width: usize) -> Vec<String> {
    let columns = rows.first().map_or(0, Vec::len);
    if columns == 0 {
        return Vec::new();
    }
    let padding = |col: usize| if col + 1 == columns { 0 } else { 2 };
    let measure = |col: usize, limit: usize| -> (usize, usize) {
        let mut min = 0;
        let mut max = 0;
        for row in rows {
            let text = &row[col];
            let longest_line = text.split('\n').map(cell_len).max().unwrap_or(0);
            let longest_word = text.split_whitespace().map(cell_len).max().unwrap_or(longest_line);
            min = min.max((longest_word + padding(col)).min(limit));
            max = max.max((longest_line + padding(col)).min(limit));
        }
        (min.min(limit), max.min(limit))
    };
    let mut widths: Vec<usize> = (0..columns).map(|col| measure(col, max_width).1.max(1)).collect();
    let total: usize = widths.iter().sum();
    if total > max_width {
        widths = collapse_widths(widths, max_width);
        let total: usize = widths.iter().sum();
        if total > max_width {
            let excess = total - max_width;
            widths = ratio_reduce(excess, &vec![1; columns], &widths, &widths);
        }
        widths = widths.iter().enumerate().map(|(col, w)| measure(col, *w).1).collect();
    }
    let mut lines = Vec::new();
    for row in rows {
        let cells: Vec<Vec<String>> = row
            .iter()
            .enumerate()
            .map(|(col, text)| {
                let inner = widths[col].saturating_sub(padding(col));
                text.split('\n').flat_map(|line| rich_wrap(line, inner)).collect()
            })
            .collect();
        let height = cells.iter().map(Vec::len).max().unwrap_or(1).max(1);
        for index in 0..height {
            let mut line = String::new();
            for (col, cell) in cells.iter().enumerate() {
                let text = cell.get(index).map_or("", String::as_str);
                line.push_str(text);
                line.push_str(&" ".repeat(widths[col].saturating_sub(cell_len(text))));
            }
            lines.push(line);
        }
    }
    lines
}

// --- Resolution -------------------------------------------------------------

/// The `/auth` store read once per command, Python's `_StoredCredentialView`.
struct StoredView {
    keys: BTreeMap<String, String>,
    error: Option<&'static str>,
}

fn load_stored(ctx: &CommandContext<'_>) -> StoredView {
    match crate::auth::load_credentials(ctx.paths) {
        Ok(creds) => {
            StoredView { keys: creds.into_iter().map(|(p, c)| (p, c.key)).collect(), error: None }
        }
        Err(_) => StoredView { keys: BTreeMap::new(), error: Some(STORE_UNREADABLE_HINT) },
    }
}

/// One generation of sources for a `config` invocation.
struct Generation<'a> {
    resolver: Resolver<'a>,
    health: ManagedHealth,
}

/// Builds the sources Python's `config` command reads: `config.toml` (`{}`
/// when unreadable), a fresh managed snapshot, the environment and the CLI.
async fn load_generation<'a>(ctx: &CommandContext<'a>) -> Generation<'a> {
    let toml_data = load_config_table(&ctx.paths.config_file());
    let managed = load_managed_snapshot().await;
    let health = managed_snapshot_health(&managed, ctx.env, ctx.cwd);
    let sources = ConfigSources {
        managed: TomlSnapshot::from_table("managed config", managed.data),
        user: TomlSnapshot::from_table("config.toml", toml_data),
        env: ctx.env,
        cli: Some(ctx.ns),
        cwd: ctx.cwd.to_path_buf(),
        state_dir: Some(ctx.paths.state_dir()),
    };
    Generation { resolver: Resolver::new(sources), health }
}

/// The resolved row, Python's `ResolvedOption`.
struct Row {
    option: &'static ConfigOption,
    is_set: bool,
    source: String,
    value: PyValue,
}

fn has_prefixed_env_override(option: &ConfigOption, env: &Env) -> bool {
    match option.env_var {
        None => false,
        Some(var) if var.starts_with(ENV_PREFIX) => false,
        Some(var) => env.contains(&format!("{ENV_PREFIX}{var}")),
    }
}

fn parse_python_int(raw: &str) -> Option<i64> {
    let text = raw.trim();
    let (negative, digits) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    if digits.is_empty()
        || digits.starts_with('_')
        || digits.ends_with('_')
        || digits.contains("__")
        || !digits.chars().all(|c| c.is_ascii_digit() || c == '_')
    {
        return None;
    }
    let value: i64 = digits.replace('_', "").parse().ok()?;
    Some(if negative { -value } else { value })
}

/// Python's `_resolve`: `(is_set, source, value)` as the runtime reads it.
fn resolve(
    generation: &Generation<'_>,
    option: &ConfigOption,
    stored: Option<&StoredView>,
) -> (bool, String, PyValue) {
    let resolver = &generation.resolver;
    let env = resolver.sources().env;
    if option.group == "Credentials"
        && let Some(provider) = option.provider
        && !has_prefixed_env_override(option, env)
        && let Some(key) = stored.and_then(|s| s.keys.get(provider))
    {
        return (true, "stored".into(), PyValue::str(key.clone()));
    }
    let set = |source: &str| source != "default";
    match option.key {
        "models.auto_classifier" => {
            let (spec, source) = resolve_auto_classifier_model_with_source(resolver);
            return (set(&source), source, spec.map_or(PyValue::None, PyValue::Str));
        }
        "models.auto_classifier_timeout" => {
            let (value, source) = resolve_auto_classifier_timeout_with_source(resolver);
            return (set(&source), source, PyValue::Float(value));
        }
        "mcp.tool_timeout" => {
            let (value, source) = resolve_mcp_tool_timeout_with_source(resolver);
            return (set(&source), source, PyValue::Float(value));
        }
        "mcp.startup_timeout" => {
            let (value, source) = resolve_mcp_startup_timeout_with_source(resolver);
            return (set(&source), source, PyValue::Float(value));
        }
        "startup.mode" => {
            let (mode, source) = resolve_startup_mode_with_source(resolver);
            return (set(&source), source, PyValue::Str(mode));
        }
        _ => {}
    }
    let resolved = resolver.get(option);
    resolver.emit_diagnostics(option, &resolved, true);
    let source = resolved.source();
    if option.key == "runtime.recursion_limit" && source == "default" {
        return match env.get(LANGGRAPH_DEFAULT_RECURSION_LIMIT_ENV) {
            None => (false, "default".into(), PyValue::None),
            Some(raw) => {
                let source = format!("env ({LANGGRAPH_DEFAULT_RECURSION_LIMIT_ENV})");
                match parse_python_int(raw) {
                    Some(value) => (true, source, PyValue::Int(value)),
                    None => (true, format!("{source}; invalid"), PyValue::str(raw)),
                }
            }
        };
    }
    (set(&source), source, resolved.value)
}

fn env_source_name(source: &str) -> Option<&str> {
    source.strip_prefix("env (")?.strip_suffix(')')
}

/// Python's `_attribute_env_source`: names the `.env` file a value came
/// from, when the loader added it and it still has the loaded value.
fn attribute_env_source(ctx: &CommandContext<'_>, source: &str) -> String {
    let suffix = "; invalid";
    let core = source.strip_suffix(suffix).unwrap_or(source);
    let Some(name) = env_source_name(core) else { return source.to_owned() };
    let Some(path) = ctx.env.dotenv_source(name) else { return source.to_owned() };
    let path = strip_verbatim(path.to_path_buf());
    let attributed = format!("{}, {})", &core[..core.len() - 1], path.display());
    if source.ends_with(suffix) { format!("{attributed}{suffix}") } else { attributed }
}

fn strip_verbatim(path: PathBuf) -> PathBuf {
    let text = path.display().to_string();
    if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{rest}"));
    }
    text.strip_prefix(r"\\?\").map_or(path, PathBuf::from)
}

/// Python's `Path(p).expanduser().resolve()`.
fn resolve_path(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).map_or_else(|_| crate::paths::normalize(path), strip_verbatim)
}

fn missing_extra(option: &ConfigOption) -> bool {
    option.group == "Credentials"
        && option
            .dependency_module
            .is_some_and(|module| !AVAILABLE_DEPENDENCY_MODULES.contains(&module))
}

fn with_availability(option: &ConfigOption, text: &str) -> String {
    if missing_extra(option) { format!("{text}, unavailable") } else { text.to_owned() }
}

/// Python's `_display_value`.
fn display_value(
    ctx: &CommandContext<'_>,
    option: &ConfigOption,
    is_set: bool,
    value: &PyValue,
) -> String {
    if option.group == "Credentials" {
        if *value == PyValue::None {
            return with_availability(option, "not configured");
        }
        if option.redacted {
            return with_availability(option, if is_set { "configured" } else { "not configured" });
        }
    }
    if *value == PyValue::None {
        return "(unset)".into();
    }
    if option.redacted {
        return if value.truthy() { "configured".into() } else { "(unset)".into() };
    }
    if option.key == "display.charset" && value.as_str() == Some("auto") {
        let unicode = ctx.glyphs.checkmark == UNICODE_GLYPHS.checkmark;
        return format!("auto (using {} glyphs)", if unicode { "Unicode" } else { "ASCII" });
    }
    let mut text = value.py_str();
    if option.group == "Credentials" {
        text = with_availability(option, &text);
    }
    let max_len = 60;
    if text.chars().count() > max_len {
        let ellipsis = ctx.glyphs.ellipsis;
        let keep = max_len - ellipsis.chars().count();
        return format!("{}{ellipsis}", text.chars().take(keep).collect::<String>());
    }
    text
}

/// Python's `_source_label`.
fn source_label(source: &str, option: &ConfigOption) -> String {
    if option.group == "Credentials"
        && env_source_name(source).is_some_and(|name| name.starts_with(ENV_PREFIX))
    {
        return format!("{source}; session override");
    }
    source.to_owned()
}

/// Python's `_sources_line`.
fn sources_line(option: &ConfigOption) -> String {
    let mut parts: Vec<String> = Vec::new();
    let toml_path = option.toml_path();
    if let Some(path) = &toml_path {
        parts.push(format!("managed toml {path}"));
    }
    if let Some(var) = option.env_var {
        parts.push(format!("env {var}"));
    }
    if let Some(path) = &toml_path {
        parts.push(format!("toml {path}"));
    }
    if let Some(flag) = option.cli_flag {
        parts.push(format!("cli {flag}"));
    }
    let set_via = if parts.is_empty() {
        "managed by the app".to_owned()
    } else {
        format!("set via {}", parts.join(", "))
    };
    if option.default.is_none() {
        set_via
    } else {
        format!("{set_via}  |  default {}", option.default.to_value().py_str())
    }
}

fn catalog_fields(option: &ConfigOption, row: &mut Map<String, Value>) {
    row.insert("summary".into(), Value::from(option.summary));
    row.insert("type".into(), Value::from(option.type_label()));
    row.insert("default".into(), option.default.to_value().to_json());
    row.insert("env_var".into(), option.env_var.map_or(Value::Null, Value::from));
    row.insert("toml_path".into(), option.toml_path().map_or(Value::Null, Value::from));
    row.insert("cli_flag".into(), option.cli_flag.map_or(Value::Null, Value::from));
}

/// Python's `_provenance_path`.
fn provenance_path(path: &[String]) -> String {
    path.iter()
        .map(|part| {
            let bare = !part.is_empty()
                && part
                    .chars()
                    .all(|c| c.is_ascii() && (c.is_ascii_alphanumeric() || c == '_' || c == '-'));
            if bare { part.clone() } else { serde_json::to_string(part).unwrap_or_default() }
        })
        .collect::<Vec<_>>()
        .join(".")
}

/// Python's `_option_provenance`.
fn option_provenance(generation: &Generation<'_>, option: &ConfigOption, source: &str) -> Value {
    let effective = || json!({ "effective": source });
    if option.redacted || option.kind != OptionKind::Structured || option.toml_keys.is_none() {
        return effective();
    }
    let resolved = generation.resolver.get(option);
    let mut ranks_by_path: BTreeMap<Vec<String>, BTreeSet<i32>> = BTreeMap::new();
    for (rank, paths) in &resolved.provenance {
        for path in paths {
            ranks_by_path.entry(path.clone()).or_default().insert(*rank);
        }
    }
    if ranks_by_path.is_empty() {
        return effective();
    }
    let mut map = Map::new();
    for (path, ranks) in ranks_by_path {
        let key = if path.is_empty() { "effective".to_owned() } else { provenance_path(&path) };
        let label = ranks
            .iter()
            .filter_map(|rank| resolved.provider_status.get(rank).map(|s| s.name.clone()))
            .collect::<Vec<_>>()
            .join(" + ");
        map.insert(key, Value::from(label));
    }
    Value::Object(map)
}

/// Python's `_config_json_row`.
fn json_row(
    generation: &Generation<'_>,
    row: &Row,
    store_error: Option<&str>,
    include_catalog: bool,
) -> Value {
    let option = row.option;
    let mut out = Map::new();
    out.insert("key".into(), Value::from(option.key));
    out.insert("group".into(), Value::from(option.group));
    out.insert("source".into(), Value::from(row.source.clone()));
    out.insert("set".into(), Value::from(row.is_set));
    out.insert("redacted".into(), Value::from(option.redacted));
    out.insert("value".into(), if option.redacted { Value::Null } else { row.value.to_json() });
    if include_catalog {
        catalog_fields(option, &mut out);
        out.insert("provenance".into(), option_provenance(generation, option, &row.source));
    }
    if let Some(error) = store_error
        && option.group == "Credentials"
    {
        out.insert("store_error".into(), Value::from(error));
    }
    Value::Object(out)
}

/// Python's `_managed_health_warning`.
fn managed_health_warning(health: &ManagedHealth) -> Option<String> {
    let status = &health.status;
    let path = status.path.as_ref().map_or_else(|| "None".to_owned(), |p| p.display().to_string());
    if !status.usable() {
        let detail = status.detail.as_ref().map(|d| format!(": {d}")).unwrap_or_default();
        return Some(format!(
            "managed config at {path} is {}{detail}; the values below do not reflect managed policy.",
            status.health.value().to_lowercase()
        ));
    }
    if !health.violations.is_empty() {
        return Some(format!(
            "managed config at {path} rejects {}; an agent launch will refuse to start until an administrator \
             corrects the value.",
            health.violations.join(", ")
        ));
    }
    if !health.rejections.is_empty() {
        return Some(format!(
            "managed config at {path} declares {} with a value that cannot be read; those keys are ignored and \
             the values below come from a lower source.",
            health.rejections.join(", ")
        ));
    }
    None
}

/// Python's `tracing_is_enabled() is True` after bootstrap, with
/// `is_tracing_disabled()` and the orphaned-tracing guard.
fn tracing_on(env: &Env) -> bool {
    if crate::doctor::is_tracing_disabled(env) {
        return false;
    }
    let bridged = |name: &str| -> Option<String> {
        let prefixed = format!("{ENV_PREFIX}{name}");
        if env.contains(&prefixed) {
            return env.get(&prefixed).filter(|v| !v.is_empty()).map(str::to_owned);
        }
        env.get(name).map(str::to_owned)
    };
    let tracing_v2 = env
        .get("LANGSMITH_TRACING_V2")
        .map(str::to_owned)
        .or_else(|| bridged("LANGCHAIN_TRACING_V2"));
    let tracing =
        bridged("LANGSMITH_TRACING").or_else(|| env.get("LANGCHAIN_TRACING").map(str::to_owned));
    if tracing_v2.or(tracing).as_deref() != Some("true") {
        return false;
    }
    let status = crate::doctor::tracing_status(env);
    status.has_credentials || status.endpoint.is_some() || !status.runs_endpoints.is_empty()
}

/// Python's `_print_tracing_summary`.
fn print_tracing_summary(ctx: &CommandContext<'_>, out: &mut dyn Write, width: usize) {
    let on = tracing_on(ctx.env);
    console_print(
        out,
        &format!("LangSmith agent tracing: {}", if on { "ON" } else { "OFF" }),
        width,
    );
    console_print(out, &format!("Disable for a session: {} --no-tracing", ctx.prog), width);
    console_print(out, "Or set DEEPAGENTS_CODE_LANGSMITH_TRACING=false", width);
    console_print_markup(
        out,
        "Local configuration only; existing servers are unaffected. Local history and model-provider requests \
         are unchanged.",
        width,
    );
    let _ = writeln!(out);
}

fn print_store_warning(
    out: &mut dyn Write,
    store_error: Option<&str>,
    health: &ManagedHealth,
    width: usize,
) {
    let warnings: Vec<String> =
        managed_health_warning(health).into_iter().chain(store_error.map(str::to_owned)).collect();
    for text in &warnings {
        console_print(out, &format!("Warning: {text}"), width);
    }
    if !warnings.is_empty() {
        let _ = writeln!(out);
    }
}

struct Printer<'c, 'a> {
    ctx: &'c CommandContext<'a>,
    width: usize,
}

impl Printer<'_, '_> {
    fn table(
        &self,
        out: &mut dyn Write,
        rows: &[Row],
        store_error: Option<&str>,
        health: &ManagedHealth,
    ) {
        let _ = writeln!(out);
        print_store_warning(out, store_error, health, self.width);
        let groups = iter_groups(rows.iter().map(|r| r.option));
        for (index, group) in groups.iter().enumerate() {
            if index > 0 {
                let _ = writeln!(out);
            }
            console_print_markup(out, &format!("[bold]{group}[/bold]"), self.width);
            let cells: Vec<Vec<String>> = rows
                .iter()
                .filter(|r| r.option.group == *group)
                .map(|r| {
                    vec![
                        format!("  {}", r.option.key),
                        display_value(self.ctx, r.option, r.is_set, &r.value),
                        source_label(&r.source, r.option),
                    ]
                })
                .collect();
            for line in render_grid(&cells, self.width) {
                let _ = writeln!(out, "{line}");
            }
        }
    }

    fn verbose(
        &self,
        out: &mut dyn Write,
        rows: &[Row],
        store_error: Option<&str>,
        health: &ManagedHealth,
    ) {
        let _ = writeln!(out);
        print_store_warning(out, store_error, health, self.width);
        let groups = iter_groups(rows.iter().map(|r| r.option));
        for (index, group) in groups.iter().enumerate() {
            if index > 0 {
                let _ = writeln!(out);
            }
            console_print_markup(out, &format!("[bold]{group}[/bold]"), self.width);
            for row in rows.iter().filter(|r| r.option.group == *group) {
                let display = display_value(self.ctx, row.option, row.is_set, &row.value);
                console_print(
                    out,
                    &format!(
                        "  {}  {display}  {}",
                        row.option.key,
                        source_label(&row.source, row.option)
                    ),
                    self.width,
                );
                console_print_markup(out, &format!("    {}", row.option.summary), self.width);
                console_print_markup(out, &format!("    {}", sources_line(row.option)), self.width);
            }
        }
    }
}

fn flush_warnings(generation: &Generation<'_>, io: &mut Io) {
    for warning in generation.resolver.take_warnings() {
        let _ = writeln!(io.stderr, "{warning}");
    }
}

fn resolve_rows(
    ctx: &CommandContext<'_>,
    generation: &Generation<'_>,
    options: &[&'static ConfigOption],
    stored: Option<&StoredView>,
) -> Vec<Row> {
    options
        .iter()
        .map(|option| {
            let (is_set, source, value) = resolve(generation, option, stored);
            let source = attribute_env_source(ctx, &source);
            Row { option, is_set, source, value }
        })
        .collect()
}

fn write_payload(io: &mut Io, command: &str, data: Value) {
    let _ = write_json(&mut *io.stdout, command, data);
}

/// Python's `_run_config`.
async fn run_config(ctx: &CommandContext<'_>, io: &mut Io, verbose: bool) -> i32 {
    let generation = load_generation(ctx).await;
    let stored = load_stored(ctx);
    let options: Vec<&'static ConfigOption> = get_config_options().iter().collect();
    let rows = resolve_rows(ctx, &generation, &options, Some(&stored));
    flush_warnings(&generation, io);
    if ctx.json_output {
        let data =
            rows.iter().map(|row| json_row(&generation, row, stored.error, verbose)).collect();
        write_payload(io, "config", Value::Array(data));
        return 0;
    }
    let width = rich_width(ctx.env);
    let printer = Printer { ctx, width };
    let out = &mut *io.stdout;
    print_tracing_summary(ctx, out, width);
    if verbose {
        printer.verbose(out, &rows, stored.error, &generation.health);
    } else {
        printer.table(out, &rows, stored.error, &generation.health);
    }
    0
}

/// Python's `_report_missing_get_key`.
fn report_missing_get_key(ctx: &CommandContext<'_>, io: &mut Io) -> i32 {
    if ctx.json_output {
        write_payload(io, "config get", json!({ "error": "missing key", "keys": option_keys() }));
        return 2;
    }
    let _ = writeln!(
        io.stderr,
        "`dcode config get` needs an option key, e.g. `dcode config get {GET_KEY_EXAMPLE}`. Run `dcode config` to \
         list options and their effective values, or `dcode config --verbose` to see every key."
    );
    2
}

/// Python's `_report_unknown_get_key`.
fn report_unknown_get_key(ctx: &CommandContext<'_>, io: &mut Io, key: &str) -> i32 {
    if ctx.json_output {
        write_payload(
            io,
            "config get",
            json!({ "key": key, "error": "unknown option or section" }),
        );
    } else {
        let _ = writeln!(
            io.stderr,
            "Unknown config option or section: {}. Run `dcode config` to list keys, then `dcode config get <key>` \
             or `dcode config get <section>`.",
            crate::paths::py_repr(key)
        );
    }
    1
}

/// Python's `_run_get_section`.
async fn run_get_section(
    ctx: &CommandContext<'_>,
    io: &mut Io,
    options: Vec<&'static ConfigOption>,
    verbose: bool,
) -> i32 {
    let generation = load_generation(ctx).await;
    let stored = options.iter().any(|o| o.group == "Credentials").then(|| load_stored(ctx));
    let rows = resolve_rows(ctx, &generation, &options, stored.as_ref());
    flush_warnings(&generation, io);
    let store_error = stored.as_ref().and_then(|s| s.error);
    if ctx.json_output {
        let data =
            rows.iter().map(|row| json_row(&generation, row, store_error, verbose)).collect();
        write_payload(io, "config get", Value::Array(data));
        return 0;
    }
    let width = rich_width(ctx.env);
    let printer = Printer { ctx, width };
    let out = &mut *io.stdout;
    if options.iter().any(|o| o.group == "Tracing") {
        print_tracing_summary(ctx, out, width);
    }
    if verbose {
        printer.verbose(out, &rows, store_error, &generation.health);
    } else {
        printer.table(out, &rows, store_error, &generation.health);
    }
    0
}

/// Python's `_run_get`.
async fn run_get(ctx: &CommandContext<'_>, io: &mut Io, key: Option<&str>, verbose: bool) -> i32 {
    let Some(key) = key else { return report_missing_get_key(ctx, io) };
    let option = match get_option(key) {
        Some(option) => option,
        None => {
            let matched = options_with_key_prefix(key.strip_suffix('.').unwrap_or(key));
            if matched.is_empty() {
                return report_unknown_get_key(ctx, io, key);
            }
            return run_get_section(ctx, io, matched, verbose).await;
        }
    };
    let generation = load_generation(ctx).await;
    let stored = (option.group == "Credentials").then(|| load_stored(ctx));
    let rows = resolve_rows(ctx, &generation, &[option], stored.as_ref());
    flush_warnings(&generation, io);
    let store_error = stored.as_ref().and_then(|s| s.error);
    let Some(row) = rows.into_iter().next() else { return 1 };
    let managed_warning = managed_health_warning(&generation.health);
    if ctx.json_output {
        let mut payload = Map::new();
        payload.insert("key".into(), Value::from(option.key));
        payload.insert("source".into(), Value::from(row.source.clone()));
        payload.insert("set".into(), Value::from(row.is_set));
        payload.insert("redacted".into(), Value::from(option.redacted));
        payload.insert(
            "value".into(),
            if option.redacted { Value::Null } else { row.value.to_json() },
        );
        if verbose {
            catalog_fields(option, &mut payload);
            payload
                .insert("provenance".into(), option_provenance(&generation, option, &row.source));
        }
        if let Some(error) = store_error {
            payload.insert("store_error".into(), Value::from(error));
        }
        if let Some(warning) = managed_warning {
            payload.insert("managed_config_error".into(), Value::from(warning));
        }
        write_payload(io, "config get", Value::Object(payload));
        return 0;
    }
    let width = rich_width(ctx.env);
    let out = &mut *io.stdout;
    let display = display_value(ctx, option, row.is_set, &row.value);
    console_print(
        out,
        &format!("{} = {display}  ({})", option.key, source_label(&row.source, option)),
        width,
    );
    if verbose {
        console_print_markup(out, &format!("  {}", option.summary), width);
        console_print_markup(out, &format!("  {}", sources_line(option)), width);
    }
    for text in managed_warning.into_iter().chain(store_error.map(str::to_owned)) {
        console_print(out, &format!("Warning: {text}"), width);
    }
    0
}

/// Python's `classify_path(path) is PathState.EXISTS`.
fn path_exists(path: &Path) -> bool {
    std::fs::metadata(path).is_ok()
}

/// Python's `_config_paths`.
fn config_paths(ctx: &CommandContext<'_>) -> Vec<(&'static str, PathBuf, bool)> {
    let state = ctx.paths.state_dir();
    let cwd = resolve_path(ctx.cwd);
    let project_root = crate::paths::find_project_root(&cwd).unwrap_or_else(|| cwd.clone());
    let project_dotenv = crate::dotenv::find_dotenv(&cwd).map(strip_verbatim);
    let candidates: Vec<(&'static str, Option<PathBuf>)> = vec![
        ("managed config", Some(managed_config_path())),
        ("config.toml", Some(ctx.paths.config_file())),
        ("project .env", project_dotenv),
        ("global .env", Some(ctx.paths.root.join(".env"))),
        ("project hooks.json", Some(project_root.join(".deepagents").join("hooks.json"))),
        ("user hooks.json", Some(ctx.paths.root.join("hooks.json"))),
        ("hooks trust", Some(state.join("hooks_trust.json"))),
        ("auth.json", Some(state.join("auth.json"))),
        ("recent models", Some(state.join("recent_models.json"))),
    ];
    candidates
        .into_iter()
        .filter_map(|(label, path)| path.map(|path| (label, path.clone(), path_exists(&path))))
        .collect()
}

/// Python's `_config_path_status`.
fn config_path_status(
    label: &str,
    exists: bool,
    health: &ManagedHealth,
    project_dotenv_enabled: bool,
) -> String {
    if label == "managed config" {
        if health.status.usable() && !health.violations.is_empty() {
            return "rejected".into();
        }
        return health.status.health.value().to_lowercase();
    }
    if label == "project .env" && !project_dotenv_enabled {
        return "disabled".into();
    }
    if exists { "ok".into() } else { "missing".into() }
}

/// Python's `_run_path`.
async fn run_path(ctx: &CommandContext<'_>, io: &mut Io) -> i32 {
    let rows = config_paths(ctx);
    let generation = load_generation(ctx).await;
    let project_dotenv_enabled = resolve_read_project_dotenv(&generation.resolver);
    flush_warnings(&generation, io);
    if ctx.json_output {
        let data = rows
            .iter()
            .map(|(label, path, exists)| {
                json!({
                    "label": label,
                    "path": path.display().to_string(),
                    "exists": exists,
                    "status": config_path_status(label, *exists, &generation.health, project_dotenv_enabled),
                })
            })
            .collect();
        write_payload(io, "config path", Value::Array(data));
        return 0;
    }
    let width = rich_width(ctx.env);
    let out = &mut *io.stdout;
    let _ = writeln!(out);
    console_print(out, "Config locations", width);
    for (label, path, exists) in &rows {
        let status = config_path_status(label, *exists, &generation.health, project_dotenv_enabled);
        console_print_markup(out, &format!("  {label:<22} {}  ({status})", path.display()), width);
    }
    let _ = writeln!(out);
    0
}

/// Runs `dcode config`, `config get` or `config path`, Python's
/// `run_config_command`. Returns the exit code.
pub async fn run_config_command(ctx: &CommandContext<'_>, io: &mut Io) -> i32 {
    let verbose = ctx.ns.flag("verbose");
    match ctx.command {
        "config" => run_config(ctx, io, verbose).await,
        "config get" => run_get(ctx, io, ctx.ns.text("key"), verbose).await,
        "config path" => run_path(ctx, io).await,
        _ => {
            let _ = io.stdout.write_all(
                crate::help::screen("config", ctx.paths, ctx.prog, ctx.width).as_bytes(),
            );
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{render_grid, render_markup, rich_wrap};

    #[test]
    fn rich_wrapping_keeps_trailing_spaces_and_folds_long_words() {
        assert_eq!(rich_wrap("Warning: abc def", 10), ["Warning: ", "abc def"]);
        assert_eq!(rich_wrap("abcdefghijkl xy", 5), ["abcde", "fghij", "kl xy"]);
        assert_eq!(rich_wrap("", 5), [""]);
    }

    #[test]
    fn markup_tags_are_dropped_and_escapes_kept() {
        assert_eq!(render_markup("a [bold]b[/bold] \\[x] [runtime].k [A]"), "a b [x] .k [A]");
    }

    #[test]
    fn grid_pads_columns_with_two_spaces() {
        let rows = vec![
            vec!["  a".to_owned(), "1".to_owned(), "x".to_owned()],
            vec!["  bbb".to_owned(), "22".to_owned(), "y".to_owned()],
        ];
        assert_eq!(render_grid(&rows, 80), ["  a    1   x", "  bbb  22  y"]);
    }
}
