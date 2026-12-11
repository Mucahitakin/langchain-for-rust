//! The `--goal` and `--rubric*` checks of Python's `cli_main` and
//! `_resolve_rubric_text`.

use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::args::Namespace;
use crate::paths::py_repr;

use super::limits::validate_rubric;

/// The rubric flags, in Python's order.
const RUBRIC_DESTS: [&str; 3] = ["rubric", "rubric_model", "rubric_max_iterations"];

/// Python's `str.isspace` for one character.
pub fn py_is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python's `str.strip()`.
pub fn py_strip(text: &str) -> &str {
    text.trim_matches(py_is_space)
}

fn set(ns: &Namespace, dest: &str) -> bool {
    ns.get(dest).is_some()
}

/// Python's truthiness of an argparse value.
fn truthy(ns: &Namespace, dest: &str) -> bool {
    match ns.get(dest) {
        None | Some(Value::Bool(false)) => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(_) => true,
    }
}

/// The checks of `--goal` and `--rubric`, `--rubric-model`,
/// `--rubric-max-iterations` in Python's `cli_main`, in its order: the exit
/// code (2) and the text Rich prints to `stderr`, without markup and without
/// the trailing newline.
///
/// Call it in `Cli::validate` right after the `--timeout` check and before
/// the `-r needs a thread ID` check, then call
/// [`validate_rubric_resume_args`] right after that one.
///
/// # Errors
///
/// The first failed check.
pub fn validate_goal_rubric_args(ns: &Namespace) -> Result<(), (i32, String)> {
    let goal = ns.text("goal");
    let rubric_set = RUBRIC_DESTS.iter().any(|dest| set(ns, dest));
    if goal.is_some() && rubric_set {
        return Err((
            2,
            "Error: --goal is mutually exclusive with --rubric/--rubric-model/--rubric-max-iterations. \
             Use --goal to generate criteria interactively, or --rubric (with -n) to provide them \
             directly."
                .to_owned(),
        ));
    }
    if let Some(goal) = goal {
        if py_strip(goal).is_empty() {
            return Err((2, "Error: --goal must not be empty.".to_owned()));
        }
        if truthy(ns, "non_interactive_message") {
            return Err((
                2,
                "Error: --goal is only supported in interactive mode for now.\n  dcode --goal 'add \
                 OAuth refresh handling'"
                    .to_owned(),
            ));
        }
        if set(ns, "initial_prompt") || truthy(ns, "initial_skill") {
            return Err((
                2,
                "Error: --goal cannot be combined with -m/--message or --skill.\n  dcode --goal 'add \
                 OAuth refresh handling'"
                    .to_owned(),
            ));
        }
    }
    if rubric_set && !truthy(ns, "non_interactive_message") {
        return Err((
            2,
            "Error: --rubric/--rubric-model/--rubric-max-iterations require --non-interactive (-n) \
             or piped stdin\n  dcode -n 'implement X' --rubric 'tests pass'"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Python's `--rubric cannot be combined with -r` check, which comes right
/// after the `-r needs a thread ID` check of `cli_main`.
///
/// # Errors
///
/// Exit code 2 and the `stderr` text without the trailing newline.
pub fn validate_rubric_resume_args(ns: &Namespace) -> Result<(), (i32, String)> {
    if set(ns, "resume_thread") && set(ns, "rubric") {
        return Err((
            2,
            "Error: --rubric cannot be combined with -r in non-interactive mode yet. Resume \
             without --rubric."
                .to_owned(),
        ));
    }
    Ok(())
}

/// Python's `str(Path(path).expanduser())`: `~` and `~user` expanded, `.`
/// parts and repeated separators dropped, the platform's separator.
pub fn py_path_str(path: &str, home: Option<&Path>) -> String {
    let windows = cfg!(windows);
    let is_sep = |c: char| c == '/' || (windows && c == '\\');
    let mut expanded = path.to_owned();
    if let (Some(rest), Some(home)) = (path.strip_prefix('~'), home) {
        let end = rest.find(is_sep).unwrap_or(rest.len());
        let (user, tail) = rest.split_at(end);
        let home = home.to_string_lossy().into_owned();
        if user.is_empty() {
            expanded = format!("{home}{tail}");
        } else if windows {
            // Python's `ntpath.expanduser`: a sibling of the home directory.
            let parent = Path::new(&home).parent().map(|p| p.to_string_lossy().into_owned());
            if let Some(parent) = parent {
                expanded = format!("{parent}\\{user}{tail}");
            }
        }
    }
    let sep = if windows { "\\" } else { "/" };
    let rooted = expanded.starts_with(is_sep);
    let parts: Vec<&str> =
        expanded.split(is_sep).filter(|part| !part.is_empty() && *part != ".").collect();
    let joined = parts.join(sep);
    let joined = if windows && parts.len() == 1 && parts[0].ends_with(':') && expanded.len() > 2 {
        format!("{joined}{sep}")
    } else {
        joined
    };
    match (rooted, joined.is_empty()) {
        (true, _) => format!("{sep}{joined}"),
        (false, true) => ".".to_owned(),
        (false, false) => joined,
    }
}

/// Python's `str(OSError)` of a failed read.
pub fn py_read_error(error: &std::io::Error, filename: &str) -> String {
    use std::io::ErrorKind;
    let (errno, text) = match error.kind() {
        ErrorKind::NotFound => (2, "No such file or directory"),
        ErrorKind::PermissionDenied => (13, "Permission denied"),
        ErrorKind::IsADirectory if cfg!(windows) => (13, "Permission denied"),
        ErrorKind::IsADirectory => (21, "Is a directory"),
        ErrorKind::NotADirectory => (20, "Not a directory"),
        _ => return format!("{error}: {}", py_repr(filename)),
    };
    format!("[Errno {errno}] {text}: {}", py_repr(filename))
}

/// Python's `str(UnicodeDecodeError)` for UTF-8.
pub fn py_utf8_error(bytes: &[u8], error: &std::str::Utf8Error) -> String {
    let start = error.valid_up_to();
    let (len, reason) = match error.error_len() {
        None => (bytes.len() - start, "unexpected end of data"),
        Some(len) => {
            let first = bytes.get(start).copied().unwrap_or(0);
            let invalid_start = (0x80..=0xC1).contains(&first) || first >= 0xF5;
            let reason = if len == 1 && invalid_start {
                "invalid start byte"
            } else {
                "invalid continuation byte"
            };
            (len, reason)
        }
    };
    if len <= 1 {
        let byte = bytes.get(start).copied().unwrap_or(0);
        format!("'utf-8' codec can't decode byte 0x{byte:02x} in position {start}: {reason}")
    } else {
        format!(
            "'utf-8' codec can't decode bytes in position {start}-{}: {reason}",
            start + len - 1
        )
    }
}

/// Python's text-mode read: universal newlines.
fn universal_newlines(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

/// Python's `_resolve_rubric_text`: the value of `--rubric`, literal text or
/// `@path` (absolute, relative to `cwd`, or `~`-based with `home`), stripped
/// and checked against [`RUBRIC_CHAR_LIMIT`](super::limits::RUBRIC_CHAR_LIMIT).
///
/// Python prints an error as `Error: {message}` to `stderr` and exits with
/// code 2; call this in the headless path before the run starts (after the
/// startup warnings, where Python's `cli_main` calls it).
///
/// # Errors
///
/// The message of Python's `ValueError`.
pub fn resolve_rubric_text(
    value: Option<&str>,
    cwd: &Path,
    home: Option<&Path>,
) -> Result<Option<String>, String> {
    let Some(rubric) = value else { return Ok(None) };
    if let Some(path) = rubric.strip_prefix('@') {
        let filename = py_path_str(path, home);
        let mut target = PathBuf::from(&filename);
        if target.is_relative() {
            target = cwd.join(target);
        }
        let bytes = std::fs::read(&target).map_err(|error| {
            format!(
                "Could not read rubric file {}: {}.",
                py_repr(path),
                py_read_error(&error, &filename)
            )
        })?;
        let text = std::str::from_utf8(&bytes).map_err(|error| {
            format!(
                "Could not read rubric file {}: {}.",
                py_repr(path),
                py_utf8_error(&bytes, &error)
            )
        })?;
        let text = universal_newlines(text);
        let resolved = py_strip(&text);
        if resolved.is_empty() {
            return Err(format!("Rubric file {} is empty.", py_repr(path)));
        }
        validate_rubric(resolved).map_err(|e| e.to_string())?;
        return Ok(Some(resolved.to_owned()));
    }
    let resolved = py_strip(rubric);
    if resolved.is_empty() {
        return Err("--rubric must not be empty.".to_owned());
    }
    validate_rubric(resolved).map_err(|e| e.to_string())?;
    Ok(Some(resolved.to_owned()))
}

/// The `rubric` field of the run input, Python's `stream_input["rubric"]` in
/// `_run_agent_loop`: the rubric, or `null` on a resumed thread so that a
/// rubric left there does not grade this run, or nothing.
///
/// Set it on the first input with `AgentUpdate::with_data("rubric", value)`
/// (the SDK's `RubricMiddleware` reads the state field `rubric`).
pub fn rubric_input(rubric: Option<&str>, resumed: bool) -> Option<Value> {
    match rubric {
        Some(rubric) => Some(Value::String(rubric.to_owned())),
        None if resumed => Some(Value::Null),
        None => None,
    }
}

/// Appended to the headless header when a rubric is given, Python's
/// `rubric_active` of `_build_non_interactive_header`.
pub const HEADER_RUBRIC_SUFFIX: &str = " | Rubric: active";

/// Python's `show_rubric_iterations=rubric_max_iterations is not None`.
pub fn show_rubric_iterations(ns: &Namespace) -> bool {
    set(ns, "rubric_max_iterations")
}
