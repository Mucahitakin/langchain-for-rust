//! The shell allow-list, Python's `parse_shell_allow_list` and
//! `is_shell_command_allowed`.

use deepagents_acp::utils::{contains_dangerous_patterns, shlex_split};

/// Read-only commands of `--shell-allow-list recommended`, Python's
/// `RECOMMENDED_SAFE_SHELL_COMMANDS`.
pub const RECOMMENDED_SAFE_SHELL_COMMANDS: [&str; 25] = [
    "ls",
    "dir",
    "cat",
    "head",
    "tail",
    "grep",
    "wc",
    "strings",
    "cut",
    "tr",
    "diff",
    "md5sum",
    "sha256sum",
    "pwd",
    "which",
    "uname",
    "hostname",
    "whoami",
    "id",
    "groups",
    "uptime",
    "nproc",
    "lscpu",
    "lsmem",
    "ps",
];

/// Which shell commands may run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShellAllowList {
    /// `all`: any command, Python's `SHELL_ALLOW_ALL`.
    All,
    /// These command names.
    Commands(Vec<String>),
}

impl ShellAllowList {
    /// The names, or `["__ALL__"]` for [`All`](Self::All), as Python's
    /// sentinel list.
    pub fn names(&self) -> Vec<String> {
        match self {
            Self::All => vec!["__ALL__".into()],
            Self::Commands(commands) => commands.clone(),
        }
    }
}

fn recommended() -> Vec<String> {
    RECOMMENDED_SAFE_SHELL_COMMANDS.iter().map(|c| (*c).to_owned()).collect()
}

/// Parses `--shell-allow-list`, Python's `parse_shell_allow_list`.
///
/// # Errors
///
/// When `all` is combined with other commands.
pub fn parse_shell_allow_list(value: Option<&str>) -> Result<Option<ShellAllowList>, String> {
    let Some(value) = value.filter(|v| !v.is_empty()) else { return Ok(None) };
    let trimmed = value.trim().to_lowercase();
    if trimmed == "all" {
        return Ok(Some(ShellAllowList::All));
    }
    if trimmed == "recommended" {
        return Ok(Some(ShellAllowList::Commands(recommended())));
    }
    let items: Vec<&str> = value.split(',').collect();
    parse_shell_allow_list_items(&items)
}

/// Parses separate allow-list entries, Python's
/// `parse_shell_allow_list_items`.
///
/// # Errors
///
/// When `all` is combined with other commands.
pub fn parse_shell_allow_list_items(items: &[&str]) -> Result<Option<ShellAllowList>, String> {
    let commands: Vec<&str> =
        items.iter().map(|item| item.trim()).filter(|item| !item.is_empty()).collect();
    if commands.is_empty() {
        return Ok(None);
    }
    if commands.len() == 1 && commands[0].to_lowercase() == "all" {
        return Ok(Some(ShellAllowList::All));
    }
    if commands.iter().any(|c| c.to_lowercase() == "all") {
        return Err("Cannot combine 'all' with other commands in --shell-allow-list. Use \
                    '--shell-allow-list all' alone to allow any command."
            .into());
    }
    let mut unique: Vec<String> = Vec::new();
    let mut push = |command: String| {
        if !unique.contains(&command) {
            unique.push(command);
        }
    };
    for command in commands {
        if command.to_lowercase() == "recommended" {
            recommended().into_iter().for_each(&mut push);
        } else {
            push(command.to_owned());
        }
    }
    Ok(Some(ShellAllowList::Commands(unique)))
}

/// Checks an argument of `-S`, Python's `shell_allow_list_arg`.
///
/// # Errors
///
/// The message argparse shows after `argument -S/--shell-allow-list:`.
pub fn shell_allow_list_arg(value: &str) -> Result<String, String> {
    match parse_shell_allow_list(Some(value))? {
        None => Err("must contain at least one non-empty command".into()),
        Some(_) => Ok(value.to_owned()),
    }
}

/// Whether a command may run, Python's `is_shell_command_allowed`: every
/// command of a pipeline or list must start with an allowed name, and
/// substitutions, redirects and the like are refused.
pub fn is_shell_command_allowed(command: &str, allow_list: Option<&ShellAllowList>) -> bool {
    let Some(allow_list) = allow_list else { return false };
    if command.trim().is_empty() {
        return false;
    }
    let allowed = match allow_list {
        ShellAllowList::All => return true,
        ShellAllowList::Commands(commands) if commands.is_empty() => return false,
        ShellAllowList::Commands(commands) => commands,
    };
    if contains_dangerous_patterns(command) {
        return false;
    }
    let mut found = false;
    for segment in split_segments(command) {
        let segment = segment.trim();
        if segment.is_empty() {
            continue;
        }
        match shlex_split(segment) {
            Ok(tokens) => {
                if let Some(name) = tokens.first() {
                    found = true;
                    if !allowed.iter().any(|a| a == name) {
                        return false;
                    }
                }
            }
            Err(_) => return false,
        }
    }
    found
}

/// Python's `re.split(r"&&|\|\||[|;]", command)`.
fn split_segments(command: &str) -> Vec<&str> {
    let bytes = command.as_bytes();
    let mut out = Vec::new();
    let (mut start, mut i) = (0, 0);
    while i < bytes.len() {
        let two = &bytes[i..bytes.len().min(i + 2)];
        let width = if two == b"&&" || two == b"||" {
            2
        } else if bytes[i] == b'|' || bytes[i] == b';' {
            1
        } else {
            0
        };
        if width > 0 {
            out.push(&command[start..i]);
            i += width;
            start = i;
        } else {
            i += 1;
        }
    }
    out.push(&command[start..]);
    out
}
