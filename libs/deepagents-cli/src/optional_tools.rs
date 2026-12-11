//! The optional-tool notices of a non-interactive launch, Python's
//! `check_optional_tools`, `_auto_install_ripgrep_cli` and
//! `format_tool_warning_cli` of `main.py`.

use std::io::Write;
use std::path::Path;

use crate::configuration::PyValue;
use crate::env::Env;
use crate::paths::Paths;
use crate::tools_cmd::ripgrep;

/// Python's `_RIPGREP_URL`.
pub const RIPGREP_URL: &str = "https://github.com/BurntSushi/ripgrep#installation";

/// Python's `is_warning_suppressed`: `key` is in `[warnings].suppress` of
/// the managed config merged over `config.toml` (managed leaves win). A
/// malformed section suppresses nothing.
pub fn is_warning_suppressed(key: &str, user: &PyValue, managed: &PyValue) -> bool {
    let suppress = |data: &PyValue| -> Option<Option<bool>> {
        let section = data.get("warnings")?;
        if section.as_dict().is_none() {
            return Some(None);
        }
        let list = section.get("suppress")?;
        Some(Some(match list {
            PyValue::List(items) => items.iter().any(|item| item.as_str() == Some(key)),
            _ => false,
        }))
    };
    // A managed table that is not a dict replaces the user's as a leaf.
    match suppress(managed) {
        Some(found) => found.unwrap_or(false),
        None => suppress(user).flatten().unwrap_or(false),
    }
}

/// Python's `_should_ensure_managed_ripgrep`: no `rg` on `PATH`, or the
/// one there is the managed binary.
pub fn should_ensure_managed_ripgrep(installer: &ripgrep::Installer, env: &Env) -> bool {
    match crate::mcp::config::which("rg", env) {
        None => true,
        Some(found) => {
            let managed = installer.managed_rg_path();
            let canon = |p: &Path| {
                dunce::canonicalize(p)
                    .unwrap_or_else(|_| p.to_path_buf())
                    .to_string_lossy()
                    .to_lowercase()
            };
            if cfg!(windows) {
                canon(&found) == canon(&managed)
            } else {
                dunce::canonicalize(&found).ok() == dunce::canonicalize(&managed).ok()
            }
        }
    }
}

/// Python's `_ripgrep_install_hint`.
pub fn ripgrep_install_hint(env: &Env) -> String {
    let has = |tool: &str| crate::mcp::config::which(tool, env).is_some();
    let platform_hints: &[(&str, &str)] = if cfg!(target_os = "macos") {
        &[("brew", "brew install ripgrep"), ("port", "sudo port install ripgrep")]
    } else if cfg!(target_os = "linux") {
        &[
            ("apt-get", "sudo apt-get install ripgrep"),
            ("dnf", "sudo dnf install ripgrep"),
            ("pacman", "sudo pacman -S ripgrep"),
            ("zypper", "sudo zypper install ripgrep"),
            ("apk", "sudo apk add ripgrep"),
            ("nix-env", "nix-env -iA nixpkgs.ripgrep"),
        ]
    } else if cfg!(windows) {
        &[
            ("choco", "choco install ripgrep"),
            ("scoop", "scoop install ripgrep"),
            ("winget", "winget install BurntSushi.ripgrep"),
        ]
    } else {
        &[]
    };
    for (tool, hint) in platform_hints.iter().chain(&[
        ("cargo", "cargo install ripgrep"),
        ("conda", "conda install -c conda-forge ripgrep"),
    ]) {
        if has(tool) {
            return (*hint).to_owned();
        }
    }
    RIPGREP_URL.to_owned()
}

/// Python's `_suppress_hint_cli`, as rich prints it.
fn suppress_hint(paths: &Paths, key: &str) -> String {
    let config = paths.display(&paths.config_file());
    format!("To suppress, edit {config}:\n[warnings]\nsuppress = [\"{key}\"]")
}

/// Python's `format_tool_warning_cli`, as rich prints it (without markup).
pub fn format_tool_warning(tool: &str, paths: &Paths, env: &Env) -> String {
    match tool {
        "ripgrep" => format!(
            "ripgrep is not installed; the grep tool will use a slower fallback.\nInstall: \
             {}\n\n{}\n",
            ripgrep_install_hint(env),
            suppress_hint(paths, "ripgrep")
        ),
        "tavily" => format!(
            "Web search is disabled \u{2014} TAVILY_API_KEY is not set.\nGet a key at \
             https://tavily.com\n\n{}\n",
            suppress_hint(paths, "tavily")
        ),
        other => format!("{other} is not installed."),
    }
}

/// Python's optional-tools block before a non-interactive run:
/// `check_optional_tools`, the managed ripgrep install, then one warning
/// per missing tool, for standard error. Returns the environment with the
/// managed `bin` directory first on `PATH` when it installed one, and the
/// text to print.
pub async fn check_and_warn(
    paths: &Paths,
    env: &Env,
    user: &PyValue,
    managed: &PyValue,
    has_tavily: bool,
) -> (Env, String) {
    // Collected, then written by the caller: the stream is not `Send`.
    let mut buffer: Vec<u8> = Vec::new();
    let err = &mut buffer;
    let installer = ripgrep::Installer::for_installation(paths, env);
    let should_ensure = should_ensure_managed_ripgrep(&installer, env);
    let mut missing = Vec::new();
    if should_ensure && !is_warning_suppressed("ripgrep", user, managed) {
        missing.push("ripgrep");
    }
    if !has_tavily && !is_warning_suppressed("tavily", user, managed) {
        missing.push("tavily");
    }
    let mut env = env.clone();
    if should_ensure {
        let _ = writeln!(err, "Installing ripgrep...");
        match installer.ensure_ripgrep().await {
            Err(ripgrep::EnsureError::ChecksumMismatch(detail)) => {
                tracing::error!(
                    "ripgrep auto-install aborted: SHA-256 mismatch on downloaded archive: \
                     {detail}"
                );
                let _ = writeln!(
                    err,
                    "Error: ripgrep auto-install aborted: downloaded archive failed SHA-256 \
                     verification. Refusing to install."
                );
            }
            Err(ripgrep::EnsureError::Unavailable { message, reason }) => {
                tracing::info!("ripgrep auto-install unavailable: {reason}");
                let _ = writeln!(err, "Warning: {message}");
            }
            Ok(Some(installed)) => {
                if installed == installer.managed_rg_path()
                    && let Some(dir) = installed.parent()
                {
                    // Python's `prepend_managed_bin_to_path`.
                    let sep = if cfg!(windows) { ';' } else { ':' };
                    let path = env.get("PATH").unwrap_or_default().to_owned();
                    let dir = dir.display().to_string();
                    if !path.split(sep).any(|p| p == dir) {
                        let joined =
                            if path.is_empty() { dir } else { format!("{dir}{sep}{path}") };
                        env.set("PATH", joined);
                    }
                }
                missing.retain(|tool| *tool != "ripgrep");
            }
            Ok(None) => {}
        }
    }
    for tool in missing {
        let _ = writeln!(err, "Warning: {}", format_tool_warning(tool, paths, &env));
    }
    (env, String::from_utf8_lossy(&buffer).into_owned())
}

/// A toast of the interactive optional-tools check: `(is_error, text,
/// seconds)`.
pub type ToolToast = (bool, String, u64);

/// Python's `DeepAgentsApp._ensure_managed_ripgrep` and
/// `_check_optional_tools_background`: installs the managed `rg` when no
/// usable one is on `PATH` (its failures become toasts), then lists the
/// missing tools that are not suppressed. Returns the environment with the
/// managed `bin` directory first on `PATH` when it installed one.
pub async fn check_for_tui(
    paths: &Paths,
    env: &Env,
    user: &PyValue,
    managed: &PyValue,
    has_tavily: bool,
) -> (Env, Vec<String>, Vec<ToolToast>) {
    let installer = ripgrep::Installer::for_installation(paths, env);
    let should_ensure = should_ensure_managed_ripgrep(&installer, env);
    let mut missing = Vec::new();
    if should_ensure && !is_warning_suppressed("ripgrep", user, managed) {
        missing.push("ripgrep".to_owned());
    }
    if !has_tavily && !is_warning_suppressed("tavily", user, managed) {
        missing.push("tavily".to_owned());
    }
    let mut env = env.clone();
    let mut toasts = Vec::new();
    if should_ensure {
        match installer.ensure_ripgrep().await {
            Err(ripgrep::EnsureError::ChecksumMismatch(detail)) => {
                tracing::error!(
                    "ripgrep auto-install aborted: SHA-256 mismatch on downloaded archive: \
                     {detail}"
                );
                toasts.push((
                    true,
                    "ripgrep auto-install aborted: checksum verification failed.".to_owned(),
                    15,
                ));
            }
            Err(ripgrep::EnsureError::Unavailable { message, reason }) => {
                tracing::info!("ripgrep auto-install unavailable: {reason}");
                toasts.push((false, message, 15));
            }
            Ok(Some(installed)) => {
                if installed == installer.managed_rg_path()
                    && let Some(dir) = installed.parent()
                {
                    let sep = if cfg!(windows) { ';' } else { ':' };
                    let path = env.get("PATH").unwrap_or_default().to_owned();
                    let dir = dir.display().to_string();
                    if !path.split(sep).any(|p| p == dir) {
                        let joined =
                            if path.is_empty() { dir } else { format!("{dir}{sep}{path}") };
                        env.set("PATH", joined);
                    }
                }
                missing.retain(|tool| tool != "ripgrep");
            }
            Ok(None) => {}
        }
    }
    (env, missing, toasts)
}
