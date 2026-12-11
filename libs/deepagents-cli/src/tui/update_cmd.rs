//! `/update` and `/auto-update` in the app: Python's `_handle_update_command`,
//! `_perform_app_upgrade_unlocked`, `_refresh_dependencies_unlocked` and
//! `_handle_auto_update_toggle`, for this build's install method (Python's
//! `other`: no dependency-only refresh, no pre-release upgrades, and an
//! upgrade that reports the manual command).

use crate::update::{PRERELEASE_UNSUPPORTED_MESSAGE, Updater, format_log_follow_command};

/// Python's `_CONCURRENT_UPDATE_MESSAGE`.
pub const CONCURRENT_UPDATE_MESSAGE: &str =
    "An update is already being installed. Try again once it finishes.";

/// Python's `_DEPENDENCY_REFRESH_UNSUPPORTED["other"]`.
pub const DEPENDENCY_REFRESH_UNSUPPORTED: &str = "Unsupported install method detected — cannot \
     refresh dependencies without knowing which environment provides `dcode`.";

const DEBUG_UPDATE_ENV: &str = "DEEPAGENTS_CODE_DEBUG_UPDATE";

/// One message of the flow: `true` for Python's `ErrorMessage`.
pub type UpdateMessage = (bool, String);

fn app(text: impl Into<String>) -> UpdateMessage {
    (false, text.into())
}

fn first_chars(text: &str, n: usize) -> String {
    text.chars().take(n).collect()
}

/// The `/update` options, or Python's usage message.
///
/// # Errors
///
/// Python's message for unknown options.
pub fn parse_update_options(command: &str) -> Result<(bool, bool), String> {
    let parts: Vec<&str> = command.split_whitespace().skip(1).collect();
    let unknown: Vec<&str> =
        parts.iter().copied().filter(|p| !matches!(*p, "--prerelease" | "--deps")).collect();
    if !unknown.is_empty() {
        return Err(format!(
            "Unknown option(s) for /update: {}. Usage: /update [--deps] [--prerelease]",
            unknown.join(" ")
        ));
    }
    Ok((parts.contains(&"--prerelease"), parts.contains(&"--deps")))
}

/// Runs `/update` after its options parsed: the messages to mount.
pub async fn run_update(
    updater: &Updater,
    prerelease: bool,
    deps_only: bool,
) -> Vec<UpdateMessage> {
    let mut out = Vec::new();
    let current = updater.version.clone();
    let include = prerelease.then_some(true);
    if prerelease {
        // Python's `prerelease_upgrade_supported` refuses every non-uv install.
        out.push(app(PRERELEASE_UNSUPPORTED_MESSAGE));
        return out;
    }
    out.push(app("Checking for updates..."));
    let (available, latest) = updater.is_update_available(true, include).await;
    let Some(latest) = latest else {
        out.push(app("Could not determine the latest version. Check your network and try again."));
        return out;
    };
    let mut upgrade_include = include;
    let mut pin = None;
    if include.is_none() && updater.release_requires_prereleases(&latest).await {
        upgrade_include = Some(true);
        pin = Some(latest.clone());
    }
    if !available {
        if deps_only {
            refresh_dependencies(updater, &mut out);
            return out;
        }
        let age = updater.format_age_suffix(&current);
        out.push(app(format!("Already on the latest version (v{current}{age}).")));
        // `dependency_refresh_supported` is false for this install method.
        return out;
    }
    let Some(_lock) = updater.try_update_lock() else {
        out.push(app(CONCURRENT_UPDATE_MESSAGE));
        return out;
    };
    if upgrade_include == Some(true) {
        out.push(app(PRERELEASE_UNSUPPORTED_MESSAGE));
        return out;
    }
    let release_age = updater.format_release_age_parenthetical(&latest);
    let installed_age = updater.format_installed_age_suffix(&current);
    out.push(app(format!(
        "Update available: v{latest}{release_age}. Currently installed: \
         {current}{installed_age}. Upgrading..."
    )));
    if updater.env.get(DEBUG_UPDATE_ENV).is_some_and(|v| !v.is_empty()) {
        out.push(app("Skipped update install (debug mode)."));
        return out;
    }
    let log_path = updater.create_update_log_file();
    if let Some(path) = &log_path {
        out.push(app(format!("Update log: {}", format_log_follow_command(path))));
    }
    let (success, output) = crate::update::perform_upgrade();
    if success {
        out.push(app(format!(
            "Updated to v{latest}. Quit and relaunch dcode to use the new version."
        )));
        return out;
    }
    let cmd = updater.upgrade_command(upgrade_include, pin.as_deref());
    let detail =
        if output.is_empty() { String::new() } else { format!(": {}", first_chars(&output, 200)) };
    let log_line = log_path.map(|p| format!("\nLog: {}", p.display())).unwrap_or_default();
    out.push(app(format!("Auto-update failed{detail}{log_line}\nRun manually: {cmd}")));
    out
}

/// Python's `_refresh_dependencies` for an install that cannot refresh.
fn refresh_dependencies(updater: &Updater, out: &mut Vec<UpdateMessage>) {
    let Some(_lock) = updater.try_update_lock() else {
        out.push(app(CONCURRENT_UPDATE_MESSAGE));
        return;
    };
    out.push(app("Refreshing dependencies..."));
    if updater.env.get(DEBUG_UPDATE_ENV).is_some_and(|v| !v.is_empty()) {
        out.push(app("Skipped dependency refresh (debug mode)."));
        return;
    }
    out.push(app(format!(
        "Dependency refresh failed: {}",
        first_chars(DEPENDENCY_REFRESH_UNSUPPORTED, 200)
    )));
}

/// `/auto-update`: Python's toast text and severity (`true`: warning).
pub fn toggle_auto_update(updater: &Updater) -> (bool, String) {
    let new_state = !updater.is_auto_update_enabled();
    match updater.set_auto_update(new_state) {
        Ok(()) => {
            let label = if new_state { "enabled" } else { "disabled" };
            (false, format!("Auto-updates {label}."))
        }
        Err(error) => {
            tracing::warn!("/auto-update command failed: {error}");
            (true, format!("Auto-update toggle failed: OSError: {error}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_follow_python() {
        assert_eq!(parse_update_options("/update"), Ok((false, false)));
        assert_eq!(parse_update_options("/update --deps --prerelease"), Ok((true, true)));
        assert_eq!(
            parse_update_options("/update --PRERELEASE"),
            Err("Unknown option(s) for /update: --PRERELEASE. Usage: /update [--deps] \
                 [--prerelease]"
                .into())
        );
    }
}
