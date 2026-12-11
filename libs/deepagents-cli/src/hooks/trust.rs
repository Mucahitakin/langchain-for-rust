//! Workspace trust for project hooks, Python's `deepagents_code.hooks.trust`
//! and `main._check_project_hooks_trust`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::config::{hex, project_hooks_path, resolve_path, user_hooks_path};
use super::engine::project_root_for;

const STORE_VERSION: i64 = 1;
const LOCK_TIMEOUT: Duration = Duration::from_secs(5);
static STORE_LOCK: Mutex<()> = Mutex::new(());

/// `{state}/hooks_trust.json`.
pub fn default_store_path(state_dir: &Path) -> PathBuf {
    state_dir.join("hooks_trust.json")
}

fn project_key(project_root: &Path) -> String {
    resolve_path(project_root).display().to_string()
}

/// Loads the trusted roots, Python's `_load_store`: `None` when `strict`
/// and the file is unreadable, invalid or of another version.
fn load_store(path: &Path, strict: bool) -> Option<BTreeMap<String, Value>> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Some(BTreeMap::new()),
        Err(e) => {
            tracing::warn!("Could not read hooks trust store {}: {e}", path.display());
            return (!strict).then(BTreeMap::new);
        }
    };
    let data: Value = match serde_json::from_str(&text) {
        Ok(data) => data,
        Err(e) => {
            tracing::warn!("Could not parse hooks trust store {}: {e}", path.display());
            return (!strict).then(BTreeMap::new);
        }
    };
    let Some(object) = data.as_object() else {
        tracing::warn!("hooks trust store must be a JSON object: {}", path.display());
        return (!strict).then(BTreeMap::new);
    };
    if object.get("version").and_then(Value::as_i64) != Some(STORE_VERSION)
        || object.get("version").is_some_and(Value::is_boolean)
    {
        tracing::warn!(
            "Ignoring hooks trust store with unsupported version {:?}",
            object.get("version")
        );
        return (!strict).then(BTreeMap::new);
    }
    let mut projects = BTreeMap::new();
    match object.get("projects") {
        None | Some(Value::Null) => {}
        Some(Value::Object(raw)) => {
            for (key, entry) in raw {
                match entry.get("trusted_at") {
                    Some(Value::String(at)) => {
                        projects.insert(key.clone(), json!({ "trusted_at": at }));
                    }
                    _ => tracing::warn!(
                        "Skipping invalid hooks trust entry for {key} in {}",
                        path.display()
                    ),
                }
            }
        }
        Some(_) => {
            tracing::warn!(
                "Ignoring hooks trust store with invalid projects field at {}",
                path.display()
            );
            return (!strict).then(BTreeMap::new);
        }
    }
    Some(projects)
}

/// Python's `is_project_hooks_trusted`.
pub fn is_project_hooks_trusted(project_root: &Path, store_path: &Path) -> bool {
    load_store(store_path, false).is_some_and(|p| p.contains_key(&project_key(project_root)))
}

fn lock_file(path: &Path) -> Option<File> {
    let lock_path = path.with_file_name(format!(
        "{}.lock",
        path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
    ));
    let file = File::options().create(true).truncate(false).write(true).open(lock_path).ok()?;
    let started = Instant::now();
    loop {
        match file.try_lock() {
            Ok(()) => return Some(file),
            Err(std::fs::TryLockError::WouldBlock) if started.elapsed() < LOCK_TIMEOUT => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(_) => return None,
        }
    }
}

/// Remembers `project_root`, Python's `trust_project_hooks`: `false` when
/// the store could not be written (or is unreadable and kept as is).
pub fn trust_project_hooks(project_root: &Path, store_path: &Path) -> bool {
    let Some(parent) = store_path.parent() else { return false };
    if std::fs::create_dir_all(parent).is_err() {
        tracing::error!("Could not save hooks trust store {}", store_path.display());
        return false;
    }
    let _guard = STORE_LOCK.lock();
    let Some(_lock) = lock_file(store_path) else {
        tracing::error!("Timed out waiting to persist hooks trust store {}", store_path.display());
        return false;
    };
    let Some(mut projects) = load_store(store_path, true) else {
        tracing::error!(
            "Refusing to overwrite unreadable hooks trust store {}",
            store_path.display()
        );
        return false;
    };
    let now = chrono::Utc::now().format("%Y-%m-%dT%H:%M:%S%.6f+00:00").to_string();
    projects.insert(project_key(project_root), json!({ "trusted_at": now }));
    let store = json!({ "projects": Value::Object(projects.into_iter().collect::<Map<_, _>>()), "version": STORE_VERSION });
    let text = format!("{}\n", crate::output::py_dumps(&store));
    let tmp = parent.join(format!(
        ".{}.{}.tmp",
        store_path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        uuid::Uuid::now_v7().simple()
    ));
    let written = std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, store_path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
        tracing::error!("Could not save hooks trust store {}", store_path.display());
        return false;
    }
    true
}

fn project_hooks_fingerprint(project_root: &Path) -> Option<String> {
    match std::fs::read(project_hooks_path(project_root)) {
        Ok(bytes) => Some(hex(&Sha256::digest(bytes))),
        Err(_) => {
            tracing::warn!("Could not fingerprint project hooks for session trust");
            None
        }
    }
}

/// Whether project hooks may load, Python's `WorkspaceTrust`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceTrust {
    /// Roots and fingerprints trusted for this session.
    pub session_grants: BTreeMap<String, String>,
    /// Whether the persisted store counts (`false` for headless runs).
    pub consult_store: bool,
    /// The store, `{state}/hooks_trust.json`.
    pub store_path: PathBuf,
}

impl WorkspaceTrust {
    /// Nothing trusted for the session, the store consulted.
    pub fn none(store_path: PathBuf) -> Self {
        Self { session_grants: BTreeMap::new(), consult_store: true, store_path }
    }

    /// Python's `WorkspaceTrust.for_session`.
    pub fn for_session(cwd: &Path, granted: bool, store_path: PathBuf) -> Self {
        let policy = Self::none(store_path);
        if granted { policy.with_session_grant(cwd) } else { policy }
    }

    /// Python's `WorkspaceTrust.explicit_only`, for headless runs.
    pub fn explicit_only(cwd: &Path, granted: bool, store_path: PathBuf) -> Self {
        let policy = Self { consult_store: false, ..Self::none(store_path) };
        if granted { policy.with_session_grant(cwd) } else { policy }
    }

    /// Python's `with_session_grant`: binds the grant to the current bytes.
    #[must_use]
    pub fn with_session_grant(mut self, cwd: &Path) -> Self {
        let (_, root) = project_root_for(cwd);
        let key = project_key(&root);
        match project_hooks_fingerprint(&root) {
            Some(fingerprint) => {
                self.session_grants.insert(key, fingerprint);
            }
            None => {
                self.session_grants.remove(&key);
            }
        }
        self
    }

    /// Python's `allows`.
    pub fn allows(&self, cwd: &Path, fingerprint: Option<&str>) -> bool {
        let (_, root) = project_root_for(cwd);
        if let Some(granted) = self.session_grants.get(&project_key(&root)) {
            let current =
                fingerprint.map(str::to_owned).or_else(|| project_hooks_fingerprint(&root));
            if current.as_deref() == Some(granted.as_str()) {
                return true;
            }
        }
        self.consult_store && is_project_hooks_trusted(&root, &self.store_path)
    }
}

/// The text answers of Python's `_select_trust_action`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrustAction {
    /// `y`.
    AllowOnce,
    /// `r`.
    Remember,
    /// Anything else, or end of input.
    Deny,
    /// Ctrl+C (`_TrustPromptOutcome.INTERRUPTED`, exit 130).
    Interrupted,
}

/// Result of [`check_project_hooks_trust`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrustCheck {
    /// Load hooks with this policy.
    Trust(WorkspaceTrust),
    /// Interrupted: Python exits with 130.
    Interrupted,
}

/// Python's `_select_trust_action` text fallback for project hooks.
pub fn select_trust_action(
    err: &mut dyn Write,
    input: &mut dyn BufRead,
    separator: &str,
) -> TrustAction {
    let separator = format!(" {separator} ");
    let choices =
        ["Allow once [y]", "Always allow hooks in this project [r]", "Deny [N]"].join(&separator);
    let _ = writeln!(err, "{choices}");
    let _ = write!(err, "Choose [y/r/N]: ");
    let _ = err.flush();
    let mut line = String::new();
    match input.read_line(&mut line) {
        Ok(0) | Err(_) => return TrustAction::Deny,
        Ok(_) => {}
    }
    match line.trim().to_lowercase().as_str() {
        "y" | "yes" => TrustAction::AllowOnce,
        "r" | "remember" | "a" | "always" => TrustAction::Remember,
        _ => TrustAction::Deny,
    }
}

/// Python's `_check_project_hooks_trust`, with the text prompt on `err`
/// wrapped at `width`. Interactive sessions only; headless runs use
/// [`WorkspaceTrust::explicit_only`].
pub fn check_project_hooks_trust(
    cwd: &Path,
    profile_root: &Path,
    trust_flag: bool,
    err: &mut dyn Write,
    input: &mut dyn BufRead,
    separator: &str,
    width: usize,
) -> TrustCheck {
    let store_path = default_store_path(&profile_root.join(".state"));
    let (_, project_root) = project_root_for(cwd);
    let config_path = project_hooks_path(&project_root);
    if resolve_path(&config_path) == resolve_path(&user_hooks_path(profile_root))
        || !config_path.is_file()
    {
        return TrustCheck::Trust(WorkspaceTrust::none(store_path));
    }
    let granted = WorkspaceTrust::for_session(&project_root, true, store_path.clone());
    if trust_flag || is_project_hooks_trusted(&project_root, &store_path) {
        return TrustCheck::Trust(granted);
    }
    let wrap = |text: String| crate::update::rich_wrap(&text, width);
    let root = project_root.display();
    let _ = writeln!(err);
    let _ = writeln!(
        err,
        "{}",
        wrap("Project hooks can run arbitrary shell commands on your machine.".into())
    );
    let _ = writeln!(err, "{}", wrap(format!("Hooks file: {}", config_path.display())));
    let _ = writeln!(
        err,
        "{}",
        wrap(format!(
            "Only trust projects you control. Allow once runs this file as it is now; always allow trusts \
             \"{root}\" for future sessions and future edits."
        ))
    );
    match select_trust_action(err, input, separator) {
        TrustAction::Interrupted => TrustCheck::Interrupted,
        TrustAction::AllowOnce => {
            let _ = writeln!(err, "{}", wrap("Allowing project hooks for this session.".into()));
            TrustCheck::Trust(granted)
        }
        TrustAction::Remember => {
            let message = if trust_project_hooks(&project_root, &store_path) {
                format!("Hooks for \"{root}\" will run without asking from now on.")
            } else {
                "Project hook trust could not be remembered; allowing this session only.".into()
            };
            let _ = writeln!(err, "{}", wrap(message));
            TrustCheck::Trust(granted)
        }
        TrustAction::Deny => {
            let _ = writeln!(err, "{}", wrap("Project hooks skipped.".into()));
            TrustCheck::Trust(WorkspaceTrust::none(store_path))
        }
    }
}
