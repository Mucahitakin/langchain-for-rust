//! Storage paths for offloaded conversation history, Python's
//! `deepagents_code/offload.py`, plus the local-mode artifact routes that
//! Python's `create_cli_agent` builds from them (`agent.py`).
//!
//! Local mode keeps large tool results in a hardened per-user temp
//! directory (`{tempdir}/dcode-artifacts-{uid|pid}`) that the file tools
//! reach through the default backend, and conversation-history archives in
//! `~/.deepagents/conversation_history` (or a temporary fallback), behind a
//! dedicated route. [`sweep_offloaded_history`] removes archives older than
//! `history.retention_days`; [`delete_offloaded_history`] removes one
//! thread's archives.

use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use deepagents::VirtualPath;
use deepagents::backends::{Backend, CompositeBackend, FilesystemBackend};
use sha2::{Digest, Sha256};

use crate::configuration::{
    ConfigSources, PyValue, Resolver, TomlSnapshot, get_option, load_config_table,
    load_managed_snapshot,
};
use crate::env::Env;
use crate::paths::{Paths, drive_route, host_tool_path, normalize};

/// The stable virtual artifacts root used when the predictable per-user
/// directory is unusable, Python's `_FALLBACK_ARTIFACTS_ROOT`.
pub const FALLBACK_ARTIFACTS_ROOT: &str = "/dcode-artifacts-fallback";

const SECONDS_PER_DAY: f64 = 86_400.0;

/// Subdirectory of the offload root that holds per-thread conversation
/// archives, Python's `CONVERSATION_HISTORY_DIRNAME`. Lives directly under
/// `~/.deepagents/` in local mode.
pub const CONVERSATION_HISTORY_DIRNAME: &str = "conversation_history";

/// Default number of days an archive is retained, Python's
/// `HISTORY_RETENTION_DAYS_DEFAULT`.
pub const HISTORY_RETENTION_DAYS_DEFAULT: u64 = 30;

/// Agent-visible artifacts root and optional routed large-result directory,
/// Python's `_ArtifactsStorage`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactsStorage {
    /// The artifacts root as the file tools see it.
    pub root: String,
    /// The host directory `{root}/large_tool_results/` must be routed to,
    /// when the predictable directory was unusable.
    pub large_results_dir: Option<PathBuf>,
    /// The host directory behind `root` (Rust only: the routes need it to
    /// reach another Windows drive).
    pub host_dir: PathBuf,
}

/// Whether the most recent [`offload_fallback_root`] fell back to temp
/// storage, Python's `_EPHEMERAL_OFFLOAD_STORAGE`.
static EPHEMERAL_OFFLOAD_STORAGE: AtomicBool = AtomicBool::new(false);

/// Private random fallback root that cannot be reconstructed on a later
/// call, Python's `_UNIQUE_OFFLOAD_FALLBACK_ROOT`.
static UNIQUE_OFFLOAD_FALLBACK_ROOT: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Whether offload history is routed to non-persistent storage, Python's
/// `offload_storage_is_ephemeral`.
///
/// `true` when the persistent `~/.deepagents` location was unwritable and
/// the most recent [`offload_fallback_root`] fell back to a temporary
/// directory; `false` when it is the persistent location or was never
/// resolved in this process.
pub fn offload_storage_is_ephemeral() -> bool {
    EPHEMERAL_OFFLOAD_STORAGE.load(Ordering::SeqCst)
}

/// The suffix of the per-user temp directories: the uid where the platform
/// has one, else the process id (Python's `getattr(os, "getuid", None)`).
pub fn temp_suffix() -> String {
    #[cfg(unix)]
    {
        rustix::process::getuid().as_raw().to_string()
    }
    #[cfg(not(unix))]
    {
        std::process::id().to_string()
    }
}

/// Creates `path` if needed and restricts it to the current user, Python's
/// `_harden_dir`: mode `0o700` and an owner check where the platform has
/// uids. On Windows Python's `chmod(0o700)` only clears the read-only
/// attribute, and so does this.
///
/// # Errors
///
/// When the path exists but is not a directory (a symlink included), is
/// owned by another user, or cannot be created or changed.
pub fn harden_dir(path: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path)?;
    let info = fs::symlink_metadata(path)?;
    if !info.is_dir() {
        return Err(io::Error::other(format!("Path is not a directory: {}", path.display())));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        if info.uid() != rustix::process::getuid().as_raw() {
            return Err(io::Error::new(
                ErrorKind::PermissionDenied,
                format!("Directory is owned by another user: {}", path.display()),
            ));
        }
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    }
    #[cfg(not(unix))]
    {
        let mut permissions = info.permissions();
        if permissions.readonly() {
            #[allow(
                clippy::permissions_set_readonly_false,
                reason = "Python's chmod(0o700) on Windows clears the read-only attribute"
            )]
            permissions.set_readonly(false);
            fs::set_permissions(path, permissions)?;
        }
    }
    Ok(())
}

/// Python's `tempfile._RandomNameSequence`: eight characters of
/// `[a-z0-9_]`.
fn random_name() -> String {
    const CHARS: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789_";
    let mut bytes = [0u8; 8];
    if getrandom::fill(&mut bytes).is_err() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let mixed = nanos ^ u128::from(std::process::id()).rotate_left(64);
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = (mixed >> (i * 8)) as u8;
        }
    }
    bytes.iter().map(|b| char::from(CHARS[usize::from(*b) % CHARS.len()])).collect()
}

/// Creates a new file for reading and writing, `O_EXCL`, mode `0o600`.
fn create_exclusive(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true).write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

/// Whether Python's tempfile retries a name after `PermissionError`: on
/// Windows when `dir` is a writable directory (an existing directory of
/// that name raises it there).
fn retry_permission_error(dir: &Path) -> bool {
    cfg!(windows) && fs::metadata(dir).is_ok_and(|m| m.is_dir() && !m.permissions().readonly())
}

/// Confirms `path` accepts new files, Python's `_probe_writable`: a
/// `NamedTemporaryFile(dir=path, prefix=".write-test-")` that is removed
/// again.
///
/// # Errors
///
/// When no file can be created there.
pub fn probe_writable(path: &Path) -> io::Result<()> {
    for _ in 0..10_000 {
        let candidate = path.join(format!(".write-test-{}", random_name()));
        match create_exclusive(&candidate) {
            Ok(file) => {
                drop(file);
                return fs::remove_file(&candidate);
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) if e.kind() == ErrorKind::PermissionDenied && retry_permission_error(path) => {}
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(ErrorKind::AlreadyExists, "No usable temporary file name found"))
}

/// Python's `tempfile.mkdtemp(prefix=prefix, dir=dir)`: a new directory,
/// mode `0o700`, with a random name.
///
/// # Errors
///
/// When the directory cannot be created.
pub fn mkdtemp(prefix: &str, dir: &Path) -> io::Result<PathBuf> {
    for _ in 0..10_000 {
        let candidate = dir.join(format!("{prefix}{}", random_name()));
        let mut builder = fs::DirBuilder::new();
        builder.recursive(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) if e.kind() == ErrorKind::PermissionDenied && retry_permission_error(dir) => {}
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(ErrorKind::AlreadyExists, "No usable temporary directory name found"))
}

/// Python's `tempfile._candidate_tempdir_list`.
fn candidate_tempdirs(env: &Env, cwd: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = ["TMPDIR", "TEMP", "TMP"]
        .iter()
        .filter_map(|name| env.get(name).filter(|v| !v.is_empty()).map(PathBuf::from))
        .collect();
    if cfg!(windows) {
        dirs.push(env.home().map_or_else(
            || PathBuf::from(r"~\AppData\Local\Temp"),
            |home| home.join(r"AppData\Local\Temp"),
        ));
        dirs.push(env.get("SYSTEMROOT").map_or_else(
            || PathBuf::from(r"%SYSTEMROOT%\Temp"),
            |root| PathBuf::from(format!(r"{root}\Temp")),
        ));
        dirs.extend([r"c:\temp", r"c:\tmp", r"\temp", r"\tmp"].map(PathBuf::from));
    } else {
        dirs.extend(["/tmp", "/var/tmp", "/usr/tmp"].map(PathBuf::from));
    }
    dirs.push(cwd.to_path_buf());
    dirs
}

/// Python's `tempfile.gettempdir()`: the first candidate (`TMPDIR`,
/// `TEMP`, `TMP`, the platform's directories, the working directory) where
/// a file can be created, made absolute.
///
/// # Errors
///
/// Python's `No usable temporary directory found in [...]`.
pub fn gettempdir(env: &Env, cwd: &Path) -> io::Result<PathBuf> {
    let candidates = candidate_tempdirs(env, cwd);
    for dir in &candidates {
        let dir = normalize(&cwd.join(dir));
        for _ in 0..100 {
            let name = dir.join(random_name());
            match create_exclusive(&name) {
                Ok(file) => {
                    use std::io::Write;
                    let mut file = file;
                    let written = file.write_all(b"blat");
                    drop(file);
                    let _ = fs::remove_file(&name);
                    if written.is_ok() {
                        return Ok(dir);
                    }
                    break;
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
                Err(e)
                    if e.kind() == ErrorKind::PermissionDenied && retry_permission_error(&dir) => {}
                Err(_) => break,
            }
        }
    }
    let list: Vec<String> =
        candidates.iter().map(|d| crate::paths::py_repr(&d.to_string_lossy())).collect();
    Err(io::Error::new(
        ErrorKind::NotFound,
        format!("No usable temporary directory found in [{}]", list.join(", ")),
    ))
}

/// The artifacts root as a path the file tools accept, the crate's
/// equivalent of Python's `_filesystem_tool_path`.
///
/// Python writes a drive path as `//?/C:/...`, which `VirtualPath` rejects
/// (`:` in a part). The file tools here see the working directory's drive
/// as `/` and another drive below `/mnt/<letter>`
/// ([`host_tool_path`]); `None` for a path they cannot name (a UNC share).
pub fn filesystem_tool_path(path: &Path, cwd: &Path) -> Option<String> {
    let tool = host_tool_path(path, cwd)?;
    VirtualPath::parse(&tool).ok().map(|p| p.as_str().to_owned())
}

/// Storage for offloaded artifacts, Python's `_artifacts_root`.
///
/// Normally the hardened `{tempdir}/dcode-artifacts-{uid|pid}` as the file
/// tools see it. When that directory is unusable (or the tools cannot name
/// it), large results go to a private unique directory behind the stable
/// virtual root [`FALLBACK_ARTIFACTS_ROOT`].
///
/// # Errors
///
/// When no temporary directory is usable or the unique fallback cannot be
/// created.
pub fn artifacts_root(env: &Env, cwd: &Path) -> io::Result<ArtifactsStorage> {
    let suffix = temp_suffix();
    let temp_root = gettempdir(env, cwd)?;
    let root = temp_root.join(format!("dcode-artifacts-{suffix}"));
    let prepared = harden_dir(&root).and_then(|()| probe_writable(&root));
    let tool_path = filesystem_tool_path(&root, cwd);
    match (prepared, tool_path) {
        (Ok(()), Some(tool)) => {
            Ok(ArtifactsStorage { root: tool, large_results_dir: None, host_dir: root })
        }
        (Ok(()), None) => {
            // Usable but not nameable by the file tools: keep it, behind the
            // stable virtual root.
            Ok(ArtifactsStorage {
                root: FALLBACK_ARTIFACTS_ROOT.into(),
                large_results_dir: Some(root.clone()),
                host_dir: root,
            })
        }
        (Err(error), _) => {
            tracing::warn!(
                "Predictable per-user artifacts directory is unavailable; routing large \
                 results from a stable virtual prefix to private temporary storage: {error}"
            );
            let unique = mkdtemp(&format!("dcode-artifacts-{suffix}-"), &temp_root)?;
            harden_dir(&unique)?;
            probe_writable(&unique)?;
            Ok(ArtifactsStorage {
                root: FALLBACK_ARTIFACTS_ROOT.into(),
                large_results_dir: Some(unique.clone()),
                host_dir: unique,
            })
        }
    }
}

fn lock_unique() -> std::sync::MutexGuard<'static, Option<PathBuf>> {
    UNIQUE_OFFLOAD_FALLBACK_ROOT.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A writable base directory for offloaded conversation history, Python's
/// `_offload_fallback_root`.
///
/// Prefers the profile root (`~/.deepagents`), hardening only its
/// `conversation_history` subdirectory; falls back to
/// `{tempdir}/deepagents-{uid|pid}`, then to a private unique temp
/// directory that is reused for the rest of the process. Records whether
/// the result is temporary ([`offload_storage_is_ephemeral`]).
///
/// # Errors
///
/// When even the unique temporary directory cannot be created.
pub fn offload_fallback_root(paths: &Paths, env: &Env, cwd: &Path) -> io::Result<PathBuf> {
    let prepare_user_dir = || -> io::Result<PathBuf> {
        let base = paths.root.clone();
        fs::create_dir_all(&base)?;
        let archive_dir = base.join(CONVERSATION_HISTORY_DIRNAME);
        harden_dir(&archive_dir)?;
        probe_writable(&archive_dir)?;
        Ok(base)
    };
    let prepare_temp_dir = |path: PathBuf| -> io::Result<PathBuf> {
        harden_dir(&path)?;
        probe_writable(&path)?;
        Ok(path)
    };

    let mut unique = lock_unique();
    if let Some(root) = unique.as_ref() {
        EPHEMERAL_OFFLOAD_STORAGE.store(true, Ordering::SeqCst);
        return Ok(root.clone());
    }
    match prepare_user_dir() {
        Ok(root) => {
            EPHEMERAL_OFFLOAD_STORAGE.store(false, Ordering::SeqCst);
            return Ok(root);
        }
        Err(error) => tracing::warn!(
            "User data directory is not writable; falling back to temporary offload storage, \
             which may not persist across restarts: {error}"
        ),
    }
    EPHEMERAL_OFFLOAD_STORAGE.store(true, Ordering::SeqCst);
    let suffix = temp_suffix();
    let temp_root = gettempdir(env, cwd)?;
    let path = temp_root.join(format!("deepagents-{suffix}"));
    match prepare_temp_dir(path) {
        Ok(root) => Ok(root),
        Err(error) => {
            tracing::warn!(
                "Per-user temporary offload directory is unavailable; creating a private \
                 unique directory: {error}"
            );
            let made = mkdtemp(&format!("deepagents-{suffix}-"), &temp_root)?;
            let root = prepare_temp_dir(made)?;
            *unique = Some(root.clone());
            Ok(root)
        }
    }
}

/// The conversation-history retention window, Python's
/// `_history_retention_days`: `history.retention_days` through the ranked
/// resolver (managed config, `DEEPAGENTS_CODE_HISTORY_RETENTION_DAYS`,
/// `config.toml`, default). `0` disables the sweep.
pub fn history_retention_days(sources: &ConfigSources<'_>) -> u64 {
    let Some(option) = get_option("history.retention_days") else {
        return HISTORY_RETENTION_DAYS_DEFAULT;
    };
    let resolver = Resolver::new(sources.clone());
    let resolved = resolver.get(option);
    resolver.emit_diagnostics(option, &resolved, true);
    match resolved.value {
        PyValue::Int(value) => u64::try_from(value).unwrap_or(HISTORY_RETENTION_DAYS_DEFAULT),
        _ => HISTORY_RETENTION_DAYS_DEFAULT,
    }
}

fn mtime_seconds(info: &fs::Metadata) -> Option<f64> {
    let modified = info.modified().ok()?;
    Some(match modified.duration_since(UNIX_EPOCH) {
        Ok(after) => after.as_secs_f64(),
        Err(before) => -before.duration().as_secs_f64(),
    })
}

fn now_seconds() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// Deletes one expired regular markdown archive, Python's
/// `_delete_expired_archive`: the expiry is re-checked on the open file
/// right before the unlink.
fn delete_expired_archive(candidate: &Path, archive_dir: &Path, cutoff: f64) -> bool {
    if candidate.parent() != Some(archive_dir)
        || candidate.extension().is_none_or(|ext| ext != "md")
    {
        return false;
    }
    let result = (|| -> io::Result<bool> {
        let file = File::open(candidate)?;
        let info = file.metadata()?;
        if !info.is_file() || mtime_seconds(&info).is_none_or(|mtime| mtime >= cutoff) {
            return Ok(false);
        }
        // Rust opens files with `FILE_SHARE_DELETE` on Windows, so the
        // unlink succeeds while the descriptor is held, as on POSIX.
        fs::remove_file(candidate)?;
        drop(file);
        Ok(true)
    })();
    match result {
        Ok(deleted) => deleted,
        Err(e) if e.kind() == ErrorKind::NotFound => false,
        Err(error) => {
            tracing::warn!(
                "Failed to sweep offloaded history archive {}: {error}",
                candidate.display()
            );
            false
        }
    }
}

/// Deletes archives older than `retention_days`, Python's
/// `_sweep_offloaded_history`. Returns the number deleted.
pub fn sweep_offloaded_history_days(
    paths: &Paths,
    env: &Env,
    cwd: &Path,
    retention_days: u64,
) -> usize {
    let listed = offload_fallback_root(paths, env, cwd).and_then(|root| {
        let archive_dir = root.join(CONVERSATION_HISTORY_DIRNAME);
        let candidates = fs::read_dir(&archive_dir)?
            .map(|entry| entry.map(|e| e.path()))
            .collect::<io::Result<Vec<_>>>()?;
        Ok((archive_dir, candidates))
    });
    let (archive_dir, candidates) = match listed {
        Ok(listed) => listed,
        Err(error) => {
            tracing::warn!("Could not resolve offloaded history archives for sweep: {error}");
            return 0;
        }
    };
    #[allow(clippy::cast_precision_loss, reason = "Python multiplies as floats")]
    let cutoff = now_seconds() - retention_days as f64 * SECONDS_PER_DAY;
    candidates.iter().filter(|c| delete_expired_archive(c, &archive_dir, cutoff)).count()
}

/// The ranked configuration sources the sweep reads.
fn sources<'a>(
    managed: TomlSnapshot,
    paths: &Paths,
    env: &'a Env,
    cwd: &Path,
) -> ConfigSources<'a> {
    ConfigSources {
        managed,
        user: TomlSnapshot::from_table("config.toml", load_config_table(&paths.config_file())),
        env,
        cli: None,
        cwd: cwd.to_path_buf(),
        state_dir: Some(paths.state_dir()),
    }
}

/// Deletes conversation-history archives older than the configured
/// retention, Python's `sweep_offloaded_history`, with the configuration
/// already loaded. Returns the number deleted; failures count as zero.
pub fn sweep_offloaded_history_with(
    sources: &ConfigSources<'_>,
    paths: &Paths,
    env: &Env,
    cwd: &Path,
) -> usize {
    match history_retention_days(sources) {
        0 => 0,
        days => sweep_offloaded_history_days(paths, env, cwd, days),
    }
}

/// Deletes conversation-history archives older than the configured
/// retention, Python's `sweep_offloaded_history` (which the TUI runs at
/// startup as `asyncio.to_thread(sweep_offloaded_history)`). Loads managed
/// and user configuration, then sweeps on a blocking thread. Returns the
/// number of archives deleted; failures count as zero.
pub async fn sweep_offloaded_history(paths: &Paths, env: &Env, cwd: &Path) -> usize {
    let managed = load_managed_snapshot().await;
    let days = history_retention_days(&sources(managed, paths, env, cwd));
    if days == 0 {
        return 0;
    }
    let (paths, env, cwd) = (paths.clone(), env.clone(), cwd.to_path_buf());
    match tokio::task::spawn_blocking(move || {
        sweep_offloaded_history_days(&paths, &env, &cwd, days)
    })
    .await
    {
        Ok(count) => count,
        Err(error) => {
            tracing::warn!("Unexpected failure sweeping offloaded history: {error}");
            0
        }
    }
}

/// The filename prefix of a source thread's handoff snapshots, Python's
/// `_handoff_archive_prefix`: `handoff_{sha256(thread_id)}_`.
pub fn handoff_archive_prefix(thread_id: &str) -> String {
    let owner = Sha256::digest(thread_id.as_bytes());
    let hex: String = owner.iter().map(|b| format!("{b:02x}")).collect();
    format!("handoff_{hex}_")
}

/// Python's `_delete_archive`.
fn delete_archive(archive_path: &Path) -> bool {
    match fs::remove_file(archive_path) {
        Ok(()) => {
            tracing::debug!("Deleted offloaded conversation history {}", archive_path.display());
            true
        }
        Err(e) if e.kind() == ErrorKind::NotFound => false,
        Err(error) => {
            tracing::warn!(
                "Failed to delete offloaded conversation history {}: {error}",
                archive_path.display()
            );
            false
        }
    }
}

/// Python's `_delete_handoff_archives`: every `{prefix}*.md` in the
/// archive directory.
fn delete_handoff_archives(archive_dir: &Path, thread_id: &str) -> bool {
    let prefix = handoff_archive_prefix(thread_id);
    let entries = match fs::read_dir(archive_dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == ErrorKind::NotFound => return false,
        Err(error) => {
            tracing::warn!("Could not list handoff archives for thread {thread_id}: {error}");
            return false;
        }
    };
    let mut deleted = false;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.len() >= prefix.len() + 3 && name.starts_with(&prefix) && name.ends_with(".md") {
            deleted = delete_archive(&entry.path()) || deleted;
        }
    }
    deleted
}

/// Removes a thread's compaction archive and handoff recovery snapshots,
/// Python's `delete_offloaded_history`: `{root}/conversation_history/
/// {thread_id}.md` and `handoff_{sha256(thread_id)}_*.md`. Best-effort;
/// `true` if at least one file was removed.
pub fn delete_offloaded_history(paths: &Paths, env: &Env, cwd: &Path, thread_id: &str) -> bool {
    if thread_id.is_empty() {
        return false;
    }
    let archive_dir = match offload_fallback_root(paths, env, cwd) {
        Ok(root) => root.join(CONVERSATION_HISTORY_DIRNAME),
        Err(error) => {
            tracing::warn!(
                "Could not resolve offload root to clean history for thread {thread_id}: {error}"
            );
            return false;
        }
    };
    let archive_path = archive_dir.join(format!("{thread_id}.md"));
    if archive_path.parent() != Some(archive_dir.as_path()) {
        tracing::warn!(
            "Refusing to delete offloaded history for suspicious thread id {}",
            crate::paths::py_repr(thread_id)
        );
        return false;
    }
    let deleted = delete_archive(&archive_path);
    delete_handoff_archives(&archive_dir, thread_id) || deleted
}

/// The local-mode backend with Python's artifact routes (`agent.py`,
/// `create_cli_agent`, `if sandbox is None:`).
///
/// - `{artifacts_root}/conversation_history/` and
///   `/dcode-artifacts-fallback/conversation_history/` both go to a
///   virtual [`FilesystemBackend`] on
///   `{offload_fallback_root}/conversation_history`;
/// - when the predictable artifacts directory was unusable,
///   `{artifacts_root}/large_tool_results/` goes to a virtual backend on
///   the private unique directory;
/// - `artifacts_root` is set, so summarization and large-result offload
///   write below it.
///
/// Large results otherwise fall through to `default` at the real host path,
/// as in Python. When the artifacts directory is on another Windows drive
/// than `cwd` (`/mnt/<letter>/...`), which `default` cannot reach, the
/// whole artifacts root is routed to a virtual backend on that directory.
///
/// # Errors
///
/// When the storage cannot be created or a route is invalid.
pub fn local_artifact_backend(
    default: Arc<dyn Backend>,
    paths: &Paths,
    env: &Env,
    cwd: &Path,
) -> Result<Arc<dyn Backend>, String> {
    let storage = artifacts_root(env, cwd).map_err(|e| e.to_string())?;
    let root = storage.root.trim_end_matches('/').to_owned();
    let history_root = offload_fallback_root(paths, env, cwd)
        .map_err(|e| e.to_string())?
        .join(CONVERSATION_HISTORY_DIRNAME);
    // A temporary fallback root hardens only itself; Python's backend makes
    // the subdirectory on first write, the Rust backend needs it to exist.
    harden_dir(&history_root).map_err(|e| e.to_string())?;
    let history: Arc<dyn Backend> =
        Arc::new(FilesystemBackend::new(&history_root).map_err(|e| e.to_string())?);

    let mut routes: Vec<(String, Arc<dyn Backend>)> = Vec::new();
    let mut add = |prefix: String, backend: Arc<dyn Backend>| {
        if !routes.iter().any(|(other, _)| *other == prefix) {
            routes.push((prefix, backend));
        }
    };
    add(format!("{root}/{CONVERSATION_HISTORY_DIRNAME}/"), Arc::clone(&history));
    add(format!("{FALLBACK_ARTIFACTS_ROOT}/{CONVERSATION_HISTORY_DIRNAME}/"), history);
    if let Some(dir) = &storage.large_results_dir {
        let large = FilesystemBackend::new(dir).map_err(|e| e.to_string())?;
        add(format!("{root}/large_tool_results/"), Arc::new(large));
    } else if drive_route(&storage.host_dir, cwd).is_some() {
        let other_drive = FilesystemBackend::new(&storage.host_dir).map_err(|e| e.to_string())?;
        add(format!("{root}/"), Arc::new(other_drive));
    }

    let mut composite = CompositeBackend::new(default);
    for (prefix, backend) in routes {
        composite = composite.route(&prefix, backend).map_err(|e| e.to_string())?;
    }
    let composite = composite.with_artifacts_root(&storage.root).map_err(|e| e.to_string())?;
    Ok(Arc::new(composite))
}
