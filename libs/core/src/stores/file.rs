//! A byte store in a directory.

use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream;

use super::{KeyStream, KeyValueStore};
use crate::{Error, Result};

/// Longest key, in bytes.
const MAX_KEY_BYTES: usize = 1024;
/// Longest part of a key between slashes, in bytes.
const MAX_SEGMENT_BYTES: usize = 255;
/// Names Windows reserves for devices, in any directory and with any extension.
const RESERVED: &[&str] = &[
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

/// Keeps each value in a file under a root directory.
///
/// A key is a relative path of ASCII letters, digits, `_`, `-`, `.` and `/`.
/// `/` separates directories; parts may not be empty, start or end with `.`,
/// or be a Windows device name such as `CON`, so `..` and absolute paths are
/// refused, and keys mean the same file on every platform. Keys are case
/// sensitive only where the file system is.
///
/// Writes go to a temporary file in the same directory that is then renamed
/// over the target, so readers see the old or the new value, never a mix.
/// Links (and Windows junctions) inside the root are refused rather than
/// followed. The check and the access are separate steps, so someone who can
/// change the directory at the same time can still race them: do not give
/// untrusted parties write access to the root. On Unix new files are readable
/// only by their owner.
#[derive(Debug, Clone)]
pub struct LocalFileStore {
    root: Arc<PathBuf>,
}

impl LocalFileStore {
    /// Opens `root`, creating it if needed. This blocks briefly on file I/O.
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref();
        create_dirs(root).map_err(|e| {
            Error::Config(format!("cannot create the store directory: {}", e.kind()))
        })?;
        let root = fs::canonicalize(root)
            .map_err(|e| Error::Config(format!("cannot open the store directory: {}", e.kind())))?;
        if !root.is_dir() {
            return Err(Error::Config("the store root is not a directory".into()));
        }
        Ok(Self { root: Arc::new(root) })
    }

    /// The root directory, resolved.
    pub fn root(&self) -> &Path {
        &self.root
    }

    async fn run<T: Send + 'static>(
        &self,
        work: impl FnOnce(&Path) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let root = Arc::clone(&self.root);
        tokio::task::spawn_blocking(move || work(&root))
            .await
            .map_err(|e| failed_with(format!("the file operation did not finish: {e}")))?
    }
}

fn failed_with(message: String) -> Error {
    Error::Transport { message, retryable: false }
}

/// Describes an I/O error without host paths.
fn failed(error: &io::Error) -> Error {
    let retryable = matches!(error.kind(), ErrorKind::Interrupted | ErrorKind::TimedOut);
    Error::Transport {
        message: format!("file store operation failed: {}", error.kind()),
        retryable,
    }
}

/// Splits a key into path parts, refusing anything unsafe or unportable.
fn parts(key: &str) -> Result<Vec<&str>> {
    let invalid = |why: &str| Err(Error::InvalidInput(format!("invalid store key: {why}")));
    if key.is_empty() {
        return invalid("it is empty");
    }
    if key.len() > MAX_KEY_BYTES {
        return invalid("it is too long");
    }
    if !key.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'/')) {
        return invalid("only ASCII letters, digits, `_`, `-`, `.` and `/` are allowed");
    }
    let parts: Vec<&str> = key.split('/').collect();
    for part in &parts {
        if part.is_empty() {
            return invalid("it is absolute or has an empty part");
        }
        if part.starts_with('.') || part.ends_with('.') {
            return invalid("a part starts or ends with `.`");
        }
        if part.len() > MAX_SEGMENT_BYTES {
            return invalid("a part is too long");
        }
        let stem = part.split('.').next().unwrap_or(part);
        if RESERVED.iter().any(|name| name.eq_ignore_ascii_case(stem)) {
            return invalid("a part is a reserved device name");
        }
    }
    Ok(parts)
}

/// Resolves a key, refusing links on the way. Returns the path and what is
/// there now, if anything.
fn resolve(root: &Path, parts: &[&str]) -> Result<(PathBuf, Option<Metadata>)> {
    let mut path = root.to_path_buf();
    let mut found = None;
    let mut missing = false;
    for part in parts {
        path.push(part);
        if missing {
            continue;
        }
        match fs::symlink_metadata(&path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(Error::InvalidInput(
                    "invalid store key: it passes through a link".into(),
                ));
            }
            Ok(meta) => found = Some(meta),
            Err(e) if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
                found = None;
                missing = true;
            }
            Err(e) => return Err(failed(&e)),
        }
    }
    if missing {
        found = None;
    }
    Ok((path, found))
}

fn create_dirs(path: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path)
}

fn create_temp(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

fn read(root: &Path, key: &str) -> Result<Option<Vec<u8>>> {
    let (path, found) = resolve(root, &parts(key)?)?;
    match found {
        Some(meta) if meta.is_file() => match fs::read(&path) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
            Err(e) => Err(failed(&e)),
        },
        _ => Ok(None),
    }
}

fn write(root: &Path, key: &str, value: &[u8]) -> Result<()> {
    let parts = parts(key)?;
    let (path, found) = resolve(root, &parts)?;
    if found.is_some_and(|meta| !meta.is_file()) {
        return Err(Error::InvalidInput("invalid store key: it names a directory".into()));
    }
    let Some(parent) = path.parent() else {
        return Err(Error::InvalidInput("invalid store key: it has no parent".into()));
    };
    create_dirs(parent).map_err(|e| failed(&e))?;
    // Check again: a link may have appeared while the directories were created.
    resolve(root, &parts)?;
    let temp = parent.join(format!(".tmp-{:016x}", fastrand::u64(..)));
    let written = create_temp(&temp).and_then(|mut file| {
        file.write_all(value)?;
        file.sync_all()
    });
    let renamed = written.and_then(|()| fs::rename(&temp, &path));
    if let Err(e) = renamed {
        let _ = fs::remove_file(&temp);
        return Err(failed(&e));
    }
    Ok(())
}

fn delete(root: &Path, key: &str) -> Result<()> {
    let (path, found) = resolve(root, &parts(key)?)?;
    match found {
        Some(meta) if meta.is_file() => match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
            Err(e) => Err(failed(&e)),
        },
        _ => Ok(()),
    }
}

/// Lists keys under `root` that start with `prefix`, skipping links,
/// temporary files and names that are not valid keys.
fn list(root: &Path, prefix: &str) -> Result<Vec<String>> {
    let mut keys = Vec::new();
    let mut pending = vec![(root.to_path_buf(), String::new())];
    while let Some((dir, key_dir)) = pending.pop() {
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            Err(e) => return Err(failed(&e)),
        };
        for entry in entries {
            let entry = entry.map_err(|e| failed(&e))?;
            let Ok(name) = entry.file_name().into_string() else { continue };
            let key = format!("{key_dir}{name}");
            if parts(&key).is_err() {
                continue;
            }
            let kind = entry.file_type().map_err(|e| failed(&e))?;
            if kind.is_dir() {
                let child = format!("{key}/");
                if child.starts_with(prefix) || prefix.starts_with(&child) {
                    pending.push((entry.path(), child));
                }
            } else if kind.is_file() && key.starts_with(prefix) {
                keys.push(key);
            }
        }
    }
    Ok(keys)
}

#[async_trait]
impl KeyValueStore<Vec<u8>> for LocalFileStore {
    async fn mget(&self, keys: &[String]) -> Result<Vec<Option<Vec<u8>>>> {
        for key in keys {
            parts(key)?;
        }
        let keys = keys.to_vec();
        self.run(move |root| keys.iter().map(|key| read(root, key)).collect()).await
    }

    async fn mset(&self, pairs: Vec<(String, Vec<u8>)>) -> Result<()> {
        for (key, _) in &pairs {
            parts(key)?;
        }
        self.run(move |root| pairs.iter().try_for_each(|(key, value)| write(root, key, value)))
            .await
    }

    async fn mdelete(&self, keys: &[String]) -> Result<()> {
        for key in keys {
            parts(key)?;
        }
        let keys = keys.to_vec();
        self.run(move |root| keys.iter().try_for_each(|key| delete(root, key))).await
    }

    async fn yield_keys(&self, prefix: Option<&str>) -> Result<KeyStream> {
        let prefix = prefix.unwrap_or_default().to_owned();
        let keys = self.run(move |root| list(root, &prefix)).await?;
        Ok(stream::iter(keys.into_iter().map(Ok)).boxed())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use futures::TryStreamExt;

    use super::*;

    /// A directory removed when dropped.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "langchain-core-store-{}-{:016x}",
                std::process::id(),
                fastrand::u64(..)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn keys(list: &[&str]) -> Vec<String> {
        list.iter().map(|k| (*k).to_owned()).collect()
    }

    #[tokio::test]
    async fn values_round_trip_through_files() {
        let dir = TempDir::new();
        let store = LocalFileStore::new(dir.0.join("store")).unwrap();
        store
            .mset(vec![
                ("a/b/one.bin".into(), b"1".to_vec()),
                ("a/two".into(), b"2".to_vec()),
                ("three".into(), Vec::new()),
            ])
            .await
            .unwrap();
        let got = store.mget(&keys(&["a/b/one.bin", "missing", "three", "a"])).await.unwrap();
        assert_eq!(got, vec![Some(b"1".to_vec()), None, Some(Vec::new()), None]);

        store.mset(vec![("a/two".into(), b"22".to_vec())]).await.unwrap();
        assert_eq!(store.mget(&keys(&["a/two"])).await.unwrap()[0], Some(b"22".to_vec()));

        let mut all: Vec<String> =
            store.yield_keys(None).await.unwrap().try_collect().await.unwrap();
        all.sort();
        assert_eq!(all, ["a/b/one.bin", "a/two", "three"]);
        let mut some: Vec<String> =
            store.yield_keys(Some("a/")).await.unwrap().try_collect().await.unwrap();
        some.sort();
        assert_eq!(some, ["a/b/one.bin", "a/two"]);
        let some: Vec<String> =
            store.yield_keys(Some("a/b/o")).await.unwrap().try_collect().await.unwrap();
        assert_eq!(some, ["a/b/one.bin"]);

        store.mdelete(&keys(&["a/two", "missing", "a"])).await.unwrap();
        assert_eq!(store.mget(&keys(&["a/two"])).await.unwrap()[0], None);
        assert!(dir.0.join("store/a/b/one.bin").is_file());
        // Writing over a directory is refused.
        assert!(store.mset(vec![("a/b".into(), b"x".to_vec())]).await.is_err());
        // No temporary files are left behind.
        let leftovers = fs::read_dir(dir.0.join("store/a")).unwrap().count();
        assert_eq!(leftovers, 1);
    }

    #[tokio::test]
    async fn unsafe_keys_are_refused() {
        let dir = TempDir::new();
        let store = LocalFileStore::new(&dir.0).unwrap();
        for key in [
            "",
            "../x",
            "a/../../x",
            "/etc/passwd",
            "a//b",
            "C:/x",
            "c:x",
            "a\\b",
            ".hidden",
            "a/.",
            "trailing.",
            "CON",
            "nul.txt",
            "a b",
            "\u{e9}",
        ] {
            let error = store.mset(vec![(key.into(), b"x".to_vec())]).await;
            assert!(matches!(error, Err(Error::InvalidInput(_))), "{key:?} was accepted");
            assert!(store.mget(&[key.to_owned()]).await.is_err(), "{key:?} was read");
            assert!(store.mdelete(&[key.to_owned()]).await.is_err(), "{key:?} was deleted");
        }
        assert!(store.mset(vec![("x".repeat(2000), Vec::new())]).await.is_err());
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn links_are_not_followed() {
        let dir = TempDir::new();
        let outside = TempDir::new();
        fs::write(outside.0.join("secret"), b"hunter2").unwrap();
        let store = LocalFileStore::new(&dir.0).unwrap();
        std::os::unix::fs::symlink(&outside.0, dir.0.join("out")).unwrap();
        std::os::unix::fs::symlink(outside.0.join("secret"), dir.0.join("file")).unwrap();
        assert!(store.mget(&keys(&["out/secret"])).await.is_err());
        assert!(store.mget(&keys(&["file"])).await.is_err());
        assert!(store.mset(vec![("out/new".into(), b"x".to_vec())]).await.is_err());
        assert!(store.mset(vec![("file".into(), b"x".to_vec())]).await.is_err());
        assert!(store.mdelete(&keys(&["file"])).await.is_err());
        let listed: Vec<String> =
            store.yield_keys(None).await.unwrap().try_collect().await.unwrap();
        assert!(listed.is_empty());
        assert_eq!(fs::read(outside.0.join("secret")).unwrap(), b"hunter2");
        assert!(!outside.0.join("new").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn files_are_private() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::new();
        let store = LocalFileStore::new(&dir.0).unwrap();
        store.mset(vec![("k".into(), b"v".to_vec())]).await.unwrap();
        let mode = fs::metadata(dir.0.join("k")).unwrap().permissions().mode();
        assert_eq!(mode & 0o077, 0);
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn junctions_are_not_followed() {
        let dir = TempDir::new();
        let outside = TempDir::new();
        fs::write(outside.0.join("secret"), b"hunter2").unwrap();
        let store = LocalFileStore::new(&dir.0).unwrap();
        let made = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(dir.0.join("out"))
            .arg(&outside.0)
            .output();
        if !made.is_ok_and(|o| o.status.success()) {
            return;
        }
        assert!(store.mget(&keys(&["out/secret"])).await.is_err());
        assert!(store.mset(vec![("out/new".into(), b"x".to_vec())]).await.is_err());
        let listed: Vec<String> =
            store.yield_keys(None).await.unwrap().try_collect().await.unwrap();
        assert!(listed.is_empty());
        assert!(!outside.0.join("new").exists());
    }
}
