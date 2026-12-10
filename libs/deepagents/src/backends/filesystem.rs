//! Files in a directory of the host.

use std::io::{ErrorKind, Read, Write};
use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use cap_std::ambient_authority;
use cap_std::fs::{Dir, OpenOptions};
use langchain::agents::AgentUpdate;
use langchain::{Error, Result};

use super::base::{Backend, Entry, Run};
use crate::VirtualPath;

/// Directory entries visited by one listing.
const MAX_VISITED: usize = 200_000;

/// Keeps files in one directory of the host and cannot leave it.
///
/// The directory is opened once and every path is resolved inside it. Links are
/// refused, so that permissions cannot be avoided through another name. Hard
/// links cannot be recognized: do not put any to protected files in the directory.
///
/// The agent changes real files. Keep secrets out of the directory, and consider
/// requiring approval for writes.
#[derive(Clone)]
pub struct FilesystemBackend {
    root: Arc<Dir>,
    max_file_bytes: u64,
}

impl FilesystemBackend {
    /// Opens an existing directory.
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        let root = Dir::open_ambient_dir(&root, ambient_authority())
            .map_err(|e| Error::Config(format!("cannot open the directory: {e}")))?;
        Ok(Self { root: Arc::new(root), max_file_bytes: 10 * 1024 * 1024 })
    }

    /// Sets the largest file that is read or written. The default is 10 MiB.
    #[must_use]
    pub fn with_max_file_bytes(mut self, bytes: u64) -> Self {
        self.max_file_bytes = bytes;
        self
    }

    /// Runs file operations on a thread where blocking is allowed.
    async fn run<T: Send + 'static>(
        &self,
        path: &VirtualPath,
        work: impl FnOnce(&Dir, &VirtualPath) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let (root, path) = (Arc::clone(&self.root), path.clone());
        tokio::task::spawn_blocking(move || {
            check_parts(&root, &path)?;
            work(&root, &path)
        })
        .await
        .map_err(|e| Error::Tool(format!("the file operation failed: {e}")))?
    }
}

impl FilesystemBackend {
    /// Reads a file, or `None` if it does not exist.
    pub async fn read_raw(&self, path: &VirtualPath) -> Result<Option<Vec<u8>>> {
        let max = self.max_file_bytes;
        self.run(path, move |root, path| {
            match root.metadata(path.relative()) {
                Ok(found) if found.is_file() => {}
                Ok(_) => return Err(Error::Tool("this is not a file".into())),
                Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
                Err(e) => return Err(failed(&e)),
            }
            let file = root.open(path.relative()).map_err(|e| failed(&e))?;
            let mut bytes = Vec::new();
            // Checked while reading, because the file may grow.
            file.take(max + 1).read_to_end(&mut bytes).map_err(|e| failed(&e))?;
            if bytes.len() as u64 > max {
                return Err(Error::Tool(format!("the file is larger than {max} bytes")));
            }
            Ok(Some(bytes))
        })
        .await
    }

    /// Writes a file; fails if it exists and `replace` is false.
    pub async fn write_raw(
        &self,
        path: &VirtualPath,
        content: Vec<u8>,
        replace: bool,
    ) -> Result<()> {
        if content.len() as u64 > self.max_file_bytes {
            return Err(Error::Tool(format!("more than {} bytes", self.max_file_bytes)));
        }
        self.run(path, move |root, path| {
            if path.relative().is_empty() {
                return Err(Error::Tool("the path names no file".into()));
            }
            if let Some((dir, _)) = path.relative().rsplit_once('/') {
                root.create_dir_all(dir).map_err(|e| failed(&e))?;
            }
            let mut options = OpenOptions::new();
            options.write(true);
            if replace {
                options.create(true).truncate(true);
            } else {
                options.create_new(true);
            }
            let mut file = root.open_with(path.relative(), &options).map_err(|e| failed(&e))?;
            file.write_all(&content).map_err(|e| failed(&e))
        })
        .await
    }
}
/// Refuses links and short names, which would be second names for a file.
fn check_parts(root: &Dir, path: &VirtualPath) -> Result<()> {
    let mut so_far = String::new();
    for part in path.relative().split('/').filter(|part| !part.is_empty()) {
        if cfg!(windows) && is_short_name(part) {
            return Err(Error::Tool("names like `NAME~1` are not allowed".into()));
        }
        if !so_far.is_empty() {
            so_far.push('/');
        }
        so_far.push_str(part);
        match root.symlink_metadata(&so_far) {
            Ok(found) if found.is_symlink() => {
                return Err(Error::Tool("the path contains a link, which is not allowed".into()));
            }
            Ok(_) => {}
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(failed(&e)),
        }
    }
    Ok(())
}

fn is_short_name(part: &str) -> bool {
    let stem = part.split('.').next().unwrap_or(part);
    stem.rsplit_once('~')
        .is_some_and(|(_, n)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// Describes an error without host paths.
fn failed(error: &std::io::Error) -> Error {
    Error::Tool(match error.kind() {
        ErrorKind::NotFound => "there is no such file".into(),
        ErrorKind::AlreadyExists => "the file already exists".into(),
        ErrorKind::PermissionDenied => "the system denied access".into(),
        ErrorKind::IsADirectory => "this is a directory".into(),
        ErrorKind::NotADirectory => "a part of the path is a file, not a directory".into(),
        kind => format!("the file operation failed: {kind}"),
    })
}

/// Lists a directory in order, without links and names that cannot be used.
fn children(root: &Dir, dir: &VirtualPath) -> Result<Vec<Entry>> {
    let entries = match dir.relative() {
        "" => root.entries(),
        path => root.read_dir(path),
    };
    let entries = match entries {
        Ok(entries) => entries,
        Err(e) if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
            return Ok(Vec::new());
        }
        Err(e) => return Err(failed(&e)),
    };
    let mut found = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| failed(&e))?;
        let kind = entry.file_type().map_err(|e| failed(&e))?;
        let path = entry.file_name().to_str().and_then(|name| dir.join(name).ok());
        if let Some(path) = path.filter(|_| kind.is_dir() || kind.is_file()) {
            found.push(Entry { path, is_dir: kind.is_dir() });
        }
    }
    found.sort();
    Ok(found)
}

#[async_trait]
impl Backend for FilesystemBackend {
    async fn list(&self, dir: &VirtualPath, _: Run<'_>) -> Result<Vec<Entry>> {
        self.run(dir, children).await
    }

    /// Links are refused, so a path has no other name; one with a link
    /// cannot be resolved.
    fn real_path(&self, path: &VirtualPath) -> Result<VirtualPath> {
        check_parts(&self.root, path)?;
        Ok(path.clone())
    }

    async fn files(&self, dir: &VirtualPath, limit: usize, _: Run<'_>) -> Result<Vec<VirtualPath>> {
        self.run(dir, move |root, dir| {
            let path = dir.relative();
            if !path.is_empty() && root.symlink_metadata(path).is_ok_and(|m| m.is_file()) {
                return Ok(vec![dir.clone()]);
            }
            let (mut found, mut visited) = (Vec::new(), 0);
            let mut waiting = vec![dir.clone()];
            while let Some(dir) = waiting.pop() {
                let entries = children(root, &dir)?;
                visited += entries.len();
                // Reversed, so that the stack returns them in order.
                for entry in entries.into_iter().rev() {
                    if entry.is_dir {
                        waiting.push(entry.path);
                    } else {
                        found.push(entry.path);
                    }
                }
                if visited > MAX_VISITED {
                    return Err(Error::Tool("the directory is too large to search".into()));
                }
                if found.len() >= limit {
                    break;
                }
            }
            found.sort();
            found.truncate(limit);
            Ok(found)
        })
        .await
    }

    async fn read(&self, path: &VirtualPath, run: Run<'_>) -> Result<Option<String>> {
        let Some(bytes) = self.read_bytes(path, run).await? else { return Ok(None) };
        String::from_utf8(bytes)
            .map(Some)
            .map_err(|_| Error::Tool("this is not a UTF-8 text file".into()))
    }

    async fn read_bytes(&self, path: &VirtualPath, _: Run<'_>) -> Result<Option<Vec<u8>>> {
        self.read_raw(path).await
    }

    async fn write(
        &self,
        path: &VirtualPath,
        content: String,
        replace: bool,
        _: Run<'_>,
    ) -> Result<AgentUpdate> {
        self.write_raw(path, content.into_bytes(), replace).await?;
        Ok(AgentUpdate::default())
    }

    async fn write_bytes(
        &self,
        path: &VirtualPath,
        content: Vec<u8>,
        replace: bool,
        _: Run<'_>,
    ) -> Result<AgentUpdate> {
        self.write_raw(path, content, replace).await?;
        Ok(AgentUpdate::default())
    }
    async fn delete(&self, path: &VirtualPath, _: Run<'_>) -> Result<AgentUpdate> {
        self.run(path, |root, path| {
            if path.relative().is_empty() {
                return Err(Error::Tool("the top directory cannot be deleted".into()));
            }
            let found = root.symlink_metadata(path.relative()).map_err(|e| failed(&e))?;
            let result = if found.is_dir() {
                root.remove_dir_all(path.relative())
            } else {
                root.remove_file(path.relative())
            };
            result.map_err(|e| failed(&e))
        })
        .await?;
        Ok(AgentUpdate::default())
    }
}
