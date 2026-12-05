//! Where a loader reads from: a path or an in-memory buffer.

use std::borrow::Cow;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use crate::{Error, Result};

/// Name used as `source` for buffers without an explicit name.
pub(crate) const DEFAULT_BYTES_SOURCE: &str = "<bytes>";

/// The input of a loader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Input {
    /// A file on disk.
    Path(PathBuf),
    /// An in-memory buffer.
    Bytes {
        /// The contents.
        data: Vec<u8>,
        /// Reported as the `source` metadata entry.
        name: String,
    },
}

impl Input {
    /// A file on disk.
    pub fn path(path: impl Into<PathBuf>) -> Self {
        Self::Path(path.into())
    }

    /// An in-memory buffer whose `source` is `<bytes>` until renamed.
    pub fn bytes(data: impl Into<Vec<u8>>) -> Self {
        Self::Bytes { data: data.into(), name: DEFAULT_BYTES_SOURCE.to_owned() }
    }

    /// The value of the `source` metadata entry.
    pub fn source_name(&self) -> String {
        match self {
            Self::Path(path) => path.to_string_lossy().into_owned(),
            Self::Bytes { name, .. } => name.clone(),
        }
    }

    /// Renames an in-memory buffer. Paths are left unchanged.
    pub(crate) fn rename(&mut self, new_name: String) {
        if let Self::Bytes { name, .. } = self {
            *name = new_name;
        }
    }

    /// Reads everything, failing if there are more than `max_bytes`.
    pub(crate) fn read(&self, max_bytes: u64) -> Result<Cow<'_, [u8]>> {
        match self {
            Self::Bytes { data, .. } => {
                check_len(data.len() as u64, max_bytes, &self.source_name())?;
                Ok(Cow::Borrowed(data))
            }
            Self::Path(path) => {
                let mut reader = self.reader(max_bytes)?;
                let mut data = Vec::new();
                reader.read_to_end(&mut data).map_err(|e| map_io(path, e, max_bytes))?;
                Ok(Cow::Owned(data))
            }
        }
    }

    /// Reads everything as UTF-8. Invalid sequences are an error unless `lossy` is set, in
    /// which case they become U+FFFD.
    pub(crate) fn read_string(&self, max_bytes: u64, lossy: bool) -> Result<String> {
        let data = self.read(max_bytes)?;
        decode(data.into_owned(), lossy, &self.source_name())
    }

    /// A reader that fails once more than `max_bytes` were read.
    pub(crate) fn reader(&self, max_bytes: u64) -> Result<Box<dyn Read + Send + '_>> {
        match self {
            Self::Bytes { data, .. } => {
                check_len(data.len() as u64, max_bytes, &self.source_name())?;
                Ok(Box::new(data.as_slice()))
            }
            Self::Path(path) => {
                let file =
                    File::open(path).map_err(|source| Error::Io { path: path.clone(), source })?;
                let len = file
                    .metadata()
                    .map_err(|source| Error::Io { path: path.clone(), source })?
                    .len();
                check_len(len, max_bytes, &self.source_name())?;
                Ok(Box::new(BoundedReader { inner: file, remaining: max_bytes }))
            }
        }
    }

    /// The path, when reading from disk.
    pub(crate) fn as_path(&self) -> Option<&Path> {
        match self {
            Self::Path(path) => Some(path),
            Self::Bytes { .. } => None,
        }
    }
}

pub(crate) fn decode(data: Vec<u8>, lossy: bool, source_name: &str) -> Result<String> {
    match String::from_utf8(data) {
        Ok(text) => Ok(text),
        Err(error) if lossy => Ok(String::from_utf8_lossy(error.as_bytes()).into_owned()),
        Err(error) => Err(Error::InvalidUtf8 {
            source_name: source_name.to_owned(),
            offset: error.utf8_error().valid_up_to(),
        }),
    }
}

fn check_len(len: u64, max_bytes: u64, source_name: &str) -> Result<()> {
    if len > max_bytes {
        return Err(too_large(source_name, max_bytes));
    }
    Ok(())
}

fn too_large(source_name: &str, max_bytes: u64) -> Error {
    Error::LimitExceeded(format!("{source_name} is larger than {max_bytes} bytes"))
}

/// Marker stored inside the [`io::Error`] a [`BoundedReader`] returns.
#[derive(Debug)]
pub(crate) struct SizeLimitHit;

impl std::fmt::Display for SizeLimitHit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("size limit reached")
    }
}

impl std::error::Error for SizeLimitHit {}

/// Maps an IO error, turning a [`SizeLimitHit`] into [`Error::LimitExceeded`].
pub(crate) fn map_io(path: &Path, error: io::Error, max_bytes: u64) -> Error {
    if is_limit_hit(&error) {
        return too_large(&path.to_string_lossy(), max_bytes);
    }
    Error::Io { path: path.to_path_buf(), source: error }
}

pub(crate) fn is_limit_hit(error: &io::Error) -> bool {
    error.get_ref().is_some_and(|inner| inner.is::<SizeLimitHit>())
}

/// Fails instead of reading past the limit, so a file that grows while read is still capped.
struct BoundedReader<R> {
    inner: R,
    remaining: u64,
}

impl<R: Read> Read for BoundedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        // Allow one byte beyond the limit so reaching it exactly is not an error.
        let allowed = usize::try_from(self.remaining.saturating_add(1)).unwrap_or(usize::MAX);
        let len = buf.len().min(allowed);
        let read = self.inner.read(&mut buf[..len])?;
        let read_u64 = read as u64;
        if read_u64 > self.remaining {
            return Err(io::Error::other(SizeLimitHit));
        }
        self.remaining -= read_u64;
        Ok(read)
    }
}
