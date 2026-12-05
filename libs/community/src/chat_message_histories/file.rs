//! Conversation histories in JSON files, like `FileSystemChatMessageHistory`
//! of LangChain JS.

use std::fmt;
use std::fmt::Write as _;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::chat_history::ChatMessageHistory;
use langchain_core::messages::Message;
use langchain_core::{Error, Result};
use tokio::sync::Mutex;

/// Longest session id, in bytes.
const MAX_SESSION_BYTES: usize = 100;
/// Largest history file read.
const MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// The messages of one session in `{root}/{session}.json`, as a JSON array.
///
/// Session ids of ASCII letters, digits, `-` and `_` are used as file names
/// as they are; any other id (1 to 100 bytes) is hex-encoded behind a `~`,
/// so no id can reach outside the root directory or name a reserved
/// Windows device. Writes go to a temporary file that then replaces the old
/// one, so a crash never leaves a half-written history.
///
/// Histories made with [`session`](Self::session) share a lock, which
/// serializes their updates within the process. Separate processes writing
/// the same session may lose each other's turns (the last write wins).
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::chat_message_histories::FileChatMessageHistory;
/// use langchain_core::Message;
/// use langchain_core::chat_history::ChatMessageHistory;
///
/// let histories = FileChatMessageHistory::new("./chats", "default")?;
/// let history = histories.session("user-42")?;
/// history.add_message(Message::human("hello")).await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct FileChatMessageHistory {
    root: Arc<PathBuf>,
    session_id: String,
    lock: Arc<Mutex<()>>,
}

impl fmt::Debug for FileChatMessageHistory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileChatMessageHistory")
            .field("root", &self.root)
            .field("session_id", &self.session_id)
            .finish()
    }
}

impl FileChatMessageHistory {
    /// The history of `session_id` under `root`, which is created on the
    /// first write.
    pub fn new(root: impl Into<PathBuf>, session_id: &str) -> Result<Self> {
        file_name(session_id)?;
        Ok(Self {
            root: Arc::new(root.into()),
            session_id: session_id.to_owned(),
            lock: Arc::default(),
        })
    }

    /// The history of another session under the same root.
    pub fn session(&self, session_id: &str) -> Result<Self> {
        file_name(session_id)?;
        Ok(Self { session_id: session_id.to_owned(), ..self.clone() })
    }

    /// The session id.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// The file of this session.
    pub fn path(&self) -> PathBuf {
        // The id was checked when the history was made.
        self.root.join(file_name(&self.session_id).unwrap_or_default())
    }

    async fn blocking<T: Send + 'static>(
        &self,
        work: impl FnOnce(PathBuf) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let path = self.path();
        tokio::task::spawn_blocking(move || work(path))
            .await
            .map_err(|e| Error::Config(format!("file history task failed: {e}")))?
    }
}

/// `{id}.json` for plain ids, `~{hex}.json` for the rest.
fn file_name(session_id: &str) -> Result<String> {
    if session_id.is_empty() || session_id.len() > MAX_SESSION_BYTES {
        return Err(Error::InvalidInput(format!(
            "session ids must be 1 to {MAX_SESSION_BYTES} bytes"
        )));
    }
    let plain = session_id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    if plain && !is_reserved(session_id) {
        return Ok(format!("{session_id}.json"));
    }
    let mut name = String::from("~");
    for byte in session_id.bytes() {
        let _ = write!(name, "{byte:02x}");
    }
    name.push_str(".json");
    Ok(name)
}

/// Device names that Windows reserves whatever the extension.
fn is_reserved(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ((upper.starts_with("COM") || upper.starts_with("LPT"))
            && upper.len() == 4
            && upper.as_bytes()[3].is_ascii_digit())
}

fn io_error(what: &str, path: &Path, error: &std::io::Error) -> Error {
    let retryable = matches!(
        error.kind(),
        std::io::ErrorKind::Interrupted
            | std::io::ErrorKind::WouldBlock
            | std::io::ErrorKind::TimedOut
    );
    Error::Transport { message: format!("cannot {what} {}: {error}", path.display()), retryable }
}

fn read(path: &Path) -> Result<Vec<Message>> {
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(io_error("read", path, &e)),
    };
    let mut text = Vec::new();
    file.take(MAX_FILE_BYTES + 1).read_to_end(&mut text).map_err(|e| io_error("read", path, &e))?;
    if text.len() as u64 > MAX_FILE_BYTES {
        return Err(Error::LimitExceeded(format!(
            "history file {} is larger than {MAX_FILE_BYTES} bytes",
            path.display()
        )));
    }
    serde_json::from_slice(&text)
        .map_err(|e| Error::Parse(format!("unreadable history file {}: {e}", path.display())))
}

/// Writes `messages` to a temporary file next to `path`, then renames it
/// over `path`.
fn write(path: &Path, messages: &[Message]) -> Result<()> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(dir).map_err(|e| io_error("create", dir, &e))?;
    let text = serde_json::to_vec(messages)
        .map_err(|e| Error::InvalidInput(format!("messages cannot be encoded: {e}")))?;
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("history");
    let temporary = dir.join(format!(".{name}.{:016x}.tmp", fastrand::u64(..)));
    let result = (|| {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(|e| io_error("create", &temporary, &e))?;
        file.write_all(&text).map_err(|e| io_error("write", &temporary, &e))?;
        file.sync_all().map_err(|e| io_error("write", &temporary, &e))?;
        drop(file);
        std::fs::rename(&temporary, path).map_err(|e| io_error("replace", path, &e))
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

#[async_trait]
impl ChatMessageHistory for FileChatMessageHistory {
    async fn get_messages(&self) -> Result<Vec<Message>> {
        let _guard = self.lock.lock().await;
        self.blocking(|path| read(&path)).await
    }

    async fn add_messages(&self, messages: Vec<Message>) -> Result<()> {
        if messages.is_empty() {
            return Ok(());
        }
        let _guard = self.lock.lock().await;
        self.blocking(move |path| {
            let mut stored = read(&path)?;
            stored.extend(messages);
            write(&path, &stored)
        })
        .await
    }

    async fn clear(&self) -> Result<()> {
        let _guard = self.lock.lock().await;
        self.blocking(|path| match std::fs::remove_file(&path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                Err(io_error("delete", &path, &e))
            }
            _ => Ok(()),
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn temp_root() -> PathBuf {
        std::env::temp_dir().join(format!("lc-file-history-{:016x}", fastrand::u64(..)))
    }

    #[test]
    fn session_ids_become_safe_file_names() {
        assert_eq!(file_name("user-42_a").unwrap(), "user-42_a.json");
        assert_eq!(file_name("../x").unwrap(), "~2e2e2f78.json");
        assert_eq!(file_name("a/b").unwrap(), "~612f62.json");
        assert_eq!(file_name("CON").unwrap(), "~434f4e.json");
        assert_eq!(file_name("com1").unwrap(), "~636f6d31.json");
        assert_eq!(file_name("comx").unwrap(), "comx.json");
        assert_eq!(file_name("é").unwrap(), "~c3a9.json");
        assert!(file_name("").is_err());
        assert!(file_name(&"x".repeat(101)).is_err());
    }

    #[tokio::test]
    async fn stores_appends_and_clears() {
        let root = temp_root();
        let history = FileChatMessageHistory::new(&root, "s1").unwrap();
        assert!(history.get_messages().await.unwrap().is_empty());
        history.add_messages(vec![Message::human("hi"), Message::ai("hello")]).await.unwrap();
        history.add_message(Message::human("again")).await.unwrap();
        let other = history.session("weird/../id").unwrap();
        other.add_message(Message::human("other")).await.unwrap();
        assert!(other.path().starts_with(&root));

        let reopened = FileChatMessageHistory::new(&root, "s1").unwrap();
        let texts: Vec<String> =
            reopened.get_messages().await.unwrap().iter().map(Message::text).collect();
        assert_eq!(texts, ["hi", "hello", "again"]);
        assert_eq!(other.get_messages().await.unwrap().len(), 1);
        // No temporary files are left behind.
        let names: Vec<String> = std::fs::read_dir(&root)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names.len(), 2, "{names:?}");

        history.clear().await.unwrap();
        history.clear().await.unwrap();
        assert!(history.get_messages().await.unwrap().is_empty());
        std::fs::write(other.path(), b"not json").unwrap();
        assert!(matches!(other.get_messages().await, Err(Error::Parse(_))));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn concurrent_appends_are_serialized() {
        let root = temp_root();
        let history = FileChatMessageHistory::new(&root, "s").unwrap();
        let tasks: Vec<_> = (0..16)
            .map(|i| {
                let history = history.session("s").unwrap();
                tokio::spawn(async move {
                    history.add_message(Message::human(format!("m{i}"))).await.unwrap();
                })
            })
            .collect();
        for task in tasks {
            task.await.unwrap();
        }
        assert_eq!(history.get_messages().await.unwrap().len(), 16);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
