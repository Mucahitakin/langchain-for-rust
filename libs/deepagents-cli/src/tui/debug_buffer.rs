//! In-memory ring buffer of recent log records for the Debug Console:
//! Python's `_debug_buffer.py`. A [`tracing`] subscriber stands in for the
//! `logging.Handler` on the `deepagents_code` package logger.

use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

/// Python's `DEFAULT_CAPACITY`: records kept per level.
pub const DEFAULT_CAPACITY: usize = 1000;

/// Python's `LOG_LEVELS`.
pub const LOG_LEVELS: [(&str, u8); 5] =
    [("DEBUG", 10), ("INFO", 20), ("WARNING", 30), ("ERROR", 40), ("CRITICAL", 50)];

/// Python's `InMemoryLogRecord`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogRecord {
    /// `HH:MM:SS,mmm`.
    pub timestamp: String,
    /// `INFO`, `WARNING`, ...
    pub level: String,
    /// The numeric level.
    pub levelno: u8,
    /// The logger (dotted module path).
    pub logger: String,
    /// The message.
    pub message: String,
}

impl LogRecord {
    /// Python's `plain_line`.
    pub fn plain_line(&self) -> String {
        format!("{} {} {} {}", self.timestamp, self.level, self.logger, self.message)
    }
}

/// Python's `InMemoryLogBuffer`: bounded per-level retention, so a burst of
/// one level cannot evict the others.
#[derive(Debug)]
pub struct LogBuffer {
    capacity: usize,
    levels: BTreeMap<String, VecDeque<(u64, LogRecord)>>,
    total: u64,
}

impl LogBuffer {
    /// A buffer keeping `capacity` records per level.
    pub fn new(capacity: usize) -> Self {
        Self { capacity: capacity.max(1), levels: BTreeMap::new(), total: 0 }
    }

    /// Python's `emit`.
    pub fn push(&mut self, record: LogRecord) {
        let key = if LOG_LEVELS.iter().any(|(name, _)| *name == record.level) {
            record.level.clone()
        } else {
            "_other".to_owned()
        };
        let bucket = self.levels.entry(key).or_default();
        if bucket.len() == self.capacity {
            bucket.pop_front();
        }
        bucket.push_back((self.total, record));
        self.total += 1;
    }

    /// Python's `total_emitted`.
    pub fn total_emitted(&self) -> u64 {
        self.total
    }

    /// Python's `snapshot_records_since`: records with a sequence number at
    /// least `index`, in emission order, and the total.
    pub fn snapshot_records_since(&self, index: u64) -> (Vec<LogRecord>, u64) {
        let mut tagged: Vec<&(u64, LogRecord)> =
            self.levels.values().flatten().filter(|(seq, _)| *seq >= index).collect();
        tagged.sort_by_key(|(seq, _)| *seq);
        (tagged.into_iter().map(|(_, r)| r.clone()).collect(), self.total)
    }
}

static BUFFER: OnceLock<Mutex<LogBuffer>> = OnceLock::new();

/// Python's `get_log_buffer` (always installed here).
pub fn log_buffer() -> &'static Mutex<LogBuffer> {
    BUFFER.get_or_init(|| Mutex::new(LogBuffer::new(DEFAULT_CAPACITY)))
}

/// Records since `index` and the total, from the global buffer.
pub fn records_since(index: u64) -> (Vec<LogRecord>, u64) {
    log_buffer().lock().map(|b| b.snapshot_records_since(index)).unwrap_or_default()
}

/// The total emitted to the global buffer.
pub fn total_emitted() -> u64 {
    log_buffer().lock().map(|b| b.total_emitted()).unwrap_or_default()
}

fn level_name(level: Level) -> (&'static str, u8) {
    match level {
        Level::ERROR => ("ERROR", 40),
        Level::WARN => ("WARNING", 30),
        Level::INFO => ("INFO", 20),
        Level::DEBUG | Level::TRACE => ("DEBUG", 10),
    }
}

/// The package logger's threshold: `DEEPAGENTS_CODE_LOG_LEVEL`, else INFO
/// (Python's `install_log_buffer`).
fn threshold() -> u8 {
    let level = std::env::var("DEEPAGENTS_CODE_LOG_LEVEL").unwrap_or_default().to_uppercase();
    LOG_LEVELS.iter().find(|(name, _)| *name == level).map_or(20, |(_, n)| *n)
}

/// Whether DEBUG records reach the buffer (Python's `_debug_records_enabled`).
pub fn debug_records_enabled() -> bool {
    threshold() <= 10
}

#[derive(Default)]
struct MessageVisitor {
    message: String,
    fields: String,
}

impl Visit for MessageVisitor {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message.push_str(value);
        } else {
            let _ = write!(self.fields, " {}={value}", field.name());
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            let _ = write!(self.message, "{value:?}");
        } else {
            let _ = write!(self.fields, " {}={value:?}", field.name());
        }
    }
}

/// A subscriber feeding the buffer from this crate's events (Python's
/// handler on the package logger, which child loggers reach).
#[derive(Debug)]
pub struct BufferSubscriber {
    threshold: u8,
    next_span: AtomicU64,
}

impl Default for BufferSubscriber {
    fn default() -> Self {
        Self { threshold: threshold(), next_span: AtomicU64::new(1) }
    }
}

impl Subscriber for BufferSubscriber {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.target().starts_with("deepagents_cli")
            && level_name(*metadata.level()).1 >= self.threshold
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        Id::from_u64(self.next_span.fetch_add(1, Ordering::Relaxed))
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let metadata = event.metadata();
        let mut visitor = MessageVisitor::default();
        event.record(&mut visitor);
        let (level, levelno) = level_name(*metadata.level());
        let record = LogRecord {
            timestamp: chrono::Local::now().format("%H:%M:%S,%3f").to_string(),
            level: level.to_owned(),
            levelno,
            logger: metadata.target().replace("::", "."),
            message: format!("{}{}", visitor.message, visitor.fields),
        };
        if let Ok(mut buffer) = log_buffer().lock() {
            buffer.push(record);
        }
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

/// Python's `install_log_buffer`: installs the subscriber unless one is set.
pub fn install() {
    let _ = tracing::subscriber::set_global_default(BufferSubscriber::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(level: &str, message: &str) -> LogRecord {
        LogRecord {
            timestamp: "00:00:00,000".into(),
            level: level.into(),
            levelno: 20,
            logger: "deepagents_cli".into(),
            message: message.into(),
        }
    }

    #[test]
    fn retention_is_per_level() {
        let mut buffer = LogBuffer::new(2);
        buffer.push(record("WARNING", "w"));
        for i in 0..5 {
            buffer.push(record("DEBUG", &i.to_string()));
        }
        let (records, total) = buffer.snapshot_records_since(0);
        assert_eq!(total, 6);
        let messages: Vec<&str> = records.iter().map(|r| r.message.as_str()).collect();
        assert_eq!(messages, ["w", "3", "4"]);
        assert!(buffer.snapshot_records_since(6).0.is_empty());
    }
}
