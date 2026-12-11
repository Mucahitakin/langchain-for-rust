//! Identifiers and timestamps. Python `langgraph.checkpoint.base.id`.

use langchain_core::{Error, Result};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// 100-nanosecond intervals between 1582-10-15 and 1970-01-01.
const GREGORIAN_OFFSET: u64 = 0x01B2_1DD2_1381_4000;

static LAST: AtomicU64 = AtomicU64::new(0);

fn now_100ns() -> u64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let ticks = u64::try_from(since.as_nanos() / 100).unwrap_or(u64::MAX);
    ticks.saturating_add(GREGORIAN_OFFSET)
}

/// A UUID version 6 (time first, so that later identifiers sort after
/// earlier ones as text), with `clock_seq` in the clock sequence field.
/// Python `uuid6(clock_seq=...)`, used for checkpoint identifiers.
///
/// Identifiers made by one process are strictly increasing, even within
/// one clock tick.
pub fn uuid6(clock_seq: i64) -> String {
    let mut ticks = now_100ns();
    let mut last = LAST.load(Ordering::Relaxed);
    loop {
        let next = ticks.max(last.saturating_add(1));
        match LAST.compare_exchange_weak(last, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => {
                ticks = next;
                break;
            }
            Err(actual) => last = actual,
        }
    }
    let ticks = ticks & 0x0FFF_FFFF_FFFF_FFFF;
    let time_high = ticks >> 28;
    let time_mid = (ticks >> 12) & 0xFFFF;
    let time_low = (ticks & 0x0FFF) | 0x6000;
    // Python takes the clock sequence modulo 2**14.
    let clock = (u64::try_from(clock_seq.rem_euclid(1 << 14)).unwrap_or(0)) | 0x8000;
    let node = fastrand::u64(..) & 0xFFFF_FFFF_FFFF;
    format!("{time_high:08x}-{time_mid:04x}-{time_low:04x}-{clock:04x}-{node:012x}")
}

/// The 16 bytes of a UUID written as text, Python's `UUID(text).bytes`: hex
/// digits with optional hyphens, braces and `urn:uuid:` prefix. `None` for
/// text that is not a UUID.
pub fn uuid_bytes(text: &str) -> Option<[u8; 16]> {
    let hex = text.replace("urn:", "").replace("uuid:", "");
    let hex = hex.trim_matches(|c| c == '{' || c == '}').replace('-', "");
    if hex.len() != 32 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut bytes = [0u8; 16];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(hex.get(index * 2..index * 2 + 2)?, 16).ok()?;
    }
    Some(bytes)
}

/// The bytes a checkpoint identifier contributes to the identifiers derived
/// from it: Python's `UUID(checkpoint["id"]).bytes`. Python fails for an
/// identifier that is not a UUID (see [`checked_checkpoint_id_bytes`],
/// which graphs check first); this takes its text instead.
pub fn checkpoint_id_bytes(checkpoint_id: &str) -> Vec<u8> {
    uuid_bytes(checkpoint_id).map_or_else(|| checkpoint_id.as_bytes().to_vec(), |b| b.to_vec())
}

/// Python's `UUID(checkpoint_id).bytes`, failing as Python does for an
/// identifier that is not a UUID: `ValueError: badly formed hexadecimal UUID
/// string`.
pub fn checked_checkpoint_id_bytes(checkpoint_id: &str) -> Result<[u8; 16]> {
    uuid_bytes(checkpoint_id)
        .ok_or_else(|| Error::Value("badly formed hexadecimal UUID string".into()))
}

fn uuid_text(hex: &str) -> String {
    format!("{}-{}-{}-{}-{}", &hex[..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..32])
}

fn joined(namespace: &[u8], parts: &[&str]) -> Vec<u8> {
    let mut bytes = namespace.to_vec();
    for part in parts {
        bytes.extend_from_slice(part.as_bytes());
    }
    bytes
}

/// Python's `_interrupt_id`: the identifier of an interrupt of the task
/// whose checkpoint namespace is `task_ns`, raised when the task had
/// `answered` answers; with none, the hash of the namespace alone, as older
/// versions gave every interrupt.
pub fn interrupt_id(task_ns: &str, answered: usize) -> String {
    if answered == 0 {
        xxh3_128_hexdigest(task_ns.as_bytes())
    } else {
        xxh3_128_hexdigest(format!("{task_ns}|{answered}").as_bytes())
    }
}

/// The XXH3 128-bit hash of `data` in hex, Python's `xxh3_128_hexdigest`.
pub fn xxh3_128_hexdigest(data: &[u8]) -> String {
    format!("{:032x}", xxhash_rust::xxh3::xxh3_128(data))
}

/// A UUID-shaped identifier from the XXH3 hash of `namespace` followed by
/// `parts`, Python's `_xxhash_str` of `langgraph.pregel._algo`: how task
/// identifiers are derived from checkpoints of format version 2 and later.
pub fn xxhash_str(namespace: &[u8], parts: &[&str]) -> String {
    uuid_text(&xxh3_128_hexdigest(&joined(namespace, parts)))
}

/// A UUID-shaped identifier from the SHA-1 hash of `namespace` followed by
/// `parts`, Python's `_uuid5_str`: how task identifiers are derived from
/// checkpoints of format version 1.
pub fn uuid5_str(namespace: &[u8], parts: &[&str]) -> String {
    use sha1::{Digest, Sha1};
    let hex: String =
        Sha1::digest(joined(namespace, parts)).iter().map(|b| format!("{b:02x}")).collect();
    uuid_text(&hex)
}

/// Python's `uuid.uuid5(UUID(namespace), name)` as text: a name-based UUID
/// (version 5, SHA-1). A `namespace` that is not a UUID counts with its text,
/// as in [`checkpoint_id_bytes`].
pub fn uuid5(namespace: &str, name: &str) -> String {
    use sha1::{Digest, Sha1};
    let mut bytes = checkpoint_id_bytes(namespace);
    bytes.extend_from_slice(name.as_bytes());
    let digest = Sha1::digest(&bytes);
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&digest[..16]);
    uuid[6] = (uuid[6] & 0x0f) | 0x50;
    uuid[8] = (uuid[8] & 0x3f) | 0x80;
    let hex: String = uuid.iter().map(|b| format!("{b:02x}")).collect();
    uuid_text(&hex)
}

/// The identifier of a task, derived from the checkpoint it was scheduled
/// at as Python's `prepare_next_tasks` does: [`xxhash_str`] for checkpoints
/// of format version 2 and later, [`uuid5_str`] for version 1, of the
/// checkpoint identifier's bytes and `parts`.
pub fn task_id(version: u32, checkpoint_id: &str, parts: &[&str]) -> String {
    let namespace = checkpoint_id_bytes(checkpoint_id);
    if version > 1 { xxhash_str(&namespace, parts) } else { uuid5_str(&namespace, parts) }
}

/// A UUID-shaped identifier derived from `parts`, the same every time:
/// [`task_id`] of the latest checkpoint format, with the first part as the
/// checkpoint identifier.
pub fn hashed_id(parts: &[&str]) -> String {
    match parts.split_first() {
        Some((first, rest)) => task_id(super::base::CHECKPOINT_VERSION, first, rest),
        None => xxhash_str(&[], &[]),
    }
}

/// The time as Python's `datetime.now(timezone.utc).isoformat()` writes it,
/// e.g. `2024-07-31T12:34:56.789012+00:00`.
pub fn iso_now() -> String {
    let since = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    iso_from_micros(u64::try_from(since.as_micros()).unwrap_or(u64::MAX))
}

/// Microseconds since 1970 as ISO 8601 text in UTC.
pub fn iso_from_micros(micros: u64) -> String {
    let secs = micros / 1_000_000;
    let fraction = micros % 1_000_000;
    let days = i64::try_from(secs / 86_400).unwrap_or(0);
    let rest = secs % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{fraction:06}+00:00",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

/// Milliseconds since 1970 from ISO 8601 text written by [`iso_now`] or
/// Python; `None` if it cannot be read.
pub fn millis_from_iso(text: &str) -> Option<u64> {
    let (date, time) = text.split_once('T')?;
    let mut date = date.split('-');
    let year: i64 = date.next()?.parse().ok()?;
    let month: u32 = date.next()?.parse().ok()?;
    let day: u32 = date.next()?.parse().ok()?;
    let time = time.trim_end_matches('Z');
    let time = time.split(['+']).next()?;
    let mut clock = time.split(':');
    let hours: u64 = clock.next()?.parse().ok()?;
    let minutes: u64 = clock.next()?.parse().ok()?;
    let seconds = clock.next().unwrap_or("0");
    let (whole, fraction) = seconds.split_once('.').unwrap_or((seconds, "0"));
    let whole: u64 = whole.parse().ok()?;
    let millis: u64 = format!("{fraction:0<3}").get(..3)?.parse().ok()?;
    let days = u64::try_from(days_from_civil(year, month, day)).ok()?;
    Some(((days * 86_400 + hours * 3600 + minutes * 60 + whole) * 1000) + millis)
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = u32::try_from(doy - (153 * mp + 2) / 5 + 1).unwrap_or(1);
    let month = u32::try_from(if mp < 10 { mp + 3 } else { mp - 9 }).unwrap_or(1);
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let yoe = year.rem_euclid(400);
    let month = i64::from(month);
    let mp = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * mp + 2) / 5 + i64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_increase_and_look_like_uuids() {
        let ids: Vec<String> = (0..100).map(uuid6).collect();
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(ids[0].len(), 36);
        assert_eq!(&ids[0][14..15], "6");
    }

    #[test]
    fn derived_ids_match_python() {
        let cid = "1ef4f797-8335-6428-8001-8a1503f9b875";
        // Published XXH3-128 of nothing.
        assert_eq!(xxh3_128_hexdigest(b""), "99aa06d3014798d86001c324468d497f");
        // Python `uuid.uuid5(UUID(cid), ...)`.
        assert_eq!(uuid5(cid, "__interrupt__"), "7ec02035-2be8-5bc7-84a2-4181df242df5");
        assert_eq!(uuid5(cid, "__interrupt__:1"), "c64bd812-eed8-5ec3-a2ac-a7dbe12be2db");
        assert_eq!(uuid5(cid, "__input__"), "4e071109-2c36-539d-b060-078d7ab19805");
        // Python `_uuid5_str` and `_xxhash_str` of `langgraph.pregel._algo`.
        let parts = ["agent", "1", "agent", "__pregel_pull", "branch:to:agent"];
        assert_eq!(task_id(1, cid, &parts), "15393d0f-aedb-782b-b4ef-f192a226585d");
        assert_eq!(task_id(4, cid, &parts), "18ef54b0-c614-1eb7-8463-b0f715f6bf73");
        assert_eq!(
            hashed_id(&[cid, "tool", "2", "tool", "__pregel_push", "1"]),
            "ab89aa42-d6f5-f1c0-4c12-cf2639e9e096"
        );
        // Python's `UUID(...)` reads these spellings too.
        let bytes = uuid_bytes(cid);
        assert_eq!(uuid_bytes("{1EF4F797-8335-6428-8001-8A1503F9B875}"), bytes);
        assert_eq!(uuid_bytes("urn:uuid:1ef4f7978335642880018a1503f9b875"), bytes);
        assert_eq!(uuid_bytes("0190-1"), None);
        assert_eq!(checkpoint_id_bytes("0190-1"), b"0190-1".to_vec());
    }

    #[test]
    fn timestamps_round_trip() {
        let text = iso_from_micros(1_722_429_296_789_012);
        assert_eq!(text, "2024-07-31T12:34:56.789012+00:00");
        assert_eq!(millis_from_iso(&text), Some(1_722_429_296_789));
        assert_eq!(millis_from_iso("2000-03-01T00:00:00+00:00"), Some(951_868_800_000));
        assert_eq!(millis_from_iso("nonsense"), None);
    }
}
