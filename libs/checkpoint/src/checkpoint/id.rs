//! Identifiers and timestamps. Python `langgraph.checkpoint.base.id`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};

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

/// A UUID-shaped identifier derived from `parts`, the same every time.
/// Python derives task identifiers this way (with xxHash).
pub fn hashed_id(parts: &[&str]) -> String {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(u64::try_from(part.len()).unwrap_or(u64::MAX).to_be_bytes());
        hasher.update(part.as_bytes());
    }
    let digest = hasher.finalize();
    let hex: String = digest.iter().take(16).map(|b| format!("{b:02x}")).collect();
    format!("{}-{}-{}-{}-{}", &hex[..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..32])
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
        assert_eq!(hashed_id(&["a", "b"]), hashed_id(&["a", "b"]));
        assert_ne!(hashed_id(&["ab", ""]), hashed_id(&["a", "b"]));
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
