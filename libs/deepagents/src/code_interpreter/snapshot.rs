//! Python's `langchain_quickjs._snapshot`: the saved state of a context in
//! the agent state, as a chain of `bsdiff4` patches, and its HMAC.
//!
//! The state holds the whole snapshot (base64 here, bytes in Python); what
//! is written to it is a record: `["snap", full]`, `["patch", bsdiff]`, or
//! `null` to clear it. As in Python, the key is kept in a `DeltaChannel`
//! with [`replay_chain`] as its reducer, so most checkpoints store only the
//! records written, and the whole snapshot every 100 updates.

use std::io::{Read, Write};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use hmac::{KeyInit, Mac};
use serde_json::{Value, json};
use sha2::Sha256;

/// State key of the saved context, Python's `_quickjs_snapshot_payload`.
pub const PAYLOAD_KEY: &str = "_quickjs_snapshot_payload";
/// State key of its signature, Python's `_quickjs_snapshot_hmac`.
pub const HMAC_KEY: &str = "_quickjs_snapshot_hmac";

const SNAP: &str = "snap";
const PATCH: &str = "patch";
const CLEAR: &str = "clear";
/// Python's `_HMAC_DOMAIN`.
const HMAC_DOMAIN: &[u8] = b"langchain-quickjs/snapshot-hmac/v1";
const BSDIFF_MAGIC: &[u8; 8] = b"BSDIFF40";

/// Bytes as the state keeps them.
pub(crate) fn encode(bytes: &[u8]) -> Value {
    Value::String(STANDARD.encode(bytes))
}

/// The bytes of a state value: `None` for nothing, `null`, or bad base64.
pub(crate) fn decode(value: Option<&Value>) -> Option<Vec<u8>> {
    let bytes = STANDARD.decode(value?.as_str()?).ok()?;
    (!bytes.is_empty()).then_some(bytes)
}

/// Python's `coerce_record`: a write as `(kind, blob)`, the blob being
/// bytes (base64 here); `null` clears. Anything else, such as a bare
/// string, is skipped. A chain (a list of records) is what two writes
/// combined before they are applied give.
fn records(write: &Value) -> Vec<(String, Vec<u8>)> {
    match write {
        Value::Null => vec![(CLEAR.to_owned(), Vec::new())],
        Value::Array(items) => match items.as_slice() {
            [Value::String(kind), Value::String(blob)] => match STANDARD.decode(blob) {
                Ok(blob) => vec![(kind.clone(), blob)],
                Err(_) => Vec::new(),
            },
            _ if !items.is_empty() && items.iter().all(|i| i.is_array() || i.is_null()) => {
                items.iter().flat_map(records).collect()
            }
            _ => Vec::new(),
        },
        _ => Vec::new(),
    }
}

fn record(kind: &str, blob: &[u8]) -> Value {
    json!([kind, STANDARD.encode(blob)])
}

/// Folds the records of `write` onto `base`, Python's loop in
/// `replay_snapshot_chain`: a patch that does not apply fails, as
/// `bsdiff4.patch` raises.
fn fold_records(mut base: Vec<u8>, write: &Value) -> langchain::Result<Vec<u8>> {
    for (kind, blob) in records(write) {
        match kind.as_str() {
            SNAP => base = blob,
            PATCH => {
                base = patch(&base, &blob).map_err(|e| {
                    langchain::Error::Value(format!(
                        "Failed to apply a QuickJS snapshot patch: {e}"
                    ))
                })?;
            }
            CLEAR => base.clear(),
            _ => {}
        }
    }
    Ok(base)
}

/// One write with the effect of `earlier` and then `later`: their records,
/// in order.
fn combine(earlier: Value, later: Value) -> Value {
    let mut chain: Vec<Value> =
        records(&earlier).iter().map(|(kind, blob)| record(kind, blob)).collect();
    chain.extend(records(&later).iter().map(|(kind, blob)| record(kind, blob)));
    Value::Array(chain)
}

/// Python's `replay_snapshot_chain`, the reducer of the `DeltaChannel`
/// of [`PAYLOAD_KEY`]: folds the records of every write, in order, onto the
/// whole snapshot (`null` for none, Python's `b""`).
pub(crate) fn replay_chain(state: Value, writes: Vec<Value>) -> langchain::Result<Value> {
    let mut base = decode(Some(&state)).unwrap_or_default();
    for write in &writes {
        base = fold_records(base, write)?;
    }
    Ok(if base.is_empty() { Value::Null } else { encode(&base) })
}

/// Keeps [`PAYLOAD_KEY`] in a `DeltaChannel`, Python's
/// `Annotated[bytes, DeltaChannel(replay_snapshot_chain)]` (its default
/// `snapshot_frequency` of 100); an empty snapshot is `null` here, `b""`
/// in Python.
pub(crate) fn register_channel() {
    langchain::agents::register_delta_reducer(
        PAYLOAD_KEY,
        langchain::agents::DeltaReducer {
            reduce: replay_chain,
            combine,
            empty: Value::Null,
            snapshot_frequency: 100,
        },
    );
}

/// Python's `encode_snapshot`: a patch against `prior` when that is
/// smaller than the snapshot, else the snapshot itself.
pub(crate) fn encode_snapshot(payload: &[u8], prior: &[u8]) -> Value {
    if prior.is_empty() {
        return record(SNAP, payload);
    }
    match diff(prior, payload) {
        Ok(patch) if patch.len() < payload.len() => record(PATCH, &patch),
        Ok(_) => record(SNAP, payload),
        Err(e) => {
            tracing::warn!("Failed to diff QuickJS snapshot; storing full anchor: {e}");
            record(SNAP, payload)
        }
    }
}

/// `offtout` of bsdiff: sign and magnitude, little-endian.
fn offtout(value: i64) -> [u8; 8] {
    if value >= 0 { value.to_le_bytes() } else { (value.unsigned_abs() | (1 << 63)).to_le_bytes() }
}

fn offtin(bytes: &[u8]) -> i64 {
    let mut word = [0u8; 8];
    word.copy_from_slice(&bytes[..8]);
    let value = u64::from_le_bytes(word);
    let magnitude = (value & !(1 << 63)) as i64;
    if value & (1 << 63) == 0 { magnitude } else { -magnitude }
}

fn compress(bytes: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut encoder = bzip2::write::BzEncoder::new(Vec::new(), bzip2::Compression::best());
    encoder.write_all(bytes)?;
    encoder.finish()
}

fn decompress(bytes: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::new();
    bzip2::read::BzDecoder::new(bytes).read_to_end(&mut out)?;
    Ok(out)
}

fn invalid(message: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message.to_owned())
}

/// `bsdiff4.diff`: a `BSDIFF40` patch from `old` to `new`.
pub(crate) fn diff(old: &[u8], new: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut raw = Vec::new();
    bsdiff::diff(old, new, &mut raw)?;
    // `bsdiff::diff` interleaves each control triple with its diff and extra
    // bytes; `BSDIFF40` keeps the three streams apart.
    let (mut control, mut differences, mut extra) = (Vec::new(), Vec::new(), Vec::new());
    let mut at = 0;
    while at < raw.len() {
        let triple = raw.get(at..at + 24).ok_or_else(|| invalid("truncated control"))?;
        let mix = offtin(&triple[..8]) as usize;
        let copy = offtin(&triple[8..16]) as usize;
        let seek = offtin(&triple[16..24]);
        control.extend_from_slice(&offtout(mix as i64));
        control.extend_from_slice(&offtout(copy as i64));
        control.extend_from_slice(&offtout(seek));
        at += 24;
        differences.extend_from_slice(raw.get(at..at + mix).ok_or_else(|| invalid("truncated"))?);
        at += mix;
        extra.extend_from_slice(raw.get(at..at + copy).ok_or_else(|| invalid("truncated"))?);
        at += copy;
    }
    let (control, differences, extra) =
        (compress(&control)?, compress(&differences)?, compress(&extra)?);
    let mut out = Vec::with_capacity(32 + control.len() + differences.len() + extra.len());
    out.extend_from_slice(BSDIFF_MAGIC);
    out.extend_from_slice(&offtout(control.len() as i64));
    out.extend_from_slice(&offtout(differences.len() as i64));
    out.extend_from_slice(&offtout(new.len() as i64));
    out.extend_from_slice(&control);
    out.extend_from_slice(&differences);
    out.extend_from_slice(&extra);
    Ok(out)
}

/// `bsdiff4.patch`: applies a `BSDIFF40` patch to `old`.
pub(crate) fn patch(old: &[u8], patch: &[u8]) -> std::io::Result<Vec<u8>> {
    if patch.len() < 32 || &patch[..8] != BSDIFF_MAGIC {
        return Err(invalid("bad patch header"));
    }
    let control_len = usize::try_from(offtin(&patch[8..16])).map_err(|_| invalid("bad header"))?;
    let diff_len = usize::try_from(offtin(&patch[16..24])).map_err(|_| invalid("bad header"))?;
    let new_len = usize::try_from(offtin(&patch[24..32])).map_err(|_| invalid("bad header"))?;
    let body = &patch[32..];
    let control = decompress(body.get(..control_len).ok_or_else(|| invalid("truncated"))?)?;
    let rest = &body[control_len..];
    let differences = decompress(rest.get(..diff_len).ok_or_else(|| invalid("truncated"))?)?;
    let extra = decompress(&rest[diff_len..])?;
    let mut new = Vec::with_capacity(new_len);
    let (mut old_at, mut diff_at, mut extra_at) = (0i64, 0usize, 0usize);
    for triple in control.as_chunks::<24>().0 {
        let mix = usize::try_from(offtin(&triple[..8])).map_err(|_| invalid("bad control"))?;
        let copy = usize::try_from(offtin(&triple[8..16])).map_err(|_| invalid("bad control"))?;
        let seek = offtin(&triple[16..24]);
        if new.len() + mix + copy > new_len {
            return Err(invalid("corrupt patch"));
        }
        let mixed =
            differences.get(diff_at..diff_at + mix).ok_or_else(|| invalid("corrupt patch"))?;
        for (offset, byte) in mixed.iter().enumerate() {
            let at = old_at + offset as i64;
            let base = usize::try_from(at).ok().and_then(|at| old.get(at)).copied().unwrap_or(0);
            new.push(byte.wrapping_add(base));
        }
        diff_at += mix;
        old_at += mix as i64;
        new.extend_from_slice(
            extra.get(extra_at..extra_at + copy).ok_or_else(|| invalid("corrupt patch"))?,
        );
        extra_at += copy;
        old_at += seek;
    }
    if new.len() != new_len {
        return Err(invalid("corrupt patch"));
    }
    Ok(new)
}

/// Python's `_signed_message`: the domain, the length-prefixed thread id,
/// and the snapshot.
fn signed_message(payload: &[u8], thread_id: &str) -> Vec<u8> {
    let id = thread_id.as_bytes();
    let mut message = Vec::with_capacity(HMAC_DOMAIN.len() + 8 + id.len() + payload.len());
    message.extend_from_slice(HMAC_DOMAIN);
    message.extend_from_slice(&(id.len() as u64).to_be_bytes());
    message.extend_from_slice(id);
    message.extend_from_slice(payload);
    message
}

/// Python's `sign_snapshot`: HMAC-SHA256 over the whole snapshot, bound to
/// the thread.
pub(crate) fn sign(key: &[u8], payload: &[u8], thread_id: &str) -> Vec<u8> {
    let Ok(mut mac) = hmac::Hmac::<Sha256>::new_from_slice(key) else { return Vec::new() };
    mac.update(&signed_message(payload, thread_id));
    mac.finalize().into_bytes().to_vec()
}

/// Python's `verify_snapshot`, in constant time.
pub(crate) fn verify(key: &[u8], payload: &[u8], thread_id: &str, tag: Option<&[u8]>) -> bool {
    let Some(tag) = tag.filter(|tag| !tag.is_empty()) else { return false };
    let Ok(mut mac) = hmac::Hmac::<Sha256>::new_from_slice(key) else { return false };
    mac.update(&signed_message(payload, thread_id));
    mac.verify_slice(tag).is_ok()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn snaps() -> Vec<Vec<u8>> {
        let mut base: Vec<u8> = (0..4000u32).map(|i| (i * 7 % 251) as u8).collect();
        let mut out = vec![base.clone()];
        for turn in 0..3u8 {
            base[100 + usize::from(turn) * 10] ^= 0xff;
            base.extend_from_slice(b"more state");
            out.push(base.clone());
        }
        out
    }

    fn chain(snaps: &[Vec<u8>]) -> Vec<Value> {
        let mut prior = Vec::new();
        snaps
            .iter()
            .map(|snap| {
                let write = encode_snapshot(snap, &prior);
                prior = snap.clone();
                write
            })
            .collect()
    }

    fn fold(state: Option<Value>, writes: &[Value]) -> Value {
        replay_chain(state.unwrap_or(Value::Null), writes.to_vec()).unwrap()
    }

    // test_snapshot.py

    #[test]
    fn the_chain_rebuilds_the_latest_snapshot() {
        let snaps = snaps();
        let chain = chain(&snaps);
        assert_eq!(chain[0][0], "snap");
        assert_eq!(chain[1][0], "patch");
        assert_eq!(decode(Some(&fold(None, &chain))).unwrap(), snaps[3]);
    }

    #[test]
    fn combined_writes_give_the_same_value() {
        let snaps = snaps();
        let chain = chain(&snaps);
        let whole = fold(None, &chain);
        let combined = combine(chain[1].clone(), chain[2].clone());
        let combined = combine(combined, chain[3].clone());
        let base = fold(None, &chain[..1]);
        assert_eq!(fold(Some(base), &[combined]), whole);
    }

    #[test]
    fn clear_and_anchor_reset_the_chain() {
        let snaps = snaps();
        let chain = chain(&snaps);
        assert_eq!(fold(None, &[chain.clone(), vec![Value::Null]].concat()), Value::Null);
        let other = b"other".to_vec();
        let anchored = fold(None, &[chain[0].clone(), record(SNAP, &other)]);
        assert_eq!(decode(Some(&anchored)).unwrap(), other);
        // Unrecognized writes, a bare string among them, are skipped.
        let bare = encode(b"bare");
        assert_eq!(
            fold(None, &[chain[0].clone(), json!(42), json!(["x"]), bare]),
            fold(None, &chain[..1])
        );
        // A patch that does not apply fails instead of resetting.
        assert!(replay_chain(Value::Null, vec![record(PATCH, b"junk")]).is_err());
    }

    #[test]
    fn a_patch_is_used_only_when_smaller() {
        assert_eq!(encode_snapshot(b"hello-world", b""), record(SNAP, b"hello-world"));
        let random: Vec<u8> = (0..64).map(|_| fastrand::u8(..)).collect();
        assert_eq!(encode_snapshot(&random, b"x"), record(SNAP, &random));
        let snaps = snaps();
        let Value::Array(write) = encode_snapshot(&snaps[1], &snaps[0]) else { panic!() };
        let blob = STANDARD.decode(write[1].as_str().unwrap()).unwrap();
        assert!(blob.len() < snaps[1].len());
        assert_eq!(patch(&snaps[0], &blob).unwrap(), snaps[1]);
    }

    #[test]
    fn signatures_bind_the_payload_key_and_thread() {
        let tag = sign(b"k", b"payload", "thread-1");
        assert!(verify(b"k", b"payload", "thread-1", Some(&tag)));
        assert!(!verify(b"k", b"payload", "thread-1", None));
        assert!(!verify(b"k", b"payload", "thread-1", Some(b"")));
        assert!(!verify(b"k", b"payload-EVIL", "thread-1", Some(&tag)));
        assert!(!verify(b"other", b"payload", "thread-1", Some(&tag)));
        assert!(!verify(b"k", b"payload", "thread-B", Some(&tag)));
        // The length prefix keeps (thread, payload) pairs apart.
        assert_ne!(sign(b"k", b"bc", "a"), sign(b"k", b"c", "ab"));
    }
}
