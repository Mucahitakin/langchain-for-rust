//! How checkpoints store [`DeltaChannel`](crate::channels::DeltaChannel)s,
//! Python's `langgraph.pregel._checkpoint`: a snapshot of the whole value
//! only at some steps, counted in checkpoint metadata, and the value rebuilt
//! from the writes saved since when a checkpoint without one is loaded.

use std::collections::{BTreeMap, BTreeSet};

use langchain_core::{Error, Result};
use langgraph_checkpoint::{
    ChannelVersions, CheckpointConfig, CheckpointMetadata, CheckpointSaver, DeltaChannelHistory,
    PendingWrite,
};
use serde_json::{Map, Value};

use crate::channels::{Channel, overwrite_value};

/// Key of checkpoint metadata with the counters of each delta channel,
/// Python's `counters_since_delta_snapshot`.
pub(crate) const COUNTERS: &str = "counters_since_delta_snapshot";

/// The entry of `versions_seen` that records versions advanced by
/// snapshots, Python's `SNAPSHOT_BUMPS`.
pub(crate) const SNAPSHOT_BUMPS: &str = "__snapshot_bumps__";

/// Steps after which a delta channel snapshots even without updates,
/// Python's `DELTA_MAX_SUPERSTEPS_SINCE_SNAPSHOT` (environment variable
/// `LANGGRAPH_DELTA_MAX_SUPERSTEPS_SINCE_SNAPSHOT`, default 5000).
pub(crate) fn max_supersteps() -> u64 {
    std::env::var("LANGGRAPH_DELTA_MAX_SUPERSTEPS_SINCE_SNAPSHOT")
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(5000)
}

/// For each delta channel, the updates and the steps since its last
/// snapshot.
pub(crate) type Counters = BTreeMap<String, (u64, u64)>;

/// The counters saved in `metadata`, stored as `[updates, steps]`.
pub(crate) fn counters(metadata: &CheckpointMetadata) -> Counters {
    let Some(Value::Object(map)) = metadata.extra.get(COUNTERS) else { return Counters::new() };
    map.iter()
        .filter_map(|(channel, pair)| {
            let pair = pair.as_array()?;
            let updates = pair.first()?.as_u64()?;
            let steps = pair.get(1)?.as_u64()?;
            Some((channel.clone(), (updates, steps)))
        })
        .collect()
}

/// Saves the counters that are not zero in `metadata`, and removes the key
/// if all are, as Python's `_put_checkpoint`.
pub(crate) fn set_counters(metadata: &mut CheckpointMetadata, counters: &Counters) {
    let non_zero: Map<String, Value> = counters
        .iter()
        .filter(|(_, counts)| **counts != (0, 0))
        .map(|(channel, (updates, steps))| {
            (channel.clone(), Value::Array(vec![(*updates).into(), (*steps).into()]))
        })
        .collect();
    if non_zero.is_empty() {
        metadata.extra.remove(COUNTERS);
    } else {
        metadata.extra.insert(COUNTERS.to_owned(), Value::Object(non_zero));
    }
}

/// The counters one step later, Python's per-step bump: every delta channel
/// counts a step, and an update if `updated` has it.
pub(crate) fn next_counters<'a>(
    previous: &Counters,
    deltas: impl IntoIterator<Item = &'a String>,
    updated: &BTreeSet<String>,
) -> Counters {
    deltas
        .into_iter()
        .map(|channel| {
            let (mut updates, steps) = previous.get(channel).copied().unwrap_or((0, 0));
            if updated.contains(channel) {
                updates += 1;
            }
            (channel.clone(), (updates, steps + 1))
        })
        .collect()
}

/// Python's `delta_channels_to_snapshot`: the delta channels with a version
/// whose updates reached their snapshot frequency, or whose steps reached
/// [`max_supersteps`].
pub(crate) fn due<'a>(
    deltas: impl IntoIterator<Item = (&'a String, usize)>,
    counters: &Counters,
    versions: &ChannelVersions,
) -> BTreeSet<String> {
    let limit = max_supersteps();
    deltas
        .into_iter()
        .filter(|(channel, _)| versions.contains_key(*channel))
        .filter(|(channel, frequency)| {
            let (updates, steps) = counters.get(*channel).copied().unwrap_or((0, 0));
            updates >= u64::try_from(*frequency).unwrap_or(u64::MAX) || steps >= limit
        })
        .map(|(channel, _)| channel.clone())
        .collect()
}

/// Python's `delta_channels_with_pending_writes`: the delta channels that
/// `writes` write to.
pub(crate) fn with_pending_writes(
    is_delta: &dyn Fn(&str) -> bool,
    writes: &[PendingWrite],
) -> BTreeSet<String> {
    writes.iter().filter(|(_, channel, _)| is_delta(channel)).map(|(_, c, _)| c.clone()).collect()
}

/// Python's `delta_channels_overwritten`: the delta channels that `update`
/// (an update as JSON) sets with an overwrite.
pub(crate) fn overwritten(is_delta: &dyn Fn(&str) -> bool, update: &Value) -> BTreeSet<String> {
    let Value::Object(fields) = update else { return BTreeSet::new() };
    fields
        .iter()
        .filter(|(channel, value)| is_delta(channel) && overwrite_value(value).is_some())
        .map(|(channel, _)| channel.clone())
        .collect()
}

/// The two keys of the snapshot marks of `channel` read by `node`.
fn bump_keys(node: &str, channel: &str) -> (String, String) {
    (format!("{node}|{channel}"), format!("{node}:{channel}"))
}

/// Python's `_mark_bumps_seen`: a version bump that only stores a snapshot
/// is not a write, so whoever had seen a bumped channel's old version sees
/// the new one; [`SNAPSHOT_BUMPS`] keeps the new version and the one the
/// node really read. `bumped` maps a channel to its old (if any) and new
/// version; `trigger_to_nodes` the channels to the nodes they start.
pub(crate) fn mark_bumps_seen(
    versions_seen: &BTreeMap<String, ChannelVersions>,
    bumped: &BTreeMap<String, (Option<String>, String)>,
    trigger_to_nodes: &BTreeMap<String, Vec<String>>,
) -> BTreeMap<String, ChannelVersions> {
    if bumped.is_empty() {
        return versions_seen.clone();
    }
    let mut out = versions_seen.clone();
    for (channel, (old, _)) in bumped {
        if old.is_none() {
            for node in trigger_to_nodes.get(channel).into_iter().flatten() {
                out.entry(node.clone()).or_default();
            }
        }
    }
    let mut marks = versions_seen.get(SNAPSHOT_BUMPS).cloned().unwrap_or_default();
    let nodes: Vec<String> = out.keys().filter(|node| *node != SNAPSHOT_BUMPS).cloned().collect();
    for node in nodes {
        for (channel, (old, new)) in bumped {
            let seen = out.get(&node).and_then(|seen| seen.get(channel)).cloned();
            if seen != *old {
                continue;
            }
            let (advanced, read) = bump_keys(&node, channel);
            if let Some(old) = old
                && marks.get(&advanced) != Some(old)
            {
                marks.insert(read, old.clone());
            }
            marks.insert(advanced, new.clone());
            out.entry(node.clone()).or_default().insert(channel.clone(), new.clone());
        }
    }
    if !marks.is_empty() {
        out.insert(SNAPSHOT_BUMPS.to_owned(), marks);
    }
    out
}

/// Python's `versions_seen_without_bumps`: `versions_seen` as the nodes read
/// it, an entry a snapshot advanced put back to the version the node read,
/// or removed if it read none.
pub(crate) fn versions_seen_without_bumps(
    versions_seen: &BTreeMap<String, ChannelVersions>,
) -> BTreeMap<String, ChannelVersions> {
    let Some(marks) = versions_seen.get(SNAPSHOT_BUMPS).filter(|marks| !marks.is_empty()) else {
        return versions_seen.clone();
    };
    let mut out = BTreeMap::new();
    for (node, seen) in versions_seen {
        if node == SNAPSHOT_BUMPS {
            continue;
        }
        let entry: &mut ChannelVersions = out.entry(node.clone()).or_default();
        for (channel, version) in seen {
            let (advanced, read) = bump_keys(node, channel);
            if marks.get(&advanced) != Some(version) {
                entry.insert(channel.clone(), version.clone());
            } else if let Some(read) = marks.get(&read) {
                entry.insert(channel.clone(), read.clone());
            }
        }
    }
    out
}

/// Python's `_delta_channels_to_replay`: the channels among `channels` whose
/// value the checkpoint does not store although it has a version for them.
pub(crate) fn to_replay<'a>(
    channels: impl IntoIterator<Item = (&'a String, &'a Box<dyn Channel>)>,
    values: &Map<String, Value>,
    versions: &ChannelVersions,
) -> Vec<String> {
    channels
        .into_iter()
        .filter(|(key, channel)| {
            channel.replays_writes() && versions.contains_key(*key) && !values.contains_key(*key)
        })
        .map(|(key, _)| key.clone())
        .collect()
}

/// The histories of `channels` up to the checkpoint of `config`, read with
/// `saver`, Python's `get_delta_channel_history` call of
/// `channels_from_checkpoint`; fails as Python does without a saver.
pub(crate) async fn histories(
    saver: Option<&dyn CheckpointSaver>,
    config: &CheckpointConfig,
    channels: &[String],
) -> Result<BTreeMap<String, DeltaChannelHistory>> {
    if channels.is_empty() {
        return Ok(BTreeMap::new());
    }
    let Some(saver) = saver else {
        let names: Vec<String> = channels.iter().map(|c| format!("'{c}'")).collect();
        return Err(Error::Value(format!(
            "DeltaChannel [{}] has history to replay but no checkpointer or config was passed \
             to read it",
            names.join(", ")
        )));
    };
    saver.get_delta_channel_history(config, channels).await
}

/// Restores `channels` from saved `values`, rebuilding those in `histories`
/// from their history, Python's `channels_from_checkpoint`.
pub(crate) fn restore<'a>(
    channels: impl IntoIterator<Item = (&'a String, &'a Box<dyn Channel>)>,
    values: &Map<String, Value>,
    histories: &BTreeMap<String, DeltaChannelHistory>,
) -> Result<BTreeMap<String, Box<dyn Channel>>> {
    channels
        .into_iter()
        .map(|(key, spec)| {
            let channel = match histories.get(key) {
                Some(history) => {
                    let writes = history.writes.iter().map(|(_, _, value)| value.clone());
                    spec.replay(history.seed.clone(), writes.collect())?
                }
                None => spec.from_checkpoint(values.get(key).cloned())?,
            };
            Ok((key.clone(), channel))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    #[test]
    fn counters_round_trip_without_zeros() {
        let mut metadata = CheckpointMetadata::default();
        let counters = Counters::from([("a".to_owned(), (2, 3)), ("b".to_owned(), (0, 0))]);
        set_counters(&mut metadata, &counters);
        assert_eq!(metadata.extra[COUNTERS], json!({"a": [2, 3]}));
        assert_eq!(super::counters(&metadata), Counters::from([("a".to_owned(), (2, 3))]));
        set_counters(&mut metadata, &Counters::from([("a".to_owned(), (0, 0))]));
        assert!(!metadata.extra.contains_key(COUNTERS));
        let names = ["a".to_owned(), "b".to_owned()];
        let next = next_counters(&counters, &names, &BTreeSet::from(["b".to_owned()]));
        assert_eq!(next, Counters::from([("a".to_owned(), (2, 4)), ("b".to_owned(), (1, 1))]));
    }

    #[test]
    fn bumps_are_marked_and_read_back() {
        let seen = BTreeMap::from([
            ("n".to_owned(), ChannelVersions::from([("x".to_owned(), "1".to_owned())])),
            ("m".to_owned(), ChannelVersions::from([("x".to_owned(), "0".to_owned())])),
        ]);
        let bumped = BTreeMap::from([("x".to_owned(), (Some("1".to_owned()), "2".to_owned()))]);
        let marked = mark_bumps_seen(&seen, &bumped, &BTreeMap::new());
        assert_eq!(marked["n"]["x"], "2");
        assert_eq!(marked["m"]["x"], "0");
        assert_eq!(marked[SNAPSHOT_BUMPS]["n|x"], "2");
        assert_eq!(marked[SNAPSHOT_BUMPS]["n:x"], "1");
        assert_eq!(versions_seen_without_bumps(&marked), seen);
    }
}
