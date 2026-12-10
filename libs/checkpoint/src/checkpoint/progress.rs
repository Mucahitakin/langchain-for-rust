//! How graphs lay out their state, schedule and task progress in
//! checkpoints and pending writes, as Python LangGraph does.
//!
//! * Each field of the state is a channel (`__root__` holds a state that is
//!   not a JSON object).
//! * A node that runs next without an argument is the channel
//!   `branch:to:{node}` holding `null`; runs with their own argument are the
//!   list in [`TASKS`] (Python's `Send` packets, here
//!   `{"node": ..., "arg": ...}`); new input waiting to be applied is the
//!   channel `__start__`.
//! * A join waiting for nodes is the channel `join:{a+b}:{to}` holding the
//!   nodes that already arrived.
//! * A task's result is written as one write per field of its update, a
//!   `branch:to:{node}` write per node it goes to and a [`TASKS`] write per
//!   run with an argument, or [`NO_WRITES`] if there is none of these. Its
//!   interrupts, answers and error are the [`INTERRUPT`], [`RESUME`] and
//!   [`ERROR`] writes.

use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

use super::base::{
    ERROR, INTERRUPT, NO_WRITES, NULL_TASK_ID, PendingWrite, RESUME, SCHEDULED, TASKS, Task,
    TaskProgress,
};
use super::id::hashed_id;

/// Prefix of the channels that schedule a node.
pub const BRANCH_PREFIX: &str = "branch:to:";
/// Prefix of the channels of joins.
pub const JOIN_PREFIX: &str = "join:";
/// Channel of new input, and name of the task that applies it.
pub const START: &str = "__start__";
/// Channel of a state that is not a JSON object.
pub const ROOT: &str = "__root__";
/// Python `PULL`: tasks scheduled through channels.
pub const PULL: &str = "__pregel_pull";
/// Python `PUSH`: tasks with their own argument.
pub const PUSH: &str = "__pregel_push";

/// Whether `channel` is bookkeeping rather than a field of the state.
pub fn is_reserved(channel: &str) -> bool {
    channel.starts_with(BRANCH_PREFIX)
        || channel.starts_with(JOIN_PREFIX)
        || channel == TASKS
        || channel == START
}

/// The channels of a serialized state.
pub fn state_channels(state: Value) -> Map<String, Value> {
    match state {
        Value::Object(map) => map,
        other => Map::from_iter([(ROOT.to_owned(), other)]),
    }
}

/// The serialized state held by `channel_values`.
pub fn state_from_channels(values: &Map<String, Value>) -> Value {
    if let Some(root) = values.get(ROOT) {
        return root.clone();
    }
    Value::Object(
        values
            .iter()
            .filter(|(k, _)| !is_reserved(k))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
    )
}

/// Python's `task_path_str((PULL, node))`.
pub fn pull_path(node: &str) -> String {
    format!("~{PULL}, {node}")
}

/// Python's `task_path_str((PUSH, index))`.
pub fn push_path(index: usize) -> String {
    format!("~{PUSH}, {index:010}")
}

/// The identifier of the task of `node` scheduled by checkpoint
/// `checkpoint_id` (its step `step`) in namespace `ns`, the same every time
/// it is computed.
pub fn pull_task_id(checkpoint_id: &str, ns: &str, step: i64, node: &str) -> String {
    hashed_id(&[checkpoint_id, ns, &step.to_string(), PULL, node])
}

/// The identifier of run `index` with its own argument.
pub fn push_task_id(checkpoint_id: &str, ns: &str, step: i64, node: &str, index: usize) -> String {
    hashed_id(&[checkpoint_id, ns, &step.to_string(), PUSH, node, &index.to_string()])
}

/// The path of each task, in the order [`scheduled_tasks`] gives them.
pub fn task_paths(tasks: &[Task]) -> Vec<String> {
    let mut pushes = 0;
    tasks
        .iter()
        .map(|task| match task.arg {
            Some(_) if task.node != START => {
                pushes += 1;
                push_path(pushes - 1)
            }
            _ => pull_path(&task.node),
        })
        .collect()
}

/// Puts tasks in the order Python runs and applies them: the input first,
/// then nodes without an argument by name, then runs with an argument in
/// the order they were sent. A node scheduled twice without an argument runs
/// once.
pub fn sort_tasks(tasks: &mut Vec<Task>) {
    let mut seen = std::collections::HashSet::new();
    tasks.retain(|task| {
        (task.arg.is_some() && task.node != START) || seen.insert(task.node.clone())
    });
    let rank = |task: &Task| match (&task.arg, task.node.as_str()) {
        (_, START) => 0,
        (None, _) => 1,
        (Some(_), _) => 2,
    };
    // Stable, so sends keep their order.
    tasks.sort_by(|a, b| {
        rank(a).cmp(&rank(b)).then_with(|| match rank(a) {
            1 => a.node.cmp(&b.node),
            _ => std::cmp::Ordering::Equal,
        })
    });
}

/// Gives tasks in the order of [`sort_tasks`] their identifiers.
pub fn assign_task_ids(tasks: &mut [Task], checkpoint_id: &str, ns: &str, step: i64) {
    let mut pushes = 0;
    for task in tasks {
        task.id = match task.arg {
            Some(_) if task.node != START => {
                pushes += 1;
                push_task_id(checkpoint_id, ns, step, &task.node, pushes - 1)
            }
            _ => pull_task_id(checkpoint_id, ns, step, &task.node),
        };
    }
}

/// Writes the schedule into `values`: `branch:to:` channels, [`TASKS`] and
/// the input under [`START`] (as the argument of a `__start__` task).
pub fn schedule_channels(values: &mut Map<String, Value>, tasks: &[Task]) {
    let mut sends = Vec::new();
    for task in tasks {
        match (&task.arg, task.node.as_str()) {
            (Some(input), START) => {
                values.insert(START.to_owned(), input.clone());
            }
            (None, node) => {
                values.insert(format!("{BRANCH_PREFIX}{node}"), Value::Null);
            }
            (Some(arg), node) => sends.push(json!({"node": node, "arg": arg})),
        }
    }
    if !sends.is_empty() {
        values.insert(TASKS.to_owned(), Value::Array(sends));
    }
}

/// The tasks scheduled by `values`, with their identifiers, in the order of
/// [`sort_tasks`].
pub fn scheduled_tasks(
    values: &Map<String, Value>,
    checkpoint_id: &str,
    ns: &str,
    step: i64,
) -> Vec<Task> {
    let mut tasks = Vec::new();
    if let Some(input) = values.get(START) {
        tasks.push(Task { id: String::new(), node: START.into(), arg: Some(input.clone()) });
    }
    let mut pulls: Vec<&str> =
        values.keys().filter_map(|key| key.strip_prefix(BRANCH_PREFIX)).collect();
    pulls.sort_unstable();
    tasks.extend(pulls.into_iter().map(|node| Task {
        id: String::new(),
        node: node.into(),
        arg: None,
    }));
    for send in values.get(TASKS).and_then(Value::as_array).into_iter().flatten() {
        let node = send.get("node").and_then(Value::as_str).unwrap_or_default();
        let arg = send.get("arg").cloned().unwrap_or(Value::Null);
        tasks.push(Task { id: String::new(), node: node.into(), arg: Some(arg) });
    }
    assign_task_ids(&mut tasks, checkpoint_id, ns, step);
    tasks
}

/// The channel of a join of `from` into `to`. Python's
/// `join:{"+".join(starts)}:{end}`.
pub fn join_channel<'a>(from: impl IntoIterator<Item = &'a str>, to: &str) -> String {
    format!("{JOIN_PREFIX}{}:{to}", from.into_iter().collect::<Vec<_>>().join("+"))
}

/// Writes of a node's result, given as `{"update": ..., "goto": [...]}`.
pub fn result_writes(result: &Value) -> Vec<(String, Value)> {
    let mut writes = Vec::new();
    match result.get("update") {
        None | Some(Value::Null) => {}
        Some(Value::Object(fields)) if !fields.is_empty() && !fields.contains_key(ROOT) => {
            writes.extend(fields.iter().map(|(k, v)| (k.clone(), v.clone())));
        }
        Some(other) => writes.push((ROOT.to_owned(), other.clone())),
    }
    for goto in result.get("goto").and_then(Value::as_array).into_iter().flatten() {
        if let Some(node) = goto.get("Node").and_then(Value::as_str) {
            writes.push((format!("{BRANCH_PREFIX}{node}"), Value::Null));
        } else if let Some(send) = goto.get("Send") {
            writes.push((TASKS.to_owned(), send.clone()));
        }
    }
    if writes.is_empty() {
        writes.push((NO_WRITES.to_owned(), Value::Null));
    }
    writes
}

/// The result `{"update": ..., "goto": [...]}` of the output writes of one
/// task; `None` if it has none.
pub fn result_from_writes<'a>(
    writes: impl IntoIterator<Item = (&'a str, &'a Value)>,
) -> Option<Value> {
    let mut finished = false;
    let mut fields = Map::new();
    let mut root = None;
    let mut goto = Vec::new();
    for (channel, value) in writes {
        match channel {
            ERROR | INTERRUPT | RESUME | SCHEDULED => continue,
            NO_WRITES => {}
            ROOT => root = Some(value.clone()),
            TASKS => goto.push(json!({ "Send": value })),
            _ => match channel.strip_prefix(BRANCH_PREFIX) {
                Some(node) => goto.push(json!({ "Node": node })),
                None => {
                    fields.insert(channel.to_owned(), value.clone());
                }
            },
        }
        finished = true;
    }
    if !finished {
        return None;
    }
    let update = match root {
        Some(root) => root,
        None if fields.is_empty() => Value::Null,
        None => Value::Object(fields),
    };
    Some(json!({"update": update, "goto": goto}))
}

/// The progress of each task that wrote something. Python
/// `read_task_statuses`: writes of [`NULL_TASK_ID`] are input to the step,
/// not a task's, and are left out.
pub fn read_progress(writes: &[PendingWrite]) -> BTreeMap<String, TaskProgress> {
    let mut by_task: BTreeMap<String, Vec<(&str, &Value)>> = BTreeMap::new();
    for (task, channel, value) in writes.iter().filter(|(task, ..)| task != NULL_TASK_ID) {
        by_task.entry(task.clone()).or_default().push((channel, value));
    }
    by_task
        .into_iter()
        .map(|(task, writes)| {
            let mut progress = TaskProgress::default();
            for (channel, value) in &writes {
                match *channel {
                    RESUME => progress.answers = list(value),
                    INTERRUPT => {
                        progress.interrupts = list(value)
                            .into_iter()
                            .filter_map(|v| serde_json::from_value(v).ok())
                            .collect();
                    }
                    ERROR => {
                        progress.error = match value {
                            Value::Null => None,
                            Value::String(text) => Some(text.clone()),
                            other => Some(other.to_string()),
                        };
                    }
                    _ => {}
                }
            }
            progress.result = result_from_writes(writes);
            (task, progress)
        })
        .collect()
}

/// The answer of a `Command(resume=...)` that names no interrupt, saved as
/// the [`RESUME`] write of [`NULL_TASK_ID`]: Python gives it to the first
/// question that has no answer of its own, also when the step is run again
/// after a failure, until the step is done.
pub fn null_resume(writes: &[PendingWrite]) -> Option<Value> {
    writes
        .iter()
        .find(|(task, channel, _)| task == NULL_TASK_ID && channel == RESUME)
        .map(|(.., value)| value.clone())
}

fn list(value: &Value) -> Vec<Value> {
    match value {
        Value::Array(items) => items.clone(),
        Value::Null => Vec::new(),
        other => vec![other.clone()],
    }
}

/// The writes that bring the stored progress of a task from `before` to
/// `after`: special writes that changed, and the result once it exists.
pub fn progress_writes(before: &TaskProgress, after: &TaskProgress) -> Vec<(String, Value)> {
    let mut writes = Vec::new();
    if after.answers != before.answers {
        writes.push((RESUME.to_owned(), Value::Array(after.answers.clone())));
    }
    if after.interrupts != before.interrupts {
        let interrupts = after.interrupts.iter().filter_map(|i| serde_json::to_value(i).ok());
        writes.push((INTERRUPT.to_owned(), Value::Array(interrupts.collect())));
    }
    if after.error != before.error {
        writes.push((ERROR.to_owned(), after.error.clone().map_or(Value::Null, Value::String)));
    }
    if let (None, Some(result)) = (&before.result, &after.result) {
        writes.extend(result_writes(result));
    }
    writes
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn task(node: &str, arg: Option<Value>) -> Task {
        Task { id: String::new(), node: node.into(), arg }
    }

    #[test]
    fn schedules_round_trip_in_python_order() {
        let mut tasks = vec![
            task("b", None),
            task("s", Some(json!(1))),
            task("a", None),
            task("b", None),
            task("s", Some(json!(2))),
        ];
        sort_tasks(&mut tasks);
        assign_task_ids(&mut tasks, "c", "", 3);
        let nodes: Vec<_> = tasks.iter().map(|t| (t.node.as_str(), t.arg.clone())).collect();
        assert_eq!(nodes, [("a", None), ("b", None), ("s", Some(json!(1))), ("s", Some(json!(2)))]);
        let mut values = state_channels(json!({"x": 1}));
        schedule_channels(&mut values, &tasks);
        assert_eq!(scheduled_tasks(&values, "c", "", 3), tasks);
        assert_eq!(state_from_channels(&values), json!({"x": 1}));
        assert_ne!(scheduled_tasks(&values, "d", "", 3)[0].id, tasks[0].id);
        assert_eq!(task_paths(&tasks)[2], "~__pregel_push, 0000000000");
        assert_eq!(task_paths(&tasks)[0], "~__pregel_pull, a");
        let root = state_channels(json!([1]));
        assert_eq!(state_from_channels(&root), json!([1]));
    }

    #[test]
    fn progress_round_trips_through_writes() {
        let result =
            json!({"update": {"x": 1}, "goto": [{"Node": "n"}, {"Send": {"node": "m", "arg": 2}}]});
        let after = TaskProgress {
            answers: vec![json!("yes")],
            interrupts: vec![],
            result: Some(result.clone()),
            error: Some("boom".into()),
        };
        let writes = progress_writes(&TaskProgress::default(), &after);
        let pending: Vec<PendingWrite> =
            writes.into_iter().map(|(c, v)| ("t".to_owned(), c, v)).collect();
        assert_eq!(read_progress(&pending)["t"], after);
        for update in [json!(null), json!([1]), json!({})] {
            let result = json!({"update": update, "goto": []});
            let writes = result_writes(&result);
            let back = result_from_writes(writes.iter().map(|(c, v)| (c.as_str(), v)));
            let expected =
                if update == json!({}) { json!({"update": {}, "goto": []}) } else { result };
            assert_eq!(back.unwrap(), expected);
        }
        assert_eq!(result_from_writes([(ERROR, &json!("x"))]), None);
    }
}
