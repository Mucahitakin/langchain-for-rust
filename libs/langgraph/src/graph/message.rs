//! The messages reducer, LangGraph's `langgraph.graph.message`.

use std::collections::{HashMap, HashSet};

use langchain_core::utils::uuid4;
use langchain_core::{Error, Message, RemoveMessage, Result};

/// Id of a [`RemoveMessage`] that removes every message before it,
/// LangGraph's `REMOVE_ALL_MESSAGES`.
pub const REMOVE_ALL_MESSAGES: &str = "__remove_all__";

/// A [`Message::Remove`] that clears the conversation: in an update, every
/// message before it (in state and earlier in the update) is dropped, and
/// the messages after it are what remains.
pub fn remove_all_messages() -> Message {
    Message::Remove(RemoveMessage::new(REMOVE_ALL_MESSAGES))
}

/// Merges two lists of messages, updating existing messages by id: LangGraph's
/// `add_messages` reducer.
///
/// - Messages without an id, in `left` and in `right`, get a random UUID
///   (Python's `str(uuid.uuid4())`); an empty id is kept, as in Python.
/// - If `right` holds a [`RemoveMessage`] whose id is [`REMOVE_ALL_MESSAGES`],
///   the result is the messages of `right` after the last such one; nothing
///   else is merged.
/// - Otherwise a message of `right` whose id is already in the list replaces
///   that message in place, and any other is appended.
/// - A [`RemoveMessage`] removes the message with its id. Removing an id
///   that is in neither list is an [`Error::Value`], like Python's
///   `ValueError`. A message added again after its removal in the same
///   `right` is kept.
///
/// The result never contains a [`Message::Remove`].
pub fn add_messages(left: Vec<Message>, right: Vec<Message>) -> Result<Vec<Message>> {
    let mut left = left;
    add_messages_into(&mut left, right)?;
    Ok(left)
}

/// [`add_messages`] with Python's `format` argument
/// (`add_messages(left, right, format=...)`).
///
/// With `Some("langchain-openai")` the merged messages are converted to
/// OpenAI's message format and back (`convert_to_messages(
/// convert_to_openai_messages(merged))`), so their contents are strings,
/// `text` blocks, `image_url` blocks and the like. As in Python, the
/// round trip drops the ids (`include_id=False`), and the messages kept
/// after a [`REMOVE_ALL_MESSAGES`] are returned unformatted.
///
/// # Errors
///
/// [`Error::Value`] for a format other than `"langchain-openai"` (an empty
/// one means none, as in Python), and the errors of [`add_messages`] and of
/// the conversions.
pub fn add_messages_with_format(
    left: Vec<Message>,
    right: Vec<Message>,
    format: Option<&str>,
) -> Result<Vec<Message>> {
    let remove_all =
        right.iter().any(|m| matches!(m, Message::Remove(m) if m.id == REMOVE_ALL_MESSAGES));
    let merged = add_messages(left, right)?;
    if remove_all {
        return Ok(merged);
    }
    match format {
        Some("langchain-openai") => {
            let openai = langchain_core::messages::convert_to_openai_messages(&merged)?;
            langchain_core::messages::convert_to_messages(&openai)
        }
        Some(other) if !other.is_empty() => Err(Error::Value(format!(
            "Unrecognized format={}. Expected one of 'langchain-openai', None.",
            langchain_core::utils::python::repr_value(&serde_json::Value::from(other))
        ))),
        _ => Ok(merged),
    }
}

/// [`add_messages`] that changes `left` in place, for [`State::apply`]
/// implementations. On error `left` keeps its messages (with ids assigned).
///
/// [`State::apply`]: crate::State::apply
pub fn add_messages_into(left: &mut Vec<Message>, right: Vec<Message>) -> Result<()> {
    let mut right = right;
    for message in left.iter_mut() {
        ensure_id(message);
    }
    let mut remove_all = None;
    for (index, message) in right.iter_mut().enumerate() {
        ensure_id(message);
        if matches!(message, Message::Remove(m) if m.id == REMOVE_ALL_MESSAGES) {
            remove_all = Some(index);
        }
    }
    if let Some(index) = remove_all {
        *left = right.split_off(index + 1);
        return Ok(());
    }

    // Check removals first, so that an error leaves `left` as it was.
    let mut known: HashSet<&str> = left.iter().filter_map(Message::id).collect();
    for message in &right {
        let id = message.id().unwrap_or_default();
        if matches!(message, Message::Remove(_)) {
            if !known.contains(id) {
                return Err(Error::Value(format!(
                    "Attempting to delete a message with an ID that doesn't exist ('{id}')"
                )));
            }
        } else {
            known.insert(id);
        }
    }

    let mut by_id: HashMap<String, usize> = left
        .iter()
        .enumerate()
        .filter_map(|(index, m)| m.id().map(|id| (id.to_owned(), index)))
        .collect();
    let mut to_remove: HashSet<String> = HashSet::new();
    for message in right {
        let id = message.id().unwrap_or_default().to_owned();
        let is_removal = matches!(message, Message::Remove(_));
        match by_id.get(&id) {
            Some(_) if is_removal => {
                to_remove.insert(id);
            }
            Some(&index) => {
                to_remove.remove(&id);
                left[index] = message;
            }
            None => {
                by_id.insert(id, left.len());
                left.push(message);
            }
        }
    }
    if !to_remove.is_empty() {
        left.retain(|m| m.id().is_none_or(|id| !to_remove.contains(id)));
    }
    Ok(())
}

/// The reducer of a [`DeltaChannel`](crate::channels::DeltaChannel) of
/// messages, LangGraph's (experimental) `_messages_delta_reducer`: all the
/// writes of a batch in one pass, so that replaying them in other batches
/// gives the same list.
///
/// Each write is a list of messages or one message. The messages after the
/// last [`REMOVE_ALL_MESSAGES`] replace everything before; a message without
/// an id is appended, a [`RemoveMessage`] removes the message with its id
/// (if there is one: unlike [`add_messages`], an unknown id is not an
/// error), and a message with a known id replaces that message. Ids are not
/// assigned here: as in Python, writes get theirs before they are saved.
pub fn messages_delta_reducer(state: Vec<Message>, writes: Vec<Vec<Message>>) -> Vec<Message> {
    let mut messages: Vec<Message> = writes.into_iter().flatten().collect();
    let mut state = state;
    if let Some(index) = messages
        .iter()
        .rposition(|m| matches!(m, Message::Remove(m) if m.id == REMOVE_ALL_MESSAGES))
    {
        state = Vec::new();
        messages = messages.split_off(index + 1);
    }
    let mut index: HashMap<String, usize> =
        state.iter().enumerate().filter_map(|(at, m)| Some((m.id()?.to_owned(), at))).collect();
    let mut result: Vec<Option<Message>> = state.into_iter().map(Some).collect();
    for message in messages {
        let Some(id) = message.id().map(str::to_owned) else {
            result.push(Some(message));
            continue;
        };
        if matches!(message, Message::Remove(_)) {
            if let Some(at) = index.remove(&id)
                && let Some(slot) = result.get_mut(at)
            {
                *slot = None;
            }
        } else if let Some(slot) = index.get(&id).and_then(|at| result.get_mut(*at)) {
            *slot = Some(message);
        } else {
            index.insert(id, result.len());
            result.push(Some(message));
        }
    }
    result.into_iter().flatten().collect()
}

/// [`messages_delta_reducer`] on JSON values, as a
/// [`DeltaChannel`](crate::channels::DeltaChannel) holds them: a write that
/// is not a list is one message.
pub fn messages_delta_reducer_json(
    state: serde_json::Value,
    writes: Vec<serde_json::Value>,
) -> Result<serde_json::Value> {
    let parse = |value: serde_json::Value| -> Result<Vec<Message>> {
        match value {
            serde_json::Value::Null => Ok(Vec::new()),
            serde_json::Value::Array(_) => serde_json::from_value(value),
            one => serde_json::from_value(one).map(|message| vec![message]),
        }
        .map_err(|e| Error::InvalidInput(format!("not messages: {e}")))
    };
    let state = parse(state)?;
    let writes = writes.into_iter().map(parse).collect::<Result<Vec<_>>>()?;
    serde_json::to_value(messages_delta_reducer(state, writes))
        .map_err(|e| Error::InvalidInput(e.to_string()))
}

/// Python's `if m.id is None: m.id = str(uuid.uuid4())`: only a missing id
/// is replaced; an empty one is kept, as is the id of a [`RemoveMessage`],
/// which always has one.
fn ensure_id(message: &mut Message) {
    if message.id().is_none() {
        message.set_id(Some(uuid4()));
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::AiMessage;

    use super::*;

    fn human(text: &str, id: &str) -> Message {
        Message::human(text).with_id(id)
    }

    fn ai(text: &str, id: &str) -> Message {
        Message::ai(text).with_id(id)
    }

    // The cases of LangGraph's tests/test_messages.py.

    #[test]
    fn delta_reducer_is_batching_invariant() {
        let state = vec![human("a", "1"), ai("b", "2")];
        let first = vec![ai("b2", "2"), Message::Remove(RemoveMessage::new("1"))];
        let second = vec![human("c", "3"), Message::Remove(RemoveMessage::new("9"))];
        let apart = messages_delta_reducer(
            messages_delta_reducer(state.clone(), vec![first.clone()]),
            vec![second.clone()],
        );
        let together = messages_delta_reducer(state, vec![first, second]);
        assert_eq!(apart, together);
        assert_eq!(together.iter().map(Message::text).collect::<Vec<_>>(), ["b2", "c"]);
        let cleared =
            messages_delta_reducer(together, vec![vec![remove_all_messages(), human("d", "4")]]);
        assert_eq!(cleared.len(), 1);
    }

    #[test]
    fn add_single_message() {
        let left = vec![human("Hello", "1")];
        let right = vec![ai("Hi there!", "2")];
        assert_eq!(
            add_messages(left, right).unwrap(),
            vec![human("Hello", "1"), ai("Hi there!", "2")]
        );
    }

    #[test]
    fn add_multiple_messages() {
        let left = vec![human("Hello", "1")];
        let right = vec![ai("Hi there!", "2"), Message::system("System message").with_id("3")];
        assert_eq!(
            add_messages(left, right).unwrap(),
            vec![
                human("Hello", "1"),
                ai("Hi there!", "2"),
                Message::system("System message").with_id("3")
            ]
        );
    }

    #[test]
    fn update_existing_message() {
        let left = vec![human("Hello", "1")];
        let right = vec![human("Hello again", "1")];
        assert_eq!(add_messages(left, right).unwrap(), vec![human("Hello again", "1")]);
    }

    #[test]
    fn missing_ids_are_assigned() {
        let left = vec![Message::human("Hello")];
        let right = vec![Message::ai("Hi there!")];
        let result = add_messages(left, right).unwrap();
        assert_eq!(result.len(), 2);
        assert!(result.iter().all(|m| m.id().is_some_and(|id| id.len() == 36)));
        assert_ne!(result[0].id(), result[1].id());
    }

    #[test]
    fn empty_ids_are_kept() {
        // Python assigns an id only when it is `None`; `""` is an id, so a
        // later message with it replaces the earlier one.
        let merged = add_messages(vec![human("a", "")], vec![ai("b", "")]).unwrap();
        assert_eq!(merged, vec![ai("b", "")]);
        let mut fresh = Message::human("c");
        fresh.set_id(None);
        let merged = add_messages(vec![], vec![fresh]).unwrap();
        assert!(merged[0].id().is_some_and(|id| !id.is_empty()));
    }

    #[test]
    fn remove_message() {
        let left = vec![human("Hello", "1"), ai("Hi there!", "2")];
        let right = vec![Message::remove("2")];
        assert_eq!(add_messages(left, right).unwrap(), vec![human("Hello", "1")]);
    }

    #[test]
    fn duplicate_remove_message() {
        let left = vec![human("Hello", "1"), ai("Hi there!", "2")];
        let right = vec![Message::remove("2"), Message::remove("2")];
        assert_eq!(add_messages(left, right).unwrap(), vec![human("Hello", "1")]);
    }

    #[test]
    fn remove_nonexistent_message() {
        let left = vec![human("Hello", "1")];
        let error = add_messages(left, vec![Message::remove("2")]).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Attempting to delete a message with an ID that doesn't exist"),
            "{error}"
        );
    }

    #[test]
    fn mixed_operations() {
        let left = vec![human("Hello", "1"), ai("Hi there!", "2")];
        let right = vec![human("Updated hello", "1"), Message::remove("2"), ai("New message", "3")];
        assert_eq!(
            add_messages(left, right).unwrap(),
            vec![human("Updated hello", "1"), ai("New message", "3")]
        );
    }

    #[test]
    fn empty_inputs() {
        assert_eq!(add_messages(vec![], vec![]).unwrap(), vec![]);
        let result = add_messages(vec![], vec![human("Hello", "1")]).unwrap();
        assert_eq!(result, vec![human("Hello", "1")]);
        let result = add_messages(vec![human("Hello", "1")], vec![]).unwrap();
        assert_eq!(result, vec![human("Hello", "1")]);
    }

    #[test]
    fn non_list_input_and_removal_then_re_add() {
        let left = vec![human("Hello", "1")];
        let right = vec![Message::remove("1"), human("Back", "1")];
        assert_eq!(add_messages(left, right).unwrap(), vec![human("Back", "1")]);
        // A message added and removed in the same update.
        let right = vec![ai("tmp", "9"), Message::remove("9")];
        assert_eq!(add_messages(vec![human("a", "1")], right).unwrap(), vec![human("a", "1")]);
    }

    #[test]
    fn remove_all() {
        let left = vec![human("Hello", "1"), ai("Hi there!", "2")];
        let right = vec![remove_all_messages()];
        assert_eq!(add_messages(left.clone(), right).unwrap(), vec![]);

        let right = vec![ai("Lost", "3"), remove_all_messages(), human("Kept", "4")];
        assert_eq!(add_messages(left.clone(), right).unwrap(), vec![human("Kept", "4")]);

        // Python uses the last REMOVE_ALL_MESSAGES of the update.
        let right = vec![
            remove_all_messages(),
            human("Lost", "5"),
            remove_all_messages(),
            human("Kept", "6"),
        ];
        assert_eq!(add_messages(left, right).unwrap(), vec![human("Kept", "6")]);
    }

    #[test]
    fn replacement_keeps_position_and_type_can_change() {
        let left = vec![human("a", "1"), ai("b", "2"), human("c", "3")];
        let right = vec![Message::Ai(AiMessage { id: Some("1".into()), ..AiMessage::new("x") })];
        let result = add_messages(left, right).unwrap();
        assert_eq!(result.iter().map(Message::text).collect::<Vec<_>>(), ["x", "b", "c"]);
        assert!(matches!(result[0], Message::Ai(_)));
    }

    #[test]
    fn format_langchain_openai_round_trips_through_openai_messages() {
        let left = vec![human("a", "1")];
        let blocks = Message::human_blocks(vec![
            langchain_core::ContentBlock::text("x"),
            langchain_core::ContentBlock::text("y"),
        ])
        .with_id("2");
        let merged =
            add_messages_with_format(left.clone(), vec![blocks], Some("langchain-openai")).unwrap();
        assert_eq!(merged.len(), 2);
        // Ids are dropped (`include_id=False`) and text blocks joined.
        assert_eq!(merged[0].id(), None);
        assert_eq!(merged[1].text(), "x\ny");

        let error = add_messages_with_format(left.clone(), vec![], Some("xml")).unwrap_err();
        assert_eq!(
            error.to_string(),
            "Unrecognized format='xml'. Expected one of 'langchain-openai', None."
        );
        assert_eq!(add_messages_with_format(left.clone(), vec![], Some("")).unwrap().len(), 1);
        // The messages kept after a remove-all are not formatted.
        let kept = add_messages_with_format(
            left,
            vec![remove_all_messages(), human("b", "3")],
            Some("xml"),
        )
        .unwrap();
        assert_eq!(kept[0].id(), Some("3"));
    }
}
