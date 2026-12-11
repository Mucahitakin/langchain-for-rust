//! Shared state.

use langchain_core::Result;
use serde::Serialize;
use serde::de::DeserializeOwned;

/// Data shared by the nodes of a graph.
///
/// State is stored by checkpointers, so keep secrets out of it; pass them
/// through [`RunConfig::with_context`](crate::RunConfig::with_context) instead.
pub trait State: Clone + Default + Serialize + DeserializeOwned + Send + Sync + 'static {
    /// A partial change, returned by nodes.
    type Update: Serialize + DeserializeOwned + Send + 'static;

    /// Merges a change into the state. This decides whether parallel nodes
    /// overwrite each other, append, or conflict. An error ends the run.
    ///
    /// A state with a [`schema`](Self::schema) need not implement it: a run
    /// merges the updates of a step through the channels of its keys, as
    /// Python does, and this default applies one update the same way.
    fn apply(&mut self, update: Self::Update) -> Result<()> {
        let Some(schema) = super::schema::Resolved::of::<Self>()? else {
            return Err(langchain_core::Error::Config(
                "a state must implement `State::apply` or `State::schema`".into(),
            ));
        };
        let saved = match crate::runtime::to_json(&*self)? {
            serde_json::Value::Object(map) => map,
            _ => serde_json::Map::new(),
        };
        let mut channels = schema.restore(&saved)?;
        for (key, channel) in &mut channels {
            // Values that are not saved still count.
            if channel.is_untracked()
                && let Some(value) = saved.get(key)
            {
                channel.update(vec![value.clone()])?;
            }
        }
        schema.apply(&mut channels, vec![crate::runtime::to_json(&update)?], None)?;
        *self = schema.view(&channels, None)?;
        Ok(())
    }

    /// The channels of the state's keys, Python's `Annotated` state schema:
    /// `None` (the default) when [`apply`](Self::apply) merges updates
    /// itself. With a schema, the updates of a step are merged key by key as
    /// in Python: see [`StateSchema`](super::StateSchema).
    fn schema() -> Option<super::StateSchema> {
        None
    }
}

/// A change to one field of an update: merged by the field's reducer, or
/// replacing the field, like `Overwrite` in LangGraph.
///
/// Use it in an update type for fields that normally merge, such as lists
/// that are appended to, when a node sometimes has to replace or clear them:
///
/// ```
/// use langgraph::{Change, State};
/// # use serde::{Deserialize, Serialize};
/// #[derive(Clone, Default, Serialize, Deserialize)]
/// struct Notes { lines: Vec<String> }
///
/// impl State for Notes {
///     type Update = Change<Vec<String>>;
///     fn apply(&mut self, update: Self::Update) -> langchain_core::Result<()> {
///         update.apply_to(&mut self.lines, |lines, more| lines.extend(more));
///         Ok(())
///     }
/// }
///
/// let mut notes = Notes::default();
/// notes.apply(vec!["a".to_owned()].into()).unwrap();
/// notes.apply(Change::Overwrite(vec![])).unwrap();
/// assert!(notes.lines.is_empty());
/// ```
///
/// In JSON, as in saved node results, a merge is the plain value and an
/// overwrite is `{"__overwrite__": value}`.
#[derive(Debug, Clone, PartialEq)]
pub enum Change<T> {
    /// Merged by the reducer.
    Merge(T),
    /// Replaces the field, bypassing the reducer.
    Overwrite(T),
}

impl<T> Change<T> {
    const KEY: &'static str = "__overwrite__";

    /// Applies the change to a field, calling `merge` for [`Change::Merge`].
    pub fn apply_to(self, field: &mut T, merge: impl FnOnce(&mut T, T)) {
        match self {
            Self::Merge(value) => merge(field, value),
            Self::Overwrite(value) => *field = value,
        }
    }
}

impl<T> From<T> for Change<T> {
    fn from(value: T) -> Self {
        Self::Merge(value)
    }
}

impl<T: Serialize> Serialize for Change<T> {
    fn serialize<Z: serde::Serializer>(
        &self,
        serializer: Z,
    ) -> std::result::Result<Z::Ok, Z::Error> {
        use serde::ser::SerializeMap;
        match self {
            Self::Merge(value) => value.serialize(serializer),
            Self::Overwrite(value) => {
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry(Self::KEY, value)?;
                map.end()
            }
        }
    }
}

impl<'de, T: DeserializeOwned> serde::Deserialize<'de> for Change<T> {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        use serde::de::Error as _;
        let mut value = serde_json::Value::deserialize(deserializer)?;
        let overwrite = match &mut value {
            serde_json::Value::Object(map) if map.len() == 1 => map.remove(Self::KEY),
            _ => None,
        };
        match overwrite {
            Some(inner) => T::deserialize(inner).map(Self::Overwrite),
            None => T::deserialize(value).map(Self::Merge),
        }
        .map_err(D::Error::custom)
    }
}

/// A field of the state that is never saved, like `UntrackedValue` in
/// LangGraph: for connections, caches, and other data that only lives for a
/// run.
///
/// The value lasts from step to step of one run and is in its
/// [`RunOutput`](crate::RunOutput), but it is left out of checkpoints and of
/// streamed state, so it is empty again whenever a run loads a checkpoint:
/// after an interrupt, a pause, a failure, or with the next input on a
/// thread. Do not keep anything in it that is needed after an interrupt.
/// `#[serde(skip)]` on a field does the same for types with a [`Default`].
#[derive(Debug, Clone, PartialEq)]
pub struct Untracked<T>(pub Option<T>);

impl<T> Default for Untracked<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<T> Untracked<T> {
    /// Holds a value.
    pub fn new(value: T) -> Self {
        Self(Some(value))
    }

    /// The value, unless it was never set in this run.
    pub fn get(&self) -> Option<&T> {
        self.0.as_ref()
    }

    /// Replaces the value.
    pub fn set(&mut self, value: T) {
        self.0 = Some(value);
    }
}

impl<T> Serialize for Untracked<T> {
    fn serialize<Z: serde::Serializer>(
        &self,
        serializer: Z,
    ) -> std::result::Result<Z::Ok, Z::Error> {
        serializer.serialize_unit()
    }
}

impl<'de, T> serde::Deserialize<'de> for Untracked<T> {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        serde::de::IgnoredAny::deserialize(deserializer)?;
        Ok(Self(None))
    }
}
