//! Changing the events of a streamed run, LangGraph's `StreamTransformer`.

use std::sync::Arc;

use langchain_core::Result;

use super::{Event, EventKind, StreamMode};

/// Changes the events of one streamed run before whoever streams it sees
/// them, LangGraph's `StreamTransformer`, for example to redact personal
/// data in flight.
///
/// As in LangGraph, transformers apply only to the v3 event stream,
/// [`Graph::stream_events_v3`](crate::Graph::stream_events_v3) (Python's
/// `stream_events(version="v3")`), not to [`Graph::stream`](crate::Graph::stream)
/// (Python's `stream`), [`Graph::stream_events`](crate::Graph::stream_events)
/// (Python's `astream_events(version="v2")`), or callback handlers.
///
/// A v3 stream creates a fresh transformer for every run from the factories in
/// [`CompileOptions::transformers`](crate::CompileOptions::transformers) and
/// then those given with the call, in order; each one sees what the one before
/// it let through. They see the events of graphs nested in the run too, with
/// their [`namespace`](Event::namespace): a graph that runs inside another is
/// streamed through the transformers of the outermost one, never its own, as
/// in LangGraph, where subgraph events go through the root `StreamMux`. The
/// state of the graph is never changed, nor the final
/// [`StreamItem::Output`](crate::StreamItem::Output), which like Python's
/// `run.output` is the state as the run left it, while the `values` events
/// before it are the snapshots as the transformers changed them.
///
/// An error fails the stream: it yields the error and ends, which stops the
/// run.
pub trait StreamTransformer: Send {
    /// Modes this transformer needs, LangGraph's `required_stream_modes`.
    /// A v3 stream asks the graph for the union of these and of the modes of
    /// LangGraph's built-in transformers ([`StreamMode::Values`],
    /// [`StreamMode::Messages`], and [`StreamMode::Tasks`]).
    fn required_modes(&self) -> Vec<StreamMode> {
        Vec::new()
    }

    /// Changes an event: returns the events to pass on in its place, none to
    /// drop it, LangGraph's `process`.
    fn event(&mut self, event: Event) -> Result<Vec<Event>> {
        Ok(vec![event])
    }
}

/// Creates a fresh [`StreamTransformer`] for each streamed run, LangGraph's
/// transformer factory.
pub type StreamTransformerFactory = Arc<dyn Fn() -> Box<dyn StreamTransformer> + Send + Sync>;

/// Passes an event through every transformer in order.
pub(crate) fn transform(
    transformers: &mut [Box<dyn StreamTransformer>],
    event: Event,
) -> Result<Vec<Event>> {
    let mut events = vec![event];
    for transformer in transformers {
        let mut next = Vec::with_capacity(events.len());
        for event in events {
            next.extend(transformer.event(event)?);
        }
        events = next;
    }
    Ok(events)
}

/// The mode an event belongs to; `None` for events that are always sent.
pub(crate) fn mode_of(kind: &EventKind) -> Option<StreamMode> {
    Some(match kind {
        EventKind::State(_) => StreamMode::Values,
        EventKind::Update(_) | EventKind::CachedUpdate(_) => StreamMode::Updates,
        EventKind::Message(_) => StreamMode::Messages,
        EventKind::Custom(_) => StreamMode::Custom,
        EventKind::Started | EventKind::Failed(_) | EventKind::Ended => StreamMode::Tasks,
        EventKind::ToolStarted(_) | EventKind::ToolEnded(_) | EventKind::ToolProgress { .. } => {
            StreamMode::Tools
        }
        EventKind::Checkpoint(_) | EventKind::TaskStart(_) | EventKind::TaskResult(_) => {
            StreamMode::Debug
        }
        EventKind::Interrupt(_) => return None,
    })
}
