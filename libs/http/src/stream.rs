//! Driving a provider decoder over a stream.

use futures::stream::BoxStream;
use futures::{StreamExt, stream};
use langchain_core::language_models::{
    is_provider_message_id, needs_reply_id, run_id_or_new, stream_message_id,
};
use langchain_core::messages::{AiMessageChunk, ChunkPosition};
use langchain_core::{ChunkStream, Error, Result};

/// Turns provider events into chunks.
pub trait ChunkDecoder: Send + 'static {
    /// Event type.
    type Event: Send + 'static;

    /// Handles one event. `None` means it carried nothing for the caller.
    fn decode(&mut self, event: Self::Event) -> Result<Option<AiMessageChunk>>;

    /// Whether the provider marked the reply as complete.
    fn is_done(&self) -> bool;

    /// Whether the connection may close now without losing part of the reply.
    fn may_end(&self) -> bool {
        self.is_done()
    }
}

/// Runs `decoder` over `events`. If the events stop before the reply is
/// complete the stream yields an error, so a cut-off reply never looks whole.
///
/// When the reply is complete and at least one chunk was yielded, the
/// stream ends with an empty chunk whose
/// [`chunk_position`](AiMessageChunk::chunk_position) is
/// [`ChunkPosition::Last`], unless the last chunk already had a position,
/// as LangChain's `BaseChatModel.stream` does.
///
/// Ids are assigned as Python's `stream` assigns them: a chunk without an
/// id, or with an auto-generated `lc_…` one, gets the first id the provider
/// gave so far or else `lc_run--<run id>`, and the final chunk gets the same.
/// The run id is the current one
/// ([`current_run_id`](langchain_core::language_models::current_run_id))
/// when the stream is made, or a new one.
pub fn chunk_stream<D: ChunkDecoder>(
    events: BoxStream<'static, Result<D::Event>>,
    decoder: D,
) -> ChunkStream {
    let state = State {
        events,
        decoder,
        yielded: false,
        positioned: false,
        provider_id: None,
        run_id: stream_message_id(&run_id_or_new()),
    };
    stream::unfold(Some(state), |state| async move {
        let mut state = state?;
        while !state.decoder.is_done() {
            let decoded = match state.events.next().await {
                Some(event) => event.and_then(|event| state.decoder.decode(event)),
                None if state.decoder.may_end() => return state.finish(),
                None => Err(Error::Transport {
                    message: "the stream ended before the reply was complete".into(),
                    retryable: true,
                }),
            };
            match decoded {
                Ok(Some(mut chunk)) => {
                    state.yielded = true;
                    state.positioned = chunk.chunk_position.is_some();
                    if state.provider_id.is_none() {
                        state.provider_id =
                            chunk.id.clone().filter(|id| is_provider_message_id(id));
                    }
                    if needs_reply_id(chunk.id.as_deref()) {
                        chunk.id = Some(state.reply_id());
                    }
                    return Some((Ok(chunk), Some(state)));
                }
                Ok(None) => {}
                Err(e) => return Some((Err(e), None)),
            }
        }
        state.finish()
    })
    .boxed()
}

struct State<D: ChunkDecoder> {
    events: BoxStream<'static, Result<D::Event>>,
    decoder: D,
    /// Whether a chunk was yielded.
    yielded: bool,
    /// Whether the last chunk yielded had a `chunk_position`.
    positioned: bool,
    /// The first id the provider gave, Python's `provider_id`.
    provider_id: Option<String>,
    /// `lc_run--<run id>`, Python's `run_id`.
    run_id: String,
}

impl<D: ChunkDecoder> State<D> {
    /// Python's `provider_id or run_id`.
    fn reply_id(&self) -> String {
        self.provider_id.clone().unwrap_or_else(|| self.run_id.clone())
    }

    /// The final `Last` chunk, if Python would yield one, and the end.
    #[allow(clippy::type_complexity)]
    fn finish(self) -> Option<(Result<AiMessageChunk>, Option<Self>)> {
        if !self.yielded || self.positioned {
            return None;
        }
        let last = AiMessageChunk {
            id: Some(self.reply_id()),
            chunk_position: Some(ChunkPosition::Last),
            ..AiMessageChunk::default()
        };
        Some((Ok(last), None))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use futures::TryStreamExt;
    use langchain_core::language_models::with_run_id;

    use super::*;

    /// Yields each event as a chunk with that id; done after `done_after`.
    struct Echo {
        seen: usize,
        done_after: usize,
    }

    impl ChunkDecoder for Echo {
        type Event = AiMessageChunk;

        fn decode(&mut self, event: AiMessageChunk) -> Result<Option<AiMessageChunk>> {
            self.seen += 1;
            Ok(Some(event))
        }

        fn is_done(&self) -> bool {
            self.seen >= self.done_after
        }
    }

    async fn run(events: Vec<AiMessageChunk>) -> Vec<AiMessageChunk> {
        let done_after = events.len();
        let events = stream::iter(events.into_iter().map(Ok)).boxed();
        chunk_stream(events, Echo { seen: 0, done_after }).try_collect().await.unwrap()
    }

    fn with_id(id: Option<&str>) -> AiMessageChunk {
        AiMessageChunk { id: id.map(str::to_owned), ..AiMessageChunk::default() }
    }

    #[tokio::test]
    async fn adds_a_last_chunk_like_python() {
        // Nothing yielded: no final chunk.
        assert!(run(Vec::new()).await.is_empty());
        // Chunks without a provider id get the run's id, later ones and the
        // final chunk the provider's; `lc_run-` ids are kept.
        let events =
            vec![with_id(None), with_id(Some("lc_run-1")), with_id(Some("msg_1")), with_id(None)];
        let chunks = with_run_id("r1", run(events)).await;
        let ids: Vec<_> = chunks.iter().map(|c| c.id.as_deref().unwrap()).collect();
        assert_eq!(ids, ["lc_run--r1", "lc_run-1", "msg_1", "msg_1", "msg_1"]);
        assert_eq!(chunks[4].chunk_position, Some(ChunkPosition::Last));
        // Without a provider id the final chunk has the run id; an
        // auto-generated `lc_` id is replaced.
        let chunks = with_run_id("r2", run(vec![with_id(Some("lc_abc"))])).await;
        assert_eq!(chunks[0].id.as_deref(), Some("lc_run--r2"));
        assert_eq!(chunks[1].id.as_deref(), Some("lc_run--r2"));
        // Without a run in scope, a new run id is made.
        let chunks = run(vec![with_id(None)]).await;
        assert!(chunks[1].id.as_deref().unwrap().starts_with("lc_run--"));
        // A last chunk that already has a position gets no follower.
        let mut last = with_id(None);
        last.chunk_position = Some(ChunkPosition::Last);
        let chunks = run(vec![with_id(None), last]).await;
        assert_eq!(chunks.len(), 2);
    }
}
