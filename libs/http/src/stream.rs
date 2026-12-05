//! Driving a provider decoder over a stream.

use futures::stream::BoxStream;
use futures::{StreamExt, stream};
use langchain_core::messages::AiMessageChunk;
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
pub fn chunk_stream<D: ChunkDecoder>(
    events: BoxStream<'static, Result<D::Event>>,
    decoder: D,
) -> ChunkStream {
    stream::unfold(Some((events, decoder)), |state| async move {
        let (mut events, mut decoder) = state?;
        while !decoder.is_done() {
            let decoded = match events.next().await {
                Some(event) => event.and_then(|event| decoder.decode(event)),
                None if decoder.may_end() => return None,
                None => Err(Error::Transport {
                    message: "the stream ended before the reply was complete".into(),
                    retryable: true,
                }),
            };
            match decoded {
                Ok(Some(chunk)) => return Some((Ok(chunk), Some((events, decoder)))),
                Ok(None) => {}
                Err(e) => return Some((Err(e), None)),
            }
        }
        None
    })
    .boxed()
}
