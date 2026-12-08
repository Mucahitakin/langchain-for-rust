//! What the transports of this crate have in common.

/// A failure of a transport of this crate.
#[derive(Debug)]
pub(crate) struct TransportError(pub(crate) String);

impl std::fmt::Display for TransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TransportError {}
