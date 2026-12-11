//! Drawing graphs, LangChain's `langchain_core.runnables.graph`: the
//! [`DrawableGraph`] that [`Graph::get_graph`](crate::Graph::get_graph)
//! returns, drawn as Mermaid syntax, ASCII art, or a PNG image.

mod ascii;
mod grandalf;
mod graph;
mod mermaid;
mod png;
mod yaml;

pub use graph::{DrawableGraph, Edge, Node, NodeData, is_uuid, node_data_str};
pub use mermaid::{CurveStyle, MermaidOptions, NodeStyles, to_safe_id};
pub use png::{MermaidDrawMethod, MermaidPngOptions, mermaid_ink_url};

/// How deep [`Graph::get_graph`](crate::Graph::get_graph) draws subgraphs,
/// Python's `xray: int | bool`: `true` (or a negative depth) draws every
/// level, a positive depth that many levels, `false` and `0` none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Xray {
    /// Python's `xray=True` or `xray=False`.
    Bool(bool),
    /// Python's `xray=<int>`.
    Depth(i64),
}

impl Default for Xray {
    fn default() -> Self {
        Self::Bool(false)
    }
}

impl Xray {
    /// Python's `if xray:`.
    pub fn enabled(self) -> bool {
        match self {
            Self::Bool(on) => on,
            Self::Depth(depth) => depth != 0,
        }
    }

    /// The depth for subgraphs, Python's
    /// `xray if isinstance(xray, bool) or xray <= 0 else xray - 1`.
    #[must_use]
    pub fn nested(self) -> Self {
        match self {
            Self::Depth(depth) if depth > 0 => Self::Depth(depth - 1),
            other => other,
        }
    }
}

impl From<bool> for Xray {
    fn from(on: bool) -> Self {
        Self::Bool(on)
    }
}

impl From<i64> for Xray {
    fn from(depth: i64) -> Self {
        Self::Depth(depth)
    }
}

impl From<i32> for Xray {
    fn from(depth: i32) -> Self {
        Self::Depth(i64::from(depth))
    }
}

impl From<u32> for Xray {
    fn from(depth: u32) -> Self {
        Self::Depth(i64::from(depth))
    }
}
