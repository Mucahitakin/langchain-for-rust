//! What nodes and callers work with while a graph runs.

mod bridge;
mod channel;
mod chat_stream;
mod command;
mod config;
mod context;
mod durability;
mod info;
mod mux;
mod output;
mod run_stream;
mod stream;
mod trace;
mod transformers;

pub use channel::{Pump, StreamChannel};
pub use chat_stream::{ChatModelStream, DeltaProjection, ToolCallChunk};
pub use command::{Command, Goto, Route, StateUpdate};
pub use config::{Answers, Input, RunConfig, RunControl};
pub use context::{Context, MessageStreamTap, NodeError, is_invalid_resume};
pub use durability::Durability;
pub use info::{ExecutionInfo, NodeConfig};
pub use mux::{MuxHandle, Projection, ProtocolEvent, StreamTransformer, StreamTransformerFactory};
pub use output::{
    RunOutput, Snapshot, SnapshotTask, Status, StreamChunk, StreamModes, StreamOptions,
    StreamVersion, TaskState,
};
pub use run_stream::{GraphRunStream, Interleaved, RunStreamView, SubgraphRunStream};
pub use stream::{
    CheckpointPayload, DebugPayload, Event, EventKind, OutputKeys, StreamItem, StreamMessage,
    StreamMode, StreamPart, TaskPayload, TaskResultPayload,
};
pub use transformers::{
    LifecyclePayload, LifecycleTransformer, MessagesTransformer, ModeTransformer, SubgraphStatus,
    SubgraphTransformer, ToolCallStream, ToolCallTransformer,
};

pub(crate) use command::{COPY, INPUT};
pub(crate) use context::{Handoff, Scope, TaskCell, emit_message};
pub(crate) use durability::{Write, WriteGroup, Writer};
pub(crate) use mux::StreamMux;
pub(crate) use output::{all_modes, shape_stream};
pub(crate) use stream::{Sink, interrupt_json, task_metadata, to_json};
pub(crate) use trace::{Hub, Output, Rewrite, Trace, json};
pub(crate) use transformers::builtin_factories;
