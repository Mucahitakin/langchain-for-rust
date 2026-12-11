//! Python's `deepagents_code.hooks.context`: the hooks session identity in
//! the run context of the graph.

use super::engine::HooksRuntime;
use crate::approvals::mode::CliContext;

/// Python's `apply_hooks_context`: stamps the snapshot id and the
/// server-owned events with handlers (sorted) onto `context`, or clears
/// them without a runtime; sets or clears `prompt_id`.
pub fn apply_hooks_context(
    context: &mut CliContext,
    runtime: Option<&HooksRuntime>,
    prompt_id: Option<String>,
) {
    match runtime {
        None => {
            context.hooks_snapshot_id = None;
            context.hooks_server_events = Vec::new();
        }
        Some(runtime) => {
            context.hooks_snapshot_id = Some(runtime.snapshot.snapshot_id.clone());
            context.hooks_server_events = runtime.configured_server_events();
        }
    }
    context.prompt_id = prompt_id;
}
