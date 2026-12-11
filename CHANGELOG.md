# Changelog

## Unreleased

### Breaking

- **Agent checkpoint format.** The `create_agent` state is now one channel per key, as in
  Python (`messages`, `jump_to`, `structured_response` and every middleware key). Checkpoints
  that earlier Rust agents saved (one state value with `data`, `run`, `thread` and `finish`)
  cannot be loaded. This is a pre-1.0 format change: start old threads again.
- Writes to state keys that no schema declares are dropped, as in Python. Middleware must
  declare the keys it writes in `state_schema`.
- `structured_response` holds the answer itself; its name is in `AgentState::response_name`.
- The `tools` node receives Python's `Send("tools", [tool_call])` payload.
- A tool's `goto END` no longer ends the run (Python's `_control_branch` ignores it).
- The `__tool_end` and `structured_output_retries` keys were removed. Retries are counted from the
  messages.

### Changed

- Untracked channels get a checkpoint version but no stored value, and their writes are not
  saved, as in Python's `apply_writes` and `put_writes`.
- Reducer channels start with the empty value of their declared type (`0`, `{}`, `[]`, `""`).
- `DeltaChannel` stores the quickjs snapshot, the deepagents `files` and the deep agent's
  `messages`.
