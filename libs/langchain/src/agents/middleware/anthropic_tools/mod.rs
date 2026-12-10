//! Claude's own client tools, Python's `langchain_anthropic.middleware`: the
//! text editor and memory tools (kept in the agent state or on disk), the bash
//! tool, and searching the files kept in the state.
//!
//! These are Anthropic tools "with a schema defined by the server": for the
//! `anthropic` provider the request names the tool by its versioned type, such
//! as `{"type": "text_editor_20250728", "name": "str_replace_based_edit_tool"}`,
//! instead of sending a JSON Schema, and Claude was trained on them. The agent
//! still runs every call itself. Other providers get the same tool with an
//! ordinary JSON Schema.

mod bash;
mod editor;
mod fs;
mod paths;
mod search;
mod state;

use std::time::{SystemTime, UNIX_EPOCH};

use langchain_core::{AiMessage, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub use bash::ClaudeBash;
pub use fs::{FilesystemClaudeMemory, FilesystemClaudeTextEditor};
pub use search::StateFileSearch;
pub use state::{StateClaudeMemory, StateClaudeTextEditor};

use super::{ModelRequest, NextModel, provider};

/// Type of the text editor tool sent to Anthropic.
pub const TEXT_EDITOR_TOOL_TYPE: &str = "text_editor_20250728";
/// Name of the text editor tool, which Anthropic requires.
pub const TEXT_EDITOR_TOOL_NAME: &str = "str_replace_based_edit_tool";
/// Type of the memory tool sent to Anthropic.
pub const MEMORY_TOOL_TYPE: &str = "memory_20250818";
/// Name of the memory tool, which Anthropic requires.
pub const MEMORY_TOOL_NAME: &str = "memory";
/// Type of the bash tool sent to Anthropic.
pub const BASH_TOOL_TYPE: &str = "bash_20250124";
/// Name of the bash tool, which Anthropic requires.
pub const BASH_TOOL_NAME: &str = "bash";
/// Entry of [`AgentState::data`](crate::agents::AgentState::data) with the
/// files of [`StateClaudeTextEditor`].
pub const TEXT_EDITOR_FILES_KEY: &str = "text_editor_files";
/// Entry of [`AgentState::data`](crate::agents::AgentState::data) with the
/// files of [`StateClaudeMemory`].
pub const MEMORY_FILES_KEY: &str = "memory_files";
/// The memory directory, the only path the memory tools allow by default.
pub const MEMORY_ROOT: &str = "/memories";
/// The system prompt the memory middleware add by default, Anthropic's
/// recommended memory protocol.
pub const MEMORY_SYSTEM_PROMPT: &str = "IMPORTANT: ALWAYS VIEW YOUR MEMORY DIRECTORY BEFORE \
DOING ANYTHING ELSE.
MEMORY PROTOCOL:
1. Use the `view` command of your `memory` tool to check for earlier progress.
2. ... (work on the task) ...
   - As you make progress, record status / progress / thoughts etc in your memory.
ASSUME INTERRUPTION: Your context window might be reset at any moment, so you risk losing any \
progress that is not recorded in your memory directory.";

/// Description of the text editor for providers without the native tool.
const TEXT_EDITOR_DESCRIPTION: &str = "Views, creates and edits text files. Commands: `view` \
(a file with line numbers, optionally a `view_range`, or a directory), `create` (writes a whole \
file), `str_replace` (replaces `old_str`, which must occur exactly once, with `new_str`), \
`insert` (inserts `insert_text` after line `insert_line`, 0 for the start), `delete`, and \
`rename` (`old_path` to `new_path`).";
/// Description of the memory tool for providers without the native tool.
const MEMORY_DESCRIPTION: &str = "Your memory directory /memories, which outlasts this \
conversation. Commands: `view` (a file with line numbers, optionally a `view_range`, or a \
directory), `create` (writes a whole file), `str_replace` (replaces `old_str`, which must occur \
exactly once, with `new_str`), `insert` (inserts `insert_text` after line `insert_line`, 0 for \
the start), `delete`, and `rename` (`old_path` to `new_path`). Keep it organized.";

/// A file kept in the agent state by [`StateClaudeTextEditor`] or
/// [`StateClaudeMemory`], under its path. The layout is the one of Python's
/// `FileData`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ClaudeFile {
    /// The text, split at line breaks (`"a\n"` is `["a", ""]`).
    pub content: Vec<String>,
    /// When it was created, in ISO 8601 (UTC).
    pub created_at: String,
    /// When it was last changed, in ISO 8601 (UTC).
    pub modified_at: String,
}

impl ClaudeFile {
    /// The whole text.
    pub fn text(&self) -> String {
        self.content.join("\n")
    }
}

/// Which of Claude's file tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tool {
    TextEditor,
    Memory,
}

impl Tool {
    fn name(self) -> &'static str {
        match self {
            Self::TextEditor => TEXT_EDITOR_TOOL_NAME,
            Self::Memory => MEMORY_TOOL_NAME,
        }
    }

    fn description(self) -> &'static str {
        match self {
            Self::TextEditor => TEXT_EDITOR_DESCRIPTION,
            Self::Memory => MEMORY_DESCRIPTION,
        }
    }
}

/// Settings shared by the text editor and memory middleware.
#[derive(Debug, Clone)]
struct Settings {
    tool: Tool,
    prefixes: Vec<String>,
    max_file_size: u64,
    system_prompt: Option<String>,
    max_characters: Option<usize>,
}

impl Settings {
    fn new(tool: Tool, max_file_size: u64) -> Self {
        let (prefixes, system_prompt) = match tool {
            Tool::TextEditor => (vec!["/".to_owned()], None),
            Tool::Memory => (vec![MEMORY_ROOT.to_owned()], Some(MEMORY_SYSTEM_PROMPT.to_owned())),
        };
        Self { tool, prefixes, max_file_size, system_prompt, max_characters: None }
    }

    /// The rules for running commands, with checked prefixes.
    fn rules(&self) -> Result<editor::Rules> {
        let prefixes = self
            .prefixes
            .iter()
            .map(|prefix| {
                paths::normalize(prefix).map_err(|e| {
                    langchain_core::Error::Config(format!("invalid allowed path prefix: {e}"))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if prefixes.is_empty() {
            return Err(langchain_core::Error::Config("no allowed path prefix".into()));
        }
        Ok(editor::Rules {
            memory: self.tool == Tool::Memory,
            prefixes,
            max_file_size: self.max_file_size,
            max_characters: self.max_characters,
        })
    }

    /// The native tool sent to Anthropic.
    fn native(&self) -> Value {
        match self.tool {
            Tool::TextEditor => {
                let mut tool =
                    json!({"type": TEXT_EDITOR_TOOL_TYPE, "name": TEXT_EDITOR_TOOL_NAME});
                if let Some(max) = self.max_characters {
                    tool["max_characters"] = json!(max);
                }
                tool
            }
            Tool::Memory => json!({"type": MEMORY_TOOL_TYPE, "name": MEMORY_TOOL_NAME}),
        }
    }

    /// Adds the system prompt and, for Anthropic, the native tool.
    async fn wrap(&self, mut request: ModelRequest, next: NextModel<'_>) -> Result<AiMessage> {
        if let Some(prompt) = &self.system_prompt {
            request.append_system_prompt(prompt);
        }
        swap_native(&mut request, self.tool.name(), self.native());
        next.run(request).await
    }
}

/// Builder methods every text editor and memory middleware has.
macro_rules! settings_builders {
    ($name:ty) => {
        impl $name {
            /// Only allows paths equal to or below these, such as `/project`.
            /// Every path is checked after `.` and repeated `/` are removed;
            /// `..` is always rejected.
            #[must_use]
            pub fn allowed_path_prefixes(
                mut self,
                prefixes: impl IntoIterator<Item = impl Into<String>>,
            ) -> Self {
                self.settings.prefixes = prefixes.into_iter().map(Into::into).collect();
                self
            }

            /// Sets the largest file, in bytes, that can be read or written.
            #[must_use]
            pub fn max_file_size(mut self, bytes: u64) -> Self {
                self.settings.max_file_size = bytes;
                self
            }

            /// Adds this text to the system prompt of every model call.
            #[must_use]
            pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
                self.settings.system_prompt = Some(prompt.into());
                self
            }

            /// Adds nothing to the system prompt.
            #[must_use]
            pub fn without_system_prompt(mut self) -> Self {
                self.settings.system_prompt = None;
                self
            }
        }
    };
}

/// The `max_characters` setting of the text editor.
macro_rules! max_characters_builder {
    ($name:ty) => {
        impl $name {
            /// Shows at most this many characters of a file per `view`; sent
            /// to Anthropic as the tool's `max_characters`.
            #[must_use]
            pub fn max_characters(mut self, max: usize) -> Self {
                self.settings.max_characters = Some(max);
                self
            }
        }
    };
}

pub(super) use {max_characters_builder, settings_builders};

/// For the `anthropic` provider, replaces the client tool `name` of the request
/// by Anthropic's own tool, sent with the server tools of the provider options.
/// A request without the tool, which another middleware may have removed, is
/// left as it is.
fn swap_native(request: &mut ModelRequest, name: &str, native: Value) {
    if request.model.provider() != "anthropic" {
        return;
    }
    let before = request.chat.tools.len();
    request.chat.tools.retain(|tool| tool.name != name);
    if request.chat.tools.len() == before {
        return;
    }
    provider::update(&mut request.chat, "anthropic", |options| {
        provider::push_all(options, "server_tools", [native]);
    });
}

/// The current time in ISO 8601, like Python's
/// `datetime.now(timezone.utc).isoformat()`.
fn now() -> String {
    let elapsed = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let seconds = elapsed.as_secs();
    let (year, month, day) = civil_date(seconds / 86_400);
    let time = seconds % 86_400;
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:06}+00:00",
        time / 3600,
        time % 3600 / 60,
        time % 60,
        elapsed.subsec_micros()
    )
}

/// Year, month and day of a day count since 1970-01-01 (Howard Hinnant's
/// `civil_from_days`).
fn civil_date(days: u64) -> (u64, u64, u64) {
    let z = days + 719_468;
    let era = z / 146_097;
    let doe = z % 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + u64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::civil_date;

    #[test]
    fn dates_are_civil() {
        assert_eq!(civil_date(0), (1970, 1, 1));
        assert_eq!(civil_date(11_016), (2000, 2, 29));
        assert_eq!(civil_date(20_454), (2026, 1, 1));
    }
}
