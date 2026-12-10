//! Instructions loaded when they are needed.

use std::fmt::Write;
use std::sync::Arc;

use async_trait::async_trait;
use langchain::agents::middleware::{Hook, Middleware, ModelRequest, NextModel};
use langchain::agents::{AgentState, AgentUpdate, StateSchema};
use langchain::{AiMessage, Error, Result};
use langgraph::Context;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::VirtualPath;
use crate::backends::{Backend, Run};

/// Where the skills found are kept, Python's `skills_metadata`.
const KEY: &str = "skills_metadata";
const MAX_SKILLS: usize = 200;

/// The state of [`Skills`], Python's `SkillsState`.
#[derive(Debug, Default, Serialize, Deserialize, JsonSchema)]
struct SkillsState {
    /// The skills found, left out of a run's output as in Python.
    #[serde(default)]
    skills_metadata: Option<Vec<Skill>>,
}

/// What the agent is told about a skill.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Skill {
    /// Name, equal to the name of its directory.
    pub name: String,
    /// When to use it.
    pub description: String,
    /// File with the instructions.
    pub path: String,
}

impl Skill {
    /// Reads the header of a `SKILL.md`: a block between `---` lines with `name`
    /// and `description`. Indented lines continue a value.
    fn parse(text: &str, path: &VirtualPath, dir: &str) -> Option<Self> {
        let mut lines = text.trim_start_matches('\u{feff}').lines();
        if lines.next()?.trim_end() != "---" {
            return None;
        }
        let (mut name, mut description) = (String::new(), String::new());
        let mut current: Option<&mut String> = None;
        let mut closed = false;
        for line in lines {
            if line.trim_end() == "---" {
                closed = true;
                break;
            }
            if line.starts_with([' ', '\t']) {
                if let Some(value) = &mut current {
                    value.push(' ');
                    value.push_str(line.trim());
                }
                continue;
            }
            let Some((key, value)) = line.split_once(':') else { continue };
            current = match key.trim() {
                "name" => Some(&mut name),
                "description" => Some(&mut description),
                _ => None,
            };
            if let Some(field) = &mut current {
                let value = value.trim();
                // `>` and `|` only announce that indented lines follow.
                let block = matches!(value.trim_end_matches(['-', '+']), ">" | "|");
                **field = if block { String::new() } else { value.to_owned() };
            }
        }
        let clean = |value: &str| {
            let value = value.trim();
            let quoted = ['"', '\''].iter().find_map(|q| value.strip_prefix(*q)?.strip_suffix(*q));
            quoted.unwrap_or(value).to_owned()
        };
        let (name, mut description) = (clean(&name), clean(&description));
        description.truncate(description.floor_char_boundary(1024));
        let valid = closed && name == dir && !description.is_empty() && name.len() <= 64;
        valid.then(|| Self { name, description, path: path.to_string() })
    }
}

/// Lists skills in the prompt. The agent reads the full instructions itself, so
/// this needs the file tools on the same backend.
///
/// Skills are instructions: only use directories whose authors you trust, and
/// keep the agent from writing there.
///
/// As in Python, the directories are read once per conversation, at the start
/// of its first run, and kept in the `skills_metadata` state entry; a forked
/// subagent keeps the main agent's. Set that entry to `null` to read them again.
#[derive(Clone)]
pub struct Skills {
    backend: Arc<dyn Backend>,
    dirs: Vec<VirtualPath>,
}

impl Skills {
    /// Looks for `<dir>/<name>/SKILL.md`. Later directories win if a name occurs
    /// twice. Files with an invalid header are skipped.
    pub fn new<'a>(
        backend: Arc<dyn Backend>,
        dirs: impl IntoIterator<Item = &'a str>,
    ) -> Result<Self> {
        let dirs = dirs.into_iter().map(VirtualPath::parse).collect::<Result<_>>()?;
        Ok(Self { backend, dirs })
    }

    async fn load(&self, run: Run<'_>) -> Result<Vec<Skill>> {
        let mut skills: Vec<Skill> = Vec::new();
        for dir in &self.dirs {
            let entries = self.backend.list(dir, run).await?;
            for entry in entries.iter().filter(|entry| entry.is_dir).take(MAX_SKILLS) {
                let path = entry.path.join("SKILL.md")?;
                let text = match self.backend.read(&path, run).await {
                    Ok(Some(text)) => text,
                    Ok(None) | Err(Error::Tool(_)) => continue,
                    Err(error) => return Err(error),
                };
                if let Some(skill) = Skill::parse(&text, &path, entry.path.name()) {
                    skills.retain(|other| other.name != skill.name);
                    skills.push(skill);
                }
            }
        }
        Ok(skills)
    }

    /// Skills found when the conversation started.
    pub fn read(state: &AgentState) -> Vec<Skill> {
        let list = state.data.get(KEY).map(Vec::deserialize);
        list.and_then(std::result::Result::ok).unwrap_or_default()
    }
}

#[async_trait]
impl Middleware for Skills {
    fn name(&self) -> String {
        "SkillsMiddleware".into()
    }

    fn hooks(&self) -> langchain::agents::middleware::Hooks {
        langchain::agents::middleware::Hooks::NONE.with_before_agent().with_before_model()
    }

    /// `skills_metadata`, which Python leaves out of a run's output.
    fn state_schema(&self) -> Result<Option<StateSchema>> {
        Ok(Some(StateSchema::of::<SkillsState>()?.omit_from_output(KEY)))
    }

    /// Python's `before_agent`: loads the skills once per conversation. A
    /// list in the state, even an empty one from an earlier run or the one a
    /// fork inherits, is kept; only a missing or `null` one is loaded.
    async fn before_agent(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        if state.data.get(KEY).is_some_and(|value| !value.is_null()) {
            return Ok(Hook::default());
        }
        let skills = self.load(Run { state, context }).await?;
        let skills =
            serde_json::to_value(skills).map_err(|e| Error::InvalidInput(e.to_string()))?;
        Ok(AgentUpdate::default().with_data(KEY, skills).into())
    }

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        let skills = Self::read(&request.state);
        if !skills.is_empty() {
            let mut text = String::from(
                "Skills are instructions for particular tasks. When one fits, read its file \
                 first and follow it:",
            );
            for skill in skills {
                let _ = write!(text, "\n- {}: {} ({})", skill.name, skill.description, skill.path);
            }
            request.append_system_prompt(&text);
        }
        next.run(request).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_headers() {
        let path = VirtualPath::parse("/s/pdf/SKILL.md").unwrap();
        let parse = |text: &str| Skill::parse(text, &path, "pdf").map(|skill| skill.description);
        let ok = |text: &str| parse(text).unwrap();
        assert_eq!(ok("---\nname: pdf\ndescription: \"Fill: forms\"\n---\nBody"), "Fill: forms");
        assert_eq!(
            ok("---\r\nname: pdf\r\ndescription: >-\r\n  One\r\n  two\r\n---\r\n"),
            "One two"
        );
        for bad in [
            "name: pdf\ndescription: x",
            "---\nname: pdf\ndescription: x",
            "---\nname: other\ndescription: x\n---",
            "---\nname: pdf\n---",
            "",
        ] {
            assert_eq!(parse(bad), None, "{bad:?}");
        }
    }
}
