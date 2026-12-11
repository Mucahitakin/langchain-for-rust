//! Disclosing the tools a skill names once its `SKILL.md` has been read,
//! Python's `_skill_tools`.
//!
//! An include name is one entry in a skill's `metadata.include_tools`: a
//! tool's exact name, or a name a [`SkillToolResolver`] maps to tools.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::future::Future;
use std::sync::Arc;

use async_trait::async_trait;
use langchain::agents::middleware::ModelRequest;
use langchain::agents::{AgentState, AgentTool};
use langchain::{Error, Message, Result};
use langgraph::Context;
use serde_json::Value;

use super::skills::Skill;
use super::tool_disclosure::{BoundTool, DEFER_LOADING, ToolDisclosure};
use crate::VirtualPath;

/// `SKILL.md` frontmatter `metadata` key listing the skill's include names,
/// space-separated.
pub const INCLUDE_TOOLS_KEY: &str = "include_tools";

/// Private state key mapping each skill tool disclosed to the latest model
/// call to the include name that produced it.
pub const SKILL_TOOLS_DISCLOSED_KEY: &str = "_skill_tools_disclosed";

/// Returns the skill tools that one `metadata.include_tools` name stands for,
/// Python's `SkillToolResolver`.
///
/// A resolver lets a skill list tools whose real names are only known at
/// runtime, such as generated MCP tool names, and lets one name stand for
/// several tools. It's called with the name and the run's [`Context`] on every
/// model call after a skill listing that name is read, and again before one
/// of its tools runs.
///
/// - Return the same tools for the same name within a thread, or the prompt
///   cache breaks.
/// - Keep it cheap, or cache, since it runs on every model call.
/// - One resolver serves every thread, so scope any cache by what the tools
///   depend on, usually the run's context.
///
/// Of tools of the same name, the first counts. A closure
/// `Fn(String, Context) -> impl Future<Output = Result<Vec<Arc<dyn AgentTool>>>>`
/// is a resolver.
#[async_trait]
pub trait SkillToolResolver: Send + Sync {
    /// The tools `name` stands for; none if it stands for nothing.
    async fn resolve(&self, name: &str, context: &Context) -> Result<Vec<Arc<dyn AgentTool>>>;
}

#[async_trait]
impl<F, Fut> SkillToolResolver for F
where
    F: Fn(String, Context) -> Fut + Send + Sync,
    Fut: Future<Output = Result<Vec<Arc<dyn AgentTool>>>> + Send,
{
    async fn resolve(&self, name: &str, context: &Context) -> Result<Vec<Arc<dyn AgentTool>>> {
        self(name.to_owned(), context.clone()).await
    }
}

/// Python's `_normalize_skill_tools` for a list: resolves by exact name.
pub(crate) struct ExactNames(BTreeMap<String, Arc<dyn AgentTool>>);

impl ExactNames {
    /// Fails when two tools share a name, as Python's `ValueError`.
    pub(crate) fn new(tools: Vec<Arc<dyn AgentTool>>) -> Result<Self> {
        let mut by_name = BTreeMap::new();
        let mut duplicates = BTreeSet::new();
        for tool in tools {
            let name = tool.definition().name.clone();
            if let std::collections::btree_map::Entry::Vacant(slot) = by_name.entry(name.clone()) {
                slot.insert(tool);
            } else {
                duplicates.insert(name);
            }
        }
        if !duplicates.is_empty() {
            let names: Vec<String> = duplicates.into_iter().collect();
            return Err(Error::Config(format!(
                "tools contains duplicate tool name(s): {}",
                names.join(", ")
            )));
        }
        Ok(Self(by_name))
    }
}

#[async_trait]
impl SkillToolResolver for ExactNames {
    async fn resolve(&self, name: &str, _context: &Context) -> Result<Vec<Arc<dyn AgentTool>>> {
        Ok(self.0.get(name).cloned().into_iter().collect())
    }
}

/// Python's `_acall_resolver` and `_checked`: the resolver's tools for
/// `name`, keeping the first of each tool name.
pub(crate) async fn call_resolver(
    resolver: &dyn SkillToolResolver,
    name: &str,
    context: &Context,
) -> Result<Vec<Arc<dyn AgentTool>>> {
    let mut tools: Vec<Arc<dyn AgentTool>> = Vec::new();
    for tool in resolver.resolve(name, context).await? {
        if !tools.iter().any(|t| t.definition().name == tool.definition().name) {
            tools.push(tool);
        }
    }
    Ok(tools)
}

/// Python's `_disclosed_record`: the recorded `{tool name: include name}`
/// map, or an empty one if it's missing or malformed.
pub(crate) fn disclosed_record(state: &AgentState) -> BTreeMap<String, String> {
    let Some(Value::Object(record)) = state.data.get(SKILL_TOOLS_DISCLOSED_KEY) else {
        return BTreeMap::new();
    };
    let entries: BTreeMap<String, String> =
        record.iter().filter_map(|(k, v)| v.as_str().map(|v| (k.clone(), v.to_owned()))).collect();
    if entries.len() == record.len() { entries } else { BTreeMap::new() }
}

/// The names of the skill tools disclosed to the latest model call, Python's
/// `disclosed_skill_tool_names`.
///
/// Use it in middleware that gates tool calls itself, so the gate admits the
/// skill tools the model has been shown. The agent's own deferred tools
/// aren't included, even when a skill disclosed them.
pub fn disclosed_skill_tool_names(state: &AgentState) -> BTreeSet<String> {
    disclosed_record(state).into_keys().collect()
}

/// The tools one model call discloses, Python's `_Disclosure`: deferred tools
/// of the request are disclosed early and never gated; added ones are skill
/// tools, callable only while disclosed.
#[derive(Debug, Default)]
pub(crate) struct Disclosure {
    /// What is disclosed.
    pub tools: ToolDisclosure,
    /// The include name that produced each gated tool at its anchor.
    pub produced_by: HashMap<String, String>,
}

impl Disclosure {
    /// The include name that produced each gated tool, sorted by tool name,
    /// for the tool-time gate. Tools the provider would reject are left out,
    /// as they were withheld.
    pub fn record(&self) -> BTreeMap<String, String> {
        self.tools
            .added
            .keys()
            .filter_map(|name| self.produced_by.get(name).map(|by| (name.clone(), by.clone())))
            .collect()
    }
}

/// A read of a skill's `SKILL.md`: the index of the tool result or pinned
/// skill message, and the skill.
pub(crate) type SkillRead = (usize, Skill);

/// The include names a skill lists, split on any whitespace.
fn include_names(skill: &Skill) -> impl Iterator<Item = &str> {
    skill.metadata.get(INCLUDE_TOOLS_KEY).map_or("", String::as_str).split_whitespace()
}

/// The request's tools by name.
fn request_tools(request: &ModelRequest) -> BTreeMap<String, BoundTool> {
    request
        .chat
        .tools
        .iter()
        .map(|definition| {
            let extras =
                request.chat.tool_extras.get(&definition.name).cloned().unwrap_or_default();
            (definition.name.clone(), BoundTool { definition: definition.clone(), extras })
        })
        .collect()
}

/// Python's `_unclaimed_include_names`: each distinct include name the read
/// skills list that no request tool claims, in read order.
pub(crate) fn unclaimed_include_names(reads: &[SkillRead], request: &ModelRequest) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for (_, skill) in reads {
        for name in include_names(skill) {
            let present = request.chat.tools.iter().any(|tool| tool.name == name);
            if !present && !names.iter().any(|n| n == name) {
                names.push(name.to_owned());
            }
        }
    }
    names
}

/// Python's `_plan_disclosure`: classifies what each read skill's include
/// names produce, anchoring each tool at the earliest read producing it.
///
/// An include name that matches a request tool's name produces that tool.
/// Any other produces what the resolver returned for it (`resolved`).
pub(crate) fn plan_disclosure(
    reads: &[SkillRead],
    request: &ModelRequest,
    resolved: &HashMap<String, Vec<Arc<dyn AgentTool>>>,
) -> Disclosure {
    let mut disclosure = Disclosure::default();
    let present = request_tools(request);
    let mut unresolved = BTreeSet::new();
    for (index, skill) in reads {
        for include_name in include_names(skill) {
            let produced: Vec<BoundTool> = match present.get(include_name) {
                Some(tool) => vec![tool.clone()],
                None => resolved
                    .get(include_name)
                    .map(|tools| {
                        tools
                            .iter()
                            .map(|tool| BoundTool {
                                definition: tool.definition().clone(),
                                extras: tool.extras().cloned().unwrap_or_default(),
                            })
                            .collect()
                    })
                    .unwrap_or_default(),
            };
            if produced.is_empty() && unresolved.insert(include_name.to_owned()) {
                tracing::debug!(
                    "Skill '{}' names tool '{include_name}', which is not available in this request",
                    skill.name
                );
            }
            for tool in produced {
                classify(&mut disclosure, tool, &present, *index, include_name);
            }
        }
    }
    disclosure
}

/// Python's `_classify`: adds `tool`, produced by `include_name` at read
/// `index`, unless an earlier read already did.
///
/// If the request already has a tool with this name, that tool wins, because
/// it's the one that runs. A deferred one is disclosed early. Any other adds
/// nothing, since the model already sees it. Tools are matched by name.
fn classify(
    disclosure: &mut Disclosure,
    tool: BoundTool,
    present: &BTreeMap<String, BoundTool>,
    index: usize,
    include_name: &str,
) {
    let name = tool.definition.name.clone();
    if disclosure.tools.anchors.contains_key(&name) {
        return;
    }
    match present.get(&name) {
        None => {
            disclosure.tools.added.insert(name.clone(), tool);
            disclosure.produced_by.insert(name.clone(), include_name.to_owned());
        }
        Some(entry) if entry.extras.get(DEFER_LOADING) == Some(&Value::Bool(true)) => {
            disclosure.tools.deferred.insert(name.clone(), entry.clone());
        }
        Some(_) => return,
    }
    disclosure.tools.anchors.insert(name, index);
}

/// A path normalized as `read_file` does, or `None` if it is not a valid
/// path.
fn normalized_path(path: Option<&Value>) -> Option<String> {
    VirtualPath::parse(path?.as_str()?).ok().map(|path| path.to_string())
}

/// Python's `_find_skill_reads`: `(index, skill)` for every read of a
/// `SKILL.md` naming tools.
///
/// A read is a successful `read_file` result or a message pinning the skill.
/// Any `offset` or `limit` counts, and so does a result whose content was
/// later truncated or clipped, since only the call and the result's status
/// are read.
pub(crate) fn find_skill_reads(messages: &[Message], skills: &[Skill]) -> Vec<SkillRead> {
    let skills_by_path: HashMap<String, &Skill> = skills
        .iter()
        .filter(|skill| include_names(skill).next().is_some())
        .filter_map(|skill| {
            let path = normalized_path(Some(&Value::String(skill.path.clone())))?;
            Some((path, skill))
        })
        .collect();
    if skills_by_path.is_empty() {
        return Vec::new();
    }
    let mut read_paths: HashMap<&str, Option<&Value>> = HashMap::new();
    for message in messages {
        if let Message::Ai(reply) = message {
            for call in reply.tool_calls() {
                if call.name == "read_file" && !call.id.is_empty() {
                    read_paths.insert(call.id.as_str(), call.args.get("file_path"));
                }
            }
        }
    }
    let mut reads = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        // A tool result's path is on the `read_file` call it answers; a
        // pinned skill message carries its own.
        let path = match message {
            Message::Tool(result) if !result.is_error => {
                read_paths.get(result.tool_call_id.as_str()).copied().flatten()
            }
            Message::Human { additional_kwargs, .. }
                if additional_kwargs.get("lc_source").and_then(Value::as_str)
                    == Some("pinned_skill") =>
            {
                additional_kwargs.get("skill").and_then(|marker| marker.get("path"))
            }
            _ => continue,
        };
        let key = normalized_path(path).unwrap_or_default();
        if let Some(skill) = skills_by_path.get(&key) {
            reads.push((index, (*skill).clone()));
        }
    }
    reads
}
