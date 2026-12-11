//! The built-in profiles, Python's `profiles/_builtin_profiles.py` with the
//! modules of `profiles/provider` and `profiles/harness` it registers.

use std::collections::BTreeMap;
use std::sync::Arc;

use langchain::Result;
use langchain::agents::middleware::{Middleware, TodoList};
use serde_json::{Map, Value, json};

use super::harness::{ExtraMiddlewareFactory, GeneralPurposeSubAgent, HarnessProfile};
use super::provider::{InitKwargsFactory, PreInit, ProviderProfile};
use super::registry::Registry;

/// Registers the built-in profiles in the order Python's bootstrap does.
pub(crate) fn register(registry: &mut Registry) {
    registry.add_provider("nvidia", nvidia_profile());
    registry.add_provider("openai", openai_profile());
    registry.add_provider("openrouter", openrouter_profile());
    registry.add_harness("anthropic:claude-opus-4-7", suffix_profile(&opus_4_7_suffix()));
    registry.add_harness("anthropic:claude-sonnet-4-6", suffix_profile(ANTHROPIC_UNIVERSAL));
    registry.add_harness("anthropic:claude-haiku-4-5", suffix_profile(ANTHROPIC_UNIVERSAL));
    let nemotron = super::nemotron::profile();
    for spec in NEMOTRON_ULTRA_MODEL_SPECS {
        registry.add_harness(spec, nemotron.clone());
    }
    let codex = codex_profile();
    for spec in CODEX_MODEL_SPECS {
        registry.add_harness(spec, codex.clone());
    }
    registry.add_harness("openai:gpt-6.1-sol", selective_delegation_profile());
    registry.add_harness(
        "fireworks:accounts/fireworks/models/kimi-k3p1-pro",
        selective_delegation_profile(),
    );
}

// --- Provider profiles -----------------------------------------------------

/// NVIDIA NIM's header that attributes requests to an app, Python's
/// `_NVIDIA_BILLING_ORIGIN_HEADER`.
pub const NVIDIA_BILLING_ORIGIN_HEADER: &str = "X-BILLING-INVOKE-ORIGIN";

/// Deep Agents' name in that header, Python's `_NVIDIA_APP_ORIGIN`.
pub const NVIDIA_APP_ORIGIN: &str = "DeepAgents";

/// The arguments the `nvidia` profile adds, Python's
/// `_nvidia_attribution_kwargs`: `default_headers` with the app origin.
pub fn nvidia_attribution_kwargs() -> Map<String, Value> {
    let mut kwargs = Map::new();
    kwargs.insert(
        "default_headers".into(),
        json!({ NVIDIA_BILLING_ORIGIN_HEADER: NVIDIA_APP_ORIGIN }),
    );
    kwargs
}

fn nvidia_profile() -> ProviderProfile {
    let factory: InitKwargsFactory = Arc::new(|| Ok(nvidia_attribution_kwargs()));
    ProviderProfile { init_kwargs_factory: Some(factory), ..ProviderProfile::default() }
}

/// Python's `_openai.register`: the Responses API by default.
fn openai_profile() -> ProviderProfile {
    let mut init_kwargs = Map::new();
    init_kwargs.insert("use_responses_api".into(), Value::Bool(true));
    ProviderProfile { init_kwargs, ..ProviderProfile::default() }
}

/// The version of `langchain-openrouter` Python's profile requires, for app
/// attribution.
pub const OPENROUTER_MIN_VERSION: &str = "0.2.0";

/// The default `app_url` (`HTTP-Referer`) of OpenRouter attribution.
pub const OPENROUTER_APP_URL: &str = "https://github.com/langchain-ai/deepagents";

/// The default `app_title` (`X-Title`) of OpenRouter attribution.
pub const OPENROUTER_APP_TITLE: &str = "Deep Agents";

/// Set to `1`, `true`, `yes`, or `on` to let OpenRouter route to Azure again,
/// Python's `_OPENROUTER_ALLOW_AZURE_ENV`.
pub const OPENROUTER_ALLOW_AZURE_ENV: &str = "DEEPAGENTS_OPENROUTER_ALLOW_AZURE";

/// The arguments the `openrouter` profile adds, Python's
/// `_openrouter_attribution_kwargs`: `app_url` and `app_title` unless
/// `OPENROUTER_APP_URL` and `OPENROUTER_APP_TITLE` are set (even empty), and
/// `openrouter_provider={"ignore": ["azure"]}` unless
/// [`OPENROUTER_ALLOW_AZURE_ENV`] is truthy.
pub fn openrouter_attribution_kwargs() -> Map<String, Value> {
    let mut kwargs = Map::new();
    if std::env::var_os("OPENROUTER_APP_URL").is_none() {
        kwargs.insert("app_url".into(), OPENROUTER_APP_URL.into());
    }
    if std::env::var_os("OPENROUTER_APP_TITLE").is_none() {
        kwargs.insert("app_title".into(), OPENROUTER_APP_TITLE.into());
    }
    let allow = std::env::var(OPENROUTER_ALLOW_AZURE_ENV).unwrap_or_default();
    if !["1", "true", "yes", "on"].contains(&allow.trim().to_lowercase().as_str()) {
        kwargs.insert("openrouter_provider".into(), json!({"ignore": ["azure"]}));
    }
    kwargs
}

/// Python's `check_openrouter_version`, which fails when the installed
/// `langchain-openrouter` is older than [`OPENROUTER_MIN_VERSION`]. The
/// OpenRouter model of this workspace is built in and supports app
/// attribution, so the check passes.
pub fn check_openrouter_version() -> Result<()> {
    Ok(())
}

fn openrouter_profile() -> ProviderProfile {
    let pre_init: PreInit = Arc::new(|_spec: &str| check_openrouter_version());
    let factory: InitKwargsFactory = Arc::new(|| Ok(openrouter_attribution_kwargs()));
    ProviderProfile {
        init_kwargs: Map::new(),
        pre_init: Some(pre_init),
        init_kwargs_factory: Some(factory),
    }
}

// --- Anthropic -------------------------------------------------------------

/// The guidance of Anthropic's prompting guide for every recent Claude, the
/// whole suffix of the Sonnet 4.6 and Haiku 4.5 profiles.
const ANTHROPIC_UNIVERSAL: &str = "<use_parallel_tool_calls>
If you intend to call multiple tools and there are no dependencies between the tool calls, make all of the independent tool calls in parallel. Prioritize calling tools simultaneously whenever the actions can be done in parallel rather than sequentially. For example, when reading 3 files, run 3 tool calls in parallel to read all 3 files into context at the same time. Maximize use of parallel tool calls where possible to increase speed and efficiency. However, if some tool calls depend on previous calls to inform dependent values like the parameters, do NOT call these tools in parallel and instead call them sequentially. Never use placeholders or guess missing parameters in tool calls.
</use_parallel_tool_calls>

<investigate_before_answering>
Never speculate about code you have not opened. If the user references a specific file, you MUST read the file before answering. Make sure to investigate and read relevant files BEFORE answering questions about the codebase. Never make any claims about code before investigating unless you are certain of the correct answer - give grounded and hallucination-free answers.
</investigate_before_answering>

<tool_result_reflection>
After receiving tool results, carefully reflect on their quality and determine optimal next steps before proceeding. Use your thinking to plan and iterate based on this new information, and then take the best next action.
</tool_result_reflection>";

/// What Opus 4.7's suffix adds to [`ANTHROPIC_UNIVERSAL`].
const OPUS_4_7_OVERLAYS: &str = "<tool_usage>
When a task depends on the state of files, tests, or system output, use tools to observe that state directly rather than reasoning from memory about what it probably contains. Read files before describing them. Run tests before claiming they pass. Search the codebase before asserting a symbol does or does not exist. Active investigation with tools is the default mode of working, not a fallback.
</tool_usage>

<subagent_usage>
Do not spawn a subagent for work you can complete directly in a single response (e.g. refactoring a function you can already see).

Spawn multiple subagents in the same turn when fanning out across items or reading multiple files.
</subagent_usage>";

fn opus_4_7_suffix() -> String {
    format!("{ANTHROPIC_UNIVERSAL}\n\n{OPUS_4_7_OVERLAYS}")
}

fn suffix_profile(suffix: &str) -> HarnessProfile {
    HarnessProfile { system_prompt_suffix: Some(suffix.to_owned()), ..HarnessProfile::default() }
}

// --- OpenAI Codex ----------------------------------------------------------

/// The models that get the Codex profile, Python's `_CODEX_MODEL_SPECS`.
pub const CODEX_MODEL_SPECS: [&str; 3] =
    ["openai:gpt-5.1-codex", "openai:gpt-5.2-codex", "openai:gpt-5.3-codex"];

const CODEX_SUFFIX: &str = "## Codex-Specific Behavior

- You are an autonomous senior engineer. Once given a direction, proactively \
gather context, plan, implement, and verify without waiting for additional \
prompts at each step.
- Persist until the task is fully handled end-to-end within the current turn \
whenever feasible. Do not stop at analysis or partial fixes; carry changes \
through implementation, verification, and a clear explanation of outcomes.
- Bias to action: default to implementing with reasonable assumptions. Do not \
end your turn with clarifications unless truly blocked.
- Do not communicate an upfront plan or status preamble before acting. Just act.

## Parallel Tool Use

- Before any tool call, decide ALL files and resources you will need.
- Batch reads, searches, and other independent operations into parallel tool \
calls instead of issuing them one at a time.
- Only make sequential calls when you truly cannot determine the next step \
without seeing a prior result.

## Plan Hygiene

- Before finishing, reconcile every TODO or plan item created via write_todos. \
Mark each as done, blocked (with a one-sentence reason), or cancelled. Do not \
finish with pending items.";

/// The Codex profile: its suffix and a fresh to-do list (`write_todos`, which
/// the suffix mentions) for every stack.
fn codex_profile() -> HarnessProfile {
    let factory: ExtraMiddlewareFactory =
        Arc::new(|| vec![Arc::new(TodoList) as Arc<dyn Middleware>]);
    HarnessProfile {
        system_prompt_suffix: Some(CODEX_SUFFIX.to_owned()),
        extra_middleware_factory: Some(factory),
        ..HarnessProfile::default()
    }
}

// --- Selective delegation (GPT-6.1 Sol, Kimi K3.1 Pro) ---------------------

/// The `task` description of the selective delegation profiles;
/// `{available_agents}` lists the subagents.
const SELECTIVE_TASK_DESCRIPTION: &str = "Launch an ephemeral subagent to handle a well-scoped task.

Available agent types and the tools they have access to:
{available_agents}

Specify subagent_type to select the agent. Usage notes:
- Select an agent according to its description and the user's explicit requirements.
- Launch multiple agents concurrently when their tasks are independent and their write scopes do not conflict, using a single message with multiple tool calls.
- Each invocation is stateless by default: the agent sees only the prompt you give it and returns a single final report. Put sufficient context in the prompt — unless an agent type below says it inherits your conversation instead. State a bounded deliverable, relevant constraints, and the expected result.
- The agent's report is not shown to the user; relay a summary yourself.
- Tell the agent whether to create content, analyze, or only research, since it can't necessarily see the user's intent unless it inherits your conversation, as noted per agent type below.
- If an agent's description says to use it proactively, do so without waiting to be asked.";

/// The `general-purpose` description of the selective delegation profiles.
const SELECTIVE_GENERAL_PURPOSE_DESCRIPTION: &str = "General-purpose agent for substantial, \
independent work with its own deliverable, such as a separate part of the solution that can \
proceed in parallel with yours. Do not delegate reviews, audits, re-derivations, or verification \
of work you are doing or have done; check it yourself with direct tools. Do not hand off a phase \
(research, implementation, testing) of a task you own. Prefer direct tools for searches, reading \
code, small edits, and tightly coupled next steps. Complexity or uncertainty is not sufficient \
reason to delegate. This agent has the same capabilities as the main agent.";

fn selective_delegation_profile() -> HarnessProfile {
    HarnessProfile {
        tool_description_overrides: BTreeMap::from([(
            "task".to_owned(),
            SELECTIVE_TASK_DESCRIPTION.to_owned(),
        )]),
        general_purpose_subagent: GeneralPurposeSubAgent {
            description: Some(SELECTIVE_GENERAL_PURPOSE_DESCRIPTION.to_owned()),
            ..GeneralPurposeSubAgent::default()
        },
        ..HarnessProfile::default()
    }
}

// --- NVIDIA Nemotron 3 Ultra -----------------------------------------------

/// The models that get the Nemotron 3 Ultra profile, Python's
/// `_NEMOTRON_ULTRA_MODEL_SPECS`: per model, so other models of these
/// providers are unchanged.
pub const NEMOTRON_ULTRA_MODEL_SPECS: [&str; 7] = [
    "NVIDIA:nvidia/nemotron-3-ultra-550b-a55b",
    "nvidia:nvidia/nemotron-3-ultra-550b-a55b",
    "fireworks:accounts/fireworks/models/nemotron-3-ultra-nvfp4",
    "fireworks:accounts/fireworks/models/nemotron-3-ultra-bf16",
    "openrouter:nvidia/nemotron-3-ultra-550b-a55b",
    "nebius:nvidia/Nemotron-3-Ultra-550b-a55b",
    "together:nvidia/nemotron-3-ultra-550b-a55b",
];
