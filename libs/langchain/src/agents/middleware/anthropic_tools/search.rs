//! Searching the files the state-backed tools keep.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::{Error, Result};
use regex::RegexBuilder;
use schemars::JsonSchema;
use serde::Deserialize;

use super::{ClaudeFile, TEXT_EDITOR_FILES_KEY, paths, state};
use crate::agents::middleware::Middleware;
use crate::agents::middleware::file_search::{
    MAX_PATTERN_CHARS, REGEX_SIZE_LIMIT, capped, glob_regex, shortened,
};
use crate::agents::{AgentTool, FnAgentTool, ToolRuntime};

/// Gives the agent `glob_search` and `grep_search` tools over the files that
/// [`StateClaudeTextEditor`](super::StateClaudeTextEditor) (by default) or
/// [`StateClaudeMemory`](super::StateClaudeMemory) (with
/// [`state_key`](Self::state_key) set to
/// [`MEMORY_FILES_KEY`](super::MEMORY_FILES_KEY)) keep in the agent state,
/// Python's `StateFileSearchMiddleware`.
///
/// The tools work like those of [`FileSearch`](crate::agents::middleware::FileSearch):
/// globs match paths relative to the searched directory (`**` crosses
/// directories), `glob_search` shows the most recently changed files first,
/// and `grep_search` takes a regular expression (Rust `regex` syntax, which
/// runs in linear time), an optional `include` glob for file names, and an
/// output mode (`files_with_matches`, `content` or `count`). They only read,
/// so they need no approval.
#[derive(Debug, Clone)]
pub struct StateFileSearch {
    key: String,
    max_results: usize,
}

impl Default for StateFileSearch {
    fn default() -> Self {
        Self::new()
    }
}

impl StateFileSearch {
    /// Searches the files of the text editor, showing at most 100 results.
    pub fn new() -> Self {
        Self { key: TEXT_EDITOR_FILES_KEY.to_owned(), max_results: 100 }
    }

    /// Searches the files under this entry of the state instead.
    #[must_use]
    pub fn state_key(mut self, key: impl Into<String>) -> Self {
        self.key = key.into();
        self
    }

    /// Sets how many results a search shows at most.
    #[must_use]
    pub fn max_results(mut self, max: usize) -> Self {
        self.max_results = max.max(1);
        self
    }
}

#[derive(Deserialize, JsonSchema)]
struct GlobArgs {
    /// Glob such as `**/*.py` or `src/*.{ts,tsx}`, relative to `path`.
    pattern: String,
    /// Directory to search; `/` by default.
    #[serde(default)]
    path: Option<String>,
}

/// What `grep_search` shows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum OutputMode {
    /// Paths of files with a match.
    #[default]
    FilesWithMatches,
    /// Matching lines as `path:line:text`.
    Content,
    /// Matching lines per file as `path:count`.
    Count,
}

#[derive(Deserialize, JsonSchema)]
struct GrepArgs {
    /// Regular expression (Rust `regex` syntax).
    pattern: String,
    /// Directory to search; `/` by default.
    #[serde(default)]
    path: Option<String>,
    /// Only files whose name matches this glob, such as `*.py` or `*.{ts,tsx}`.
    #[serde(default)]
    include: Option<String>,
    /// `files_with_matches` (default), `content` or `count`.
    #[serde(default)]
    output_mode: Option<OutputMode>,
}

#[async_trait]
impl Middleware for StateFileSearch {
    fn name(&self) -> String {
        "StateFileSearchMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        let search = Arc::new(self.clone());
        let glob = {
            let search = Arc::clone(&search);
            FnAgentTool::new(
                "glob_search",
                "Finds files whose path matches a glob pattern, most recently changed first.",
                move |args: GlobArgs, runtime: ToolRuntime| {
                    let search = Arc::clone(&search);
                    async move { search.glob(&args, &runtime) }
                },
            )?
        };
        let grep = FnAgentTool::new(
            "grep_search",
            "Searches the contents of files with a regular expression.",
            move |args: GrepArgs, runtime: ToolRuntime| {
                let search = Arc::clone(&search);
                async move { search.grep(&args, &runtime) }
            },
        )?;
        Ok(vec![Arc::new(glob), Arc::new(grep)])
    }
}

impl StateFileSearch {
    /// The searched directory and the files below it, by path.
    fn files(
        &self,
        path: Option<&str>,
        runtime: &ToolRuntime,
    ) -> Result<(String, BTreeMap<String, ClaudeFile>)> {
        let dir = paths::normalize(path.unwrap_or("/")).map_err(Error::Tool)?;
        let mut files = state::files(&runtime.state, &self.key)?;
        files.retain(|path, _| path != &dir && paths::under(path, &dir));
        Ok((dir, files))
    }

    fn glob(&self, args: &GlobArgs, runtime: &ToolRuntime) -> Result<String> {
        let pattern = glob_regex(args.pattern.trim_start_matches('/'))?;
        let (dir, files) = self.files(args.path.as_deref(), runtime)?;
        let mut hits: Vec<(&str, &str)> = files
            .iter()
            .filter(|(path, _)| pattern.is_match(relative(path, &dir)))
            .map(|(path, file)| (file.modified_at.as_str(), path.as_str()))
            .collect();
        if hits.is_empty() {
            return Ok("No files found.".into());
        }
        hits.sort_by(|a, b| b.0.cmp(a.0).then_with(|| a.1.cmp(b.1)));
        Ok(capped(hits.into_iter().map(|(_, path)| path.to_owned()).collect(), self.max_results))
    }

    fn grep(&self, args: &GrepArgs, runtime: &ToolRuntime) -> Result<String> {
        if args.pattern.chars().count() > MAX_PATTERN_CHARS {
            return Err(Error::Tool("the pattern is too long".into()));
        }
        let pattern = RegexBuilder::new(&args.pattern)
            .size_limit(REGEX_SIZE_LIMIT)
            .dfa_size_limit(REGEX_SIZE_LIMIT)
            .build()
            .map_err(|e| Error::Tool(format!("invalid regular expression: {e}")))?;
        let include = args.include.as_deref().map(glob_regex).transpose()?;
        let (dir, files) = self.files(args.path.as_deref(), runtime)?;
        let mode = args.output_mode.unwrap_or_default();
        let mut lines = Vec::new();
        for (path, file) in &files {
            if let (Some(include), Some(glob)) = (&include, &args.include) {
                let relative = relative(path, &dir);
                let subject = if glob.contains('/') {
                    relative
                } else {
                    relative.rsplit('/').next().unwrap_or_default()
                };
                if !include.is_match(subject) {
                    continue;
                }
            }
            let matching: Vec<(usize, &str)> = file
                .content
                .iter()
                .enumerate()
                .filter(|(_, line)| pattern.is_match(line))
                .map(|(index, line)| (index + 1, line.as_str()))
                .collect();
            if matching.is_empty() {
                continue;
            }
            match mode {
                OutputMode::FilesWithMatches => lines.push(path.clone()),
                OutputMode::Count => lines.push(format!("{path}:{}", matching.len())),
                OutputMode::Content => lines.extend(
                    matching
                        .into_iter()
                        .map(|(number, line)| format!("{path}:{number}:{}", shortened(line))),
                ),
            }
            if lines.len() > self.max_results {
                break;
            }
        }
        if lines.is_empty() {
            return Ok("No matches found.".into());
        }
        Ok(capped(lines, self.max_results))
    }
}

/// A path below `dir`, without it.
fn relative<'a>(path: &'a str, dir: &str) -> &'a str {
    path.strip_prefix(dir).unwrap_or(path).trim_start_matches('/')
}
