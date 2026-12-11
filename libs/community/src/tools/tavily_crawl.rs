//! Tavily crawl and map tools, like `TavilyCrawl` and `TavilyMap` of
//! `langchain-tavily`.
//!
//! As in Python:
//!
//! - an option set on the tool wins over the model's argument when it is
//!   set and not empty, zero or false;
//! - only the arguments the model gave are sent (the defaults in the schema
//!   are Tavily's), along with any extra argument the model adds;
//! - `format`, `include_favicon` and `include_usage` (only `include_usage`
//!   for the map) can be set on the tool only; a call that passes one
//!   answers with Python's `{'error': ValueError(...)}` text;
//! - a reply without results answers with the suggestions of
//!   `_generate_suggestions`.
//!
//! Both use the client of the other Tavily tools, which also sends
//! `X-Client-Source: langchain-tavily`; a failed request is an error.

use std::fmt;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::common::{
    DEFAULT_MAX_OUTPUT_CHARS, default_config, definition, limit_chars, parse_args, to_json,
    tool_setters, visible,
};
use super::tavily::TavilyDepth;
use crate::retrievers::tavily::{ENDPOINT, TAVILY_API_KEY_VARIABLE, client};

const CRAWL_DESCRIPTION: &str = "A powerful web crawler that initiates a structured web crawl starting from a specified
        base URL. The crawler uses a BFS Depth: refering to the number of link hops from the root URL.
        A page directly linked from the root is at BFS depth 1, regardless of its URL structure.
        You can control how deep and wide it goes, and guide it to focus on specific sections of the site.
        ";

const MAP_DESCRIPTION: &str =
    "\"A powerful web mapping tool that creates a structured map of website URLs, allowing
        you to discover and analyze site structure, content organization, and navigation paths.
        Perfect for site audits, content discovery, and understanding website architecture.
        ";

/// A category of pages Tavily can focus a crawl or map on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum TavilyCategory {
    /// Job listings and career information.
    Careers,
    /// Blog posts, news articles and editorial content.
    Blogs,
    /// Technical documentation, guides, API references and manuals.
    Documentation,
    /// About pages, company background and team information.
    About,
    /// Pricing, plans and cost comparisons.
    Pricing,
    /// Forums, discussion boards and user groups.
    Community,
    /// Developer portals, SDKs and API resources.
    Developers,
    /// Contact information and support pages.
    Contact,
    /// Press releases, media kits and newsrooms.
    Media,
}

/// Arguments of [`TavilyCrawl`]; other arguments are sent as they are.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct TavilyCrawlInput {
    /// The root URL to begin the crawl.
    pub url: String,
    /// Max depth of the crawl: how far from the base URL the crawler can
    /// explore (1 by default, greater than 0).
    #[serde(default)]
    pub max_depth: Option<i64>,
    /// Max number of links to follow per level of the tree, per page (20 by
    /// default, greater than 0).
    #[serde(default)]
    pub max_breadth: Option<i64>,
    /// Total number of links the crawler will process before stopping (50
    /// by default, greater than 0).
    #[serde(default)]
    pub limit: Option<i64>,
    /// Natural language instructions for the crawler, for example
    /// "Javascript SDK documentation".
    #[serde(default)]
    pub instructions: Option<String>,
    /// Regex patterns to select only URLs with these path patterns, for
    /// example `["/api/v1.*"]`.
    #[serde(default)]
    pub select_paths: Option<Vec<String>>,
    /// Regex patterns to select only URLs from these domains or
    /// subdomains, for example `["^docs\\.tavily\\.com$"]`.
    #[serde(default)]
    pub select_domains: Option<Vec<String>>,
    /// Regex patterns of paths to exclude.
    #[serde(default)]
    pub exclude_paths: Option<Vec<String>>,
    /// Regex patterns of domains or subdomains to exclude.
    #[serde(default)]
    pub exclude_domains: Option<Vec<String>>,
    /// Allow the crawler to follow external links (false by default).
    #[serde(default)]
    pub allow_external: Option<bool>,
    /// Whether to include images in the crawl results (false by default).
    #[serde(default)]
    pub include_images: Option<bool>,
    /// Categories of pages to focus the crawl on.
    #[serde(default)]
    pub categories: Option<Vec<TavilyCategory>>,
    /// `basic`, or `advanced` for tables and embedded content (`basic` by
    /// default).
    #[serde(default)]
    pub extract_depth: Option<TavilyDepth>,
    /// Further arguments, sent as they are.
    #[serde(flatten)]
    #[schemars(skip)]
    pub extra: Map<String, Value>,
}

/// Arguments of [`TavilyMap`]; other arguments are sent as they are.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct TavilyMapInput {
    /// The root URL to begin the mapping.
    pub url: String,
    /// Max depth of the mapping (1 by default, greater than 0).
    #[serde(default)]
    pub max_depth: Option<i64>,
    /// Max number of links to follow per level of the tree, per page (20 by
    /// default, greater than 0).
    #[serde(default)]
    pub max_breadth: Option<i64>,
    /// Total number of links the mapper will process before stopping (50
    /// by default, greater than 0).
    #[serde(default)]
    pub limit: Option<i64>,
    /// Natural language instructions for the mapper.
    #[serde(default)]
    pub instructions: Option<String>,
    /// Regex patterns to select only URLs with these path patterns.
    #[serde(default)]
    pub select_paths: Option<Vec<String>>,
    /// Regex patterns to select only URLs from these domains or subdomains.
    #[serde(default)]
    pub select_domains: Option<Vec<String>>,
    /// Regex patterns of paths to exclude.
    #[serde(default)]
    pub exclude_paths: Option<Vec<String>>,
    /// Regex patterns of domains or subdomains to exclude.
    #[serde(default)]
    pub exclude_domains: Option<Vec<String>>,
    /// Allow the crawler to follow external links (false by default).
    #[serde(default)]
    pub allow_external: Option<bool>,
    /// Categories of pages to focus the map on.
    #[serde(default)]
    pub categories: Option<Vec<TavilyCategory>>,
    /// Further arguments, sent as they are.
    #[serde(flatten)]
    #[schemars(skip)]
    pub extra: Map<String, Value>,
}

/// Options set on a tool; each wins over the model's argument when it is
/// truthy, as in Python.
#[derive(Debug, Clone, Default)]
struct Options {
    max_depth: Option<i64>,
    max_breadth: Option<i64>,
    limit: Option<i64>,
    instructions: Option<String>,
    select_paths: Option<Vec<String>>,
    select_domains: Option<Vec<String>>,
    exclude_paths: Option<Vec<String>>,
    exclude_domains: Option<Vec<String>>,
    allow_external: Option<bool>,
    include_images: Option<bool>,
    categories: Option<Vec<TavilyCategory>>,
    extract_depth: Option<TavilyDepth>,
    format: Option<String>,
    include_favicon: Option<bool>,
    include_usage: Option<bool>,
    chunks_per_source: Option<i64>,
}

/// Python's `self.x if self.x else x`.
fn pick<T: Clone>(own: &Option<T>, given: Option<T>, truthy: impl Fn(&T) -> bool) -> Option<T> {
    match own {
        Some(value) if truthy(value) => Some(value.clone()),
        _ => given,
    }
}

fn nonzero(n: &i64) -> bool {
    *n != 0
}

#[allow(clippy::ptr_arg)]
fn nonempty_text(s: &String) -> bool {
    !s.is_empty()
}

#[allow(clippy::ptr_arg)]
fn nonempty<T>(v: &Vec<T>) -> bool {
    !v.is_empty()
}

fn set(v: &bool) -> bool {
    *v
}

/// Adds the fields that are not `None`.
fn put(body: &mut Map<String, Value>, name: &str, value: Option<impl Serialize>) {
    if let Some(value) = value {
        body.insert(name.into(), json!(value));
    }
}

/// Python's `repr` of a `ValueError` whose message holds single quotes.
fn forbidden(param: &str, tool: &str) -> String {
    format!(
        "{{'error': ValueError(\"The parameter '{param}' can only be set during instantiation, \
         not during invocation. Please set it when creating the {tool} instance.\")}}"
    )
}

/// The arguments the suggestions look at, from the model's call.
struct Asked<'a> {
    instructions: &'a Option<String>,
    select_paths: &'a Option<Vec<String>>,
    select_domains: &'a Option<Vec<String>>,
    exclude_paths: &'a Option<Vec<String>>,
    exclude_domains: &'a Option<Vec<String>>,
    categories: &'a Option<Vec<TavilyCategory>>,
}

/// The answer for a reply without results, `_generate_suggestions` and the
/// message around it.
fn no_results(url: &str, asked: &Asked<'_>, instructions_tip: &str) -> String {
    let mut suggestions = Vec::new();
    if asked.instructions.as_ref().is_some_and(|s| !s.is_empty()) {
        suggestions.push(instructions_tip);
    }
    let lists = [
        (asked.select_paths, "Remove select_paths argument"),
        (asked.select_domains, "Remove select_domains argument"),
        (asked.exclude_paths, "Remove exclude_paths argument"),
        (asked.exclude_domains, "Remove exclude_domains argument"),
    ];
    for (list, tip) in lists {
        if list.as_ref().is_some_and(|l| !l.is_empty()) {
            suggestions.push(tip);
        }
    }
    if asked.categories.as_ref().is_some_and(|l| !l.is_empty()) {
        suggestions.push("Remove categories argument");
    }
    format!(
        "No crawl results found for '{url}'. Suggestions: {}. Try modifying your crawl \
         parameters with one of these approaches.",
        suggestions.join(", ")
    )
}

/// Sends the body and turns the reply into the tool's answer.
async fn send(
    http: &HttpClient,
    path: &str,
    body: Map<String, Value>,
    url: &str,
    asked: &Asked<'_>,
    instructions_tip: &str,
    max_output_chars: usize,
) -> Result<String> {
    let reply: Value = http.post_json(path, &Value::Object(body)).await.map_err(visible)?;
    let empty = match reply.get("results") {
        None | Some(Value::Null) => true,
        Some(Value::Array(a)) => a.is_empty(),
        Some(Value::Object(o)) => o.is_empty(),
        Some(Value::String(s)) => s.is_empty(),
        Some(Value::Bool(b)) => !b,
        Some(Value::Number(n)) => n.as_f64() == Some(0.0),
    };
    if empty {
        return Ok(no_results(url, asked, instructions_tip));
    }
    Ok(limit_chars(to_json(&reply)?, max_output_chars))
}

macro_rules! option_setters {
    ($($(#[$doc:meta])* $setter:ident, $field:ident: $ty:ty;)*) => {
        $(
            $(#[$doc])*
            #[must_use]
            pub fn $setter(mut self, value: $ty) -> Self {
                self.options.$field = Some(value.into());
                self
            }
        )*
    };
}

/// Crawls a site with Tavily's `/crawl` endpoint and returns the JSON reply
/// (`base_url`, `results` with `url`, `raw_content` and `images`, and
/// `response_time`).
#[derive(Clone)]
pub struct TavilyCrawl {
    definition: ToolDefinition,
    http: HttpClient,
    options: Options,
    max_output_chars: usize,
}

impl fmt::Debug for TavilyCrawl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TavilyCrawl")
            .field("name", &self.definition.name)
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

tool_setters!(TavilyCrawl);

impl TavilyCrawl {
    /// The tool `tavily_crawl`, with this key.
    pub fn new(api_key: &SecretString) -> Result<Self> {
        Self::with_config(api_key, default_config(ENDPOINT))
    }

    /// Reads the key from `TAVILY_API_KEY`.
    pub fn from_env() -> Result<Self> {
        Self::new(&SecretString::from_env(TAVILY_API_KEY_VARIABLE)?)
    }

    /// Uses another endpoint or limits, for example a test server
    /// (Python's `api_base_url`).
    pub fn with_config(api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        Ok(Self {
            definition: definition::<TavilyCrawlInput>("tavily_crawl", CRAWL_DESCRIPTION),
            http: client(api_key, config)?.with_header("x-client-source", "langchain-tavily")?,
            options: Options::default(),
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        })
    }

    option_setters! {
        /// Max depth of the crawl, `max_depth`.
        with_max_depth, max_depth: i64;
        /// Links to follow per level, `max_breadth`.
        with_max_breadth, max_breadth: i64;
        /// Total links to process, `limit`.
        with_limit, limit: i64;
        /// Natural language instructions, `instructions`.
        with_instructions, instructions: &str;
        /// Path patterns to select, `select_paths`.
        with_select_paths, select_paths: Vec<String>;
        /// Domain patterns to select, `select_domains`.
        with_select_domains, select_domains: Vec<String>;
        /// Path patterns to exclude, `exclude_paths`.
        with_exclude_paths, exclude_paths: Vec<String>;
        /// Domain patterns to exclude, `exclude_domains`.
        with_exclude_domains, exclude_domains: Vec<String>;
        /// Whether to follow external links, `allow_external`.
        with_allow_external, allow_external: bool;
        /// Whether to include images, `include_images`.
        with_include_images, include_images: bool;
        /// Categories to focus on, `categories`.
        with_categories, categories: Vec<TavilyCategory>;
        /// Extraction depth, `extract_depth`.
        with_extract_depth, extract_depth: TavilyDepth;
        /// `markdown` or `text` content, `format` (tool only).
        with_format, format: &str;
        /// Whether to include favicon URLs, `include_favicon` (tool only).
        with_include_favicon, include_favicon: bool;
        /// Whether to include credit usage, `include_usage` (tool only).
        with_include_usage, include_usage: bool;
        /// Content chunks per source URL, `chunks_per_source` (tool only).
        with_chunks_per_source, chunks_per_source: i64;
    }
}

#[async_trait]
impl Tool for TavilyCrawl {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: TavilyCrawlInput = parse_args(args)?;
        for param in ["include_usage", "include_favicon", "format"] {
            if input.extra.contains_key(param) {
                return Ok(forbidden(param, "TavilyCrawl"));
            }
        }
        let o = &self.options;
        let mut body = Map::new();
        body.insert("url".into(), json!(input.url));
        put(&mut body, "max_depth", pick(&o.max_depth, input.max_depth, nonzero));
        put(&mut body, "max_breadth", pick(&o.max_breadth, input.max_breadth, nonzero));
        put(&mut body, "limit", pick(&o.limit, input.limit, nonzero));
        let instructions = input.instructions.clone();
        put(&mut body, "instructions", pick(&o.instructions, instructions, nonempty_text));
        put(&mut body, "select_paths", pick(&o.select_paths, input.select_paths.clone(), nonempty));
        let select_domains = input.select_domains.clone();
        put(&mut body, "select_domains", pick(&o.select_domains, select_domains, nonempty));
        let exclude_paths = input.exclude_paths.clone();
        put(&mut body, "exclude_paths", pick(&o.exclude_paths, exclude_paths, nonempty));
        let exclude_domains = input.exclude_domains.clone();
        put(&mut body, "exclude_domains", pick(&o.exclude_domains, exclude_domains, nonempty));
        put(&mut body, "allow_external", pick(&o.allow_external, input.allow_external, set));
        put(&mut body, "include_images", pick(&o.include_images, input.include_images, set));
        put(&mut body, "categories", pick(&o.categories, input.categories.clone(), nonempty));
        put(&mut body, "extract_depth", o.extract_depth.or(input.extract_depth));
        put(&mut body, "include_favicon", o.include_favicon);
        put(&mut body, "format", o.format.clone());
        put(&mut body, "include_usage", o.include_usage);
        put(&mut body, "chunks_per_source", o.chunks_per_source);
        for (name, value) in &input.extra {
            if !value.is_null() {
                body.insert(name.clone(), value.clone());
            }
        }
        let asked = Asked {
            instructions: &input.instructions,
            select_paths: &input.select_paths,
            select_domains: &input.select_domains,
            exclude_paths: &input.exclude_paths,
            exclude_domains: &input.exclude_domains,
            categories: &input.categories,
        };
        let tip = "Try more consice instructions";
        send(&self.http, "/crawl", body, &input.url, &asked, tip, self.max_output_chars).await
    }
}

/// Maps the URLs of a site with Tavily's `/map` endpoint and returns the
/// JSON reply (`base_url`, `results` with the URLs, and `response_time`).
#[derive(Clone)]
pub struct TavilyMap {
    definition: ToolDefinition,
    http: HttpClient,
    options: Options,
    max_output_chars: usize,
}

impl fmt::Debug for TavilyMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TavilyMap")
            .field("name", &self.definition.name)
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

tool_setters!(TavilyMap);

impl TavilyMap {
    /// The tool `tavily_map`, with this key.
    pub fn new(api_key: &SecretString) -> Result<Self> {
        Self::with_config(api_key, default_config(ENDPOINT))
    }

    /// Reads the key from `TAVILY_API_KEY`.
    pub fn from_env() -> Result<Self> {
        Self::new(&SecretString::from_env(TAVILY_API_KEY_VARIABLE)?)
    }

    /// Uses another endpoint or limits, for example a test server
    /// (Python's `api_base_url`).
    pub fn with_config(api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        Ok(Self {
            definition: definition::<TavilyMapInput>("tavily_map", MAP_DESCRIPTION),
            http: client(api_key, config)?.with_header("x-client-source", "langchain-tavily")?,
            options: Options::default(),
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        })
    }

    option_setters! {
        /// Max depth of the mapping, `max_depth`.
        with_max_depth, max_depth: i64;
        /// Links to follow per level, `max_breadth`.
        with_max_breadth, max_breadth: i64;
        /// Total links to process, `limit`.
        with_limit, limit: i64;
        /// Natural language instructions, `instructions`.
        with_instructions, instructions: &str;
        /// Path patterns to select, `select_paths`.
        with_select_paths, select_paths: Vec<String>;
        /// Domain patterns to select, `select_domains`.
        with_select_domains, select_domains: Vec<String>;
        /// Path patterns to exclude, `exclude_paths`.
        with_exclude_paths, exclude_paths: Vec<String>;
        /// Domain patterns to exclude, `exclude_domains`.
        with_exclude_domains, exclude_domains: Vec<String>;
        /// Whether to follow external links, `allow_external`.
        with_allow_external, allow_external: bool;
        /// Categories to focus on, `categories`.
        with_categories, categories: Vec<TavilyCategory>;
        /// Whether to include credit usage, `include_usage` (tool only).
        with_include_usage, include_usage: bool;
    }
}

#[async_trait]
impl Tool for TavilyMap {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: TavilyMapInput = parse_args(args)?;
        if input.extra.contains_key("include_usage") {
            return Ok(forbidden("include_usage", "TavilyMap"));
        }
        let o = &self.options;
        let mut body = Map::new();
        body.insert("url".into(), json!(input.url));
        put(&mut body, "max_depth", pick(&o.max_depth, input.max_depth, nonzero));
        put(&mut body, "max_breadth", pick(&o.max_breadth, input.max_breadth, nonzero));
        put(&mut body, "limit", pick(&o.limit, input.limit, nonzero));
        let instructions = input.instructions.clone();
        put(&mut body, "instructions", pick(&o.instructions, instructions, nonempty_text));
        put(&mut body, "select_paths", pick(&o.select_paths, input.select_paths.clone(), nonempty));
        let select_domains = input.select_domains.clone();
        put(&mut body, "select_domains", pick(&o.select_domains, select_domains, nonempty));
        let exclude_paths = input.exclude_paths.clone();
        put(&mut body, "exclude_paths", pick(&o.exclude_paths, exclude_paths, nonempty));
        let exclude_domains = input.exclude_domains.clone();
        put(&mut body, "exclude_domains", pick(&o.exclude_domains, exclude_domains, nonempty));
        put(&mut body, "allow_external", pick(&o.allow_external, input.allow_external, set));
        put(&mut body, "categories", pick(&o.categories, input.categories.clone(), nonempty));
        put(&mut body, "include_usage", o.include_usage);
        for (name, value) in &input.extra {
            if !value.is_null() {
                body.insert(name.clone(), value.clone());
            }
        }
        let asked = Asked {
            instructions: &input.instructions,
            select_paths: &input.select_paths,
            select_domains: &input.select_domains,
            exclude_paths: &input.exclude_paths,
            exclude_domains: &input.exclude_domains,
            categories: &input.categories,
        };
        let tip = "Try a more consice instructions";
        send(&self.http, "/map", body, &input.url, &asked, tip, self.max_output_chars).await
    }
}
