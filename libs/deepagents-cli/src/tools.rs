//! The command line's own tools, Python's `tools.py`.

use langchain_core::tools::FnTool;
use langchain_core::{Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

/// Tavily's API, as the `tavily-python` client calls it.
const TAVILY_URL: &str = "https://api.tavily.com";

/// Python's `web_search` arguments.
#[derive(Debug, Deserialize, JsonSchema)]
struct WebSearchArgs {
    /// The search query (be specific and detailed).
    query: String,
    /// Number of results to return.
    #[serde(default = "default_max_results")]
    max_results: i64,
    /// Search topic type: "general" for most queries, "news" for current events, or "finance".
    #[serde(default = "default_topic")]
    topic: Topic,
    /// Include full page content (uses more tokens). Prefer `fetch_url` for a single URL.
    #[serde(default)]
    include_raw_content: bool,
}

#[derive(Debug, Deserialize, JsonSchema, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum Topic {
    General,
    News,
    Finance,
}

fn default_max_results() -> i64 {
    5
}

fn default_topic() -> Topic {
    Topic::General
}

/// `web_search`, Python's `create_web_search_tool`: Tavily's search reply
/// as JSON, or `{"error": "Web search error: …", "query": …}`.
///
/// # Errors
///
/// When the key cannot form a request header.
pub fn web_search_tool(api_key: &str) -> Result<FnTool> {
    let key = SecretString::new(api_key);
    let http = HttpClient::new("tavily", HttpConfig::new(TAVILY_URL))?.with_secret(
        "authorization",
        "Bearer ",
        &key,
    )?;
    FnTool::new(
        "web_search",
        "Search the web for current information.",
        move |args: WebSearchArgs| {
            let http = http.clone();
            async move {
                let body = json!({
                    "query": args.query,
                    "max_results": args.max_results,
                    "topic": args.topic,
                    "include_raw_content": args.include_raw_content,
                });
                let reply = match http.post_json::<Value>("/search", &body).await {
                    Ok(reply) => reply,
                    Err(error) => {
                        json!({"error": format!("Web search error: {error}"), "query": args.query})
                    }
                };
                Ok(langchain_core::utils::python::json_dumps(&reply))
            }
        },
    )
}

/// `get_current_thread_id` takes no arguments.
#[derive(Debug, Deserialize, JsonSchema)]
struct NoArgs {}

/// `get_current_thread_id`, Python's tool of that name: the run's
/// `configurable.thread_id`.
///
/// # Errors
///
/// Never in practice; the tool definition is fixed.
pub fn current_thread_id_tool() -> Result<FnTool> {
    FnTool::with_runtime(
        "get_current_thread_id",
        "Get the current Deep Agents thread ID for LangSmith or MCP tooling.",
        |_: NoArgs, runtime: langchain_core::tools::ToolRuntime| async move {
            let thread = runtime
                .host::<langgraph::Context>()
                .and_then(|c| c.thread_id())
                .filter(|t| !t.is_empty());
            Ok(thread
                .map_or_else(|| "No current thread ID is available.".to_owned(), str::to_owned))
        },
    )
}
