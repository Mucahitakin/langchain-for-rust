//! The ready-made Apify tools of Python's `langchain_apify.tools`: the core
//! tools (`APIFY_CORE_TOOLS`), the search tools (`APIFY_SEARCH_TOOLS`) and
//! the social media tools (`APIFY_SOCIAL_TOOLS`).

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::utils::python::repr_value;
use langchain_core::{Error, Result, SecretString};
use langchain_http::HttpConfig;
use serde_json::{Map, Value, json};

use crate::client::{ActorRun, charge_limit};
use crate::json::{mark_untrusted, python_dumps};
use crate::tools_client::*;
use crate::{API_URL, token_from_env};

/// Memory sizes the platform accepts, in megabytes.
const VALID_MEMORY_MBYTES: [i64; 9] = [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768];

const NOTICE_TWITTER_DEMO: &str = "The Twitter/X Actor returned demo placeholder data instead of \
     real tweets. This happens on the Apify free plan; a paid Apify plan is required to scrape \
     real tweets.";

const NO_HALLUCINATION: &str = " Use only the data returned; do not hallucinate missing fields.";
const RUN_KEYS: &str =
    " Returns JSON with keys: run (run_id, status, dataset_id, started_at, finished_at), items.";
const SOCIAL_KEYS: &str =
    " Returns JSON with keys: run (run_id, status, dataset_id, started_at, finished_at) and items.";
const DATE_FILTER: &str = "Optional date filter. Accepts YYYY-MM-DD, ISO-8601, or relative values \
     like \"1 day\", \"2 months\", \"3 years\".";

/// Which tool a [`Generic`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    RunActor,
    GetDatasetItems,
    RunActorAndGetDataset,
    ScrapeUrl,
    RunTask,
    RunTaskAndGetDataset,
    GoogleSearch,
    WebCrawler,
    RagWebBrowser,
    GoogleMaps,
    YouTube,
    Ecommerce,
    Instagram,
    LinkedInPosts,
    LinkedInSearch,
    LinkedInDetail,
    Twitter,
    TikTok,
    Facebook,
}

/// The JSON schema type of an argument.
#[derive(Clone, Copy)]
enum Type {
    Str,
    Int,
    Bool,
    Object,
    Enum(&'static [&'static str]),
    Pattern(&'static str),
}

/// One argument of a tool, as its Pydantic input model declares it.
struct Field {
    name: &'static str,
    kind: Type,
    description: String,
    /// `None` when the argument is required.
    default: Option<Value>,
    nullable: bool,
}

fn required(name: &'static str, kind: Type, description: impl Into<String>) -> Field {
    Field { name, kind, description: description.into(), default: None, nullable: false }
}

fn optional(
    name: &'static str,
    kind: Type,
    default: Value,
    description: impl Into<String>,
) -> Field {
    Field { name, kind, description: description.into(), default: Some(default), nullable: false }
}

fn nullable(name: &'static str, kind: Type, description: impl Into<String>) -> Field {
    Field {
        name,
        kind,
        description: description.into(),
        default: Some(Value::Null),
        nullable: true,
    }
}

fn schema(fields: &[Field]) -> Value {
    let mut properties = Map::new();
    let mut names = Vec::new();
    for field in fields {
        let base = match field.kind {
            Type::Str => json!({"type": "string"}),
            Type::Int => json!({"type": "integer"}),
            Type::Bool => json!({"type": "boolean"}),
            Type::Object => json!({"type": "object", "additionalProperties": true}),
            Type::Enum(values) => json!({"type": "string", "enum": values}),
            Type::Pattern(pattern) => json!({"type": "string", "pattern": pattern}),
        };
        let mut property =
            if field.nullable { json!({"anyOf": [base, {"type": "null"}]}) } else { base };
        if let Some(object) = property.as_object_mut() {
            if let Some(default) = &field.default {
                object.insert("default".into(), default.clone());
            }
            object.insert("description".into(), json!(field.description));
        }
        if field.default.is_none() {
            names.push(field.name);
        }
        properties.insert(field.name.into(), property);
    }
    json!({"type": "object", "properties": properties, "required": names})
}

fn timeout_field(default: i64) -> Field {
    optional(
        "timeout_secs",
        Type::Int,
        json!(default),
        format!(
            "Maximum time in seconds to wait for the run to finish (clamped to \
             {MAX_TIMEOUT_SECS_CAP} max)."
        ),
    )
}

fn memory_field() -> Field {
    nullable(
        "memory_mbytes",
        Type::Int,
        format!(
            "Memory per run in MB. Power of 2 from 128, or null for default (clamped to \
             {MAX_MEMORY_MBYTES_CAP} max)."
        ),
    )
}

fn items_limit_field() -> Field {
    optional(
        "dataset_items_limit",
        Type::Int,
        json!(DEFAULT_DATASET_ITEMS_LIMIT),
        format!("Maximum number of dataset items to return (clamped to {MAX_ITEMS_CAP} max)."),
    )
}

fn max_results_field(default: i64, what: &str, cap: i64) -> Field {
    optional(
        "max_results",
        Type::Int,
        json!(default),
        format!("Maximum number of {what} to return (clamped to {cap} max)."),
    )
}

const ACTOR_ID: &str = "Actor ID or name (e.g. \"apify/python-example\").";
const RUN_INPUT: &str = "JSON-serialisable input for the Actor.";
const TASK_ID: &str = "Task ID or name (e.g. \"user/my-task\").";
const TASK_INPUT: &str = "JSON-serialisable input that overrides the task's pre-saved input.";
const CRAWLER_TYPES: &[&str] = &["cheerio", "playwright:adaptive", "playwright:firefox"];

impl Kind {
    /// The name of the Pydantic input model, the title of its errors.
    fn model(self) -> &'static str {
        match self {
            Kind::RunActor => "ApifyRunActorInput",
            Kind::GetDatasetItems => "ApifyGetDatasetItemsInput",
            Kind::RunActorAndGetDataset => "ApifyRunActorAndGetDatasetInput",
            Kind::ScrapeUrl => "ApifyScrapeUrlInput",
            Kind::RunTask => "ApifyRunTaskInput",
            Kind::RunTaskAndGetDataset => "ApifyRunTaskAndGetDatasetInput",
            Kind::GoogleSearch => "ApifyGoogleSearchInput",
            Kind::WebCrawler => "ApifyWebCrawlerInput",
            Kind::RagWebBrowser => "ApifyRAGWebBrowserInput",
            Kind::GoogleMaps => "ApifyGoogleMapsInput",
            Kind::YouTube => "ApifyYouTubeScraperInput",
            Kind::Ecommerce => "ApifyEcommerceScraperInput",
            Kind::Instagram => "ApifyInstagramScraperInput",
            Kind::LinkedInPosts => "ApifyLinkedInProfilePostsInput",
            Kind::LinkedInSearch => "ApifyLinkedInProfileSearchInput",
            Kind::LinkedInDetail => "ApifyLinkedInProfileDetailInput",
            Kind::Twitter => "ApifyTwitterScraperInput",
            Kind::TikTok => "ApifyTikTokScraperInput",
            Kind::Facebook => "ApifyFacebookPostsScraperInput",
        }
    }

    /// The tool name, description and arguments.
    fn spec(self) -> (&'static str, String, Vec<Field>) {
        let d = DEFAULT_RUN_TIMEOUT_SECS;
        let l = DEFAULT_DATASET_ITEMS_LIMIT;
        let s = DEFAULT_SOCIAL_RESULTS_LIMIT;
        match self {
            Kind::RunActor => (
                "apify_run_actor",
                format!(
                    "Run an Apify Actor synchronously and return a JSON envelope. Required: \
                     actor_id (str); {ACTOR_ID} Optional: run_input (dict), timeout_secs (int, \
                     default {d}), memory_mbytes (int|null).{RUN_KEYS} Use \
                     apify_get_dataset_items with run.dataset_id to fetch \
                     results.{NO_HALLUCINATION}"
                ),
                vec![
                    required("actor_id", Type::Str, ACTOR_ID),
                    nullable("run_input", Type::Object, RUN_INPUT),
                    timeout_field(d),
                    memory_field(),
                ],
            ),
            Kind::GetDatasetItems => (
                "apify_get_dataset_items",
                format!(
                    "Fetch items from an Apify dataset by ID and return a JSON envelope. \
                     Required: dataset_id (str); Apify dataset ID. Optional: limit (int, default \
                     {l}), offset (int, default 0). Returns JSON with keys: run (null), items \
                     (empty array when the dataset has no items).{NO_HALLUCINATION}"
                ),
                vec![
                    required("dataset_id", Type::Str, "Apify dataset ID."),
                    optional(
                        "limit",
                        Type::Int,
                        json!(l),
                        format!(
                            "Maximum number of items to return (clamped to {MAX_ITEMS_CAP} max)."
                        ),
                    ),
                    optional(
                        "offset",
                        Type::Int,
                        json!(0),
                        "Number of items to skip from the start.",
                    ),
                ],
            ),
            Kind::RunActorAndGetDataset => (
                "apify_run_actor_and_get_dataset",
                format!(
                    "Run an Apify Actor synchronously and return a JSON envelope. Required: \
                     actor_id (str); {ACTOR_ID} Optional: run_input (dict), timeout_secs (int, \
                     default {d}), memory_mbytes (int|null), dataset_items_limit (int, default \
                     {l}). Returns JSON with keys: run (run_id, status, dataset_id, started_at, \
                     finished_at) and items (list of dataset item dicts).{NO_HALLUCINATION}"
                ),
                vec![
                    required("actor_id", Type::Str, ACTOR_ID),
                    nullable("run_input", Type::Object, RUN_INPUT),
                    timeout_field(d),
                    memory_field(),
                    items_limit_field(),
                ],
            ),
            Kind::ScrapeUrl => (
                "apify_scrape_url",
                format!(
                    "Scrape a single URL using Apify and return a JSON envelope. Required: url \
                     (str); the URL to scrape. Optional: timeout_secs (int, default \
                     {DEFAULT_SCRAPE_TIMEOUT_SECS}). Returns JSON with keys: run, items ([{{url, \
                     content}}]; content is markdown, or plain text when markdown is \
                     unavailable).{NO_HALLUCINATION}"
                ),
                vec![
                    required("url", Type::Str, "The URL to scrape."),
                    optional(
                        "timeout_secs",
                        Type::Int,
                        json!(DEFAULT_SCRAPE_TIMEOUT_SECS),
                        format!(
                            "Maximum time in seconds to wait for the crawl to finish (clamped to \
                             {MAX_TIMEOUT_SECS_CAP} max)."
                        ),
                    ),
                ],
            ),
            Kind::RunTask => (
                "apify_run_task",
                format!(
                    "Run a saved Apify Actor task synchronously and return a JSON envelope. \
                     Required: task_id (str); task ID or name (e.g. \"user/my-task\"). Optional: \
                     task_input (dict), timeout_secs (int, default {d}), memory_mbytes \
                     (int|null).{RUN_KEYS} Use apify_get_dataset_items with run.dataset_id to \
                     fetch results.{NO_HALLUCINATION}"
                ),
                vec![
                    required("task_id", Type::Str, TASK_ID),
                    nullable("task_input", Type::Object, TASK_INPUT),
                    timeout_field(d),
                    memory_field(),
                ],
            ),
            Kind::RunTaskAndGetDataset => (
                "apify_run_task_and_get_dataset",
                format!(
                    "Run a saved Apify Actor task synchronously and return a JSON envelope. \
                     Required: task_id (str); task ID or name (e.g. \"user/my-task\"). Optional: \
                     task_input (dict), timeout_secs (int, default {d}), memory_mbytes \
                     (int|null), dataset_items_limit (int, default {l}). Returns JSON with keys: \
                     run (run_id, status, dataset_id, started_at, finished_at) and items (list \
                     of dataset item dicts).{NO_HALLUCINATION}"
                ),
                vec![
                    required("task_id", Type::Str, TASK_ID),
                    nullable("task_input", Type::Object, TASK_INPUT),
                    timeout_field(d),
                    memory_field(),
                    items_limit_field(),
                ],
            ),
            Kind::GoogleSearch => (
                "apify_google_search",
                format!(
                    "Search Google using Apify and return a JSON envelope. Each item has keys: \
                     title, url, description. Required: query (str); the search query. \
                     Optional: max_results (int, default {DEFAULT_GOOGLE_MAX_RESULTS}), \
                     country_code (str|null), language_code (str|null), timeout_secs (int, \
                     default {d}).{RUN_KEYS}{NO_HALLUCINATION}"
                ),
                vec![
                    required("query", Type::Str, "Search query string."),
                    max_results_field(DEFAULT_GOOGLE_MAX_RESULTS, "search results", MAX_ITEMS_CAP),
                    nullable(
                        "country_code",
                        Type::Pattern("^[a-zA-Z]{2}$"),
                        "Two-letter country code (case-insensitive; normalised to lowercase, \
                         e.g. \"us\", \"gb\").",
                    ),
                    nullable(
                        "language_code",
                        Type::Pattern("^[a-zA-Z]{2}$"),
                        "Two-letter language code (case-insensitive; normalised to lowercase, \
                         e.g. \"en\", \"fr\").",
                    ),
                    timeout_field(d),
                ],
            ),
            Kind::WebCrawler => (
                "apify_web_crawler",
                format!(
                    "Crawl a website using Apify and return a JSON envelope. Each item has keys: \
                     url, title, content (markdown). Required: url (str); seed URL to crawl. \
                     Optional: max_crawl_pages (int, default {DEFAULT_MAX_CRAWL_PAGES}), \
                     max_crawl_depth (int, default {DEFAULT_MAX_CRAWL_DEPTH}), crawler_type \
                     (str, default \"{DEFAULT_CRAWLER_TYPE}\"), timeout_secs (int, default \
                     {d}).{RUN_KEYS}{NO_HALLUCINATION}"
                ),
                vec![
                    required("url", Type::Str, "Seed URL to start crawling from."),
                    optional(
                        "max_crawl_pages",
                        Type::Int,
                        json!(DEFAULT_MAX_CRAWL_PAGES),
                        format!(
                            "Maximum number of pages to crawl (clamped to {MAX_ITEMS_CAP} max)."
                        ),
                    ),
                    optional(
                        "max_crawl_depth",
                        Type::Int,
                        json!(DEFAULT_MAX_CRAWL_DEPTH),
                        format!(
                            "Maximum link-follow depth from the seed URL (clamped to \
                             {MAX_CRAWL_DEPTH_CAP} max)."
                        ),
                    ),
                    optional(
                        "crawler_type",
                        Type::Enum(CRAWLER_TYPES),
                        json!(DEFAULT_CRAWLER_TYPE),
                        "Crawler engine: \"cheerio\" (fast, static HTML), \"playwright:adaptive\" \
                         or \"playwright:firefox\".",
                    ),
                    timeout_field(d),
                ],
            ),
            Kind::RagWebBrowser => (
                "apify_rag_web_browser",
                format!(
                    "Search the web and return a JSON envelope with crawled results. Each item \
                     has keys: url, title, content. Required: query (str) - the search query. \
                     Optional: max_results (int, default \
                     {DEFAULT_RAG_MAX_RESULTS}).{RUN_KEYS}{NO_HALLUCINATION}"
                ),
                vec![
                    required("query", Type::Str, "Search query string."),
                    max_results_field(DEFAULT_RAG_MAX_RESULTS, "results", RAG_MAX_RESULTS_CAP),
                ],
            ),
            Kind::GoogleMaps => (
                "apify_google_maps",
                format!(
                    "Search Google Maps places, reviews, and business details and return a JSON \
                     envelope. Required: query (str) - the search query. Optional: max_results \
                     (int, default {DEFAULT_GOOGLE_MAPS_MAX_RESULTS}), language (str|null - ISO \
                     code, e.g. \"en\").{RUN_KEYS}{NO_HALLUCINATION}"
                ),
                vec![
                    required("query", Type::Str, "Search query (e.g. \"coffee shops in Berlin\")."),
                    max_results_field(DEFAULT_GOOGLE_MAPS_MAX_RESULTS, "places", MAX_ITEMS_CAP),
                    nullable(
                        "language",
                        Type::Str,
                        "Optional ISO language code for results (e.g. \"en\", \"de\").",
                    ),
                ],
            ),
            Kind::YouTube => (
                "apify_youtube_scraper",
                format!(
                    "Scrape YouTube by keyword, video URL, or channel URL and return a JSON \
                     envelope. Required: search_query (str - keyword for \"search\" mode, or a \
                     video/channel URL). Optional: search_type (one of \"search\", \"video\", \
                     \"channel\"; default \"search\"), max_results (int, default \
                     {DEFAULT_YOUTUBE_MAX_RESULTS}).{RUN_KEYS}{NO_HALLUCINATION}"
                ),
                vec![
                    required(
                        "search_query",
                        Type::Str,
                        "Keyword for \"search\" mode, or a video/channel URL for \
                         \"video\"/\"channel\" modes.",
                    ),
                    optional(
                        "search_type",
                        Type::Enum(&["search", "video", "channel"]),
                        json!("search"),
                        "Scrape mode: search keyword, single video URL, or channel URL.",
                    ),
                    max_results_field(DEFAULT_YOUTUBE_MAX_RESULTS, "items", MAX_ITEMS_CAP),
                ],
            ),
            Kind::Ecommerce => (
                "apify_ecommerce_scraper",
                format!(
                    "Extract product data from an e-commerce URL and return a JSON envelope. \
                     Required: url (str) - product-detail or category / listing URL. Optional: \
                     url_type (one of \"product\", \"category\"; default \"product\"), \
                     max_results (int, default \
                     {DEFAULT_ECOMMERCE_MAX_RESULTS}).{RUN_KEYS}{NO_HALLUCINATION}"
                ),
                vec![
                    required(
                        "url",
                        Type::Str,
                        "Product-detail URL or category / listing page URL to scrape.",
                    ),
                    optional(
                        "url_type",
                        Type::Enum(&["product", "category"]),
                        json!("product"),
                        "Type of page the URL points to: \"product\" for a product-detail page, \
                         \"category\" for a category / listing page.",
                    ),
                    max_results_field(DEFAULT_ECOMMERCE_MAX_RESULTS, "products", MAX_ITEMS_CAP),
                ],
            ),
            Kind::Instagram => (
                "apify_instagram_scraper",
                format!(
                    "Scrape Instagram profiles, hashtags, posts, or comments and return the \
                     results as JSON. Required: search_type (one of \"user\", \"hashtag\", \
                     \"post\", \"comments\"), search_query (str - username, hashtag, or a full \
                     Instagram URL including the scheme, e.g. https://www.instagram.com/p/ABC123/; \
                     \"comments\" requires a full post URL). Optional: max_results (int, default \
                     {s}), only_posts_newer_than (str - date filter, e.g. \"2025-01-01\" or \"1 \
                     week\").{SOCIAL_KEYS}{NO_HALLUCINATION}"
                ),
                vec![
                    required(
                        "search_type",
                        Type::Enum(&["user", "hashtag", "post", "comments"]),
                        "Type of data to scrape: \"user\" for a profile's posts, \"hashtag\" for \
                         posts under a tag, \"post\" for a single post, \"comments\" for comments \
                         on a post.",
                    ),
                    required(
                        "search_query",
                        Type::Str,
                        "Username, hashtag, or a full Instagram URL including the scheme (e.g. \
                         https://www.instagram.com/p/ABC123/). For \"comments\" you must pass a \
                         full post URL.",
                    ),
                    max_results_field(s, "items", MAX_ITEMS_CAP),
                    nullable("only_posts_newer_than", Type::Str, DATE_FILTER),
                ],
            ),
            Kind::LinkedInPosts => (
                "apify_linkedin_profile_posts",
                format!(
                    "Extract posts from a LinkedIn profile and return them as JSON. Required: \
                     profile_url (str - LinkedIn profile URL or username, e.g. \"satyanadella\"). \
                     Optional: max_results (int, default {s}).{SOCIAL_KEYS}{NO_HALLUCINATION}"
                ),
                vec![
                    required(
                        "profile_url",
                        Type::Str,
                        "LinkedIn profile URL or username (e.g. \"satyanadella\" or \
                         \"linkedin.com/in/satyanadella\").",
                    ),
                    max_results_field(s, "posts", MAX_ITEMS_CAP),
                ],
            ),
            Kind::LinkedInSearch => (
                "apify_linkedin_profile_search",
                format!(
                    "Search for LinkedIn profiles by keyword (name, title, company) and return \
                     matching profiles as JSON. Required: query (str - search keywords). \
                     Optional: max_results (int, default \
                     {DEFAULT_LINKEDIN_SEARCH_MAX_RESULTS}).{SOCIAL_KEYS}{NO_HALLUCINATION}"
                ),
                vec![
                    required("query", Type::Str, "Search keywords (e.g. name, title, company)."),
                    max_results_field(
                        DEFAULT_LINKEDIN_SEARCH_MAX_RESULTS,
                        "profiles",
                        MAX_ITEMS_CAP,
                    ),
                ],
            ),
            Kind::LinkedInDetail => (
                "apify_linkedin_profile_detail",
                format!(
                    "Retrieve detailed information from a specific LinkedIn profile and return \
                     it as JSON. Required: profile_url (str - LinkedIn profile URL, username, or \
                     URN, e.g. \"neal-mohan\"). Optional: include_email (bool, default False - \
                     include profile email if available).{SOCIAL_KEYS}{NO_HALLUCINATION}"
                ),
                vec![
                    required(
                        "profile_url",
                        Type::Str,
                        "LinkedIn profile URL, username, or URN (e.g. \"neal-mohan\").",
                    ),
                    optional(
                        "include_email",
                        Type::Bool,
                        json!(false),
                        "If True, attempt to include the profile email when available.",
                    ),
                ],
            ),
            Kind::Twitter => (
                "apify_twitter_scraper",
                format!(
                    "Scrape tweets from Twitter/X by search term, user handle, or tweet URL and \
                     return them as JSON. Required: search_query (str - search term, handle, or \
                     tweet URL). Optional: search_mode (one of \"search\", \"user\", \"replies\"; \
                     default \"search\"), max_results (int, default {s}), start (str - ISO date, \
                     only return tweets newer than this date), end (str - ISO date, only return \
                     tweets older than this date), sort (one of \"Latest\", \"Top\" - sort order \
                     for results).{SOCIAL_KEYS}{NO_HALLUCINATION}"
                ),
                vec![
                    required(
                        "search_query",
                        Type::Str,
                        "Search term, Twitter handle, or tweet URL.",
                    ),
                    optional(
                        "search_mode",
                        Type::Enum(&["search", "user", "replies"]),
                        json!("search"),
                        "Scraping mode: \"search\" for keyword search, \"user\" for a handle's \
                         tweets, \"replies\" for a tweet URL's replies.",
                    ),
                    max_results_field(s, "tweets", MAX_ITEMS_CAP),
                    nullable(
                        "start",
                        Type::Str,
                        "Optional start date - only return tweets newer than this date.",
                    ),
                    nullable(
                        "end",
                        Type::Str,
                        "Optional end date - only return tweets older than this date.",
                    ),
                    nullable(
                        "sort",
                        Type::Enum(&["Latest", "Top"]),
                        "Optional sort order: \"Latest\" for most recent first, \"Top\" for most \
                         popular.",
                    ),
                ],
            ),
            Kind::TikTok => (
                "apify_tiktok_scraper",
                format!(
                    "Scrape TikTok by search keyword, profile, hashtag, or post URL and return \
                     the results as JSON. Required: search_query (str - keyword, username, \
                     hashtag, or TikTok post URL). Optional: search_type (one of \"search\", \
                     \"user\", \"hashtag\", \"post\"; default \"search\"), max_results (int, \
                     default {s}).{SOCIAL_KEYS}{NO_HALLUCINATION}"
                ),
                vec![
                    required(
                        "search_query",
                        Type::Str,
                        "Username, hashtag, search keyword, or TikTok post URL.",
                    ),
                    optional(
                        "search_type",
                        Type::Enum(&["search", "user", "hashtag", "post"]),
                        json!("search"),
                        "Type of content to scrape: \"search\" for keyword search, \"user\" for a \
                         profile's videos, \"hashtag\" for videos under a tag, \"post\" for a \
                         specific TikTok post URL.",
                    ),
                    max_results_field(s, "items", MAX_ITEMS_CAP),
                ],
            ),
            Kind::Facebook => (
                "apify_facebook_posts_scraper",
                format!(
                    "Scrape posts from a public Facebook page and return them as JSON. Required: \
                     page_url (str - Facebook page URL; personal profiles are not supported). \
                     Optional: max_results (int, default {s}), only_posts_newer_than (str - date \
                     filter, e.g. \"2025-01-01\" or \"1 week\"), only_posts_older_than (str - \
                     date filter, e.g. \"2025-01-01\" or \"1 week\").{SOCIAL_KEYS}{NO_HALLUCINATION}"
                ),
                vec![
                    required(
                        "page_url",
                        Type::Str,
                        "Facebook page URL to scrape (public pages only).",
                    ),
                    max_results_field(s, "posts", MAX_ITEMS_CAP),
                    nullable("only_posts_newer_than", Type::Str, DATE_FILTER),
                    nullable("only_posts_older_than", Type::Str, DATE_FILTER),
                ],
            ),
        }
    }
}

/// The version of the Pydantic error pages linked from validation errors.
const PYDANTIC_DOCS: &str = "https://errors.pydantic.dev/2.14/v/";

/// A failed check: Pydantic's error type and message.
pub(crate) type Problem = (&'static str, String);

/// An integer as Pydantic's lax mode takes it: an integer, a float without
/// a fraction, a bool, or a string of an integer.
fn lax_int(value: &Value) -> std::result::Result<i64, Problem> {
    let not_int = || ("int_type", "Input should be a valid integer".to_owned());
    match value {
        Value::Bool(b) => Ok(i64::from(*b)),
        Value::Number(n) => match n.as_i64() {
            Some(n) => Ok(n),
            None => match n.as_f64() {
                #[allow(clippy::cast_possible_truncation)]
                Some(f) if f.fract() == 0.0 && f.abs() < 9.0e18 => Ok(f as i64),
                Some(f) if f.is_finite() => Err((
                    "int_from_float",
                    "Input should be a valid integer, got a number with a fractional part".into(),
                )),
                _ => Err(not_int()),
            },
        },
        Value::String(text) => text.trim().parse().map_err(|_| {
            (
                "int_parsing",
                "Input should be a valid integer, unable to parse string as an integer".into(),
            )
        }),
        _ => Err(not_int()),
    }
}

/// A bool as Pydantic's lax mode takes it.
fn lax_bool(value: &Value) -> std::result::Result<bool, Problem> {
    let parsing = || {
        ("bool_parsing", "Input should be a valid boolean, unable to interpret input".to_owned())
    };
    match value {
        Value::Bool(b) => Ok(*b),
        Value::Number(n) => match n.as_f64() {
            Some(0.0) => Ok(false),
            Some(1.0) => Ok(true),
            _ => Err(parsing()),
        },
        Value::String(text) => match text.to_ascii_lowercase().as_str() {
            "0" | "off" | "f" | "false" | "n" | "no" => Ok(false),
            "1" | "on" | "t" | "true" | "y" | "yes" => Ok(true),
            _ => Err(parsing()),
        },
        _ => Err(("bool_type", "Input should be a valid boolean".into())),
    }
}

/// Pydantic's text for the allowed values of a `Literal`.
fn expected_literals(allowed: &[&str]) -> String {
    let quoted: Vec<String> = allowed.iter().map(|a| format!("'{a}'")).collect();
    match quoted.split_last() {
        Some((last, rest)) if !rest.is_empty() => format!("{} or {last}", rest.join(", ")),
        _ => quoted.join(""),
    }
}

/// Checks one present value against its field type.
fn check(kind: Type, value: &Value) -> Option<Problem> {
    let string_type = || ("string_type", "Input should be a valid string".to_owned());
    match (kind, value) {
        (Type::Str, Value::String(_)) => None,
        (Type::Str, _) => Some(string_type()),
        (Type::Pattern(pattern), Value::String(text)) => {
            let ok = text.chars().count() == 2 && text.chars().all(|c| c.is_ascii_alphabetic());
            (!ok).then(|| {
                ("string_pattern_mismatch", format!("String should match pattern '{pattern}'"))
            })
        }
        (Type::Pattern(_), _) => Some(string_type()),
        (Type::Int, value) => lax_int(value).err(),
        (Type::Bool, value) => lax_bool(value).err(),
        (Type::Object, Value::Object(_)) => None,
        (Type::Object, _) => Some(("dict_type", "Input should be a valid dictionary".into())),
        (Type::Enum(allowed), value) => (!value.as_str().is_some_and(|v| allowed.contains(&v)))
            .then(|| ("literal_error", format!("Input should be {}", expected_literals(allowed)))),
    }
}

/// Pydantic's repr of the input value, cut in the middle past 50
/// characters.
fn input_repr(value: &Value) -> String {
    let repr = repr_value(value);
    let chars: Vec<char> = repr.chars().collect();
    if chars.len() > 50 {
        let head: String = chars[..25].iter().collect();
        let tail: String = chars[chars.len() - 24..].iter().collect();
        format!("{head}...{tail}")
    } else {
        repr
    }
}

/// Python's type name of a JSON value.
fn python_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(number) if number.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// One line of a `ValidationError`.
pub(crate) fn error_line(loc: Option<&str>, (kind, message): Problem, input: &Value) -> String {
    let mut text = loc.map(|loc| format!("{loc}\n")).unwrap_or_default();
    text.push_str(&format!(
        "  {message} [type={kind}, input_value={}, input_type={}]\n    For further information \
         visit {PYDANTIC_DOCS}{kind}",
        input_repr(input),
        python_type(input)
    ));
    text
}

/// Validates the arguments as the tool's Pydantic input model does,
/// failing with the text of Pydantic's `ValidationError`.
fn validate(title: &str, fields: &[Field], args: &Value) -> Result<()> {
    let mut lines = Vec::new();
    match args.as_object() {
        None => lines.push(error_line(
            None,
            ("model_type", format!("Input should be a valid dictionary or instance of {title}")),
            args,
        )),
        Some(map) => {
            for field in fields {
                match map.get(field.name) {
                    None if field.default.is_none() => lines.push(error_line(
                        Some(field.name),
                        ("missing", "Field required".into()),
                        args,
                    )),
                    None => {}
                    Some(Value::Null) if field.nullable => {}
                    Some(value) => {
                        if let Some(problem) = check(field.kind, value) {
                            lines.push(error_line(Some(field.name), problem, value));
                        }
                    }
                }
            }
        }
    }
    if lines.is_empty() {
        return Ok(());
    }
    let count = lines.len();
    Err(Error::InvalidInput(format!(
        "{count} validation error{} for {title}\n{}",
        if count == 1 { "" } else { "s" },
        lines.join("\n")
    )))
}

/// The arguments of one call, read after [`validate`] passed.
struct Args<'a> {
    map: &'a Map<String, Value>,
}

fn invalid(name: &str, expected: &str) -> Error {
    Error::InvalidInput(format!("`{name}`: {expected}"))
}

impl Args<'_> {
    fn present(&self, name: &str) -> Option<&Value> {
        self.map.get(name)
    }

    fn string(&self, name: &str) -> Result<String> {
        match self.present(name) {
            Some(Value::String(text)) => Ok(text.clone()),
            Some(_) => Err(invalid(name, "Input should be a valid string")),
            None => Err(invalid(name, "Field required")),
        }
    }

    fn opt_string(&self, name: &str) -> Result<Option<String>> {
        match self.present(name) {
            None | Some(Value::Null) => Ok(None),
            Some(_) => self.string(name).map(Some),
        }
    }

    fn int(&self, name: &str, default: i64) -> Result<i64> {
        Ok(self.opt_int(name)?.unwrap_or(default))
    }

    fn opt_int(&self, name: &str) -> Result<Option<i64>> {
        match self.present(name) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => lax_int(value).map(Some).map_err(|(_, m)| invalid(name, &m)),
        }
    }

    fn boolean(&self, name: &str, default: bool) -> Result<bool> {
        match self.present(name) {
            None => Ok(default),
            Some(value) => lax_bool(value).map_err(|(_, m)| invalid(name, &m)),
        }
    }

    fn opt_object(&self, name: &str) -> Result<Option<Value>> {
        match self.present(name) {
            None | Some(Value::Null) => Ok(None),
            Some(value @ Value::Object(_)) => Ok(Some(value.clone())),
            Some(_) => Err(invalid(name, "Input should be a valid dictionary")),
        }
    }

    fn literal(&self, name: &str, default: Option<&str>, allowed: &[&str]) -> Result<String> {
        let value = match (self.present(name), default) {
            (None, Some(default)) => return Ok(default.to_owned()),
            _ => self.string(name)?,
        };
        if allowed.contains(&value.as_str()) {
            Ok(value)
        } else {
            Err(invalid(name, &format!("Input should be {}", expected_literals(allowed))))
        }
    }

    fn opt_literal(&self, name: &str, allowed: &[&str]) -> Result<Option<String>> {
        match self.present(name) {
            None | Some(Value::Null) => Ok(None),
            Some(_) => self.literal(name, None, allowed).map(Some),
        }
    }

    /// A two-letter code, lowercased by the Google search input model's
    /// field validator.
    fn locale(&self, name: &str) -> Result<Option<String>> {
        Ok(self.opt_string(name)?.map(|code| code.to_ascii_lowercase()))
    }
}

/// What a call returns before it is turned into text.
enum Outcome {
    /// A run without items, as the run-only tools return it.
    Run(ActorRun),
    /// Dataset items without a run.
    Items(Vec<Value>),
    /// A run and its items.
    RunItems(ActorRun, Vec<Value>, Option<&'static str>),
}

/// The settings shared by every ready-made tool, Python's
/// `_ApifyGenericTool`.
#[derive(Clone)]
struct Generic {
    kind: Kind,
    definition: ToolDefinition,
    client: ToolsClient,
    max_timeout_secs: i64,
    max_memory_mbytes: i64,
    max_items: i64,
    max_crawl_depth: i64,
    max_total_charge_usd: Option<f64>,
    mark_output_untrusted: bool,
    approval: bool,
}

impl fmt::Debug for Generic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApifyTool")
            .field("name", &self.definition.name)
            .field("max_timeout_secs", &self.max_timeout_secs)
            .field("max_memory_mbytes", &self.max_memory_mbytes)
            .field("max_items", &self.max_items)
            .field("max_crawl_depth", &self.max_crawl_depth)
            .field("max_total_charge_usd", &self.max_total_charge_usd)
            .field("mark_output_untrusted", &self.mark_output_untrusted)
            .field("approval", &self.approval)
            .finish_non_exhaustive()
    }
}

impl Generic {
    fn new(kind: Kind, token: &SecretString, config: HttpConfig) -> Result<Self> {
        let (name, description, fields) = kind.spec();
        let definition =
            ToolDefinition { name: name.into(), description, parameters: schema(&fields) };
        Ok(Self {
            kind,
            definition,
            client: ToolsClient::new(token, config, None)?,
            max_timeout_secs: MAX_TIMEOUT_SECS_CAP,
            max_memory_mbytes: MAX_MEMORY_MBYTES_CAP,
            max_items: if kind == Kind::RagWebBrowser {
                RAG_MAX_RESULTS_CAP
            } else {
                MAX_ITEMS_CAP
            },
            max_crawl_depth: MAX_CRAWL_DEPTH_CAP,
            max_total_charge_usd: None,
            mark_output_untrusted: true,
            approval: false,
        })
    }

    fn clamp_timeout(&self, value: i64) -> i64 {
        value.min(self.max_timeout_secs).max(1)
    }

    fn clamp_items(&self, value: i64) -> i64 {
        value.min(self.max_items).max(1)
    }

    fn clamp_depth(&self, value: i64) -> i64 {
        value.min(self.max_crawl_depth).max(0)
    }

    /// The nearest valid memory size at most the cap, like Python's
    /// `_clamp_memory`.
    fn clamp_memory(&self, value: Option<i64>) -> Option<i64> {
        let value = value.filter(|v| *v > 0)?;
        let clamped = value.min(self.max_memory_mbytes).max(128);
        let mut index = VALID_MEMORY_MBYTES.partition_point(|v| *v < clamped);
        if VALID_MEMORY_MBYTES.get(index).is_none_or(|v| *v > self.max_memory_mbytes) {
            index = VALID_MEMORY_MBYTES
                .partition_point(|v| *v <= self.max_memory_mbytes)
                .saturating_sub(1);
        }
        VALID_MEMORY_MBYTES.get(index).copied()
    }

    async fn run(&self, call: ActorCall) -> Result<(ActorRun, Vec<Value>)> {
        self.client.run_call(&call).await
    }

    /// Runs the call; the source names whose content the output carries.
    async fn execute(&self, args: &Args<'_>) -> Result<(Outcome, Option<String>)> {
        let timeout = self.max_timeout_secs;
        let items = |run: ActorRun, items: Vec<Value>| Outcome::RunItems(run, items, None);
        let src = |id: &str| Some(id.to_owned());
        Ok(match self.kind {
            Kind::RunActor => {
                let actor_id = args.string("actor_id")?;
                let input = args.opt_object("run_input")?;
                let t = self.clamp_timeout(args.int("timeout_secs", DEFAULT_RUN_TIMEOUT_SECS)?);
                let memory = self.clamp_memory(args.opt_int("memory_mbytes")?);
                let run = self.client.run_actor(&actor_id, input.as_ref(), t, memory).await?;
                (Outcome::Run(run), None)
            }
            Kind::GetDatasetItems => {
                let dataset_id = args.string("dataset_id")?;
                let limit = self.clamp_items(args.int("limit", DEFAULT_DATASET_ITEMS_LIMIT)?);
                let offset = args.int("offset", 0)?.max(0);
                let found = self.client.get_dataset_items(&dataset_id, limit, offset).await?;
                (Outcome::Items(found), Some(format!("dataset/{dataset_id}")))
            }
            Kind::RunActorAndGetDataset | Kind::RunTaskAndGetDataset | Kind::RunTask => {
                let task = self.kind != Kind::RunActorAndGetDataset;
                let (id_key, input_key) =
                    if task { ("task_id", "task_input") } else { ("actor_id", "run_input") };
                let id = args.string(id_key)?;
                let input = args.opt_object(input_key)?;
                let t = self.clamp_timeout(args.int("timeout_secs", DEFAULT_RUN_TIMEOUT_SECS)?);
                let memory = self.clamp_memory(args.opt_int("memory_mbytes")?);
                if self.kind == Kind::RunTask {
                    let run = self.client.run_task(&id, input.as_ref(), t, memory).await?;
                    return Ok((Outcome::Run(run), None));
                }
                let limit =
                    self.clamp_items(args.int("dataset_items_limit", DEFAULT_DATASET_ITEMS_LIMIT)?);
                let run = if task {
                    self.client.run_task(&id, input.as_ref(), t, memory).await?
                } else {
                    self.client.run_actor(&id, input.as_ref(), t, memory).await?
                };
                let found =
                    self.client.get_dataset_items(&run.default_dataset_id, limit, 0).await?;
                let source = if task { format!("task/{id}") } else { id };
                (items(run, found), Some(source))
            }
            Kind::ScrapeUrl => {
                let url = args.string("url")?;
                let t = self.clamp_timeout(args.int("timeout_secs", DEFAULT_SCRAPE_TIMEOUT_SECS)?);
                let (run, found) = self.run(scrape_url_call(&url, t)).await?;
                let content = scraped_content(&url, &found)?;
                (
                    items(run, vec![json!({"url": url, "content": content})]),
                    src(WEBSITE_CONTENT_CRAWLER_ACTOR_ID),
                )
            }
            Kind::GoogleSearch => {
                let query = args.string("query")?;
                let max = self.clamp_items(args.int("max_results", DEFAULT_GOOGLE_MAX_RESULTS)?);
                let country = args.locale("country_code")?;
                let language = args.locale("language_code")?;
                let t = self.clamp_timeout(args.int("timeout_secs", DEFAULT_RUN_TIMEOUT_SECS)?);
                let (run, found) =
                    self.run(google_search_call(&query, max, country, language, t)).await?;
                (items(run, found), src(GOOGLE_SEARCH_ACTOR_ID))
            }
            Kind::WebCrawler => {
                let url = args.string("url")?;
                let pages = self.clamp_items(args.int("max_crawl_pages", DEFAULT_MAX_CRAWL_PAGES)?);
                let depth = self.clamp_depth(args.int("max_crawl_depth", DEFAULT_MAX_CRAWL_DEPTH)?);
                let crawler =
                    args.literal("crawler_type", Some(DEFAULT_CRAWLER_TYPE), CRAWLER_TYPES)?;
                let t = self.clamp_timeout(args.int("timeout_secs", DEFAULT_RUN_TIMEOUT_SECS)?);
                let (run, found) =
                    self.run(crawl_website_call(&url, pages, depth, &crawler, t)).await?;
                let pages = found
                    .iter()
                    .filter(|item| item.is_object())
                    .map(|item| {
                        json!({
                            "url": get_or_empty(item, "url"),
                            "title": safe_title(item),
                            "content": extract_content(item),
                        })
                    })
                    .collect();
                (items(run, pages), src(WEBSITE_CONTENT_CRAWLER_ACTOR_ID))
            }
            Kind::RagWebBrowser => {
                let query = args.string("query")?;
                let max = self.clamp_items(args.int("max_results", DEFAULT_RAG_MAX_RESULTS)?);
                let (run, found) = self.run(rag_web_search_call(&query, max, timeout)).await?;
                let results = found
                    .iter()
                    .filter(|item| item.is_object())
                    .map(|item| {
                        json!({
                            "url": extract_source(item),
                            "title": safe_title(item),
                            "content": extract_content(item),
                        })
                    })
                    .collect();
                (items(run, results), src(RAG_WEB_BROWSER_ACTOR_ID))
            }
            Kind::GoogleMaps => {
                let query = args.string("query")?;
                let max =
                    self.clamp_items(args.int("max_results", DEFAULT_GOOGLE_MAPS_MAX_RESULTS)?);
                let language = args.opt_string("language")?;
                let (run, found) =
                    self.run(google_maps_search_call(&query, max, language, timeout)).await?;
                (items(run, found), src(GOOGLE_MAPS_ACTOR_ID))
            }
            Kind::YouTube => {
                let query = args.string("search_query")?;
                let kind =
                    args.literal("search_type", Some("search"), &["search", "video", "channel"])?;
                let max = self.clamp_items(args.int("max_results", DEFAULT_YOUTUBE_MAX_RESULTS)?);
                let (run, found) =
                    self.run(youtube_scrape_call(&query, &kind, max, timeout)?).await?;
                (items(run, found), src(YOUTUBE_SCRAPER_ACTOR_ID))
            }
            Kind::Ecommerce => {
                let url = args.string("url")?;
                let kind = args.literal("url_type", Some("product"), &["product", "category"])?;
                let max = self.clamp_items(args.int("max_results", DEFAULT_ECOMMERCE_MAX_RESULTS)?);
                let (run, found) =
                    self.run(ecommerce_scrape_call(&url, &kind, max, timeout)?).await?;
                (items(run, found), src(ECOMMERCE_SCRAPER_ACTOR_ID))
            }
            Kind::Instagram => {
                let kind =
                    args.literal("search_type", None, &["user", "hashtag", "post", "comments"])?;
                let query = args.string("search_query")?;
                let max = self.clamp_items(args.int("max_results", DEFAULT_SOCIAL_RESULTS_LIMIT)?);
                let newer = args.opt_string("only_posts_newer_than")?;
                let call = instagram_scrape_call(&kind, &query, max, newer, timeout)?;
                let (run, found) = self.run(call).await?;
                (items(run, found), src(INSTAGRAM_ACTOR_ID))
            }
            Kind::LinkedInPosts => {
                let profile = args.string("profile_url")?;
                let max = self.clamp_items(args.int("max_results", DEFAULT_SOCIAL_RESULTS_LIMIT)?);
                let (run, found) =
                    self.run(linkedin_profile_posts_call(&profile, max, timeout)).await?;
                (items(run, found), src(LINKEDIN_POSTS_ACTOR_ID))
            }
            Kind::LinkedInSearch => {
                let query = args.string("query")?;
                let max =
                    self.clamp_items(args.int("max_results", DEFAULT_LINKEDIN_SEARCH_MAX_RESULTS)?);
                let (run, found) =
                    self.run(linkedin_profile_search_call(&query, max, timeout)).await?;
                (items(run, found), src(LINKEDIN_SEARCH_ACTOR_ID))
            }
            Kind::LinkedInDetail => {
                let profile = args.string("profile_url")?;
                let email = args.boolean("include_email", false)?;
                let (run, found) =
                    self.run(linkedin_profile_detail_call(&profile, email, timeout)).await?;
                (items(run, found), src(LINKEDIN_DETAIL_ACTOR_ID))
            }
            Kind::Twitter => {
                let query = args.string("search_query")?;
                let query_options = TwitterQuery {
                    search_mode: args.literal(
                        "search_mode",
                        Some("search"),
                        &["search", "user", "replies"],
                    )?,
                    max_results: self
                        .clamp_items(args.int("max_results", DEFAULT_SOCIAL_RESULTS_LIMIT)?),
                    start: args.opt_string("start")?,
                    end: args.opt_string("end")?,
                    sort: args.opt_literal("sort", &["Latest", "Top"])?,
                    timeout_secs: timeout,
                };
                let (run, found) = self.run(twitter_scrape_call(&query, query_options)?).await?;
                let demo = found.iter().any(|item| item.get("demo") == Some(&Value::Bool(true)));
                let notice = demo.then_some(NOTICE_TWITTER_DEMO);
                (Outcome::RunItems(run, found, notice), src(TWITTER_ACTOR_ID))
            }
            Kind::TikTok => {
                let query = args.string("search_query")?;
                let kind = args.literal(
                    "search_type",
                    Some("search"),
                    &["search", "user", "hashtag", "post"],
                )?;
                let max = self.clamp_items(args.int("max_results", DEFAULT_SOCIAL_RESULTS_LIMIT)?);
                let (run, found) =
                    self.run(tiktok_scrape_call(&query, &kind, max, timeout)?).await?;
                (items(run, found), src(TIKTOK_ACTOR_ID))
            }
            Kind::Facebook => {
                let page = args.string("page_url")?;
                let max = self.clamp_items(args.int("max_results", DEFAULT_SOCIAL_RESULTS_LIMIT)?);
                let newer = args.opt_string("only_posts_newer_than")?;
                let older = args.opt_string("only_posts_older_than")?;
                let call = facebook_posts_scrape_call(&page, max, newer, older, timeout);
                let (run, found) = self.run(call).await?;
                (items(run, found), src(FACEBOOK_ACTOR_ID))
            }
        })
    }

    async fn call(&self, args: Value) -> Result<String> {
        let (_, _, fields) = self.kind.spec();
        validate(self.kind.model(), &fields, &args)?;
        let Value::Object(map) = &args else {
            return Err(Error::InvalidInput("the arguments must be a JSON object".into()));
        };
        let args = Args { map };
        let (outcome, source) = match self.execute(&args).await {
            Ok(done) => done,
            // Python turns `RuntimeError` and `ValueError` into a
            // `ToolException`, whose text goes back to the model.
            Err(Error::Value(message)) => return Err(Error::Tool(message)),
            Err(other) => return Err(other),
        };
        let output = match outcome {
            Outcome::Run(run) => envelope(Some(&run), Vec::new(), None)?,
            Outcome::Items(items) => envelope(None, items, None)?,
            Outcome::RunItems(run, items, notice) => envelope(Some(&run), items, notice)?,
        };
        Ok(match source {
            Some(source) if self.mark_output_untrusted => {
                mark_untrusted(&output, &format!("apify:{source}"))
            }
            _ => output,
        })
    }
}

/// `run_id`, `status`, `dataset_id`, `started_at` and `finished_at`, like
/// Python's `_run_meta`.
fn run_meta(run: &ActorRun) -> Value {
    let time = |key: &str| match run.raw.get(key).and_then(Value::as_str) {
        Some(text) => json!(isoformat(text)),
        None => Value::Null,
    };
    json!({
        "run_id": run.id,
        "status": run.status,
        "dataset_id": run.default_dataset_id,
        "started_at": time("startedAt"),
        "finished_at": time("finishedAt"),
    })
}

/// The JSON envelope of Python's `_envelope`, as `json.dumps(...,
/// ensure_ascii=False)` writes it.
fn envelope(run: Option<&ActorRun>, items: Vec<Value>, notice: Option<&str>) -> Result<String> {
    let mut payload = Map::new();
    payload.insert("run".into(), run.map_or(Value::Null, run_meta));
    payload.insert("items".into(), Value::Array(items));
    if let Some(notice) = notice {
        payload.insert("notice".into(), json!(notice));
    }
    let compact = serde_json::to_string(&payload)
        .map_err(|e| Error::Parse(format!("cannot encode JSON: {e}")))?;
    python_dumps(&compact)
}

macro_rules! apify_tools {
    ($($(#[$doc:meta])* $name:ident => $kind:ident;)*) => {$(
        $(#[$doc])*
        ///
        /// Errors of the run come back to the model as text, as Python's
        /// `handle_tool_error=True` does; bad arguments fail with Pydantic's
        /// `ValidationError` text. No approval is needed by default, as in
        /// Python; add it with `with_approval(true)` or the agent's
        /// human-in-the-loop middleware.
        #[derive(Debug, Clone)]
        pub struct $name(Generic);

        impl $name {
            /// The tool with this token.
            pub fn new(token: &SecretString) -> Result<Self> {
                Self::with_config(token, HttpConfig::new(API_URL))
            }

            /// Reads the token from `APIFY_TOKEN` (or `APIFY_API_TOKEN`).
            pub fn from_env() -> Result<Self> {
                Self::new(&token_from_env()?)
            }

            /// Uses another endpoint or limits, for example a test server.
            pub fn with_config(token: &SecretString, config: HttpConfig) -> Result<Self> {
                Generic::new(Kind::$kind, token, config).map(Self)
            }

            /// Upper bound for the `timeout_secs` the model may request (600
            /// by default).
            #[must_use]
            pub fn with_max_timeout_secs(mut self, max: i64) -> Self {
                self.0.max_timeout_secs = max;
                self
            }

            /// Upper bound for the `memory_mbytes` the model may request
            /// (32768 by default).
            #[must_use]
            pub fn with_max_memory_mbytes(mut self, max: i64) -> Self {
                self.0.max_memory_mbytes = max;
                self
            }

            /// Upper bound for the limits the model may request (1000 by
            /// default, 100 for the RAG web browser).
            #[must_use]
            pub fn with_max_items(mut self, max: i64) -> Self {
                self.0.max_items = max;
                self
            }

            /// Upper bound for the `max_crawl_depth` the model may request
            /// (5 by default).
            #[must_use]
            pub fn with_max_crawl_depth(mut self, max: i64) -> Self {
                self.0.max_crawl_depth = max;
                self
            }

            /// Most each run may cost, in USD (unbounded by default). A
            /// limit below the Actor's own minimum makes the run fail.
            pub fn with_max_total_charge_usd(mut self, limit: f64) -> Result<Self> {
                charge_limit(Some(limit))?;
                self.0.max_total_charge_usd = Some(limit);
                self.0.client.max_total_charge_usd = Some(limit);
                Ok(self)
            }

            /// Whether third-party content is wrapped in untrusted-content
            /// markers (`true` by default).
            #[must_use]
            pub fn with_mark_output_untrusted(mut self, mark: bool) -> Self {
                self.0.mark_output_untrusted = mark;
                self
            }

            /// Whether each call needs approval first.
            #[must_use]
            pub fn with_approval(mut self, required: bool) -> Self {
                self.0.approval = required;
                self
            }

            /// Gives up waiting for a run after `max_wait`; unbounded by
            /// default.
            #[must_use]
            pub fn with_max_wait(mut self, max_wait: Duration) -> Self {
                self.0.client.client.set_max_wait(Some(max_wait));
                self
            }
        }

        #[async_trait]
        impl Tool for $name {
            fn definition(&self) -> &ToolDefinition {
                &self.0.definition
            }

            fn requires_approval(&self) -> bool {
                self.0.approval
            }

            async fn call(&self, args: Value) -> Result<String> {
                self.0.call(args).await
            }
        }
    )*};
}

apify_tools! {
    /// Runs an Actor and returns the run, like Python's `ApifyRunActorTool`.
    ApifyRunActorTool => RunActor;
    /// Reads items of a dataset, like Python's `ApifyGetDatasetItemsTool`.
    ApifyGetDatasetItemsTool => GetDatasetItems;
    /// Runs an Actor and returns its items, like Python's
    /// `ApifyRunActorAndGetDatasetTool`.
    ApifyRunActorAndGetDatasetTool => RunActorAndGetDataset;
    /// Scrapes one URL with the Website Content Crawler, like Python's
    /// `ApifyScrapeUrlTool`.
    ApifyScrapeUrlTool => ScrapeUrl;
    /// Runs a saved task and returns the run, like Python's
    /// `ApifyRunTaskTool`.
    ApifyRunTaskTool => RunTask;
    /// Runs a saved task and returns its items, like Python's
    /// `ApifyRunTaskAndGetDatasetTool`.
    ApifyRunTaskAndGetDatasetTool => RunTaskAndGetDataset;
    /// Google search results, like Python's `ApifyGoogleSearchTool`.
    ApifyGoogleSearchTool => GoogleSearch;
    /// Crawls a website, like Python's `ApifyWebCrawlerTool`.
    ApifyWebCrawlerTool => WebCrawler;
    /// Searches the web and reads the pages, like Python's
    /// `ApifyRAGWebBrowserTool`.
    ApifyRagWebBrowserTool => RagWebBrowser;
    /// Google Maps places, like Python's `ApifyGoogleMapsTool`.
    ApifyGoogleMapsTool => GoogleMaps;
    /// YouTube videos and channels, like Python's `ApifyYouTubeScraperTool`.
    ApifyYouTubeScraperTool => YouTube;
    /// Product data of a shop page, like Python's
    /// `ApifyEcommerceScraperTool`.
    ApifyEcommerceScraperTool => Ecommerce;
    /// Instagram profiles, hashtags, posts or comments, like Python's
    /// `ApifyInstagramScraperTool`.
    ApifyInstagramScraperTool => Instagram;
    /// Posts of a LinkedIn profile, like Python's
    /// `ApifyLinkedInProfilePostsTool`.
    ApifyLinkedInProfilePostsTool => LinkedInPosts;
    /// LinkedIn profile search, like Python's
    /// `ApifyLinkedInProfileSearchTool`.
    ApifyLinkedInProfileSearchTool => LinkedInSearch;
    /// One LinkedIn profile, like Python's `ApifyLinkedInProfileDetailTool`.
    ApifyLinkedInProfileDetailTool => LinkedInDetail;
    /// Tweets, like Python's `ApifyTwitterScraperTool`, with a notice when
    /// the Actor returns demo data.
    ApifyTwitterScraperTool => Twitter;
    /// TikTok videos, like Python's `ApifyTikTokScraperTool`.
    ApifyTikTokScraperTool => TikTok;
    /// Posts of a public Facebook page, like Python's
    /// `ApifyFacebookPostsScraperTool`.
    ApifyFacebookPostsScraperTool => Facebook;
}

fn arc<T: Tool + 'static>(tool: Result<T>) -> Result<Arc<dyn Tool>> {
    tool.map(|tool| Arc::new(tool) as Arc<dyn Tool>)
}

/// The core tools, in the order of Python's `APIFY_CORE_TOOLS`.
pub fn apify_core_tools(token: &SecretString, config: HttpConfig) -> Result<Vec<Arc<dyn Tool>>> {
    Ok(vec![
        arc(ApifyRunActorTool::with_config(token, config.clone()))?,
        arc(ApifyGetDatasetItemsTool::with_config(token, config.clone()))?,
        arc(ApifyRunActorAndGetDatasetTool::with_config(token, config.clone()))?,
        arc(ApifyScrapeUrlTool::with_config(token, config.clone()))?,
        arc(ApifyRunTaskTool::with_config(token, config.clone()))?,
        arc(ApifyRunTaskAndGetDatasetTool::with_config(token, config))?,
    ])
}

/// The search tools, in the order of Python's `APIFY_SEARCH_TOOLS`.
pub fn apify_search_tools(token: &SecretString, config: HttpConfig) -> Result<Vec<Arc<dyn Tool>>> {
    Ok(vec![
        arc(ApifyGoogleSearchTool::with_config(token, config.clone()))?,
        arc(ApifyWebCrawlerTool::with_config(token, config.clone()))?,
        arc(ApifyRagWebBrowserTool::with_config(token, config.clone()))?,
        arc(ApifyGoogleMapsTool::with_config(token, config.clone()))?,
        arc(ApifyYouTubeScraperTool::with_config(token, config.clone()))?,
        arc(ApifyEcommerceScraperTool::with_config(token, config))?,
    ])
}

/// The social media tools, in the order of Python's `APIFY_SOCIAL_TOOLS`.
pub fn apify_social_tools(token: &SecretString, config: HttpConfig) -> Result<Vec<Arc<dyn Tool>>> {
    Ok(vec![
        arc(ApifyInstagramScraperTool::with_config(token, config.clone()))?,
        arc(ApifyLinkedInProfilePostsTool::with_config(token, config.clone()))?,
        arc(ApifyLinkedInProfileSearchTool::with_config(token, config.clone()))?,
        arc(ApifyLinkedInProfileDetailTool::with_config(token, config.clone()))?,
        arc(ApifyTwitterScraperTool::with_config(token, config.clone()))?,
        arc(ApifyTikTokScraperTool::with_config(token, config.clone()))?,
        arc(ApifyFacebookPostsScraperTool::with_config(token, config))?,
    ])
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn tool() -> ApifyRunActorTool {
        ApifyRunActorTool::new(&SecretString::new("t")).unwrap()
    }

    #[test]
    fn clamps_like_python() {
        let tool = tool();
        let g = &tool.0;
        assert_eq!(g.clamp_memory(Some(300)), Some(512));
        assert_eq!(g.clamp_memory(Some(1)), Some(128));
        assert_eq!(g.clamp_memory(Some(0)), None);
        assert_eq!(g.clamp_memory(Some(100_000)), Some(32768));
        let small = tool.clone().with_max_memory_mbytes(1000);
        assert_eq!(small.0.clamp_memory(Some(900)), Some(512));
        assert_eq!(g.clamp_timeout(0), 1);
        assert_eq!(g.clamp_timeout(10_000), 600);
        assert_eq!(g.clamp_depth(-3), 0);
        assert_eq!(g.clamp_items(5000), 1000);
    }

    #[test]
    fn schemas_and_names() {
        let tool = tool();
        let parameters = &tool.definition().parameters;
        assert_eq!(parameters["required"], json!(["actor_id"]));
        assert_eq!(parameters["properties"]["timeout_secs"]["default"], json!(300));
        assert_eq!(parameters["properties"]["run_input"]["anyOf"][1], json!({"type": "null"}));
        assert!(tool.definition().description.starts_with("Run an Apify Actor synchronously"));
        let twitter = ApifyTwitterScraperTool::new(&SecretString::new("t")).unwrap();
        assert_eq!(twitter.definition().name, "apify_twitter_scraper");
        assert!(!tool.requires_approval());
    }

    #[test]
    fn validates_arguments() {
        let map = json!({"country_code": "US", "max_results": "7"});
        let args = Args { map: map.as_object().unwrap() };
        assert_eq!(args.locale("country_code").unwrap().as_deref(), Some("us"));
        assert_eq!(args.int("max_results", 1).unwrap(), 7);
        let (_, _, fields) = Kind::GoogleSearch.spec();
        let error = validate(
            "ApifyGoogleSearchInput",
            &fields,
            &json!({"max_results": 1.5, "country_code": "usa"}),
        )
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            "invalid input: 3 validation errors for ApifyGoogleSearchInput\nquery\n  Field required \
             [type=missing, input_value={'max_results': 1.5, 'country_code': 'usa'}, \
             input_type=dict]\n    For further information visit \
             https://errors.pydantic.dev/2.14/v/missing\nmax_results\n  Input should be a valid \
             integer, got a number with a fractional part [type=int_from_float, \
             input_value=1.5, input_type=float]\n    For further information visit \
             https://errors.pydantic.dev/2.14/v/int_from_float\ncountry_code\n  String should \
             match pattern '^[a-zA-Z]{2}$' [type=string_pattern_mismatch, input_value='usa', \
             input_type=str]\n    For further information visit \
             https://errors.pydantic.dev/2.14/v/string_pattern_mismatch"
        );
        let (_, _, fields) = Kind::Twitter.spec();
        let error =
            validate("T", &fields, &json!({"search_query": "q", "sort": "Old"})).unwrap_err();
        assert!(
            error.to_string().contains("Input should be 'Latest' or 'Top' [type=literal_error")
        );
        let (_, _, fields) = Kind::TikTok.spec();
        let error =
            validate("T", &fields, &json!({"search_query": "q", "search_type": "x"})).unwrap_err();
        assert!(error.to_string().contains("'search', 'user', 'hashtag' or 'post'"));
        assert_eq!(expected_literals(&["a"]), "'a'");
    }
}
