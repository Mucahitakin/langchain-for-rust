//! The Actor calls behind the ready-made tools, the crawl loader and the
//! search retriever, like Python's `ApifyToolsClient`.

use langchain_core::{Error, Result, SecretString};
use langchain_http::HttpConfig;
use serde_json::{Map, Value, json};

use crate::client::{ActorRun, ApifyClient, RunOptions, charge_limit};

pub(crate) const DEFAULT_RUN_TIMEOUT_SECS: i64 = 300;
pub(crate) const DEFAULT_SCRAPE_TIMEOUT_SECS: i64 = 120;
pub(crate) const DEFAULT_DATASET_ITEMS_LIMIT: i64 = 100;
pub(crate) const DEFAULT_MAX_CRAWL_PAGES: i64 = 10;
pub(crate) const DEFAULT_MAX_CRAWL_DEPTH: i64 = 1;
pub(crate) const DEFAULT_GOOGLE_MAX_RESULTS: i64 = 10;
pub(crate) const DEFAULT_RAG_MAX_RESULTS: i64 = 5;
pub(crate) const DEFAULT_SOCIAL_RESULTS_LIMIT: i64 = 20;
pub(crate) const DEFAULT_LINKEDIN_SEARCH_MAX_RESULTS: i64 = 10;
pub(crate) const DEFAULT_GOOGLE_MAPS_MAX_RESULTS: i64 = 10;
pub(crate) const DEFAULT_YOUTUBE_MAX_RESULTS: i64 = 10;
pub(crate) const DEFAULT_ECOMMERCE_MAX_RESULTS: i64 = 20;
pub(crate) const MAX_TIMEOUT_SECS_CAP: i64 = 600;
pub(crate) const MAX_MEMORY_MBYTES_CAP: i64 = 32768;
pub(crate) const MAX_ITEMS_CAP: i64 = 1000;
pub(crate) const MAX_CRAWL_DEPTH_CAP: i64 = 5;
pub(crate) const RAG_MAX_RESULTS_CAP: i64 = 100;
pub(crate) const DEFAULT_CRAWLER_TYPE: &str = "cheerio";

pub(crate) const WEBSITE_CONTENT_CRAWLER_ACTOR_ID: &str = "apify/website-content-crawler";
pub(crate) const GOOGLE_SEARCH_ACTOR_ID: &str = "apify/google-search-scraper";
pub(crate) const RAG_WEB_BROWSER_ACTOR_ID: &str = "apify/rag-web-browser";
pub(crate) const GOOGLE_MAPS_ACTOR_ID: &str = "compass/crawler-google-places";
pub(crate) const YOUTUBE_SCRAPER_ACTOR_ID: &str = "streamers/youtube-scraper";
pub(crate) const ECOMMERCE_SCRAPER_ACTOR_ID: &str = "apify/e-commerce-scraping-tool";
pub(crate) const INSTAGRAM_ACTOR_ID: &str = "apify/instagram-scraper";
pub(crate) const LINKEDIN_POSTS_ACTOR_ID: &str = "apimaestro/linkedin-profile-posts";
pub(crate) const LINKEDIN_SEARCH_ACTOR_ID: &str = "harvestapi/linkedin-profile-search";
pub(crate) const LINKEDIN_DETAIL_ACTOR_ID: &str = "apimaestro/linkedin-profile-detail";
pub(crate) const TWITTER_ACTOR_ID: &str = "apidojo/twitter-scraper-lite";
pub(crate) const TIKTOK_ACTOR_ID: &str = "clockworks/tiktok-scraper";
pub(crate) const FACEBOOK_ACTOR_ID: &str = "apify/facebook-posts-scraper";

/// One Actor run and how many of its dataset items to read, like Python's
/// `_ActorCall`.
#[derive(Debug, Clone)]
pub(crate) struct ActorCall {
    pub(crate) actor_id: &'static str,
    pub(crate) input: Value,
    pub(crate) timeout_secs: i64,
    pub(crate) dataset_items_limit: i64,
    /// Google search keeps only the organic results, at most this many.
    pub(crate) organic: Option<i64>,
}

impl ActorCall {
    fn new(actor_id: &'static str, input: Value, timeout_secs: i64, limit: i64) -> Self {
        Self { actor_id, input, timeout_secs, dataset_items_limit: limit, organic: None }
    }
}

/// The client of the ready-made helpers.
#[derive(Clone)]
pub(crate) struct ToolsClient {
    pub(crate) client: ApifyClient,
    pub(crate) max_total_charge_usd: Option<f64>,
}

/// The text of a failed request, as `str()` of the Python client's error.
fn reason(error: &Error) -> String {
    match error {
        Error::Provider { message, .. } => message.clone(),
        other => other.to_string(),
    }
}

impl ToolsClient {
    pub(crate) fn new(
        token: &SecretString,
        config: HttpConfig,
        max_total_charge_usd: Option<f64>,
    ) -> Result<Self> {
        charge_limit(max_total_charge_usd)?;
        Ok(Self { client: ApifyClient::new(token, config)?, max_total_charge_usd })
    }

    fn options(&self, timeout_secs: i64, memory_mbytes: Option<i64>) -> RunOptions {
        RunOptions {
            build: None,
            memory_mbytes: memory_mbytes.and_then(|m| u32::try_from(m).ok()),
            timeout_secs: Some(u64::try_from(timeout_secs).unwrap_or(0)),
            max_total_charge_usd: self.max_total_charge_usd,
        }
    }

    pub(crate) async fn run_actor(
        &self,
        actor_id: &str,
        input: Option<&Value>,
        timeout_secs: i64,
        memory_mbytes: Option<i64>,
    ) -> Result<ActorRun> {
        let options = self.options(timeout_secs, memory_mbytes);
        let run = self.client.call_actor_opt(actor_id, input, &options).await.map_err(|e| {
            Error::Value(format!("Apify Actor call failed for {actor_id}: {}", reason(&e)))
        })?;
        finished(run)
    }

    pub(crate) async fn run_task(
        &self,
        task_id: &str,
        input: Option<&Value>,
        timeout_secs: i64,
        memory_mbytes: Option<i64>,
    ) -> Result<ActorRun> {
        let options = self.options(timeout_secs, memory_mbytes);
        let run = self.client.call_task_opt(task_id, input, &options).await.map_err(|e| {
            Error::Value(format!("Apify task call failed for {task_id}: {}", reason(&e)))
        })?;
        finished(run)
    }

    pub(crate) async fn get_dataset_items(
        &self,
        dataset_id: &str,
        limit: i64,
        offset: i64,
    ) -> Result<Vec<Value>> {
        let limit = u64::try_from(limit).unwrap_or(0);
        let offset = u64::try_from(offset).unwrap_or(0);
        self.client.dataset_page(dataset_id, offset, limit).await.map(|(items, _)| items).map_err(
            |e| {
                Error::Value(format!("Apify dataset fetch failed for {dataset_id}: {}", reason(&e)))
            },
        )
    }

    pub(crate) async fn run_call(&self, call: &ActorCall) -> Result<(ActorRun, Vec<Value>)> {
        let run = self.run_actor(call.actor_id, Some(&call.input), call.timeout_secs, None).await?;
        let items =
            self.get_dataset_items(&run.default_dataset_id, call.dataset_items_limit, 0).await?;
        let items = match call.organic {
            Some(max) => organic_results(&items, max),
            None => items,
        };
        Ok((run, items))
    }
}

/// Fails unless the run succeeded, like Python's `_check_run_status`.
fn finished(run: ActorRun) -> Result<ActorRun> {
    if run.status == "SUCCEEDED" {
        return Ok(run);
    }
    let mut message = format!("Actor run {} ended with status {}.", run.id, run.status);
    if let Some(status_message) = run.raw.get("statusMessage").and_then(Value::as_str)
        && !status_message.is_empty()
    {
        message.push(' ');
        message.push_str(status_message);
    }
    Err(Error::Value(message))
}

fn organic_results(items: &[Value], max: i64) -> Vec<Value> {
    let field = |organic: &Value, key: &str| organic.get(key).cloned().unwrap_or_else(|| json!(""));
    items
        .iter()
        .filter_map(|item| item.get("organicResults").and_then(Value::as_array))
        .flatten()
        .map(|organic| {
            json!({
                "title": field(organic, "title"),
                "url": field(organic, "url"),
                "description": field(organic, "description"),
            })
        })
        .take(usize::try_from(max).unwrap_or(0))
        .collect()
}

/// The content of the first item and whether it is markdown, like Python's
/// `_scraped_content`.
pub(crate) fn scraped_content(url: &str, items: &[Value]) -> Result<Value> {
    let empty = || Error::Value(format!("No content extracted from {url}."));
    let first = items.first().ok_or_else(empty)?;
    let content = extract_content(first);
    if !truthy(&content) {
        return Err(empty());
    }
    Ok(content)
}

/// Python's truthiness of a JSON value.
pub(crate) fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|n| n != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `item.get(key, '')`.
pub(crate) fn get_or_empty(item: &Value, key: &str) -> Value {
    item.get(key).cloned().unwrap_or_else(|| json!(""))
}

/// `markdown`, else `text`, else `""`, like Python's `_extract_content`.
pub(crate) fn extract_content(item: &Value) -> Value {
    ["markdown", "text"]
        .iter()
        .filter_map(|key| item.get(*key))
        .find(|value| truthy(value))
        .cloned()
        .unwrap_or_else(|| json!(""))
}

fn item_metadata(item: &Value) -> Option<&Map<String, Value>> {
    item.get("metadata").and_then(Value::as_object)
}

/// `metadata.title`, else `""`, like Python's `_safe_title`.
pub(crate) fn safe_title(item: &Value) -> Value {
    item_metadata(item).and_then(|meta| meta.get("title")).cloned().unwrap_or_else(|| json!(""))
}

/// `metadata.url`, else `crawledUrl`, else `url`, like Python's
/// `_extract_source`.
pub(crate) fn extract_source(item: &Value) -> Value {
    if let Some(url) = item_metadata(item).and_then(|meta| meta.get("url")).filter(|v| truthy(v)) {
        return url.clone();
    }
    if let Some(url) = item.get("crawledUrl").filter(|v| truthy(v)) {
        return url.clone();
    }
    get_or_empty(item, "url")
}

/// A JSON object from pairs, leaving out the `None` values.
fn object<const N: usize>(pairs: [(&str, Option<Value>); N]) -> Value {
    Value::Object(
        pairs.into_iter().filter_map(|(key, value)| Some((key.to_owned(), value?))).collect(),
    )
}

pub(crate) fn scrape_url_call(url: &str, timeout_secs: i64) -> ActorCall {
    ActorCall::new(
        WEBSITE_CONTENT_CRAWLER_ACTOR_ID,
        json!({"startUrls": [{"url": url}], "maxCrawlPages": 1}),
        timeout_secs,
        1,
    )
}

fn build_instagram_url(search_type: &str, search_query: &str) -> String {
    if search_query.starts_with("http://") || search_query.starts_with("https://") {
        return search_query.to_owned();
    }
    match search_type {
        "hashtag" => format!(
            "https://www.instagram.com/explore/tags/{}/",
            search_query.strip_prefix('#').unwrap_or(search_query)
        ),
        "user" => format!(
            "https://www.instagram.com/{}/",
            search_query.strip_prefix('@').unwrap_or(search_query)
        ),
        _ => format!("https://www.instagram.com/p/{search_query}/"),
    }
}

pub(crate) fn instagram_scrape_call(
    search_type: &str,
    search_query: &str,
    max_results: i64,
    only_posts_newer_than: Option<String>,
    timeout_secs: i64,
) -> Result<ActorCall> {
    let results_type = match search_type {
        "user" | "hashtag" | "post" => "posts",
        "comments" => "comments",
        other => {
            return Err(Error::Value(format!(
                "Unsupported Instagram search_type '{other}'. Expected one of: ['comments', \
                 'hashtag', 'post', 'user']."
            )));
        }
    };
    let input = object([
        ("directUrls", Some(json!([build_instagram_url(search_type, search_query)]))),
        ("resultsType", Some(json!(results_type))),
        ("resultsLimit", Some(json!(max_results))),
        ("onlyPostsNewerThan", only_posts_newer_than.map(Value::String)),
    ]);
    Ok(ActorCall::new(INSTAGRAM_ACTOR_ID, input, timeout_secs, max_results))
}

pub(crate) fn google_search_call(
    query: &str,
    max_results: i64,
    country_code: Option<String>,
    language_code: Option<String>,
    timeout_secs: i64,
) -> ActorCall {
    let input = object([
        ("queries", Some(json!(query))),
        ("maxPagesPerQuery", Some(json!(((max_results + 9).div_euclid(10)).max(1)))),
        ("countryCode", country_code.map(Value::String)),
        ("languageCode", language_code.map(Value::String)),
    ]);
    let mut call = ActorCall::new(GOOGLE_SEARCH_ACTOR_ID, input, timeout_secs, max_results);
    call.organic = Some(max_results);
    call
}

pub(crate) fn rag_web_search_call(query: &str, max_results: i64, timeout_secs: i64) -> ActorCall {
    ActorCall::new(
        RAG_WEB_BROWSER_ACTOR_ID,
        json!({"query": query, "maxResults": max_results}),
        timeout_secs,
        max_results,
    )
}

pub(crate) fn linkedin_profile_posts_call(
    profile_url: &str,
    max_results: i64,
    timeout_secs: i64,
) -> ActorCall {
    ActorCall::new(
        LINKEDIN_POSTS_ACTOR_ID,
        json!({"username": profile_url, "total_posts": max_results}),
        timeout_secs,
        max_results,
    )
}

pub(crate) fn linkedin_profile_search_call(
    query: &str,
    max_results: i64,
    timeout_secs: i64,
) -> ActorCall {
    ActorCall::new(
        LINKEDIN_SEARCH_ACTOR_ID,
        json!({"searchQuery": query, "maxItems": max_results}),
        timeout_secs,
        max_results,
    )
}

pub(crate) fn google_maps_search_call(
    query: &str,
    max_results: i64,
    language: Option<String>,
    timeout_secs: i64,
) -> ActorCall {
    let input = object([
        ("searchStringsArray", Some(json!([query]))),
        ("maxCrawledPlacesPerSearch", Some(json!(max_results))),
        ("language", language.map(Value::String)),
    ]);
    ActorCall::new(GOOGLE_MAPS_ACTOR_ID, input, timeout_secs, max_results)
}

pub(crate) fn linkedin_profile_detail_call(
    profile_url: &str,
    include_email: bool,
    timeout_secs: i64,
) -> ActorCall {
    ActorCall::new(
        LINKEDIN_DETAIL_ACTOR_ID,
        json!({"username": profile_url, "includeEmail": include_email}),
        timeout_secs,
        1,
    )
}

/// The options of a Twitter/X scrape.
pub(crate) struct TwitterQuery {
    pub(crate) search_mode: String,
    pub(crate) max_results: i64,
    pub(crate) start: Option<String>,
    pub(crate) end: Option<String>,
    pub(crate) sort: Option<String>,
    pub(crate) timeout_secs: i64,
}

pub(crate) fn twitter_scrape_call(search_query: &str, query: TwitterQuery) -> Result<ActorCall> {
    let (key, value) = match query.search_mode.as_str() {
        "search" => ("searchTerms", json!([search_query])),
        "user" => {
            ("twitterHandles", json!([search_query.strip_prefix('@').unwrap_or(search_query)]))
        }
        "replies" => ("startUrls", json!([search_query])),
        other => {
            return Err(Error::Value(format!(
                "Unsupported Twitter search_mode '{other}'. Expected one of: ['search', 'user', \
                 'replies']."
            )));
        }
    };
    let input = object([
        ("maxItems", Some(json!(query.max_results))),
        (key, Some(value)),
        ("start", query.start.map(Value::String)),
        ("end", query.end.map(Value::String)),
        ("sort", query.sort.map(Value::String)),
    ]);
    Ok(ActorCall::new(TWITTER_ACTOR_ID, input, query.timeout_secs, query.max_results))
}

pub(crate) fn tiktok_scrape_call(
    search_query: &str,
    search_type: &str,
    max_results: i64,
    timeout_secs: i64,
) -> Result<ActorCall> {
    let (key, value) = match search_type {
        "search" => ("searchQueries", json!([search_query])),
        "user" => ("profiles", json!([search_query.strip_prefix('@').unwrap_or(search_query)])),
        "hashtag" => ("hashtags", json!([search_query.strip_prefix('#').unwrap_or(search_query)])),
        "post" => ("postURLs", json!([search_query])),
        other => {
            return Err(Error::Value(format!(
                "Unsupported TikTok search_type '{other}'. Expected one of: ['search', 'user', \
                 'hashtag', 'post']."
            )));
        }
    };
    let input = object([("resultsPerPage", Some(json!(max_results))), (key, Some(value))]);
    Ok(ActorCall::new(TIKTOK_ACTOR_ID, input, timeout_secs, max_results))
}

pub(crate) fn facebook_posts_scrape_call(
    page_url: &str,
    max_results: i64,
    only_posts_newer_than: Option<String>,
    only_posts_older_than: Option<String>,
    timeout_secs: i64,
) -> ActorCall {
    let input = object([
        ("startUrls", Some(json!([{"url": page_url}]))),
        ("resultsLimit", Some(json!(max_results))),
        ("onlyPostsNewerThan", only_posts_newer_than.map(Value::String)),
        ("onlyPostsOlderThan", only_posts_older_than.map(Value::String)),
    ]);
    ActorCall::new(FACEBOOK_ACTOR_ID, input, timeout_secs, max_results)
}

pub(crate) fn youtube_scrape_call(
    search_query: &str,
    search_type: &str,
    max_results: i64,
    timeout_secs: i64,
) -> Result<ActorCall> {
    let (key, value) = match search_type {
        "search" => ("searchQueries", json!([search_query])),
        "video" | "channel" => ("startUrls", json!([{"url": search_query}])),
        other => {
            return Err(Error::Value(format!(
                "Invalid search_type '{other}'; expected one of ('search', 'video', 'channel')."
            )));
        }
    };
    let input = object([("maxResults", Some(json!(max_results))), (key, Some(value))]);
    Ok(ActorCall::new(YOUTUBE_SCRAPER_ACTOR_ID, input, timeout_secs, max_results))
}

pub(crate) fn ecommerce_scrape_call(
    url: &str,
    url_type: &str,
    max_results: i64,
    timeout_secs: i64,
) -> Result<ActorCall> {
    let key = match url_type {
        "product" => "detailsUrls",
        "category" => "listingUrls",
        other => {
            return Err(Error::Value(format!(
                "Invalid url_type '{other}'; expected one of ('product', 'category')."
            )));
        }
    };
    let input = object([
        (key, Some(json!([{"url": url}]))),
        ("maxProductResults", Some(json!(max_results))),
    ]);
    Ok(ActorCall::new(ECOMMERCE_SCRAPER_ACTOR_ID, input, timeout_secs, max_results))
}

pub(crate) fn crawl_website_call(
    url: &str,
    max_crawl_pages: i64,
    max_crawl_depth: i64,
    crawler_type: &str,
    timeout_secs: i64,
) -> ActorCall {
    ActorCall::new(
        WEBSITE_CONTENT_CRAWLER_ACTOR_ID,
        json!({
            "startUrls": [{"url": url}],
            "maxCrawlPages": max_crawl_pages,
            "maxCrawlDepth": max_crawl_depth,
            "crawlerType": crawler_type,
        }),
        timeout_secs,
        max_crawl_pages,
    )
}

/// A datetime from the API (`2025-01-02T03:04:05.678Z`) as Python's
/// `datetime.isoformat()` writes the parsed value.
pub(crate) fn isoformat(text: &str) -> String {
    let Some(base) = text.strip_suffix('Z') else { return text.to_owned() };
    let (seconds, fraction) = match base.split_once('.') {
        Some((seconds, fraction)) => (seconds, fraction),
        None => (base, ""),
    };
    if seconds.len() != 19 || !fraction.bytes().all(|b| b.is_ascii_digit()) || fraction.len() > 6 {
        return text.to_owned();
    }
    let micros: u32 = format!("{fraction:0<6}").parse().unwrap_or(0);
    if micros == 0 { format!("{seconds}+00:00") } else { format!("{seconds}.{micros:06}+00:00") }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn builds_inputs_like_python() {
        let call = google_search_call("q", 25, Some("us".into()), None, 300);
        assert_eq!(call.input, json!({"queries": "q", "maxPagesPerQuery": 3, "countryCode": "us"}));
        assert_eq!(
            build_instagram_url("hashtag", "#rust"),
            "https://www.instagram.com/explore/tags/rust/"
        );
        assert_eq!(build_instagram_url("user", "@a"), "https://www.instagram.com/a/");
        assert_eq!(build_instagram_url("post", "X1"), "https://www.instagram.com/p/X1/");
        let tw = TwitterQuery {
            search_mode: "user".into(),
            max_results: 5,
            start: None,
            end: Some("2025".into()),
            sort: None,
            timeout_secs: 1,
        };
        assert_eq!(
            twitter_scrape_call("@x", tw).unwrap().input,
            json!({"maxItems": 5, "twitterHandles": ["x"], "end": "2025"})
        );
        assert!(tiktok_scrape_call("a", "bad", 1, 1).is_err());
        assert_eq!(
            ecommerce_scrape_call("u", "category", 2, 1).unwrap().input,
            json!({"listingUrls": [{"url": "u"}], "maxProductResults": 2})
        );
        assert_eq!(isoformat("2025-01-02T03:04:05.678Z"), "2025-01-02T03:04:05.678000+00:00");
        assert_eq!(isoformat("2025-01-02T03:04:05.000Z"), "2025-01-02T03:04:05+00:00");
        let item = json!({"metadata": {"url": ""}, "crawledUrl": "c", "text": "t", "markdown": ""});
        assert_eq!(extract_source(&item), json!("c"));
        assert_eq!(extract_content(&item), json!("t"));
        assert_eq!(safe_title(&json!({"metadata": null})), json!(""));
        let organic = organic_results(
            &[json!({"organicResults": [{"title": "a"}, {"title": "b", "url": "u"}]})],
            1,
        );
        assert_eq!(organic, vec![json!({"title": "a", "url": "", "description": ""})]);
    }
}
