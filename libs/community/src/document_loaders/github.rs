//! Files of a GitHub repository, like `GithubRepoLoader` of LangChain JS.

use std::collections::VecDeque;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt, TryStreamExt};
use globset::{GlobBuilder, GlobSet, GlobSetBuilder};
use langchain_core::{BaseLoader, Document, Error, Result, SecretString};
use langchain_document_loaders::Limits;
use langchain_http::{HttpClient, HttpConfig, RawResponse};
use serde::Deserialize;

use super::common::{
    DEFAULT_MAX_DOCUMENTS, ParseMode, concurrency, finish, flatten_documents, parse_file,
    path_segment, percent_encode,
};

const PROVIDER: &str = "github";
const API: &str = "https://api.github.com";
const WEB: &str = "https://github.com";
const TOKEN_VARIABLE: &str = "GITHUB_ACCESS_TOKEN";
/// Most tree requests when a recursive listing is truncated.
const MAX_TREE_REQUESTS: usize = 2_000;

/// Loads the files of a GitHub repository at a branch, tag or commit through
/// the REST API, one document per text file (or more, for formats such as
/// CSV): `git/trees/{ref}?recursive=1` lists the files and
/// `git/blobs/{sha}` fetches each one. When GitHub truncates the recursive
/// listing (very large repositories), the loader walks the tree one
/// directory at a time instead, with a queue.
///
/// Text files (UTF-8 without NUL bytes) are loaded as they are; other files
/// are parsed by the loader for their extension in
/// `langchain-document-loaders` (PDF, DOCX and others with the `loader-*`
/// features) or skipped. Submodules are skipped. Metadata: `source` (the
/// path in the repository), `repository` (`https://github.com/{owner}/{repo}`),
/// `branch`, `url` (the file on github.com) and `sha` (of the blob).
///
/// Filters: [`with_ignore_paths`](Self::with_ignore_paths) takes globs
/// matched against the path (`*` crosses `/`, so `*.png` matches at any
/// depth; `docs/**` a directory), files larger than
/// [`with_max_file_size`](Self::with_max_file_size) (1 MiB by default) are
/// skipped, and at most [`with_max_files`](Self::with_max_files) files (1000
/// by default) are loaded, 2 at a time.
///
/// Authentication: a token from `GITHUB_ACCESS_TOKEN` or
/// [`with_access_token`](Self::with_access_token), optional for public
/// repositories (which then share GitHub's limit of 60 requests an hour).
/// When GitHub reports its rate limit exhausted (`x-ratelimit-remaining: 0`,
/// or a 403/429 reply about the rate limit), the load ends with a clear
/// [`Error::Provider`]. Point [`with_config`](Self::with_config) at
/// `https://HOST/api/v3` for GitHub Enterprise Server and set the web URL
/// with [`with_web_url`](Self::with_web_url).
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::GithubRepoLoader;
/// use langchain_core::BaseLoader;
///
/// let loader = GithubRepoLoader::new("langchain-ai", "langchainjs")?
///     .with_branch("main")
///     .with_ignore_paths(["*.png", "examples/**"])?;
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct GithubRepoLoader {
    api: HttpClient,
    raw: HttpClient,
    config: HttpConfig,
    owner: String,
    repo: String,
    branch: String,
    recursive: bool,
    ignore: Option<GlobSet>,
    ignore_patterns: Vec<String>,
    max_file_size: u64,
    max_files: usize,
    concurrency: usize,
    max_documents: usize,
    web_url: String,
    limits: Limits,
    rate: Arc<RateLimit>,
}

impl fmt::Debug for GithubRepoLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GithubRepoLoader")
            .field("api", &self.config.base_url)
            .field("owner", &self.owner)
            .field("repo", &self.repo)
            .field("branch", &self.branch)
            .field("recursive", &self.recursive)
            .field("ignore_paths", &self.ignore_patterns)
            .field("max_file_size", &self.max_file_size)
            .field("max_files", &self.max_files)
            .field("concurrency", &self.concurrency)
            .finish_non_exhaustive()
    }
}

/// The last rate limit GitHub reported.
#[derive(Debug, Default)]
struct RateLimit {
    /// Requests left and when the limit resets (seconds since 1970).
    state: Mutex<Option<(u64, Option<u64>)>>,
}

#[derive(Deserialize)]
struct Tree {
    #[serde(default)]
    tree: Vec<TreeEntry>,
    #[serde(default)]
    truncated: bool,
}

#[derive(Deserialize)]
struct TreeEntry {
    path: String,
    #[serde(rename = "type")]
    kind: String,
    sha: String,
    #[serde(default)]
    size: Option<u64>,
}

/// A file to load.
#[derive(Debug, Clone)]
struct File {
    path: String,
    sha: String,
}

impl GithubRepoLoader {
    /// Loads `owner/repo` from `api.github.com` at the `main` branch, with
    /// the token in `GITHUB_ACCESS_TOKEN` when it is set.
    pub fn new(owner: &str, repo: &str) -> Result<Self> {
        let loader = Self::with_config(owner, repo, HttpConfig::new(API))?;
        match SecretString::from_env(TOKEN_VARIABLE) {
            Ok(token) => loader.with_access_token(&token),
            Err(_) => Ok(loader),
        }
    }

    /// Uses another API endpoint or limits (`config.base_url` is the API
    /// root, such as `https://api.github.com`), without a token.
    pub fn with_config(owner: &str, repo: &str, config: HttpConfig) -> Result<Self> {
        for (what, value) in [("owner", owner), ("repository", repo)] {
            let valid = !value.is_empty()
                && value.len() <= 100
                && value != "."
                && value != ".."
                && value
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'));
            if !valid {
                return Err(Error::InvalidInput(format!("the GitHub {what} name is not valid")));
            }
        }
        let (api, raw) = clients(&config, None)?;
        Ok(Self {
            api,
            raw,
            config,
            owner: owner.to_owned(),
            repo: repo.to_owned(),
            branch: "main".to_owned(),
            recursive: true,
            ignore: None,
            ignore_patterns: Vec::new(),
            max_file_size: 1024 * 1024,
            max_files: 1000,
            concurrency: 2,
            max_documents: DEFAULT_MAX_DOCUMENTS,
            web_url: WEB.to_owned(),
            limits: Limits::default(),
            rate: Arc::new(RateLimit::default()),
        })
    }

    /// Authenticates with `token` (a personal access token or an app
    /// token), sent as a bearer token and removed from errors.
    pub fn with_access_token(mut self, token: &SecretString) -> Result<Self> {
        let (api, raw) = clients(&self.config, Some(token))?;
        self.api = api;
        self.raw = raw;
        Ok(self)
    }

    /// Loads this branch, tag or commit (`main` by default).
    #[must_use]
    pub fn with_branch(mut self, branch: impl Into<String>) -> Self {
        self.branch = branch.into();
        self
    }

    /// Whether to load subdirectories (`true` by default).
    #[must_use]
    pub fn recursive(mut self, recursive: bool) -> Self {
        self.recursive = recursive;
        self
    }

    /// Skips files whose path matches one of these globs. An invalid glob
    /// is an error.
    pub fn with_ignore_paths<I, S>(mut self, globs: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.ignore_patterns.extend(globs.into_iter().map(Into::into));
        let mut builder = GlobSetBuilder::new();
        for pattern in &self.ignore_patterns {
            let glob = GlobBuilder::new(pattern)
                .literal_separator(false)
                .build()
                .map_err(|error| Error::Config(format!("invalid ignore glob: {error}")))?;
            builder.add(glob);
        }
        let set = builder
            .build()
            .map_err(|error| Error::Config(format!("invalid ignore glob: {error}")))?;
        self.ignore = Some(set);
        Ok(self)
    }

    /// Skips files larger than `bytes` (1 MiB by default).
    #[must_use]
    pub fn with_max_file_size(mut self, bytes: u64) -> Self {
        self.max_file_size = bytes;
        self
    }

    /// Loads at most `max` files (1000 by default).
    #[must_use]
    pub fn with_max_files(mut self, max: usize) -> Self {
        self.max_files = max;
        self
    }

    /// Fetches up to `concurrency` files at once (2 by default, at most 64).
    #[must_use]
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = super::common::concurrency(concurrency);
        self
    }

    /// Returns at most `max` documents (10 000 by default).
    #[must_use]
    pub fn with_max_documents(mut self, max: usize) -> Self {
        self.max_documents = max;
        self
    }

    /// The web address used in the `repository` and `url` metadata
    /// (`https://github.com` by default).
    #[must_use]
    pub fn with_web_url(mut self, url: impl Into<String>) -> Self {
        self.web_url = url.into().trim_end_matches('/').to_owned();
        self
    }

    /// Limits of the file parsers.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    fn repo_path(&self) -> String {
        format!("/repos/{}/{}", self.owner, self.repo)
    }

    fn rate_limited(reset: Option<u64>) -> Error {
        let reset = reset
            .map_or_else(String::new, |at| format!(" (it resets at {at}, in seconds since 1970)"));
        Error::Provider {
            provider: PROVIDER.to_owned(),
            status: Some(403),
            message: format!(
                "the GitHub API rate limit is exhausted{reset}; set {TOKEN_VARIABLE} for a higher limit"
            ),
            retryable: false,
            retry_after: None,
        }
    }

    /// Sends a GET, refusing to when GitHub reported no requests left.
    async fn get(&self, client: &HttpClient, path: &str) -> Result<RawResponse> {
        let known = *self.rate.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((0, reset)) = known {
            return Err(Self::rate_limited(reset));
        }
        match client.send_raw("GET", path, None).await {
            Ok(response) => {
                let number = |name: &str| response.header(name).and_then(|v| v.trim().parse().ok());
                if let Some(remaining) = number("x-ratelimit-remaining") {
                    *self.rate.state.lock().unwrap_or_else(PoisonError::into_inner) =
                        Some((remaining, number("x-ratelimit-reset")));
                }
                Ok(response)
            }
            Err(Error::Provider { status: Some(403 | 429), message, .. })
                if message.to_ascii_lowercase().contains("rate limit") =>
            {
                Err(Self::rate_limited(None))
            }
            Err(error) => Err(error),
        }
    }

    async fn tree(&self, tree_ish: &str, recursive: bool) -> Result<Tree> {
        let mut path = format!("{}/git/trees/{tree_ish}", self.repo_path());
        if recursive {
            path.push_str("?recursive=1");
        }
        let response = self.get(&self.api, &path).await?;
        serde_json::from_slice(&response.body)
            .map_err(|error| Error::Parse(format!("unexpected GitHub tree listing: {error}")))
    }

    fn keeps(&self, entry: &TreeEntry) -> bool {
        entry.kind == "blob"
            && entry.size.is_none_or(|size| size <= self.max_file_size)
            && !self.ignore.as_ref().is_some_and(|set| set.is_match(&entry.path))
    }

    /// The files to load, in the order GitHub lists them.
    async fn files(&self) -> Result<Vec<File>> {
        let reference = path_segment("branch", &self.branch)?;
        let mut files = Vec::new();
        let listing = self.tree(&reference, self.recursive).await?;
        if !(listing.truncated && self.recursive) {
            for entry in listing.tree {
                if files.len() >= self.max_files {
                    break;
                }
                if self.keeps(&entry) {
                    files.push(File { path: entry.path, sha: entry.sha });
                }
            }
            return Ok(files);
        }
        // The recursive listing was cut: walk one directory at a time.
        let mut queue = VecDeque::from([(String::new(), reference)]);
        let mut requests = 0usize;
        while let Some((prefix, tree_ish)) = queue.pop_front() {
            if files.len() >= self.max_files {
                break;
            }
            requests += 1;
            if requests > MAX_TREE_REQUESTS {
                return Err(Error::LimitExceeded(format!(
                    "the repository has more than {MAX_TREE_REQUESTS} directories"
                )));
            }
            let listing = self.tree(&tree_ish, false).await?;
            if listing.truncated {
                return Err(Error::LimitExceeded(format!(
                    "GitHub truncated the listing of the directory {prefix:?}"
                )));
            }
            for mut entry in listing.tree {
                entry.path = format!("{prefix}{}", entry.path);
                if entry.kind == "tree" {
                    let sha = path_segment("tree sha", &entry.sha)?;
                    queue.push_back((format!("{}/", entry.path), sha));
                } else if files.len() < self.max_files && self.keeps(&entry) {
                    files.push(File { path: entry.path, sha: entry.sha });
                }
            }
        }
        Ok(files)
    }

    async fn load_file(&self, file: File) -> Result<Vec<Document>> {
        let sha = path_segment("blob sha", &file.sha)?;
        let path = format!("{}/git/blobs/{sha}", self.repo_path());
        let response = self.get(&self.raw, &path).await?;
        let documents = parse_file(
            file.path.clone(),
            file.path.clone(),
            response.body.to_vec(),
            self.limits,
            ParseMode::TextFirst,
        )
        .await?;
        let repository = format!("{}/{}/{}", self.web_url, self.owner, self.repo);
        let url = format!(
            "{repository}/blob/{}/{}",
            percent_encode(&self.branch, true),
            percent_encode(&file.path, true)
        );
        Ok(documents
            .into_iter()
            .map(|document| {
                document
                    .with_metadata("repository", repository.clone())
                    .with_metadata("branch", self.branch.clone())
                    .with_metadata("url", url.clone())
                    .with_metadata("sha", file.sha.clone())
            })
            .collect())
    }
}

/// The clients for JSON listings and for raw blobs.
fn clients(config: &HttpConfig, token: Option<&SecretString>) -> Result<(HttpClient, HttpClient)> {
    let build = |accept: &str| -> Result<HttpClient> {
        let mut client = HttpClient::new(PROVIDER, config.clone())?
            .with_header("accept", accept)?
            .with_header("x-github-api-version", "2022-11-28")?;
        if let Some(token) = token {
            client = client.with_secret("authorization", "Bearer ", token)?;
        }
        Ok(client)
    };
    Ok((build("application/vnd.github+json")?, build("application/vnd.github.raw+json")?))
}

#[async_trait]
impl BaseLoader for GithubRepoLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        langchain_core::document_loaders::collect(self.lazy_load()).await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        let files = stream::once(self.files())
            .map_ok(|files| stream::iter(files.into_iter().map(Ok)))
            .try_flatten();
        let loaded = files
            .map(move |file| async move {
                match file {
                    Ok(file) => self.load_file(file).await,
                    Err(error) => Err(error),
                }
            })
            .buffered(concurrency(self.concurrency));
        finish(flatten_documents(loaded), self.max_documents)
    }
}
