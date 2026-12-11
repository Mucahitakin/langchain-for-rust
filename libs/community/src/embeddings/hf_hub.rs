//! The Hugging Face Hub cache of `huggingface_hub` (`hf_hub_download`,
//! `snapshot_download`): `models--{org}--{name}/` with `blobs/{etag}`,
//! `snapshots/{commit}/{file}` pointers (relative symlinks, or the file
//! itself where symlinks are not supported), `refs/{revision}`,
//! `.no_exist/{commit}/{file}` and `trees/{commit}.json`.
//!
//! Files are fetched over plain HTTP (the `hf_xet` transfer of Python gives
//! the same bytes). `hf_hub_download` draws `http_get`'s byte bar and
//! `snapshot_download` its "Downloading bytes" / "Reconstructing" bars
//! (fed by every file, as `_AggregatedTqdm`) and "Fetching N files", under
//! huggingface_hub's conditions (`HF_HUB_DISABLE_PROGRESS_BARS`; the byte
//! bars also need a terminal unless `TQDM_POSITION=-1`). Python closes the
//! aggregated bars when the garbage collector frees them; here at the end
//! of the snapshot.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use langchain_core::{Error, Result};
use serde_json::{Value, json};

use std::sync::Mutex;

use super::tqdm::{BarFormat, Tqdm};

/// The progress bars of one download.
#[derive(Clone, Copy)]
pub(crate) enum Bars<'a> {
    /// `http_get`'s own byte bar.
    #[cfg_attr(not(feature = "sentence-transformers"), allow(dead_code))]
    File,
    /// `snapshot_download`'s `_AggregatedTqdm`.
    Aggregate(&'a Mutex<Aggregate>),
}

/// `snapshot_download`'s transfer and reconstruction bars.
pub(crate) struct Aggregate {
    transfer: Tqdm,
    reconstruct: Tqdm,
}

/// `constants._is_true`.
fn env_true(name: &str) -> bool {
    std::env::var(name)
        .is_ok_and(|v| matches!(v.to_uppercase().as_str(), "1" | "ON" | "YES" | "TRUE"))
}

/// `constants.HF_HUB_OFFLINE` (or the older `TRANSFORMERS_OFFLINE`).
pub(crate) fn hub_offline() -> bool {
    env_true("HF_HUB_OFFLINE") || env_true("TRANSFORMERS_OFFLINE")
}

/// `REGEX_COMMIT_HASH`: 40 lowercase hex digits.
fn is_commit_hash(revision: &str) -> bool {
    revision.len() == 40
        && revision.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// `_is_safe_path_component`.
fn is_safe_component(value: &str) -> bool {
    !value.is_empty()
        && value != "."
        && value != ".."
        && !value.contains('/')
        && !value.contains('\\')
        && !value.contains('\0')
}

/// `_normalize_etag`: `W/` and the quotes stripped (`lstrip("W/")` strips
/// any leading `W` and `/` characters).
fn normalize_etag(etag: &str) -> String {
    etag.trim_start_matches(['W', '/']).trim_matches('"').to_owned()
}

/// `repo_folder_name`: `models--{repo with "/" as "--"}`.
pub(crate) fn repo_folder_name(repo: &str) -> String {
    format!("models--{}", repo.replace('/', "--"))
}

/// The Hub origins redirects may stay on (`_HUB_ORIGINS`).
const HUB_HOSTS: &[&str] = &["huggingface.co", "hf.co"];

fn origin(url: &url::Url) -> (String, String, Option<u16>) {
    (
        url.scheme().to_owned(),
        url.host_str().unwrap_or_default().to_owned(),
        url.port_or_known_default(),
    )
}

/// `_is_same_or_hub_host`.
fn same_or_hub_host(url: &url::Url, target: &url::Url) -> bool {
    origin(url) == origin(target)
        || (target.scheme() == "https"
            && target.host_str().is_some_and(|h| HUB_HOSTS.contains(&h))
            && target.port_or_known_default() == Some(443))
}

/// One file of a repository tree (`RepoFile`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RepoFile {
    /// The path in the repository.
    pub(crate) path: String,
    /// The size in bytes.
    pub(crate) size: u64,
    /// The git blob id (`oid`).
    pub(crate) blob_id: String,
    lfs_sha256: Option<String>,
    lfs_size: Option<u64>,
    xet_hash: Option<String>,
}

impl RepoFile {
    fn to_tree_json(&self) -> Value {
        let mut info = json!({"size": self.size, "blob_id": self.blob_id});
        if let (Some(sha), Some(map)) = (&self.lfs_sha256, info.as_object_mut()) {
            map.insert("lfs_sha256".into(), json!(sha));
            map.insert("lfs_size".into(), json!(self.lfs_size));
        }
        if let (Some(xet), Some(map)) = (&self.xet_hash, info.as_object_mut()) {
            map.insert("xet_hash".into(), json!(xet));
        }
        info
    }

    fn from_tree_json(path: &str, info: &Value) -> Option<Self> {
        Some(Self {
            path: path.to_owned(),
            size: info.get("size")?.as_u64()?,
            blob_id: info.get("blob_id")?.as_str()?.to_owned(),
            lfs_sha256: info.get("lfs_sha256").and_then(Value::as_str).map(str::to_owned),
            lfs_size: info.get("lfs_size").and_then(Value::as_u64),
            xet_hash: info.get("xet_hash").and_then(Value::as_str).map(str::to_owned),
        })
    }
}

/// The failure of a HEAD call, as `_get_metadata_or_catch_error` sorts them.
enum HeadError {
    /// `RemoteEntryNotFoundError`: the repository has no such file.
    EntryNotFound,
    /// Raised as is (`RepositoryNotFoundError`, `GatedRepoError`, 401, a
    /// revision that does not exist).
    Fatal(Error),
    /// Connection errors, other HTTP errors and missing metadata: the cache
    /// is looked up instead.
    Soft { message: String, metadata: bool },
}

struct FileMetadata {
    url: String,
    etag: String,
    commit: String,
    size: Option<u64>,
    drop_auth: bool,
}

/// Downloads files of a model repository into the Hugging Face cache.
#[derive(Debug, Clone)]
pub(crate) struct HubDownloader {
    /// Redirects are followed by hand (`_httpx2_follow_hub_redirects_with_backoff`).
    head_client: reqwest::Client,
    client: reqwest::Client,
    endpoint: String,
    token: Option<String>,
    cache_dir: PathBuf,
    /// The revision (`revision`, `main` by default).
    pub(crate) revision: String,
    /// `local_files_only` (also set by `HF_HUB_OFFLINE`).
    pub(crate) local_files_only: bool,
}

impl HubDownloader {
    /// A downloader into `cache_dir`, with the token of `HF_TOKEN`.
    pub(crate) fn new(cache_dir: PathBuf, endpoint: String) -> Result<Self> {
        let agent = concat!("langchain-rust/", env!("CARGO_PKG_VERSION"));
        let head_client = reqwest::Client::builder()
            .user_agent(agent)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| Error::Config(format!("HTTP client: {e}")))?;
        let client = reqwest::Client::builder()
            .user_agent(agent)
            .build()
            .map_err(|e| Error::Config(format!("HTTP client: {e}")))?;
        let token = std::env::var("HF_TOKEN").ok().filter(|t| !t.trim().is_empty());
        Ok(Self {
            head_client,
            client,
            endpoint,
            token,
            cache_dir,
            revision: "main".into(),
            local_files_only: hub_offline(),
        })
    }

    /// The cache directory.
    pub(crate) fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// `storage_folder` of `repo`.
    pub(crate) fn storage(&self, repo: &str) -> PathBuf {
        self.cache_dir.join(repo_folder_name(repo))
    }

    fn auth(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.token {
            Some(token) => request.bearer_auth(token.trim()),
            None => request,
        }
    }

    /// `hf_hub_download` of `filename` at the downloader's revision. `None`
    /// when the repository has no such file.
    #[cfg_attr(not(feature = "sentence-transformers"), allow(dead_code))]
    pub(crate) async fn file(&self, repo: &str, filename: &str) -> Result<Option<PathBuf>> {
        let revision = self.revision.clone();
        self.download(repo, filename, &revision, false, Bars::File).await
    }

    /// As [`file`](Self::file), an error when the repository has no such file.
    #[cfg(test)]
    pub(crate) async fn required(&self, repo: &str, filename: &str) -> Result<PathBuf> {
        self.file(repo, filename).await?.ok_or_else(|| {
            Error::Config(format!("{filename} was not found in the repository {repo}"))
        })
    }

    /// `get_hf_file_metadata`: a HEAD of `/resolve/`, following redirects
    /// that stay on the Hub and do not already describe a linked file.
    async fn metadata(
        &self,
        repo: &str,
        filename: &str,
        revision: &str,
    ) -> std::result::Result<FileMetadata, HeadError> {
        let start = format!("{}/{repo}/resolve/{revision}/{filename}", self.endpoint);
        let soft = |message: String| HeadError::Soft { message, metadata: false };
        let mut url = url::Url::parse(&start)
            .map_err(|e| HeadError::Fatal(Error::Config(format!("{start}: {e}"))))?;
        let mut response = None;
        for _ in 0..10 {
            let request = self
                .auth(self.head_client.head(url.clone()))
                .header("Accept-Encoding", "identity")
                .header("Accept", "application/vnd.xet-fileinfo+json")
                .timeout(std::time::Duration::from_secs(10));
            let reply = request.send().await.map_err(|e| soft(e.to_string()))?;
            let status = reply.status();
            if !(status.is_success() || status.is_redirection()) {
                let code = reply
                    .headers()
                    .get("X-Error-Code")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or_default()
                    .to_owned();
                let commit = reply
                    .headers()
                    .get("X-Repo-Commit")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned);
                return Err(match (status.as_u16(), code.as_str()) {
                    (_, "RepoNotFound") | (401, _) => HeadError::Fatal(Error::Config(format!(
                        "Repository Not Found for url: {url}. Please make sure you specified the correct `repo_id` and `repo_type`. If you are trying to access a private or gated repo, make sure you are authenticated."
                    ))),
                    (_, "GatedRepo") => HeadError::Fatal(Error::Config(format!(
                        "Cannot access gated repo for url {url}."
                    ))),
                    (_, "RevisionNotFound") => HeadError::Fatal(Error::Config(format!(
                        "Revision Not Found for url: {url}."
                    ))),
                    (404, _) => {
                        if let Some(commit) = commit.filter(|c| is_safe_component(c)) {
                            self.mark_missing(repo, revision, &commit, filename);
                        }
                        HeadError::EntryNotFound
                    }
                    _ => soft(format!("{status} for url: {url}")),
                });
            }
            let location =
                reply.headers().get("Location").and_then(|v| v.to_str().ok()).map(str::to_owned);
            let linked = reply.headers().contains_key("X-Linked-Etag");
            if status.is_redirection()
                && !linked
                && let Some(next) = location.as_deref().and_then(|l| url.join(l).ok())
                && same_or_hub_host(&url, &next)
            {
                url = next;
                continue;
            }
            response = Some(reply);
            break;
        }
        let Some(reply) = response else {
            return Err(soft(format!("too many redirects for url: {start}")));
        };
        let headers = reply.headers();
        let get = |name: &str| headers.get(name).and_then(|v| v.to_str().ok()).map(str::to_owned);
        let missing = |message: String| HeadError::Soft { message, metadata: true };
        let Some(commit) = get("X-Repo-Commit") else {
            return Err(missing(format!(
                "Response from {start} is missing the 'X-Repo-Commit' header, so it does not seem to be served by a Hugging Face Hub endpoint. If HF_ENDPOINT is set, check that it points to a Hub-compatible endpoint. Otherwise, check your firewall and proxy settings and make sure your SSL certificates are updated."
            )));
        };
        if !is_commit_hash(&commit) && !is_safe_component(&commit) {
            return Err(HeadError::Fatal(Error::Config(format!(
                "Invalid commit hash returned by the server: '{commit}'."
            ))));
        }
        let Some(etag) = get("X-Linked-Etag").or_else(|| get("ETag")).map(|e| normalize_etag(&e))
        else {
            return Err(missing(
                "Distant resource does not have an ETag, we won't be able to reliably ensure reproducibility.".into(),
            ));
        };
        if !is_safe_component(&etag) {
            return Err(missing(format!("Invalid ETag returned by the server: '{etag}'.")));
        }
        let size = get("X-Linked-Size")
            .or_else(|| if reply.status().is_redirection() { None } else { get("Content-Length") })
            .and_then(|s| s.parse().ok());
        let location = get("Location")
            .and_then(|l| reply.url().join(&l).ok())
            .unwrap_or_else(|| reply.url().clone());
        let start_url =
            url::Url::parse(&start).map_err(|e| HeadError::Fatal(Error::Config(e.to_string())))?;
        let drop_auth = !same_or_hub_host(&start_url, &location);
        Ok(FileMetadata { url: location.to_string(), etag, commit, size, drop_auth })
    }

    /// Records `.no_exist/{commit}/{file}` and the ref of `revision`.
    fn mark_missing(&self, repo: &str, revision: &str, commit: &str, filename: &str) {
        let storage = self.storage(repo);
        let mut path = storage.join(".no_exist").join(commit);
        for part in filename.split('/') {
            path.push(part);
        }
        if !path.exists() {
            let made = path
                .parent()
                .map_or(Ok(()), std::fs::create_dir_all)
                .and_then(|()| std::fs::write(&path, b""));
            if let Err(e) = made {
                tracing::error!(
                    "Could not cache non-existence of file. Will ignore error and continue. Error: {e}"
                );
            }
        }
        if let Err(e) = cache_ref(&storage, revision, commit) {
            tracing::warn!("{e}");
        }
    }

    /// `_hf_hub_download_to_cache_dir`, with `http_get`'s own bar or the
    /// aggregated bars of `snapshot_download`.
    pub(crate) async fn download(
        &self,
        repo: &str,
        filename: &str,
        revision: &str,
        force: bool,
        bars: Bars<'_>,
    ) -> Result<Option<PathBuf>> {
        if filename.split('/').any(|p| p == ".." || p.is_empty()) || filename.starts_with('/') {
            return Err(Error::Config(format!("Invalid filename: '{filename}'")));
        }
        let storage = self.storage(repo);
        if is_commit_hash(revision) {
            let pointer = pointer_path(&storage, revision, filename);
            if !force && pointer.exists() {
                return Ok(Some(pointer));
            }
        }
        let metadata = if self.local_files_only {
            Err(HeadError::Soft {
                message: format!(
                    "Cannot access file since 'local_files_only=True' as been set. (repo_id: {repo}, repo_type: model, revision: {revision}, filename: {filename})"
                ),
                metadata: false,
            })
        } else {
            self.metadata(repo, filename, revision).await
        };
        let metadata = match metadata {
            Ok(m) => m,
            Err(HeadError::EntryNotFound) => return Ok(None),
            Err(HeadError::Fatal(e)) => return Err(e),
            Err(HeadError::Soft { message, metadata }) => {
                if !force {
                    let commit = if is_commit_hash(revision) {
                        Some(revision.to_owned())
                    } else {
                        std::fs::read_to_string(storage.join("refs").join(revision)).ok()
                    };
                    if let Some(commit) = commit {
                        let pointer = pointer_path(&storage, &commit, filename);
                        if pointer.exists() {
                            return Ok(Some(pointer));
                        }
                    }
                }
                return Err(Error::Config(if force {
                    if self.local_files_only {
                        "Cannot pass 'force_download=True' and 'local_files_only=True' at the same time.".into()
                    } else {
                        format!("Force download failed due to the above error: {message}")
                    }
                } else if self.local_files_only {
                    "Cannot find the requested files in the disk cache and outgoing traffic has been disabled. To enable hf.co look-ups and downloads online, set 'local_files_only' to False.".into()
                } else if metadata {
                    format!("{message} We also cannot find the requested files in the local cache.")
                } else {
                    format!(
                        "An error happened while trying to locate the file on the Hub and we cannot find the requested files in the local cache. Please check your connection and try again or make sure your Internet connection is on. ({message})"
                    )
                }));
            }
        };
        let blob = storage.join("blobs").join(&metadata.etag);
        let pointer = pointer_path(&storage, &metadata.commit, filename);
        if !force && pointer.exists() {
            let _ = cache_ref(&storage, revision, &metadata.commit);
            return Ok(Some(pointer));
        }
        let io = |p: &Path| {
            let p = p.to_path_buf();
            move |e: std::io::Error| Error::Config(format!("{}: {e}", p.display()))
        };
        if let Some(parent) = blob.parent() {
            std::fs::create_dir_all(parent).map_err(io(parent))?;
        }
        if let Some(parent) = pointer.parent() {
            std::fs::create_dir_all(parent).map_err(io(parent))?;
        }
        create_cachedir_tag(&self.cache_dir);
        cache_ref(&storage, revision, &metadata.commit)?;
        if !force && blob.exists() {
            if !pointer.exists() {
                create_symlink(&blob, &pointer, false)?;
            }
            return Ok(Some(pointer));
        }
        self.fetch_blob(&metadata, &blob, filename, bars).await?;
        if !pointer.exists() || (force && !pointer.is_symlink()) {
            create_symlink(&blob, &pointer, true)?;
        }
        Ok(Some(pointer))
    }

    /// `_download_to_tmp_and_move` over HTTP, with the size check of `http_get`.
    async fn fetch_blob(
        &self,
        metadata: &FileMetadata,
        blob: &Path,
        filename: &str,
        bars: Bars<'_>,
    ) -> Result<()> {
        let mut request = self.client.get(&metadata.url);
        if !metadata.drop_auth {
            request = self.auth(request);
        }
        let transport = |e: reqwest::Error| Error::Transport {
            message: format!("downloading {filename}: {e}"),
            retryable: true,
        };
        let response = request.send().await.map_err(transport)?;
        let status = response.status();
        if !status.is_success() {
            return Err(Error::Config(format!(
                "downloading {} failed with HTTP {status}",
                metadata.url
            )));
        }
        // `http_get`'s bar: the file name (its last 40 characters after
        // `(…)` when longer), the size of the reply or the expected one.
        let total = response.content_length().or(metadata.size);
        let mut body = Vec::new();
        let mut response = response;
        let mut own = match bars {
            Bars::File => {
                let shown = if filename.chars().count() > 40 {
                    let skip = filename.chars().count() - 40;
                    format!("(\u{2026}){}", filename.chars().skip(skip).collect::<String>())
                } else {
                    filename.to_owned()
                };
                Some(Tqdm::hub_bytes(&shown, total))
            }
            Bars::Aggregate(shared) => {
                // `_AggregatedTqdm(total=...)`: both totals grow, the
                // reconstruction bar is redrawn.
                if let Some(total) = total
                    && let Ok(mut bars) = shared.lock()
                {
                    let t = bars.reconstruct.total().unwrap_or(0) + total;
                    bars.reconstruct.set_total(t);
                    let t = bars.transfer.total().unwrap_or(0) + total;
                    bars.transfer.set_total(t);
                    bars.reconstruct.refresh();
                }
                None
            }
        };
        while let Some(chunk) = response.chunk().await.map_err(transport)? {
            let len = chunk.len() as u64;
            if let Some(bar) = &mut own {
                bar.update(len);
            }
            if let Bars::Aggregate(shared) = bars
                && let Ok(mut bars) = shared.lock()
            {
                bars.reconstruct.update(len);
                // `_update_transfer_bar`: the hidden total grows past the
                // bytes received.
                let after = bars.transfer.n() + len;
                let current = bars.transfer.total().unwrap_or(0);
                if after > 0 && current < after {
                    bars.transfer.set_total(current.max(after + after / 4 + 1));
                }
                bars.transfer.update(len);
            }
            body.extend_from_slice(&chunk);
        }
        drop(own);
        if let Some(expected) = metadata.size
            && expected != body.len() as u64
        {
            return Err(Error::Config(format!(
                "Consistency check failed: file should be of size {expected} but has size {} ({filename}).\nThis is usually due to network issues while downloading the file. Please retry with `force_download=True`.",
                body.len()
            )));
        }
        let incomplete = PathBuf::from(format!("{}.incomplete", blob.display()));
        let io = |e: std::io::Error| Error::Config(format!("{}: {e}", blob.display()));
        let tmp = PathBuf::from(format!("{}.{}.tmp", incomplete.display(), unique()));
        tokio::fs::write(&tmp, &body).await.map_err(io)?;
        tokio::fs::rename(&tmp, blob).await.map_err(io)
    }

    /// `HfApi.repo_info(revision=...)` / `model_info`: the commit `sha` of
    /// `revision` (`None`: the default branch).
    pub(crate) async fn repo_sha(&self, repo: &str, revision: Option<&str>) -> Result<String> {
        let url = match revision {
            Some(rev) => {
                format!("{}/api/models/{repo}/revision/{}", self.endpoint, urlencoding(rev))
            }
            None => format!("{}/api/models/{repo}", self.endpoint),
        };
        let value = self.api_json(&url).await?.0;
        let sha = value.get("sha").and_then(Value::as_str).ok_or_else(|| {
            Error::Parse("Repo info returned from server must have a revision sha.".into())
        })?;
        Ok(sha.to_owned())
    }

    async fn api_json(&self, url: &str) -> Result<(Value, Option<String>)> {
        let response = self
            .auth(self.client.get(url))
            .timeout(std::time::Duration::from_secs(10))
            .send()
            .await
            .map_err(|e| Error::Transport { message: format!("{url}: {e}"), retryable: true })?;
        let status = response.status();
        let next = response.headers().get("Link").and_then(|v| v.to_str().ok()).and_then(next_link);
        if !status.is_success() {
            let code = response
                .headers()
                .get("X-Error-Code")
                .and_then(|v| v.to_str().ok())
                .map(|c| format!("{c}: "))
                .unwrap_or_default();
            return Err(Error::Provider {
                provider: "huggingface_hub".into(),
                status: Some(status.as_u16()),
                message: format!(
                    "{code}{status} for url: {url}: {}",
                    response.text().await.unwrap_or_default()
                ),
                retryable: false,
                retry_after: None,
            });
        }
        let body = response
            .bytes()
            .await
            .map_err(|e| Error::Transport { message: format!("{url}: {e}"), retryable: true })?;
        let value =
            serde_json::from_slice(&body).map_err(|e| Error::Parse(format!("{url}: {e}")))?;
        Ok((value, next))
    }

    /// `HfApi.list_repo_tree(recursive=True)`: the files of `commit`.
    pub(crate) async fn list_tree(&self, repo: &str, commit: &str) -> Result<Vec<RepoFile>> {
        let mut url = Some(format!(
            "{}/api/models/{repo}/tree/{commit}?recursive=True&expand=False",
            self.endpoint
        ));
        let mut files = Vec::new();
        while let Some(page) = url.take() {
            let (value, next) = self.api_json(&page).await?;
            for item in value.as_array().map(Vec::as_slice).unwrap_or_default() {
                if item.get("type").and_then(Value::as_str) != Some("file") {
                    continue;
                }
                let Some(path) = item.get("path").and_then(Value::as_str) else { continue };
                let lfs = item.get("lfs");
                files.push(RepoFile {
                    path: path.to_owned(),
                    size: item.get("size").and_then(Value::as_u64).unwrap_or_default(),
                    blob_id: item.get("oid").and_then(Value::as_str).unwrap_or_default().to_owned(),
                    lfs_sha256: lfs
                        .and_then(|l| l.get("oid"))
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    lfs_size: lfs.and_then(|l| l.get("size")).and_then(Value::as_u64),
                    xet_hash: item.get("xetHash").and_then(Value::as_str).map(str::to_owned),
                });
            }
            url = next;
        }
        Ok(files)
    }

    /// `snapshot_download(allow_patterns=...)` into the cache: the snapshot
    /// folder `snapshots/{commit}`.
    pub(crate) async fn snapshot(
        &self,
        repo: &str,
        allow_patterns: &[String],
        force: bool,
    ) -> Result<PathBuf> {
        let storage = self.storage(repo);
        let revision = self.revision.clone();
        let mut commit = is_commit_hash(&revision).then(|| revision.clone());
        let mut tree: Option<Vec<RepoFile>> = None;
        let mut api_error: Option<Error> = None;
        if !self.local_files_only {
            let listed = async {
                let sha = match &commit {
                    Some(c) => c.clone(),
                    None => self.repo_sha(repo, Some(&revision)).await?,
                };
                let files = match read_tree_cache(&storage, &sha) {
                    Some(files) => files,
                    None => {
                        let files = self.list_tree(repo, &sha).await?;
                        write_tree_cache(&storage, &sha, &files);
                        files
                    }
                };
                Ok::<_, Error>((sha, files))
            }
            .await;
            match listed {
                Ok((sha, files)) => {
                    commit = Some(sha);
                    tree = Some(files);
                }
                Err(e @ Error::Provider { .. }) if e.to_string().contains("RevisionNotFound: ") => {
                    return Err(e);
                }
                Err(e) => api_error = Some(e),
            }
        }
        let Some(tree) = tree.filter(|_| !self.local_files_only) else {
            if force {
                return Err(Error::Config(if self.local_files_only {
                    "Cannot pass 'force_download=True' and 'local_files_only=True' at the same time.".into()
                } else {
                    "Force download failed due to the above error.".into()
                }));
            }
            if commit.is_none() {
                commit = std::fs::read_to_string(storage.join("refs").join(&revision)).ok();
            }
            if let Some(commit) = &commit {
                let folder = storage.join("snapshots").join(commit);
                if folder.exists() {
                    raise_if_incomplete(
                        &storage,
                        commit,
                        &folder,
                        allow_patterns,
                        repo,
                        &revision,
                        api_error.as_ref(),
                    )?;
                    return Ok(folder);
                }
            }
            if matches!(api_error, Some(Error::Provider { status: Some(401 | 403 | 404), .. }))
                && let Some(e) = api_error
            {
                return Err(e);
            }
            return Err(Error::Config(if self.local_files_only {
                "Cannot find an appropriate cached snapshot folder for the specified revision on the local disk and outgoing traffic has been disabled. To enable repo look-ups and downloads online, pass 'local_files_only=False' as input.".into()
            } else {
                format!(
                    "Got: {}\nAn error happened while trying to locate the files on the Hub, and we cannot find the appropriate snapshot folder for the specified revision on the local disk. Please check your internet connection and try again.",
                    api_error.map(|e| e.to_string()).unwrap_or_default()
                )
            }));
        };
        let commit = commit.unwrap_or_default();
        let wanted: Vec<&RepoFile> =
            tree.iter().filter(|f| allowed(&f.path, allow_patterns)).collect();
        if !tree.is_empty() && wanted.is_empty() {
            tracing::warn!("No files matched allow_patterns={allow_patterns:?}.");
        }
        if let Err(e) = cache_ref(&storage, &revision, &commit) {
            tracing::warn!(
                "Ignored error while writing commit hash to {}: {e}.",
                storage.join("refs").join(&revision).display()
            );
        }
        // The aggregated byte bars, then `hf_thread_map`'s count bar.
        let shared = Mutex::new(Aggregate {
            transfer: Tqdm::hub_aggregate("Downloading bytes", BarFormat::XetTransfer),
            reconstruct: Tqdm::hub_aggregate(
                "Reconstructing (incomplete total...)",
                BarFormat::XetBytes,
            ),
        });
        let mut bar =
            Tqdm::hub_items(&format!("Fetching {} files", wanted.len()), wanted.len() as u64);
        for file in wanted {
            self.download(repo, &file.path, &commit, force, Bars::Aggregate(&shared)).await?;
            bar.update(1);
        }
        bar.close();
        if let Ok(mut bars) = shared.lock() {
            // `_finish_transfer_bar`, then the final descriptions.
            let n = bars.transfer.n();
            if n > 0 && bars.transfer.total() != Some(n) {
                bars.transfer.set_total(n);
                bars.transfer.refresh();
            }
            bars.transfer.set_description_str("Download complete");
            bars.reconstruct.set_description("Reconstruction complete");
            // Python closes them when they are garbage-collected.
            bars.transfer.close();
            bars.reconstruct.close();
        }
        Ok(storage.join("snapshots").join(commit))
    }
}

/// The `rel="next"` URL of a `Link` header.
fn next_link(link: &str) -> Option<String> {
    link.split(',').find_map(|part| {
        let (url, params) = part.split_once(';')?;
        params
            .contains("rel=\"next\"")
            .then(|| url.trim().trim_start_matches('<').trim_end_matches('>').to_owned())
    })
}

fn urlencoding(value: &str) -> String {
    url::form_urlencoded::byte_serialize(value.as_bytes()).collect()
}

/// `filter_repo_objects` with `allow_patterns` (`fnmatch`; a pattern ending
/// in `/` matches everything below it).
fn allowed(path: &str, patterns: &[String]) -> bool {
    patterns.iter().any(|p| {
        let p = if p.ends_with('/') { format!("{p}*") } else { p.clone() };
        // `fnmatch.fnmatch` applies `os.path.normcase`: case-insensitive
        // (and `/` as `\\`) on Windows.
        if cfg!(windows) {
            let norm = |s: &str| s.to_lowercase().replace('/', "\\");
            fnmatch(norm(path).as_bytes(), norm(&p).as_bytes())
        } else {
            fnmatch(path.as_bytes(), p.as_bytes())
        }
    })
}

/// `fnmatch.fnmatchcase` with `*`, `?` and `[...]` (`*` also matches `/`).
fn fnmatch(name: &[u8], pattern: &[u8]) -> bool {
    match (pattern.first(), name.first()) {
        (None, _) => name.is_empty(),
        (Some(b'*'), _) => {
            let rest = pattern.get(1..).unwrap_or_default();
            (0..=name.len()).any(|i| fnmatch(name.get(i..).unwrap_or_default(), rest))
        }
        (Some(_), None) => false,
        (Some(b'?'), Some(_)) => {
            fnmatch(name.get(1..).unwrap_or_default(), pattern.get(1..).unwrap_or_default())
        }
        (Some(b'['), Some(&c)) => {
            let Some(end) = pattern.iter().skip(2).position(|&b| b == b']').map(|i| i + 2) else {
                return c == b'['
                    && fnmatch(
                        name.get(1..).unwrap_or_default(),
                        pattern.get(1..).unwrap_or_default(),
                    );
            };
            let class = pattern.get(1..end).unwrap_or_default();
            let (negate, class) = match class.first() {
                Some(b'!') => (true, class.get(1..).unwrap_or_default()),
                _ => (false, class),
            };
            let mut hit = false;
            let mut i = 0;
            while let Some(&a) = class.get(i) {
                if class.get(i + 1) == Some(&b'-')
                    && let Some(&b) = class.get(i + 2)
                {
                    hit |= (a..=b).contains(&c);
                    i += 3;
                } else {
                    hit |= a == c;
                    i += 1;
                }
            }
            hit != negate
                && fnmatch(
                    name.get(1..).unwrap_or_default(),
                    pattern.get(end + 1..).unwrap_or_default(),
                )
        }
        (Some(&p), Some(&c)) => {
            p == c
                && fnmatch(name.get(1..).unwrap_or_default(), pattern.get(1..).unwrap_or_default())
        }
    }
}

/// `_get_pointer_path`.
fn pointer_path(storage: &Path, commit: &str, filename: &str) -> PathBuf {
    let mut path = storage.join("snapshots").join(commit);
    for part in filename.split('/') {
        path.push(part);
    }
    path
}

/// `_cache_commit_hash_for_specific_revision`.
fn cache_ref(storage: &Path, revision: &str, commit: &str) -> Result<()> {
    if revision == commit {
        return Ok(());
    }
    let mut path = storage.join("refs");
    for part in revision.split('/') {
        path.push(part);
    }
    let io = |e: std::io::Error| Error::Config(format!("{}: {e}", path.display()));
    if std::fs::read_to_string(&path).is_ok_and(|c| c == commit) {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(io)?;
    }
    let tmp = PathBuf::from(format!("{}.{}.tmp", path.display(), &unique()[..8]));
    std::fs::write(&tmp, commit).map_err(io)?;
    std::fs::rename(&tmp, &path).map_err(io)
}

/// `_create_cachedir_tag`: a `CACHEDIR.TAG` in the cache root.
fn create_cachedir_tag(cache_dir: &Path) {
    let tag = cache_dir.join("CACHEDIR.TAG");
    if !tag.exists() {
        let _ = std::fs::write(
            tag,
            "Signature: 8a477f597d28d172789f06886806bc55\n# This file is a cache directory tag created by huggingface_hub.\n# For information about cache directory tags, see:\n#\thttps://bford.info/cachedir/\n",
        );
    }
}

/// A unique hex suffix (`uuid.uuid4().hex`).
fn unique() -> String {
    format!("{:016x}{:016x}", fastrand::u64(..), fastrand::u64(..))
}

#[cfg(unix)]
fn symlink(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::os::unix::fs::symlink(src, dst)
}

#[cfg(windows)]
fn symlink(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::os::windows::fs::symlink_file(src, dst)
}

#[cfg(not(any(unix, windows)))]
fn symlink(_src: &Path, _dst: &Path) -> std::io::Result<()> {
    Err(std::io::Error::other("symlinks are not supported"))
}

/// `are_symlinks_supported(dir)`: a relative symlink made in a temporary
/// folder of `dir` (`HF_HUB_DISABLE_SYMLINKS` turns them off).
fn symlinks_supported(dir: &Path) -> bool {
    if env_true("HF_HUB_DISABLE_SYMLINKS") {
        return false;
    }
    let tmp = dir.join(format!("tmp{}", &unique()[..8]));
    if std::fs::create_dir_all(&tmp).is_err() {
        return false;
    }
    let src = tmp.join("dummy_file_src");
    let ok = std::fs::write(&src, b"").is_ok()
        && symlink(Path::new("dummy_file_src"), &tmp.join("dummy_file_dst")).is_ok();
    let _ = std::fs::remove_dir_all(&tmp);
    if !ok && !env_true("HF_HUB_DISABLE_SYMLINKS_WARNING") {
        tracing::warn!(
            "`huggingface_hub` cache-system uses symlinks by default to efficiently store duplicated files but your machine does not support them in {}. Caching files will still work but in a degraded version that might require more space on your disk.",
            dir.display()
        );
    }
    ok
}

/// `_create_symlink`: a relative symlink `dst` -> `src`; where symlinks are
/// not supported, a new blob is moved to `dst` and an old one copied.
fn create_symlink(src: &Path, dst: &Path, new_blob: bool) -> Result<()> {
    let io = |e: std::io::Error| Error::Config(format!("{}: {e}", dst.display()));
    let folder = dst.parent().unwrap_or(Path::new("."));
    // Both live in the same repository folder: `snapshots/{commit}/...` and
    // `blobs/{etag}`.
    let relative = relative_path(src, folder);
    let common = common_path(src, dst);
    if symlinks_supported(&common) {
        let _ = std::fs::remove_file(dst);
        match symlink(&relative, dst) {
            Ok(()) => return Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                if dst.is_symlink()
                    && std::fs::canonicalize(dst).ok() == std::fs::canonicalize(src).ok()
                {
                    return Ok(());
                }
                return Err(io(e));
            }
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {}
            Err(e) => return Err(io(e)),
        }
    }
    let tmp = PathBuf::from(format!("{}.{}.tmp", dst.display(), unique()));
    let result = (|| {
        if new_blob {
            if std::fs::rename(src, &tmp).is_err() {
                std::fs::copy(src, &tmp)?;
                std::fs::remove_file(src)?;
            }
        } else {
            std::fs::copy(src, &tmp)?;
        }
        if let Err(e) = std::fs::rename(&tmp, dst) {
            if new_blob {
                let _ = std::fs::rename(&tmp, src);
            }
            return Err(e);
        }
        Ok(())
    })();
    let _ = std::fs::remove_file(&tmp);
    result.map_err(io)
}

fn common_path(a: &Path, b: &Path) -> PathBuf {
    a.components().zip(b.components()).take_while(|(x, y)| x == y).map(|(x, _)| x).collect()
}

/// `os.path.relpath(path, start)` for two paths of one root.
fn relative_path(path: &Path, start: &Path) -> PathBuf {
    let common = common_path(path, start);
    let up = start.components().count().saturating_sub(common.components().count());
    let mut out = PathBuf::new();
    for _ in 0..up {
        out.push("..");
    }
    for part in path.components().skip(common.components().count()) {
        out.push(part);
    }
    out
}

/// `read_tree_cache`: `trees/{commit}.json` of format version 1.
fn read_tree_cache(storage: &Path, commit: &str) -> Option<Vec<RepoFile>> {
    let text =
        std::fs::read_to_string(storage.join("trees").join(format!("{commit}.json"))).ok()?;
    let data: Value = serde_json::from_str(&text).ok()?;
    if data.get("format_version").and_then(Value::as_i64) != Some(1) {
        return None;
    }
    data.get("files")?
        .as_object()?
        .iter()
        .map(|(path, info)| RepoFile::from_tree_json(path, info))
        .collect()
}

/// `write_tree_cache`: the listing sorted by path, `json.dump(indent=1)`.
fn write_tree_cache(storage: &Path, commit: &str, files: &[RepoFile]) {
    let sorted: BTreeMap<&str, Value> =
        files.iter().map(|f| (f.path.as_str(), f.to_tree_json())).collect();
    let mut files_json = serde_json::Map::new();
    for (path, info) in sorted {
        files_json.insert(path.to_owned(), info);
    }
    let data = json!({"format_version": 1, "files": files_json});
    let mut out = Vec::new();
    let formatter = serde_json::ser::PrettyFormatter::with_indent(b" ");
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, formatter);
    if serde::Serialize::serialize(&data, &mut serializer).is_err() {
        return;
    }
    let dir = storage.join("trees");
    let path = dir.join(format!("{commit}.json"));
    let tmp = dir.join(format!("tmp{}.tmp", &unique()[..8]));
    let written = std::fs::create_dir_all(&dir)
        .and_then(|()| std::fs::write(&tmp, ascii_json(&out)))
        .and_then(|()| std::fs::rename(&tmp, &path));
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        tracing::warn!("Ignored error while writing tree cache file {}: {e}", path.display());
    }
}

/// `json.dump`'s `ensure_ascii`: non-ASCII characters as `\uXXXX`.
pub(crate) fn ascii_json(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut units = [0u16; 2];
            for unit in c.encode_utf16(&mut units) {
                out.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    out
}

/// `_raise_if_incomplete_snapshot`: with a cached tree listing, every
/// allowed file must be in the snapshot folder.
fn raise_if_incomplete(
    storage: &Path,
    commit: &str,
    folder: &Path,
    allow_patterns: &[String],
    repo: &str,
    revision: &str,
    api_error: Option<&Error>,
) -> Result<()> {
    let Some(tree) = read_tree_cache(storage, commit) else { return Ok(()) };
    let missing: Vec<&str> = tree
        .iter()
        .filter(|f| allowed(&f.path, allow_patterns))
        .map(|f| f.path.as_str())
        .filter(|p| !p.split('/').fold(folder.to_path_buf(), |acc, s| acc.join(s)).exists())
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    let mut sample = missing.iter().take(3).copied().collect::<Vec<_>>().join(", ");
    if missing.len() > 3 {
        sample.push_str(&format!(", ... ({} more)", missing.len() - 3));
    }
    let reason = match api_error {
        Some(e) => format!("The Hub could not be reached ({e})."),
        None => "Outgoing traffic is disabled ('local_files_only=True').".into(),
    };
    Err(Error::Config(format!(
        "The cached snapshot for '{repo}' (revision '{revision}', commit {commit}) is incomplete: {} file(s) are missing ({sample}). {reason} Re-run the download with network access to complete the snapshot.",
        missing.len()
    )))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
pub(crate) mod tests {
    use super::*;
    use wiremock::matchers::{method, path, path_regex};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    pub(crate) const SHA: &str = "0123456789abcdef0123456789abcdef01234567";

    /// A Hub serving `files` (path, body) at commit [`SHA`].
    pub(crate) async fn hub_server(repo: &str, files: &[(&str, &str)]) -> MockServer {
        let server = MockServer::start().await;
        let mut tree = Vec::new();
        for (name, body) in files {
            let etag = format!("etag{}", name.replace(['/', '.'], "_"));
            for rev in ["main", SHA] {
                Mock::given(method("HEAD"))
                    .and(path(format!("/{repo}/resolve/{rev}/{name}")))
                    .respond_with(
                        ResponseTemplate::new(200)
                            .insert_header("X-Repo-Commit", SHA)
                            .insert_header("ETag", format!("\"{etag}\""))
                            .insert_header("X-Linked-Size", body.len().to_string().as_str()),
                    )
                    .mount(&server)
                    .await;
            }
            // `/resolve/main/...` or `/resolve/{SHA}/...`, whichever was asked.
            Mock::given(method("GET"))
                .and(path_regex(format!(
                    "^/{repo}/resolve/(main|{SHA})/{}$",
                    name.replace('.', "\\.")
                )))
                .respond_with(ResponseTemplate::new(200).set_body_string(*body))
                .expect(0..=1)
                .mount(&server)
                .await;
            tree.push(json!({"type": "file", "path": name, "size": body.len(), "oid": etag}));
        }
        Mock::given(method("HEAD"))
            .and(path(format!("/{repo}/resolve/main/missing.json")))
            .respond_with(
                ResponseTemplate::new(404)
                    .insert_header("X-Repo-Commit", SHA)
                    .insert_header("X-Error-Code", "EntryNotFound"),
            )
            .mount(&server)
            .await;
        for p in [format!("/api/models/{repo}/revision/main"), format!("/api/models/{repo}")] {
            Mock::given(method("GET"))
                .and(path(p))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({"sha": SHA})))
                .mount(&server)
                .await;
        }
        Mock::given(method("GET"))
            .and(path(format!("/api/models/{repo}/tree/{SHA}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(Value::Array(tree)))
            .mount(&server)
            .await;
        server
    }

    pub(crate) fn temp_dir() -> PathBuf {
        std::env::temp_dir().join(format!("lc-hub-{}", unique()))
    }

    #[tokio::test]
    async fn hf_hub_download_layout_refs_and_offline() {
        let server = hub_server("org/model", &[("onnx/model.onnx", "onnx")]).await;
        let dir = temp_dir();
        let mut hub = HubDownloader::new(dir.clone(), server.uri()).unwrap();
        hub.local_files_only = false;
        let first = hub.required("org/model", "onnx/model.onnx").await.unwrap();
        let storage = dir.join("models--org--model");
        assert_eq!(first, storage.join("snapshots").join(SHA).join("onnx").join("model.onnx"));
        assert_eq!(std::fs::read_to_string(&first).unwrap(), "onnx");
        assert_eq!(std::fs::read_to_string(storage.join("refs").join("main")).unwrap(), SHA);
        assert!(dir.join("CACHEDIR.TAG").exists());
        if first.is_symlink() {
            assert!(storage.join("blobs").join("etagonnx_model_onnx").exists());
        }
        // Cached: the GET mock expects one request only.
        assert_eq!(hub.required("org/model", "onnx/model.onnx").await.unwrap(), first);
        // A missing file: `None` and `.no_exist/{commit}/{file}`.
        assert!(hub.file("org/model", "missing.json").await.unwrap().is_none());
        assert!(storage.join(".no_exist").join(SHA).join("missing.json").exists());
        // Offline: the ref leads to the snapshot.
        let mut offline = HubDownloader::new(dir.clone(), "http://127.0.0.1:9".into()).unwrap();
        offline.local_files_only = true;
        assert_eq!(offline.required("org/model", "onnx/model.onnx").await.unwrap(), first);
        let error = offline.required("org/model", "other.json").await.unwrap_err();
        assert!(error.to_string().contains("outgoing traffic has been disabled"), "{error}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn snapshot_download_filters_and_caches_the_tree() {
        let server = hub_server(
            "org/snap",
            &[("config.json", "{}"), ("model.onnx", "m"), ("README.md", "r")],
        )
        .await;
        let dir = temp_dir();
        let mut hub = HubDownloader::new(dir.clone(), server.uri()).unwrap();
        hub.local_files_only = false;
        let patterns = vec!["config.json".to_owned(), "*.onnx".to_owned()];
        let folder = hub.snapshot("org/snap", &patterns, false).await.unwrap();
        let storage = dir.join("models--org--snap");
        assert_eq!(folder, storage.join("snapshots").join(SHA));
        assert!(folder.join("config.json").exists() && folder.join("model.onnx").exists());
        assert!(!folder.join("README.md").exists());
        let tree =
            std::fs::read_to_string(storage.join("trees").join(format!("{SHA}.json"))).unwrap();
        assert!(
            tree.starts_with(
                "{\n \"format_version\": 1,\n \"files\": {\n  \"README.md\": {\n   \"size\": 1,"
            ),
            "{tree}"
        );
        let mut offline = hub.clone();
        offline.local_files_only = true;
        assert_eq!(offline.snapshot("org/snap", &patterns, false).await.unwrap(), folder);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn etags_paths_and_patterns() {
        assert_eq!(normalize_etag("W/\"abc\""), "abc");
        assert_eq!(normalize_etag("\"abc\""), "abc");
        assert!(is_commit_hash(&"a".repeat(40)));
        assert!(!is_commit_hash("main"));
        assert_eq!(
            relative_path(Path::new("/c/m/blobs/e"), Path::new("/c/m/snapshots/s/onnx")),
            ["..", "..", "..", "blobs", "e"].iter().collect::<PathBuf>()
        );
        assert!(fnmatch(b"onnx/model.onnx", b"*.onnx"));
        assert!(fnmatch(b"config.json", b"config.json"));
        assert!(!fnmatch(b"config.jsonx", b"config.json"));
        assert!(fnmatch(b"a1", b"a[0-9]"));
        assert!(allowed("onnx/x", &["onnx/".into()]));
        assert_eq!(
            next_link("<https://h/api?cursor=2>; rel=\"next\""),
            Some("https://h/api?cursor=2".into())
        );
    }
}
