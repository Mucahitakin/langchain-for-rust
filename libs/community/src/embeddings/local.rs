//! Shared machinery of the local embeddings ([`FastEmbedEmbeddings`] and
//! [`HuggingFaceEmbeddings`]): a pluggable batch encoder, the worker pool of
//! the `parallel` / `multi_process` options and Hugging Face Hub downloads.
//!
//! [`FastEmbedEmbeddings`]: super::FastEmbedEmbeddings
//! [`HuggingFaceEmbeddings`]: super::HuggingFaceEmbeddings

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use langchain_core::{Error, Result};

/// Runs a model on one batch of texts and returns one row per text, pooled
/// but not yet normalized.
///
/// The ONNX Runtime encoder of FastEmbed implements it; tests and custom
/// runtimes can plug in their own.
pub trait LocalTextEncoder: Send {
    /// Encodes `texts`, one batch, into one row per text.
    fn encode(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
}

/// Creates encoders: one for a single-process run and one per worker of a
/// parallel run (Python loads the model again in every worker process).
pub type EncoderFactory = Arc<dyn Fn() -> Result<Box<dyn LocalTextEncoder>> + Send + Sync>;

type Worker = Arc<Mutex<Box<dyn LocalTextEncoder>>>;

/// Encoders made by a factory: the first is made at once, the rest when a
/// parallel run needs them.
pub(crate) struct EncoderPool {
    factory: EncoderFactory,
    workers: tokio::sync::Mutex<Vec<Worker>>,
}

impl std::fmt::Debug for EncoderPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncoderPool").finish_non_exhaustive()
    }
}

impl EncoderPool {
    /// Makes the pool and its first encoder.
    pub(crate) fn new(factory: EncoderFactory) -> Result<Self> {
        let first = factory()?;
        Ok(Self { factory, workers: tokio::sync::Mutex::new(vec![Arc::new(Mutex::new(first))]) })
    }

    async fn workers(&self, count: usize) -> Result<Vec<Worker>> {
        let mut workers = self.workers.lock().await;
        while workers.len() < count {
            let factory = Arc::clone(&self.factory);
            let encoder = tokio::task::spawn_blocking(move || factory())
                .await
                .map_err(|e| Error::Config(format!("encoder worker failed: {e}")))??;
            workers.push(Arc::new(Mutex::new(encoder)));
        }
        Ok(workers.iter().take(count).cloned().collect())
    }

    /// Encodes `texts` in batches of `batch_size`, in order.
    ///
    /// As fastembed's `_embed_documents`, the run stays in one process when
    /// `parallel` is `None` or there are fewer texts than one batch;
    /// otherwise batches go to `parallel` workers (`0`: one per CPU core)
    /// and come back in input order.
    pub(crate) async fn run(
        &self,
        texts: Vec<String>,
        batch_size: usize,
        parallel: Option<usize>,
    ) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let batch_size = batch_size.max(1);
        let batches: Vec<Vec<String>> = texts.chunks(batch_size).map(<[String]>::to_vec).collect();
        let is_small = texts.len() < batch_size;
        let count = match parallel {
            None => 1,
            Some(_) if is_small => 1,
            Some(0) => std::thread::available_parallelism().map_or(1, std::num::NonZero::get),
            Some(n) => n,
        }
        .min(batches.len())
        .max(1);
        let workers = self.workers(count).await?;
        let mut assigned: Vec<Vec<(usize, Vec<String>)>> = vec![Vec::new(); count];
        for (index, batch) in batches.into_iter().enumerate() {
            if let Some(slot) = assigned.get_mut(index % count) {
                slot.push((index, batch));
            }
        }
        let mut handles = Vec::with_capacity(count);
        for (worker, jobs) in workers.into_iter().zip(assigned) {
            handles.push(tokio::task::spawn_blocking(move || {
                let mut encoder =
                    worker.lock().map_err(|_| Error::Config("encoder worker panicked".into()))?;
                jobs.into_iter()
                    .map(|(index, batch)| {
                        let rows = encoder.encode(&batch)?;
                        if rows.len() != batch.len() {
                            return Err(Error::Parse(format!(
                                "encoder returned {} rows for {} texts",
                                rows.len(),
                                batch.len()
                            )));
                        }
                        Ok((index, rows))
                    })
                    .collect::<Result<Vec<_>>>()
            }));
        }
        let mut done = Vec::new();
        for handle in handles {
            done.extend(
                handle
                    .await
                    .map_err(|e| Error::Config(format!("encoder worker failed: {e}")))??,
            );
        }
        done.sort_by_key(|(index, _)| *index);
        Ok(done.into_iter().flat_map(|(_, rows)| rows).collect())
    }
}

/// L2-normalizes `v` as `numpy` / `torch.nn.functional.normalize` do (a zero
/// vector stays zero).
pub(crate) fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm = norm.max(1e-12);
    for x in v.iter_mut() {
        *x /= norm;
    }
}

/// The Hugging Face Hub endpoint: `HF_ENDPOINT`, as `huggingface_hub`.
pub(crate) fn hub_endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".into())
        .trim_end_matches('/')
        .to_owned()
}

/// Downloads files of a model repository into a local cache, as
/// `huggingface_hub.hf_hub_download`: a file already in the cache is not
/// downloaded again.
#[derive(Debug, Clone)]
pub(crate) struct HubDownloader {
    client: reqwest::Client,
    endpoint: String,
    token: Option<String>,
    cache_dir: PathBuf,
}

impl HubDownloader {
    /// A downloader into `cache_dir`, with the token of `HF_TOKEN`.
    pub(crate) fn new(cache_dir: PathBuf, endpoint: String) -> Result<Self> {
        let client = reqwest::Client::builder()
            .user_agent(concat!("langchain-rust/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|e| Error::Config(format!("HTTP client: {e}")))?;
        let token = std::env::var("HF_TOKEN").ok().filter(|t| !t.trim().is_empty());
        Ok(Self { client, endpoint, token, cache_dir })
    }

    fn local_path(&self, repo: &str, revision: &str, filename: &str) -> PathBuf {
        let mut path = self
            .cache_dir
            .join(format!("models--{}", repo.replace('/', "--")))
            .join("snapshots")
            .join(revision);
        for part in filename.split('/') {
            path.push(part);
        }
        path
    }

    /// The local path of `filename` of `repo`, downloaded when missing.
    /// `Ok(None)` when the repository has no such file (HTTP 404).
    pub(crate) async fn file(&self, repo: &str, filename: &str) -> Result<Option<PathBuf>> {
        let revision = "main";
        let path = self.local_path(repo, revision, filename);
        if tokio::fs::try_exists(&path).await.unwrap_or(false) {
            return Ok(Some(path));
        }
        let url = format!("{}/{repo}/resolve/{revision}/{filename}", self.endpoint);
        let mut request = self.client.get(&url);
        if let Some(token) = &self.token {
            request = request.bearer_auth(token.trim());
        }
        let response = request.send().await.map_err(|e| Error::Transport {
            message: format!("downloading {filename} of {repo}: {e}"),
            retryable: true,
        })?;
        let status = response.status();
        if status.as_u16() == 404 {
            return Ok(None);
        }
        if !status.is_success() {
            return Err(Error::Config(format!("downloading {url} failed with HTTP {status}")));
        }
        let body = response.bytes().await.map_err(|e| Error::Transport {
            message: format!("downloading {filename} of {repo}: {e}"),
            retryable: true,
        })?;
        write_atomically(&path, &body).await?;
        Ok(Some(path))
    }

    /// As [`file`](Self::file), an error when the repository has no such file.
    pub(crate) async fn required(&self, repo: &str, filename: &str) -> Result<PathBuf> {
        self.file(repo, filename).await?.ok_or_else(|| {
            Error::Config(format!("{filename} was not found in the repository {repo}"))
        })
    }
}

async fn write_atomically(path: &Path, body: &[u8]) -> Result<()> {
    let io = |e: std::io::Error| Error::Config(format!("{}: {e}", path.display()));
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent).await.map_err(io)?;
    }
    let tmp = path.with_extension(format!("incomplete{}", fastrand_suffix()));
    tokio::fs::write(&tmp, body).await.map_err(io)?;
    tokio::fs::rename(&tmp, path).await.map_err(io)
}

fn fastrand_suffix() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    format!(".{}.{nanos}", std::process::id())
}

/// Reads a file, mapping I/O errors.
pub(crate) async fn read(path: &Path) -> Result<Vec<u8>> {
    tokio::fs::read(path).await.map_err(|e| Error::Config(format!("{}: {e}", path.display())))
}

/// The ONNX Runtime encoder of FastEmbed: tokenization, the session and the
/// pooling of its output (CLS or attention-masked mean; outputs that are
/// already two-dimensional are taken as they are).
pub(crate) struct OnnxEncoder {
    model: fastembed::TextEmbedding,
    pooling: fastembed::Pooling,
    output: &'static [fastembed::OutputKey],
}

/// fastembed takes the first output of the session (`onnx_output[0]`).
pub(crate) const FIRST_OUTPUT: &[fastembed::OutputKey] = &[fastembed::OutputKey::ByOrder(0)];
/// sentence-transformers' ONNX backend reads `last_hidden_state` as the
/// token embeddings.
pub(crate) const LAST_HIDDEN_STATE: &[fastembed::OutputKey] =
    &[fastembed::OutputKey::ByName("last_hidden_state"), fastembed::OutputKey::ByOrder(0)];

/// The files of one ONNX text model.
#[derive(Debug, Clone)]
pub(crate) struct OnnxModelFiles {
    pub(crate) onnx: Vec<u8>,
    pub(crate) external_data: Vec<(String, Vec<u8>)>,
    pub(crate) tokenizer: Vec<u8>,
    pub(crate) config: Vec<u8>,
    pub(crate) special_tokens_map: Vec<u8>,
    pub(crate) tokenizer_config: Vec<u8>,
}

/// Session options of an [`OnnxEncoder`].
#[derive(Clone, Default)]
pub(crate) struct OnnxOptions {
    pub(crate) max_length: usize,
    pub(crate) threads: Option<usize>,
    pub(crate) providers: Vec<fastembed::ExecutionProviderDispatch>,
}

impl OnnxEncoder {
    pub(crate) fn factory(
        files: Arc<OnnxModelFiles>,
        pooling: fastembed::Pooling,
        output: &'static [fastembed::OutputKey],
        options: OnnxOptions,
    ) -> EncoderFactory {
        Arc::new(move || {
            let tokenizer_files = fastembed::TokenizerFiles {
                tokenizer_file: files.tokenizer.clone(),
                config_file: files.config.clone(),
                special_tokens_map_file: files.special_tokens_map.clone(),
                tokenizer_config_file: files.tokenizer_config.clone(),
            };
            let mut model =
                fastembed::UserDefinedEmbeddingModel::new(files.onnx.clone(), tokenizer_files)
                    .with_pooling(pooling.clone());
            for (name, buffer) in &files.external_data {
                model = model.with_external_initializer(name.clone(), buffer.clone());
            }
            let mut init = fastembed::InitOptionsUserDefined::new()
                .with_max_length(options.max_length)
                .with_execution_providers(options.providers.clone());
            if let Some(threads) = options.threads {
                init = init.with_intra_threads(threads);
            }
            let model = fastembed::TextEmbedding::try_new_from_user_defined(model, init)
                .map_err(|e| Error::Config(format!("loading the ONNX model: {e}")))?;
            Ok(Box::new(Self { model, pooling: pooling.clone(), output })
                as Box<dyn LocalTextEncoder>)
        })
    }
}

impl LocalTextEncoder for OnnxEncoder {
    fn encode(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let output = self
            .model
            .transform(texts, Some(texts.len().max(1)))
            .map_err(|e| Error::Config(format!("ONNX inference: {e}")))?;
        let precedence = self.output;
        let mut rows = Vec::with_capacity(texts.len());
        for batch in output.into_raw() {
            let array = batch
                .select_and_pool_output(&precedence, Some(self.pooling.clone()))
                .map_err(|e| Error::Config(format!("pooling the ONNX output: {e}")))?;
            rows.extend(array.rows().into_iter().map(|row| row.iter().copied().collect()));
        }
        Ok(rows)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn hub_downloads_once_and_maps_404() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/org/model/resolve/main/onnx/model.onnx"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(b"onnx".to_vec()))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/org/model/resolve/main/missing.json"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&server)
            .await;
        let dir = std::env::temp_dir().join(format!("lc-hub-{}", fastrand_suffix()));
        let hub = HubDownloader::new(dir.clone(), server.uri()).unwrap();
        let first = hub.required("org/model", "onnx/model.onnx").await.unwrap();
        assert!(first.ends_with("models--org--model/snapshots/main/onnx/model.onnx"));
        // Cached: the mock expects one request only.
        let again = hub.required("org/model", "onnx/model.onnx").await.unwrap();
        assert_eq!(read(&again).await.unwrap(), b"onnx");
        assert!(hub.file("org/model", "missing.json").await.unwrap().is_none());
        assert!(hub.required("org/model", "missing.json").await.is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn normalize_matches_torch() {
        let mut v = vec![3.0, 4.0];
        normalize(&mut v);
        assert_eq!(v, vec![0.6, 0.8]);
        let mut zero = vec![0.0, 0.0];
        normalize(&mut zero);
        assert_eq!(zero, vec![0.0, 0.0]);
    }
}
