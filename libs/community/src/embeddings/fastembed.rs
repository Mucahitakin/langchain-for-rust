//! Qdrant FastEmbed embeddings (langchain-community `FastEmbedEmbeddings`),
//! run locally on ONNX Runtime.
//!
//! The model is the ONNX export fastembed itself downloads (the same
//! repository and file), with fastembed's post-processing per model family:
//! CLS pooling and L2 normalization (`OnnxTextEmbedding`), mean pooling
//! without normalization (`PooledEmbedding`) or mean pooling with
//! normalization (`PooledNormalizedEmbedding`).
//!
//! ONNX Runtime is loaded at run time (the `ort` crate's `load-dynamic`):
//! set `ORT_DYLIB_PATH` to the `onnxruntime` shared library.

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::embeddings::Embeddings;
use langchain_core::{Error, Result};

use super::hf_hub::{RepoFile, repo_folder_name};
use super::local::{
    EncoderFactory, EncoderPool, FIRST_OUTPUT, HubDownloader, OnnxEncoder, OnnxModelFiles,
    OnnxOptions, hub_endpoint, normalize, read,
};

/// Which fastembed call embeds documents (`doc_embed_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DocEmbedType {
    /// `model.embed`.
    #[default]
    Default,
    /// `model.passage_embed`.
    Passage,
}

/// Post-processing of a model family of fastembed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastEmbedPostProcess {
    /// First-token pooling, then L2 normalization (`OnnxTextEmbedding`).
    ClsNormalized,
    /// Attention-masked mean pooling, no normalization (`PooledEmbedding`).
    Mean,
    /// Attention-masked mean pooling, then L2 normalization
    /// (`PooledNormalizedEmbedding`).
    MeanNormalized,
}

/// A text model fastembed supports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FastEmbedModel {
    /// The name given as `model_name`.
    pub model: &'static str,
    /// The Hugging Face repository fastembed downloads from.
    pub hf_repo: &'static str,
    /// The ONNX file in that repository.
    pub model_file: &'static str,
    /// Other files the model needs (external ONNX data).
    pub additional_files: &'static [&'static str],
    /// The post-processing of the model's family.
    pub post_process: FastEmbedPostProcess,
}

const fn m(
    model: &'static str,
    hf_repo: &'static str,
    model_file: &'static str,
    additional_files: &'static [&'static str],
    post_process: FastEmbedPostProcess,
) -> FastEmbedModel {
    FastEmbedModel { model, hf_repo, model_file, additional_files, post_process }
}

use FastEmbedPostProcess::{ClsNormalized as Cls, Mean, MeanNormalized as MeanN};

/// The text models of fastembed's `OnnxTextEmbedding`, `PooledEmbedding`
/// and `PooledNormalizedEmbedding`, with their sources.
pub const SUPPORTED_MODELS: &[FastEmbedModel] = &[
    m("BAAI/bge-base-en", "Qdrant/fast-bge-base-en", "model_optimized.onnx", &[], Cls),
    m("BAAI/bge-base-en-v1.5", "Qdrant/bge-base-en-v1.5-onnx-Q", "model_optimized.onnx", &[], Cls),
    m("BAAI/bge-large-en-v1.5", "Qdrant/bge-large-en-v1.5-onnx", "model.onnx", &[], Cls),
    m("BAAI/bge-small-en", "Qdrant/bge-small-en", "model_optimized.onnx", &[], Cls),
    m(
        "BAAI/bge-small-en-v1.5",
        "Qdrant/bge-small-en-v1.5-onnx-Q",
        "model_optimized.onnx",
        &[],
        Cls,
    ),
    m("BAAI/bge-small-zh-v1.5", "Qdrant/bge-small-zh-v1.5", "model_optimized.onnx", &[], Cls),
    m(
        "mixedbread-ai/mxbai-embed-large-v1",
        "mixedbread-ai/mxbai-embed-large-v1",
        "onnx/model.onnx",
        &[],
        Cls,
    ),
    m(
        "snowflake/snowflake-arctic-embed-xs",
        "Snowflake/snowflake-arctic-embed-xs",
        "onnx/model.onnx",
        &[],
        Cls,
    ),
    m(
        "snowflake/snowflake-arctic-embed-s",
        "Snowflake/snowflake-arctic-embed-s",
        "onnx/model.onnx",
        &[],
        Cls,
    ),
    m(
        "snowflake/snowflake-arctic-embed-m",
        "Snowflake/snowflake-arctic-embed-m",
        "onnx/model.onnx",
        &[],
        Cls,
    ),
    m(
        "snowflake/snowflake-arctic-embed-m-long",
        "Snowflake/snowflake-arctic-embed-m-long",
        "onnx/model.onnx",
        &[],
        Cls,
    ),
    m(
        "snowflake/snowflake-arctic-embed-l",
        "Snowflake/snowflake-arctic-embed-l",
        "onnx/model.onnx",
        &[],
        Cls,
    ),
    m("jinaai/jina-clip-v1", "jinaai/jina-clip-v1", "onnx/text_model.onnx", &[], Cls),
    m(
        "Qdrant/stella-en-400M-v5-doc-onnx",
        "Qdrant/stella-en-400M-v5-doc-onnx",
        "model.onnx",
        &[],
        Cls,
    ),
    m(
        "nomic-ai/nomic-embed-text-v1.5",
        "nomic-ai/nomic-embed-text-v1.5",
        "onnx/model.onnx",
        &[],
        Mean,
    ),
    m(
        "nomic-ai/nomic-embed-text-v1.5-Q",
        "nomic-ai/nomic-embed-text-v1.5",
        "onnx/model_quantized.onnx",
        &[],
        Mean,
    ),
    m("nomic-ai/nomic-embed-text-v1", "nomic-ai/nomic-embed-text-v1", "onnx/model.onnx", &[], Mean),
    m(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q",
        "model_optimized.onnx",
        &[],
        Mean,
    ),
    m(
        "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        "Xenova/paraphrase-multilingual-mpnet-base-v2",
        "onnx/model.onnx",
        &[],
        Mean,
    ),
    m(
        "intfloat/multilingual-e5-large",
        "Qdrant/multilingual-e5-large-onnx",
        "model.onnx",
        &["model.onnx_data"],
        Mean,
    ),
    m(
        "sentence-transformers/all-MiniLM-L6-v2",
        "Qdrant/all-MiniLM-L6-v2-onnx",
        "model.onnx",
        &[],
        MeanN,
    ),
    m(
        "jinaai/jina-embeddings-v2-base-en",
        "Xenova/jina-embeddings-v2-base-en",
        "onnx/model.onnx",
        &[],
        MeanN,
    ),
    m(
        "jinaai/jina-embeddings-v2-small-en",
        "Xenova/jina-embeddings-v2-small-en",
        "onnx/model.onnx",
        &[],
        MeanN,
    ),
    m(
        "jinaai/jina-embeddings-v2-base-de",
        "jinaai/jina-embeddings-v2-base-de",
        "onnx/model.onnx",
        &[],
        MeanN,
    ),
    m(
        "jinaai/jina-embeddings-v2-base-code",
        "jinaai/jina-embeddings-v2-base-code",
        "onnx/model.onnx",
        &[],
        MeanN,
    ),
    m(
        "jinaai/jina-embeddings-v2-base-zh",
        "jinaai/jina-embeddings-v2-base-zh",
        "onnx/model.onnx",
        &[],
        MeanN,
    ),
    m(
        "jinaai/jina-embeddings-v2-base-es",
        "jinaai/jina-embeddings-v2-base-es",
        "onnx/model.onnx",
        &[],
        MeanN,
    ),
    m("thenlper/gte-base", "thenlper/gte-base", "onnx/model.onnx", &[], MeanN),
    m("thenlper/gte-large", "Qdrant/gte-large-onnx", "model.onnx", &[], MeanN),
    m("Qdrant/constella-nano", "Qdrant/constella-nano", "model.onnx", &[], MeanN),
];

/// Looks up `model_name` without regard to case, as fastembed does.
pub fn find_model(model_name: &str) -> Result<&'static FastEmbedModel> {
    SUPPORTED_MODELS.iter().find(|m| m.model.eq_ignore_ascii_case(model_name)).ok_or_else(|| {
        Error::InvalidInput(format!(
            "Model {model_name} is not supported in TextEmbedding. Please check the supported \
             models using `TextEmbedding.list_supported_models()`"
        ))
    })
}

/// Settings of [`FastEmbedEmbeddings`], with Python's defaults.
#[derive(Clone)]
pub struct FastEmbedConfig {
    /// Model name (`model_name`), default `BAAI/bge-small-en-v1.5`.
    pub model_name: String,
    /// Maximum token length (`max_length`), default 512.
    pub max_length: usize,
    /// Model cache (`cache_dir`); `None` is fastembed's default,
    /// `FASTEMBED_CACHE_PATH` or `<temp dir>/fastembed_cache`.
    pub cache_dir: Option<PathBuf>,
    /// ONNX Runtime threads (`threads`).
    pub threads: Option<usize>,
    /// Which call embeds documents (`doc_embed_type`).
    pub doc_embed_type: DocEmbedType,
    /// Batch size (`batch_size`), default 256.
    pub batch_size: usize,
    /// Data-parallel workers (`parallel`): `None` one process, `Some(0)` one
    /// worker per CPU core.
    pub parallel: Option<usize>,
    /// ONNX Runtime execution providers (`providers`).
    pub providers: Vec<fastembed::ExecutionProviderDispatch>,
}

impl std::fmt::Debug for FastEmbedConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FastEmbedConfig")
            .field("model_name", &self.model_name)
            .field("max_length", &self.max_length)
            .field("cache_dir", &self.cache_dir)
            .field("threads", &self.threads)
            .field("doc_embed_type", &self.doc_embed_type)
            .field("batch_size", &self.batch_size)
            .field("parallel", &self.parallel)
            .field("providers", &self.providers.len())
            .finish()
    }
}

impl Default for FastEmbedConfig {
    fn default() -> Self {
        Self {
            model_name: "BAAI/bge-small-en-v1.5".into(),
            max_length: 512,
            cache_dir: None,
            threads: None,
            doc_embed_type: DocEmbedType::Default,
            batch_size: 256,
            parallel: None,
            providers: Vec::new(),
        }
    }
}

/// fastembed's default cache: `FASTEMBED_CACHE_PATH`, else
/// `<temp dir>/fastembed_cache`.
pub fn default_cache_dir() -> PathBuf {
    std::env::var_os("FASTEMBED_CACHE_PATH")
        .filter(|v| !v.is_empty())
        .map_or_else(|| std::env::temp_dir().join("fastembed_cache"), PathBuf::from)
}

/// The models of fastembed's `ModelSource(_deprecated_tar_struct=True)`:
/// older versions downloaded them from Google Cloud Storage into
/// `{cache_dir}/fast-{name}`, a copy still loaded when present.
const DEPRECATED_TAR_STRUCT: &[&str] = &[
    "BAAI/bge-base-en",
    "BAAI/bge-base-en-v1.5",
    "BAAI/bge-small-en",
    "BAAI/bge-small-zh-v1.5",
    "intfloat/multilingual-e5-large",
    "sentence-transformers/all-MiniLM-L6-v2",
];

/// `ModelManagement.METADATA_FILE`.
const METADATA_FILE: &str = "files_metadata.json";

/// Why `download_files_from_huggingface` failed.
enum HfFailure {
    /// `CorruptedCacheError`.
    Corrupted(Error),
    Other(Error),
}

impl From<Error> for HfFailure {
    fn from(e: Error) -> Self {
        Self::Other(e)
    }
}

impl HfFailure {
    fn into_error(self) -> Error {
        match self {
            Self::Corrupted(e) | Self::Other(e) => e,
        }
    }
}

/// `_repo_relative_path`: `snapshots/<revision>/` stripped.
fn repo_relative_path(rel: &str) -> String {
    let parts: Vec<&str> = rel.split(['/', '\\']).collect();
    if parts.len() > 2 && parts.first() == Some(&"snapshots") {
        parts.get(2..).unwrap_or_default().join("/")
    } else {
        parts.join("/")
    }
}

fn metadata_path(model_dir: &std::path::Path, rel: &str) -> PathBuf {
    rel.split(['/', '\\']).fold(model_dir.to_path_buf(), |p, part| p.join(part))
}

/// `_verify_files_from_metadata`: online against the repository tree,
/// offline against the file sizes.
fn verify_files(
    model_dir: &std::path::Path,
    stored: &serde_json::Map<String, serde_json::Value>,
    repo_files: &[RepoFile],
) -> bool {
    for (rel, meta) in stored {
        let path = metadata_path(model_dir, rel);
        if !path.exists() {
            return false;
        }
        let (Some(size), blob) = (
            meta.get("size").and_then(serde_json::Value::as_u64),
            meta.get("blob_id").and_then(serde_json::Value::as_str),
        ) else {
            tracing::error!("Error verifying files: 'size'");
            return false;
        };
        if repo_files.is_empty() {
            if std::fs::metadata(&path).map(|m| m.len()).ok() != Some(size) {
                return false;
            }
        } else {
            let repo_path = repo_relative_path(rel);
            let Some(info) = repo_files.iter().find(|f| f.path == repo_path) else { return false };
            if info.size != size || Some(info.blob_id.as_str()) != blob {
                return false;
            }
        }
    }
    true
}

fn read_metadata(path: &std::path::Path) -> Option<serde_json::Map<String, serde_json::Value>> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str::<serde_json::Value>(&text).ok()?.as_object().cloned()
}

/// `str(relative_path)` of a file under `snapshots/{revision}`: the
/// platform's separators.
fn collect_metadata(
    model_dir: &std::path::Path,
    revision: &str,
    repo_files: &[RepoFile],
) -> serde_json::Map<String, serde_json::Value> {
    let mut meta = serde_json::Map::new();
    let root = model_dir.join("snapshots").join(revision);
    let mut stack = vec![root];
    let mut found = Vec::new();
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() && entry.file_name() != METADATA_FILE {
                found.push(path);
            }
        }
    }
    found.sort();
    for path in found {
        let Ok(relative) = path.strip_prefix(model_dir) else { continue };
        let rel = relative.display().to_string();
        if let Some(file) = repo_files.iter().find(|f| f.path == repo_relative_path(&rel)) {
            meta.insert(rel, serde_json::json!({"size": file.size, "blob_id": file.blob_id}));
        }
    }
    meta
}

/// `json.dumps(meta)`: `", "` and `": "` separators.
fn python_dumps(meta: &serde_json::Map<String, serde_json::Value>) -> String {
    let item = |v: &serde_json::Value| match v {
        serde_json::Value::Object(m) => format!(
            "{{{}}}",
            m.iter()
                .map(|(k, v)| format!("{}: {v}", serde_json::Value::String(k.clone())))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => other.to_string(),
    };
    let body = meta
        .iter()
        .map(|(k, v)| format!("{}: {}", serde_json::Value::String(k.clone()), item(v)))
        .collect::<Vec<_>>()
        .join(", ");
    super::hf_hub::ascii_json(format!("{{{body}}}").as_bytes())
}

/// `_find_legacy_cased_source`: a cached repository folder of the same
/// name in another casing.
fn legacy_cased_source(cache_dir: &std::path::Path, repo: &str) -> Option<String> {
    let expected = repo_folder_name(repo);
    let offset = expected.len() - repo.replace('/', "--").len();
    for entry in std::fs::read_dir(cache_dir).ok()?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name == expected
            || name.to_lowercase() != expected.to_lowercase()
            || !entry.path().is_dir()
        {
            continue;
        }
        return name.get(offset..).map(|r| r.replace("--", "/"));
    }
    None
}

/// `download_files_from_huggingface`: a snapshot of the model's files and
/// the tokenizer files, checked against `files_metadata.json`.
async fn download_files_from_huggingface(
    hub: &HubDownloader,
    repo: &str,
    extra_patterns: &[String],
    local_files_only: bool,
    force: bool,
) -> std::result::Result<PathBuf, HfFailure> {
    let mut allow_patterns: Vec<String> = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "preprocessor_config.json",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();
    allow_patterns.extend(extra_patterns.iter().cloned());
    let mut hub = hub.clone();
    if local_files_only {
        hub.local_files_only = true;
        let mut sources = vec![repo.to_owned()];
        if let Some(legacy) = legacy_cased_source(hub.cache_dir(), repo) {
            sources.push(legacy);
        }
        let mut corruption: Option<Error> = None;
        let count = sources.len();
        for (index, source) in sources.iter().enumerate() {
            let last = index + 1 == count;
            let snapshot_dir = hub.storage(source);
            if let Some(metadata) = read_metadata(&snapshot_dir.join(METADATA_FILE))
                && !verify_files(&snapshot_dir, &metadata, &[])
            {
                let corrupt = metadata.iter().any(|(rel, meta)| {
                    let path = metadata_path(&snapshot_dir, rel);
                    extra_patterns.contains(&repo_relative_path(rel))
                        && path.is_file()
                        && std::fs::metadata(&path).map(|m| m.len()).ok()
                            != meta.get("size").and_then(serde_json::Value::as_u64)
                });
                if corrupt {
                    let error = corruption.take().unwrap_or_else(|| {
                        Error::Config(format!(
                            "Cached model files for {source} in {} do not match the stored metadata; the cache appears corrupted.",
                            hub.cache_dir().display()
                        ))
                    });
                    if last {
                        return Err(HfFailure::Corrupted(error));
                    }
                    corruption = Some(error);
                    continue;
                }
                tracing::warn!("Local file sizes do not match the metadata.");
            }
            match hub.snapshot(source, &allow_patterns, false).await {
                Ok(path) => return Ok(path),
                Err(e) if last => {
                    return Err(match corruption {
                        Some(c) => HfFailure::Corrupted(c),
                        None => HfFailure::Other(e),
                    });
                }
                Err(_) => {}
            }
        }
        return Err(HfFailure::Other(Error::Config(format!("{repo} is not cached"))));
    }
    let snapshot_dir = hub.storage(repo);
    let metadata_file = snapshot_dir.join(METADATA_FILE);
    let revision = hub.repo_sha(repo, None).await?;
    let tree = hub.list_tree(repo, &revision).await?;
    let extensions: Vec<String> = allow_patterns
        .iter()
        .map(|p| {
            std::path::Path::new(p)
                .extension()
                .map(|e| format!(".{}", e.to_string_lossy()))
                .unwrap_or_default()
        })
        .collect();
    let suffix = |path: &str| {
        std::path::Path::new(path)
            .extension()
            .map(|e| format!(".{}", e.to_string_lossy()))
            .unwrap_or_default()
    };
    let repo_files: Vec<RepoFile> =
        tree.into_iter().filter(|f| extensions.contains(&suffix(&f.path))).collect();
    let mut verified = false;
    if !force
        && snapshot_dir.exists()
        && let Some(metadata) = read_metadata(&metadata_file)
    {
        let requested: Vec<&str> = repo_files
            .iter()
            .map(|f| f.path.as_str())
            .filter(|p| allow_patterns.iter().any(|a| a == p))
            .collect();
        let stored: Vec<String> = metadata.keys().map(|k| repo_relative_path(k)).collect();
        verified = !metadata.is_empty()
            && requested.iter().all(|r| stored.iter().any(|s| s == r))
            && verify_files(&snapshot_dir, &metadata, &repo_files);
    }
    let result = hub.snapshot(repo, &allow_patterns, force).await?;
    if !verified {
        let downloaded =
            result.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let metadata = collect_metadata(&snapshot_dir, &downloaded, &repo_files);
        if !verify_files(&snapshot_dir, &metadata, &[]) {
            return Err(HfFailure::Other(Error::Config(
                "Files have been corrupted during downloading process. Please check your internet connection and try again.".into(),
            )));
        }
        if !metadata.is_empty() {
            let saved = std::fs::create_dir_all(&snapshot_dir)
                .and_then(|()| std::fs::write(&metadata_file, python_dumps(&metadata)));
            if let Err(e) = saved {
                tracing::warn!("Error saving metadata: {e}");
            }
        }
    }
    Ok(result)
}

/// `retrieve_model_gcs` without a URL: the copy an older fastembed version
/// downloaded from Google Cloud Storage, `{cache_dir}/fast-{name}` (or
/// `{cache_dir}/{name}`), when it holds files.
fn cached_gcs_copy(
    model: &FastEmbedModel,
    cache_dir: &std::path::Path,
    deprecated: bool,
) -> Result<PathBuf> {
    let short = model.model.rsplit('/').next().unwrap_or(model.model);
    let name = if deprecated { format!("fast-{short}") } else { short.to_owned() };
    let dir = cache_dir.join(&name);
    if dir.is_dir() && std::fs::read_dir(&dir).is_ok_and(|mut d| d.next().is_some()) {
        if deprecated {
            tracing::warn!(
                "Loading {} from {}, a copy downloaded from Google Cloud Storage by an older fastembed version. Support for such copies is deprecated and will be removed in a future release. To switch to Hugging Face, load the model once while huggingface.co (or an `HF_ENDPOINT` mirror) is reachable, without `local_files_only=True` or `HF_HUB_OFFLINE=1`, then delete {}.",
                model.model,
                dir.display(),
                dir.display()
            );
        }
        return Ok(dir);
    }
    let message = format!(
        "Could not find the model tar.gz file at {} and local_files_only=True.",
        dir.display()
    );
    tracing::error!("{message}");
    Err(Error::Config(message))
}

/// `ModelManagement.download_model`: the cached snapshot when complete,
/// else Hugging Face (three attempts, 3 s then 9 s apart), with the old
/// Google Cloud Storage copies of `_deprecated_tar_struct` models as the
/// other source.
async fn download_model(model: &FastEmbedModel, hub: &HubDownloader) -> Result<PathBuf> {
    let local_files_only = hub.local_files_only;
    let mut retries = if local_files_only { 1 } else { 3 };
    let deprecated = DEPRECATED_TAR_STRUCT.contains(&model.model);
    let mut extra: Vec<String> = vec![model.model_file.to_owned()];
    extra.extend(model.additional_files.iter().map(|f| (*f).to_owned()));
    let mut force = false;
    match download_files_from_huggingface(hub, model.hf_repo, &extra, true, false).await {
        Ok(path) => {
            if extra.iter().all(|f| f.split('/').fold(path.clone(), |p, s| p.join(s)).exists()) {
                return Ok(path);
            }
        }
        Err(HfFailure::Corrupted(_)) => force = true,
        Err(HfFailure::Other(_)) => {}
    }
    let mut sleep = 3.0_f64;
    while retries > 0 {
        retries -= 1;
        if !local_files_only {
            let attempt = std::mem::take(&mut force);
            match download_files_from_huggingface(hub, model.hf_repo, &extra, false, attempt).await
            {
                Ok(path) => return Ok(path),
                Err(e) => tracing::error!(
                    "Could not download model from HuggingFace: {} Falling back to other sources.",
                    e.into_error()
                ),
            }
            if deprecated {
                let legacy = hub.cache_dir().join(format!(
                    "fast-{}",
                    model.model.rsplit('/').next().unwrap_or(model.model)
                ));
                if legacy.is_dir()
                    && std::fs::read_dir(&legacy).is_ok_and(|mut d| d.next().is_some())
                {
                    return cached_gcs_copy(model, hub.cache_dir(), true);
                }
            }
        } else if let Ok(dir) = cached_gcs_copy(model, hub.cache_dir(), deprecated) {
            return Ok(dir);
        }
        if local_files_only {
            tracing::error!("Could not find model in cache_dir");
            break;
        } else if retries > 0 {
            tracing::error!(
                "Could not download model from either source, sleeping for {sleep} seconds, {retries} retries left."
            );
            tokio::time::sleep(std::time::Duration::from_secs_f64(sleep)).await;
            sleep *= 3.0;
        }
    }
    Err(Error::Config(format!("Could not load model {} from any source.", model.model)))
}

/// Embeddings of Qdrant FastEmbed, run locally.
#[derive(Debug)]
pub struct FastEmbedEmbeddings {
    config: FastEmbedConfig,
    post_process: FastEmbedPostProcess,
    pool: EncoderPool,
}

impl FastEmbedEmbeddings {
    /// Downloads the model when it is not cached and loads it, as Python's
    /// validator builds `TextEmbedding`.
    pub async fn new(config: FastEmbedConfig) -> Result<Self> {
        let model = find_model(&config.model_name)?;
        let cache = config.cache_dir.clone().unwrap_or_else(default_cache_dir);
        let hub = HubDownloader::new(cache, hub_endpoint())?;
        let dir = download_model(model, &hub).await?;
        let at = |name: &str| name.split('/').fold(dir.clone(), |p, part| p.join(part));
        let onnx = read(&at(model.model_file)).await?;
        let mut external_data = Vec::new();
        for name in model.additional_files {
            let bytes = read(&at(name)).await?;
            let file = name.rsplit('/').next().unwrap_or(name).to_owned();
            external_data.push((file, bytes));
        }
        let special = at("special_tokens_map.json");
        let files = OnnxModelFiles {
            onnx,
            external_data,
            tokenizer: read(&at("tokenizer.json")).await?,
            config: read(&at("config.json")).await?,
            special_tokens_map: if special.exists() {
                read(&special).await?
            } else {
                b"{}".to_vec()
            },
            tokenizer_config: read(&at("tokenizer_config.json")).await?,
        };
        let pooling = match model.post_process {
            FastEmbedPostProcess::ClsNormalized => fastembed::Pooling::Cls,
            FastEmbedPostProcess::Mean | FastEmbedPostProcess::MeanNormalized => {
                fastembed::Pooling::Mean
            }
        };
        let options = OnnxOptions {
            max_length: config.max_length,
            threads: config.threads,
            providers: config.providers.clone(),
        };
        let factory = OnnxEncoder::factory(Arc::new(files), pooling, FIRST_OUTPUT, options);
        let post_process = model.post_process;
        let pool = tokio::task::spawn_blocking(move || EncoderPool::new(factory))
            .await
            .map_err(|e| Error::Config(format!("loading the model failed: {e}")))??;
        Ok(Self { config, post_process, pool })
    }

    /// Uses `factory` as the model runtime (for custom runtimes and tests):
    /// it returns pooled rows, which get the post-processing of the model
    /// family of `config.model_name`.
    pub fn with_encoder(config: FastEmbedConfig, factory: EncoderFactory) -> Result<Self> {
        let post_process = find_model(&config.model_name)?.post_process;
        Ok(Self { config, post_process, pool: EncoderPool::new(factory)? })
    }

    /// The settings.
    pub fn config(&self) -> &FastEmbedConfig {
        &self.config
    }

    async fn embed(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        let mut rows =
            self.pool.run(texts, self.config.batch_size, self.config.parallel, None).await?;
        if self.post_process != FastEmbedPostProcess::Mean {
            rows.iter_mut().for_each(|row| normalize(row));
        }
        Ok(rows)
    }
}

#[async_trait]
impl Embeddings for FastEmbedEmbeddings {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        // `passage_embed` and `embed` are the same call for these models.
        match self.config.doc_embed_type {
            DocEmbedType::Passage | DocEmbedType::Default => self.embed(texts.to_vec()).await,
        }
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        // `query_embed` runs `embed` on the one query.
        self.embed(vec![text.to_owned()])
            .await?
            .pop()
            .ok_or_else(|| Error::Parse("fastembed returned no vector".into()))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod download_tests {
    use super::super::hf_hub::tests::{SHA, hub_server, temp_dir};
    use super::*;

    #[tokio::test]
    async fn download_model_snapshot_metadata_and_legacy_copy() {
        let model = find_model("BAAI/bge-small-en").unwrap();
        let server = hub_server(
            "Qdrant/bge-small-en",
            &[
                ("model_optimized.onnx", "onnx"),
                ("config.json", "{}"),
                ("tokenizer.json", "{\"t\": 1}"),
                ("tokenizer_config.json", "{}"),
                ("README.md", "readme"),
            ],
        )
        .await;
        let dir = temp_dir();
        let mut hub = HubDownloader::new(dir.clone(), server.uri()).unwrap();
        hub.local_files_only = false;
        let path = download_model(model, &hub).await.unwrap();
        let storage = dir.join("models--Qdrant--bge-small-en");
        assert_eq!(path, storage.join("snapshots").join(SHA));
        assert!(path.join("model_optimized.onnx").exists() && !path.join("README.md").exists());
        let sep = if cfg!(windows) { "\\\\" } else { "/" };
        let metadata = std::fs::read_to_string(storage.join(METADATA_FILE)).unwrap();
        assert!(
            metadata.contains(&format!(
                "\"snapshots{sep}{SHA}{sep}model_optimized.onnx\": {{\"size\": 4, \"blob_id\": \"etagmodel_optimized_onnx\"}}"
            )),
            "{metadata}"
        );
        // Again: the verified cache, no further download (GET mocks expect one).
        assert_eq!(download_model(model, &hub).await.unwrap(), path);
        // Offline: from the cache.
        let mut offline = hub.clone();
        offline.local_files_only = true;
        assert_eq!(download_model(model, &offline).await.unwrap(), path);

        // A model only an older version cached from Google Cloud Storage.
        let legacy = temp_dir();
        std::fs::create_dir_all(legacy.join("fast-bge-small-en")).unwrap();
        std::fs::write(legacy.join("fast-bge-small-en").join("model_optimized.onnx"), b"x")
            .unwrap();
        let mut offline = HubDownloader::new(legacy.clone(), "http://127.0.0.1:9".into()).unwrap();
        offline.local_files_only = true;
        assert_eq!(
            download_model(model, &offline).await.unwrap(),
            legacy.join("fast-bge-small-en")
        );
        let other = find_model("BAAI/bge-large-en-v1.5").unwrap();
        let error = download_model(other, &offline).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Could not load model BAAI/bge-large-en-v1.5 from any source.")
        );
        let _ = std::fs::remove_dir_all(dir);
        let _ = std::fs::remove_dir_all(legacy);
    }
}
