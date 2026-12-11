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
        let repo = model.hf_repo;
        let onnx = read(&hub.required(repo, model.model_file).await?).await?;
        let mut external_data = Vec::new();
        for name in model.additional_files {
            let bytes = read(&hub.required(repo, name).await?).await?;
            let file = name.rsplit('/').next().unwrap_or(name).to_owned();
            external_data.push((file, bytes));
        }
        let optional = |name: &'static str| {
            let hub = hub.clone();
            async move {
                match hub.file(repo, name).await? {
                    Some(path) => read(&path).await,
                    None => Ok(b"{}".to_vec()),
                }
            }
        };
        let files = OnnxModelFiles {
            onnx,
            external_data,
            tokenizer: read(&hub.required(repo, "tokenizer.json").await?).await?,
            config: read(&hub.required(repo, "config.json").await?).await?,
            special_tokens_map: optional("special_tokens_map.json").await?,
            tokenizer_config: read(&hub.required(repo, "tokenizer_config.json").await?).await?,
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
        let mut rows = self.pool.run(texts, self.config.batch_size, self.config.parallel).await?;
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
