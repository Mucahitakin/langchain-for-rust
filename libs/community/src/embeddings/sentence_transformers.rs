//! Local sentence-transformers embeddings (langchain-huggingface
//! `HuggingFaceEmbeddings`).
//!
//! The model runs as sentence-transformers' ONNX backend
//! (`model_kwargs={"backend": "onnx"}`) runs it: the repository's ONNX
//! export (`onnx/model.onnx`, or `model_kwargs["file_name"]`) on ONNX
//! Runtime, then the modules of `modules.json` (`Pooling`, `Normalize`), the
//! prompts of `config_sentence_transformers.json` and the `encode` options
//! `batch_size`, `normalize_embeddings`, `prompt`, `prompt_name` and
//! `truncate_dim`.
//!
//! ONNX Runtime is loaded at run time: set `ORT_DYLIB_PATH` to the
//! `onnxruntime` shared library.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::embeddings::Embeddings;
use langchain_core::{Error, Result};
use serde_json::{Map, Value};

use super::local::{
    EncoderFactory, EncoderPool, HubDownloader, LAST_HIDDEN_STATE, OnnxEncoder, OnnxModelFiles,
    OnnxOptions, hub_endpoint, normalize, read,
};

/// Settings of [`HuggingFaceEmbeddings`], with Python's defaults.
#[derive(Debug, Clone)]
pub struct HuggingFaceEmbeddingsConfig {
    /// Model repository or local directory (`model_name`), default
    /// `sentence-transformers/all-mpnet-base-v2`.
    pub model_name: String,
    /// Where models are cached (`cache_folder`); `None`:
    /// `SENTENCE_TRANSFORMERS_HOME`, else the Hugging Face hub cache.
    pub cache_folder: Option<PathBuf>,
    /// Model options (`model_kwargs`). Read here: `revision`,
    /// `local_files_only`, `file_name` (the ONNX file,
    /// default `onnx/model.onnx`) and `backend` (only `onnx` runs).
    pub model_kwargs: Map<String, Value>,
    /// `encode` options of documents (`encode_kwargs`).
    pub encode_kwargs: Map<String, Value>,
    /// `encode` options of queries (`query_encode_kwargs`); when empty
    /// `encode_kwargs` apply.
    pub query_encode_kwargs: Map<String, Value>,
    /// Encode with several workers (`multi_process`), one per CPU core.
    pub multi_process: bool,
    /// Show sentence-transformers' "Batches" progress bar on stderr
    /// (`show_progress`).
    pub show_progress: bool,
}

impl Default for HuggingFaceEmbeddingsConfig {
    fn default() -> Self {
        Self {
            model_name: "sentence-transformers/all-mpnet-base-v2".into(),
            cache_folder: None,
            model_kwargs: Map::new(),
            encode_kwargs: Map::new(),
            query_encode_kwargs: Map::new(),
            multi_process: false,
            show_progress: false,
        }
    }
}

/// What the model's sentence-transformers configuration says.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SentenceTransformerSpec {
    /// `pooling_mode_cls_token` (otherwise mean pooling).
    pub cls_pooling: bool,
    /// A `Normalize` module follows pooling.
    pub normalize_module: bool,
    /// `do_lower_case` of `sentence_bert_config.json`.
    pub do_lower_case: bool,
    /// `max_seq_length` of `sentence_bert_config.json`.
    pub max_seq_length: Option<usize>,
    /// `prompts` of `config_sentence_transformers.json`.
    pub prompts: BTreeMap<String, String>,
    /// `default_prompt_name` of `config_sentence_transformers.json`.
    pub default_prompt_name: Option<String>,
}

impl SentenceTransformerSpec {
    /// Reads the parsed `modules.json`, the pooling `config.json`,
    /// `sentence_bert_config.json` and `config_sentence_transformers.json`.
    pub fn from_configs(
        modules: Option<&Value>,
        pooling: Option<&Value>,
        sentence_bert: Option<&Value>,
        st_config: Option<&Value>,
    ) -> Result<Self> {
        let mut spec = Self::default();
        let types: Vec<&str> = modules
            .and_then(Value::as_array)
            .map(|m| m.iter().filter_map(|m| m.get("type").and_then(Value::as_str)).collect())
            .unwrap_or_default();
        for kind in &types {
            let short = kind.rsplit('.').next().unwrap_or(kind);
            if !matches!(short, "Transformer" | "Pooling" | "Normalize") {
                return Err(Error::Config(format!(
                    "the sentence-transformers module {kind} is not supported"
                )));
            }
        }
        spec.normalize_module = types.iter().any(|t| t.ends_with("Normalize"));
        let flag = |key: &str| pooling.and_then(|p| p.get(key)).and_then(Value::as_bool);
        if let Some(pooling) = pooling {
            let cls = flag("pooling_mode_cls_token").unwrap_or(false);
            let mean = flag("pooling_mode_mean_tokens").unwrap_or(false);
            for other in [
                "pooling_mode_max_tokens",
                "pooling_mode_mean_sqrt_len_tokens",
                "pooling_mode_weightedmean_tokens",
                "pooling_mode_lasttoken",
            ] {
                if flag(other).unwrap_or(false) {
                    return Err(Error::Config(format!(
                        "the pooling mode {other} is not supported"
                    )));
                }
            }
            if cls && mean {
                return Err(Error::Config(
                    "concatenated CLS and mean pooling is not supported".into(),
                ));
            }
            if pooling.get("include_prompt").and_then(Value::as_bool) == Some(false) {
                return Err(Error::Config(
                    "pooling with include_prompt=False is not supported".into(),
                ));
            }
            spec.cls_pooling = cls;
        }
        if let Some(sb) = sentence_bert {
            spec.do_lower_case = sb.get("do_lower_case").and_then(Value::as_bool).unwrap_or(false);
            spec.max_seq_length = sb
                .get("max_seq_length")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok());
        }
        if let Some(st) = st_config {
            if let Some(prompts) = st.get("prompts").and_then(Value::as_object) {
                spec.prompts = prompts
                    .iter()
                    .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_owned())))
                    .collect();
            }
            spec.default_prompt_name =
                st.get("default_prompt_name").and_then(Value::as_str).map(str::to_owned);
        }
        Ok(spec)
    }
}

/// Local sentence-transformers embeddings.
#[derive(Debug)]
pub struct HuggingFaceEmbeddings {
    config: HuggingFaceEmbeddingsConfig,
    spec: SentenceTransformerSpec,
    pool: EncoderPool,
}

/// sentence-transformers' default cache: `SENTENCE_TRANSFORMERS_HOME`, else
/// `HF_HUB_CACHE`, `HF_HOME/hub` or `~/.cache/huggingface/hub`.
pub fn default_cache_folder() -> PathBuf {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    env("SENTENCE_TRANSFORMERS_HOME")
        .or_else(|| env("HF_HUB_CACHE"))
        .or_else(|| env("HF_HOME").map(|h| h.join("hub")))
        .unwrap_or_else(|| {
            env("HOME")
                .or_else(|| env("USERPROFILE"))
                .unwrap_or_default()
                .join(".cache")
                .join("huggingface")
                .join("hub")
        })
}

enum Source {
    Dir(PathBuf),
    Hub(HubDownloader, String),
}

impl Source {
    async fn get(&self, name: &str) -> Result<Option<Vec<u8>>> {
        match self {
            Self::Dir(dir) => {
                let path: PathBuf = name.split('/').fold(dir.clone(), |p, part| p.join(part));
                if tokio::fs::try_exists(&path).await.unwrap_or(false) {
                    read(&path).await.map(Some)
                } else {
                    Ok(None)
                }
            }
            Self::Hub(hub, repo) => match hub.file(repo, name).await? {
                Some(path) => read(&path).await.map(Some),
                None => Ok(None),
            },
        }
    }

    async fn json(&self, name: &str) -> Result<Option<Value>> {
        self.get(name)
            .await?
            .map(|b| serde_json::from_slice(&b).map_err(|e| Error::Parse(format!("{name}: {e}"))))
            .transpose()
    }

    async fn required(&self, name: &str) -> Result<Vec<u8>> {
        self.get(name).await?.ok_or_else(|| Error::Config(format!("the model has no {name}")))
    }
}

impl HuggingFaceEmbeddings {
    /// Downloads the model when it is not cached and loads it, as Python's
    /// constructor builds the `SentenceTransformer`.
    pub async fn new(config: HuggingFaceEmbeddingsConfig) -> Result<Self> {
        if let Some(backend) = config.model_kwargs.get("backend").and_then(Value::as_str)
            && backend != "onnx"
            && backend != "torch"
            && backend != "ipex"
        {
            return Err(Error::Config(format!("the backend {backend} is not supported")));
        }
        let local = Path::new(&config.model_name);
        let source = if local.is_dir() {
            Source::Dir(local.to_path_buf())
        } else {
            let cache = config.cache_folder.clone().unwrap_or_else(default_cache_folder);
            let mut hub = HubDownloader::new(cache, hub_endpoint())?;
            // `SentenceTransformer(revision=..., local_files_only=...)`.
            if let Some(revision) = config.model_kwargs.get("revision").and_then(Value::as_str) {
                hub.revision = revision.to_owned();
            }
            if config.model_kwargs.get("local_files_only").and_then(Value::as_bool) == Some(true) {
                hub.local_files_only = true;
            }
            Source::Hub(hub, config.model_name.clone())
        };
        let modules = source.json("modules.json").await?;
        let module_path = |suffix: &str| -> Option<String> {
            modules.as_ref()?.as_array()?.iter().find_map(|m| {
                let kind = m.get("type")?.as_str()?;
                kind.ends_with(suffix).then(|| m.get("path")?.as_str().map(str::to_owned))?
            })
        };
        let pooling = match module_path("Pooling") {
            Some(path) => source.json(&format!("{path}/config.json")).await?,
            None => None,
        };
        let sentence_bert = source.json("sentence_bert_config.json").await?;
        let st_config = source.json("config_sentence_transformers.json").await?;
        let spec = SentenceTransformerSpec::from_configs(
            modules.as_ref(),
            pooling.as_ref(),
            sentence_bert.as_ref(),
            st_config.as_ref(),
        )?;
        let file_name = config.model_kwargs.get("file_name").and_then(Value::as_str).map_or_else(
            || "onnx/model.onnx".to_owned(),
            |f| {
                if f.contains('/') { f.to_owned() } else { format!("onnx/{f}") }
            },
        );
        let onnx = source.required(&file_name).await?;
        let mut external_data = Vec::new();
        if let Some(data) = source.get(&format!("{file_name}_data")).await? {
            let name = file_name.rsplit('/').next().unwrap_or(&file_name);
            external_data.push((format!("{name}_data"), data));
        }
        let files = OnnxModelFiles {
            onnx,
            external_data,
            tokenizer: source.required("tokenizer.json").await?,
            config: source.required("config.json").await?,
            special_tokens_map: source
                .get("special_tokens_map.json")
                .await?
                .unwrap_or_else(|| b"{}".to_vec()),
            tokenizer_config: source.required("tokenizer_config.json").await?,
        };
        let pooling =
            if spec.cls_pooling { fastembed::Pooling::Cls } else { fastembed::Pooling::Mean };
        let options = OnnxOptions {
            max_length: spec.max_seq_length.unwrap_or(512),
            threads: None,
            providers: Vec::new(),
        };
        let factory = OnnxEncoder::factory(Arc::new(files), pooling, LAST_HIDDEN_STATE, options);
        let pool = tokio::task::spawn_blocking(move || EncoderPool::new(factory))
            .await
            .map_err(|e| Error::Config(format!("loading the model failed: {e}")))??;
        Ok(Self { config, spec, pool })
    }

    /// Uses `factory` as the transformer and pooling (for custom runtimes
    /// and tests) with the sentence-transformers configuration `spec`.
    pub fn with_encoder(
        config: HuggingFaceEmbeddingsConfig,
        spec: SentenceTransformerSpec,
        factory: EncoderFactory,
    ) -> Result<Self> {
        Ok(Self { config, spec, pool: EncoderPool::new(factory)? })
    }

    /// The settings.
    pub fn config(&self) -> &HuggingFaceEmbeddingsConfig {
        &self.config
    }

    /// `_embed`: newlines become spaces, then `SentenceTransformer.encode`.
    async fn embed(&self, texts: &[String], kwargs: &Map<String, Value>) -> Result<Vec<Vec<f32>>> {
        let texts: Vec<String> = texts.iter().map(|t| t.replace('\n', " ")).collect();
        self.encode(texts, kwargs).await
    }

    async fn encode(
        &self,
        texts: Vec<String>,
        kwargs: &Map<String, Value>,
    ) -> Result<Vec<Vec<f32>>> {
        let get = |k: &str| kwargs.get(k).filter(|v| !v.is_null());
        let batch_size = match get("batch_size") {
            Some(v) => v
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| Error::InvalidInput("batch_size must be an integer".into()))?,
            None => 32,
        };
        let mut prompt = get("prompt").and_then(Value::as_str).map(str::to_owned);
        if prompt.is_none() {
            if let Some(name) = get("prompt_name").and_then(Value::as_str) {
                prompt = Some(self.spec.prompts.get(name).cloned().ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "Prompt name '{name}' not found in the configured prompts dictionary \
                         with keys {:?}.",
                        self.spec.prompts.keys().collect::<Vec<_>>()
                    ))
                })?);
            } else if let Some(name) = &self.spec.default_prompt_name {
                prompt = self.spec.prompts.get(name).cloned();
            }
        }
        let texts: Vec<String> = texts
            .into_iter()
            .map(|t| {
                let t = match &prompt {
                    Some(p) => format!("{p}{t}"),
                    None => t,
                };
                if self.spec.do_lower_case { t.to_lowercase() } else { t }
            })
            .collect();
        let parallel = self.config.multi_process.then_some(0);
        // `encode(show_progress_bar=self.show_progress)`: a "Batches" bar;
        // the multi-process path passes no flag and draws none.
        let progress =
            (self.config.show_progress && !self.config.multi_process).then_some("Batches");
        let mut rows = self.pool.run(texts, batch_size, parallel, progress).await?;
        if self.spec.normalize_module {
            rows.iter_mut().for_each(|r| normalize(r));
        }
        if let Some(dim) = get("truncate_dim").and_then(Value::as_u64) {
            let dim = usize::try_from(dim).unwrap_or(usize::MAX);
            rows.iter_mut().for_each(|r| r.truncate(dim));
        }
        if get("normalize_embeddings").and_then(Value::as_bool).unwrap_or(false) {
            rows.iter_mut().for_each(|r| normalize(r));
        }
        Ok(rows)
    }
}

#[async_trait]
impl Embeddings for HuggingFaceEmbeddings {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed(texts, &self.config.encode_kwargs).await
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        let kwargs = if self.config.query_encode_kwargs.is_empty() {
            &self.config.encode_kwargs
        } else {
            &self.config.query_encode_kwargs
        };
        self.embed(&[text.to_owned()], kwargs)
            .await?
            .pop()
            .ok_or_else(|| Error::Parse("the model returned no vector".into()))
    }
}
