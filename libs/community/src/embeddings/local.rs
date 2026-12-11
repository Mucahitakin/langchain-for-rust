//! Shared machinery of the local embeddings ([`FastEmbedEmbeddings`] and
//! [`HuggingFaceEmbeddings`]): a pluggable batch encoder, the worker pool of
//! the `parallel` / `multi_process` options and Hugging Face Hub downloads.
//!
//! [`FastEmbedEmbeddings`]: super::FastEmbedEmbeddings
//! [`HuggingFaceEmbeddings`]: super::HuggingFaceEmbeddings

use std::path::Path;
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
        progress: Option<&'static str>,
    ) -> Result<Vec<Vec<f32>>> {
        let batch_size = batch_size.max(1);
        let batches: Vec<Vec<String>> = texts.chunks(batch_size).map(<[String]>::to_vec).collect();
        let bar = progress
            .map(|desc| Arc::new(Mutex::new(super::tqdm::Tqdm::new(desc, batches.len() as u64))));
        if texts.is_empty() {
            if let Some(bar) = &bar
                && let Ok(mut bar) = bar.lock()
            {
                bar.close();
            }
            return Ok(Vec::new());
        }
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
            let bar = bar.clone();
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
                        if let Some(bar) = &bar
                            && let Ok(mut bar) = bar.lock()
                        {
                            bar.update(1);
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
        if let Some(bar) = &bar
            && let Ok(mut bar) = bar.lock()
        {
            bar.close();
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

pub(crate) use super::hf_hub::HubDownloader;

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
#[cfg(feature = "sentence-transformers")]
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
