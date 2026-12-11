//! Embeddings, one module per integration. Each module is behind the feature
//! of the same name.

#[cfg(feature = "deepinfra")]
pub mod deepinfra;
#[cfg(feature = "fastembed")]
pub mod fastembed;
#[cfg(feature = "fireworks")]
pub mod fireworks;
#[cfg(feature = "fastembed")]
pub(crate) mod hf_hub;
#[cfg(feature = "huggingface")]
pub mod huggingface;
#[cfg(feature = "ibm")]
pub mod ibm;
#[cfg(feature = "jina")]
pub mod jina;
#[cfg(feature = "llamacpp")]
pub mod llamacpp;
#[cfg(feature = "fastembed")]
pub mod local;
#[cfg(feature = "sentence-transformers")]
pub mod sentence_transformers;
#[cfg(feature = "together")]
pub mod together;
#[cfg(feature = "fastembed")]
pub(crate) mod tqdm;
#[cfg(feature = "voyageai")]
pub mod voyageai;

#[cfg(feature = "fastembed")]
pub use self::fastembed::FastEmbedEmbeddings;
#[cfg(feature = "deepinfra")]
pub use deepinfra::DeepInfraEmbeddings;
#[cfg(feature = "fireworks")]
pub use fireworks::FireworksEmbeddings;
#[cfg(feature = "huggingface")]
pub use huggingface::HuggingFaceInferenceEmbeddings;
#[cfg(feature = "ibm")]
pub use ibm::WatsonxEmbeddings;
#[cfg(feature = "jina")]
pub use jina::JinaEmbeddings;
#[cfg(feature = "llamacpp")]
pub use llamacpp::LlamaCppEmbeddings;
#[cfg(feature = "fastembed")]
pub use local::{EncoderFactory, LocalTextEncoder};
#[cfg(feature = "sentence-transformers")]
pub use sentence_transformers::HuggingFaceEmbeddings;
#[cfg(feature = "together")]
pub use together::TogetherAiEmbeddings;
#[cfg(feature = "voyageai")]
pub use voyageai::VoyageEmbeddings;
