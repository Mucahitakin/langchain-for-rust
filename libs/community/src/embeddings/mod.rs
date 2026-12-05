//! Embeddings, one module per integration. Each module is behind the feature
//! of the same name.

#[cfg(feature = "deepinfra")]
pub mod deepinfra;
#[cfg(feature = "fireworks")]
pub mod fireworks;
#[cfg(feature = "huggingface")]
pub mod huggingface;
#[cfg(feature = "ibm")]
pub mod ibm;
#[cfg(feature = "jina")]
pub mod jina;
#[cfg(feature = "llamacpp")]
pub mod llamacpp;
#[cfg(feature = "together")]
pub mod together;
#[cfg(feature = "voyageai")]
pub mod voyageai;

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
#[cfg(feature = "together")]
pub use together::TogetherAiEmbeddings;
#[cfg(feature = "voyageai")]
pub use voyageai::VoyageEmbeddings;
