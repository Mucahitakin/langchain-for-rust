//! Chat models, one module per integration. Each module is behind the
//! feature of the same name.

#[cfg(feature = "baseten")]
pub mod baseten;
#[cfg(feature = "deepinfra")]
pub mod deepinfra;
#[cfg(feature = "fireworks")]
pub mod fireworks;
#[cfg(feature = "huggingface")]
pub mod huggingface;
#[cfg(feature = "ibm")]
pub mod ibm;
#[cfg(feature = "llamacpp")]
pub mod llamacpp;
#[cfg(feature = "moonshot")]
pub mod moonshot;
#[cfg(feature = "novita")]
pub mod novita;
#[cfg(feature = "perplexity")]
pub mod perplexity;
#[cfg(feature = "replicate")]
pub mod replicate;
#[cfg(feature = "together")]
pub mod together;
#[cfg(feature = "writer")]
pub mod writer;

#[cfg(feature = "baseten")]
pub use baseten::ChatBaseten;
#[cfg(feature = "deepinfra")]
pub use deepinfra::ChatDeepInfra;
#[cfg(feature = "fireworks")]
pub use fireworks::{ChatFireworks, with_prompt_cache_affinity};
#[cfg(feature = "huggingface")]
pub use huggingface::ChatHuggingFace;
#[cfg(feature = "ibm")]
pub use ibm::{ChatWatsonx, WatsonxAuth, WatsonxScope, service_url_from_env};
#[cfg(feature = "llamacpp")]
pub use llamacpp::ChatLlamaCpp;
#[cfg(feature = "moonshot")]
pub use moonshot::{ChatMoonshot, MoonshotRegion};
#[cfg(feature = "novita")]
pub use novita::ChatNovitaAi;
#[cfg(feature = "perplexity")]
pub use perplexity::ChatPerplexity;
#[cfg(feature = "replicate")]
pub use replicate::Replicate;
#[cfg(feature = "together")]
pub use together::ChatTogetherAi;
#[cfg(feature = "writer")]
pub use writer::ChatWriter;
