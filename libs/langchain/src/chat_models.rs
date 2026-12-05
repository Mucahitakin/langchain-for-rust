//! Choosing a chat model by name, as in `init_chat_model("openai:gpt-5")`.

use std::sync::Arc;

use langchain_core::{ChatModel, Error, Result};

/// A provider that [`init_chat_model`] knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    /// `openai`, key from `OPENAI_API_KEY`.
    OpenAi,
    /// `anthropic`, key from `ANTHROPIC_API_KEY`.
    Anthropic,
    /// `cohere`, key from `CO_API_KEY` or `COHERE_API_KEY`.
    Cohere,
    /// `ollama`, served on this machine.
    Ollama,
    /// `google_genai` (or `google-genai`, `google`), key from `GOOGLE_API_KEY`.
    GoogleGenAi,
    /// `google_vertexai` (or `google-vertexai`, `vertexai`, `vertex_ai`):
    /// Gemini on Vertex AI with Application Default Credentials
    /// (`GOOGLE_APPLICATION_CREDENTIALS`, the gcloud login, or the metadata
    /// server), the project from `GOOGLE_CLOUD_PROJECT` and the location from
    /// `GOOGLE_CLOUD_LOCATION` (default `us-central1`).
    GoogleVertexAi,
    /// `mistralai` (or `mistral`), key from `MISTRAL_API_KEY`.
    MistralAi,
    /// `groq`, key from `GROQ_API_KEY`.
    Groq,
    /// `xai`, key from `XAI_API_KEY`.
    Xai,
    /// `deepseek`, key from `DEEPSEEK_API_KEY`.
    DeepSeek,
    /// `openrouter`, key from `OPENROUTER_API_KEY`.
    OpenRouter,
    /// `azure_openai` (or `azure-openai`, `azure`). The model name is the
    /// deployment name; the key comes from `AZURE_OPENAI_API_KEY`, the
    /// endpoint from `AZURE_OPENAI_ENDPOINT` (or
    /// `AZURE_OPENAI_API_INSTANCE_NAME`), and `AZURE_OPENAI_API_VERSION`
    /// selects the versioned API (the v1 API without it). Part of the
    /// `openai` feature.
    AzureOpenAi,
    /// `fireworks`, key from `FIREWORKS_API_KEY`. Part of `community`.
    Fireworks,
    /// `together` (or `togetherai`, `together_ai`), key from
    /// `TOGETHER_API_KEY`. Part of `community`.
    Together,
    /// `perplexity`, key from `PERPLEXITY_API_KEY`. Part of `community`.
    Perplexity,
    /// `deepinfra`, token from `DEEPINFRA_API_TOKEN`. Part of `community`.
    DeepInfra,
    /// `moonshot` (or `kimi`), international API, key from
    /// `MOONSHOT_API_KEY`. Part of `community`.
    Moonshot,
    /// `novita` (or `novitaai`), key from `NOVITA_API_KEY`. Part of `community`.
    Novita,
    /// `baseten`, key from `BASETEN_API_KEY`. Part of `community`.
    Baseten,
    /// `llamacpp` (or `llama_cpp`, `llama-cpp`): `llama-server` on this
    /// machine at port 8080, without a key. Part of `community`.
    LlamaCpp,
    /// `huggingface` (or `hugging_face`, `hf`): Inference Providers, token
    /// from `HF_TOKEN` (or `HUGGINGFACEHUB_API_TOKEN`). Model names may keep
    /// a `:provider` suffix. Part of `community`.
    HuggingFace,
    /// `ibm` (or `watsonx`): watsonx.ai with an IAM API key from
    /// `WATSONX_AI_APIKEY`, the service URL from `WATSONX_AI_SERVICE_URL` (or
    /// `WATSONX_AI_URL`) and the project from `WATSONX_AI_PROJECT_ID` (or the
    /// space from `WATSONX_AI_SPACE_ID`). Part of `community`.
    Ibm,
    /// `writer`, key from `WRITER_API_KEY`. Part of `community`.
    Writer,
    /// `replicate`, token from `REPLICATE_API_TOKEN`; the model is
    /// `owner/name` or `owner/name:version`. Part of `community`.
    Replicate,
}

impl Provider {
    /// Parses a provider name.
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name.trim().to_ascii_lowercase().as_str() {
            "openai" => Self::OpenAi,
            "anthropic" => Self::Anthropic,
            "cohere" => Self::Cohere,
            "ollama" => Self::Ollama,
            "google_genai" | "google-genai" | "google" | "gemini" => Self::GoogleGenAi,
            "google_vertexai" | "google-vertexai" | "vertexai" | "vertex_ai" | "vertex-ai" => {
                Self::GoogleVertexAi
            }
            "mistralai" | "mistral" => Self::MistralAi,
            "groq" => Self::Groq,
            "xai" => Self::Xai,
            "deepseek" => Self::DeepSeek,
            "openrouter" => Self::OpenRouter,
            "azure_openai" | "azure-openai" | "azure" => Self::AzureOpenAi,
            "fireworks" => Self::Fireworks,
            "together" | "togetherai" | "together_ai" | "together-ai" => Self::Together,
            "perplexity" => Self::Perplexity,
            "deepinfra" => Self::DeepInfra,
            "moonshot" | "kimi" => Self::Moonshot,
            "novita" | "novitaai" | "novita_ai" => Self::Novita,
            "baseten" => Self::Baseten,
            "llamacpp" | "llama_cpp" | "llama-cpp" => Self::LlamaCpp,
            "huggingface" | "hugging_face" | "hugging-face" | "hf" => Self::HuggingFace,
            "ibm" | "watsonx" | "ibm_watsonx" => Self::Ibm,
            "writer" => Self::Writer,
            "replicate" => Self::Replicate,
            _ => return None,
        })
    }

    /// Guesses the provider from a model name, as `claude-…` is Anthropic.
    pub fn infer(model: &str) -> Option<Self> {
        let model = model.to_ascii_lowercase();
        let starts = |prefixes: &[&str]| prefixes.iter().any(|p| model.starts_with(p));
        if starts(&["gpt-", "o1", "o3", "o4", "chatgpt", "text-davinci"]) {
            Some(Self::OpenAi)
        } else if starts(&["claude"]) {
            Some(Self::Anthropic)
        } else if starts(&["command"]) {
            Some(Self::Cohere)
        } else if starts(&["gemini"]) {
            Some(Self::GoogleGenAi)
        } else if starts(&["mistral", "codestral", "magistral", "pixtral", "ministral"]) {
            Some(Self::MistralAi)
        } else if starts(&["grok"]) {
            Some(Self::Xai)
        } else if starts(&["deepseek"]) {
            Some(Self::DeepSeek)
        } else {
            None
        }
    }

    /// The feature that compiles this provider in.
    pub fn feature(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Anthropic => "anthropic",
            Self::Cohere => "cohere",
            Self::Ollama => "ollama",
            Self::GoogleGenAi => "google-genai",
            Self::GoogleVertexAi => "google-vertexai",
            Self::MistralAi => "mistralai",
            Self::Groq => "groq",
            Self::Xai => "xai",
            Self::DeepSeek => "deepseek",
            Self::OpenRouter => "openrouter",
            Self::AzureOpenAi => "openai",
            Self::Fireworks
            | Self::Together
            | Self::Perplexity
            | Self::DeepInfra
            | Self::Moonshot
            | Self::Novita
            | Self::Baseten
            | Self::LlamaCpp
            | Self::HuggingFace
            | Self::Ibm
            | Self::Writer
            | Self::Replicate => "community",
        }
    }
}

/// Splits `"provider:model"`, or infers the provider of a bare model name.
pub fn parse_model_name(name: &str) -> Result<(Provider, String)> {
    let name = name.trim();
    if let Some((provider, model)) = name.split_once(':')
        && let Some(provider) = Provider::parse(provider)
    {
        let model = model.trim();
        if model.is_empty() {
            return Err(Error::InvalidInput(format!("no model named in {name:?}")));
        }
        return Ok((provider, model.to_owned()));
    }
    if name.is_empty() {
        return Err(Error::InvalidInput("the model name is empty".into()));
    }
    Provider::infer(name).map(|provider| (provider, name.to_owned())).ok_or_else(|| {
        Error::InvalidInput(format!(
            "cannot tell the provider of {name:?}; write it as \"provider:model\""
        ))
    })
}

/// Creates a chat model from `"provider:model"`, such as
/// `"anthropic:claude-sonnet-5-5"` or `"ollama:llama3"`. A bare model name
/// works when its provider is clear from it, as with `"gpt-5"`.
///
/// Keys come from the provider's environment variable (see [`Provider`]).
/// The provider must be compiled in with its feature; otherwise this returns
/// [`Error::Config`] naming the feature.
pub fn init_chat_model(name: &str) -> Result<Arc<dyn ChatModel>> {
    let (provider, model) = parse_model_name(name)?;
    build(provider, model)
}

#[allow(unreachable_code, unused_variables)]
fn build(provider: Provider, model: String) -> Result<Arc<dyn ChatModel>> {
    match provider {
        #[cfg(feature = "openai")]
        Provider::OpenAi => return Ok(Arc::new(langchain_openai::ChatOpenAi::from_env(model)?)),
        #[cfg(feature = "anthropic")]
        Provider::Anthropic => {
            return Ok(Arc::new(langchain_anthropic::ChatAnthropic::from_env(model)?));
        }
        #[cfg(feature = "cohere")]
        Provider::Cohere => return Ok(Arc::new(langchain_cohere::ChatCohere::from_env(model)?)),
        #[cfg(feature = "ollama")]
        Provider::Ollama => return Ok(Arc::new(langchain_ollama::ChatOllama::new(model)?)),
        #[cfg(feature = "google-genai")]
        Provider::GoogleGenAi => {
            return Ok(Arc::new(langchain_google_genai::ChatGoogleGenerativeAi::from_env(model)?));
        }
        #[cfg(feature = "google-vertexai")]
        Provider::GoogleVertexAi => {
            return Ok(Arc::new(langchain_google_vertexai::ChatVertexAi::from_env(model)?));
        }
        #[cfg(feature = "mistralai")]
        Provider::MistralAi => {
            return Ok(Arc::new(langchain_mistralai::ChatMistralAi::from_env(model)?));
        }
        #[cfg(feature = "groq")]
        Provider::Groq => return Ok(Arc::new(langchain_groq::ChatGroq::from_env(model)?)),
        #[cfg(feature = "xai")]
        Provider::Xai => return Ok(Arc::new(langchain_xai::ChatXai::from_env(model)?)),
        #[cfg(feature = "deepseek")]
        Provider::DeepSeek => {
            return Ok(Arc::new(langchain_deepseek::ChatDeepSeek::from_env(model)?));
        }
        #[cfg(feature = "openrouter")]
        Provider::OpenRouter => {
            return Ok(Arc::new(langchain_openrouter::ChatOpenRouter::from_env(model)?));
        }
        #[cfg(feature = "openai")]
        Provider::AzureOpenAi => {
            return Ok(Arc::new(langchain_openai::AzureChatOpenAi::from_env(model)?));
        }
        #[cfg(feature = "community")]
        Provider::Fireworks => {
            use langchain_community::chat_models::ChatFireworks;
            return Ok(Arc::new(ChatFireworks::from_env(model)?));
        }
        #[cfg(feature = "community")]
        Provider::Together => {
            use langchain_community::chat_models::ChatTogetherAi;
            return Ok(Arc::new(ChatTogetherAi::from_env(model)?));
        }
        #[cfg(feature = "community")]
        Provider::Perplexity => {
            use langchain_community::chat_models::ChatPerplexity;
            return Ok(Arc::new(ChatPerplexity::from_env(model)?));
        }
        #[cfg(feature = "community")]
        Provider::DeepInfra => {
            use langchain_community::chat_models::ChatDeepInfra;
            return Ok(Arc::new(ChatDeepInfra::from_env(model)?));
        }
        #[cfg(feature = "community")]
        Provider::Moonshot => {
            use langchain_community::chat_models::ChatMoonshot;
            return Ok(Arc::new(ChatMoonshot::from_env(model)?));
        }
        #[cfg(feature = "community")]
        Provider::Novita => {
            use langchain_community::chat_models::ChatNovitaAi;
            return Ok(Arc::new(ChatNovitaAi::from_env(model)?));
        }
        #[cfg(feature = "community")]
        Provider::Baseten => {
            use langchain_community::chat_models::ChatBaseten;
            return Ok(Arc::new(ChatBaseten::from_env(model)?));
        }
        #[cfg(feature = "community")]
        Provider::LlamaCpp => {
            use langchain_community::chat_models::ChatLlamaCpp;
            return Ok(Arc::new(ChatLlamaCpp::new(model)?));
        }
        #[cfg(feature = "community")]
        Provider::HuggingFace => {
            use langchain_community::chat_models::ChatHuggingFace;
            return Ok(Arc::new(ChatHuggingFace::from_env(model)?));
        }
        #[cfg(feature = "community")]
        Provider::Ibm => {
            use langchain_community::chat_models::ChatWatsonx;
            return Ok(Arc::new(ChatWatsonx::from_env(model)?));
        }
        #[cfg(feature = "community")]
        Provider::Writer => {
            use langchain_community::chat_models::ChatWriter;
            return Ok(Arc::new(ChatWriter::from_env(model)?));
        }
        #[cfg(feature = "community")]
        Provider::Replicate => {
            use langchain_community::chat_models::Replicate;
            return Ok(Arc::new(Replicate::from_env(model)?));
        }
        #[allow(unreachable_patterns)]
        _ => {}
    }
    Err(Error::Config(format!(
        "the {provider:?} provider is not compiled in; enable the `{}` feature of langchain",
        provider.feature()
    )))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn parses_and_infers_providers() {
        assert_eq!(
            parse_model_name("anthropic:claude-x").unwrap(),
            (Provider::Anthropic, "claude-x".into())
        );
        assert_eq!(parse_model_name("google_genai:g").unwrap().0, Provider::GoogleGenAi);
        assert_eq!(parse_model_name("gpt-5").unwrap().0, Provider::OpenAi);
        assert_eq!(parse_model_name("claude-opus").unwrap().0, Provider::Anthropic);
        assert_eq!(parse_model_name("mistral-large").unwrap().0, Provider::MistralAi);
        // An unknown prefix is part of the model name, as in "llama3:8b".
        assert!(parse_model_name("llama3:8b").is_err());
        assert_eq!(parse_model_name("ollama:llama3:8b").unwrap().1, "llama3:8b");
        assert!(parse_model_name("openai:").is_err());
        assert!(parse_model_name("  ").is_err());
    }

    #[test]
    fn parses_the_openai_compatible_providers() {
        for (name, provider, feature) in [
            ("groq:llama-3.3-70b-versatile", Provider::Groq, "groq"),
            ("xai:grok-4", Provider::Xai, "xai"),
            ("deepseek:deepseek-chat", Provider::DeepSeek, "deepseek"),
            ("openrouter:openai/gpt-4o", Provider::OpenRouter, "openrouter"),
            ("azure_openai:my-deployment", Provider::AzureOpenAi, "openai"),
            ("Azure:my-deployment", Provider::AzureOpenAi, "openai"),
        ] {
            let (parsed, _) = parse_model_name(name).unwrap();
            assert_eq!(parsed, provider, "{name}");
            assert_eq!(parsed.feature(), feature);
        }
        // OpenRouter model names keep their own colons, as in `:free`.
        let (_, model) = parse_model_name("openrouter:meta-llama/llama-3-8b:free").unwrap();
        assert_eq!(model, "meta-llama/llama-3-8b:free");
        assert_eq!(parse_model_name("grok-4").unwrap().0, Provider::Xai);
        assert_eq!(parse_model_name("deepseek-reasoner").unwrap().0, Provider::DeepSeek);
    }

    /// Building needs keys from the environment, which tests cannot set
    /// safely; without them, the error names the missing variable.
    #[allow(dead_code)]
    fn builds_or_names_the_variable(name: &str, provider: &str, variable: &str) {
        match init_chat_model(name) {
            Ok(model) => assert_eq!(model.provider(), provider),
            Err(error) => {
                assert!(matches!(&error, Error::Config(m) if m.contains(variable)), "{error}");
            }
        }
    }

    #[test]
    fn parses_and_infers_cohere() {
        assert_eq!(parse_model_name("cohere:command-a-03-2025").unwrap().0, Provider::Cohere);
        assert_eq!(parse_model_name("command-r-plus").unwrap().0, Provider::Cohere);
        assert_eq!(parse_model_name("command-a-03-2025").unwrap().0.feature(), "cohere");
    }

    #[cfg(feature = "cohere")]
    #[test]
    fn builds_cohere() {
        builds_or_names_the_variable("cohere:command-a-03-2025", "cohere", "COHERE_API_KEY");
    }

    #[cfg(not(feature = "cohere"))]
    #[test]
    fn missing_cohere_feature_is_a_config_error() {
        let error = init_chat_model("command-a-03-2025").err().unwrap();
        assert!(matches!(error, Error::Config(ref m) if m.contains("`cohere`")), "{error}");
    }

    #[cfg(feature = "groq")]
    #[test]
    fn builds_groq() {
        builds_or_names_the_variable("groq:m", "groq", "GROQ_API_KEY");
    }

    #[cfg(feature = "xai")]
    #[test]
    fn builds_xai() {
        builds_or_names_the_variable("xai:grok-4", "xai", "XAI_API_KEY");
    }

    #[cfg(feature = "deepseek")]
    #[test]
    fn builds_deepseek() {
        builds_or_names_the_variable("deepseek:deepseek-chat", "deepseek", "DEEPSEEK_API_KEY");
    }

    #[cfg(feature = "openrouter")]
    #[test]
    fn builds_openrouter() {
        builds_or_names_the_variable(
            "openrouter:openai/gpt-4o",
            "openrouter",
            "OPENROUTER_API_KEY",
        );
    }

    #[cfg(feature = "openai")]
    #[test]
    fn builds_azure_openai() {
        builds_or_names_the_variable("azure_openai:dep", "azure_openai", "AZURE_OPENAI_");
    }

    #[cfg(not(feature = "groq"))]
    #[test]
    fn missing_groq_feature_is_a_config_error() {
        let error = init_chat_model("groq:m").err().unwrap();
        assert!(matches!(error, Error::Config(ref m) if m.contains("`groq`")), "{error}");
    }

    #[test]
    fn parses_the_community_providers() {
        for (name, provider) in [
            ("fireworks:accounts/fireworks/models/llama-v3p1-8b-instruct", Provider::Fireworks),
            ("together:meta-llama/Llama-3.3-70B-Instruct-Turbo", Provider::Together),
            ("togetherai:m", Provider::Together),
            ("together_ai:m", Provider::Together),
            ("perplexity:sonar", Provider::Perplexity),
            ("deepinfra:meta-llama/Meta-Llama-3.1-8B-Instruct", Provider::DeepInfra),
            ("moonshot:kimi-k2-0905-preview", Provider::Moonshot),
            ("novita:meta-llama/llama-3.1-8b-instruct", Provider::Novita),
            ("baseten:deepseek-ai/DeepSeek-V3.1", Provider::Baseten),
            ("llamacpp:local", Provider::LlamaCpp),
            ("llama_cpp:local", Provider::LlamaCpp),
        ] {
            let (parsed, _) = parse_model_name(name).unwrap();
            assert_eq!(parsed, provider, "{name}");
            assert_eq!(parsed.feature(), "community");
        }
        // Model names keep their own colons.
        assert_eq!(parse_model_name("llamacpp:qwen3:8b").unwrap().1, "qwen3:8b");
    }

    #[test]
    fn parses_the_last_batch_of_providers() {
        for (name, provider, feature) in [
            ("google_vertexai:gemini-2.5-flash", Provider::GoogleVertexAi, "google-vertexai"),
            ("vertexai:gemini-2.5-flash", Provider::GoogleVertexAi, "google-vertexai"),
            ("vertex-ai:gemini-2.5-flash", Provider::GoogleVertexAi, "google-vertexai"),
            ("huggingface:meta-llama/Llama-3.1-8B-Instruct", Provider::HuggingFace, "community"),
            ("hf:m", Provider::HuggingFace, "community"),
            ("ibm:ibm/granite-3-8b-instruct", Provider::Ibm, "community"),
            ("watsonx:ibm/granite-3-8b-instruct", Provider::Ibm, "community"),
            ("writer:palmyra-x5", Provider::Writer, "community"),
            ("replicate:meta/meta-llama-3-8b-instruct", Provider::Replicate, "community"),
        ] {
            let (parsed, _) = parse_model_name(name).unwrap();
            assert_eq!(parsed, provider, "{name}");
            assert_eq!(parsed.feature(), feature, "{name}");
        }
        // Provider suffixes and versions stay part of the model name.
        assert_eq!(
            parse_model_name("huggingface:openai/gpt-oss-120b:cerebras").unwrap().1,
            "openai/gpt-oss-120b:cerebras"
        );
        assert_eq!(parse_model_name("replicate:a/b:0123abcd").unwrap().1, "a/b:0123abcd");
        // A bare Gemini name still means the Developer API.
        assert_eq!(parse_model_name("gemini-2.5-flash").unwrap().0, Provider::GoogleGenAi);
    }

    #[cfg(feature = "community")]
    #[test]
    fn builds_the_last_community_providers() {
        for (name, provider, variable) in [
            ("huggingface:m/x", "huggingface", "HF_TOKEN"),
            ("writer:palmyra-x5", "writer", "WRITER_API_KEY"),
            ("replicate:meta/m", "replicate", "REPLICATE_API_TOKEN"),
            ("ibm:ibm/granite", "ibm", "WATSONX_AI_"),
        ] {
            builds_or_names_the_variable(name, provider, variable);
        }
    }

    #[cfg(not(feature = "google-vertexai"))]
    #[test]
    fn missing_vertexai_feature_is_a_config_error() {
        let error = init_chat_model("vertexai:gemini-2.5-flash").err().unwrap();
        assert!(
            matches!(error, Error::Config(ref m) if m.contains("`google-vertexai`")),
            "{error}"
        );
    }

    #[cfg(feature = "community")]
    #[test]
    fn builds_the_community_providers() {
        for (name, provider, variable) in [
            ("fireworks:m", "fireworks", "FIREWORKS_API_KEY"),
            ("together:m", "together", "TOGETHER_API_KEY"),
            ("perplexity:sonar", "perplexity", "PERPLEXITY_API_KEY"),
            ("deepinfra:m", "deepinfra", "DEEPINFRA_API_TOKEN"),
            ("moonshot:m", "moonshot", "MOONSHOT_API_KEY"),
            ("novita:m", "novita", "NOVITA_API_KEY"),
            ("baseten:m", "baseten", "BASETEN_API_KEY"),
        ] {
            builds_or_names_the_variable(name, provider, variable);
        }
        let model = init_chat_model("llama_cpp:local").unwrap();
        assert_eq!(model.provider(), "llamacpp");
        assert_eq!(model.model_name(), "local");
    }

    #[cfg(not(feature = "community"))]
    #[test]
    fn missing_community_feature_is_a_config_error() {
        let error = init_chat_model("perplexity:sonar").err().unwrap();
        assert!(matches!(error, Error::Config(ref m) if m.contains("`community`")), "{error}");
    }

    #[cfg(feature = "ollama")]
    #[test]
    fn builds_ollama_without_keys() {
        let model = init_chat_model("ollama:llama3").unwrap();
        assert_eq!(model.provider(), "ollama");
    }

    #[cfg(not(feature = "openai"))]
    #[test]
    fn missing_feature_is_a_config_error() {
        let error = init_chat_model("openai:gpt-5").err().unwrap();
        assert!(matches!(error, Error::Config(ref m) if m.contains("`openai`")), "{error}");
    }
}
