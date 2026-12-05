//! Audio transcribed by OpenAI, like `OpenAIWhisperAudio` of LangChain JS,
//! through `POST /v1/audio/transcriptions` (a `multipart/form-data` upload).

use std::fmt;
use std::path::PathBuf;

use async_trait::async_trait;
use futures::stream::{self, BoxStream};
use langchain_core::{BaseLoader, Document, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig, MultipartPart};
use serde::Deserialize;

use super::common::{DEFAULT_MAX_DOCUMENTS, extension, finish, read_file};

const PROVIDER: &str = "openai";
const ENDPOINT: &str = "https://api.openai.com/v1";
const KEY_VARIABLE: &str = "OPENAI_API_KEY";
/// The largest file the transcription API accepts.
pub const MAX_AUDIO_BYTES: u64 = 25 * 1024 * 1024;

/// Transcribes one audio file with OpenAI's transcription API into one
/// document: its text, with the metadata `source` (the path, or the name
/// given to audio in memory) and `model`.
///
/// The model is `whisper-1` by default; [`with_model`](Self::with_model)
/// picks another, such as `gpt-4o-transcribe`. Files larger than 25 MB, the
/// API's limit, are refused before they are read. The API knows the format
/// by the file name's extension (`mp3`, `mp4`, `mpeg`, `mpga`, `m4a`, `wav`,
/// `webm`, `ogg`, `flac`). The key comes from `OPENAI_API_KEY`; set
/// [`with_config`](Self::with_config) for a compatible server.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::OpenAIWhisperAudio;
/// use langchain_core::BaseLoader;
///
/// let loader = OpenAIWhisperAudio::new("meeting.mp3")?.with_language("en");
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct OpenAIWhisperAudio {
    http: HttpClient,
    audio: Audio,
    model: String,
    language: Option<String>,
    prompt: Option<String>,
    temperature: Option<f32>,
    max_documents: usize,
}

#[derive(Clone)]
enum Audio {
    File(PathBuf),
    Bytes { name: String, data: Vec<u8> },
}

impl fmt::Debug for OpenAIWhisperAudio {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAIWhisperAudio")
            .field("source", &self.source())
            .field("model", &self.model)
            .field("language", &self.language)
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
struct Transcription {
    text: String,
}

impl OpenAIWhisperAudio {
    /// Transcribes the file at `path` with the key in `OPENAI_API_KEY`.
    pub fn new(path: impl Into<PathBuf>) -> Result<Self> {
        let key = SecretString::from_env(KEY_VARIABLE)?;
        Self::with_config(path, HttpConfig::new(ENDPOINT), &key)
    }

    /// Uses another endpoint or limits (`config.base_url` is the API root,
    /// such as `https://api.openai.com/v1`) and `key`.
    pub fn with_config(
        path: impl Into<PathBuf>,
        config: HttpConfig,
        key: &SecretString,
    ) -> Result<Self> {
        Self::build(Audio::File(path.into()), config, key)
    }

    /// Transcribes audio in memory, sent as the file `name` (whose
    /// extension tells the API the format, such as `talk.mp3`). Audio larger
    /// than 25 MB is an error.
    pub fn from_bytes(
        name: &str,
        data: impl Into<Vec<u8>>,
        config: HttpConfig,
        key: &SecretString,
    ) -> Result<Self> {
        let data = data.into();
        if data.len() as u64 > MAX_AUDIO_BYTES {
            return Err(too_large());
        }
        Self::build(Audio::Bytes { name: name.to_owned(), data }, config, key)
    }

    fn build(audio: Audio, config: HttpConfig, key: &SecretString) -> Result<Self> {
        let http =
            HttpClient::new(PROVIDER, config)?.with_secret("authorization", "Bearer ", key)?;
        Ok(Self {
            http,
            audio,
            model: "whisper-1".to_owned(),
            language: None,
            prompt: None,
            temperature: None,
            max_documents: DEFAULT_MAX_DOCUMENTS,
        })
    }

    /// The transcription model (`whisper-1` by default).
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// The language of the audio as an ISO-639-1 code, such as `en`.
    #[must_use]
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Text that guides the style or vocabulary of the transcript.
    #[must_use]
    pub fn with_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt = Some(prompt.into());
        self
    }

    /// The sampling temperature, between 0 and 1.
    #[must_use]
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Returns at most `max` documents (10 000 by default; a file yields
    /// one).
    #[must_use]
    pub fn with_max_documents(mut self, max: usize) -> Self {
        self.max_documents = max;
        self
    }

    fn source(&self) -> String {
        match &self.audio {
            Audio::File(path) => path.display().to_string(),
            Audio::Bytes { name, .. } => name.clone(),
        }
    }

    async fn transcribe(&self) -> Result<Document> {
        let (name, data) = match &self.audio {
            Audio::File(path) => {
                let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
                if size > MAX_AUDIO_BYTES {
                    return Err(too_large());
                }
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "audio".to_owned());
                (name, read_file(path.clone(), MAX_AUDIO_BYTES, "audio file").await?)
            }
            Audio::Bytes { name, data } => (name.clone(), data.clone()),
        };
        let content_type = match extension(&name).map(str::to_ascii_lowercase).as_deref() {
            Some("mp3" | "mpeg" | "mpga") => "audio/mpeg",
            Some("mp4" | "m4a") => "audio/mp4",
            Some("wav") => "audio/wav",
            Some("webm") => "audio/webm",
            Some("ogg" | "oga") => "audio/ogg",
            Some("flac") => "audio/flac",
            _ => "application/octet-stream",
        };
        let mut parts = vec![
            MultipartPart::file("file", &name, content_type, data),
            MultipartPart::text("model", self.model.clone()),
            MultipartPart::text("response_format", "json"),
        ];
        if let Some(language) = &self.language {
            parts.push(MultipartPart::text("language", language.clone()));
        }
        if let Some(prompt) = &self.prompt {
            parts.push(MultipartPart::text("prompt", prompt.clone()));
        }
        if let Some(temperature) = self.temperature {
            parts.push(MultipartPart::text("temperature", temperature.to_string()));
        }
        let reply: Transcription =
            self.http.post_multipart("/audio/transcriptions", &parts).await?;
        Ok(Document::new(reply.text)
            .with_metadata("source", self.source())
            .with_metadata("model", self.model.clone()))
    }
}

fn too_large() -> Error {
    Error::LimitExceeded(format!(
        "the audio is larger than {MAX_AUDIO_BYTES} bytes, the limit of the transcription API"
    ))
}

#[async_trait]
impl BaseLoader for OpenAIWhisperAudio {
    async fn load(&self) -> Result<Vec<Document>> {
        langchain_core::document_loaders::collect(self.lazy_load()).await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        finish(stream::once(self.transcribe()), self.max_documents)
    }
}
