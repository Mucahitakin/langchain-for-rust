//! Audio transcribed by AssemblyAI, like the AssemblyAI loaders of
//! LangChain JS (`AudioTranscriptLoader`, `AudioTranscriptParagraphsLoader`,
//! `AudioTranscriptSentencesLoader` and `AudioSubtitleLoader`), over the
//! AssemblyAI API v2.
//!
//! Local audio is uploaded first (`POST /v2/upload`); then a transcript is
//! created (`POST /v2/transcript`) and checked (`GET /v2/transcript/{id}`)
//! with growing waits until it is `completed`. A transcript with the status
//! `error` ends the load with an [`Error::Provider`] carrying AssemblyAI's
//! message. The key comes from `ASSEMBLYAI_API_KEY`.

use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::{BaseLoader, Document, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde_json::{Map, Value};

use super::common::{DEFAULT_MAX_DOCUMENTS, Polling, finish, is_simple_id, poll, read_file};

const PROVIDER: &str = "assemblyai";
const ENDPOINT: &str = "https://api.assemblyai.com";
const KEY_VARIABLE: &str = "ASSEMBLYAI_API_KEY";
/// Largest local file uploaded unless set otherwise.
const DEFAULT_MAX_UPLOAD_BYTES: u64 = 512 * 1024 * 1024;

/// The audio to transcribe.
#[derive(Clone)]
pub enum AudioSource {
    /// A URL AssemblyAI can download.
    Url(String),
    /// A local file, uploaded first.
    File(PathBuf),
    /// Audio in memory, uploaded first.
    Bytes(Vec<u8>),
}

impl fmt::Debug for AudioSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Url(url) => f.debug_tuple("Url").field(url).finish(),
            Self::File(path) => f.debug_tuple("File").field(path).finish(),
            Self::Bytes(bytes) => write!(f, "Bytes({} bytes)", bytes.len()),
        }
    }
}

/// A subtitle format of [`AudioSubtitleLoader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubtitleFormat {
    /// SubRip (`.srt`).
    Srt,
    /// WebVTT (`.vtt`).
    Vtt,
}

/// What the loaders share: the client, the audio and how to wait.
#[derive(Clone)]
struct Transcriber {
    http: HttpClient,
    audio: AudioSource,
    params: Map<String, Value>,
    polling: Polling,
    max_upload_bytes: u64,
    max_documents: usize,
}

impl fmt::Debug for Transcriber {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Transcriber")
            .field("audio", &self.audio)
            .field("params", &self.params)
            .field("polling", &self.polling)
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
struct Upload {
    upload_url: String,
}

#[derive(Deserialize)]
struct Paragraphs {
    #[serde(default)]
    paragraphs: Vec<Value>,
}

#[derive(Deserialize)]
struct Sentences {
    #[serde(default)]
    sentences: Vec<Value>,
}

impl Transcriber {
    fn new(audio: AudioSource, config: HttpConfig, key: &SecretString) -> Result<Self> {
        if let AudioSource::Url(url) = &audio {
            let lower = url.to_ascii_lowercase();
            if !(lower.starts_with("http://") || lower.starts_with("https://")) {
                return Err(Error::InvalidInput("the audio URL must be http or https".into()));
            }
        }
        // AssemblyAI takes the key as it is, without a scheme.
        let http = HttpClient::new(PROVIDER, config)?.with_secret("authorization", "", key)?;
        Ok(Self {
            http,
            audio,
            params: Map::new(),
            polling: Polling {
                max_polls: 1_000,
                ..Polling::new(Duration::from_secs(3), Duration::from_secs(3600))
            },
            max_upload_bytes: DEFAULT_MAX_UPLOAD_BYTES,
            max_documents: DEFAULT_MAX_DOCUMENTS,
        })
    }

    fn from_env(audio: AudioSource) -> Result<Self> {
        Self::new(audio, HttpConfig::new(ENDPOINT), &SecretString::from_env(KEY_VARIABLE)?)
    }

    fn source(&self) -> String {
        match &self.audio {
            AudioSource::Url(url) => url.clone(),
            AudioSource::File(path) => path.display().to_string(),
            AudioSource::Bytes(_) => "bytes".to_owned(),
        }
    }

    async fn upload(&self, data: Vec<u8>) -> Result<String> {
        let upload: Upload =
            self.http.post_bytes("/v2/upload", "application/octet-stream", data).await?;
        Ok(upload.upload_url)
    }

    async fn audio_url(&self) -> Result<String> {
        match &self.audio {
            AudioSource::Url(url) => Ok(url.clone()),
            AudioSource::Bytes(bytes) => {
                if bytes.len() as u64 > self.max_upload_bytes {
                    return Err(too_large(self.max_upload_bytes));
                }
                self.upload(bytes.clone()).await
            }
            AudioSource::File(path) => {
                let data = read_file(path.clone(), self.max_upload_bytes, "audio").await?;
                self.upload(data).await
            }
        }
    }

    fn failed(message: String) -> Error {
        Error::Provider {
            provider: PROVIDER.to_owned(),
            status: None,
            message,
            retryable: false,
            retry_after: None,
        }
    }

    /// Creates a transcript and waits until it is completed.
    async fn transcribe(&self) -> Result<Value> {
        let mut body = self.params.clone();
        body.insert("audio_url".into(), Value::String(self.audio_url().await?));
        let created: Value = self.http.post_json("/v2/transcript", &Value::Object(body)).await?;
        let id = transcript_id(&created)?;
        let path = format!("/v2/transcript/{id}");
        poll(self.polling, "the AssemblyAI transcript", || async {
            let transcript: Value = self.http.get_json(&path).await?;
            match transcript.get("status").and_then(Value::as_str) {
                Some("completed") => Ok(Some(transcript)),
                Some("error") => {
                    let error =
                        transcript.get("error").and_then(Value::as_str).unwrap_or("no message");
                    Err(Self::failed(format!("the AssemblyAI transcript {id} failed: {error}")))
                }
                _ => Ok(None),
            }
        })
        .await
    }

    /// Metadata of a completed transcript shared by every document.
    fn metadata(&self, transcript: &Value) -> Map<String, Value> {
        let mut metadata = Map::new();
        metadata.insert("source".into(), Value::String(self.source()));
        for name in ["id", "audio_url", "language_code", "audio_duration", "confidence", "status"] {
            if let Some(value) = transcript.get(name).filter(|v| !v.is_null()) {
                let key = if name == "id" { "transcript_id" } else { name };
                metadata.insert(key.into(), value.clone());
            }
        }
        metadata
    }

    async fn part<T: serde::de::DeserializeOwned>(&self, id: &str, what: &str) -> Result<T> {
        self.http.get_json(&format!("/v2/transcript/{id}/{what}")).await
    }

    fn stream<'a, F>(&'a self, documents: F) -> BoxStream<'a, Result<Document>>
    where
        F: std::future::Future<Output = Result<Vec<Document>>> + Send + 'a,
    {
        let documents = stream::once(documents)
            .map(|result| match result {
                Ok(documents) => stream::iter(documents.into_iter().map(Ok)).boxed(),
                Err(error) => stream::once(async { Err(error) }).boxed(),
            })
            .flatten();
        finish(documents, self.max_documents)
    }
}

fn too_large(max: u64) -> Error {
    Error::LimitExceeded(format!("the audio is larger than {max} bytes"))
}

fn transcript_id(transcript: &Value) -> Result<String> {
    transcript
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| is_simple_id(id, 1..=128))
        .map(str::to_owned)
        .ok_or_else(|| Error::Parse("AssemblyAI returned no valid transcript id".into()))
}

/// Methods every AssemblyAI loader has.
macro_rules! common_methods {
    () => {
        /// Transcribes `audio` with the key in `ASSEMBLYAI_API_KEY`.
        pub fn new(audio: AudioSource) -> Result<Self> {
            Ok(Self::from_transcriber(Transcriber::from_env(audio)?))
        }

        /// Uses another endpoint or limits (`config.base_url` is the host,
        /// such as `https://api.assemblyai.com`) and `key`.
        pub fn with_config(
            audio: AudioSource,
            config: HttpConfig,
            key: &SecretString,
        ) -> Result<Self> {
            Ok(Self::from_transcriber(Transcriber::new(audio, config, key)?))
        }

        /// Adds these parameters to the transcript request (a JSON object
        /// such as `{"speaker_labels": true, "language_code": "de"}`);
        /// `audio_url` is set by the loader. Anything but an object is an
        /// error.
        pub fn with_params(mut self, params: Value) -> Result<Self> {
            match params {
                Value::Object(params) => {
                    self.inner.params.extend(params);
                    Ok(self)
                }
                _ => Err(Error::InvalidInput("AssemblyAI params must be a JSON object".into())),
            }
        }

        /// Waits `interval` before the second status check (3 seconds by
        /// default); waits then grow by half, up to 30 seconds.
        #[must_use]
        pub fn with_poll_interval(mut self, interval: Duration) -> Self {
            self.inner.polling.interval = interval;
            self
        }

        /// Gives up on the transcript after `timeout` (an hour by default).
        #[must_use]
        pub fn with_timeout(mut self, timeout: Duration) -> Self {
            self.inner.polling.timeout = timeout;
            self
        }

        /// Gives up on the transcript after `max` status checks (1000 by
        /// default).
        #[must_use]
        pub fn with_max_polls(mut self, max: usize) -> Self {
            self.inner.polling.max_polls = max;
            self
        }

        /// Uploads at most `max` bytes of local audio (512 MiB by default).
        #[must_use]
        pub fn with_max_upload_bytes(mut self, max: u64) -> Self {
            self.inner.max_upload_bytes = max;
            self
        }

        /// Returns at most `max` documents (10 000 by default).
        #[must_use]
        pub fn with_max_documents(mut self, max: usize) -> Self {
            self.inner.max_documents = max;
            self
        }
    };
}

/// Loads the transcript of audio as one document: its text, with the
/// metadata `source` (the URL or path of the audio), `transcript_id`,
/// `audio_url`, `language_code`, `audio_duration` and `confidence`. See the
/// [module documentation](self) for how the transcript is made.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::{AudioSource, AudioTranscriptLoader};
/// use langchain_core::BaseLoader;
///
/// let audio = AudioSource::Url("https://example.com/talk.mp3".into());
/// let loader = AudioTranscriptLoader::new(audio)?
///     .with_params(serde_json::json!({"speaker_labels": true}))?;
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct AudioTranscriptLoader {
    inner: Transcriber,
}

impl AudioTranscriptLoader {
    common_methods!();

    fn from_transcriber(inner: Transcriber) -> Self {
        Self { inner }
    }

    async fn documents(&self) -> Result<Vec<Document>> {
        let transcript = self.inner.transcribe().await?;
        let text = transcript.get("text").and_then(Value::as_str).unwrap_or_default();
        let mut document = Document::new(text);
        document.metadata = self.inner.metadata(&transcript);
        Ok(vec![document])
    }
}

/// Loads the paragraphs of a transcript
/// (`GET /v2/transcript/{id}/paragraphs`), one document each, with the
/// metadata of [`AudioTranscriptLoader`] plus `start`, `end` (milliseconds)
/// and `confidence` of the paragraph.
#[derive(Debug, Clone)]
pub struct AudioTranscriptParagraphsLoader {
    inner: Transcriber,
}

impl AudioTranscriptParagraphsLoader {
    common_methods!();

    fn from_transcriber(inner: Transcriber) -> Self {
        Self { inner }
    }

    async fn documents(&self) -> Result<Vec<Document>> {
        let transcript = self.inner.transcribe().await?;
        let id = transcript_id(&transcript)?;
        let parts: Paragraphs = self.inner.part(&id, "paragraphs").await?;
        Ok(segments(&self.inner, &transcript, parts.paragraphs))
    }
}

/// Loads the sentences of a transcript (`GET /v2/transcript/{id}/sentences`),
/// one document each, with the metadata of [`AudioTranscriptLoader`] plus
/// `start`, `end` (milliseconds) and `confidence` of the sentence.
#[derive(Debug, Clone)]
pub struct AudioTranscriptSentencesLoader {
    inner: Transcriber,
}

impl AudioTranscriptSentencesLoader {
    common_methods!();

    fn from_transcriber(inner: Transcriber) -> Self {
        Self { inner }
    }

    async fn documents(&self) -> Result<Vec<Document>> {
        let transcript = self.inner.transcribe().await?;
        let id = transcript_id(&transcript)?;
        let parts: Sentences = self.inner.part(&id, "sentences").await?;
        Ok(segments(&self.inner, &transcript, parts.sentences))
    }
}

/// Documents of paragraphs or sentences.
fn segments(inner: &Transcriber, transcript: &Value, parts: Vec<Value>) -> Vec<Document> {
    let shared = inner.metadata(transcript);
    parts
        .into_iter()
        .map(|part| {
            let text = part.get("text").and_then(Value::as_str).unwrap_or_default();
            let mut document = Document::new(text);
            document.metadata = shared.clone();
            for name in ["start", "end", "confidence", "speaker"] {
                if let Some(value) = part.get(name).filter(|v| !v.is_null()) {
                    document.metadata.insert(name.into(), value.clone());
                }
            }
            document
        })
        .collect()
}

/// Loads the subtitles of a transcript as one document, in SubRip or WebVTT
/// format (`GET /v2/transcript/{id}/srt` or `/vtt`), with the metadata of
/// [`AudioTranscriptLoader`] plus `format`.
#[derive(Debug, Clone)]
pub struct AudioSubtitleLoader {
    inner: Transcriber,
    format: SubtitleFormat,
    chars_per_caption: Option<u32>,
}

impl AudioSubtitleLoader {
    common_methods!();

    fn from_transcriber(inner: Transcriber) -> Self {
        Self { inner, format: SubtitleFormat::Srt, chars_per_caption: None }
    }

    /// The subtitle format (SubRip by default).
    #[must_use]
    pub fn with_format(mut self, format: SubtitleFormat) -> Self {
        self.format = format;
        self
    }

    /// The longest caption, in characters (`chars_per_caption`).
    #[must_use]
    pub fn with_chars_per_caption(mut self, chars: u32) -> Self {
        self.chars_per_caption = Some(chars);
        self
    }

    async fn documents(&self) -> Result<Vec<Document>> {
        let transcript = self.inner.transcribe().await?;
        let id = transcript_id(&transcript)?;
        let format = match self.format {
            SubtitleFormat::Srt => "srt",
            SubtitleFormat::Vtt => "vtt",
        };
        let mut path = format!("/v2/transcript/{id}/{format}");
        if let Some(chars) = self.chars_per_caption {
            path.push_str(&format!("?chars_per_caption={chars}"));
        }
        let data = self.inner.http.get_bytes(&path).await?;
        let text = String::from_utf8(data.to_vec())
            .map_err(|_| Error::Parse("AssemblyAI returned subtitles that are not UTF-8".into()))?;
        let mut document = Document::new(text);
        document.metadata = self.inner.metadata(&transcript);
        Ok(vec![document.with_metadata("format", format)])
    }
}

macro_rules! loader {
    ($name:ident) => {
        #[async_trait]
        impl BaseLoader for $name {
            async fn load(&self) -> Result<Vec<Document>> {
                langchain_core::document_loaders::collect(self.lazy_load()).await
            }

            fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
                self.inner.stream(self.documents())
            }
        }
    };
}

loader!(AudioTranscriptLoader);
loader!(AudioTranscriptParagraphsLoader);
loader!(AudioTranscriptSentencesLoader);
loader!(AudioSubtitleLoader);
