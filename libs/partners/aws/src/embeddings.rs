//! `BedrockEmbeddings`: embedding models through InvokeModel.

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use langchain_core::{Embeddings, Error, Result};
use langchain_http::{HttpClient, HttpConfig};
use serde_json::{Map, Value, json};

use crate::auth::{BedrockAuth, client, resolve_region};
use crate::util::{encode_label, parse_model_provider, truthy};

/// Default model (`amazon.titan-embed-text-v1`).
pub const DEFAULT_MODEL: &str = "amazon.titan-embed-text-v1";

/// Texts per Cohere request.
const COHERE_BATCH: usize = 96;

/// Kinds of media [`BedrockEmbeddings::embed_media`] embeds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    /// An image (Titan multimodal, Nova, Cohere, TwelveLabs Marengo).
    Image,
    /// Audio (Nova).
    Audio,
    /// Video (Nova).
    Video,
}

/// Media input, as Python's `embed_image` and friends take it.
#[derive(Debug, Clone)]
pub enum Media {
    /// Raw bytes; the format is detected from them.
    Bytes(Vec<u8>),
    /// An `s3://` URI, a `data:` URI, a file path, or base64.
    Text(String),
}

/// Embedding models on Bedrock, LangChain's `BedrockEmbeddings`: Amazon
/// Titan text and multimodal, Amazon Nova, Cohere Embed v3 and v4, and
/// TwelveLabs Marengo.
#[derive(Clone)]
pub struct BedrockEmbeddings {
    http: HttpClient,
    model_id: String,
    provider: Option<String>,
    model_kwargs: Option<Map<String, Value>>,
    normalize: bool,
    dimensions: Option<u32>,
}

impl std::fmt::Debug for BedrockEmbeddings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BedrockEmbeddings")
            .field("model_id", &self.model_id)
            .finish_non_exhaustive()
    }
}

impl BedrockEmbeddings {
    /// A model in `region` (else the environment's) with credentials from
    /// the environment.
    pub fn new(model_id: impl Into<String>, region: Option<&str>) -> Result<Self> {
        Self::with_auth(model_id, &BedrockAuth::from_env()?, region, None)
    }

    /// A model with these credentials; `config` replaces the endpoint.
    pub fn with_auth(
        model_id: impl Into<String>,
        auth: &BedrockAuth,
        region: Option<&str>,
        config: Option<HttpConfig>,
    ) -> Result<Self> {
        let region = resolve_region(region, auth)?;
        Ok(Self {
            http: client("bedrock", auth, &region, config)?,
            model_id: model_id.into(),
            provider: None,
            model_kwargs: None,
            normalize: false,
            dimensions: None,
        })
    }

    /// `provider`, when the model id does not show it.
    #[must_use]
    pub fn with_provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = Some(provider.into());
        self
    }

    /// `model_kwargs`, merged into every request body (they win).
    #[must_use]
    pub fn with_model_kwargs(mut self, kwargs: Map<String, Value>) -> Self {
        self.model_kwargs = Some(kwargs);
        self
    }

    /// `normalize`: vectors are scaled to unit length.
    #[must_use]
    pub fn with_normalize(mut self, normalize: bool) -> Self {
        self.normalize = normalize;
        self
    }

    /// `dimensions` of the vectors.
    #[must_use]
    pub fn with_dimensions(mut self, dimensions: u32) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    fn provider(&self) -> String {
        self.provider.clone().unwrap_or_else(|| parse_model_provider(&self.model_id))
    }

    fn is_cohere_v4(&self) -> bool {
        self.model_id.contains("cohere.embed-v4")
    }

    fn is_nova(&self) -> bool {
        self.provider() == "amazon"
            && self.model_id.contains("nova")
            && self.model_id.contains("embed")
    }

    fn is_titan_multimodal(&self) -> bool {
        self.model_id.contains("titan-embed-image")
    }

    fn is_marengo(&self) -> bool {
        self.model_id.to_lowercase().contains("marengo")
    }

    /// `_dims_params`.
    fn dims(&self) -> Map<String, Value> {
        let mut out = Map::new();
        if let Some(dimensions) = self.dimensions {
            if self.is_cohere_v4() {
                out.insert("output_dimension".into(), dimensions.into());
            } else if self.provider() != "cohere" {
                out.insert("dimensions".into(), dimensions.into());
            }
        }
        out
    }

    /// `_invoke_model`.
    async fn invoke(&self, mut body: Map<String, Value>) -> Result<Value> {
        if let Some(kwargs) = &self.model_kwargs {
            body.extend(kwargs.clone());
        }
        let path = format!("/model/{}/invoke", encode_label(&self.model_id));
        let bytes = serde_json::to_vec(&body).map_err(|e| Error::InvalidInput(e.to_string()))?;
        let raw = self
            .http
            .clone()
            .with_header("accept", "application/json")?
            .send_raw("POST", &path, Some(("application/json", bytes.into())))
            .await?;
        serde_json::from_slice(&raw.body)
            .map_err(|e| Error::Parse(format!("unexpected Bedrock InvokeModel response: {e}")))
    }

    /// `_embedding_func`.
    async fn embed_one(&self, text: &str, input_type: &str) -> Result<Vec<f32>> {
        let text = text.replace('\n', " ");
        let vector = if self.provider() == "cohere" {
            let mut body = object(json!({"input_type": input_type, "texts": [text]}));
            body.extend(self.dims());
            let response = self.invoke(body).await?;
            let mut embeddings = response
                .get("embeddings")
                .filter(|e| !e.is_null())
                .cloned()
                .ok_or_else(|| Error::Parse("No embeddings returned from model".into()))?;
            if let Some(float) = embeddings.get("float") {
                embeddings = float.clone();
            }
            embeddings.get(0).cloned().unwrap_or(Value::Null)
        } else if self.is_nova() {
            let mut params = json!({"embeddingPurpose": "GENERIC_INDEX",
                                    "text": {"truncationMode": "END", "value": text}});
            if let Some(dimensions) = self.dimensions {
                params["embeddingDimension"] = dimensions.into();
            }
            let body =
                object(json!({"taskType": "SINGLE_EMBEDDING", "singleEmbeddingParams": params}));
            let response = self.invoke(body).await?;
            response
                .get("embeddings")
                .and_then(|e| e.get(0))
                .and_then(|e| e.get("embedding"))
                .filter(|e| truthy(Some(e)))
                .cloned()
                .ok_or_else(|| Error::Parse("No embedding returned from model".into()))?
        } else {
            let mut body = object(json!({"inputText": text}));
            body.extend(self.dims());
            let response = self.invoke(body).await?;
            response
                .get("embedding")
                .filter(|e| !e.is_null())
                .cloned()
                .ok_or_else(|| Error::Parse("No embedding returned from model".into()))?
        };
        self.finish(vector)
    }

    fn finish(&self, vector: Value) -> Result<Vec<f32>> {
        if self.normalize {
            // `_normalize_vector` on the returned floats, in float64.
            let values: Vec<f64> = vector
                .as_array()
                .ok_or_else(|| Error::Parse("embedding must be a list".into()))?
                .iter()
                .map(|x| {
                    x.as_f64()
                        .ok_or_else(|| Error::Parse("embedding values must be numbers".into()))
                })
                .collect::<Result<_>>()?;
            let norm = values.iter().map(|x| x * x).sum::<f64>().sqrt();
            #[allow(clippy::cast_possible_truncation)]
            return Ok(values.into_iter().map(|x| (x / norm) as f32).collect());
        }
        to_vector(&vector)
    }

    /// `_cohere_multi_embedding`.
    async fn cohere_multi(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let texts: Vec<String> = texts.iter().map(|t| t.replace('\n', " ")).collect();
        let max_chars = if self.is_cohere_v4() { 512_000 } else { 2048 };
        if texts.iter().any(|t| t.chars().count() > max_chars) {
            return Err(Error::InvalidInput(if self.is_cohere_v4() {
                "The Cohere Embed v4 embedding API does not support texts longer than \
                 approximately 128K tokens (~512,000 characters)."
                    .into()
            } else {
                "The Cohere embedding API does not support texts longer than 2048 characters."
                    .into()
            }));
        }
        let mut out = Vec::new();
        for batch in texts.chunks(COHERE_BATCH) {
            let mut body = object(json!({"input_type": "search_document", "texts": batch}));
            body.extend(self.dims());
            let response = self.invoke(body).await?;
            let mut embeddings = response.get("embeddings").cloned().unwrap_or(Value::Null);
            if let Some(float) = embeddings.get("float") {
                embeddings = float.clone();
            }
            for vector in embeddings.as_array().into_iter().flatten() {
                out.push(self.finish(vector.clone())?);
            }
        }
        Ok(out)
    }

    /// `embed_image`, `embed_audio` and `embed_video`.
    pub async fn embed_media(&self, kind: MediaKind, media: &Media) -> Result<Vec<f32>> {
        let nova = self.is_nova();
        let supported = match kind {
            MediaKind::Image => {
                self.is_titan_multimodal()
                    || nova
                    || self.provider() == "cohere"
                    || self.is_marengo()
            }
            MediaKind::Audio | MediaKind::Video => nova,
        };
        if !supported {
            return Err(Error::InvalidInput(match kind {
                MediaKind::Image => {
                    format!("Image embeddings not supported for model {}", self.model_id)
                }
                MediaKind::Audio => format!(
                    "Audio embeddings not supported for model {}. Only Nova models support sync \
                     audio embeddings.",
                    self.model_id
                ),
                MediaKind::Video => format!(
                    "Video embeddings not supported for model {}. Only Nova models support sync \
                     video embeddings.",
                    self.model_id
                ),
            }));
        }
        let (payload, format, s3) = self.load_media(media)?;
        let source =
            if s3 { json!({"s3Location": {"uri": payload}}) } else { json!({"bytes": payload}) };
        let body = match kind {
            MediaKind::Image if self.is_titan_multimodal() => {
                let mut body = json!({"inputImage": payload});
                if let Some(d) = self.dimensions {
                    body["embeddingConfig"] = json!({"outputEmbeddingLength": d});
                }
                body
            }
            MediaKind::Image if nova => self.nova_media("image", json!({"format": format, "source": source})),
            MediaKind::Image if self.provider() == "cohere" => {
                let uri = format!("data:image/{format};base64,{payload}");
                if self.is_cohere_v4() {
                    let mut body = object(json!({"input_type": "search_document", "images": [uri]}));
                    body.extend(self.dims());
                    Value::Object(body)
                } else {
                    json!({"input_type": "image", "images": [uri], "embedding_types": ["float"]})
                }
            }
            MediaKind::Image => {
                let source = if s3 {
                    json!({"s3Location": {"uri": payload}})
                } else {
                    json!({"base64String": payload})
                };
                json!({"inputType": "image", "image": {"mediaSource": source}})
            }
            MediaKind::Audio => self.nova_media("audio", json!({"format": format, "source": source})),
            MediaKind::Video => self.nova_media(
                "video",
                json!({"format": format, "embeddingMode": "AUDIO_VIDEO_COMBINED", "source": source}),
            ),
        };
        let response = self.invoke(object(body)).await?;
        self.finish(extract_media_embedding(&response)?)
    }

    fn nova_media(&self, key: &str, media: Value) -> Value {
        let mut params = json!({"embeddingPurpose": "GENERIC_INDEX"});
        params[key] = media;
        if let Some(d) = self.dimensions {
            params["embeddingDimension"] = d.into();
        }
        json!({"taskType": "SINGLE_EMBEDDING", "singleEmbeddingParams": params})
    }

    /// `_load_media`: `(payload, format, is_s3)`.
    fn load_media(&self, media: &Media) -> Result<(String, String, bool)> {
        let text = match media {
            Media::Bytes(bytes) => {
                return Ok((STANDARD.encode(bytes), detect_format(bytes), false));
            }
            Media::Text(text) => text,
        };
        if text.starts_with("s3://") {
            if !(self.is_nova() || self.is_marengo()) {
                return Err(Error::InvalidInput(format!(
                    "S3 URIs not supported for model {}",
                    self.model_id
                )));
            }
            let extension = text
                .rsplit_once('.')
                .map(|(_, e)| e)
                .filter(|e| !e.is_empty() && e.chars().all(|c| c.is_ascii_alphanumeric()))
                .map_or_else(|| "jpeg".to_owned(), str::to_lowercase);
            let format = if extension == "jpg" { "jpeg".to_owned() } else { extension };
            return Ok((text.clone(), format, true));
        }
        if let Some(rest) = ["image/", "video/", "audio/"]
            .iter()
            .find_map(|k| text.strip_prefix(&format!("data:{k}")))
            && let Some((format, data)) = rest.split_once(";base64,")
            && !format.is_empty()
            && format.chars().all(|c| c.is_ascii_alphanumeric())
            && !data.is_empty()
        {
            return Ok((data.to_owned(), format.to_lowercase(), false));
        }
        let path = std::path::Path::new(text);
        if path.is_file() {
            let bytes = std::fs::read(path)
                .map_err(|e| Error::InvalidInput(format!("cannot read {text}: {e}")))?;
            return Ok((STANDARD.encode(&bytes), detect_format(&bytes), false));
        }
        // `base64.b64decode`, which skips characters outside the alphabet.
        match crate::converse::b64decode(text) {
            Ok((_, bytes)) => Ok((text.clone(), detect_format(&bytes), false)),
            Err(_) => Err(Error::InvalidInput(
                "Could not interpret input as base64, file path, or S3 URI".into(),
            )),
        }
    }
}

/// `_detect_media_format`.
fn detect_format(bytes: &[u8]) -> String {
    if bytes.len() < 12 {
        tracing::warn!(
            "Media data too short for format detection ({} bytes), defaulting to JPEG",
            bytes.len()
        );
        return "jpeg".to_owned();
    }
    let format = if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("jpeg")
    } else if bytes.starts_with(&[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) {
        Some("png")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("gif")
    } else if bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        Some("webp")
    } else if &bytes[4..8] == b"ftyp" {
        Some("mp4")
    } else if bytes.starts_with(&[0xFF, 0xFB]) || bytes.starts_with(b"ID3") {
        Some("mp3")
    } else if bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WAVE" {
        Some("wav")
    } else if bytes.starts_with(b"OggS") {
        Some("ogg")
    } else {
        None
    };
    format
        .unwrap_or_else(|| {
            tracing::warn!("Could not detect media format from magic bytes, defaulting to JPEG");
            "jpeg"
        })
        .to_owned()
}

/// `_extract_media_embedding`.
fn extract_media_embedding(response: &Value) -> Result<Value> {
    if let Some(v @ Value::Array(_)) = response.get("embedding") {
        return Ok(v.clone());
    }
    if let Some(Value::Array(items)) = response.get("embeddings") {
        if let Some(e) = items.first().and_then(|i| i.get("embedding")).filter(|e| truthy(Some(e)))
        {
            return Ok(e.clone());
        }
        if let Some(first) = items.first() {
            return Ok(first.clone());
        }
    }
    if let Some(float) = response.get("embeddings").and_then(|e| e.get("float")) {
        return Ok(float.get(0).cloned().unwrap_or(Value::Null));
    }
    if let Some(e) = response
        .get("data")
        .and_then(|d| d.get(0))
        .and_then(|d| d.get("embedding"))
        .filter(|e| truthy(Some(e)))
    {
        return Ok(e.clone());
    }
    // `list(response.keys())`, as Python prints it.
    let keys: Vec<String> = response
        .as_object()
        .map(|o| o.keys().map(|k| format!("'{k}'")).collect())
        .unwrap_or_default();
    Err(Error::Parse(format!("No embedding found in response. Keys: [{}]", keys.join(", "))))
}

fn object(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

#[allow(clippy::cast_possible_truncation)]
fn to_vector(value: &Value) -> Result<Vec<f32>> {
    value
        .as_array()
        .ok_or_else(|| Error::Parse("No embedding returned from model".into()))?
        .iter()
        .map(|x| {
            x.as_f64()
                .map(|f| f as f32)
                .ok_or_else(|| Error::Parse("embedding values must be numbers".into()))
        })
        .collect()
}

#[async_trait]
impl Embeddings for BedrockEmbeddings {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if self.provider() == "cohere" {
            return self.cohere_multi(texts).await;
        }
        let mut out = Vec::with_capacity(texts.len());
        for text in texts {
            out.push(self.embed_one(text, "search_document").await?);
        }
        Ok(out)
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        let input_type =
            if self.provider() == "cohere" { "search_query" } else { "search_document" };
        self.embed_one(text, input_type).await
    }
}
