//! Files partitioned by the Unstructured API, `langchain_unstructured`'s
//! `UnstructuredLoader(..., partition_via_api=True)`.
//!
//! Each file is sent to `POST {url}/general/v0/general` (the
//! `unstructured-client` SDK's `general.partition`) as the multipart
//! field `files`, with the key in the `unstructured-api-key` header. The
//! form is the SDK's serialization of `PartitionParameters(**kwargs)`:
//! every parameter in declaration order, those not given with their
//! defaults (`strategy=hi_res`, `split_pdf_page=true`, ...), lists as one
//! `name[]` field per item, booleans as `true`/`false`; keyword arguments
//! that are not parameters are dropped, as pydantic drops them (so
//! `web_url` does nothing here, as in Python).
//!
//! PDFs are split on the client as the SDK's `SplitPdfHook` does when
//! `split_pdf_page` is on: pages taller than 4000 points are cropped for
//! `hi_res`, the page range (`split_pdf_page_range`) is cut into batches of
//! `get_optimal_split_size` pages sent `split_pdf_concurrency_level` at a
//! time (`split_pdf_page=false`, `starting_page_number` set), and the
//! elements are joined in page order; a failed batch fails the load unless
//! `split_pdf_allow_failed`. The temporary-file mode
//! (`split_pdf_cache_tmp_data`) keeps batches and replies in temporary files. Every element of the reply
//! becomes a document: its `text`, with the metadata `source` (the path,
//! when loading paths), the element's `metadata` merged in, `category`
//! (else `type`) and `element_id`.
//!
//! Local partitioning (the `unstructured` Python library) is not ported.

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::{BaseLoader, Document, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig, MultipartPart};
use serde_json::{Map, Value};

use super::common::{DEFAULT_MAX_DOCUMENTS, finish, read_file};

/// A default of `PartitionParameters`.
#[derive(Clone, Copy)]
enum Default {
    None,
    Bool(bool),
    Int(i64),
    Str(&'static str),
}

impl Default {
    fn value(self) -> Value {
        match self {
            Self::None => Value::Null,
            Self::Bool(b) => Value::Bool(b),
            Self::Int(n) => Value::from(n),
            Self::Str(s) => Value::String(s.into()),
        }
    }
}

/// The multipart fields of `PartitionParameters` after `files`, in
/// declaration order, with their defaults.
const PARAMETERS: &[(&str, Default)] = &[
    ("chunking_strategy", Default::None),
    ("combine_under_n_chars", Default::None),
    ("content_type", Default::None),
    ("coordinates", Default::Bool(false)),
    ("do_not_break_similarity_on_footer_header", Default::Bool(false)),
    ("encoding", Default::None),
    ("extract_image_block_types", Default::None),
    ("gz_uncompressed_content_type", Default::None),
    ("hi_res_model_name", Default::None),
    ("include_orig_elements", Default::None),
    ("include_page_breaks", Default::Bool(false)),
    ("include_slide_notes", Default::Bool(true)),
    ("languages", Default::None),
    ("max_characters", Default::None),
    ("multipage_sections", Default::Bool(true)),
    ("new_after_n_chars", Default::None),
    ("ocr_languages", Default::None),
    ("output_format", Default::Str("application/json")),
    ("overlap", Default::Int(0)),
    ("overlap_all", Default::Bool(false)),
    ("pdf_infer_table_structure", Default::Bool(true)),
    ("pdfminer_char_margin", Default::None),
    ("pdfminer_line_margin", Default::None),
    ("pdfminer_line_overlap", Default::None),
    ("pdfminer_word_margin", Default::None),
    ("similarity_threshold", Default::None),
    ("skip_infer_table_types", Default::None),
    ("split_pdf_allow_failed", Default::Bool(false)),
    ("split_pdf_cache_tmp_data", Default::Bool(false)),
    ("split_pdf_cache_tmp_data_dir", Default::None),
    ("split_pdf_concurrency_level", Default::Int(5)),
    ("split_pdf_page", Default::Bool(true)),
    ("split_pdf_page_range", Default::None),
    ("starting_page_number", Default::None),
    ("strategy", Default::Str("hi_res")),
    ("table_ocr_agent", Default::None),
    ("unique_element_ids", Default::Bool(false)),
    ("vlm_model", Default::None),
    ("vlm_model_provider", Default::None),
    ("xml_keep_tags", Default::Bool(false)),
];

/// Batches of a split PDF and the settings of the split.
struct SplitPlan {
    /// Each batch and the zero-based index of its first page.
    chunks: Vec<(Vec<u8>, usize)>,
    starting: i64,
    allow_failed: bool,
    concurrency: usize,
    /// `split_pdf_cache_tmp_data`: the directory under which the batches
    /// and the replies are kept in temporary files.
    cache_dir: Option<std::path::PathBuf>,
}

/// `_val_to_string`: booleans lowercase, strings as they are, numbers as
/// Python prints them.
fn form_text(value: &Value) -> String {
    match value {
        Value::Bool(b) => b.to_string(),
        Value::String(s) => s.clone(),
        other => py_repr(other),
    }
}

/// Python's `repr` of JSON data (numbers as `str` prints them).
fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'")),
        Value::Array(items) => {
            format!("[{}]", items.iter().map(py_repr).collect::<Vec<_>>().join(", "))
        }
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", py_repr(&Value::String(k.clone())), py_repr(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Python's `str` of a list.
fn py_list(items: &[Value]) -> String {
    py_repr(&Value::Array(items.to_vec()))
}

/// `serialize_multipart_form`: the file, then each field (lists as
/// `name[]`, once per item).
fn form_parts(
    form: &[(String, Value)],
    name: &str,
    content_type: &str,
    data: Vec<u8>,
) -> Vec<MultipartPart> {
    let mut parts = vec![MultipartPart::file("files", name, content_type, data)];
    for (key, value) in form {
        match value {
            Value::Array(items) => {
                for item in items.iter().filter(|i| !i.is_null()) {
                    parts.push(MultipartPart::text(&format!("{key}[]"), form_text(item)));
                }
            }
            other => parts.push(MultipartPart::text(key, form_text(other))),
        }
    }
    parts
}

/// `httpx`'s content type of a file name (`mimetypes.guess_type`), for the
/// usual document types.
fn guess_content_type(name: &str) -> &'static str {
    let extension = std::path::Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    match extension.as_str() {
        "pdf" => "application/pdf",
        "txt" | "text" => "text/plain",
        "html" | "htm" => "text/html",
        "md" => "text/markdown",
        "csv" => "text/csv",
        "tsv" => "text/tab-separated-values",
        "xml" => "application/xml",
        "json" => "application/json",
        "rtf" => "application/rtf",
        "eml" => "message/rfc822",
        "doc" => "application/msword",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "ppt" => "application/vnd.ms-powerpoint",
        "pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "xls" => "application/vnd.ms-excel",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "odt" => "application/vnd.oasis.opendocument.text",
        "epub" => "application/epub+zip",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "tif" | "tiff" => "image/tiff",
        "bmp" => "image/bmp",
        "heic" => "image/heic",
        _ => "application/octet-stream",
    }
}

/// The `MediaBox` of a page, inherited from its parents when absent.
fn media_box(pdf: &lopdf::Document, page: lopdf::ObjectId) -> Option<Vec<f32>> {
    let mut id = page;
    for _ in 0..64 {
        let dict = pdf.get_dictionary(id).ok()?;
        if let Ok(object) = dict.get(b"MediaBox") {
            let array = match object {
                lopdf::Object::Reference(r) => pdf.get_object(*r).ok()?.as_array().ok()?,
                other => other.as_array().ok()?,
            };
            return array.iter().map(|n| n.as_float().ok()).collect();
        }
        id = dict.get(b"Parent").ok()?.as_reference().ok()?;
    }
    None
}

/// `_trim_large_pages`: pages at least 4000 points tall keep their top
/// 4000 points.
fn trim_large_pages(pdf: &mut lopdf::Document) {
    let pages: Vec<lopdf::ObjectId> = pdf.get_pages().into_values().collect();
    for page in pages {
        let Some(mut boxed) = media_box(pdf, page).filter(|b| b.len() == 4) else { continue };
        let height = (boxed[3] - boxed[1]).abs();
        if height >= 4000.0 {
            boxed[3] = height;
            boxed[1] = height - 4000.0;
            if let Ok(dict) = pdf.get_dictionary_mut(page) {
                dict.set(
                    "MediaBox",
                    boxed.into_iter().map(|v| lopdf::Object::Real(v.into())).collect::<Vec<_>>(),
                );
            }
        }
    }
}

/// A PDF of the pages `first..=last` (1-based) of `pdf`.
fn pdf_pages(pdf: &lopdf::Document, first: usize, last: usize) -> Result<Vec<u8>> {
    let mut copy = pdf.clone();
    let total = u32::try_from(copy.get_pages().len()).unwrap_or(u32::MAX);
    let keep = |n: u32| (first..=last).contains(&(n as usize));
    let delete: Vec<u32> = (1..=total).filter(|n| !keep(*n)).collect();
    copy.delete_pages(&delete);
    copy.prune_objects();
    let mut out = Vec::new();
    copy.save_to(&mut out).map_err(|e| Error::Parse(format!("cannot write a PDF batch: {e}")))?;
    Ok(out)
}

const PROVIDER: &str = "unstructured";
/// The SDK's default server.
pub const DEFAULT_URL: &str = "https://api.unstructuredapp.io";
/// The largest file read.
const MAX_FILE_BYTES: u64 = 512 * 1024 * 1024;

/// A text post-processor (`post_processors`).
pub type PostProcessor = Arc<dyn Fn(String) -> String + Send + Sync>;

#[derive(Clone)]
enum Input {
    Path(PathBuf),
    /// A file in memory. Python names it `"None"` (`str(None)`).
    Bytes(Vec<u8>),
}

/// `UnstructuredLoader` with `partition_via_api=True`.
#[derive(Clone)]
pub struct UnstructuredLoader {
    http: HttpClient,
    inputs: Vec<Input>,
    kwargs: Map<String, Value>,
    post_processors: Vec<PostProcessor>,
    max_documents: usize,
}

impl std::fmt::Debug for UnstructuredLoader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnstructuredLoader")
            .field("files", &self.inputs.len())
            .field("kwargs", &self.kwargs)
            .finish_non_exhaustive()
    }
}

impl UnstructuredLoader {
    /// The files at `paths`, with `api_key` (else `UNSTRUCTURED_API_KEY`,
    /// else empty) at `url` (else `UNSTRUCTURED_URL`, else
    /// [`DEFAULT_URL`]).
    pub fn new(
        paths: impl IntoIterator<Item = impl Into<PathBuf>>,
        api_key: Option<&SecretString>,
        url: Option<&str>,
    ) -> Result<Self> {
        let inputs = paths.into_iter().map(|p| Input::Path(p.into())).collect();
        Self::build(inputs, api_key, url)
    }

    /// Files in memory (Python's `file=`); their documents have no `source`.
    pub fn from_bytes(
        files: impl IntoIterator<Item = Vec<u8>>,
        api_key: Option<&SecretString>,
        url: Option<&str>,
    ) -> Result<Self> {
        Self::build(files.into_iter().map(Input::Bytes).collect(), api_key, url)
    }

    fn build(
        inputs: Vec<Input>,
        api_key: Option<&SecretString>,
        url: Option<&str>,
    ) -> Result<Self> {
        let env = |name: &str| std::env::var(name).ok();
        let key = match api_key {
            Some(key) => key.clone(),
            None => SecretString::new(env("UNSTRUCTURED_API_KEY").unwrap_or_default()),
        };
        let url = url
            .map(str::to_owned)
            .or_else(|| env("UNSTRUCTURED_URL"))
            .unwrap_or_else(|| DEFAULT_URL.to_owned());
        let mut http = HttpClient::new(PROVIDER, HttpConfig::new(url.trim_end_matches('/')))?;
        if !key.expose().is_empty() {
            http = http.with_secret("unstructured-api-key", "", &key)?;
        }
        Ok(Self {
            http,
            inputs,
            kwargs: Map::new(),
            post_processors: Vec::new(),
            max_documents: DEFAULT_MAX_DOCUMENTS,
        })
    }

    /// A partition parameter (`**kwargs`), such as `strategy` or
    /// `languages` (a JSON array). Names that are not parameters of
    /// `PartitionParameters` are dropped, as in Python.
    #[must_use]
    pub fn with_kwarg(mut self, name: impl Into<String>, value: Value) -> Self {
        self.kwargs.insert(name.into(), value);
        self
    }

    /// `web_url`: partitions the page at this URL (the `url` parameter).
    #[must_use]
    pub fn with_web_url(self, url: impl Into<String>) -> Self {
        self.with_kwarg("url", Value::String(url.into()))
    }

    /// Adds a `post_processors` entry, applied to each element's text in
    /// order.
    #[must_use]
    pub fn with_post_processor(mut self, processor: PostProcessor) -> Self {
        self.post_processors.push(processor);
        self
    }

    /// Stops after this many documents (default 10 000).
    #[must_use]
    pub fn with_max_documents(mut self, max: usize) -> Self {
        self.max_documents = max;
        self
    }

    /// The SDK's form: `(name, value)` of every set parameter, in order.
    fn form(&self) -> Vec<(String, Value)> {
        PARAMETERS
            .iter()
            .filter_map(|(name, default)| {
                let value = match self.kwargs.get(*name) {
                    Some(value) => value.clone(),
                    None => default.value(),
                };
                (!value.is_null()).then(|| ((*name).to_owned(), value))
            })
            .collect()
    }

    async fn partition(&self, input: &Input) -> Result<Vec<Document>> {
        let (name, data, source) = match input {
            Input::Path(path) => {
                let name = path.display().to_string();
                (name.clone(), read_file(path.clone(), MAX_FILE_BYTES, "file").await?, Some(name))
            }
            Input::Bytes(data) => ("None".to_owned(), data.clone(), None),
        };
        let form = self.form();
        let elements = match self.split_plan(&form, &data)? {
            Some(plan) => self.partition_split(&form, &name, plan).await?,
            None => {
                let parts = form_parts(&form, &name, guess_content_type(&name), data);
                self.http.post_multipart("/general/v0/general", &parts).await?
            }
        };
        elements.into_iter().map(|element| self.document(element, source.as_deref())).collect()
    }

    /// `SplitPdfHook.before_request`: `None` when the file is sent whole.
    fn split_plan(&self, form: &[(String, Value)], data: &[u8]) -> Result<Option<SplitPlan>> {
        let get = |name: &str| form.iter().find(|(k, _)| k == name).map(|(_, v)| v);
        if get("split_pdf_page").is_none_or(|v| form_text(v) == "false") {
            return Ok(None);
        }
        let Ok(mut pdf) = lopdf::Document::load_mem(data) else { return Ok(None) };
        if pdf.is_encrypted() {
            return Err(Error::InvalidInput(
                "File is encrypted. Please decrypt it with password.".into(),
            ));
        }
        let pages = pdf.get_pages().len();
        let starting = get("starting_page_number")
            .and_then(|v| form_text(v).parse::<i64>().ok())
            .filter(|n| *n >= 1)
            .unwrap_or(1);
        let allow_failed = get("split_pdf_allow_failed").is_some_and(|v| form_text(v) == "true");
        // `get_split_pdf_concurrency_level_param`: not an integer or below 1
        // falls back to the SDK's 10, above 50 is capped.
        let concurrency = get("split_pdf_concurrency_level")
            .and_then(|v| form_text(v).trim().parse::<i64>().ok())
            .filter(|n| *n >= 1)
            .map_or(10, |n| usize::try_from(n.min(50)).unwrap_or(50));
        // `get_split_pdf_cache_tmp_data` / `_dir`: a dir that does not exist
        // falls back to the system temporary directory.
        let cache_dir = get("split_pdf_cache_tmp_data")
            .is_some_and(|v| form_text(v).to_lowercase() == "true")
            .then(|| {
                get("split_pdf_cache_tmp_data_dir")
                    .map(|v| std::path::PathBuf::from(form_text(v)))
                    .filter(|p| p.exists())
                    .and_then(|p| std::fs::canonicalize(p).ok())
                    .unwrap_or_else(std::env::temp_dir)
            });
        let (start, end) = match get("split_pdf_page_range") {
            Some(Value::Array(range)) => {
                let bound =
                    |i: usize| range.get(i).map(form_text).and_then(|t| t.parse::<usize>().ok());
                match (bound(0), bound(1)) {
                    (Some(a), Some(b)) => (a, b),
                    _ => {
                        return Err(Error::InvalidInput(format!(
                            "{} is not a valid page range.",
                            py_list(range)
                        )));
                    }
                }
            }
            _ => (1, pages),
        };
        if !(0 < start && start <= pages && 0 < end && end <= pages && start <= end) {
            return Err(Error::InvalidInput(format!(
                "Page range ({start}, {end}) is out of bounds. Start and end values should be \
                 between 1 and {pages}."
            )));
        }
        let count = end - start + 1;
        let split = if count < 20 * concurrency { count.div_ceil(concurrency) } else { 20 }.max(2);
        if split >= count && count == pages {
            return Ok(None);
        }
        if get("strategy").is_some_and(|v| form_text(v) == "hi_res") {
            trim_large_pages(&mut pdf);
        }
        let mut chunks = Vec::new();
        let mut offset = start - 1;
        while offset < end {
            let last = (offset + split).min(end);
            chunks.push((pdf_pages(&pdf, offset + 1, last)?, offset));
            offset += split;
        }
        Ok(Some(SplitPlan { chunks, starting, allow_failed, concurrency, cache_dir }))
    }

    /// The batches of a split PDF, `concurrency` at a time, joined in order.
    async fn partition_split(
        &self,
        form: &[(String, Value)],
        name: &str,
        plan: SplitPlan,
    ) -> Result<Vec<Value>> {
        // `create_pdf_chunk_request_params`: the split settings revert to
        // their defaults, `split_pdf_page` is false and the page is set.
        let dropped = [
            "split_pdf_page",
            "split_pdf_allow_failed",
            "split_pdf_page_range",
            "starting_page_number",
            "split_pdf_cache_tmp_data",
            "split_pdf_cache_tmp_data_dir",
        ];
        // With `split_pdf_cache_tmp_data` the batches are written to a
        // temporary directory and read back to be sent, and every reply is
        // written there and read back; the directory is removed at the end.
        let temp_dir = match &plan.cache_dir {
            Some(dir) => {
                let suffix = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos());
                let path = dir.join(format!("tmp{}{suffix}", std::process::id()));
                std::fs::create_dir_all(&path)
                    .map_err(|e| Error::InvalidInput(format!("{}: {e}", path.display())))?;
                Some(path)
            }
            None => None,
        };
        let io = |path: &std::path::Path, e: std::io::Error| {
            Error::InvalidInput(format!("{}: {e}", path.display()))
        };
        let mut chunks = Vec::with_capacity(plan.chunks.len());
        for (index, (chunk, offset)) in plan.chunks.into_iter().enumerate() {
            match &temp_dir {
                Some(dir) => {
                    let path = dir.join(format!("chunk_{index}.pdf"));
                    std::fs::write(&path, &chunk).map_err(|e| io(&path, e))?;
                    chunks.push((Err(path), offset, index));
                }
                None => chunks.push((Ok(chunk), offset, index)),
            }
        }
        let temp = temp_dir.clone();
        let results: Vec<Result<Vec<Value>>> = stream::iter(chunks)
            .map(|(chunk, offset, index)| {
                let temp = temp.clone();
                let page = i64::try_from(offset).unwrap_or(i64::MAX).saturating_add(plan.starting);
                let chunk_form: Vec<(String, Value)> = PARAMETERS
                    .iter()
                    .filter_map(|(key, default)| {
                        let value = match *key {
                            "split_pdf_page" => Value::String("false".into()),
                            "starting_page_number" => Value::String(page.to_string()),
                            k if dropped.contains(&k) => default.value(),
                            k => form
                                .iter()
                                .find(|(n, _)| n == k)
                                .map_or_else(|| default.value(), |(_, v)| v.clone()),
                        };
                        (!value.is_null()).then(|| ((*key).to_owned(), value))
                    })
                    .collect();
                async move {
                    let chunk = match chunk {
                        Ok(chunk) => chunk,
                        Err(path) => tokio::fs::read(&path).await.map_err(|e| io(&path, e))?,
                    };
                    let parts = form_parts(&chunk_form, name, "application/pdf", chunk);
                    let reply = self
                        .http
                        .post_multipart::<Vec<Value>>("/general/v0/general", &parts)
                        .await?;
                    match temp {
                        Some(dir) => {
                            let path = dir.join(format!("response_{index}.json"));
                            let text = serde_json::to_vec(&reply)
                                .map_err(|e| Error::Parse(e.to_string()))?;
                            tokio::fs::write(&path, text).await.map_err(|e| io(&path, e))?;
                            let back = tokio::fs::read(&path).await.map_err(|e| io(&path, e))?;
                            serde_json::from_slice(&back).map_err(|e| Error::Parse(e.to_string()))
                        }
                        None => Ok(reply),
                    }
                }
            })
            .buffered(plan.concurrency)
            .collect()
            .await;
        if let Some(dir) = &temp_dir {
            let _ = std::fs::remove_dir_all(dir);
        }
        let mut elements = Vec::new();
        for (number, result) in results.into_iter().enumerate() {
            match result {
                Ok(batch) => elements.extend(batch),
                Err(e) if plan.allow_failed => tracing::warn!(
                    "Failed to partition set {}. Its elements will be omitted from the result. {e}",
                    number + 1
                ),
                Err(e) => return Err(e),
            }
        }
        Ok(elements)
    }

    /// `_SingleDocumentLoader._element_dict_to_document` after the
    /// post-processors.
    fn document(&self, mut element: Value, source: Option<&str>) -> Result<Document> {
        let py_str = |value: Option<&Value>| match value {
            None | Some(Value::Null) => "None".to_owned(),
            Some(Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
        };
        if !self.post_processors.is_empty() {
            for processor in &self.post_processors {
                let text = py_str(element.get("text"));
                element["text"] = Value::String(processor(text));
            }
        }
        let mut metadata = Map::new();
        if let Some(source) = source.filter(|s| !s.is_empty()) {
            metadata.insert("source".into(), source.into());
        }
        match element.get("metadata") {
            Some(Value::Object(fields)) => metadata.extend(fields.clone()),
            _ => {
                return Err(Error::Parse("an Unstructured element has no metadata object".into()));
            }
        }
        let category = element
            .get("category")
            .filter(|c| c.as_str().is_some_and(|s| !s.is_empty()))
            .or_else(|| element.get("type"))
            .cloned()
            .unwrap_or(Value::Null);
        metadata.insert("category".into(), category);
        metadata
            .insert("element_id".into(), element.get("element_id").cloned().unwrap_or(Value::Null));
        let mut document = Document::new(py_str(element.get("text")));
        document.metadata = metadata;
        Ok(document)
    }
}

#[async_trait]
impl BaseLoader for UnstructuredLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        langchain_core::document_loaders::collect(self.lazy_load()).await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        if self.inputs.is_empty() {
            return stream::once(async {
                Err(Error::InvalidInput("file or file_path must be defined.".into()))
            })
            .boxed();
        }
        let documents = stream::iter(self.inputs.iter())
            .then(move |input| self.partition(input))
            .flat_map(|result| match result {
                Ok(documents) => stream::iter(documents.into_iter().map(Ok).collect::<Vec<_>>()),
                Err(error) => stream::iter(vec![Err(error)]),
            });
        finish(documents, self.max_documents)
    }
}
