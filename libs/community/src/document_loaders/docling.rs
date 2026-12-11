//! `DoclingLoader` (langchain-docling) over a docling-serve service, the
//! loader with `converter=DoclingServiceClient(url)`.
//!
//! `ExportType::DocChunks` (the default) asks the service to convert and
//! chunk each file in one request (`POST /v1/chunk/hybrid/source` with
//! `include_converted_doc`). The service chunks with docling-core's
//! `HybridChunker` in its default configuration (the
//! `sentence-transformers/all-MiniLM-L6-v2` tokenizer, `max_tokens` from
//! the model, `merge_peers`, the default `ChunkingDocSerializer`), the
//! chunker `DoclingLoader` builds by default, and returns
//! `chunker.contextualize(chunk)` as each chunk's text. That text is the
//! document's `page_content`; its metadata is `MetaExtractor`'s:
//! `source` and `dl_meta`, `chunk.meta.export_json_dict()`, rebuilt from
//! the converted document the service returns with the chunks (each
//! `doc_items` entry is the document item dumped as the base `DocItem`
//! type, as pydantic dumps the `list[DocItem]` field, `None` values left
//! out).
//!
//! `ExportType::Markdown` asks for the converted document
//! (`POST /v1/convert/source`, `to_formats=["json"]`,
//! `image_export_mode="placeholder"`) and writes it as Markdown the way
//! `DoclingLoader` does, with `doc.export_to_markdown(image_placeholder="")`:
//! a port of docling-core 2.110.0's `MarkdownDocSerializer` (and of the
//! `github` table format of tabulate 0.10.0) runs over the
//! `DoclingDocument` JSON. The only metadata is `source`.
//!
//! Paths starting with `http://` or `https://` are sent as HTTP sources,
//! other paths are read and sent as base64 file sources named after the
//! file.

use std::fmt;
use std::path::Path;

use async_trait::async_trait;
use base64::Engine as _;
use futures::stream::{self, BoxStream, StreamExt as _};
use langchain_core::{BaseLoader, Document, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde_json::{Map, Value, json};

use super::common::read_file;

mod document;
mod markdown;
mod pyfmt;
mod tabulate;

const PROVIDER: &str = "docling";

/// Largest local file sent to the service.
const MAX_FILE_BYTES: u64 = 512 * 1024 * 1024;

/// The fields of docling-core's `DocItem` (`NodeItem` and `DocItem`).
const DOC_ITEM_FIELDS: &[&str] = &[
    "self_ref",
    "parent",
    "children",
    "content_layer",
    "meta",
    "label",
    "prov",
    "source",
    "comments",
];

/// The fields subclasses of `BaseMeta` declare (`FloatingMeta`,
/// `PictureMeta`); a `meta` dumped as `BaseMeta` keeps only the others.
const SUBCLASS_META_FIELDS: &[&str] =
    &["description", "classification", "molecule", "tabular_chart", "code"];

/// What `DoclingLoader` makes of each file (`ExportType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExportType {
    /// One document with the Markdown of the whole file.
    Markdown,
    /// One document per chunk.
    #[default]
    DocChunks,
}

/// Loads files with Docling through a docling-serve service.
#[derive(Clone)]
pub struct DoclingLoader {
    http: HttpClient,
    file_paths: Vec<String>,
    export_type: ExportType,
    convert_options: Map<String, Value>,
}

impl fmt::Debug for DoclingLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DoclingLoader")
            .field("file_paths", &self.file_paths)
            .field("export_type", &self.export_type)
            .finish_non_exhaustive()
    }
}

impl DoclingLoader {
    /// A loader of `file_paths` (local paths or URLs) through the service
    /// at `config.base_url`, sending `api_key` as `X-Api-Key` when given.
    pub fn new(
        file_paths: impl IntoIterator<Item = impl Into<String>>,
        export_type: ExportType,
        config: HttpConfig,
        api_key: Option<&SecretString>,
    ) -> Result<Self> {
        let mut http = HttpClient::new(PROVIDER, config)?;
        if let Some(key) = api_key {
            http = http.with_secret("x-api-key", "", key)?;
        }
        Ok(Self {
            http,
            file_paths: file_paths.into_iter().map(Into::into).collect(),
            export_type,
            convert_options: Map::new(),
        })
    }

    /// Conversion options of the service (`ConvertDocumentsOptions`, the
    /// `options` of `convert_kwargs`), a JSON object added to the request.
    pub fn with_convert_options(mut self, options: Value) -> Result<Self> {
        match options {
            Value::Object(options) => {
                self.convert_options.extend(options);
                Ok(self)
            }
            _ => Err(Error::InvalidInput("Docling convert options must be a JSON object".into())),
        }
    }

    async fn source(path: &str) -> Result<Value> {
        let lower = path.to_ascii_lowercase();
        if lower.starts_with("http://") || lower.starts_with("https://") {
            return Ok(json!({"kind": "http", "url": path}));
        }
        let data = read_file(path.into(), MAX_FILE_BYTES, "file").await?;
        let filename = Path::new(path)
            .file_name()
            .map_or_else(|| path.to_owned(), |n| n.to_string_lossy().into_owned());
        Ok(json!({
            "kind": "file",
            "base64_string": base64::engine::general_purpose::STANDARD.encode(data),
            "filename": filename,
        }))
    }

    async fn load_file(&self, path: &str) -> Result<Vec<Document>> {
        let source = Self::source(path).await?;
        match self.export_type {
            ExportType::Markdown => {
                let mut options = Map::new();
                options.insert("to_formats".into(), json!(["json"]));
                options.insert("image_export_mode".into(), json!("placeholder"));
                options.extend(self.convert_options.clone());
                let body = json!({"sources": [source], "options": options});
                let reply: Value = self.http.post_json("/v1/convert/source", &body).await?;
                check_status(&reply["status"], &reply["errors"])?;
                let markdown = markdown_of(&reply["document"]["json_content"])?;
                Ok(vec![Document::new(markdown).with_metadata("source", path)])
            }
            ExportType::DocChunks => {
                let mut options = Map::new();
                options.insert("to_formats".into(), json!(["json"]));
                options.extend(self.convert_options.clone());
                let body = json!({
                    "sources": [source],
                    "convert_options": options,
                    "include_converted_doc": true,
                });
                let reply: Value = self.http.post_json("/v1/chunk/hybrid/source", &body).await?;
                chunk_documents(path, &reply)
            }
        }
    }
}

/// Fails when the service did not convert the file.
fn check_status(status: &Value, errors: &Value) -> Result<()> {
    match status.as_str() {
        Some("success" | "partial_success") | None => Ok(()),
        Some(status) => Err(Error::Value(format!("docling-serve conversion {status}: {errors}"))),
    }
}

/// `doc.export_to_markdown(image_placeholder="")` of a `DoclingDocument`
/// given as JSON.
fn markdown_of(doc: &Value) -> Result<String> {
    if !doc.is_object() {
        return Err(Error::Parse("docling-serve returned no converted document".into()));
    }
    let doc = document::load(doc)?;
    markdown::export_to_markdown(&doc, "")
}

/// `value` with `None` (null) members of objects left out, at every depth.
fn without_nulls(value: &Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.iter()
                .filter(|(_, v)| !v.is_null())
                .map(|(k, v)| (k.clone(), without_nulls(v)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(without_nulls).collect()),
        other => other.clone(),
    }
}

/// A document item as `DocMeta.export_json_dict()` writes it.
fn doc_item_dump(item: &Value) -> Value {
    let mut out = Map::new();
    let Some(item) = item.as_object() else { return Value::Object(out) };
    for field in DOC_ITEM_FIELDS {
        let Some(value) = item.get(*field).filter(|v| !v.is_null()) else { continue };
        let value = match (*field, value) {
            ("meta", Value::Object(meta)) => Value::Object(
                meta.iter()
                    .filter(|(k, _)| !SUBCLASS_META_FIELDS.contains(&k.as_str()))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
            ),
            _ => value.clone(),
        };
        out.insert((*field).to_owned(), without_nulls(&value));
    }
    Value::Object(out)
}

/// The item a JSON pointer such as `#/texts/3` names in `doc`.
fn resolve<'a>(doc: &'a Value, reference: &str) -> Option<&'a Value> {
    doc.pointer(reference.strip_prefix('#')?)
}

/// The documents of a `ChunkDocumentResponse` for one file.
fn chunk_documents(path: &str, reply: &Value) -> Result<Vec<Document>> {
    let result = reply["documents"].get(0).unwrap_or(&Value::Null);
    check_status(&result["status"], &result["errors"])?;
    let doc = &result["content"]["json_content"];
    if !doc.is_object() {
        return Err(Error::Parse("docling-serve returned no converted document".into()));
    }
    let chunks = reply["chunks"]
        .as_array()
        .ok_or_else(|| Error::Parse("docling-serve returned no chunks".into()))?;
    let mut documents = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let text = chunk["text"]
            .as_str()
            .ok_or_else(|| Error::Parse("a docling-serve chunk has no text".into()))?;
        let mut items = Vec::new();
        for reference in chunk["doc_items"].as_array().into_iter().flatten() {
            let reference = reference.as_str().unwrap_or_default();
            let item = resolve(doc, reference).ok_or_else(|| {
                Error::Parse(format!("chunk item {reference} is not in the document"))
            })?;
            items.push(doc_item_dump(item));
        }
        let mut meta = Map::new();
        meta.insert("schema_name".into(), json!("docling_core.transforms.chunker.DocMeta"));
        meta.insert("version".into(), json!("1.0.0"));
        meta.insert("doc_items".into(), Value::Array(items));
        for key in ["headings", "captions"] {
            if let Some(value) = chunk.get(key).filter(|v| !v.is_null()) {
                meta.insert(key.into(), value.clone());
            }
        }
        if let Some(origin) = chunk["metadata"].get("origin").filter(|v| !v.is_null()) {
            meta.insert("origin".into(), without_nulls(origin));
        }
        let mut metadata = Map::new();
        metadata.insert("source".into(), Value::from(path));
        metadata.insert("dl_meta".into(), Value::Object(meta));
        let mut document = Document::new(text);
        document.metadata = metadata;
        documents.push(document);
    }
    Ok(documents)
}

#[async_trait]
impl BaseLoader for DoclingLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        let mut out = Vec::new();
        for path in &self.file_paths {
            out.extend(self.load_file(path).await?);
        }
        Ok(out)
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        stream::iter(self.file_paths.iter())
            .then(move |path| async move {
                match self.load_file(path).await {
                    Ok(docs) => stream::iter(docs.into_iter().map(Ok)).boxed(),
                    Err(e) => stream::iter([Err(e)]).boxed(),
                }
            })
            .flatten()
            .boxed()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn doc_items_dump_as_the_base_type() {
        let item = json!({
            "self_ref": "#/texts/2", "parent": {"$ref": "#/groups/0"}, "children": [],
            "content_layer": "body", "label": "text", "text": "Version 1.0", "orig": "Version 1.0",
            "formatting": null, "hyperlink": null,
            "meta": {"summary": null, "description": {"text": "d"}, "custom_x": 1},
            "prov": [{"page_no": 1, "bbox": {"l": 1.5, "t": 2.0, "r": 3.0, "b": 0.5,
                      "coord_origin": "BOTTOMLEFT"}, "charspan": [0, 11]}]
        });
        assert_eq!(
            doc_item_dump(&item),
            json!({
                "self_ref": "#/texts/2", "parent": {"$ref": "#/groups/0"}, "children": [],
                "content_layer": "body", "label": "text", "meta": {"custom_x": 1},
                "prov": [{"page_no": 1, "bbox": {"l": 1.5, "t": 2.0, "r": 3.0, "b": 0.5,
                          "coord_origin": "BOTTOMLEFT"}, "charspan": [0, 11]}]
            })
        );
    }

    #[test]
    fn chunks_become_documents() {
        let reply = json!({
            "chunks": [{"filename": "a.pdf", "chunk_index": 0, "text": "Title\nBody",
                        "headings": ["Title"], "captions": null, "doc_items": ["#/texts/0"],
                        "metadata": {"origin": {"mimetype": "application/pdf", "uri": null,
                                                "binary_hash": 14981478401387673002u64}}}],
            "documents": [{"kind": "ExportResult", "status": "success", "errors": [],
                           "content": {"json_content": {"texts": [
                               {"self_ref": "#/texts/0", "children": [], "label": "text",
                                "content_layer": "body", "prov": [], "text": "Body"}]}}}]
        });
        let docs = chunk_documents("a.pdf", &reply).unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].page_content, "Title\nBody");
        assert_eq!(
            Value::Object(docs[0].metadata.clone()),
            json!({"source": "a.pdf", "dl_meta": {
                "schema_name": "docling_core.transforms.chunker.DocMeta", "version": "1.0.0",
                "doc_items": [{"self_ref": "#/texts/0", "children": [], "label": "text",
                               "content_layer": "body", "prov": []}],
                "headings": ["Title"],
                "origin": {"mimetype": "application/pdf", "binary_hash": 14981478401387673002u64}}})
        );
        let failed = json!({"chunks": [], "documents": [{"status": "failure", "errors": ["x"]}]});
        assert!(chunk_documents("a.pdf", &failed).is_err());
    }
}
