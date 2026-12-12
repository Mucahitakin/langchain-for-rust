//! `unstructured.partition.auto.partition` for the attachments of e-mails:
//! the file type is detected from the bytes, the asserted content type and
//! the file name, and the file goes to the partitioner of its type
//! (unstructured 0.27.39).
//!
//! A type without a partitioner fails with `UnsupportedFileFormatError`, and
//! one whose dependencies are missing with `ImportError` or
//! `FileNotFoundError`; `partition_email` and `partition_msg` skip such an
//! attachment with a warning. Every other error fails the whole message.
//! PDF files, images and audio are reported as Python does when the
//! packages that read them are not installed.

mod convert;
mod csv;
mod docx;
mod docx_labels;
mod dom;
mod encoding;
mod filetype;
mod html_table;
mod json;
mod magic;
mod markdown;
mod markdown_html;
mod markdown_inline;
pub(super) mod mime;
mod msg;
mod opc;
mod pptx;
mod xml;

use langchain_core::{Error, Result};
use serde_json::{Map, Value};

use super::unstructured_elements::{
    Element, LanguageOptions, UnstructuredMode, apply_metadata, assign_ids, set_element_hierarchy,
};
use super::unstructured_email::{
    ContentSource, element_from_text, partition_email, partition_text,
};
use super::unstructured_excel::UnstructuredExcelLoader;
use super::unstructured_html::{HtmlOptions, partition_html};
use filetype::FileType;

/// The keyword arguments every partitioner takes.
pub(super) struct Arguments<'a> {
    pub languages: &'a LanguageOptions,
    pub html: HtmlOptions,
}

/// An error of a partitioner.
pub(super) enum Failure {
    /// One of `EXPECTED_ATTACHMENT_ERRORS`: the attachment is skipped.
    Skip(String),
    /// Any other one.
    Fail(Error),
}

impl From<Error> for Failure {
    fn from(error: Error) -> Self {
        Self::Fail(error)
    }
}

/// `os.sep` and, on Windows, `os.altsep`.
pub(super) fn is_separator(c: char) -> bool {
    c == '/' || (cfg!(windows) && c == '\\')
}

/// The metadata `ElementMetadata(filename=...)` and `apply_metadata` give:
/// the file name split from its directory, `last_modified` and `filetype`.
fn common_metadata(
    filename: Option<&str>,
    last_modified: Option<&str>,
    filetype: FileType,
) -> Map<String, Value> {
    let mut common = Map::new();
    if let Some(path) = filename.filter(|f| !f.is_empty()) {
        let (directory, name) = match path.rfind(is_separator) {
            Some(i) => {
                let head = path[..=i].trim_end_matches(is_separator);
                (if head.is_empty() { &path[..=i] } else { head }, &path[i + 1..])
            }
            None => ("", path),
        };
        for (key, value) in [("file_directory", directory), ("filename", name)] {
            if !value.is_empty() {
                common.insert(key.into(), Value::from(value));
            }
        }
    }
    if let Some(last_modified) = last_modified {
        common.insert("last_modified".into(), Value::from(last_modified));
    }
    common.insert("filetype".into(), Value::from(filetype.mime_type()));
    common
}

/// `check_language_args(languages or [], None)`: `["auto"]` when it is among
/// the languages, else their Tesseract codes; `None` (which detects them)
/// when nothing is left, as for `[""]`.
fn check_languages(languages: &LanguageOptions) -> LanguageOptions {
    let codes = languages.languages.as_ref().and_then(|languages| {
        if languages.iter().any(|l| l == "auto") {
            return Some(vec!["auto".to_owned()]);
        }
        let codes: Vec<&str> = languages
            .iter()
            .map(|lang| {
                let lower = lang.to_lowercase();
                super::unstructured_lang_tables::TESSERACT_LANGUAGES_AND_CODES
                    .iter()
                    .find(|(name, _)| *name == lower)
                    .map_or(lang.as_str(), |(_, code)| *code)
            })
            .collect();
        let joined = codes.join("+").replace(['"', '\'', '[', ']'], "");
        (!joined.is_empty()).then(|| joined.split('+').map(str::to_owned).collect())
    });
    LanguageOptions { languages: codes, ..languages.clone() }
}

/// `partition(file=..., metadata_filename=..., metadata_last_modified=...,
/// content_type=...)`
fn partition(
    data: &[u8],
    filename: Option<&str>,
    last_modified: Option<&str>,
    content_type: Option<&str>,
    arguments: &Arguments<'_>,
) -> std::result::Result<Vec<Element>, Failure> {
    let file_type = filetype::detect(data, content_type, filename)?;
    let Some(shortname) = file_type.shortname() else {
        if file_type == FileType::EMPTY {
            return Ok(Vec::new());
        }
        return Err(Failure::Skip(format!(
            "UnsupportedFileFormatError: Partitioning is not supported for the FileType.{} file \
             type.",
            file_type.name()
        )));
    };
    let languages = check_languages(arguments.languages);
    let arguments = &Arguments { languages: &languages, html: arguments.html };
    let common = common_metadata(filename, last_modified, file_type);
    let finish = |mut elements: Vec<Element>| {
        apply_metadata(&mut elements, arguments.languages, &common);
        Ok(elements)
    };
    match shortname {
        "text" => finish(partition_text(&encoding::detect_file_encoding(data)?)?),
        "html" => finish(partition_html(&encoding::detect_file_encoding(data)?, arguments.html)?),
        "md" => {
            let html = markdown::to_html(&encoding::detect_file_encoding(data)?);
            finish(partition_html(&html, arguments.html)?)
        }
        "xml" => {
            let texts = xml::leaf_texts(data)?;
            finish(texts.iter().map(|text| element_from_text(text)).collect::<Result<_>>()?)
        }
        "msg" => Ok(msg::partition_msg(data, filename, last_modified, arguments)?),
        "csv" | "tsv" => {
            let Some((text, html)) = csv::table(data, shortname == "tsv")? else {
                return Ok(Vec::new());
            };
            let mut table = Element::new("Table", text);
            table.metadata.insert("text_as_html".into(), Value::from(html));
            finish(vec![table])
        }
        "xlsx" => {
            let loader = UnstructuredExcelLoader::new("", UnstructuredMode::Elements)
                .with_languages(arguments.languages.clone());
            Ok(loader.elements_with_metadata(data.to_vec(), &common)?)
        }
        "docx" => finish(docx::partition_docx(data)?),
        "pptx" => finish(pptx::partition_pptx(data)?),
        "epub" | "org" | "rst" | "rtf" => {
            finish(partition_html(&convert::to_html(data, shortname)?, arguments.html)?)
        }
        "odt" | "doc" | "ppt" => {
            partition_converted(data, filename, last_modified, file_type, arguments)
        }
        "json" | "ndjson" => Ok(partition_json(data, shortname == "ndjson", &common)?),
        "email" => Ok(partition_email(
            data,
            arguments,
            common,
            last_modified.is_some(),
            ContentSource::Html,
            true,
        )?),
        _ => Err(Failure::Skip(format!(
            "ImportError: partition_{shortname}() is not available because one or more \
             dependencies are not installed. Use: pip install \"unstructured[{}]\" (including \
             quotes) to install the required dependencies",
            file_type.extra()
        ))),
    }
}

/// `partition_odt`, `partition_doc` and `partition_ppt`, which convert the
/// file in a temporary directory.
fn partition_converted(
    data: &[u8],
    filename: Option<&str>,
    last_modified: Option<&str>,
    file_type: FileType,
    arguments: &Arguments<'_>,
) -> std::result::Result<Vec<Element>, Failure> {
    let read = |path: &std::path::Path| {
        std::fs::read(path).map_err(|error| {
            let message = format!("no such file or directory: '{}': {error}", path.display());
            if file_type == FileType::PPT {
                // -- the `PackageNotFoundError` of python-pptx --
                Failure::Fail(Error::InvalidInput(format!("PackageNotFoundError: {message}")))
            } else {
                Failure::Skip(format!("FileNotFoundError: {message}"))
            }
        })
    };
    let directory = convert::TemporaryDirectory::new()?;
    let directory = directory.path();
    let write = |name: &str| {
        let path = directory.join(name);
        std::fs::write(&path, data).map_err(|e| Error::InvalidInput(format!("OSError: {e}")))?;
        Ok::<_, Error>(path)
    };
    // -- the elements, and the path that stands for a missing name --
    let (mut elements, path) = match file_type {
        FileType::ODT => {
            let target = convert::odt_to_docx(data, directory)?;
            (docx::partition_docx(&read(&target)?)?, target)
        }
        FileType::DOC => {
            let filter = "docx:MS Word 2007 XML";
            convert::office(&write("document.doc")?, directory, filter)?;
            let target = directory.join("document.docx");
            (docx::partition_docx(&read(&target)?)?, target)
        }
        _ => {
            let source = write("tmp_file")?;
            convert::office(&source, directory, "pptx:Impress MS PowerPoint 2007 XML")?;
            (pptx::partition_pptx(&read(&directory.join("tmp_file.pptx"))?)?, source)
        }
    };
    let path = path.to_string_lossy();
    let named = filename.filter(|name| !name.is_empty()).unwrap_or(&path);
    let common = common_metadata(Some(named), last_modified, file_type);
    apply_metadata(&mut elements, arguments.languages, &common);
    if file_type != FileType::ODT {
        // -- `element.metadata.filename = metadata_filename` --
        for element in &mut elements {
            match filename {
                Some(name) => element.metadata.insert("filename".into(), Value::from(name)),
                None => element.metadata.remove("filename"),
            };
        }
    }
    Ok(elements)
}

/// `partition_json` and `partition_ndjson`, which detect no languages.
fn partition_json(data: &[u8], lines: bool, common: &Map<String, Value>) -> Result<Vec<Element>> {
    let text = encoding::detect_file_encoding(data)?;
    let (mut elements, rehydrated) =
        if lines { (json::partition_ndjson(&text)?, false) } else { json::partition_json(&text)? };
    if !rehydrated {
        for (i, element) in elements.iter_mut().enumerate() {
            // -- stands for the UUID of the element --
            element.element_id.get_or_insert_with(|| format!("element {i}"));
        }
        set_element_hierarchy(&mut elements);
    }
    for element in &mut elements {
        let attached = element.metadata.contains_key("attached_to_filename");
        for (key, value) in common {
            // -- the date and the type are set on elements of attachments too --
            if !attached || key == "last_modified" || key == "filetype" {
                element.metadata.insert(key.clone(), value.clone());
            }
        }
        for key in ["url", "data_source"] {
            element.metadata.remove(key);
        }
    }
    if !rehydrated {
        let ids = assign_ids(&mut elements);
        let old: Vec<Option<String>> = elements.iter().map(|e| e.element_id.clone()).collect();
        for (element, id) in elements.iter_mut().zip(&ids) {
            // -- `parent_id` follows the element it names --
            let parent = element.metadata.get("parent_id").and_then(Value::as_str);
            if let Some(i) = parent.and_then(|p| old.iter().rposition(|o| o.as_deref() == Some(p)))
            {
                element.metadata.insert("parent_id".into(), Value::from(ids[i].clone()));
            }
            element.element_id = Some(id.clone());
        }
    }
    Ok(elements)
}

/// `partition()` of an attachment, without elements when Python skips it.
pub(super) fn partition_attachment(
    data: &[u8],
    filename: Option<&str>,
    last_modified: Option<&str>,
    content_type: Option<&str>,
    arguments: &Arguments<'_>,
) -> Result<Vec<Element>> {
    match partition(data, filename, last_modified, content_type, arguments) {
        Ok(elements) => Ok(elements),
        Err(Failure::Fail(error)) => Err(error),
        Err(Failure::Skip(reason)) => {
            tracing::warn!("Skipping attachment {}: {reason}", filename.unwrap_or("None"));
            Ok(Vec::new())
        }
    }
}

/// `attached_to_filename` of the elements of an attachment: the name of the
/// message it is attached to, removed when there is none.
pub(super) fn attach(elements: &mut [Element], message: Option<&Value>) {
    for element in elements {
        match message {
            Some(name) => {
                element.metadata.insert("attached_to_filename".into(), name.clone());
            }
            None => {
                element.metadata.remove("attached_to_filename");
            }
        }
    }
}
