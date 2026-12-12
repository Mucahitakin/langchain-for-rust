//! `detect_filetype` and `FileType` of `unstructured.file_utils`.

use std::io::{Cursor, Read};

use langchain_core::{Error, Result};

use super::super::unstructured_elements::{is_py_space, py_strip};
use super::{encoding, json, magic};

macro_rules! file_types {
    ($($name:ident: $shortname:expr, $extra:expr, $extensions:expr, $mimes:expr;)*) => {
        /// `FileType`, in the order of its members.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        #[allow(clippy::upper_case_acronyms)]
        pub(crate) enum FileType { $($name,)* }

        impl FileType {
            const ALL: &[Self] = &[$(Self::$name,)*];

            /// The name of the member.
            pub(crate) fn name(self) -> &'static str {
                match self { $(Self::$name => stringify!($name),)* }
            }

            /// `partitioner_shortname`
            pub(crate) fn shortname(self) -> Option<&'static str> {
                match self { $(Self::$name => $shortname,)* }
            }

            /// `extra_name`
            pub(crate) fn extra(self) -> &'static str {
                match self { $(Self::$name => $extra,)* }
            }

            fn extensions(self) -> &'static [&'static str] {
                match self { $(Self::$name => &$extensions,)* }
            }

            /// The canonical MIME type, then its aliases.
            fn mime_types(self) -> &'static [&'static str] {
                match self { $(Self::$name => &$mimes,)* }
            }
        }
    };
}

file_types! {
    BMP: Some("image"), "image", [".bmp"], ["image/bmp", "image/x-bmp", "image/x-ms-bmp"];
    CSV: Some("csv"), "csv", [".csv"], ["text/csv", "application/csv", "application/x-csv",
        "text/comma-separated-values", "text/x-comma-separated-values", "text/x-csv"];
    DOC: Some("doc"), "doc", [".doc"], ["application/msword"];
    DOCX: Some("docx"), "docx", [".docx"],
        ["application/vnd.openxmlformats-officedocument.wordprocessingml.document"];
    EML: Some("email"), "", [".eml", ".p7s"], ["message/rfc822"];
    EPUB: Some("epub"), "epub", [".epub"], ["application/epub", "application/epub+zip"];
    FLAC: Some("audio"), "audio", [".flac"], ["audio/flac", "audio/x-flac"];
    HEIC: Some("image"), "image", [".heic"], ["image/heic", "image/x-heic"];
    HTML: Some("html"), "", [".html", ".htm"], ["text/html"];
    JPG: Some("image"), "image", [".jpeg", ".jpg"], ["image/jpeg"];
    JSON: Some("json"), "", [".json"], ["application/json"];
    M4A: Some("audio"), "audio", [".m4a"], ["audio/mp4", "audio/x-m4a"];
    MD: Some("md"), "md", [".md", ".markdown"], ["text/markdown", "text/x-markdown"];
    MP3: Some("audio"), "audio", [".mp3"],
        ["audio/mpeg", "audio/mp3", "audio/x-mp3", "audio/x-mpeg"];
    MSG: Some("msg"), "msg", [".msg"], ["application/vnd.ms-outlook"];
    NDJSON: Some("ndjson"), "", [".ndjson"], ["application/x-ndjson"];
    ODT: Some("odt"), "odt", [".odt"], ["application/vnd.oasis.opendocument.text"];
    OGG: Some("audio"), "audio", [".ogg", ".oga"], ["audio/ogg", "audio/x-ogg"];
    OPUS: Some("audio"), "audio", [".opus"], ["audio/opus"];
    ORG: Some("org"), "org", [".org"], ["text/org"];
    PDF: Some("pdf"), "pdf", [".pdf"], ["application/pdf"];
    PNG: Some("image"), "image", [".png"], ["image/png"];
    PPT: Some("ppt"), "ppt", [".ppt"], ["application/vnd.ms-powerpoint"];
    PPTX: Some("pptx"), "pptx", [".pptx"],
        ["application/vnd.openxmlformats-officedocument.presentationml.presentation"];
    RST: Some("rst"), "rst", [".rst"], ["text/x-rst"];
    RTF: Some("rtf"), "rtf", [".rtf"], ["text/rtf", "application/rtf"];
    TIFF: Some("image"), "image", [".tiff"], ["image/tiff"];
    TSV: Some("tsv"), "tsv", [".tab", ".tsv"], ["text/tsv"];
    TXT: Some("text"), "", [".txt", ".text", ".c", ".cc", ".cpp", ".cs", ".cxx", ".go", ".java",
        ".js", ".log", ".php", ".py", ".rb", ".swift", ".ts", ".yaml", ".yml"],
        ["text/plain", "text/yaml", "application/x-yaml", "application/yaml", "text/x-yaml"];
    WAV: Some("audio"), "audio", [".wav"], ["audio/wav", "audio/vnd.wav", "audio/vnd.wave",
        "audio/wave", "audio/x-pn-wav", "audio/x-wav"];
    WEBM: Some("audio"), "audio", [".webm"], ["audio/webm"];
    WEBP: Some("image"), "image", [".webp"], ["image/webp"];
    XLS: Some("xlsx"), "xlsx", [".xls"], ["application/vnd.ms-excel"];
    XLSX: Some("xlsx"), "xlsx", [".xlsx"],
        ["application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"];
    XML: Some("xml"), "", [".xml"], ["application/xml", "text/xml"];
    ZIP: None, "", [".zip"], ["application/zip"];
    UNK: None, "", [], ["application/octet-stream"];
    EMPTY: None, "", [], ["inode/x-empty"];
}

impl FileType {
    /// `mime_type`
    pub(crate) fn mime_type(self) -> &'static str {
        self.mime_types().first().copied().unwrap_or_default()
    }

    /// `from_extension`
    fn from_extension(extension: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|t| t.extensions().contains(&extension))
    }

    /// `from_mime_type`
    pub(crate) fn from_mime_type(mime: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|t| t.mime_types().contains(&mime))
    }
}

/// `os.path.splitext(path)[1].lower()`
pub(crate) fn extension(path: &str) -> String {
    let name = path.rsplit(super::is_separator).next().unwrap_or_default();
    let start = name.len() - name.trim_start_matches('.').len();
    name[start..].rfind('.').map(|dot| name[start + dot..].to_lowercase()).unwrap_or_default()
}

/// `_OleFileDetector`
fn ole_file_type(data: &[u8]) -> Result<Option<FileType>> {
    if !data.starts_with(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1") {
        return Ok(None);
    }
    let file = cfb::CompoundFile::open(Cursor::new(data))
        .map_err(|e| Error::Parse(format!("invalid OLE file: {e}")))?;
    let found =
        file.read_root_storage().filter(cfb::Entry::is_stream).find_map(|entry| {
            match entry.name() {
                "WordDocument" => Some(FileType::DOC),
                "PowerPoint Document" => Some(FileType::PPT),
                "Workbook" => Some(FileType::XLS),
                "__properties_version1.0" => Some(FileType::MSG),
                _ => None,
            }
        });
    Ok(found)
}

/// `zipfile.is_zipfile`: an end-of-central-directory record at the end, or
/// before an archive comment.
fn is_zipfile(data: &[u8]) -> bool {
    const MAGIC: &[u8] = b"PK\x05\x06";
    let start = data.len().saturating_sub(22 + (1 << 16));
    data.len() >= 22 && data[start..data.len() - 18].windows(4).any(|w| w == MAGIC)
}

pub(crate) fn zip_error(error: &zip::result::ZipError) -> Error {
    Error::Parse(format!("invalid zip file: {error}"))
}

/// `_ZipFileDetector`
fn zip_file_type(data: &[u8]) -> Result<Option<FileType>> {
    if !is_zipfile(data) {
        return Ok(None);
    }
    let mut archive = zip::ZipArchive::new(Cursor::new(data)).map_err(|e| zip_error(&e))?;
    let names: Vec<String> = archive
        .file_names()
        .map(|name| name.map(std::borrow::Cow::into_owned).map_err(|e| zip_error(&e)))
        .collect::<Result<_>>()?;
    for (prefix, file_type) in [
        ("word/document", FileType::DOCX),
        ("xl/workbook", FileType::XLSX),
        ("ppt/presentation", FileType::PPTX),
    ] {
        let matches = |name: &String| {
            name.strip_prefix(prefix)
                .and_then(|rest| rest.strip_suffix(".xml"))
                .is_some_and(|middle| !middle.contains('\n'))
        };
        if names.iter().any(matches) {
            return Ok(Some(file_type));
        }
    }
    if names.iter().any(|name| name == "mimetype") {
        let mut mime = String::new();
        archive
            .by_name("mimetype")
            .map_err(|e| zip_error(&e))?
            .read_to_string(&mut mime)
            .map_err(|e| Error::Parse(e.to_string()))?;
        return Ok(FileType::from_mime_type(py_strip(&mime)));
    }
    Ok(Some(FileType::ZIP))
}

/// `text_head`: the first 4096 bytes decoded, without a BOM.
fn text_head(data: &[u8]) -> Result<String> {
    let head = &data[..data.len().min(4096)];
    let text = match std::str::from_utf8(head) {
        Ok(text) => text.to_owned(),
        // -- a character cut off at the end of the head --
        Err(e) if e.error_len().is_none() && head.len() < data.len() => {
            String::from_utf8_lossy(&head[..e.valid_up_to()]).into_owned()
        }
        Err(_) => encoding::detect_file_encoding(head)?,
    };
    Ok(text.strip_prefix('\u{feff}').map(str::to_owned).unwrap_or(text))
}

/// `_is_csv`
fn is_csv(head: &str) -> bool {
    let lines = json::split_lines(py_strip(head));
    let commas = |line: &str| {
        // `(?=(?:[^"]*"[^"]*")*[^"]*$),`: commas with an even number of
        // quotes after them.
        let mut quotes = line.matches('"').count();
        let mut count = 0;
        for c in line.chars() {
            match c {
                '"' => quotes -= 1,
                ',' if quotes.is_multiple_of(2) => count += 1,
                _ => {}
            }
        }
        count
    };
    let lines = &lines[..lines.len().min(10)];
    lines.len() >= 2
        && lines.iter().all(|line| line.contains(','))
        && lines.iter().all(|line| commas(line) == commas(lines[0]))
}

/// `EMAIL_HEAD_RE.match`
fn is_eml(head: &str) -> bool {
    static RE: std::sync::OnceLock<Option<regex::Regex>> = std::sync::OnceLock::new();
    RE.get_or_init(|| {
        regex::Regex::new(
            r"^(MIME-Version: 1.0(.*)?\n)?Date:.*\nMessage-ID:.*\nSubject:.*\nFrom:.*\nTo:.*",
        )
        .ok()
    })
    .as_ref()
    .is_some_and(|re| re.is_match(head))
}

/// `_is_json`
fn is_json(data: &[u8], head: &str) -> Result<bool> {
    if !head.trim_start_matches(is_py_space).starts_with(['[', '{']) {
        return Ok(false);
    }
    // `json.load` of a binary file: UTF-8, UTF-16 or UTF-32, strictly.
    let wide = data.starts_with(b"\xff\xfe") || data.starts_with(b"\xfe\xff") || data.contains(&0);
    let text = if wide {
        encoding::detect_file_encoding(data)?
    } else {
        let data = data.strip_prefix(b"\xef\xbb\xbf").unwrap_or(data);
        encoding::utf_8(data)?.to_owned()
    };
    Ok(json::is_json(&text))
}

/// `_TextFileDifferentiator`
fn text_file_type(data: &[u8], mime: &str, extension: &str) -> Result<FileType> {
    const TRUSTED: &[&str] = &[
        ".csv",
        ".eml",
        ".html",
        ".json",
        ".markdown",
        ".md",
        ".ndjson",
        ".org",
        ".p7s",
        ".rst",
        ".rtf",
        ".tab",
        ".tsv",
    ];
    if TRUSTED.contains(&extension) {
        return Ok(FileType::from_extension(extension).unwrap_or(FileType::TXT));
    }
    let head = text_head(data)?;
    Ok(if is_json(data, &head)? {
        FileType::JSON
    } else if is_csv(&head) {
        FileType::CSV
    } else if is_eml(&head) {
        FileType::EML
    } else if matches!(extension, ".text" | ".txt") {
        FileType::TXT
    } else {
        FileType::from_mime_type(mime).unwrap_or(FileType::TXT)
    })
}

/// `_file_type_from_guessed_mime_type`
fn guessed_file_type(data: &[u8], extension: &str) -> Result<Option<FileType>> {
    let mime = magic::mime_type(data);
    if mime.ends_with("xml") {
        let html = matches!(extension, ".html" | ".htm");
        return Ok(Some(if html { FileType::HTML } else { FileType::XML }));
    }
    if mime == "message/rfc822" || mime.starts_with("text") {
        return text_file_type(data, mime, extension).map(Some);
    }
    if mime.ends_with("empty") {
        return Ok(Some(FileType::EMPTY));
    }
    if mime.ends_with("json") && extension == ".ndjson" {
        return Ok(Some(FileType::NDJSON));
    }
    Ok(FileType::from_mime_type(mime).filter(|t| *t != FileType::UNK))
}

/// `_disambiguate_json_file_type`
fn json_file_type(data: &[u8], extension: &str) -> FileType {
    const MAX: usize = 1024 * 1024;
    let truncated = data.len() > MAX + 1;
    let head = &data[..data.len().min(MAX + 1)];
    // -- `decode("utf-8", errors="ignore")` --
    let text: String = head.utf8_chunks().map(|chunk| chunk.valid()).collect();
    let values = |text: &str| json::line_values(text).map_or(0, |values| values.len());
    if extension == ".ndjson" && values(&text) > 0 {
        return FileType::NDJSON;
    }
    if truncated {
        let complete = text.rsplit_once('\n').map_or("", |(lines, _)| lines);
        return if values(complete) > 0 { FileType::NDJSON } else { FileType::JSON };
    }
    if json::loads(&text).is_none() && values(&text) >= 2 {
        return FileType::NDJSON;
    }
    FileType::JSON
}

/// `detect_filetype(file=..., content_type=..., metadata_file_path=...)`
pub(crate) fn detect(
    data: &[u8],
    content_type: Option<&str>,
    filename: Option<&str>,
) -> Result<FileType> {
    use FileType::{DOC, DOCX, EPUB, JSON, MSG, ODT, PPT, PPTX, UNK, XLS, XLSX, ZIP};
    let extension = filename.map(extension).unwrap_or_default();
    let mut found = ole_file_type(data)?;
    if found.is_none() {
        found = zip_file_type(data)?;
    }
    if found.is_none() {
        // -- types that the checks above would have found are wrong --
        found = content_type
            .and_then(|c| FileType::from_mime_type(&c.to_lowercase()))
            .filter(|t| ![UNK, DOC, MSG, PPT, XLS, DOCX, EPUB, ODT, PPTX, XLSX, ZIP].contains(t));
    }
    if found.is_none() {
        found = guessed_file_type(data, &extension)?;
    }
    let found = found.or_else(|| FileType::from_extension(&extension)).unwrap_or(UNK);
    Ok(if found == JSON { json_file_type(data, &extension) } else { found })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn of(data: &[u8], name: &str) -> FileType {
        detect(data, None, Some(name)).unwrap()
    }

    #[test]
    fn detects() {
        assert_eq!(extension("a.b/c"), "");
        assert_eq!(extension("..a.TAR.Gz"), ".gz");
        assert_eq!(extension(".bashrc"), "");
        assert_eq!(of(b"a,b\n1,2", "x"), FileType::CSV);
        assert_eq!(of(b"a,b\n1,2", "x.md"), FileType::MD);
        assert_eq!(of(b"a,b,c\n1,2", "x"), FileType::TXT);
        assert_eq!(of(b"", "x.pdf"), FileType::EMPTY);
        assert_eq!(of(b"\0\x01", "x.pdf"), FileType::PDF);
        assert_eq!(of(b"\0\x01", "x.exe"), FileType::UNK);
        assert_eq!(of(b"fn main() {}", "x.rs"), FileType::TXT);
        assert_eq!(of(b"<?xml version='1.0'?><a/>", "x.txt"), FileType::XML);
        assert_eq!(of(b"<?xml version='1.0'?><a/>", "x.htm"), FileType::HTML);
        assert_eq!(of(b"[1, 2]", "x.txt"), FileType::JSON);
        assert_eq!(of(b"{\"a\":1}", "x.ndjson"), FileType::NDJSON);
        assert_eq!(of(b"{\"a\":1}\n{\"a\":2}", "x"), FileType::NDJSON);
        assert_eq!(of(b"{\"a\":1}\n{\"a\":2}", "x.json"), FileType::NDJSON);
        assert_eq!(of(b"3", "x.json"), FileType::JSON);
        let head = b"Date: 1\nMessage-ID: 2\nSubject: 3\nFrom: 4\nTo: 5\n";
        assert_eq!(of(head, "x"), FileType::EML);
        let rfc = Some("message/rfc822");
        assert_eq!(detect(b"MIME-Version: 1.0", rfc, None).unwrap(), FileType::EML);
        assert_eq!(FileType::PDF.name(), "PDF");
    }
}
