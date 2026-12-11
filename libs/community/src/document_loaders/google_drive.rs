//! Google Drive loader (langchain-google-community `GoogleDriveLoader`)
//! over the Drive v3 and Sheets v4 REST APIs.
//!
//! Google Docs and Slides are exported as plain text, each Sheet row is a
//! document, PDFs become one document per page and, with a
//! [`file_loader`](GoogleDriveLoader::with_file_loader), any file goes to
//! that loader.

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::{BaseLoader, Document, Error, Result};
pub use langchain_google_vertexai::GoogleCredentials;
use langchain_http::{HttpClient, HttpConfig, TokenSource};
use serde::Deserialize;
use serde_json::Value;

use super::common::{percent_encode, query_string};

const DRIVE_ENDPOINT: &str = "https://www.googleapis.com";
const SHEETS_ENDPOINT: &str = "https://sheets.googleapis.com";
const FOLDER: &str = "application/vnd.google-apps.folder";
const DOCUMENT: &str = "application/vnd.google-apps.document";
const PRESENTATION: &str = "application/vnd.google-apps.presentation";
const SPREADSHEET: &str = "application/vnd.google-apps.spreadsheet";
const PDF: &str = "application/pdf";

/// The scopes the loader accepts (`VALID_SCOPES`).
pub const VALID_SCOPES: [&str; 5] = [
    "https://www.googleapis.com/auth/drive.file",
    "https://www.googleapis.com/auth/drive.readonly",
    "https://www.googleapis.com/auth/drive.meet.readonly",
    "https://www.googleapis.com/auth/drive.metadata.readonly",
    "https://www.googleapis.com/auth/drive.metadata",
];

/// A loader of the bytes of one file (`file_loader_cls(file=..., **kwargs)`).
pub type FileLoader = Arc<dyn Fn(Vec<u8>) -> Result<Vec<Document>> + Send + Sync>;

/// What to load: a folder or lists of ids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DriveSource {
    /// Every file of a folder (`folder_id`).
    Folder(String),
    /// Google Docs, Sheets or Slides by id (`document_ids`).
    Documents(Vec<String>),
    /// Files by id (`file_ids`).
    Files(Vec<String>),
}

/// Maps the short names of `file_types` to MIME types, as the validator.
pub fn file_type_mime(file_type: &str) -> Result<String> {
    let mime = match file_type {
        "document" => DOCUMENT,
        "sheet" => SPREADSHEET,
        "pdf" => PDF,
        "presentation" => PRESENTATION,
        full if [DOCUMENT, SPREADSHEET, PDF, PRESENTATION].contains(&full) => full,
        other => {
            return Err(Error::InvalidInput(format!(
                "Given file type {other} is not supported. Supported values are: \
                 ['document', 'sheet', 'pdf', 'presentation']; and their full-form names: \
                 ['{DOCUMENT}', '{SPREADSHEET}', '{PDF}', '{PRESENTATION}']"
            )));
        }
    };
    Ok(mime.to_owned())
}

/// Loads Google Drive files.
#[derive(Clone)]
pub struct GoogleDriveLoader {
    drive: HttpClient,
    sheets: HttpClient,
    source: DriveSource,
    recursive: bool,
    file_types: Option<Vec<String>>,
    load_trashed_files: bool,
    file_loader: Option<FileLoader>,
    load_auth: bool,
    load_extended_metadata: bool,
}

impl fmt::Debug for GoogleDriveLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GoogleDriveLoader")
            .field("source", &self.source)
            .field("recursive", &self.recursive)
            .field("file_types", &self.file_types)
            .field("load_trashed_files", &self.load_trashed_files)
            .field("load_auth", &self.load_auth)
            .field("load_extended_metadata", &self.load_extended_metadata)
            .finish_non_exhaustive()
    }
}

/// Where credentials come from, as `_load_credentials`.
#[derive(Debug, Clone)]
pub struct DriveCredentialPaths {
    /// Service account key (`service_account_key`), default
    /// `~/.credentials/keys.json`.
    pub service_account_key: PathBuf,
    /// Stored user token (`token_path`), default `~/.credentials/token.json`.
    pub token_path: PathBuf,
    /// OAuth client secrets of the installed-app flow (`credentials_path`).
    pub credentials_path: PathBuf,
    /// Scopes (`scopes`), default `drive.file`.
    pub scopes: Vec<String>,
}

impl Default for DriveCredentialPaths {
    fn default() -> Self {
        let home = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(PathBuf::from)
            .unwrap_or_default()
            .join(".credentials");
        Self {
            service_account_key: home.join("keys.json"),
            token_path: home.join("token.json"),
            credentials_path: home.join("credentials.json"),
            scopes: vec![VALID_SCOPES[0].to_owned()],
        }
    }
}

impl DriveCredentialPaths {
    /// Resolves credentials as `_load_credentials`: the service account key
    /// when it exists, else the stored token, else `credentials`, else
    /// application default credentials. The installed-app OAuth flow
    /// (browser consent) is not run: it is an error.
    pub fn load(&self, credentials: Option<GoogleCredentials>) -> Result<GoogleCredentials> {
        if self.scopes.is_empty() {
            return Err(Error::InvalidInput("At least one scope must be provided".into()));
        }
        if let Some(bad) = self.scopes.iter().find(|s| !VALID_SCOPES.contains(&s.as_str())) {
            return Err(Error::InvalidInput(format!(
                "Invalid scope: {bad}. Valid scopes are: {}",
                VALID_SCOPES.join(", ")
            )));
        }
        let scopes: Vec<&str> = self.scopes.iter().map(String::as_str).collect();
        if self.service_account_key.exists() {
            return GoogleCredentials::from_file(&self.service_account_key)?.with_scopes(&scopes);
        }
        if self.token_path.exists() {
            return authorized_user_token(&self.token_path);
        }
        if let Some(credentials) = credentials {
            return Ok(credentials);
        }
        if std::env::var_os("GOOGLE_APPLICATION_CREDENTIALS").is_none() {
            return GoogleCredentials::application_default()?.with_scopes(&scopes);
        }
        Err(Error::Config(format!(
            "no Google Drive credentials: the installed-app OAuth flow of {} is interactive; \
             store its token at {}",
            self.credentials_path.display(),
            self.token_path.display()
        )))
    }
}

/// Reads a token file written by `Credentials.to_json()` (it has no `type`).
fn authorized_user_token(path: &Path) -> Result<GoogleCredentials> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::Config(format!("cannot read {}: {e}", path.display())))?;
    let mut value: Value = serde_json::from_str(&text)
        .map_err(|_| Error::Config(format!("{} is not valid JSON", path.display())))?;
    if let Some(object) = value.as_object_mut() {
        object.entry("type").or_insert_with(|| Value::from("authorized_user"));
    }
    GoogleCredentials::from_json(&value.to_string())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DriveFile {
    id: String,
    #[serde(default)]
    mime_type: Option<String>,
    #[serde(default)]
    trashed: bool,
}

#[derive(Deserialize)]
struct FileList {
    #[serde(default)]
    files: Vec<DriveFile>,
}

impl GoogleDriveLoader {
    /// A loader of `source` with `credentials`.
    pub fn new(source: DriveSource, credentials: &GoogleCredentials) -> Result<Self> {
        let token: Arc<dyn TokenSource> = Arc::new(credentials.clone());
        Self::with_config(
            source,
            HttpConfig::new(DRIVE_ENDPOINT),
            HttpConfig::new(SHEETS_ENDPOINT),
            Some(token),
        )
    }

    /// Uses other endpoints (`drive.base_url` is the Drive host, such as
    /// `https://www.googleapis.com`; `sheets.base_url` the Sheets host) and
    /// tokens from `token`.
    pub fn with_config(
        source: DriveSource,
        drive: HttpConfig,
        sheets: HttpConfig,
        token: Option<Arc<dyn TokenSource>>,
    ) -> Result<Self> {
        match &source {
            DriveSource::Folder(id) if id.is_empty() => {
                return Err(Error::InvalidInput(
                    "Must specify either folder_id, document_ids, or file_ids".into(),
                ));
            }
            DriveSource::Documents(ids) | DriveSource::Files(ids) if ids.is_empty() => {
                return Err(Error::InvalidInput(
                    "Must specify either folder_id, document_ids, or file_ids".into(),
                ));
            }
            _ => {}
        }
        let mut drive = HttpClient::new("google_drive", drive)?;
        let mut sheets = HttpClient::new("google_sheets", sheets)?;
        if let Some(token) = token {
            drive = drive.with_token_source("authorization", "Bearer ", Arc::clone(&token));
            sheets = sheets.with_token_source("authorization", "Bearer ", token);
        }
        Ok(Self {
            drive,
            sheets,
            source,
            recursive: false,
            file_types: None,
            load_trashed_files: false,
            file_loader: None,
            load_auth: false,
            load_extended_metadata: false,
        })
    }

    /// Descends into sub-folders (`recursive`).
    #[must_use]
    pub fn with_recursive(mut self, recursive: bool) -> Self {
        self.recursive = recursive;
        self
    }

    /// Loads only these types (`file_types`): short names (`document`,
    /// `sheet`, `pdf`, `presentation`) or their MIME types. Only with a
    /// folder.
    pub fn with_file_types(mut self, file_types: &[&str]) -> Result<Self> {
        if !matches!(self.source, DriveSource::Folder(_)) {
            return Err(Error::InvalidInput(
                "file_types can only be given when folder_id is given, (not when document_ids \
                 or file_ids are given)."
                    .into(),
            ));
        }
        self.file_types =
            Some(file_types.iter().map(|t| file_type_mime(t)).collect::<Result<Vec<_>>>()?);
        Ok(self)
    }

    /// Loads trashed files too (`load_trashed_files`).
    #[must_use]
    pub fn with_load_trashed_files(mut self, load: bool) -> Self {
        self.load_trashed_files = load;
        self
    }

    /// Loads every file with `loader` (`file_loader_cls`).
    #[must_use]
    pub fn with_file_loader(mut self, loader: FileLoader) -> Self {
        self.file_loader = Some(loader);
        self
    }

    /// Adds `authorized_identities` (`load_auth`).
    #[must_use]
    pub fn with_load_auth(mut self, load: bool) -> Self {
        self.load_auth = load;
        self
    }

    /// Adds `owner`, `size` and `full_path` (`load_extended_metadata`).
    #[must_use]
    pub fn with_load_extended_metadata(mut self, load: bool) -> Self {
        self.load_extended_metadata = load;
        self
    }

    fn file_path(id: &str) -> String {
        format!("/drive/v3/files/{}", percent_encode(id, false))
    }

    async fn identities(&self, id: &str) -> Vec<String> {
        #[derive(Deserialize)]
        struct Permission {
            id: String,
        }
        #[derive(Deserialize)]
        struct Permissions {
            #[serde(default)]
            permissions: Vec<Permission>,
        }
        let base = format!("{}/permissions", Self::file_path(id));
        let Ok(list) = self.drive.get_json::<Permissions>(&base).await else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for permission in list.permissions {
            let path = format!(
                "{base}/{}?{}",
                percent_encode(&permission.id, false),
                query_string(&[("fields", "emailAddress")])
            );
            match self.drive.get_json::<Value>(&path).await {
                Ok(value) => {
                    if let Some(email) = value.get("emailAddress").and_then(Value::as_str)
                        && !email.is_empty()
                    {
                        out.push(email.to_owned());
                    }
                }
                Err(_) => return Vec::new(),
            }
        }
        out
    }

    async fn fields(&self, id: &str, fields: &str) -> Result<Value> {
        let path = format!("{}?{}", Self::file_path(id), query_string(&[("fields", fields)]));
        self.drive.get_json(&path).await
    }

    async fn extended(&self, id: &str) -> (Value, Value, String) {
        let size = match self.fields(id, "size").await {
            Ok(v) => v.get("size").cloned().unwrap_or(Value::Null),
            Err(_) => Value::from("unknown"),
        };
        let owner = match self.fields(id, "owners").await {
            Ok(v) => v
                .pointer("/owners/0/emailAddress")
                .cloned()
                .unwrap_or_else(|| Value::from("unknown")),
            Err(_) => Value::from("unknown"),
        };
        let mut names = Vec::new();
        let mut current = id.to_owned();
        loop {
            let Ok(file) = self.fields(&current, "name, parents").await else { break };
            names.push(file.get("name").and_then(Value::as_str).unwrap_or_default().to_owned());
            match file.pointer("/parents/0").and_then(Value::as_str) {
                Some(parent) => current = parent.to_owned(),
                None => break,
            }
        }
        names.reverse();
        (owner, size, names.join("/"))
    }

    async fn extra_metadata(&self, id: &str) -> Vec<(&'static str, Value)> {
        let mut extra = Vec::new();
        if self.load_auth {
            extra.push(("authorized_identities", Value::from(self.identities(id).await)));
        }
        if self.load_extended_metadata {
            let (owner, size, full_path) = self.extended(id).await;
            extra.push(("owner", owner));
            extra.push(("size", size));
            extra.push(("full_path", Value::from(full_path)));
        }
        extra
    }

    async fn load_sheet(&self, id: &str) -> Result<Vec<Document>> {
        let spreadsheet: Value = self
            .sheets
            .get_json(&format!("/v4/spreadsheets/{}", percent_encode(id, false)))
            .await?;
        let extra = self.extra_metadata(id).await;
        let title = spreadsheet.pointer("/properties/title").and_then(Value::as_str).unwrap_or("");
        let mut documents = Vec::new();
        for sheet in spreadsheet.get("sheets").and_then(Value::as_array).into_iter().flatten() {
            let sheet_name =
                sheet.pointer("/properties/title").and_then(Value::as_str).unwrap_or_default();
            let sheet_id = sheet.pointer("/properties/sheetId").cloned().unwrap_or(Value::Null);
            let path = format!(
                "/v4/spreadsheets/{}/values/{}",
                percent_encode(id, false),
                percent_encode(sheet_name, false)
            );
            let result: Value = self.sheets.get_json(&path).await?;
            let values =
                result.get("values").and_then(Value::as_array).cloned().unwrap_or_default();
            let Some((header, rows)) = values.split_first() else { continue };
            let header: Vec<&str> = header
                .as_array()
                .map(|h| h.iter().map(|v| v.as_str().unwrap_or_default()).collect())
                .unwrap_or_default();
            for (i, row) in rows.iter().enumerate() {
                let cells = row.as_array().cloned().unwrap_or_default();
                let content: Vec<String> = cells
                    .iter()
                    .enumerate()
                    .map(|(j, v)| {
                        let title = header.get(j).map_or("", |h| h.trim());
                        format!("{title}: {}", v.as_str().unwrap_or_default().trim())
                    })
                    .collect();
                let gid = match &sheet_id {
                    Value::Null => "None".to_owned(),
                    other => other.to_string(),
                };
                let mut document = Document::new(content.join("\n"))
                    .with_metadata(
                        "source",
                        format!("https://docs.google.com/spreadsheets/d/{id}/edit?gid={gid}"),
                    )
                    .with_metadata("title", format!("{title} - {sheet_name}"))
                    .with_metadata("row", i + 1);
                for (key, value) in &extra {
                    document = document.with_metadata(*key, value.clone());
                }
                documents.push(document);
            }
        }
        Ok(documents)
    }

    async fn load_document(&self, id: &str) -> Result<Document> {
        let extra = self.extra_metadata(id).await;
        let path = format!(
            "{}?{}",
            Self::file_path(id),
            query_string(&[
                ("supportsAllDrives", "true"),
                ("fields", "modifiedTime,name,webViewLink")
            ])
        );
        let file: Value = self.drive.get_json(&path).await?;
        let export = format!(
            "{}/export?{}",
            Self::file_path(id),
            query_string(&[("mimeType", "text/plain")])
        );
        // An export error is reported and the text is what was received:
        // nothing.
        let bytes = match self.drive.get_bytes(&export).await {
            Ok(bytes) => bytes.to_vec(),
            Err(error) => {
                tracing::warn!("An error occurred: {error}");
                Vec::new()
            }
        };
        let text = String::from_utf8(bytes).map_err(|e| Error::Parse(e.to_string()))?;
        let mut document = Document::new(text)
            .with_metadata("source", file.get("webViewLink").cloned().unwrap_or(Value::Null))
            .with_metadata("title", file.get("name").cloned().unwrap_or(Value::Null))
            .with_metadata("when", file.get("modifiedTime").cloned().unwrap_or(Value::Null));
        for (key, value) in extra {
            document = document.with_metadata(key, value);
        }
        Ok(document)
    }

    async fn load_file(&self, id: &str) -> Result<Vec<Document>> {
        let extra = self.extra_metadata(id).await;
        let path =
            format!("{}?{}", Self::file_path(id), query_string(&[("supportsAllDrives", "true")]));
        let file: Value = self.drive.get_json(&path).await?;
        let name = file.get("name").cloned().unwrap_or(Value::Null);
        let media = format!("{}?{}", Self::file_path(id), query_string(&[("alt", "media")]));
        let data = self.drive.get_bytes(&media).await?.to_vec();
        let source = format!("https://drive.google.com/file/d/{id}/view");
        let mut documents = match &self.file_loader {
            Some(loader) => {
                let loader = Arc::clone(loader);
                let mut documents = tokio::task::spawn_blocking(move || loader(data))
                    .await
                    .map_err(|e| Error::InvalidInput(format!("the file loader failed: {e}")))??;
                for document in &mut documents {
                    document.metadata.insert("source".into(), Value::from(source.clone()));
                    document.metadata.entry("title").or_insert_with(|| name.clone());
                }
                documents
            }
            None => pdf_pages(data, &source, &name).await?,
        };
        for document in &mut documents {
            for (key, value) in &extra {
                document.metadata.insert((*key).to_owned(), value.clone());
            }
        }
        Ok(documents)
    }

    async fn list(&self, q: &str, fields: &str, page_size: Option<&str>) -> Result<Vec<DriveFile>> {
        let mut pairs = vec![("q", q)];
        if let Some(size) = page_size {
            pairs.push(("pageSize", size));
        }
        pairs.extend([
            ("includeItemsFromAllDrives", "true"),
            ("supportsAllDrives", "true"),
            ("fields", fields),
        ]);
        let path = format!("/drive/v3/files?{}", query_string(&pairs));
        Ok(self.drive.get_json::<FileList>(&path).await?.files)
    }

    async fn fetch_files_recursive(&self, folder_id: &str) -> Result<Vec<DriveFile>> {
        let mut out = Vec::new();
        // Depth-first, in listing order, as the recursive Python helper.
        let mut stack = vec![self.list_folder(folder_id).await?.into_iter()];
        while let Some(top) = stack.last_mut() {
            let Some(file) = top.next() else {
                stack.pop();
                continue;
            };
            if file.mime_type.as_deref() == Some(FOLDER) {
                if self.recursive {
                    let children = self.list_folder(&file.id).await?;
                    stack.push(children.into_iter());
                }
            } else {
                out.push(file);
            }
        }
        Ok(out)
    }

    async fn list_folder(&self, folder_id: &str) -> Result<Vec<DriveFile>> {
        self.list(
            &format!("'{folder_id}' in parents"),
            "nextPageToken, files(id, name, mimeType, parents, trashed)",
            Some("1000"),
        )
        .await
    }

    async fn load_folder(&self, folder_id: &str) -> Result<Vec<Document>> {
        let mut files = self.fetch_files_recursive(folder_id).await?;
        if let Some(types) = &self.file_types {
            files.retain(|f| f.mime_type.as_ref().is_some_and(|m| types.contains(m)));
        }
        let mut documents = Vec::new();
        for file in files {
            if file.trashed && !self.load_trashed_files {
                continue;
            }
            match file.mime_type.as_deref() {
                Some(DOCUMENT | PRESENTATION) => {
                    documents.push(self.load_document(&file.id).await?)
                }
                Some(SPREADSHEET) => documents.extend(self.load_sheet(&file.id).await?),
                Some(PDF) => documents.extend(self.load_file(&file.id).await?),
                _ if self.file_loader.is_some() => {
                    documents.extend(self.load_file(&file.id).await?);
                }
                _ => {}
            }
        }
        Ok(documents)
    }

    async fn load_documents_from_ids(&self, ids: &[String]) -> Result<Vec<Document>> {
        let q = ids.iter().map(|id| format!("id = '{id}'")).collect::<Vec<_>>().join(" or ");
        let mimes: HashMap<String, Option<String>> = self
            .list(&q, "files(id, mimeType)", None)
            .await?
            .into_iter()
            .map(|f| (f.id, f.mime_type))
            .collect();
        let mut documents = Vec::new();
        for id in ids {
            match mimes.get(id).and_then(Option::as_deref) {
                Some(SPREADSHEET) => documents.extend(self.load_sheet(id).await?),
                Some(PDF) => documents.extend(self.load_file(id).await?),
                _ if self.file_loader.is_some() => documents.extend(self.load_file(id).await?),
                _ => documents.push(self.load_document(id).await?),
            }
        }
        Ok(documents)
    }
}

/// One document per page, as `PyPDF2.PdfReader` (`page` is 0-based).
async fn pdf_pages(data: Vec<u8>, source: &str, name: &Value) -> Result<Vec<Document>> {
    use langchain_document_loaders::{DocumentLoader, PdfLoader};
    let pages = tokio::task::spawn_blocking(move || PdfLoader::from_bytes(data).load())
        .await
        .map_err(|e| Error::InvalidInput(format!("the PDF parser failed: {e}")))?
        .map_err(|e| Error::Parse(e.to_string()))?;
    Ok(pages
        .into_iter()
        .enumerate()
        .map(|(i, page)| {
            Document::new(page.page_content)
                .with_metadata("source", source)
                .with_metadata("title", name.clone())
                .with_metadata("page", i)
        })
        .collect())
}

#[async_trait]
impl BaseLoader for GoogleDriveLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        match &self.source {
            DriveSource::Folder(id) => self.load_folder(id).await,
            DriveSource::Documents(ids) => self.load_documents_from_ids(ids).await,
            DriveSource::Files(ids) => {
                let mut documents = Vec::new();
                for id in ids {
                    documents.extend(self.load_file(id).await?);
                }
                Ok(documents)
            }
        }
    }
}
