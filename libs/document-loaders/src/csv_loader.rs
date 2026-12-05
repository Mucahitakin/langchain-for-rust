//! CSV files.

use std::io::Read;

use csv::StringRecord;
use langchain_core::Document;

use crate::base::{DocumentIter, collect};
use crate::input::is_limit_hit;
use crate::{DocumentLoader, Error, Input, Limits, Result};

/// Loads a CSV file with a header row, one document per row.
///
/// The content is one `column: value` line per content column. By default the content
/// columns are all columns not chosen as metadata columns. Metadata: `source`, `row` (0-based,
/// header excluded) and each metadata column as a string. Rows shorter than the header read
/// missing fields as empty. Fields larger than [`Limits::max_field_bytes`] and more rows than
/// [`Limits::max_documents`] are errors. The input must be UTF-8.
#[derive(Debug, Clone)]
pub struct CsvLoader {
    input: Input,
    content_columns: Option<Vec<String>>,
    metadata_columns: Vec<String>,
    delimiter: u8,
    limits: Limits,
}

impl CsvLoader {
    /// Reads from a file.
    pub fn new(path: impl Into<std::path::PathBuf>) -> Self {
        Self::from_input(Input::path(path))
    }

    /// Reads from a buffer. A `String` works too.
    pub fn from_bytes(data: impl Into<Vec<u8>>) -> Self {
        Self::from_input(Input::bytes(data))
    }

    /// Reads from any [`Input`].
    pub fn from_input(input: Input) -> Self {
        Self {
            input,
            content_columns: None,
            metadata_columns: Vec::new(),
            delimiter: b',',
            limits: Limits::default(),
        }
    }

    /// Sets the `source` reported for a buffer. Ignored for paths.
    #[must_use]
    pub fn with_source_name(mut self, name: impl Into<String>) -> Self {
        self.input.rename(name.into());
        self
    }

    /// Uses only these columns, in this order, for the content.
    #[must_use]
    pub fn with_content_columns<I, S>(mut self, columns: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.content_columns = Some(columns.into_iter().map(Into::into).collect());
        self
    }

    /// Copies these columns into the metadata.
    #[must_use]
    pub fn with_metadata_columns<I, S>(mut self, columns: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.metadata_columns = columns.into_iter().map(Into::into).collect();
        self
    }

    /// Sets the field delimiter, `,` by default.
    #[must_use]
    pub fn with_delimiter(mut self, delimiter: u8) -> Self {
        self.delimiter = delimiter;
        self
    }

    /// Sets the limits.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    fn start(&self) -> Result<CsvRows<'_>> {
        let source = self.input.source_name();
        let reader = self.input.reader(self.limits.max_bytes)?;
        let mut reader = csv::ReaderBuilder::new()
            .delimiter(self.delimiter)
            .has_headers(true)
            .flexible(true)
            .from_reader(reader);
        let headers = reader.headers().map_err(|e| self.csv_error(e))?.clone();
        let find = |name: &str| {
            headers
                .iter()
                .position(|header| header.trim() == name.trim())
                .map(|index| (name.trim().to_owned(), index))
                .ok_or_else(|| Error::Config(format!("{source} has no column named {name:?}")))
        };
        let metadata = self.metadata_columns.iter().map(|c| find(c)).collect::<Result<Vec<_>>>()?;
        let content = match &self.content_columns {
            Some(columns) => columns.iter().map(|c| find(c)).collect::<Result<Vec<_>>>()?,
            None => headers
                .iter()
                .enumerate()
                .filter(|(index, _)| metadata.iter().all(|(_, m)| m != index))
                .map(|(index, name)| (name.trim().to_owned(), index))
                .collect(),
        };
        Ok(CsvRows {
            loader: self,
            reader,
            record: StringRecord::new(),
            content,
            metadata,
            source,
            row: 0,
            done: false,
        })
    }

    fn csv_error(&self, error: csv::Error) -> Error {
        if let csv::ErrorKind::Io(io) = error.kind() {
            if is_limit_hit(io) {
                return Error::LimitExceeded(format!(
                    "{} is larger than {} bytes",
                    self.input.source_name(),
                    self.limits.max_bytes
                ));
            }
            if let Some(path) = self.input.as_path() {
                return Error::Io {
                    path: path.to_path_buf(),
                    source: std::io::Error::new(io.kind(), io.to_string()),
                };
            }
        }
        Error::Parse {
            format: "csv",
            source_name: self.input.source_name(),
            message: error.to_string(),
        }
    }
}

struct CsvRows<'a> {
    loader: &'a CsvLoader,
    reader: csv::Reader<Box<dyn Read + Send + 'a>>,
    record: StringRecord,
    content: Vec<(String, usize)>,
    metadata: Vec<(String, usize)>,
    source: String,
    row: usize,
    done: bool,
}

impl CsvRows<'_> {
    fn next_document(&mut self) -> Result<Option<Document>> {
        if !self.reader.read_record(&mut self.record).map_err(|e| self.loader.csv_error(e))? {
            return Ok(None);
        }
        let limits = &self.loader.limits;
        limits.check_documents(self.row + 1)?;
        if let Some(field) = self.record.iter().find(|f| f.len() > limits.max_field_bytes) {
            return Err(Error::LimitExceeded(format!(
                "{} row {} has a field of {} bytes, more than {}",
                self.source,
                self.row,
                field.len(),
                limits.max_field_bytes
            )));
        }
        let field = |index: usize| self.record.get(index).unwrap_or("").trim();
        let content = self
            .content
            .iter()
            .map(|(name, index)| format!("{name}: {}", field(*index)))
            .collect::<Vec<_>>()
            .join("\n");
        let mut document = Document::new(content)
            .with_metadata("source", self.source.clone())
            .with_metadata("row", self.row);
        for (name, index) in &self.metadata {
            document = document.with_metadata(name.clone(), field(*index));
        }
        self.row += 1;
        Ok(Some(document))
    }
}

impl Iterator for CsvRows<'_> {
    type Item = Result<Document>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let result = self.next_document();
        match result {
            Ok(Some(document)) => Some(Ok(document)),
            Ok(None) => {
                self.done = true;
                None
            }
            Err(error) => {
                self.done = true;
                Some(Err(error))
            }
        }
    }
}

impl DocumentLoader for CsvLoader {
    fn load(&self) -> Result<Vec<Document>> {
        collect(self.load_iter())
    }

    fn load_iter(&self) -> DocumentIter<'_> {
        match self.start() {
            Ok(rows) => Box::new(rows),
            Err(error) => Box::new(std::iter::once(Err(error))),
        }
    }
}
