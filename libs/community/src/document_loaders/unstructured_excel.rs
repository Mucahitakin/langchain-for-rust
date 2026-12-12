//! Excel files as `unstructured`'s `partition_xlsx` reads them
//! (langchain-community `UnstructuredExcelLoader`), with calamine.
//!
//! Each sheet is split into subtables (`find_subtable=True`): 4-connected
//! groups of non-empty cells, merged when their row ranges overlap. Single
//! cell rows before and after a subtable's core become text elements
//! (`Title`, `NarrativeText`, `ListItem` or `Text`) and the core a `Table`
//! whose `text_as_html` is the table as `unstructured` renders it.

use std::collections::BTreeSet;
use std::io::{Cursor, Read, Seek};
use std::path::PathBuf;

use async_trait::async_trait;
use calamine::{Reader, open_workbook_auto_from_rs};
use langchain_core::{BaseLoader, Document, Error, Result};
use serde_json::Value;

use super::excel_pandas::{
    Cell, Dtype, cell_text, format_column, header_labels, infer_column, py_float_repr, value_str,
};
use super::unstructured_elements::{
    Element, LanguageOptions, UnstructuredMode, apply_metadata, classify, env_limit, escape_html,
    file_metadata, thousands, to_documents,
};

const XLSX_TYPE: &str = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";
const OLE_SIGNATURE: &[u8] = &[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];

/// `_reject_encrypted_workbook`: an OLE file that holds an encrypted OOXML
/// package, or a workbook stream with a `FilePass` record after its `BOF`.
fn is_encrypted(data: &[u8]) -> bool {
    if !data.starts_with(OLE_SIGNATURE) {
        return false;
    }
    let Ok(mut file) = cfb::CompoundFile::open(Cursor::new(data)) else { return false };
    if file.is_stream("/EncryptionInfo") {
        return true;
    }
    let Ok(mut stream) = file.open_stream("/Workbook") else { return false };
    let mut header = [0; 4];
    if stream.read_exact(&mut header).is_err() {
        return false;
    }
    let length = i64::from(u16::from_le_bytes([header[2], header[3]]));
    let mut next = [0; 2];
    stream.seek_relative(length).is_ok()
        && stream.read_exact(&mut next).is_ok()
        && u16::from_le_bytes(next) == 0x2f
}

/// Loads Excel files (`.xlsx`, `.xls`) as `unstructured` does.
#[derive(Debug, Clone)]
pub struct UnstructuredExcelLoader {
    file_path: PathBuf,
    mode: UnstructuredMode,
    find_subtable: bool,
    include_header: bool,
    infer_table_structure: bool,
    starting_page_number: i64,
    languages: LanguageOptions,
}

/// A worksheet as `read_excel` types it.
struct Sheet {
    /// Converted values, every row as wide as the sheet.
    cells: Vec<Vec<Cell>>,
    /// The dtype of every column.
    dtypes: Vec<Dtype>,
}

impl Sheet {
    fn new(cells: Vec<Vec<Cell>>) -> Self {
        let width = cells.iter().map(Vec::len).max().unwrap_or(0);
        let mut out = vec![Vec::with_capacity(width); cells.len()];
        let mut dtypes = Vec::with_capacity(width);
        for col in 0..width {
            let column: Vec<Cell> =
                cells.iter().map(|r| r.get(col).cloned().unwrap_or(Cell::Empty)).collect();
            let (dtype, converted) = infer_column(&column);
            for (row, value) in out.iter_mut().zip(converted) {
                row.push(value);
            }
            dtypes.push(dtype);
        }
        Self { cells: out, dtypes }
    }

    fn filled(&self, row: usize, col: usize) -> bool {
        self.cells.get(row).and_then(|r| r.get(col)).is_some_and(|c| !c.is_empty())
    }

    /// `format_col` of every column of the frame `rows` x `cols`, as
    /// `HtmlTable` normalizes each cell.
    fn texts(
        &self,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
    ) -> Vec<Vec<String>> {
        let mut text = vec![vec![String::new(); cols.len()]; rows.len()];
        for (j, col) in cols.enumerate() {
            let values: Vec<&Cell> = rows.clone().map(|r| &self.cells[r][col]).collect();
            for (i, value) in format_column(&values, self.dtypes[col]).into_iter().enumerate() {
                text[i][j] = cell_text(&value);
            }
        }
        text
    }

    /// `str(frame.iloc[row].dropna().iloc[0])` over the columns `cols`: a
    /// row of integer and float columns is a float row.
    fn single_cell_text(&self, row: usize, cols: std::ops::Range<usize>) -> String {
        let dtypes = &self.dtypes[cols.clone()];
        let float_row = dtypes.iter().all(|d| matches!(d, Dtype::Int | Dtype::Float))
            && dtypes.contains(&Dtype::Float);
        cols.map(|c| (&self.cells[row][c], self.dtypes[c]))
            .find(|(cell, _)| !cell.is_empty())
            .map(|(cell, dtype)| match cell {
                #[allow(clippy::cast_precision_loss)]
                Cell::Int(i) if float_row => py_float_repr(*i as f64),
                other => value_str(other, dtype),
            })
            .unwrap_or_default()
    }
}

/// Connected components of non-empty cells (4-neighbors), as row ranges
/// and column ranges after merging components whose rows overlap.
fn subtables(sheet: &Sheet) -> Vec<(usize, usize, usize, usize)> {
    let mut unvisited: BTreeSet<(usize, usize)> = BTreeSet::new();
    for (r, row) in sheet.cells.iter().enumerate() {
        for (c, cell) in row.iter().enumerate() {
            if !cell.is_empty() {
                unvisited.insert((r, c));
            }
        }
    }
    let mut components: Vec<Vec<(usize, usize)>> = Vec::new();
    while let Some(seed) = unvisited.pop_first() {
        let mut component = vec![seed];
        let mut queue = vec![seed];
        while let Some((r, c)) = queue.pop() {
            let mut neighbors = vec![(r + 1, c), (r, c + 1)];
            if r > 0 {
                neighbors.push((r - 1, c));
            }
            if c > 0 {
                neighbors.push((r, c - 1));
            }
            for n in neighbors {
                if sheet.filled(n.0, n.1) && unvisited.remove(&n) {
                    component.push(n);
                    queue.push(n);
                }
            }
        }
        components.push(component);
    }
    let mut boxes: Vec<(usize, usize, usize, usize)> = components
        .iter()
        .map(|cells| {
            let rows = cells.iter().map(|c| c.0);
            let cols = cells.iter().map(|c| c.1);
            (
                rows.clone().min().unwrap_or(0),
                rows.max().unwrap_or(0),
                cols.clone().min().unwrap_or(0),
                cols.max().unwrap_or(0),
            )
        })
        .collect();
    boxes.sort_by_key(|b| b.0);
    let mut merged: Vec<(usize, usize, usize, usize)> = Vec::new();
    for b in boxes {
        match merged.last_mut() {
            Some(last) if b.0 <= last.1 => {
                last.1 = last.1.max(b.1);
                last.2 = last.2.min(b.2);
                last.3 = last.3.max(b.3);
            }
            _ => merged.push(b),
        }
    }
    merged
}

/// Renders rows as `_TableRowRenderer`: `<table>` with one `<tr>` per row
/// (`HtmlTable` makes the cells of the header row `<td>` too), empty cells
/// as `<td/>`; the text is every row's non-empty cells joined by spaces.
pub(crate) fn render(rows: &[Vec<String>], header: Option<&[String]>) -> (String, String) {
    let mut html = String::from("<table>");
    let mut texts = Vec::new();
    let mut row_html = |cells: &[String]| {
        html.push_str("<tr>");
        let mut row_text = Vec::new();
        for cell in cells {
            if cell.is_empty() {
                html.push_str("<td/>");
            } else {
                html.push_str(&format!("<td>{}</td>", escape_html(cell)));
                row_text.push(cell.clone());
            }
        }
        html.push_str("</tr>");
        let row_text = row_text.into_iter().filter(|t| !t.is_empty()).collect::<Vec<_>>().join(" ");
        if !row_text.is_empty() {
            texts.push(row_text);
        }
    };
    if let Some(header) = header {
        row_html(header);
    }
    for row in rows {
        row_html(row);
    }
    html.push_str("</table>");
    (texts.join(" "), html)
}

/// `_check_worksheet_cell_count` for a sheet: the cells it spans, which
/// must not exceed `limit` together with the `before` of the other sheets.
fn checked_span(
    sheet: &[Vec<Cell>],
    compact: bool,
    before: u64,
    limit: i64,
    name: &str,
) -> Result<u64> {
    let (mut rows, mut columns, mut empty) = (0_u64, 0_u64, 0_u64);
    for row in sheet {
        if row.is_empty() {
            empty += 1;
            continue;
        }
        if compact {
            empty = empty.min(if rows > 0 { 1 } else { 2 });
        }
        rows += empty + 1;
        empty = 0;
        columns = columns.max(row.len() as u64);
        if i64::try_from(before + rows * columns).is_ok_and(|total| total <= limit) {
            continue;
        }
        let limit =
            format!("{}{}", if limit < 0 { "-" } else { "" }, thousands(limit.unsigned_abs()));
        return Err(Error::InvalidInput(format!(
            "Spreadsheet exceeds the maximum of {limit} worksheet cells (XLSX_MAX_CELLS): \
             worksheet '{name}' spans at least {} rows x {} columns.",
            thousands(rows),
            thousands(columns)
        )));
    }
    Ok(rows * columns)
}

impl UnstructuredExcelLoader {
    /// Loads `file_path` in `mode` (Python's default is `single`).
    pub fn new(file_path: impl Into<PathBuf>, mode: UnstructuredMode) -> Self {
        Self {
            file_path: file_path.into(),
            mode,
            find_subtable: true,
            include_header: false,
            infer_table_structure: true,
            starting_page_number: 1,
            languages: LanguageOptions::default(),
        }
    }

    /// `find_subtable` (default `true`).
    #[must_use]
    pub fn with_find_subtable(mut self, find: bool) -> Self {
        self.find_subtable = find;
        self
    }

    /// `include_header` (default `false`): the first row is the header.
    #[must_use]
    pub fn with_include_header(mut self, include: bool) -> Self {
        self.include_header = include;
        self
    }

    /// `infer_table_structure` (default `true`): adds `text_as_html`.
    #[must_use]
    pub fn with_infer_table_structure(mut self, infer: bool) -> Self {
        self.infer_table_structure = infer;
        self
    }

    /// `starting_page_number` (default 1).
    #[must_use]
    pub fn with_starting_page_number(mut self, number: i64) -> Self {
        self.starting_page_number = number;
        self
    }

    /// `languages`, `detect_language_per_element` and `language_fallback`.
    #[must_use]
    pub fn with_languages(mut self, languages: LanguageOptions) -> Self {
        self.languages = languages;
        self
    }

    /// The elements of the workbook, as `partition_xlsx`.
    pub fn elements(&self, data: Vec<u8>) -> Result<Vec<Element>> {
        // -- `@apply_metadata(FileType.XLSX)`: the XLSX type for `.xls` files too --
        self.elements_with_metadata(data, &file_metadata(&self.file_path, XLSX_TYPE))
    }

    /// `partition_xlsx`, with the file metadata `file_meta`.
    pub(crate) fn elements_with_metadata(
        &self,
        data: Vec<u8>,
        file_meta: &serde_json::Map<String, Value>,
    ) -> Result<Vec<Element>> {
        if is_encrypted(&data) {
            return Err(Error::InvalidInput("XLSX file is password protected.".into()));
        }
        if !data.starts_with(b"PK\x03\x04") && !data.starts_with(OLE_SIGNATURE) {
            return Err(Error::InvalidInput("Not a valid XLSX or XLS file.".into()));
        }
        let is_xlsx = !data.starts_with(OLE_SIGNATURE);
        let mut workbook = open_workbook_auto_from_rs(Cursor::new(data))
            .map_err(|e| Error::Parse(format!("Excel workbook: {e}")))?;
        let limit = env_limit("XLSX_MAX_CELLS", 5_000_000)?;
        let mut spanned = 0;
        let mut elements = Vec::new();
        for (index, name) in workbook.sheet_names().into_iter().enumerate() {
            let range = workbook
                .worksheet_range(&name)
                .map_err(|e| Error::Parse(format!("sheet {name}: {e}")))?;
            // openpyxl rows start at A1.
            let (top, left) = range.start().unwrap_or((0, 0));
            let mut cells: Vec<Vec<Cell>> = (0..top).map(|_| Vec::new()).collect();
            for row in range.rows() {
                let mut out = vec![Cell::Empty; left as usize];
                out.extend(row.iter().map(Cell::from_data));
                while out.last().is_some_and(Cell::is_empty) {
                    out.pop();
                }
                cells.push(out);
            }
            while cells.last().is_some_and(Vec::is_empty) {
                cells.pop();
            }
            // -- pandas reads a sheet without its longer runs of empty rows --
            let compact = self.find_subtable && is_xlsx;
            spanned += checked_span(&cells, compact, spanned, limit, &name)?;
            let width = cells.iter().map(Vec::len).max().unwrap_or(0);
            for row in &mut cells {
                row.resize(width, Cell::Empty);
            }
            let (header, cells) = if self.include_header && !cells.is_empty() {
                let mut cells = cells;
                let header = cells.remove(0);
                (Some(header), cells)
            } else {
                (None, cells)
            };
            let sheet = Sheet::new(cells);
            let header_text: Option<Vec<String>> =
                header.map(|h| header_labels(&h).iter().map(|l| cell_text(l)).collect());
            let i64_index = i64::try_from(index).unwrap_or(i64::MAX);
            let mut meta = file_meta.clone();
            meta.insert("page_name".into(), Value::from(name.clone()));
            meta.insert("page_number".into(), Value::from(i64_index + self.starting_page_number));
            let table = |rows: Vec<Vec<String>>, header: Option<&[String]>| {
                let (text, html) = render(&rows, header);
                let mut element = Element::new("Table", text);
                element.metadata = meta.clone();
                if self.infer_table_structure {
                    element.metadata.insert("text_as_html".into(), Value::from(html));
                }
                element
            };
            let width = sheet.dtypes.len();
            if !self.find_subtable {
                elements.push(table(
                    sheet.texts(0..sheet.cells.len(), 0..width),
                    header_text.as_deref(),
                ));
                continue;
            }
            for (r0, r1, c0, c1) in subtables(&sheet) {
                let single: Vec<bool> = (r0..=r1)
                    .map(|r| (c0..=c1).filter(|c| sheet.filled(r, *c)).count() == 1)
                    .collect();
                let leading = single.iter().take_while(|s| **s).count();
                let trailing = if leading == single.len() {
                    0
                } else {
                    single.iter().rev().take_while(|s| **s).count()
                };
                let line = |row: usize| -> Result<Element> {
                    let mut element = classify(&sheet.single_cell_text(row, c0..c1 + 1))?;
                    element.metadata = meta.clone();
                    Ok(element)
                };
                for row in r0..r0 + leading {
                    elements.push(line(row)?);
                }
                let core = r0 + leading..r1 + 1 - trailing;
                if !core.is_empty() {
                    let header = header_text.as_ref().map(|h| &h[c0..=c1]);
                    elements.push(table(sheet.texts(core, c0..c1 + 1), header));
                }
                for row in r1 + 1 - trailing..=r1 {
                    elements.push(line(row)?);
                }
            }
        }
        apply_metadata(&mut elements, &self.languages, file_meta);
        Ok(elements)
    }
}

#[async_trait]
impl BaseLoader for UnstructuredExcelLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        let path = self.file_path.clone();
        let data = tokio::fs::read(&path)
            .await
            .map_err(|e| Error::InvalidInput(format!("{}: {e}", path.display())))?;
        let loader = self.clone();
        let elements = tokio::task::spawn_blocking(move || loader.elements(data))
            .await
            .map_err(|e| Error::Parse(format!("the Excel parser failed: {e}")))??;
        Ok(to_documents(elements, self.mode, &self.file_path.to_string_lossy()))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn counts_the_cells_of_a_sheet_without_long_empty_runs() {
        let row = |width: usize| vec![Cell::Int(1); width];
        let mut sheet: Vec<Vec<Cell>> = vec![Vec::new(); 5];
        sheet.push(row(2));
        sheet.extend(vec![Vec::new(); 4]);
        sheet.push(row(3));
        assert_eq!(checked_span(&sheet, true, 0, 15, "S").unwrap(), 15);
        assert_eq!(checked_span(&sheet, false, 0, 99, "S").unwrap(), 33);
        let error = checked_span(&sheet, true, 1000, 1014, "S").unwrap_err().to_string();
        assert!(
            error.contains(
                "maximum of 1,014 worksheet cells (XLSX_MAX_CELLS): worksheet 'S' spans at least \
                 5 rows x 3 columns."
            ),
            "{error}"
        );
    }
}
