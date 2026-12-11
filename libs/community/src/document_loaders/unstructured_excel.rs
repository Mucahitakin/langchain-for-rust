//! Excel files as `unstructured`'s `partition_xlsx` reads them
//! (langchain-community `UnstructuredExcelLoader`), with calamine.
//!
//! Each sheet is split into subtables (`find_subtable=True`): 4-connected
//! groups of non-empty cells, merged when their row ranges overlap. Single
//! cell rows before and after a subtable's core become text elements
//! (`Title`, `NarrativeText`, `ListItem` or `Text`) and the core a `Table`
//! whose `text_as_html` is the table as `unstructured` renders it.

use std::collections::BTreeSet;
use std::io::Cursor;
use std::path::PathBuf;

use async_trait::async_trait;
use calamine::{Data, Reader, open_workbook_auto_from_rs};
use langchain_core::{BaseLoader, Document, Error, Result};
use serde_json::Value;

use super::unstructured_elements::{
    Element, UnstructuredMode, classify, escape_html, file_metadata, to_documents,
};

const XLSX_TYPE: &str = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";
const XLS_TYPE: &str = "application/vnd.ms-excel";

/// Loads Excel files (`.xlsx`, `.xls`) as `unstructured` does.
#[derive(Debug, Clone)]
pub struct UnstructuredExcelLoader {
    file_path: PathBuf,
    mode: UnstructuredMode,
    find_subtable: bool,
    include_header: bool,
    infer_table_structure: bool,
    starting_page_number: i64,
}

#[derive(Debug, Clone, PartialEq)]
enum Cell {
    Empty,
    Int(i64),
    Float(f64),
    Bool(bool),
    Text(String),
}

impl Cell {
    fn from_data(data: &Data) -> Self {
        match data {
            Data::Empty | Data::Error(_) => Self::Empty,
            Data::String(s) if s.is_empty() => Self::Empty,
            Data::String(s) => Self::Text(s.clone()),
            Data::Int(i) => Self::Int(*i),
            // openpyxl reads numbers without a fraction as `int`.
            #[allow(clippy::cast_possible_truncation)]
            Data::Float(f) if f.fract() == 0.0 && f.abs() < 9_007_199_254_740_992.0 => {
                Self::Int(*f as i64)
            }
            Data::Float(f) => Self::Float(*f),
            Data::Bool(b) => Self::Bool(*b),
            Data::DateTime(dt) => match dt.as_datetime() {
                Some(dt) => Self::Text(dt.format("%Y-%m-%d %H:%M:%S").to_string()),
                None => Self::Float(dt.as_f64()),
            },
            Data::DateTimeIso(s) | Data::DurationIso(s) => Self::Text(s.replace('T', " ")),
        }
    }

    fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }
}

/// Python's `repr(float)`: the shortest round-trip text.
fn py_float(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let text = format!("{f}");
    if text.contains('.') || text.contains('e') { text } else { format!("{text}.0") }
}

/// How pandas types a column: integers, floats (integers with missing
/// values become floats) or objects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dtype {
    Int,
    Float,
    Object,
}

fn column_dtype(column: &[&Cell]) -> Dtype {
    let mut any_float = false;
    let mut any_missing = false;
    for cell in column {
        match cell {
            Cell::Empty => any_missing = true,
            Cell::Int(_) => {}
            Cell::Float(_) => any_float = true,
            Cell::Bool(_) | Cell::Text(_) => return Dtype::Object,
        }
    }
    if column.iter().all(|c| c.is_empty()) {
        Dtype::Object
    } else if any_float || any_missing {
        Dtype::Float
    } else {
        Dtype::Int
    }
}

/// Formats a float column as pandas does (six digits of precision, one
/// common number of decimals).
fn format_float_column(values: &[Option<f64>]) -> Vec<String> {
    let decimals = values
        .iter()
        .flatten()
        .map(|v| {
            let text = format!("{v:.6}");
            let trimmed = text.trim_end_matches('0');
            trimmed.split('.').nth(1).map_or(0, str::len)
        })
        .max()
        .unwrap_or(1)
        .max(1);
    values.iter().map(|v| v.map_or_else(String::new, |v| format!("{v:.decimals$}"))).collect()
}

struct Sheet {
    cells: Vec<Vec<Cell>>,
    /// Display text of every cell, by the dtype of its column.
    text: Vec<Vec<String>>,
}

impl Sheet {
    fn new(cells: Vec<Vec<Cell>>) -> Self {
        let width = cells.iter().map(Vec::len).max().unwrap_or(0);
        let mut text = vec![vec![String::new(); width]; cells.len()];
        for col in 0..width {
            let column: Vec<&Cell> =
                cells.iter().map(|r| r.get(col).unwrap_or(&Cell::Empty)).collect();
            match column_dtype(&column) {
                Dtype::Float => {
                    let values: Vec<Option<f64>> = column
                        .iter()
                        .map(|c| match c {
                            #[allow(clippy::cast_precision_loss)]
                            Cell::Int(i) => Some(*i as f64),
                            Cell::Float(f) => Some(*f),
                            _ => None,
                        })
                        .collect();
                    for (row, value) in format_float_column(&values).into_iter().enumerate() {
                        text[row][col] = value;
                    }
                }
                Dtype::Int | Dtype::Object => {
                    for (row, cell) in column.iter().enumerate() {
                        text[row][col] = match cell {
                            Cell::Empty => String::new(),
                            Cell::Int(i) => i.to_string(),
                            Cell::Float(f) => py_float(*f),
                            Cell::Bool(true) => "True".into(),
                            Cell::Bool(false) => "False".into(),
                            Cell::Text(s) => s.clone(),
                        };
                    }
                }
            }
        }
        Self { cells, text }
    }

    fn filled(&self, row: usize, col: usize) -> bool {
        self.cells.get(row).and_then(|r| r.get(col)).is_some_and(|c| !c.is_empty())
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
/// (`<th>` cells for the header row), empty cells as `<td/>`; the text is
/// every row's non-empty cells joined by spaces.
fn render(rows: &[Vec<String>], header: Option<&[String]>) -> (String, String) {
    let mut html = String::from("<table>");
    let mut texts = Vec::new();
    let mut row_html = |cells: &[String], tag: &str| {
        html.push_str("<tr>");
        let mut row_text = Vec::new();
        for cell in cells {
            if cell.is_empty() {
                html.push_str(&format!("<{tag}/>"));
            } else {
                html.push_str(&format!("<{tag}>{}</{tag}>", escape_html(cell)));
                row_text.push(cell.trim().to_owned());
            }
        }
        html.push_str("</tr>");
        let row_text = row_text.into_iter().filter(|t| !t.is_empty()).collect::<Vec<_>>().join(" ");
        if !row_text.is_empty() {
            texts.push(row_text);
        }
    };
    if let Some(header) = header {
        row_html(header, "th");
    }
    for row in rows {
        row_html(row, "td");
    }
    html.push_str("</table>");
    (texts.join(" "), html)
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

    /// The elements of the workbook, as `partition_xlsx`.
    pub fn elements(&self, data: Vec<u8>) -> Result<Vec<Element>> {
        let filetype = if data.starts_with(b"PK\x03\x04") {
            XLSX_TYPE
        } else if data.starts_with(&[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1]) {
            XLS_TYPE
        } else {
            return Err(Error::Parse("the file is not an Excel workbook".into()));
        };
        let mut workbook = open_workbook_auto_from_rs(Cursor::new(data))
            .map_err(|e| Error::Parse(format!("Excel workbook: {e}")))?;
        let file_meta = file_metadata(&self.file_path, filetype);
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
            let header_text: Option<Vec<String>> = header.map(|h| {
                h.iter().map(|c| Sheet::new(vec![vec![c.clone()]]).text[0][0].clone()).collect()
            });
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
            if !self.find_subtable {
                elements.push(table(sheet.text.clone(), header_text.as_deref()));
                continue;
            }
            for (r0, r1, c0, c1) in subtables(&sheet) {
                let rows: Vec<Vec<String>> =
                    (r0..=r1).map(|r| sheet.text[r][c0..=c1].to_vec()).collect();
                let single: Vec<bool> = (r0..=r1)
                    .map(|r| (c0..=c1).filter(|c| sheet.filled(r, *c)).count() == 1)
                    .collect();
                let leading = single.iter().take_while(|s| **s).count();
                let trailing = if leading == single.len() {
                    0
                } else {
                    single.iter().rev().take_while(|s| **s).count()
                };
                let line = |row: &[String]| {
                    let text = row.iter().find(|t| !t.is_empty()).cloned().unwrap_or_default();
                    let mut element = classify(&text);
                    element.metadata = meta.clone();
                    element
                };
                for row in &rows[..leading] {
                    elements.push(line(row));
                }
                let core = &rows[leading..rows.len() - trailing];
                if !core.is_empty() {
                    elements.push(table(core.to_vec(), header_text.as_deref()));
                }
                for row in &rows[rows.len() - trailing..] {
                    elements.push(line(row));
                }
            }
        }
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
