//! CSV and TSV files as `partition_csv` and `partition_tsv` read them: the
//! delimiter from `csv.Sniffer`, the rows from the C or the Python engine of
//! `pandas.read_csv(header=None, dtype=str, keep_default_na=False)`, and one
//! `Table` with every cell as it is written.

use std::collections::BTreeMap;

use fancy_regex::Regex;
use langchain_core::{Error, Result};

use super::super::excel_pandas::cell_text;
use super::super::unstructured_elements::{env_limit, is_py_space, thousands};
use super::super::unstructured_excel::render;
use super::encoding::utf_8;

/// The separator of a file that has none.
const ONE_COLUMN: char = '\x1f';

fn regex_error(error: &fancy_regex::Error) -> Error {
    Error::Parse(error.to_string())
}

fn normalize(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

/// `_delimiter_sample`: the text with the contents of quoted cells hidden.
fn delimiter_sample(text: &str) -> String {
    let text = text.trim_start_matches('\u{feff}');
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while let Some(&c) = chars.get(i) {
        let opens = i.checked_sub(1).is_none_or(|p| ",;|\t\r\n".contains(chars[p]));
        if c != '"' || !opens {
            out.push(c);
            i += 1;
            continue;
        }
        out.push_str("\"x");
        i += 1;
        loop {
            match chars.get(i) {
                None => break,
                Some('"') if chars.get(i + 1) == Some(&'"') => i += 2,
                Some('"') => {
                    out.push('"');
                    i += 1;
                    break;
                }
                Some(_) => i += 1,
            }
        }
    }
    out
}

/// The entry with the greatest value, the first one of equals.
fn most<K: Clone>(counts: &[(K, i64)]) -> Option<(K, i64)> {
    let mut best: Option<&(K, i64)> = None;
    for entry in counts {
        if best.is_none_or(|b| entry.1 > b.1) {
            best = Some(entry);
        }
    }
    best.cloned()
}

/// `Sniffer._guess_quote_and_delimiter`, its delimiter.
fn guess_quoted_delimiter(data: &str, delimiters: &str) -> Result<Option<char>> {
    const BODY: &str = r"(?:(?P=quote){2}|(?!(?P=quote)).)*+";
    let patterns = [
        format!(
            r#"(?ms)(?P<delim>[^\w\n"'])(?P<space> ?)(?P<quote>["']){BODY}(?P=quote)(?P=delim)"#
        ),
        format!(r#"(?ms)(?:^|\n)(?P<quote>["']){BODY}(?P=quote)(?P<delim>[^\w\n"'])(?P<space> ?)"#),
        format!(r#"(?ms)(?P<delim>[^\w\n"'])(?P<space> ?)(?P<quote>["']){BODY}(?P=quote)(?:$|\n)"#),
        format!(r#"(?ms)(?:^|\n)(?P<quote>["']){BODY}(?P=quote)(?:$|\n)"#),
    ];
    for pattern in patterns {
        let regex = Regex::new(&pattern).map_err(|e| regex_error(&e))?;
        let mut found = false;
        let mut counts: Vec<(char, i64)> = Vec::new();
        for captures in regex.captures_iter(data) {
            let captures = captures.map_err(|e| regex_error(&e))?;
            found = true;
            let delimiter = captures.name("delim").and_then(|m| m.as_str().chars().next());
            if let Some(delimiter) = delimiter.filter(|d| delimiters.contains(*d)) {
                match counts.iter_mut().find(|(d, _)| *d == delimiter) {
                    Some((_, count)) => *count += 1,
                    None => counts.push((delimiter, 1)),
                }
            }
        }
        if found {
            return Ok(most(&counts).map(|(delimiter, _)| delimiter));
        }
    }
    Ok(None)
}

/// `Sniffer._guess_delimiter`
fn guess_delimiter(data: &str, delimiters: &str) -> Option<char> {
    let lines: Vec<&str> = data.split('\n').filter(|line| !line.is_empty()).collect();
    let chunk = lines.len().min(10);
    let mut candidates: Vec<char> = delimiters.chars().collect();
    candidates.sort_unstable();
    let mut frequencies: Vec<Vec<(usize, i64)>> = vec![Vec::new(); candidates.len()];
    let mut found: BTreeMap<char, (usize, i64)> = BTreeMap::new();
    let (mut start, mut iteration) = (0, 0);
    while start < lines.len() {
        iteration += 1;
        let end = (start + chunk).min(lines.len());
        for line in &lines[start..end] {
            for (c, counts) in candidates.iter().zip(&mut frequencies) {
                let count = line.matches(*c).count();
                match counts.iter_mut().find(|(n, _)| *n == count) {
                    Some((_, rows)) => *rows += 1,
                    None => counts.push((count, 1)),
                }
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let total = (chunk * iteration).min(lines.len()) as f64;
        let mut consistency = 1.0_f64;
        while found.is_empty() && consistency >= 0.9 {
            for (c, counts) in candidates.iter().zip(&frequencies) {
                let Some((count, rows)) = most(counts) else { continue };
                let others: i64 = counts.iter().map(|(_, rows)| rows).sum::<i64>() - rows;
                let rows = rows - others;
                #[allow(clippy::cast_precision_loss)]
                if count > 0 && rows > 0 && rows as f64 / total >= consistency {
                    found.insert(*c, (count, rows));
                }
            }
            consistency -= 0.01;
        }
        if found.len() == 1 {
            return found.keys().next().copied();
        }
        start += chunk;
    }
    [',', '\t', ';', ' ', ':']
        .into_iter()
        .find(|c| found.contains_key(c))
        .or_else(|| found.iter().max_by_key(|(c, mode)| (**mode, **c)).map(|(c, _)| *c))
}

/// `csv.Sniffer().sniff(sample, delimiters).delimiter`
fn sniff(sample: &str, delimiters: &str) -> Result<Option<char>> {
    let sample = normalize(&delimiter_sample(&normalize(sample)));
    Ok(match guess_quoted_delimiter(&sample, delimiters)? {
        Some(delimiter) => Some(delimiter),
        None => guess_delimiter(&sample, delimiters),
    })
}

/// The delimiter `partition_csv` finds in the whole lines of the first 64
/// KiB, `None` for a file of one column.
fn delimiter(data: &[u8]) -> Result<Option<char>> {
    let mut lines = Vec::new();
    let mut total = 0;
    for line in data.split_inclusive(|b| *b == b'\n') {
        lines.push(utf_8(line)?);
        total += line.len();
        if total >= 65536 {
            break;
        }
    }
    sniff(&lines.join("\n"), ",;|")
}

/// The separator the Python engine uses: the one of the first record that is
/// not blank.
fn first_record_delimiter(text: &str) -> Result<char> {
    let text = normalize(text);
    let Some(start) = text
        .split_inclusive('\n')
        .scan(0, |at, line| {
            let start = *at;
            *at += line.len();
            Some((start, line))
        })
        .find(|(_, line)| !line.chars().all(is_py_space))
        .map(|(start, _)| start)
    else {
        return Ok(ONE_COLUMN);
    };
    let (mut quoted, mut field_start, mut end) = (false, true, text.len());
    for (i, c) in text[start..].char_indices() {
        if quoted {
            // -- a doubled quote closes the cell and opens it again --
            quoted = c != '"';
            field_start = !quoted;
        } else if c == '\n' {
            end = start + i;
            break;
        } else {
            quoted = c == '"' && field_start;
            field_start = ",;|\t".contains(c);
        }
    }
    Ok(sniff(&text[start..end], ",;|\t")?.unwrap_or(ONE_COLUMN))
}

/// `check_cell_count`
fn check_cell_count(text: &str, delimiter: char, python: bool) -> Result<()> {
    let max = env_limit("CSV_MAX_CELLS", 5_000_000)?;
    let max = u64::try_from(max).unwrap_or(0);
    let blank = |c: char| if python { is_py_space(c) } else { c == ' ' || c == '\t' };
    let (mut columns, mut rows) = (1_u64, 0_u64);
    let (mut quoted, mut content, mut field_start) = (false, false, true);
    let mut unterminated = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if rows > 0 {
            unterminated = c != '\n';
            rows += u64::from(c == '\n');
        } else if quoted {
            if c != '"' {
                content |= !is_py_space(c);
            } else if chars.next_if_eq(&'"').is_some() {
                content = true;
            } else {
                quoted = false;
            }
        } else if c == '"' && field_start {
            (quoted, field_start) = (true, false);
            content |= !python;
        } else if c == delimiter {
            columns += 1;
            (content, field_start) = (true, true);
        } else if c != '\n' {
            field_start = false;
            content |= !blank(c);
        } else if content {
            rows = 1;
        } else {
            field_start = true;
        }
    }
    let rows = if rows == 0 { u64::from(content) } else { rows + u64::from(unterminated) };
    if rows * columns <= max || rows == 0 {
        return Ok(());
    }
    Err(Error::InvalidInput(format!(
        "File exceeds the maximum of {} table cells (CSV_MAX_CELLS): it spans at least {} rows x \
         {} columns.",
        thousands(max),
        thousands(rows),
        thousands(columns)
    )))
}

/// A cell; `None` is a missing one (`NaN`).
type Rows = Vec<Vec<String>>;

/// The rows of pandas' C tokenizer.
fn c_rows(text: &str, delimiter: char) -> Result<Rows> {
    let fail =
        |message: String| Err(Error::Parse(format!("Error tokenizing data. C error: {message}")));
    let mut rows: Rows = Vec::new();
    let mut file_lines = 0;
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        // -- a line of only spaces and tabs is skipped --
        let mut end = i;
        while chars.get(end).is_some_and(|c| (*c == ' ' || *c == '\t') && *c != delimiter) {
            end += 1;
        }
        match chars.get(end) {
            None => break,
            Some('\n') => {
                file_lines += 1;
                i = end + 1;
                continue;
            }
            Some('\r') => {
                file_lines += 1;
                i = end + 1 + usize::from(chars.get(end + 1) == Some(&'\n'));
                continue;
            }
            Some(_) => {}
        }
        let mut row = Vec::new();
        let mut cell = String::new();
        let (mut quoted, mut start) = (false, true);
        loop {
            let c = chars.get(i).copied();
            i += 1;
            if quoted {
                match c {
                    None => return fail(format!("EOF inside string starting at row {file_lines}")),
                    Some('"') if chars.get(i) == Some(&'"') => {
                        i += 1;
                        cell.push('"');
                    }
                    Some('"') => quoted = false,
                    Some(c) => cell.push(c),
                }
                continue;
            }
            match c {
                Some('"') if start => (quoted, start) = (true, false),
                Some(c) if c == delimiter => {
                    row.push(std::mem::take(&mut cell));
                    start = true;
                }
                None | Some('\n' | '\r') => {
                    if c == Some('\r') && chars.get(i) == Some(&'\n') {
                        i += 1;
                    }
                    row.push(std::mem::take(&mut cell));
                    break;
                }
                Some(c) => {
                    cell.push(c);
                    start = false;
                }
            }
        }
        // -- the tokenizer keeps cells as C strings --
        for cell in &mut row {
            if let Some(nul) = cell.find('\0') {
                cell.truncate(nul);
            }
        }
        file_lines += 1;
        if let Some(previous) = rows.last() {
            if row.len() > previous.len() {
                return fail(format!(
                    "Expected {} fields in line {file_lines}, saw {}\n",
                    previous.len(),
                    row.len()
                ));
            }
            row.resize(previous.len(), String::new());
        }
        rows.push(row);
    }
    Ok(rows)
}

/// `csv.reader(text, delimiter=..., strict=True)`
fn csv_reader(text: &str, delimiter: char) -> Result<Rows> {
    let mut rows = Vec::new();
    let mut chars = text.chars().peekable();
    'rows: while chars.peek().is_some() {
        let mut row = Vec::new();
        let mut cell = String::new();
        let (mut quoted, mut start, mut closed) = (false, true, false);
        loop {
            let c = chars.next();
            if quoted {
                match c {
                    None => return Err(Error::Parse("unexpected end of data".into())),
                    Some('"') if chars.next_if_eq(&'"').is_some() => cell.push('"'),
                    Some('"') => (quoted, closed) = (false, true),
                    Some(c) => cell.push(c),
                }
                continue;
            }
            match c {
                None | Some('\n' | '\r') => {
                    if c == Some('\r') {
                        chars.next_if_eq(&'\n');
                    }
                    if !row.is_empty() || !start {
                        row.push(cell);
                    }
                    rows.push(row);
                    continue 'rows;
                }
                Some(c) if c == delimiter => {
                    row.push(std::mem::take(&mut cell));
                    (start, closed) = (true, false);
                }
                Some('"') if start => (quoted, start) = (true, false),
                Some(_) if closed => {
                    return Err(Error::Parse(format!("'{delimiter}' expected after '\"'")));
                }
                Some(c) => {
                    cell.push(c);
                    start = false;
                }
            }
        }
    }
    Ok(rows)
}

/// The rows of pandas' Python engine.
fn python_rows(text: &str, delimiter: char) -> Result<Rows> {
    let mut rows = csv_reader(text, delimiter)?;
    let read = rows.len();
    rows.retain(|row| row.len() > 1 || row.first().is_some_and(|c| !c.chars().all(is_py_space)));
    let Some(first) = rows.first().map(Vec::len) else { return Ok(rows) };
    // -- the cells the second row has beyond the first are an index --
    let index = rows.get(1).map_or(0, |row| row.len().saturating_sub(first));
    let width = first + index;
    let count = rows.len();
    if let Some((i, row)) = rows.iter().enumerate().find(|(_, row)| row.len() > width) {
        return Err(Error::Parse(format!(
            "Expected {width} fields in line {}, saw {}",
            read - (count - i) + 1,
            row.len()
        )));
    }
    for row in &mut rows {
        row.resize(width, String::new());
        row.drain(..index);
    }
    Ok(rows)
}

/// The text and HTML of the table in a CSV file, or a TSV file when `tsv`;
/// `None` for an empty file.
pub(crate) fn table(data: &[u8], tsv: bool) -> Result<Option<(String, String)>> {
    let given = if tsv { Some('\t') } else { delimiter(data)? };
    let text = utf_8(data)?.trim_start_matches('\u{feff}');
    let separator = given.map_or_else(|| first_record_delimiter(text), Ok)?;
    check_cell_count(&normalize(text), separator, given.is_none())?;
    // -- `_LoneCarriageReturnReader` --
    let text = text.replace("\r\n", "\0\n").replace('\r', "\n").replace("\0\n", "\r\n");
    let rows = match given {
        Some(separator) => c_rows(&text, separator)?,
        None => python_rows(&text, separator)?,
    };
    if rows.is_empty() {
        return Ok(None);
    }
    let rows: Rows =
        rows.iter().map(|row| row.iter().map(|cell| cell_text(cell)).collect()).collect();
    Ok(Some(render(&rows, None)))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn html(data: &str, tsv: bool) -> String {
        table(data.as_bytes(), tsv).unwrap().unwrap().1
    }

    fn error(data: &str, tsv: bool) -> String {
        table(data.as_bytes(), tsv).unwrap_err().to_string()
    }

    #[test]
    fn delimiters() {
        assert_eq!(sniff("a;b\n1;2\n", ",;|").unwrap(), Some(';'));
        assert_eq!(sniff("\"a,b\";c\n\"1,2\";3\n", ",;|").unwrap(), Some(';'));
        assert_eq!(sniff("a,b|c\n1,2|3\n", ",;|").unwrap(), Some(','));
        assert_eq!(sniff("abc\ndef\n", ",;|").unwrap(), None);
    }

    #[test]
    fn rows() {
        assert_eq!(
            table(b"a,b\r\n\r\n007,\"x\n y\"\"\"\n<,\n3\n", false).unwrap().unwrap(),
            (
                "a b 007 x y\" < 3".into(),
                "<table><tr><td>a</td><td>b</td></tr><tr><td>007</td><td>x y\"</td></tr>\
                 <tr><td>&lt;</td><td/></tr><tr><td>3</td><td/></tr></table>"
                    .into()
            )
        );
        assert_eq!(html("a\tb\n \n\t\n", true).matches("<tr>").count(), 2);
        assert_eq!(table(b" \n\n", false).unwrap(), None);
        assert!(error("a,b\n1,2\n1,2,3\n", false).contains("Expected 2 fields in line 3, saw 3"));
        assert!(error("a\tb\n\"1\t2\n", true).contains("EOF inside string starting at row 1"));
        // One column: the Python engine, with the separator of the first line.
        assert_eq!(html("name\nx\n\ny\n", false).matches("<tr>").count(), 3);
        assert!(error("\"a\"b\nc\n", false).contains("expected after"));
        assert!(
            table(b"caf\xe9,1\n", false)
                .unwrap_err()
                .to_string()
                .contains("can't decode byte 0xe9 in position 3: invalid continuation byte")
        );
    }
}
