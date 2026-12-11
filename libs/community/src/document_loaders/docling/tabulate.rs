//! The part of python-tabulate 0.10.0 docling-core uses for Markdown
//! tables: `tabulate(rows, headers=..., tablefmt="github",
//! disable_numparse=True, colalign=...)` over string cells, and
//! `_column_type` to pick the right-aligned (numeric) columns.
//!
//! Widths are counted in code points, as tabulate does when the optional
//! `wcwidth` package is not installed.

use super::pyfmt;

/// Column alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Align {
    /// Flush left (`"left"`).
    Left,
    /// Flush right (`"right"`).
    Right,
}

const ESC: char = '\u{1b}';

/// Whether `s` is `(\w+=\w+:?)*`.
fn is_osc_params(s: &str) -> bool {
    fn word(c: char) -> bool {
        c.is_alphanumeric() || c == '_'
    }
    // state machine over \w+ = \w+ :?
    #[derive(Clone, Copy, PartialEq)]
    enum St {
        Start,
        Key,
        Eq,
        Val,
        Colon,
    }
    let mut states = vec![St::Start];
    for c in s.chars() {
        let mut next = Vec::new();
        for st in states {
            let mut add = |n: St| {
                if !next.contains(&n) {
                    next.push(n);
                }
            };
            match st {
                St::Start | St::Colon if word(c) => add(St::Key),
                St::Key if word(c) => add(St::Key),
                St::Key if c == '=' => add(St::Eq),
                St::Eq if word(c) => add(St::Val),
                St::Val if word(c) => {
                    add(St::Val);
                    add(St::Key);
                }
                St::Val if c == ':' => add(St::Colon),
                _ => {}
            }
        }
        if next.is_empty() {
            return false;
        }
        states = next;
    }
    states.iter().any(|s| matches!(s, St::Start | St::Val | St::Colon))
}

/// The length and the kept text of an ANSI escape sequence at the start of
/// `s` (`_ansi_codes`: a CSI sequence or an OSC 8 hyperlink), if any.
fn ansi_at(s: &str) -> Option<(usize, &str)> {
    let rest = s.strip_prefix(ESC)?;
    if let Some(csi) = rest.strip_prefix('[') {
        let mut i = 0;
        let bytes = csi.as_bytes();
        while i < bytes.len() && (0x30..=0x3f).contains(&bytes[i]) {
            i += 1;
        }
        while i < bytes.len() && (0x20..=0x2f).contains(&bytes[i]) {
            i += 1;
        }
        if i < bytes.len() && (0x40..=0x7e).contains(&bytes[i]) {
            return Some((2 + i + 1, ""));
        }
        return None;
    }
    let osc = rest.strip_prefix("]8;")?;
    let semi = osc.find(';')?;
    if !is_osc_params(&osc[..semi]) {
        return None;
    }
    let after = &osc[semi + 1..];
    let uri_end = after.find(ESC)?;
    if uri_end == 0 || !after[uri_end..].starts_with("\u{1b}\\") {
        return None;
    }
    let text_part = &after[uri_end + 2..];
    let text_end = text_part.find(ESC)?;
    if text_end == 0 || !text_part[text_end..].starts_with("\u{1b}]8;;\u{1b}\\") {
        return None;
    }
    let consumed = s.len() - text_part.len() + text_end + "\u{1b}]8;;\u{1b}\\".len();
    Some((consumed, &text_part[..text_end]))
}

/// `_strip_ansi`, and whether anything was stripped.
fn strip_ansi(s: &str) -> (String, bool) {
    let mut out = String::with_capacity(s.len());
    let mut found = false;
    let mut i = 0;
    while i < s.len() {
        if let Some((len, kept)) = ansi_at(&s[i..]) {
            out.push_str(kept);
            i += len;
            found = true;
            continue;
        }
        let c = s[i..].chars().next().unwrap_or(' ');
        out.push(c);
        i += c.len_utf8();
    }
    (out, found)
}

/// `_float_with_thousands_separators.match(s)`.
fn is_number_with_thousands_separator(s: &str) -> bool {
    // `$` also matches before a trailing newline
    let s = s.strip_suffix('\n').unwrap_or(s);
    let b = s.as_bytes();
    let digits = |from: usize| b[from..].iter().take_while(|c| c.is_ascii_digit()).count();
    if b.is_empty() {
        return true;
    }
    if b[0] == b'.' {
        let n = digits(1);
        return n > 0 && 1 + n == b.len();
    }
    let mut i = usize::from(b[0] == b'+' || b[0] == b'-');
    let lead = digits(i);
    if !(1..=3).contains(&lead) {
        return false;
    }
    i += lead;
    while i < b.len() && b[i] == b',' {
        if digits(i + 1) != 3 || b.get(i + 4).is_some_and(u8::is_ascii_digit) {
            return false;
        }
        i += 4;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1 + digits(i + 1);
    }
    i == b.len()
}

/// `_type(s)` with `numparse=True`, as the generality rank of
/// `_more_generic` (0 `None`, 1 `bool`, 2 `int`, 3 `float`, 5 `str`).
fn type_rank(s: &str) -> u8 {
    let (s, _) = strip_ansi(s);
    if s.is_empty() {
        return 0;
    }
    if s == "True" || s == "False" {
        return 1;
    }
    if pyfmt::int_parses(&s) || (is_number_with_thousands_separator(&s) && !s.contains('.')) {
        return 2;
    }
    let is_number = pyfmt::float_parse(&s).is_some_and(|f| {
        !(f.is_infinite() || f.is_nan())
            || matches!(s.to_lowercase().as_str(), "inf" | "-inf" | "nan")
    });
    if is_number || is_number_with_thousands_separator(&s) {
        return 3;
    }
    5
}

/// Whether `_column_type(values)` is `int` or `float`.
pub(crate) fn column_is_numeric(values: &[&str]) -> bool {
    let rank = values.iter().map(|v| type_rank(v)).fold(1, u8::max);
    rank == 2 || rank == 3
}

/// Width of a line of a cell.
fn line_width(s: &str, has_invisible: bool) -> usize {
    if has_invisible { strip_ansi(s).0.chars().count() } else { s.chars().count() }
}

/// The lines of a cell as `re.split("[\r\n]", s)` gives them.
fn split_cr_lf(s: &str) -> Vec<&str> {
    s.split(['\r', '\n']).collect()
}

/// Width of a cell (`_choose_width_fn`).
fn cell_width(s: &str, has_invisible: bool, multiline: bool) -> usize {
    if multiline {
        split_cr_lf(s).iter().map(|l| line_width(l, has_invisible)).max().unwrap_or(0)
    } else {
        line_width(s, has_invisible)
    }
}

/// `_padleft`/`_padright` to `width` code points.
fn pad(s: &str, width: usize, align: Align) -> String {
    let fill = " ".repeat(width.saturating_sub(s.chars().count()));
    match align {
        Align::Left => format!("{s}{fill}"),
        Align::Right => format!("{fill}{s}"),
    }
}

/// `_align_column` (strings are stripped; left or right alignment).
fn align_column(
    strings: &[String],
    align: Align,
    minwidth: usize,
    has_invisible: bool,
    multiline: bool,
) -> Vec<String> {
    let strings: Vec<&str> = strings.iter().map(|s| pyfmt::strip(s)).collect();
    let mut maxwidth = minwidth;
    for s in &strings {
        if multiline {
            for l in split_cr_lf(s) {
                maxwidth = maxwidth.max(line_width(l, has_invisible));
            }
        } else {
            maxwidth = maxwidth.max(line_width(s, has_invisible));
        }
    }
    strings
        .iter()
        .map(|s| {
            if multiline {
                if has_invisible {
                    let widths: Vec<usize> = split_cr_lf(s)
                        .iter()
                        .map(|l| maxwidth + l.chars().count() - line_width(l, true))
                        .collect();
                    pyfmt::splitlines(s, false)
                        .iter()
                        .zip(widths)
                        .map(|(l, w)| pad(l, w, align))
                        .collect::<Vec<_>>()
                        .join("\n")
                } else {
                    pyfmt::splitlines(s, false)
                        .iter()
                        .map(|l| pad(l, maxwidth, align))
                        .collect::<Vec<_>>()
                        .join("\n")
                }
            } else {
                let w = maxwidth + s.chars().count() - line_width(s, has_invisible);
                pad(s, w, align)
            }
        })
        .collect()
}

/// `_align_header`.
fn align_header(
    header: &str,
    align: Align,
    width: usize,
    has_invisible: bool,
    multiline: bool,
) -> String {
    if multiline {
        return split_cr_lf(header)
            .iter()
            .map(|h| align_header(h, align, width, has_invisible, false))
            .collect::<Vec<_>>()
            .join("\n");
    }
    let width = width + header.chars().count() - line_width(header, has_invisible);
    pad(header, width, align)
}

/// `_is_separating_line` of a data row.
fn is_separating_row(row: &[String]) -> bool {
    row.iter().take(2).any(|c| pyfmt::strip(c) == "\u{1}")
}

/// A `github` row of padded cells (`_build_simple_row`).
fn build_row(cells: &[String]) -> String {
    format!("|{}|", cells.join("|")).trim_end_matches(pyfmt::is_space).to_owned()
}

/// A `github` horizontal line.
fn build_line(padded_widths: &[usize]) -> String {
    build_row(&padded_widths.iter().map(|w| "-".repeat(*w)).collect::<Vec<_>>())
}

/// Appends the lines of a multiline row (`_append_multiline_row`).
fn append_multiline_row(lines: &mut Vec<String>, cells: &[String], padded_widths: &[usize]) {
    let colwidths: Vec<usize> = padded_widths.iter().map(|w| w.saturating_sub(2)).collect();
    let cells_lines: Vec<Vec<&str>> = cells.iter().map(|c| pyfmt::splitlines(c, false)).collect();
    let nlines = cells_lines.iter().map(Vec::len).max().unwrap_or(0);
    for i in 0..nlines {
        let row: Vec<String> = cells_lines
            .iter()
            .zip(&colwidths)
            .map(|(cl, w)| {
                let text = cl.get(i).map_or_else(|| " ".repeat(*w), |s| (*s).to_owned());
                format!(" {text} ")
            })
            .collect();
        lines.push(build_row(&row));
    }
}

/// `tabulate(rows, headers=headers, tablefmt="github", disable_numparse=True,
/// colalign=colalign)`.
pub(crate) fn tabulate_github(
    rows: &[Vec<String>],
    headers: &[String],
    colalign: Option<&[Align]>,
) -> String {
    let mut headers: Vec<String> = headers.to_vec();
    if !headers.is_empty() && !rows.is_empty() {
        let pad_n = rows[0].len().saturating_sub(headers.len());
        let mut padded = vec![String::new(); pad_n];
        padded.extend(headers);
        headers = padded;
    }
    let mut separating = Vec::new();
    let mut data: Vec<&Vec<String>> = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        if is_separating_row(row) {
            separating.push(i);
        } else {
            data.push(row);
        }
    }
    let plain: Vec<&str> = headers
        .iter()
        .map(String::as_str)
        .chain(data.iter().flat_map(|r| r.iter().map(String::as_str)))
        .collect();
    let plain = plain.join("\t");
    let has_invisible = strip_ansi(&plain).1;
    let multiline = plain.contains(['\r', '\n']);

    // columns, as izip_longest(*rows) with None (missing) as ""
    let ncols = data.iter().map(|r| r.len()).max().unwrap_or(0);
    let cols: Vec<Vec<String>> = (0..ncols)
        .map(|j| data.iter().map(|r| r.get(j).cloned().unwrap_or_default()).collect())
        .collect();
    // with numparse disabled every column is a string column: "left"
    let mut aligns = vec![Align::Left; ncols];
    if let Some(colalign) = colalign {
        for (idx, a) in colalign.iter().enumerate() {
            if idx >= aligns.len() {
                break;
            }
            aligns[idx] = *a;
        }
    }
    let mut minwidths: Vec<usize> = if headers.is_empty() {
        vec![0; ncols]
    } else {
        headers.iter().map(|h| cell_width(h, has_invisible, multiline) + 2).collect()
    };
    let cols: Vec<Vec<String>> = cols
        .iter()
        .zip(&aligns)
        .zip(&minwidths)
        .map(|((c, a), w)| align_column(c, *a, *w, has_invisible, multiline))
        .collect();
    let mut header_cells: Vec<String> = Vec::new();
    if headers.is_empty() {
        minwidths = cols
            .iter()
            .map(|c| c.iter().map(|cl| cell_width(cl, has_invisible, multiline)).max().unwrap_or(0))
            .collect();
    } else {
        let empty_col = vec![String::new()];
        let t_cols: Vec<&Vec<String>> =
            if cols.is_empty() { vec![&empty_col; headers.len()] } else { cols.iter().collect() };
        let aligns_headers: Vec<Align> =
            if aligns.is_empty() { vec![Align::Left; headers.len()] } else { aligns.clone() };
        minwidths = minwidths
            .iter()
            .zip(&t_cols)
            .map(|(minw, c)| {
                let widest =
                    c.iter().map(|cl| cell_width(cl, has_invisible, multiline)).max().unwrap_or(0);
                (*minw).max(widest)
            })
            .collect();
        header_cells = headers
            .iter()
            .zip(&aligns_headers)
            .zip(&minwidths)
            .map(|((h, a), w)| align_header(h, *a, *w, has_invisible, multiline))
            .collect();
    }
    // rows = zip(*cols), then the separating lines go back in
    let nrows = cols.iter().map(Vec::len).min().unwrap_or(0);
    let mut out_rows: Vec<Option<Vec<String>>> =
        (0..nrows).map(|i| Some(cols.iter().map(|c| c[i].clone()).collect())).collect();
    for index in separating {
        let index = index.min(out_rows.len());
        out_rows.insert(index, None);
    }

    let padded_widths: Vec<usize> = minwidths.iter().map(|w| w + 2).collect();
    let mut lines: Vec<String> = Vec::new();
    if header_cells.is_empty() {
        // "lineabove" is hidden only when there are headers
        lines.push(build_line(&padded_widths));
    }
    if !header_cells.is_empty() {
        if multiline {
            append_multiline_row(&mut lines, &header_cells, &padded_widths);
        } else {
            lines.push(build_row(
                &header_cells.iter().map(|h| format!(" {h} ")).collect::<Vec<_>>(),
            ));
        }
        lines.push(build_line(&padded_widths));
    }
    for row in &out_rows {
        match row {
            None => lines.push(build_line(&padded_widths)),
            Some(cells) if multiline => append_multiline_row(&mut lines, cells, &padded_widths),
            Some(cells) => {
                lines.push(build_row(&cells.iter().map(|c| format!(" {c} ")).collect::<Vec<_>>()))
            }
        }
    }
    if headers.is_empty() && out_rows.is_empty() { String::new() } else { lines.join("\n") }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| (*x).to_owned()).collect()
    }

    #[test]
    fn github_table() {
        let out = tabulate_github(
            &[s(&["a", "1"]), s(&["bbbbbb", "22"])],
            &s(&["Name", "N"]),
            Some(&[Align::Left, Align::Right]),
        );
        assert_eq!(out, "| Name   |   N |\n|--------|-----|\n| a      |   1 |\n| bbbbbb |  22 |");
    }

    #[test]
    fn header_only_and_empty() {
        assert_eq!(tabulate_github(&[], &s(&["H"]), None), "| H   |\n|-----|");
        assert_eq!(tabulate_github(&[], &[], None), "");
    }

    #[test]
    fn column_types() {
        assert!(column_is_numeric(&["1", "2.5", ""]));
        assert!(column_is_numeric(&["1,000"]));
        assert!(!column_is_numeric(&["", ""]));
        assert!(!column_is_numeric(&["True", "False"]));
        assert!(column_is_numeric(&["True", "1"]));
        assert!(!column_is_numeric(&["inf ", "1"]));
        assert!(column_is_numeric(&["inf"]));
        assert!(!column_is_numeric(&["1e999"]));
        assert!(!column_is_numeric(&["1,0000"]));
    }

    #[test]
    fn ansi_is_invisible() {
        assert_eq!(strip_ansi("\u{1b}[31mred\u{1b}[0m"), ("red".to_owned(), true));
        assert_eq!(strip_ansi("\u{1b}]8;;http://x\u{1b}\\link\u{1b}]8;;\u{1b}\\").0, "link");
    }
}
