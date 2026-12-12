//! The HTML of tables with merged cells
//! (`unstructured.common.html_table`).

use super::super::unstructured_elements::{is_py_space, py_split_join};

/// A cell: its text, columns and rows.
pub(super) type SpannedCell = (String, i64, i64);

/// `_format_td`
fn format_td((text, columns, rows): &SpannedCell) -> String {
    let escaped = text
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#x27;");
    let text = py_split_join(&escaped.replace('\n', "<br/>"));
    let mut attributes = String::new();
    if *columns > 1 {
        attributes.push_str(&format!(" colspan=\"{columns}\""));
    }
    if *rows != 1 {
        attributes.push_str(&format!(" rowspan=\"{rows}\""));
    }
    if text.is_empty() {
        format!("<td{attributes}/>")
    } else {
        format!("<td{attributes}>{text}</td>")
    }
}

/// `htmlify_matrix_of_spanned_cell_texts`
pub(super) fn htmlify(rows: &[Vec<SpannedCell>]) -> String {
    if rows.is_empty() {
        return String::new();
    }
    let rows: String = rows
        .iter()
        .map(|row| format!("<tr>{}</tr>", row.iter().map(format_td).collect::<String>()))
        .collect();
    format!("<table>{rows}</table>")
}

/// `HtmlTable.from_html_text(html).html` of what [`htmlify`] gives: lxml
/// parses it, normalizes the white space of every text and writes it.
pub(super) fn normalized(html: &str) -> String {
    let html = html.replace("<tr></tr>", "<tr/>").replace("&quot;", "\"").replace("&#x27;", "'");
    let mut out = String::with_capacity(html.len());
    let mut rest = html.as_str();
    while let Some(open) = rest.find('<') {
        let (text, tail) = rest.split_at(open);
        let after_break = out.ends_with("<br/>");
        push_text(&mut out, text, after_break);
        let end = tail.find('>').map_or(tail.len(), |i| i + 1);
        out.push_str(&tail[..end]);
        rest = &tail[end..];
    }
    out.push_str(rest);
    out
}

/// The text of an element, or the one after a `<br/>`, which keeps a space
/// at each end.
fn push_text(out: &mut String, text: &str, tail: bool) {
    let words = py_split_join(text);
    if words.is_empty() {
        return;
    }
    let space = |c: Option<char>| if tail && c.is_some_and(is_py_space) { " " } else { "" };
    out.push_str(space(text.chars().next()));
    out.push_str(&words);
    out.push_str(space(text.chars().next_back()));
}

/// `collapse_matrix_of_keyed_cells_to_spans`: cells next to each other with
/// the same key become one.
pub(super) fn collapse(matrix: &[Vec<(&str, usize)>]) -> Vec<Vec<SpannedCell>> {
    let mut consumed: Vec<Vec<bool>> = matrix.iter().map(|row| vec![false; row.len()]).collect();
    let mut out = Vec::with_capacity(matrix.len());
    for (r, row) in matrix.iter().enumerate() {
        let mut spanned = Vec::new();
        for (c, (text, key)) in row.iter().enumerate() {
            if consumed[r][c] {
                continue;
            }
            let columns = row[c..].iter().take_while(|(_, k)| k == key).count();
            let rows = 1 + matrix[r + 1..]
                .iter()
                .take_while(|next| {
                    next.get(c..c + columns)
                        .is_some_and(|cells| cells.iter().all(|(_, k)| k == key))
                })
                .count();
            for row in &mut consumed[r..r + rows] {
                row[c..c + columns].fill(true);
            }
            spanned.push((
                (*text).to_owned(),
                i64::try_from(columns).unwrap_or(i64::MAX),
                i64::try_from(rows).unwrap_or(i64::MAX),
            ));
        }
        out.push(spanned);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_merged_cells() {
        let matrix =
            vec![vec![("a", 1), ("a", 1), ("b \"x\"", 2)], vec![("a", 1), ("a", 1), ("", 3)]];
        let html = htmlify(&collapse(&matrix));
        assert_eq!(
            html,
            "<table><tr><td colspan=\"2\" rowspan=\"2\">a</td><td>b &quot;x&quot;</td></tr>\
             <tr><td/></tr></table>"
        );
        let cell = |text: &str| (text.to_owned(), 1, 1);
        let html = htmlify(&[vec![cell(" a \n b's\n\n"), cell("<&")], vec![]]);
        assert_eq!(
            normalized(&html),
            "<table><tr><td>a<br/> b's<br/><br/></td><td>&lt;&amp;</td></tr><tr/></table>"
        );
    }
}
