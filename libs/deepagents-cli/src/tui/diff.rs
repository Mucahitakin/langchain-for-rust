//! Unified diffs as Python's `difflib` makes them (`SequenceMatcher` with its
//! `autojunk` heuristic, `unified_diff`, `ratio`), and the diff helpers of
//! `diff_utils.py` and `tui/widgets/diff.py`.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::Hash;

/// A matching block `(i, j, size)` of [`SequenceMatcher`].
type Block = (usize, usize, usize);

/// An opcode `(tag, i1, i2, j1, j2)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Opcode {
    /// `equal`, `replace`, `delete` or `insert`.
    pub tag: &'static str,
    /// Start in `a`.
    pub i1: usize,
    /// End in `a`.
    pub i2: usize,
    /// Start in `b`.
    pub j1: usize,
    /// End in `b`.
    pub j2: usize,
}

/// Python's `difflib.SequenceMatcher(None, a, b)` with `autojunk=True`.
pub struct SequenceMatcher<'a, T> {
    a: &'a [T],
    b: &'a [T],
    b2j: HashMap<&'a T, Vec<usize>>,
}

impl<'a, T: Eq + Hash> SequenceMatcher<'a, T> {
    /// A matcher of the two sequences.
    pub fn new(a: &'a [T], b: &'a [T]) -> Self {
        let mut b2j: HashMap<&T, Vec<usize>> = HashMap::new();
        for (i, elt) in b.iter().enumerate() {
            b2j.entry(elt).or_default().push(i);
        }
        let n = b.len();
        if n >= 200 {
            let ntest = n / 100 + 1;
            let popular: Vec<&T> =
                b2j.iter().filter(|(_, idxs)| idxs.len() > ntest).map(|(elt, _)| *elt).collect();
            for elt in popular {
                b2j.remove(elt);
            }
        }
        Self { a, b, b2j }
    }

    fn find_longest_match(&self, alo: usize, ahi: usize, blo: usize, bhi: usize) -> Block {
        let (a, b) = (self.a, self.b);
        let (mut besti, mut bestj, mut bestsize) = (alo, blo, 0);
        let mut j2len: HashMap<usize, usize> = HashMap::new();
        for (i, item) in a.iter().enumerate().take(ahi).skip(alo) {
            let mut newj2len: HashMap<usize, usize> = HashMap::new();
            if let Some(indices) = self.b2j.get(item) {
                for &j in indices {
                    if j < blo {
                        continue;
                    }
                    if j >= bhi {
                        break;
                    }
                    let prev = if j == 0 { 0 } else { j2len.get(&(j - 1)).copied().unwrap_or(0) };
                    let k = prev + 1;
                    newj2len.insert(j, k);
                    if k > bestsize {
                        besti = i + 1 - k;
                        bestj = j + 1 - k;
                        bestsize = k;
                    }
                }
            }
            j2len = newj2len;
        }
        while besti > alo && bestj > blo && a[besti - 1] == b[bestj - 1] {
            besti -= 1;
            bestj -= 1;
            bestsize += 1;
        }
        while besti + bestsize < ahi
            && bestj + bestsize < bhi
            && a[besti + bestsize] == b[bestj + bestsize]
        {
            bestsize += 1;
        }
        (besti, bestj, bestsize)
    }

    /// Python's `get_matching_blocks`, ending with `(len(a), len(b), 0)`.
    pub fn matching_blocks(&self) -> Vec<Block> {
        let (la, lb) = (self.a.len(), self.b.len());
        let mut queue = vec![(0, la, 0, lb)];
        let mut blocks = Vec::new();
        while let Some((alo, ahi, blo, bhi)) = queue.pop() {
            let (i, j, k) = self.find_longest_match(alo, ahi, blo, bhi);
            if k > 0 {
                blocks.push((i, j, k));
                if alo < i && blo < j {
                    queue.push((alo, i, blo, j));
                }
                if i + k < ahi && j + k < bhi {
                    queue.push((i + k, ahi, j + k, bhi));
                }
            }
        }
        blocks.sort_unstable();
        let (mut i1, mut j1, mut k1) = (0, 0, 0);
        let mut non_adjacent = Vec::new();
        for (i2, j2, k2) in blocks {
            if i1 + k1 == i2 && j1 + k1 == j2 {
                k1 += k2;
            } else {
                if k1 > 0 {
                    non_adjacent.push((i1, j1, k1));
                }
                (i1, j1, k1) = (i2, j2, k2);
            }
        }
        if k1 > 0 {
            non_adjacent.push((i1, j1, k1));
        }
        non_adjacent.push((la, lb, 0));
        non_adjacent
    }

    /// Python's `get_opcodes`.
    pub fn opcodes(&self) -> Vec<Opcode> {
        let (mut i, mut j) = (0, 0);
        let mut answer = Vec::new();
        for (ai, bj, size) in self.matching_blocks() {
            let tag = if i < ai && j < bj {
                "replace"
            } else if i < ai {
                "delete"
            } else if j < bj {
                "insert"
            } else {
                ""
            };
            if !tag.is_empty() {
                answer.push(Opcode { tag, i1: i, i2: ai, j1: j, j2: bj });
            }
            i = ai + size;
            j = bj + size;
            if size > 0 {
                answer.push(Opcode { tag: "equal", i1: ai, i2: i, j1: bj, j2: j });
            }
        }
        answer
    }

    /// Python's `get_grouped_opcodes(n)`.
    pub fn grouped_opcodes(&self, n: usize) -> Vec<Vec<Opcode>> {
        let mut codes = self.opcodes();
        if codes.is_empty() {
            codes.push(Opcode { tag: "equal", i1: 0, i2: 1, j1: 0, j2: 1 });
        }
        if let Some(first) = codes.first_mut()
            && first.tag == "equal"
        {
            first.i1 = first.i1.max(first.i2.saturating_sub(n));
            first.j1 = first.j1.max(first.j2.saturating_sub(n));
        }
        if let Some(last) = codes.last_mut()
            && last.tag == "equal"
        {
            last.i2 = last.i2.min(last.i1 + n);
            last.j2 = last.j2.min(last.j1 + n);
        }
        let nn = n + n;
        let mut groups = Vec::new();
        let mut group = Vec::new();
        for code in codes {
            let mut code = code;
            if code.tag == "equal" && code.i2 - code.i1 > nn {
                group.push(Opcode {
                    tag: "equal",
                    i1: code.i1,
                    i2: code.i2.min(code.i1 + n),
                    j1: code.j1,
                    j2: code.j2.min(code.j1 + n),
                });
                groups.push(std::mem::take(&mut group));
                code.i1 = code.i1.max(code.i2.saturating_sub(n));
                code.j1 = code.j1.max(code.j2.saturating_sub(n));
            }
            group.push(code);
        }
        if !group.is_empty() && !(group.len() == 1 && group[0].tag == "equal") {
            groups.push(group);
        }
        groups
    }

    /// Python's `ratio()`.
    pub fn ratio(&self) -> f64 {
        let matches: usize = self.matching_blocks().iter().map(|b| b.2).sum();
        let total = self.a.len() + self.b.len();
        if total == 0 {
            1.0
        } else {
            // Precision is not a concern for sequence lengths here.
            #[allow(clippy::cast_precision_loss)]
            let ratio = 2.0 * matches as f64 / total as f64;
            ratio
        }
    }
}

/// `SequenceMatcher(None, a, b).ratio()` of two strings, by character.
pub fn string_ratio(a: &str, b: &str) -> f64 {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    SequenceMatcher::new(&a, &b).ratio()
}

fn format_range_unified(start: usize, stop: usize) -> String {
    let mut beginning = start + 1;
    let length = stop - start;
    if length == 1 {
        return beginning.to_string();
    }
    if length == 0 {
        beginning -= 1;
    }
    format!("{beginning},{length}")
}

/// Python's `difflib.unified_diff(a, b, fromfile, tofile, lineterm="", n=n)`.
pub fn unified_diff(
    a: &[String],
    b: &[String],
    fromfile: &str,
    tofile: &str,
    n: usize,
) -> Vec<String> {
    let matcher = SequenceMatcher::new(a, b);
    let mut out = Vec::new();
    for (index, group) in matcher.grouped_opcodes(n).iter().enumerate() {
        if index == 0 {
            out.push(format!("--- {fromfile}"));
            out.push(format!("+++ {tofile}"));
        }
        let (Some(first), Some(last)) = (group.first(), group.last()) else { continue };
        out.push(format!(
            "@@ -{} +{} @@",
            format_range_unified(first.i1, last.i2),
            format_range_unified(first.j1, last.j2)
        ));
        for code in group {
            if code.tag == "equal" {
                out.extend(a[code.i1..code.i2].iter().map(|l| format!(" {l}")));
                continue;
            }
            if code.tag == "replace" || code.tag == "delete" {
                out.extend(a[code.i1..code.i2].iter().map(|l| format!("-{l}")));
            }
            if code.tag == "replace" || code.tag == "insert" {
                out.extend(b[code.j1..code.j2].iter().map(|l| format!("+{l}")));
            }
        }
    }
    out
}

/// Python's `str.splitlines()`.
pub fn py_splitlines(text: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut current = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                lines.push(std::mem::take(&mut current));
            }
            '\n' | '\u{0b}' | '\u{0c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}'
            | '\u{2029}' => lines.push(std::mem::take(&mut current)),
            other => current.push(other),
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    lines
}

/// Python's `DIFF_TRUNCATION_MARKER`.
pub const DIFF_TRUNCATION_MARKER: &str = "...";

/// Line counts of a change, Python's `DiffStats`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiffStats {
    /// Added lines.
    pub additions: usize,
    /// Removed lines.
    pub deletions: usize,
}

/// Python's `HUNK_RE`: old start, old count, new start, new count.
pub fn parse_hunk(line: &str) -> Option<(usize, Option<usize>, usize, Option<usize>)> {
    let rest = line.strip_prefix("@@ -")?;
    let (old, rest) = rest.split_once(" +")?;
    let new_end = rest.find(|c: char| !(c.is_ascii_digit() || c == ','))?;
    let new = &rest[..new_end];
    if !rest[new_end..].starts_with(' ') && !rest[new_end..].is_empty() {
        return None;
    }
    let parse = |part: &str| -> Option<(usize, Option<usize>)> {
        match part.split_once(',') {
            Some((start, count)) => Some((start.parse().ok()?, Some(count.parse().ok()?))),
            None => Some((part.parse().ok()?, None)),
        }
    };
    let (old_start, old_count) = parse(old)?;
    let (new_start, new_count) = parse(new)?;
    Some((old_start, old_count, new_start, new_count))
}

fn opens_file_header(lines: &[String], index: usize) -> bool {
    index + 2 < lines.len()
        && lines[index].starts_with("--- ")
        && lines[index + 1].starts_with("+++ ")
        && parse_hunk(&lines[index + 2]).is_some()
}

/// Python's `file_header_indexes`.
pub fn file_header_indexes(lines: &[String]) -> HashSet<usize> {
    let mut indexes = HashSet::new();
    let (mut old_remaining, mut new_remaining) = (0_i64, 0_i64);
    let mut inside_hunk = false;
    for (index, line) in lines.iter().enumerate() {
        if let Some((_, old_count, _, new_count)) = parse_hunk(line) {
            old_remaining = i64::try_from(old_count.unwrap_or(1)).unwrap_or(i64::MAX);
            new_remaining = i64::try_from(new_count.unwrap_or(1)).unwrap_or(i64::MAX);
            inside_hunk = old_remaining > 0 || new_remaining > 0;
            continue;
        }
        if inside_hunk {
            if opens_file_header(lines, index) {
                inside_hunk = false;
            } else if line.starts_with('\\') {
                continue;
            } else if line.starts_with('-') {
                old_remaining -= 1;
            } else if line.starts_with('+') {
                new_remaining -= 1;
            } else if line.starts_with(' ') {
                old_remaining -= 1;
                new_remaining -= 1;
            } else {
                inside_hunk = false;
            }
            if inside_hunk {
                inside_hunk = old_remaining > 0 || new_remaining > 0;
                continue;
            }
        }
        if opens_file_header(lines, index) {
            indexes.insert(index);
            indexes.insert(index + 1);
        }
    }
    indexes
}

/// Python's `count_diff_change_lines`.
pub fn count_diff_change_lines(lines: &[String]) -> DiffStats {
    let headers = file_header_indexes(lines);
    let mut stats = DiffStats::default();
    for (index, line) in lines.iter().enumerate() {
        if headers.contains(&index) {
            continue;
        }
        if line.starts_with('+') {
            stats.additions += 1;
        } else if line.starts_with('-') {
            stats.deletions += 1;
        }
    }
    stats
}

/// Python's `compute_unified_diff`: the diff (`None` without changes) and
/// the counts taken before truncation.
pub fn compute_unified_diff(
    before: &str,
    after: &str,
    display_path: &str,
    max_lines: Option<usize>,
) -> (Option<Vec<String>>, DiffStats) {
    let mut lines = unified_diff(
        &py_splitlines(before),
        &py_splitlines(after),
        &format!("{display_path} (before)"),
        &format!("{display_path} (after)"),
        3,
    );
    if lines.is_empty() {
        return (None, DiffStats::default());
    }
    let stats = count_diff_change_lines(&lines);
    if let Some(max) = max_lines
        && lines.len() > max
    {
        lines.truncate(max.saturating_sub(1));
        lines.push(DIFF_TRUNCATION_MARKER.to_owned());
    }
    (Some(lines), stats)
}

/// The kind of a rendered diff row, Python's `_RowKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowKind {
    /// Unchanged line.
    Context,
    /// Added line.
    Added,
    /// Removed line.
    Removed,
    /// Between two hunks.
    Separator,
    /// The body was clipped.
    Truncated,
    /// Anything else.
    Note,
}

/// One rendered line of a diff, Python's `_Row`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    /// What it is.
    pub kind: RowKind,
    /// The line without its marker.
    pub text: String,
    /// Line number in the new file (old file for removed rows).
    pub number: Option<usize>,
}

/// Python's `_parse_rows`.
pub fn parse_rows(lines: &[String]) -> Vec<Row> {
    let headers = file_header_indexes(lines);
    let mut rows = Vec::new();
    let (mut old, mut new) = (0, 0);
    let mut seen_hunk = false;
    for (index, line) in lines.iter().enumerate() {
        if headers.contains(&index) {
            continue;
        }
        if let Some((old_start, _, new_start, _)) = parse_hunk(line) {
            old = old_start;
            new = new_start;
            if seen_hunk {
                rows.push(Row { kind: RowKind::Separator, text: String::new(), number: None });
            }
            seen_hunk = true;
        } else if let Some(text) = line.strip_prefix('-') {
            rows.push(Row { kind: RowKind::Removed, text: text.to_owned(), number: Some(old) });
            old += 1;
        } else if let Some(text) = line.strip_prefix('+') {
            rows.push(Row { kind: RowKind::Added, text: text.to_owned(), number: Some(new) });
            new += 1;
        } else if let Some(text) = line.strip_prefix(' ') {
            rows.push(Row { kind: RowKind::Context, text: text.to_owned(), number: Some(new) });
            old += 1;
            new += 1;
        } else if line == DIFF_TRUNCATION_MARKER {
            rows.push(Row { kind: RowKind::Truncated, text: String::new(), number: None });
        } else {
            rows.push(Row { kind: RowKind::Note, text: line.clone(), number: None });
        }
    }
    rows
}

/// The diff of two fragments without file headers, Python's
/// `EditFileRenderer._generate_diff`.
pub fn fragment_diff(old: &str, new: &str) -> Vec<String> {
    if old.is_empty() && new.is_empty() {
        return Vec::new();
    }
    let lines = unified_diff(&py_splitlines(old), &py_splitlines(new), "before", "after", 3);
    if lines.len() > 2 { lines[2..].to_vec() } else { lines }
}

/// Character ranges, `(start, end)`.
pub type Ranges = Vec<(usize, usize)>;

/// Characters of a removed/added pair that changed.
pub fn changed_ranges(old: &str, new: &str) -> (Ranges, Ranges) {
    let a: Vec<char> = old.chars().collect();
    let b: Vec<char> = new.chars().collect();
    let matcher = SequenceMatcher::new(&a, &b);
    let mut old_ranges = Vec::new();
    let mut new_ranges = Vec::new();
    for code in matcher.opcodes() {
        if code.tag == "equal" {
            continue;
        }
        if code.i2 > code.i1 {
            old_ranges.push((code.i1, code.i2));
        }
        if code.j2 > code.j1 {
            new_ranges.push((code.j1, code.j2));
        }
    }
    (old_ranges, new_ranges)
}

/// Unique, ordered elements; used to keep provider order stable.
pub fn ordered_unique<I: IntoIterator<Item = String>>(items: I) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for item in items {
        if seen.insert(item.clone()) {
            out.push(item);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn lines(text: &str) -> Vec<String> {
        text.lines().map(str::to_owned).collect()
    }

    #[test]
    fn unified_diff_matches_difflib() {
        let a = lines("a\nb\nc\nd\ne\nf\ng\nh\ni\nj");
        let b = lines("a\nb\nc\nD\ne\nf\ng\nh\ni\nj\nk");
        let diff = unified_diff(&a, &b, "x (before)", "x (after)", 3);
        assert_eq!(
            diff,
            vec![
                "--- x (before)",
                "+++ x (after)",
                "@@ -1,10 +1,11 @@",
                " a",
                " b",
                " c",
                "-d",
                "+D",
                " e",
                " f",
                " g",
                " h",
                " i",
                " j",
                "+k",
            ]
        );
    }

    #[test]
    fn grouped_hunks_split_like_difflib() {
        let a: Vec<String> = (1..=20).map(|i| i.to_string()).collect();
        let mut b = a.clone();
        b[1] = "two".into();
        b[17] = "eighteen".into();
        let diff = unified_diff(&a, &b, "f", "t", 3);
        assert!(diff.contains(&"@@ -1,5 +1,5 @@".to_owned()));
        assert!(diff.contains(&"@@ -15,6 +15,6 @@".to_owned()));
    }

    #[test]
    fn ratio_like_python() {
        assert!((string_ratio("abcd", "bcde") - 0.75).abs() < 1e-9);
        assert!((string_ratio("", "") - 1.0).abs() < 1e-9);
    }

    #[test]
    fn splitlines_like_python() {
        assert_eq!(py_splitlines("a\r\nb\rc\n"), vec!["a", "b", "c"]);
        assert_eq!(py_splitlines(""), Vec::<String>::new());
        assert_eq!(py_splitlines("a\n\nb"), vec!["a", "", "b"]);
    }

    #[test]
    fn rows_number_new_side() {
        let diff = lines("--- p (before)\n+++ p (after)\n@@ -1,2 +1,2 @@\n x\n-y\n+z");
        let rows = parse_rows(&diff);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[1], Row { kind: RowKind::Removed, text: "y".into(), number: Some(2) });
        assert_eq!(rows[2], Row { kind: RowKind::Added, text: "z".into(), number: Some(2) });
        assert_eq!(count_diff_change_lines(&diff), DiffStats { additions: 1, deletions: 1 });
    }
}
