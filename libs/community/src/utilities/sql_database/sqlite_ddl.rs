//! What SQLAlchemy's SQLite dialect reads from a table's `CREATE TABLE`
//! text, because `PRAGMA`s do not report it: constraint names, foreign key
//! deferral, unique constraints and CHECK constraints.

use langchain_core::{Error, Result};
use regex::Regex;

fn pattern(text: &str) -> Result<Regex> {
    Regex::new(text).map_err(|e| Error::Config(format!("bad pattern: {e}")))
}

/// `_find_cols_in_sig`: the quoted or bare names in a column list.
pub(crate) fn cols_in_sig(sig: &str) -> Result<Vec<String>> {
    let re = pattern(r#"(?i)(?:"(.+?)")|([a-z0-9_]+)"#)?;
    Ok(re
        .captures_iter(sig)
        .filter_map(|c| c.get(1).or_else(|| c.get(2)).map(|m| m.as_str().to_owned()))
        .collect())
}

/// `get_pk_constraint`'s name: `CONSTRAINT name PRIMARY KEY`.
pub(crate) fn pk_name(sql: &str) -> Result<Option<String>> {
    let re = pattern(r#"(?i)CONSTRAINT\s+(?:"(.+?)"|(\w+))\s+PRIMARY\s+KEY"#)?;
    Ok(re.captures(sql).and_then(|c| c.get(1).or_else(|| c.get(2)).map(|m| m.as_str().to_owned())))
}

/// A foreign key as `parse_fks` reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedForeignKey {
    pub(crate) name: Option<String>,
    pub(crate) columns: Vec<String>,
    pub(crate) referred_table: String,
    pub(crate) referred_columns: Vec<String>,
    pub(crate) deferrable: Option<bool>,
    pub(crate) initially: Option<String>,
}

/// `parse_fks` with `FK_PATTERN`.
pub(crate) fn foreign_keys(sql: &str) -> Result<Vec<ParsedForeignKey>> {
    let re = pattern(concat!(
        r#"(?i)(?:CONSTRAINT\s+(?:"(.+?)"|(\w+))\s+)?"#,
        r"FOREIGN\s+KEY\s*\(\s*(.+?)\s*\)\s+",
        r#"REFERENCES\s+(?:(?:"(.+?)")|([a-z0-9_]+))\s*\(\s*"#,
        r#"((?:"[^"]+"|[a-z0-9_]+)(?:(?:\s*,\s*|\s+)(?:"[^"]+"|[a-z0-9_]+))*\s*)\)\s*"#,
        r"((?:ON\s+(?:DELETE|UPDATE)\s+",
        r"(?:SET\s+NULL|SET\s+DEFAULT|CASCADE|RESTRICT|",
        r"NO\s+ACTION)\s*)*)",
        r"((?:NOT\s+)?DEFERRABLE)?",
        r"(?:\s+INITIALLY\s+(DEFERRED|IMMEDIATE))?",
    ))?;
    let mut keys = Vec::new();
    for c in re.captures_iter(sql) {
        let text = |i: usize| c.get(i).map(|m| m.as_str().to_owned());
        keys.push(ParsedForeignKey {
            name: text(1).or_else(|| text(2)),
            columns: cols_in_sig(&text(3).unwrap_or_default())?,
            referred_table: text(4).or_else(|| text(5)).unwrap_or_default(),
            referred_columns: cols_in_sig(&text(6).unwrap_or_default())?,
            deferrable: text(8).map(|d| !d.to_uppercase().contains("NOT")),
            initially: text(9).map(|i| i.to_uppercase()),
        });
    }
    Ok(keys)
}

/// `parse_uqs`: named or table-level `UNIQUE (…)` constraints first, then
/// columns declared `UNIQUE` inline (unnamed).
pub(crate) fn unique_constraints(sql: &str) -> Result<Vec<(Option<String>, Vec<String>)>> {
    let explicit = pattern(r#"(?i)(?:CONSTRAINT\s+(?:"(.+?)"|(\w+))\s+)?UNIQUE\s*\((.+?)\)"#)?;
    let inline = pattern(concat!(
        r#"(?i)(?:(".+?")|(?:[\[`])?([a-z0-9_]+)(?:[\]`])?)[\t ]"#,
        r"+[a-z0-9_]+(?:[\t ]+[a-z0-9_]+)*?[\t ]+UNIQUE",
    ))?;
    let mut found = Vec::new();
    for c in explicit.captures_iter(sql) {
        let name = c.get(1).or_else(|| c.get(2)).map(|m| m.as_str().to_owned());
        found.push((name, cols_in_sig(c.get(3).map_or("", |m| m.as_str()))?));
    }
    for c in inline.captures_iter(sql) {
        let column = c.get(1).or_else(|| c.get(2)).map_or("", |m| m.as_str());
        found.push((None, cols_in_sig(column)?));
    }
    Ok(found)
}

/// `util.find_matching_paren`: the index of the `)` closing the `(` at
/// `open`.
fn matching_paren(text: &str, open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (i, b) in text.bytes().enumerate().skip(open) {
        match b {
            b'(' => depth += 1,
            b')' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// The constraint name written just before `CHECK` at `at`, if the text
/// there is `CONSTRAINT <name> `, with its quotes removed.
fn constraint_name_before(sql: &str, at: usize) -> Option<String> {
    let before = sql.get(..at)?.trim_end_matches(|c: char| c.is_whitespace());
    if before.len() == sql.get(..at)?.len() {
        return None;
    }
    let bytes = before.as_bytes();
    let last = *bytes.last()?;
    let (start, name) = match last {
        b'"' | b'\'' | b'`' | b']' => {
            let open = if last == b']' { '[' } else { char::from(last) };
            let inner = before.get(..before.len() - 1)?;
            let start = inner.rfind(open)?;
            (start, before.get(start + 1..before.len() - 1)?.to_owned())
        }
        _ => {
            let start = before
                .rfind(|c: char| !(c.is_alphanumeric() || c == '_'))
                .map_or(0, |i| i + before[i..].chars().next().map_or(1, char::len_utf8));
            (start, before.get(start..)?.to_owned())
        }
    };
    if name.is_empty() {
        return None;
    }
    let head = before.get(..start)?;
    let keyword = head.trim_end_matches(|c: char| c.is_whitespace());
    if keyword.len() == head.len() || keyword.len() < 10 {
        return None;
    }
    let word_start = keyword.len() - 10;
    let word = keyword.get(word_start..)?;
    let boundary = word_start == 0 || !is_word(keyword.as_bytes()[word_start - 1]);
    (word.eq_ignore_ascii_case("CONSTRAINT") && boundary).then_some(name)
}

/// `get_check_constraints`: every `[CONSTRAINT name] CHECK (…)` with the
/// text between its parentheses, sorted by name with unnamed ones last.
pub(crate) fn check_constraints(sql: &str) -> Vec<(Option<String>, String)> {
    let upper = sql.to_ascii_uppercase();
    let bytes = sql.as_bytes();
    let mut checks = Vec::new();
    let mut from = 0;
    while let Some(found) = upper.get(from..).and_then(|rest| rest.find("CHECK")) {
        let at = from + found;
        from = at + 5;
        if at > 0 && is_word(bytes[at - 1]) {
            continue;
        }
        let after = &sql[at + 5..];
        let open = at + 5 + (after.len() - after.trim_start().len());
        if bytes.get(open) != Some(&b'(') {
            continue;
        }
        if let Some(close) = matching_paren(sql, open) {
            let text = sql[open + 1..close].trim().to_owned();
            checks.push((constraint_name_before(sql, at), text));
        }
    }
    checks.sort_by(|a, b| a.0.as_deref().unwrap_or("~").cmp(b.0.as_deref().unwrap_or("~")));
    checks
}

/// `_get_column_info`'s type of a generated column: `INTEGER GENERATED
/// ALWAYS` becomes `INTEGER`.
pub(crate) fn strip_generated(declared: &str) -> Result<String> {
    let without = pattern("(?i)generated")?.replace_all(declared, "").into_owned();
    Ok(pattern("(?i)always")?.replace_all(&without, "").trim().to_owned())
}

/// `get_columns`' `sqltext` of a generated column, read from the table's
/// SQL; empty when not found.
pub(crate) fn computed_sqltext(table_sql: &str, column: &str) -> Result<String> {
    let body =
        pattern(r"(?is)^create table .*?\((.*)\)(?:\s*,?\s*(?:WITHOUT\s+ROWID|STRICT))*\n?$")?;
    let Some(inner) = body.captures(table_sql).and_then(|c| c.get(1)) else {
        return Ok(String::new());
    };
    let column = pattern(&format!(
        r"(?i){}[^,]*\s+GENERATED\s+ALWAYS\s+AS\s+\((.*)\)\s*(?:virtual|stored)?",
        regex::escape(column)
    ))?;
    Ok(column
        .captures(inner.as_str())
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_owned())
        .unwrap_or_default())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn reads_constraints_like_sqlalchemy() {
        let sql = "CREATE TABLE t (\n\tid INTEGER, \n\tcode TEXT UNIQUE, \n\tqty INTEGER \
                   CHECK (qty > (0)), \n\tpid INTEGER, \n\tCONSTRAINT pk_t PRIMARY KEY (id), \n\t\
                   CONSTRAINT fk_p FOREIGN KEY(pid) REFERENCES \"Parent\" (id) DEFERRABLE \
                   INITIALLY DEFERRED, \n\tCONSTRAINT uq_c UNIQUE (code, qty), \n\t\
                   CONSTRAINT \"ck q\" CHECK (qty < 10)\n)";
        assert_eq!(pk_name(sql).unwrap().as_deref(), Some("pk_t"));
        let fks = foreign_keys(sql).unwrap();
        assert_eq!(fks.len(), 1);
        assert_eq!(fks[0].name.as_deref(), Some("fk_p"));
        assert_eq!(fks[0].referred_table, "Parent");
        assert_eq!(fks[0].deferrable, Some(true));
        assert_eq!(fks[0].initially.as_deref(), Some("DEFERRED"));
        assert_eq!(
            unique_constraints(sql).unwrap(),
            vec![
                (Some("uq_c".into()), vec!["code".into(), "qty".into()]),
                (None, vec!["code".into()]),
                // As in Python; no automatic index has this signature.
                (None, vec!["CONSTRAINT".into()]),
            ]
        );
        assert_eq!(
            check_constraints(sql),
            vec![(Some("ck q".into()), "qty < 10".into()), (None, "qty > (0)".into())]
        );
    }
}
