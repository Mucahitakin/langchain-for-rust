//! A small reader for the flat XML documents of sitemaps and object store
//! listings: repeated records (`<url>`, `<Contents>`, `<Blob>`) with leaf
//! fields, and a few fields outside them.
//!
//! Document type declarations are refused and entities are never expanded:
//! only the five predefined entities and character references are resolved.
//! Nesting depth and the number of records are bounded.

use std::collections::HashMap;

use langchain_core::{Error, Result};
use quick_xml::Reader;
use quick_xml::events::Event;

/// Deepest element nesting accepted.
const MAX_DEPTH: usize = 64;

/// The contents of a document read by [`parse_records`].
#[derive(Debug, Default)]
pub(crate) struct Records {
    /// The local name of the root element.
    pub(crate) root: String,
    /// One map per record: the path of each leaf below the record (local
    /// names joined with `/`, such as `loc` or `Properties/Content-Length`)
    /// to its trimmed text; the first occurrence wins.
    pub(crate) records: Vec<HashMap<String, String>>,
    /// Leaves outside records, by their path below the root.
    pub(crate) fields: HashMap<String, String>,
}

/// Reads `xml`, collecting every element whose local name is in `record`
/// (at any depth, not nested in another record) as a record. More than
/// `max_records` records is an error. `what` names the document in errors.
pub(crate) fn parse_records(
    xml: &[u8],
    record: &[&str],
    max_records: usize,
    what: &str,
) -> Result<Records> {
    let malformed = |message: String| Error::Parse(format!("{what} is not valid XML: {message}"));
    let xml = xml.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(xml);
    let text = std::str::from_utf8(xml).map_err(|_| malformed("it is not UTF-8".into()))?;
    let mut reader = Reader::from_str(text);
    let mut records = Records::default();
    // Local names of the open elements.
    let mut stack: Vec<String> = Vec::new();
    // The open record: its depth in `stack` and its fields.
    let mut current: Option<(usize, HashMap<String, String>)> = None;
    let mut buffer = String::new();
    loop {
        let event = reader.read_event().map_err(|error| malformed(error.to_string()))?;
        match event {
            Event::Start(element) => {
                let name = element.local_name().into_inner().to_owned();
                if stack.is_empty() && records.root.is_empty() {
                    records.root.clone_from(&name);
                } else if stack.is_empty() {
                    return Err(malformed("more than one root element".into()));
                }
                stack.push(name);
                if stack.len() > MAX_DEPTH {
                    return Err(Error::LimitExceeded(format!(
                        "{what} nests elements deeper than {MAX_DEPTH}"
                    )));
                }
                let name = stack.last().map(String::as_str).unwrap_or_default();
                if current.is_none() && stack.len() > 1 && record.contains(&name) {
                    current = Some((stack.len(), HashMap::new()));
                }
                buffer.clear();
            }
            Event::Empty(element) => {
                let name = element.local_name().into_inner().to_owned();
                if stack.is_empty() {
                    if !records.root.is_empty() {
                        return Err(malformed("more than one root element".into()));
                    }
                    records.root = name;
                } else if current.is_none() && record.contains(&name.as_str()) {
                    push_record(&mut records, HashMap::new(), max_records, what)?;
                }
                buffer.clear();
            }
            Event::End(_) => {
                let text = buffer.trim();
                if !text.is_empty() {
                    match &mut current {
                        Some((depth, fields)) => {
                            let path = stack.get(*depth..).unwrap_or_default().join("/");
                            if !path.is_empty() {
                                fields.entry(path).or_insert_with(|| text.to_owned());
                            }
                        }
                        None => {
                            let path = stack.get(1..).unwrap_or_default().join("/");
                            if !path.is_empty() {
                                records.fields.entry(path).or_insert_with(|| text.to_owned());
                            }
                        }
                    }
                }
                buffer.clear();
                if current.as_ref().is_some_and(|(depth, _)| *depth == stack.len())
                    && let Some((_, fields)) = current.take()
                {
                    push_record(&mut records, fields, max_records, what)?;
                }
                stack.pop();
            }
            Event::Text(text) => buffer.push_str(&text.xml10_content()),
            Event::CData(data) => buffer.push_str(&data.xml10_content()),
            Event::GeneralRef(reference) => match reference.resolve_char_ref() {
                Ok(Some(c)) => buffer.push(c),
                Ok(None) => {
                    if let Some(entity) = quick_xml::escape::resolve_predefined_entity(&reference) {
                        buffer.push_str(entity);
                    }
                }
                Err(error) => return Err(malformed(error.to_string())),
            },
            Event::DocType(_) => {
                return Err(malformed("document type declarations are not allowed".into()));
            }
            Event::Eof => {
                if !stack.is_empty() {
                    return Err(malformed("unexpected end of document".into()));
                }
                if records.root.is_empty() {
                    return Err(malformed("the document is empty".into()));
                }
                return Ok(records);
            }
            Event::Comment(_) | Event::Decl(_) | Event::PI(_) => {}
        }
    }
}

fn push_record(
    records: &mut Records,
    fields: HashMap<String, String>,
    max_records: usize,
    what: &str,
) -> Result<()> {
    if records.records.len() >= max_records {
        return Err(Error::LimitExceeded(format!("{what} has more than {max_records} entries")));
    }
    records.records.push(fields);
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn reads_records_and_fields() {
        let xml = br#"<?xml version="1.0"?>
<EnumerationResults ServiceEndpoint="x">
  <Blobs>
    <Blob><Name>a &amp; b.txt</Name><Properties><Content-Length>12</Content-Length></Properties></Blob>
    <Blob><Name><![CDATA[c<d>]]></Name></Blob>
  </Blobs>
  <NextMarker>m&#65;</NextMarker>
</EnumerationResults>"#;
        let parsed = parse_records(xml, &["Blob"], 10, "listing").unwrap();
        assert_eq!(parsed.root, "EnumerationResults");
        assert_eq!(parsed.records.len(), 2);
        assert_eq!(parsed.records[0]["Name"], "a & b.txt");
        assert_eq!(parsed.records[0]["Properties/Content-Length"], "12");
        assert_eq!(parsed.records[1]["Name"], "c<d>");
        assert_eq!(parsed.fields["NextMarker"], "mA");
    }

    #[test]
    fn refuses_bad_documents() {
        let parse = |xml: &str| parse_records(xml.as_bytes(), &["url"], 2, "sitemap");
        assert!(parse("").is_err());
        assert!(parse("<urlset><url><loc>x</loc></url>").is_err());
        assert!(parse("<urlset><url></urlset>").is_err());
        assert!(parse(r#"<!DOCTYPE x [<!ENTITY a "b">]><urlset/>"#).is_err());
        assert!(parse("<a/><b/>").is_err());
        let three = "<urlset><url/><url/><url/></urlset>";
        assert!(matches!(parse(three), Err(Error::LimitExceeded(_))));
        let deep = format!("{}{}", "<a>".repeat(100), "</a>".repeat(100));
        assert!(matches!(parse(&deep), Err(Error::LimitExceeded(_))));
        // Unknown entities are dropped, not expanded.
        let parsed = parse("<urlset><url><loc>a&custom;b</loc></url></urlset>").unwrap();
        assert_eq!(parsed.records[0]["loc"], "ab");
    }
}
