//! E-mail files (`.eml`) as `unstructured`'s `partition_email` reads them
//! (langchain-community `UnstructuredEmailLoader`).
//!
//! The body is the `text/html` part (`content_source`, the default) or the
//! `text/plain` one, falling back to the other; HTML is split into its
//! blocks (headings are `Title`, list items `ListItem`, tables `Table` with
//! `text_as_html`, other blocks classified as text), plain text into lines,
//! as `partition_text`. Every element carries `sent_from`, `sent_to`,
//! `cc_recipient`, `bcc_recipient`, `subject`, `email_message_id` and the
//! send date as `last_modified`.

use std::path::PathBuf;

use async_trait::async_trait;
use langchain_core::{BaseLoader, Document, Error, Result};
use mail_parser::{Address, AddressList, MessageParser, PartKind};
use serde_json::{Map, Value};

use super::unstructured_elements::{
    Element, UnstructuredMode, classify, escape_html, file_metadata, to_documents,
};

/// Which body part is partitioned (`content_source`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ContentSource {
    /// `text/html`, else `text/plain`.
    #[default]
    Html,
    /// `text/plain`, else `text/html`.
    Plain,
}

/// Loads `.eml` files as `unstructured` does.
#[derive(Debug, Clone)]
pub struct UnstructuredEmailLoader {
    file_path: PathBuf,
    mode: UnstructuredMode,
    content_source: ContentSource,
    process_attachments: bool,
}

fn addresses(list: Option<AddressList<'_>>) -> Vec<String> {
    let mut out = Vec::new();
    let Some(list) = list else { return out };
    let mut push = |name: Option<&str>, address: Option<&str>| match (name, address) {
        (Some(n), Some(a)) if !n.is_empty() => out.push(format!("{n} <{a}>")),
        (_, Some(a)) => out.push(a.to_owned()),
        (Some(n), None) => out.push(n.to_owned()),
        (None, None) => {}
    };
    for address in list.iter() {
        match address {
            Address::Mailbox(m) => push(m.name(), m.address()),
            Address::Group(g) => {
                for m in g.mailboxes() {
                    push(m.name(), m.address());
                }
            }
        }
    }
    out
}

fn is_email_address(text: &str) -> bool {
    let text = text.trim();
    let Some((local, domain)) = text.split_once('@') else { return false };
    !local.is_empty()
        && !text.contains(char::is_whitespace)
        && domain.contains('.')
        && !domain.starts_with('.')
        && !domain.ends_with('.')
        && !domain.contains('@')
}

/// `partition_text`: one element per line (`\s*\n\s*` splits), with
/// e-mail addresses as `EmailAddress`.
pub fn partition_text(text: &str) -> Vec<Element> {
    text.split('\n')
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(|line| {
            if is_email_address(line) { Element::new("EmailAddress", line) } else { classify(line) }
        })
        .collect()
}

fn collapse(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// HTML blocks as elements: headings, list items, tables and the other
/// block-level text.
pub fn partition_html(html: &str) -> Vec<Element> {
    use scraper::{ElementRef, Html, Node, Selector};
    const BLOCKS: &[&str] = &[
        "p",
        "div",
        "li",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "pre",
        "blockquote",
        "table",
        "address",
        "section",
        "article",
        "body",
        "td",
        "tr",
        "ul",
        "ol",
        "br",
    ];
    fn walk(node: ElementRef<'_>, rows: &Selector, out: &mut Vec<Element>, buffer: &mut String) {
        let flush = |buffer: &mut String, out: &mut Vec<Element>| {
            let text = collapse(buffer);
            buffer.clear();
            if !text.is_empty() {
                out.push(classify(&text));
            }
        };
        for child in node.children() {
            match child.value() {
                Node::Text(text) => buffer.push_str(text),
                Node::Element(element) => {
                    let Some(child) = ElementRef::wrap(child) else { continue };
                    let name = element.name();
                    if matches!(name, "script" | "style" | "head" | "title") {
                        continue;
                    }
                    if !BLOCKS.contains(&name) {
                        walk(child, rows, out, buffer);
                        continue;
                    }
                    flush(buffer, out);
                    match name {
                        "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                            let text = collapse(&child.text().collect::<String>());
                            if !text.is_empty() {
                                out.push(Element::new("Title", text));
                            }
                        }
                        "li" => {
                            let text = collapse(&child.text().collect::<String>());
                            if !text.is_empty() {
                                out.push(Element::new("ListItem", text));
                            }
                        }
                        "table" => {
                            let mut html = String::from("<table>");
                            let mut texts = Vec::new();
                            for row in child.select(rows) {
                                html.push_str("<tr>");
                                for cell in row.child_elements() {
                                    let tag = cell.value().name();
                                    if tag != "td" && tag != "th" {
                                        continue;
                                    }
                                    let text = collapse(&cell.text().collect::<String>());
                                    if text.is_empty() {
                                        html.push_str(&format!("<{tag}/>"));
                                    } else {
                                        html.push_str(&format!(
                                            "<{tag}>{}</{tag}>",
                                            escape_html(&text)
                                        ));
                                        texts.push(text);
                                    }
                                }
                                html.push_str("</tr>");
                            }
                            html.push_str("</table>");
                            if !texts.is_empty() {
                                let mut element = Element::new("Table", texts.join(" "));
                                element.metadata.insert("text_as_html".into(), Value::from(html));
                                out.push(element);
                            }
                        }
                        _ => {
                            walk(child, rows, out, buffer);
                            flush(buffer, out);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let Ok(rows) = Selector::parse("tr") else { return Vec::new() };
    let document = Html::parse_document(html);
    let mut out = Vec::new();
    let mut buffer = String::new();
    walk(document.root_element(), &rows, &mut out, &mut buffer);
    let text = collapse(&buffer);
    if !text.is_empty() {
        out.push(classify(&text));
    }
    out
}

impl UnstructuredEmailLoader {
    /// Loads `file_path` in `mode` (Python's default is `single`).
    pub fn new(file_path: impl Into<PathBuf>, mode: UnstructuredMode) -> Self {
        Self {
            file_path: file_path.into(),
            mode,
            content_source: ContentSource::Html,
            process_attachments: false,
        }
    }

    /// `content_source` (default `text/html`).
    #[must_use]
    pub fn with_content_source(mut self, source: ContentSource) -> Self {
        self.content_source = source;
        self
    }

    /// `process_attachments` (default `false`): text attachments are
    /// partitioned as text, with `attached_to_filename`.
    #[must_use]
    pub fn with_process_attachments(mut self, process: bool) -> Self {
        self.process_attachments = process;
        self
    }

    /// The elements of the message, as `partition_email`.
    pub fn elements(&self, data: &[u8]) -> Result<Vec<Element>> {
        let message = MessageParser::default()
            .parse(data)
            .ok_or_else(|| Error::Parse("the file is not an e-mail message".into()))?;
        let html = message
            .html_body()
            .enumerate()
            .find(|(_, p)| matches!(p.kind(), PartKind::Html))
            .and_then(|(i, _)| message.body_html(i));
        let plain = message
            .text_body()
            .enumerate()
            .find(|(_, p)| matches!(p.kind(), PartKind::Text))
            .and_then(|(i, _)| message.body_text(i));
        let html = html.map(|h| partition_html(&h));
        let plain = plain.map(|t| partition_text(&t));
        let mut elements = match self.content_source {
            ContentSource::Html => html.or(plain),
            ContentSource::Plain => plain.or(html),
        }
        .unwrap_or_default();
        let mut meta = file_metadata(&self.file_path, "message/rfc822");
        let mut put = |key: &str, values: Vec<String>| {
            if !values.is_empty() {
                meta.insert(key.into(), Value::from(values));
            }
        };
        put("sent_from", addresses(message.from()));
        put("sent_to", addresses(message.to()));
        put("cc_recipient", addresses(message.cc()));
        put("bcc_recipient", addresses(message.bcc()));
        if let Some(subject) = message.subject() {
            meta.insert("subject".into(), Value::from(subject));
        }
        if let Some(id) = message.message_id() {
            meta.insert("email_message_id".into(), Value::from(id.trim_matches(['<', '>'])));
        }
        if let Some(date) = message.date() {
            meta.insert("last_modified".into(), Value::from(date.to_rfc3339()));
        }
        for element in &mut elements {
            let own: Map<String, Value> = std::mem::take(&mut element.metadata);
            element.metadata = meta.clone();
            element.metadata.extend(own);
        }
        if self.process_attachments {
            let parent = meta.get("filename").cloned().unwrap_or(Value::Null);
            for part in message.attachments() {
                if !part.is_text() {
                    continue;
                }
                let name = part.attachment_name().unwrap_or_default().to_owned();
                let text = String::from_utf8_lossy(part.raw_body()).into_owned();
                let mut found = if matches!(part.kind(), PartKind::Html) {
                    partition_html(&text)
                } else {
                    partition_text(&text)
                };
                for element in &mut found {
                    element.metadata.insert("filename".into(), Value::from(name.clone()));
                    element.metadata.insert("attached_to_filename".into(), parent.clone());
                }
                elements.extend(found);
            }
        }
        Ok(elements)
    }
}

#[async_trait]
impl BaseLoader for UnstructuredEmailLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        let path = self.file_path.clone();
        let data = tokio::fs::read(&path)
            .await
            .map_err(|e| Error::InvalidInput(format!("{}: {e}", path.display())))?;
        let elements = self.elements(&data)?;
        Ok(to_documents(elements, self.mode, &self.file_path.to_string_lossy()))
    }
}
