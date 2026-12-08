//! A port of Python's `HTMLSemanticPreservingSplitter`.

use std::collections::HashSet;
use std::sync::Arc;

use langchain_core::{Document, Error, Result};
use serde_json::{Map, Value};

use super::dom::{Dom, Kind, NodeId, ROOT};
use super::{HtmlElement, document};
use crate::base::{KeepSeparator, SplitterConfig, TextSplitter};
use crate::py_str;
use crate::recursive::RecursiveCharacterTextSplitter;

/// Turns an element into text, replacing the default extraction for its tag.
pub type CustomHandler = Arc<dyn Fn(&HtmlElement<'_>) -> String + Send + Sync>;

/// NLTK's English stopword list (`nltk.corpus.stopwords.words("english")`).
const ENGLISH_STOPWORDS: &[&str] = &[
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "ain",
    "all",
    "am",
    "an",
    "and",
    "any",
    "are",
    "aren",
    "aren't",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "by",
    "can",
    "couldn",
    "couldn't",
    "d",
    "did",
    "didn",
    "didn't",
    "do",
    "does",
    "doesn",
    "doesn't",
    "doing",
    "don",
    "don't",
    "down",
    "during",
    "each",
    "few",
    "for",
    "from",
    "further",
    "had",
    "hadn",
    "hadn't",
    "has",
    "hasn",
    "hasn't",
    "have",
    "haven",
    "haven't",
    "having",
    "he",
    "he'd",
    "he'll",
    "her",
    "here",
    "hers",
    "herself",
    "he's",
    "him",
    "himself",
    "his",
    "how",
    "i",
    "i'd",
    "if",
    "i'll",
    "i'm",
    "in",
    "into",
    "is",
    "isn",
    "isn't",
    "it",
    "it'd",
    "it'll",
    "it's",
    "its",
    "itself",
    "i've",
    "just",
    "ll",
    "m",
    "ma",
    "me",
    "mightn",
    "mightn't",
    "more",
    "most",
    "mustn",
    "mustn't",
    "my",
    "myself",
    "needn",
    "needn't",
    "no",
    "nor",
    "not",
    "now",
    "o",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "re",
    "s",
    "same",
    "shan",
    "shan't",
    "she",
    "she'd",
    "she'll",
    "she's",
    "should",
    "shouldn",
    "shouldn't",
    "should've",
    "so",
    "some",
    "such",
    "t",
    "than",
    "that",
    "that'll",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "they'd",
    "they'll",
    "they're",
    "they've",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "ve",
    "very",
    "was",
    "wasn",
    "wasn't",
    "we",
    "we'd",
    "we'll",
    "were",
    "we're",
    "weren",
    "weren't",
    "we've",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "won",
    "won't",
    "wouldn",
    "wouldn't",
    "y",
    "you",
    "you'd",
    "you'll",
    "your",
    "you're",
    "yours",
    "yourself",
    "yourselves",
    "you've",
];

/// Splits HTML at headers into chunks while keeping chosen elements whole.
///
/// Sections longer than `max_chunk_size` are split further with a
/// [`RecursiveCharacterTextSplitter`]; preserved elements (for example
/// tables) are swapped for placeholders during that split and reinserted
/// afterwards, so a chunk may exceed the size to keep them intact. Links,
/// images, videos and audio can be kept as Markdown.
#[derive(Clone)]
pub struct HtmlSemanticPreservingSplitter {
    headers_to_split_on: Vec<(String, String)>,
    max_chunk_size: usize,
    chunk_overlap: usize,
    separators: Vec<String>,
    keep_separator: KeepSeparator,
    elements_to_preserve: Vec<String>,
    preserve_links: bool,
    preserve_images: bool,
    preserve_videos: bool,
    preserve_audio: bool,
    custom_handlers: Vec<(String, CustomHandler)>,
    stopwords: Option<HashSet<String>>,
    normalize_text: bool,
    external_metadata: Map<String, Value>,
    allowlist_tags: Option<Vec<String>>,
    denylist_tags: Option<Vec<String>>,
    preserve_parent_metadata: bool,
}

impl std::fmt::Debug for HtmlSemanticPreservingSplitter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HtmlSemanticPreservingSplitter")
            .field("headers_to_split_on", &self.headers_to_split_on)
            .field("max_chunk_size", &self.max_chunk_size)
            .field("chunk_overlap", &self.chunk_overlap)
            .field("elements_to_preserve", &self.elements_to_preserve)
            .finish_non_exhaustive()
    }
}

impl HtmlSemanticPreservingSplitter {
    /// Creates a splitter for `(tag, metadata key)` pairs such as
    /// `("h1", "Header 1")`, with chunks of up to 1000 characters and no
    /// overlap.
    pub fn new<S: Into<String>, N: Into<String>>(
        headers_to_split_on: impl IntoIterator<Item = (S, N)>,
    ) -> Self {
        let mut headers: Vec<(String, String)> =
            headers_to_split_on.into_iter().map(|(s, n)| (s.into(), n.into())).collect();
        headers.sort();
        Self {
            headers_to_split_on: headers,
            max_chunk_size: 1000,
            chunk_overlap: 0,
            separators: Vec::new(),
            keep_separator: KeepSeparator::Start,
            elements_to_preserve: Vec::new(),
            preserve_links: false,
            preserve_images: false,
            preserve_videos: false,
            preserve_audio: false,
            custom_handlers: Vec::new(),
            stopwords: None,
            normalize_text: false,
            external_metadata: Map::new(),
            allowlist_tags: None,
            denylist_tags: None,
            preserve_parent_metadata: false,
        }
    }

    /// Sets the maximum chunk size and the overlap used when a section is split
    /// further. Fails if the overlap is not smaller than the size.
    pub fn with_chunk_size(mut self, max_chunk_size: usize, chunk_overlap: usize) -> Result<Self> {
        SplitterConfig::new(max_chunk_size, chunk_overlap)?;
        self.max_chunk_size = max_chunk_size;
        self.chunk_overlap = chunk_overlap;
        Ok(self)
    }

    /// Sets the separators for further splitting (empty means the defaults).
    #[must_use]
    pub fn with_separators<S: Into<String>>(
        mut self,
        separators: impl IntoIterator<Item = S>,
    ) -> Self {
        self.separators = separators.into_iter().map(Into::into).collect();
        self
    }

    /// Sets where separators are kept when splitting further (default: start).
    #[must_use]
    pub fn with_keep_separator(mut self, keep_separator: impl Into<KeepSeparator>) -> Self {
        self.keep_separator = keep_separator.into();
        self
    }

    /// Keeps these elements whole.
    #[must_use]
    pub fn with_elements_to_preserve<S: Into<String>>(
        mut self,
        tags: impl IntoIterator<Item = S>,
    ) -> Self {
        self.elements_to_preserve = tags.into_iter().map(Into::into).collect();
        self
    }

    /// Converts `<a>` to `[text](href)`.
    #[must_use]
    pub fn with_preserve_links(mut self, preserve: bool) -> Self {
        self.preserve_links = preserve;
        self
    }

    /// Converts `<img>` to `![image:src](src)`.
    #[must_use]
    pub fn with_preserve_images(mut self, preserve: bool) -> Self {
        self.preserve_images = preserve;
        self
    }

    /// Converts `<video>` to `![video:src](src)`.
    #[must_use]
    pub fn with_preserve_videos(mut self, preserve: bool) -> Self {
        self.preserve_videos = preserve;
        self
    }

    /// Converts `<audio>` to `![audio:src](src)`.
    #[must_use]
    pub fn with_preserve_audio(mut self, preserve: bool) -> Self {
        self.preserve_audio = preserve;
        self
    }

    /// Extracts the text of `tag` elements with `handler`.
    #[must_use]
    pub fn with_custom_handler(
        mut self,
        tag: impl Into<String>,
        handler: impl Fn(&HtmlElement<'_>) -> String + Send + Sync + 'static,
    ) -> Self {
        let tag = tag.into();
        self.custom_handlers.retain(|(t, _)| *t != tag);
        self.custom_handlers.push((tag, Arc::new(handler)));
        self
    }

    /// Removes stopwords of a language. Only NLTK's `"english"` list is
    /// bundled; use [`with_stopwords`](Self::with_stopwords) for others.
    pub fn with_stopword_removal(self, language: &str) -> Result<Self> {
        if language != "english" {
            return Err(Error::InvalidInput(format!(
                "no bundled stopword list for {language:?}; pass one with with_stopwords"
            )));
        }
        Ok(self.with_stopwords(ENGLISH_STOPWORDS.iter().copied()))
    }

    /// Removes these words from extracted text.
    #[must_use]
    pub fn with_stopwords<S: Into<String>>(mut self, words: impl IntoIterator<Item = S>) -> Self {
        self.stopwords = Some(words.into_iter().map(Into::into).collect());
        self
    }

    /// Lowercases text, drops punctuation and collapses whitespace.
    #[must_use]
    pub fn with_normalize_text(mut self, normalize: bool) -> Self {
        self.normalize_text = normalize;
        self
    }

    /// Adds metadata to every chunk.
    #[must_use]
    pub fn with_external_metadata<K: Into<String>, V: Into<String>>(
        mut self,
        metadata: impl IntoIterator<Item = (K, V)>,
    ) -> Self {
        self.external_metadata =
            metadata.into_iter().map(|(k, v)| (k.into(), Value::String(v.into()))).collect();
        self
    }

    /// Keeps only these tags (plus the header tags). An empty list keeps all.
    #[must_use]
    pub fn with_allowlist_tags<S: Into<String>>(
        mut self,
        tags: impl IntoIterator<Item = S>,
    ) -> Self {
        self.allowlist_tags = Some(tags.into_iter().map(Into::into).collect());
        self
    }

    /// Removes these tags (header tags excepted).
    #[must_use]
    pub fn with_denylist_tags<S: Into<String>>(
        mut self,
        tags: impl IntoIterator<Item = S>,
    ) -> Self {
        self.denylist_tags = Some(tags.into_iter().map(Into::into).collect());
        self
    }

    /// Copies each source document's metadata into its chunks in
    /// [`transform_documents`](Self::transform_documents).
    #[must_use]
    pub fn with_preserve_parent_metadata(mut self, preserve: bool) -> Self {
        self.preserve_parent_metadata = preserve;
        self
    }

    fn header_tags(&self) -> impl Iterator<Item = &str> {
        self.headers_to_split_on.iter().map(|(t, _)| t.as_str())
    }

    fn recursive_splitter(&self) -> Result<RecursiveCharacterTextSplitter> {
        let config = SplitterConfig::new(self.max_chunk_size, self.chunk_overlap)?
            .with_keep_separator(self.keep_separator);
        Ok(RecursiveCharacterTextSplitter::with_separators(config, self.separators.clone()))
    }

    /// Splits documents, optionally merging each one's metadata into its
    /// chunks.
    pub fn transform_documents(&self, documents: &[Document]) -> Result<Vec<Document>> {
        let mut out = Vec::new();
        for source in documents {
            for mut split in self.split_text(&source.page_content)? {
                if self.preserve_parent_metadata {
                    let mut metadata = source.metadata.clone();
                    metadata.extend(split.metadata);
                    split.metadata = metadata;
                }
                out.push(split);
            }
        }
        Ok(out)
    }

    /// Splits HTML into documents.
    pub fn split_text(&self, text: &str) -> Result<Vec<Document>> {
        let mut dom = Dom::parse(text);
        self.process_media(&mut dom);
        if self.preserve_links {
            process_links(&mut dom);
        }
        let allowlist = self.allowlist_tags.as_ref().filter(|tags| !tags.is_empty());
        if allowlist.is_some() || self.denylist_tags.is_some() {
            self.filter_tags(&mut dom, allowlist);
        }
        self.process_html(&dom)
    }

    fn process_media(&self, dom: &mut Dom) {
        for (enabled, tag, label) in [
            (self.preserve_images, "img", "image"),
            (self.preserve_videos, "video", "video"),
            (self.preserve_audio, "audio", "audio"),
        ] {
            if !enabled {
                continue;
            }
            for node in dom.find_all(ROOT, Some(&[tag]), true) {
                let src = dom.attr(node, "src").unwrap_or_default().to_owned();
                let wrapper =
                    dom.create(Kind::Element { name: "media-wrapper".into(), attrs: Vec::new() });
                let string = dom.create(Kind::Text {
                    text: format!("![{label}:{src}]({src})"),
                    container: None,
                });
                dom.append(wrapper, string);
                dom.replace_with(node, wrapper);
            }
        }
    }

    fn filter_tags(&self, dom: &mut Dom, allowlist: Option<&Vec<String>>) {
        if let Some(allowlist) = allowlist {
            let allowed: Vec<&str> =
                allowlist.iter().map(String::as_str).chain(self.header_tags()).collect();
            for node in dom.find_all(ROOT, None, true) {
                if !dom.name(node).is_some_and(|n| allowed.contains(&n)) {
                    dom.decompose(node);
                }
            }
        }
        if let Some(denylist) = &self.denylist_tags {
            let headers: Vec<&str> = self.header_tags().collect();
            let denied: Vec<&str> =
                denylist.iter().map(String::as_str).filter(|t| !headers.contains(t)).collect();
            for node in dom.find_all(ROOT, Some(&denied), true) {
                dom.decompose(node);
            }
        }
    }

    fn normalize_and_clean(&self, text: &str) -> String {
        let mut text = text.to_owned();
        if self.normalize_text {
            let lowered: String = text
                .to_lowercase()
                .chars()
                .filter(|&c| py_str::is_word(c) || py_str::is_space(c))
                .collect();
            text = py_str::strip(&py_str::collapse_space(&lowered)).to_owned();
        }
        if let Some(stopwords) = &self.stopwords {
            text = py_str::split_whitespace(&text)
                .filter(|word| !stopwords.contains(*word))
                .collect::<Vec<_>>()
                .join(" ");
        }
        text
    }

    /// `_get_element_text`: an element's strings, each stripped and joined
    /// with single spaces, with custom handlers applied.
    fn element_text(&self, dom: &Dom, node: NodeId) -> String {
        if dom.is_element(node) {
            let name = dom.name(node).unwrap_or_default();
            if let Some((_, handler)) = self.custom_handlers.iter().find(|(t, _)| t == name) {
                return handler(&HtmlElement { dom, id: node });
            }
            let mut text = String::new();
            for &child in dom.children(node) {
                let child_text = self.element_text(dom, child);
                let child_text = py_str::strip(&child_text);
                if !text.is_empty() && !child_text.is_empty() {
                    text.push(' ');
                }
                text.push_str(child_text);
            }
            return self.normalize_and_clean(&text);
        }
        dom.string(node).map(|s| self.normalize_and_clean(s)).unwrap_or_default()
    }

    fn process_html(&self, dom: &Dom) -> Result<Vec<Document>> {
        let mut state = State::default();
        let top = dom.find_all(ROOT, None, false);
        self.process_elements(dom, &top, &mut state)?;
        if !state.content.is_empty() {
            let content = state.content.join(" ");
            let docs = self.create_documents(&state.headers, &content, &state.preserved)?;
            state.documents.extend(docs);
        }
        Ok(state.documents)
    }

    fn process_elements(&self, dom: &Dom, elements: &[NodeId], state: &mut State) -> Result<()> {
        for &elem in elements {
            let name = dom.name(elem).unwrap_or_default();
            if let Some(key) = self.header_key(name) {
                if !state.content.is_empty() {
                    let content = state.content.join(" ");
                    let docs = self.create_documents(&state.headers, &content, &state.preserved)?;
                    state.documents.extend(docs);
                    state.content.clear();
                    state.preserved.clear();
                }
                let header = dom.text(elem, true);
                state.headers = vec![(key.to_owned(), header)];
            } else if self.elements_to_preserve.iter().any(|t| t == name) {
                let placeholder = format!("PRESERVED_{}", state.placeholder_count);
                state.preserved.push((placeholder.clone(), self.element_text(dom, elem)));
                state.content.push(placeholder);
                state.placeholder_count += 1;
            } else {
                let children = dom.find_all(elem, None, false);
                if children.is_empty() {
                    let content = self.element_text(dom, elem);
                    if !content.is_empty() {
                        state.content.push(content);
                    }
                } else {
                    self.process_elements(dom, &children, state)?;
                    let content = dom.direct_strings(elem).join(" ");
                    if !content.is_empty() {
                        state.content.push(self.normalize_and_clean(&content));
                    }
                }
            }
        }
        Ok(())
    }

    /// `dict(headers_to_split_on)[tag]`: the last pair for a tag wins.
    fn header_key(&self, tag: &str) -> Option<&str> {
        self.headers_to_split_on.iter().rev().find(|(t, _)| t == tag).map(|(_, n)| n.as_str())
    }

    fn create_documents(
        &self,
        headers: &[(String, String)],
        content: &str,
        preserved: &[(String, String)],
    ) -> Result<Vec<Document>> {
        let content = py_str::strip(&py_str::collapse_space(content)).to_owned();
        let mut metadata: Map<String, Value> =
            headers.iter().map(|(k, v)| (k.clone(), Value::String(v.clone()))).collect();
        metadata.extend(self.external_metadata.clone());

        if content.chars().count() <= self.max_chunk_size {
            return Ok(vec![document(reinsert(&content, preserved), metadata)]);
        }
        let mut out = Vec::new();
        for split in self.recursive_splitter()?.split_text(&content)? {
            let split = reinsert(&split, preserved);
            let split = py_str::strip(&split);
            if !split.is_empty() {
                out.push(document(split.to_owned(), metadata.clone()));
            }
        }
        Ok(out)
    }
}

/// Puts preserved elements back in place of their placeholders, last first so
/// `PRESERVED_1` does not clobber `PRESERVED_10`.
fn reinsert(content: &str, preserved: &[(String, String)]) -> String {
    let mut content = content.to_owned();
    for (placeholder, text) in preserved.iter().rev() {
        content = content.replace(placeholder.as_str(), py_str::strip(text));
    }
    content
}

/// Replaces each `<a>` with a plain `[text](href)` string.
fn process_links(dom: &mut Dom) {
    for node in dom.find_all(ROOT, Some(&["a"]), true) {
        let href = dom.attr(node, "href").unwrap_or_default().to_owned();
        let text = dom.text(node, true);
        let string = dom.create(Kind::Text { text: format!("[{text}]({href})"), container: None });
        dom.replace_with(node, string);
    }
}

#[derive(Default)]
struct State {
    documents: Vec<Document>,
    headers: Vec<(String, String)>,
    content: Vec<String>,
    preserved: Vec<(String, String)>,
    placeholder_count: usize,
}
