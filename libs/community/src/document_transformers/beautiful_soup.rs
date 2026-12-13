//! `BeautifulSoupTransformer`: the text of chosen tags of HTML documents.

use langchain_core::Document;
use langchain_soup::{ROOT, Soup, StringKind};

/// The arguments of `BeautifulSoupTransformer.transform_documents`, with
/// Python's defaults.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BeautifulSoupOptions {
    /// `unwanted_tags`: tags removed with everything in them
    /// (`script`, `style`).
    pub unwanted_tags: Vec<String>,
    /// `tags_to_extract`: tags whose text is kept (`p`, `li`, `div`, `a`).
    pub tags_to_extract: Vec<String>,
    /// `remove_lines`: join the non-empty, stripped lines with spaces
    /// (`true`).
    pub remove_lines: bool,
    /// `unwanted_classnames`: elements with one of these classes are
    /// removed first (none).
    pub unwanted_classnames: Vec<String>,
    /// `remove_comments`: leave out comments (`false`).
    pub remove_comments: bool,
}

impl Default for BeautifulSoupOptions {
    fn default() -> Self {
        let strings = |items: &[&str]| items.iter().map(|s| (*s).to_owned()).collect();
        Self {
            unwanted_tags: strings(&["script", "style"]),
            tags_to_extract: strings(&["p", "li", "div", "a"]),
            remove_lines: true,
            unwanted_classnames: Vec::new(),
            remove_comments: false,
        }
    }
}

/// Cleans HTML documents with Beautiful Soup's `html.parser` tree, as
/// Python's `BeautifulSoupTransformer` does: elements with unwanted classes
/// and unwanted tags are removed (each step writes the HTML back out, as
/// `str(soup)` does), then the strings of the wanted tags are joined with
/// spaces, a link's text followed by its `href` in parentheses, and the
/// lines are tidied.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BeautifulSoupTransformer;

impl BeautifulSoupTransformer {
    /// A transformer.
    pub fn new() -> Self {
        Self
    }

    /// `transform_documents(documents)` with the default options.
    pub fn transform_documents(&self, documents: Vec<Document>) -> Vec<Document> {
        self.transform_documents_with(documents, &BeautifulSoupOptions::default())
    }

    /// `transform_documents(documents, ...)`.
    pub fn transform_documents_with(
        &self,
        mut documents: Vec<Document>,
        options: &BeautifulSoupOptions,
    ) -> Vec<Document> {
        for document in &mut documents {
            let mut cleaned = Self::remove_unwanted_classnames(
                &document.page_content,
                &as_strs(&options.unwanted_classnames),
            );
            cleaned = Self::remove_unwanted_tags(&cleaned, &as_strs(&options.unwanted_tags));
            cleaned = Self::extract_tags(
                &cleaned,
                &as_strs(&options.tags_to_extract),
                options.remove_comments,
            );
            if options.remove_lines {
                cleaned = Self::remove_unnecessary_lines(&cleaned);
            }
            document.page_content = cleaned;
        }
        documents
    }

    /// `remove_unwanted_classnames`.
    pub fn remove_unwanted_classnames(html_content: &str, unwanted_classnames: &[&str]) -> String {
        let mut soup = Soup::parse(html_content);
        for classname in unwanted_classnames {
            for element in soup.find_all_with(ROOT, None, "class", classname) {
                soup.decompose(element);
            }
        }
        soup.decode(ROOT)
    }

    /// `remove_unwanted_tags`.
    pub fn remove_unwanted_tags(html_content: &str, unwanted_tags: &[&str]) -> String {
        let mut soup = Soup::parse(html_content);
        for tag in unwanted_tags {
            for element in soup.find_all(ROOT, Some(tag)) {
                soup.decompose(element);
            }
        }
        soup.decode(ROOT)
    }

    /// `extract_tags`: the strings of the elements named in `tags`, joined
    /// with spaces; an element inside one already taken is not read again.
    pub fn extract_tags(html_content: &str, tags: &[&str], remove_comments: bool) -> String {
        let mut soup = Soup::parse(html_content);
        let mut text_parts: Vec<String> = Vec::new();
        for element in soup.find_all(ROOT, None) {
            // A tag removed with an earlier one has the name `""`.
            let name = soup.name(element).unwrap_or_default();
            if tags.contains(&name) {
                text_parts.extend(get_navigable_strings(&soup, element, remove_comments));
                soup.decompose(element);
            }
        }
        text_parts.join(" ")
    }

    /// `remove_unnecessary_lines`: the stripped, non-empty lines joined
    /// with spaces.
    pub fn remove_unnecessary_lines(content: &str) -> String {
        content
            .split('\n')
            .map(langchain_soup::pystr::strip)
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

fn as_strs(items: &[String]) -> Vec<&str> {
    items.iter().map(String::as_str).collect()
}

/// `get_navigable_strings(element, remove_comments)`: every string below
/// the element, stripped, comments included unless `remove_comments`; the
/// strings directly inside an `<a href>` end with ` (href)`.
pub fn get_navigable_strings(soup: &Soup, element: usize, remove_comments: bool) -> Vec<String> {
    let mut out = Vec::new();
    // (parent, children not yet read), depth first as Python recurses.
    let mut stack = vec![(element, soup.children(element))];
    while let Some((parent, children)) = stack.last_mut() {
        let parent = *parent;
        let Some((&child, rest)) = children.split_first() else {
            stack.pop();
            continue;
        };
        *children = rest;
        match soup.string(child) {
            Some((_, StringKind::Comment)) if remove_comments => {}
            Some((text, _)) => {
                let text = langchain_soup::pystr::strip(text);
                let href = (soup.name(parent) == Some("a"))
                    .then(|| soup.get(parent, "href").map(langchain_soup::AttrValue::as_text))
                    .flatten()
                    .filter(|href| !href.is_empty());
                out.push(match href {
                    Some(href) => format!("{text} ({href})"),
                    None => text.to_owned(),
                });
            }
            None => stack.push((child, soup.children(child))),
        }
    }
    out
}
