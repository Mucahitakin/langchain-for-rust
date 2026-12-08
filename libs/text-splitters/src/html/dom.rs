//! A document tree built the way BeautifulSoup's `html.parser` builder does.
//!
//! The Python splitters parse with `BeautifulSoup(html, "html.parser")`, whose
//! tree differs from an HTML5 parser's: no `<html>`, `<head>` or `<body>` is
//! invented, nothing is re-parented, an end tag closes the nearest open
//! element of that name (or is ignored), and whitespace-only strings collapse
//! to `"\n"` or `" "`. Tokenization comes from `html5ever`; the tree rules
//! below follow BeautifulSoup.

use std::cell::RefCell;

use html5ever::TokenizerResult;
use html5ever::tendril::StrTendril;
use html5ever::tokenizer::states::RawKind;
use html5ever::tokenizer::{
    BufferQueue, Tag, TagKind, Token, TokenSink, TokenSinkResult, Tokenizer, TokenizerOpts,
};

use crate::py_str;

/// Index of a node in a [`Dom`].
pub(crate) type NodeId = usize;

/// The root node.
pub(crate) const ROOT: NodeId = 0;

/// Elements that never have children in BeautifulSoup's HTML builders.
const VOID_ELEMENTS: &[&str] = &[
    "area", "base", "br", "col", "embed", "hr", "img", "input", "keygen", "link", "menuitem",
    "meta", "param", "source", "track", "wbr", "basefont", "bgsound", "command", "frame", "image",
    "isindex", "nextid", "spacer",
];

/// Elements whose strings get a special class (`Script`, `Stylesheet`, ...),
/// which `get_text` only includes when called on such an element.
const STRING_CONTAINERS: &[&str] = &["rt", "rp", "style", "script", "template"];

/// Elements inside which whitespace is kept as is.
const PRESERVE_WHITESPACE: &[&str] = &["pre", "textarea"];

#[derive(Debug, Clone)]
pub(crate) enum Kind {
    Document,
    Element {
        name: String,
        attrs: Vec<(String, String)>,
    },
    /// A string, with the name of the string-container element it was parsed in.
    Text {
        text: String,
        container: Option<String>,
    },
    Comment(String),
    Doctype(String),
}

#[derive(Debug, Clone)]
struct Node {
    kind: Kind,
    parent: Option<NodeId>,
    children: Vec<NodeId>,
}

/// An arena of nodes; node `0` is the document.
#[derive(Debug, Clone)]
pub(crate) struct Dom {
    nodes: Vec<Node>,
}

impl Dom {
    /// Parses HTML like `BeautifulSoup(html, "html.parser")`.
    pub(crate) fn parse(html: &str) -> Self {
        let builder = Builder {
            dom: Dom {
                nodes: vec![Node { kind: Kind::Document, parent: None, children: Vec::new() }],
            },
            stack: vec![ROOT],
            pending: String::new(),
        };
        let opts = TokenizerOpts { discard_bom: false, ..TokenizerOpts::default() };
        let tokenizer = Tokenizer::new(Sink(RefCell::new(builder)), opts);
        let input = BufferQueue::default();
        input.push_back(StrTendril::from_slice(html));
        while !matches!(tokenizer.feed(&input), TokenizerResult::Done) {}
        tokenizer.end();
        let mut builder = tokenizer.sink.0.into_inner();
        builder.flush();
        builder.dom
    }

    pub(crate) fn kind(&self, id: NodeId) -> &Kind {
        &self.nodes[id].kind
    }

    /// The tag name; the document is `[document]` as in BeautifulSoup.
    pub(crate) fn name(&self, id: NodeId) -> Option<&str> {
        match &self.nodes[id].kind {
            Kind::Document => Some("[document]"),
            Kind::Element { name, .. } => Some(name),
            _ => None,
        }
    }

    pub(crate) fn is_element(&self, id: NodeId) -> bool {
        matches!(self.nodes[id].kind, Kind::Element { .. })
    }

    /// The text of a string-like node (text, comment or doctype).
    pub(crate) fn string(&self, id: NodeId) -> Option<&str> {
        match &self.nodes[id].kind {
            Kind::Text { text, .. } | Kind::Comment(text) | Kind::Doctype(text) => Some(text),
            _ => None,
        }
    }

    pub(crate) fn attr(&self, id: NodeId, name: &str) -> Option<&str> {
        match &self.nodes[id].kind {
            Kind::Element { attrs, .. } => {
                attrs.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
            }
            _ => None,
        }
    }

    pub(crate) fn attrs(&self, id: NodeId) -> &[(String, String)] {
        match &self.nodes[id].kind {
            Kind::Element { attrs, .. } => attrs,
            _ => &[],
        }
    }

    pub(crate) fn children(&self, id: NodeId) -> &[NodeId] {
        &self.nodes[id].children
    }

    pub(crate) fn parent(&self, id: NodeId) -> Option<NodeId> {
        self.nodes[id].parent
    }

    /// Number of ancestors, counting the document.
    pub(crate) fn depth(&self, id: NodeId) -> usize {
        let mut depth = 0;
        let mut node = self.parent(id);
        while let Some(parent) = node {
            depth += 1;
            node = self.parent(parent);
        }
        depth
    }

    /// All descendants in document order, excluding `id` itself.
    pub(crate) fn descendants(&self, id: NodeId) -> Vec<NodeId> {
        let mut out = Vec::new();
        let mut stack: Vec<NodeId> = self.children(id).iter().rev().copied().collect();
        while let Some(node) = stack.pop() {
            out.push(node);
            stack.extend(self.children(node).iter().rev());
        }
        out
    }

    /// `find_all(string=True, recursive=False)`: the direct string children,
    /// comments included.
    pub(crate) fn direct_strings(&self, id: NodeId) -> Vec<&str> {
        self.children(id).iter().filter_map(|&c| self.string(c)).collect()
    }

    /// `find_all(name, recursive)`: descendant (or child) elements, optionally
    /// restricted to some names.
    pub(crate) fn find_all(
        &self,
        id: NodeId,
        names: Option<&[&str]>,
        recursive: bool,
    ) -> Vec<NodeId> {
        let candidates = if recursive { self.descendants(id) } else { self.children(id).to_vec() };
        candidates
            .into_iter()
            .filter(|&n| match (&self.nodes[n].kind, names) {
                (Kind::Element { name, .. }, Some(names)) => names.contains(&name.as_str()),
                (Kind::Element { .. }, None) => true,
                _ => false,
            })
            .collect()
    }

    /// The first descendant element with this name.
    pub(crate) fn find(&self, id: NodeId, name: &str) -> Option<NodeId> {
        self.find_all(id, Some(&[name]), true).into_iter().next()
    }

    /// `get_text()`, or `get_text(strip=True)` when `strip` is set: the
    /// element's strings of its own kind (comments and script or style content
    /// excluded unless called on such an element).
    pub(crate) fn text(&self, id: NodeId, strip: bool) -> String {
        let wanted = self.name(id).filter(|n| STRING_CONTAINERS.contains(n));
        let mut out = String::new();
        for node in self.descendants(id) {
            if let Kind::Text { text, container } = &self.nodes[node].kind
                && container.as_deref() == wanted
            {
                if strip {
                    out.push_str(py_str::strip(text));
                } else {
                    out.push_str(text);
                }
            }
        }
        out
    }

    /// Adds a detached node.
    pub(crate) fn create(&mut self, kind: Kind) -> NodeId {
        self.nodes.push(Node { kind, parent: None, children: Vec::new() });
        self.nodes.len() - 1
    }

    pub(crate) fn append(&mut self, parent: NodeId, child: NodeId) {
        self.nodes[child].parent = Some(parent);
        self.nodes[parent].children.push(child);
    }

    /// `replace_with`: puts `new` where `old` was and detaches `old`.
    pub(crate) fn replace_with(&mut self, old: NodeId, new: NodeId) {
        let Some(parent) = self.nodes[old].parent.take() else { return };
        if let Some(slot) = self.nodes[parent].children.iter_mut().find(|c| **c == old) {
            *slot = new;
            self.nodes[new].parent = Some(parent);
        }
    }

    /// `decompose`: detaches the node and its subtree from the tree.
    pub(crate) fn decompose(&mut self, id: NodeId) {
        if let Some(parent) = self.nodes[id].parent.take() {
            self.nodes[parent].children.retain(|&c| c != id);
        }
    }

    pub(crate) fn rename(&mut self, id: NodeId, new_name: &str) {
        if let Kind::Element { name, .. } = &mut self.nodes[id].kind {
            *name = new_name.to_owned();
        }
    }
}

struct Builder {
    dom: Dom,
    /// Open elements, the document first.
    stack: Vec<NodeId>,
    /// Character data not yet turned into a string node.
    pending: String,
}

impl Builder {
    fn current(&self) -> NodeId {
        self.stack.last().copied().unwrap_or(ROOT)
    }

    fn open_names(&self) -> impl Iterator<Item = &str> {
        self.stack.iter().filter_map(|&id| self.dom.name(id))
    }

    /// The tag whose strings get a special class, if any (innermost wins).
    fn container(&self) -> Option<String> {
        self.open_names().filter(|n| STRING_CONTAINERS.contains(n)).last().map(str::to_owned)
    }

    /// `endData`: turns pending characters into a string, collapsing
    /// whitespace-only strings outside `<pre>` and `<textarea>`.
    fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let text = std::mem::take(&mut self.pending);
        let text = self.collapse(text);
        let kind = Kind::Text { text, container: self.container() };
        self.add(kind);
    }

    fn collapse(&self, text: String) -> String {
        let ascii_space = |c: char| matches!(c, ' ' | '\n' | '\t' | '\u{0c}' | '\r');
        if text.chars().all(ascii_space)
            && !self.open_names().any(|n| PRESERVE_WHITESPACE.contains(&n))
        {
            return if text.contains('\n') { "\n".into() } else { " ".into() };
        }
        text
    }

    fn add(&mut self, kind: Kind) -> NodeId {
        let id = self.dom.create(kind);
        let parent = self.current();
        self.dom.append(parent, id);
        id
    }

    /// `_popToTag`: closes the most recent open element with this name.
    fn pop_to(&mut self, name: &str) {
        let Some(position) =
            self.stack.iter().rposition(|&id| id != ROOT && self.dom.name(id) == Some(name))
        else {
            return;
        };
        self.stack.truncate(position);
    }

    fn tag(&mut self, tag: Tag) -> TokenSinkResult<()> {
        self.flush();
        let name = tag.name.to_string();
        match tag.kind {
            TagKind::StartTag => {
                let attrs = tag
                    .attrs
                    .iter()
                    .map(|a| (a.name.local.to_string(), a.value.to_string()))
                    .collect();
                let id = self.add(Kind::Element { name: name.clone(), attrs });
                if VOID_ELEMENTS.contains(&name.as_str()) || tag.self_closing {
                    return TokenSinkResult::Continue;
                }
                self.stack.push(id);
                if matches!(name.as_str(), "script" | "style") {
                    return TokenSinkResult::RawData(RawKind::Rawtext);
                }
            }
            TagKind::EndTag => {
                if !VOID_ELEMENTS.contains(&name.as_str()) {
                    self.pop_to(&name);
                }
            }
        }
        TokenSinkResult::Continue
    }

    fn token(&mut self, token: Token) -> TokenSinkResult<()> {
        match token {
            Token::CharacterTokens(text) => self.pending.push_str(&text),
            Token::NullCharacterToken => self.pending.push('\0'),
            Token::TagToken(tag) => return self.tag(tag),
            Token::CommentToken(text) => {
                self.flush();
                let text = self.collapse(text.to_string());
                self.add(Kind::Comment(text));
            }
            Token::DoctypeToken(doctype) => {
                self.flush();
                let mut value = doctype.name.map(|n| n.to_string()).unwrap_or_default();
                match (doctype.public_id, doctype.system_id) {
                    (Some(public), system) => {
                        value.push_str(&format!(" PUBLIC \"{public}\""));
                        if let Some(system) = system {
                            value.push_str(&format!(" \"{system}\""));
                        }
                    }
                    (None, Some(system)) => value.push_str(&format!(" SYSTEM \"{system}\"")),
                    (None, None) => {}
                }
                self.add(Kind::Doctype(value));
            }
            Token::EOFToken => self.flush(),
            Token::ParseError(_) => {}
        }
        TokenSinkResult::Continue
    }
}

struct Sink(RefCell<Builder>);

impl TokenSink for Sink {
    type Handle = ();

    fn process_token(&self, token: Token, _line_number: u64) -> TokenSinkResult<()> {
        self.0.borrow_mut().token(token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_a_soup_like_tree() {
        let dom = Dom::parse("<p>a<p>b</p>\n  <br></br><!-- c --></div>x");
        let top = dom.children(ROOT);
        assert_eq!(top.len(), 1);
        // The second <p> nests inside the first, as with html.parser.
        let p = top[0];
        assert_eq!(dom.name(p), Some("p"));
        assert_eq!(dom.direct_strings(p), ["a", "\n", " c ", "x"]);
        assert_eq!(dom.text(ROOT, false), "ab\nx");
        assert_eq!(dom.find_all(ROOT, Some(&["br"]), true).len(), 1);
    }

    #[test]
    fn keeps_script_text_out_of_get_text() {
        let dom = Dom::parse("<div>a<script>if (a < b) {}</script><pre>  </pre></div>");
        assert_eq!(dom.text(ROOT, false), "a  ");
        let script = dom.find(ROOT, "script").unwrap_or(ROOT);
        assert_eq!(dom.text(script, false), "if (a < b) {}");
    }
}
