//! `unstructured.partition.xml`: the texts of an XML document, one for each
//! element with text of its own.

use std::rc::Rc;

use langchain_core::Result;

use super::super::unstructured_elements::is_py_space;
use super::dom::{Child, Document, parse};

/// `_MAX_PENDING_PIECES`
const MAX_PENDING_PIECES: usize = 1000;
/// `_MAX_PENDING_CHARS`
const MAX_PENDING_CHARS: usize = 1 << 20;

/// A piece of a run: text of the element, or an inline child.
#[derive(Debug, Clone)]
enum Piece {
    Text(String),
    Inline {
        pieces: Rc<Vec<Piece>>,
        nonblank: bool,
        /// The text the child stands for on its own: its pieces, or those of
        /// the only child of a wrapper.
        inner: Rc<Vec<Piece>>,
    },
}

/// `_Run`: the text of an element since its last structural child.
#[derive(Debug, Default)]
struct Run {
    pieces: Vec<Piece>,
    has_text: bool,
    /// The inline children with text that is more than white space.
    items: usize,
    /// The pieces and characters held, with those of inline children.
    weight: usize,
    size: usize,
}

impl Run {
    fn add_text(&mut self, text: String) {
        if !text.is_empty() {
            self.weight += 1;
            self.size += text.chars().count();
            self.has_text = self.has_text || !text.chars().all(is_py_space);
            self.pieces.push(Piece::Text(text));
        }
    }

    fn add_inline(&mut self, child: Run) {
        let nonblank = child.has_text || child.items > 0;
        self.weight += child.weight + 1;
        self.size += child.size;
        self.items += usize::from(nonblank);
        let wrapped = (!child.has_text && child.items == 1).then(|| {
            child.pieces.iter().find_map(|piece| match piece {
                Piece::Inline { nonblank: true, inner, .. } => Some(Rc::clone(inner)),
                _ => None,
            })
        });
        let pieces = Rc::new(child.pieces);
        let inner = wrapped.flatten().unwrap_or_else(|| Rc::clone(&pieces));
        self.pieces.push(Piece::Inline { pieces, nonblank, inner });
    }

    fn over_budget(&self) -> bool {
        !self.has_text && (self.weight >= MAX_PENDING_PIECES || self.size >= MAX_PENDING_CHARS)
    }

    /// One text when the run has text of its own, else one per inline child.
    fn blocks(&self, out: &mut Vec<String>) {
        if self.has_text {
            out.push(flatten(&self.pieces));
            return;
        }
        for piece in &self.pieces {
            if let Piece::Inline { nonblank: true, inner, .. } = piece {
                out.push(flatten(inner));
            }
        }
    }
}

fn flatten(pieces: &[Piece]) -> String {
    let mut out = String::new();
    let mut stack = vec![pieces.iter()];
    while let Some(iterator) = stack.last_mut() {
        match iterator.next() {
            Some(Piece::Text(text)) => out.push_str(text),
            Some(Piece::Inline { pieces, .. }) => stack.push(pieces.iter()),
            None => {
                stack.pop();
            }
        }
    }
    out
}

/// `_Frame`: an element that has started and not ended yet.
#[derive(Debug)]
struct Frame {
    element: usize,
    /// The next child to go through.
    next: usize,
    run: Run,
    /// Where the text to read next starts: the text of the element, or the
    /// tail of its last child.
    unread: Option<usize>,
    has_children: bool,
    structural: bool,
}

impl Frame {
    fn new(element: usize) -> Self {
        Self {
            element,
            next: 0,
            run: Run::default(),
            unread: Some(0),
            has_children: false,
            structural: false,
        }
    }

    /// `catch_up`
    fn catch_up(&mut self, document: &Document) {
        if let Some(at) = self.unread.take() {
            self.run.add_text(document.text_from(self.element, at));
        }
    }
}

/// The frames below `clean` have nothing pending.
struct Frames<'a> {
    document: &'a Document,
    stack: Vec<Frame>,
    clean: usize,
    out: Vec<String>,
}

impl Frames<'_> {
    /// Gives out what the open elements hold, outermost first.
    fn flush(&mut self) {
        for frame in self.stack.iter_mut().skip(self.clean) {
            frame.catch_up(self.document);
            std::mem::take(&mut frame.run).blocks(&mut self.out);
            frame.structural = true;
        }
        self.clean = self.stack.len();
    }

    /// The parent before its next child: whether it holds too much.
    fn before_child(&mut self) {
        if let Some(parent) = self.stack.last_mut() {
            parent.catch_up(self.document);
            if parent.run.over_budget() {
                self.flush();
            }
        }
    }

    /// The tail of the child before `next` is to be read.
    fn after_child(&mut self) {
        if let Some(parent) = self.stack.last_mut() {
            parent.unread = Some(parent.next);
            self.clean = self.clean.min(self.stack.len() - 1);
        }
    }

    fn end(&mut self, mut frame: Frame) {
        self.clean = self.clean.min(self.stack.len().saturating_sub(1));
        frame.catch_up(self.document);
        if !frame.structural && frame.has_children && !frame.run.has_text && frame.run.items > 1 {
            self.flush();
            frame.structural = true;
        }
        match self.stack.last_mut() {
            Some(parent) if !frame.structural => {
                parent.run.add_inline(frame.run);
                if parent.run.over_budget() {
                    self.flush();
                }
            }
            _ => frame.run.blocks(&mut self.out),
        }
        self.after_child();
    }
}

/// `_partition_events`
fn texts(document: &Document) -> Vec<String> {
    let mut frames = Frames { document, stack: vec![Frame::new(0)], clean: 0, out: Vec::new() };
    while let Some(frame) = frames.stack.last_mut() {
        let Some(child) = document.0[frame.element].children.get(frame.next) else {
            if let Some(frame) = frames.stack.pop() {
                frames.end(frame);
            }
            continue;
        };
        frame.next += 1;
        match child {
            Child::Element(id) => {
                frame.has_children = true;
                frames.before_child();
                frames.stack.push(Frame::new(*id));
            }
            Child::Other => {
                frames.before_child();
                frames.after_child();
            }
            // -- the text after an entity is the tail of a node no event is for --
            Child::Text(_) | Child::Entity => {}
        }
    }
    frames.out
}

/// The texts `get_leaf_elements` gives, without empty ones.
pub(super) fn leaf_texts(data: &[u8]) -> Result<Vec<String>> {
    let mut texts = texts(&parse(data)?);
    texts.retain(|text| !text.is_empty());
    Ok(texts)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::leaf_texts;

    #[test]
    fn partitions_events() {
        for (xml, texts) in [
            ("<p>The <b>quick</b> brown fox.</p>", &["The quick brown fox."][..]),
            ("<r> <a>1</a> <b>2</b> </r>", &["1", "2"]),
            (
                "<body>Inventory:<record><a>1</a><b>2</b></record>tail <i>x</i></body>",
                &["Inventory:", "1", "2", "tail x"],
            ),
            ("<p> <q> <c>only</c> </q> </p>", &["only"]),
            ("<p>a<!-- c -->b<?i?>c</p>", &["abc"]),
            ("<r> <a> </a></r>", &[]),
            ("<!DOCTYPE r SYSTEM 'x'><r>1&n;2<b/>3&n;4</r>", &["13"]),
        ] {
            assert_eq!(leaf_texts(xml.as_bytes()).unwrap(), texts, "{xml}");
        }
        let items = format!("<r>{}x</r>", "<i>1</i>".repeat(600));
        assert_eq!(leaf_texts(items.as_bytes()).unwrap().len(), 501);
        let items = format!("<r>{}x</r>", "<i>1</i>".repeat(400));
        assert_eq!(leaf_texts(items.as_bytes()).unwrap().len(), 1);
    }
}
