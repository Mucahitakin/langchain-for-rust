//! Drawing a graph as a Mermaid flowchart.

use std::collections::BTreeSet;
use std::fmt::Write;

use super::{END, Edge, Graph, START, State};

impl<S: State> Graph<S> {
    /// Describes the graph as a Mermaid flowchart. Solid arrows are fixed
    /// edges, dashed arrows are possible routes and error handlers, and joins
    /// are drawn from each node they wait for. Routes chosen only by a
    /// [`Command`](crate::Command) are not known in advance and are not drawn.
    pub fn draw_mermaid(&self) -> String {
        let graph = &self.0;
        let mut edges = BTreeSet::new();
        for (from, list) in &graph.edges {
            for edge in list {
                match edge {
                    Edge::Direct(to) => {
                        edges.insert((from.clone(), to.clone(), false));
                    }
                    Edge::Conditional { targets, .. } => {
                        for to in targets {
                            edges.insert((from.clone(), to.clone(), true));
                        }
                    }
                }
            }
        }
        for join in &graph.joins {
            for from in &join.from {
                edges.insert((from.clone(), join.to.clone(), false));
            }
        }
        for (node, handler) in &graph.handlers {
            edges.insert((node.clone(), handler.clone(), true));
        }

        let mut out = String::from("graph TD;\n");
        let _ = writeln!(out, "\t{}([<p>{START}</p>]):::first", id(START));
        let nodes: BTreeSet<&String> = graph.nodes.keys().collect();
        for node in nodes {
            let _ = writeln!(out, "\t{}(\"{}\")", id(node), label(node));
        }
        if edges.iter().any(|(_, to, _)| to == END) {
            let _ = writeln!(out, "\t{}([<p>{END}</p>]):::last", id(END));
        }
        for (from, to, dashed) in &edges {
            let arrow = if *dashed { "-.->" } else { "-->" };
            let _ = writeln!(out, "\t{} {arrow} {};", id(from), id(to));
        }
        out.push_str("\tclassDef default fill:#f2f0ff,line-height:1.2\n");
        out.push_str("\tclassDef first fill-opacity:0\n");
        out.push_str("\tclassDef last fill:#bfb6fc\n");
        out
    }
}

/// Mermaid identifiers allow few characters, so anything else is encoded.
/// The encoding is one-to-one, so different names never share a box.
fn id(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c);
        } else if c == '_' {
            out.push_str("__");
        } else {
            let _ = write!(out, "_{:x}_", u32::from(c));
        }
    }
    // Words like `end` have a meaning of their own in Mermaid.
    format!("n_{out}")
}

/// Text shown in a box; quotes and markup cannot break out of the label.
fn label(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        match c {
            '"' => out.push_str("#quot;"),
            '<' => out.push_str("#lt;"),
            '>' => out.push_str("#gt;"),
            '#' => out.push_str("#35;"),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out
}
