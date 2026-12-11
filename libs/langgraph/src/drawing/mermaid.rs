//! Mermaid syntax, LangChain's `langchain_core.runnables.graph_mermaid`.

use std::collections::HashSet;

use langchain_core::{Error, Result};
use serde_json::{Map, Value};

use super::graph::{Edge, Node};
use super::yaml;

/// The curve of Mermaid edges, Python's `CurveStyle`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[allow(missing_docs)]
pub enum CurveStyle {
    Basis,
    BumpX,
    BumpY,
    Cardinal,
    CatmullRom,
    #[default]
    Linear,
    MonotoneX,
    MonotoneY,
    Natural,
    Step,
    StepAfter,
    StepBefore,
}

impl CurveStyle {
    /// Python's `CurveStyle.value`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Basis => "basis",
            Self::BumpX => "bumpX",
            Self::BumpY => "bumpY",
            Self::Cardinal => "cardinal",
            Self::CatmullRom => "catmullRom",
            Self::Linear => "linear",
            Self::MonotoneX => "monotoneX",
            Self::MonotoneY => "monotoneY",
            Self::Natural => "natural",
            Self::Step => "step",
            Self::StepAfter => "stepAfter",
            Self::StepBefore => "stepBefore",
        }
    }
}

/// Styles of the node classes, Python's `NodeStyles`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeStyles {
    /// Style of ordinary nodes.
    pub default: String,
    /// Style of the first node.
    pub first: String,
    /// Style of the last node.
    pub last: String,
}

impl Default for NodeStyles {
    fn default() -> Self {
        Self {
            default: "fill:#f2f0ff,line-height:1.2".into(),
            first: "fill-opacity:0".into(),
            last: "fill:#bfb6fc".into(),
        }
    }
}

/// Arguments of [`DrawableGraph::draw_mermaid_with`](super::DrawableGraph::draw_mermaid_with),
/// with Python's defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct MermaidOptions {
    /// Whether to add the frontmatter, the nodes and the class styles.
    pub with_styles: bool,
    /// The curve of the edges.
    pub curve_style: CurveStyle,
    /// The node styles; `None` for [`NodeStyles::default`].
    pub node_colors: Option<NodeStyles>,
    /// Edge labels are broken after this many words.
    pub wrap_label_n_words: usize,
    /// Mermaid frontmatter config, written as YAML before the graph, for
    /// example `{"config": {"theme": "neutral"}}`.
    pub frontmatter_config: Option<Value>,
}

impl Default for MermaidOptions {
    fn default() -> Self {
        Self {
            with_styles: true,
            curve_style: CurveStyle::Linear,
            node_colors: None,
            wrap_label_n_words: 9,
            frontmatter_config: None,
        }
    }
}

/// Python's `MARKDOWN_SPECIAL_CHARS`.
const MARKDOWN_SPECIAL_CHARS: [char; 3] = ['*', '_', '`'];

/// Python's `_MERMAID_LABEL_ESCAPES`, in order.
const LABEL_ESCAPES: [(char, &str); 10] = [
    ('[', "#91;"),
    (']', "#93;"),
    ('(', "#40;"),
    (')', "#41;"),
    ('{', "#123;"),
    ('}', "#125;"),
    ('"', "#quot;"),
    ('<', "#60;"),
    ('>', "#62;"),
    ('|', "#124;"),
];

/// Python's `_escape_mermaid_label`.
fn escape_label(text: &str) -> String {
    let mut text = text.replace('#', "#35;");
    for (character, entity) in LABEL_ESCAPES {
        text = text.replace(character, entity);
    }
    text
}

/// Python's `str()` of a JSON scalar.
fn python_str(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Bool(true) => Some("True".into()),
        Value::Bool(false) => Some("False".into()),
        Value::Number(number) => Some(match number.as_f64() {
            Some(float) if number.is_f64() => python_float_repr(float),
            _ => number.to_string(),
        }),
        _ => None,
    }
}

/// Python's `repr()` of a float.
pub(crate) fn python_float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf".into() } else { "-inf".into() };
    }
    // Shortest digits that read back the same, as Python's repr.
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let sign = if negative { "-" } else { "" };
    if (-4..16).contains(&exponent) {
        // Fixed notation with at least one decimal.
        let point = exponent + 1;
        let (int_part, frac_part) = if point <= 0 {
            ("0".to_owned(), format!("{}{digits}", "0".repeat(point.unsigned_abs() as usize)))
        } else if point as usize >= digits.len() {
            (format!("{digits}{}", "0".repeat(point as usize - digits.len())), String::new())
        } else {
            (digits[..point as usize].to_owned(), digits[point as usize..].to_owned())
        };
        let frac_part = if frac_part.is_empty() { "0".to_owned() } else { frac_part };
        format!("{sign}{int_part}.{frac_part}")
    } else {
        let mantissa = match digits.split_at(1) {
            (first, "") => first.to_owned(),
            (first, rest) => format!("{first}.{rest}"),
        };
        let exp_sign = if exponent < 0 { "-" } else { "+" };
        format!("{sign}{mantissa}e{exp_sign}{:02}", exponent.unsigned_abs())
    }
}

/// Python's `_format_metadata_value`: scalars, and lists of scalars joined
/// with `, `; anything else is not shown.
fn format_metadata_value(value: &Value) -> Option<String> {
    match value {
        Value::Array(items) => {
            let items: Option<Vec<String>> = items.iter().map(python_str).collect();
            items.map(|items| items.join(", "))
        }
        other => python_str(other),
    }
}

/// Python's `_format_metadata_lines`.
fn format_metadata_lines(metadata: &Map<String, Value>) -> Vec<String> {
    metadata
        .iter()
        .filter_map(|(key, value)| {
            format_metadata_value(value)
                .map(|formatted| escape_label(&format!("{key} = {formatted}")))
        })
        .collect()
}

/// Python's `_to_safe_id`: letters, digits, `_` and `-` stay; any other
/// character becomes a backslash and its code point in lowercase hex.
pub fn to_safe_id(label: &str) -> String {
    let mut out = String::with_capacity(label.len());
    for character in label.chars() {
        if character.is_ascii_alphanumeric() || character == '_' || character == '-' {
            out.push(character);
        } else {
            out.push('\\');
            out.push_str(&format!("{:x}", u32::from(character)));
        }
    }
    out
}

/// Python's `str.split()` with no argument: words between runs of
/// whitespace.
fn python_split(text: &str) -> Vec<&str> {
    text.split(char::is_whitespace).filter(|word| !word.is_empty()).collect()
}

/// Python's `draw_mermaid`.
pub(crate) fn draw_mermaid(
    nodes: &[Node],
    edges: &[Edge],
    first_node: Option<&str>,
    last_node: Option<&str>,
    options: &MermaidOptions,
) -> Result<String> {
    let mut graph = String::new();
    if options.with_styles {
        let original = match &options.frontmatter_config {
            Some(Value::Object(config)) => config.clone(),
            _ => Map::new(),
        };
        let original_config = match original.get("config") {
            Some(Value::Object(config)) => config.clone(),
            _ => Map::new(),
        };
        let mut flowchart = match original_config.get("flowchart") {
            Some(Value::Object(flowchart)) => flowchart.clone(),
            _ => Map::new(),
        };
        flowchart.insert("curve".into(), options.curve_style.as_str().into());
        let mut config = original_config;
        config.insert("flowchart".into(), Value::Object(flowchart));
        let mut frontmatter = original;
        frontmatter.insert("config".into(), Value::Object(config));
        graph.push_str("---\n");
        graph.push_str(&yaml::dump(&Value::Object(frontmatter)));
        graph.push_str("---\ngraph TD;\n");
    } else {
        graph.push_str("graph TD;\n");
    }

    // Nodes by the subgraph they belong to.
    let mut subgraph_nodes: Vec<(String, Vec<&Node>)> = Vec::new();
    let mut regular_nodes: Vec<&Node> = Vec::new();
    for node in nodes {
        match node.id.rsplit_once(':') {
            Some((prefix, _)) => match subgraph_nodes.iter_mut().find(|(p, _)| p == prefix) {
                Some((_, members)) => members.push(node),
                None => subgraph_nodes.push((prefix.to_owned(), vec![node])),
            },
            None => regular_nodes.push(node),
        }
    }

    let render_node = |node: &Node| -> String {
        let node_name = node.name.rsplit(':').next().unwrap_or(&node.name);
        let mut label = if node_name.starts_with(MARKDOWN_SPECIAL_CHARS)
            && node_name.ends_with(MARKDOWN_SPECIAL_CHARS)
        {
            format!("<p>{node_name}</p>")
        } else {
            node_name.to_owned()
        };
        let metadata_lines = node.metadata.as_ref().map(format_metadata_lines).unwrap_or_default();
        if !metadata_lines.is_empty() {
            label = format!("{label}<hr/><small><em>{}</em></small>", metadata_lines.join("\n"));
        }
        let id = to_safe_id(&node.id);
        let line = if Some(node.id.as_str()) == last_node {
            format!("{id}([{label}]):::last")
        } else if Some(node.id.as_str()) == first_node {
            format!("{id}([{label}]):::first")
        } else {
            format!("{id}({label})")
        };
        format!("\t{line}\n")
    };

    if options.with_styles {
        for node in &regular_nodes {
            graph.push_str(&render_node(node));
        }
    }

    // Edges by the common prefix of their ends.
    let mut edge_groups: Vec<(String, Vec<&Edge>)> = Vec::new();
    for edge in edges {
        let common: Vec<&str> = edge
            .source
            .split(':')
            .zip(edge.target.split(':'))
            .filter(|(source, target)| source == target)
            .map(|(source, _)| source)
            .collect();
        let prefix = common.join(":");
        match edge_groups.iter_mut().find(|(p, _)| *p == prefix) {
            Some((_, members)) => members.push(edge),
            None => edge_groups.push((prefix, vec![edge])),
        }
    }

    let mut drawer = Drawer {
        graph,
        seen_subgraphs: HashSet::new(),
        edge_groups: &edge_groups,
        subgraph_nodes: &subgraph_nodes,
        options,
        render_node: &render_node,
    };
    let top: Vec<&Edge> =
        edge_groups.iter().find(|(p, _)| p.is_empty()).map(|(_, e)| e.clone()).unwrap_or_default();
    drawer.add_subgraph(&top, "")?;
    for (prefix, group) in &edge_groups {
        if prefix.is_empty() || prefix.contains(':') {
            continue;
        }
        drawer.add_subgraph(group, prefix)?;
        drawer.seen_subgraphs.insert(prefix.clone());
    }
    let Drawer { mut graph, mut seen_subgraphs, .. } = drawer;

    if options.with_styles {
        for (prefix, members) in &subgraph_nodes {
            if !prefix.contains(':') && !seen_subgraphs.contains(prefix) {
                graph.push_str(&format!("\tsubgraph {prefix}\n"));
                for node in members {
                    graph.push_str(&render_node(node));
                }
                graph.push_str("\tend\n");
                seen_subgraphs.insert(prefix.clone());
            }
        }
        let styles = options.node_colors.clone().unwrap_or_default();
        for (class, style) in
            [("default", &styles.default), ("first", &styles.first), ("last", &styles.last)]
        {
            graph.push_str(&format!("\tclassDef {class} {style}\n"));
        }
    }
    Ok(graph)
}

/// The state of Python's nested `add_subgraph`.
struct Drawer<'a> {
    graph: String,
    seen_subgraphs: HashSet<String>,
    edge_groups: &'a [(String, Vec<&'a Edge>)],
    subgraph_nodes: &'a [(String, Vec<&'a Node>)],
    options: &'a MermaidOptions,
    render_node: &'a dyn Fn(&Node) -> String,
}

impl Drawer<'_> {
    fn add_subgraph(&mut self, edges: &[&Edge], prefix: &str) -> Result<()> {
        let self_loop = edges.len() == 1 && edges.first().is_some_and(|e| e.source == e.target);
        if !prefix.is_empty() && !self_loop {
            let subgraph = prefix.rsplit(':').next().unwrap_or(prefix);
            if self.seen_subgraphs.contains(subgraph) {
                return Err(Error::Value(format!(
                    "Found duplicate subgraph '{subgraph}' -- this likely means that you're \
                     reusing a subgraph node with the same name. Please adjust your graph to have \
                     subgraph nodes with unique names."
                )));
            }
            self.seen_subgraphs.insert(subgraph.to_owned());
            self.graph.push_str(&format!("\tsubgraph {subgraph}\n"));
            if self.options.with_styles
                && let Some((_, members)) = self.subgraph_nodes.iter().find(|(p, _)| p == prefix)
            {
                for node in members {
                    let line = (self.render_node)(node);
                    self.graph.push_str(&line);
                }
            }
        }

        for edge in edges {
            let label = match &edge.data {
                Some(data) => {
                    let words = python_split(data);
                    let n = self.options.wrap_label_n_words;
                    let data = if words.len() > n {
                        words
                            .chunks(n.max(1))
                            .map(|chunk| chunk.join(" "))
                            .collect::<Vec<_>>()
                            .join("&nbsp<br>&nbsp")
                    } else {
                        data.clone()
                    };
                    if edge.conditional {
                        format!(" -. &nbsp;{data}&nbsp; .-> ")
                    } else {
                        format!(" -- &nbsp;{data}&nbsp; --> ")
                    }
                }
                None if edge.conditional => " -.-> ".to_owned(),
                None => " --> ".to_owned(),
            };
            self.graph.push_str(&format!(
                "\t{}{label}{};\n",
                to_safe_id(&edge.source),
                to_safe_id(&edge.target)
            ));
        }

        // Nested subgraphs, one level down.
        let nested: Vec<(&String, &Vec<&Edge>)> = self
            .edge_groups
            .iter()
            .filter(|(nested, _)| {
                nested.starts_with(&format!("{prefix}:"))
                    && nested.as_str() != prefix
                    && !nested[prefix.len() + 1..].contains(':')
            })
            .map(|(nested, group)| (nested, group))
            .collect();
        for (nested, group) in nested {
            self.add_subgraph(group, nested)?;
        }

        if !prefix.is_empty() && !self_loop {
            self.graph.push_str("\tend\n");
        }
        Ok(())
    }
}
