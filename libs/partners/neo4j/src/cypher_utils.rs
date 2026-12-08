//! Cleaning up generated Cypher: [`extract_cypher`] (from
//! `neo4j_graphrag.retrievers.text2cypher`) and [`CypherQueryCorrector`],
//! which fixes relationship directions against the schema (the winning
//! entry of the Cypher direction competition, as in Python).

use std::sync::LazyLock;

use fancy_regex::{Captures, Regex};

/// Compiles a pattern fixed in this file.
fn pattern(source: &str) -> Option<Regex> {
    Regex::new(source).ok()
}

static CODE_BLOCK: LazyLock<Option<Regex>> =
    LazyLock::new(|| pattern(r"(?s)```(?:[a-zA-Z]+\n)?(.*?)```"));
static SPACED_LABEL: LazyLock<Option<Regex>> = LazyLock::new(|| {
    pattern(r"(\(\s*[A-Za-z0-9_]*\s*):\s*(?!`)([A-Za-z0-9_]+(?:\s+[A-Za-z0-9_]+)+)(?!\s*`)\s*")
});
static SPACED_PROPERTY: LazyLock<Option<Regex>> =
    LazyLock::new(|| pattern(r"([,{]\s*)(?!`)([a-zA-Z0-9_]+(?:\s+[a-zA-Z0-9_]+)+)(?!`)(\s*:)"));
static SPACED_REL_TYPE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    pattern(
        r"(\[\s*[a-zA-Z0-9_]*\s*):\s*(?!`)([a-zA-Z0-9_]+(?:\s+[a-zA-Z0-9_]+)+)(?!`)\s*(\s*(?:\]|-))",
    )
});

fn replace_all(regex: &Option<Regex>, text: &str, replacement: &str) -> String {
    match regex {
        Some(regex) => regex
            .try_replacen(text, 0, replacement)
            .map_or_else(|_| text.to_owned(), |replaced| replaced.into_owned()),
        None => text.to_owned(),
    }
}

/// The Cypher in a model's reply: the inside of the first ``` block (minus
/// a language tag) or the whole text, with multi-word labels, property keys
/// and relationship types quoted in backticks.
pub fn extract_cypher(text: &str) -> String {
    let query = CODE_BLOCK
        .as_ref()
        .and_then(|regex| regex.captures(text).ok().flatten())
        .and_then(|captures| captures.get(1).map(|m| m.as_str().to_owned()))
        .unwrap_or_else(|| text.to_owned());
    let query = replace_all(&SPACED_LABEL, &query, "${1}:`${2}`");
    let query = replace_all(&SPACED_PROPERTY, &query, "${1}`${2}`${3}");
    replace_all(&SPACED_REL_TYPE, &query, "${1}:`${2}`${3}")
}

/// One allowed relationship: `(:left_node)-[:relation]->(:right_node)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CypherSchema {
    /// The start label.
    pub left_node: String,
    /// The relationship type.
    pub relation: String,
    /// The end label.
    pub right_node: String,
}

impl CypherSchema {
    /// An allowed relationship.
    pub fn new(
        left_node: impl Into<String>,
        relation: impl Into<String>,
        right_node: impl Into<String>,
    ) -> Self {
        Self {
            left_node: left_node.into(),
            relation: relation.into(),
            right_node: right_node.into(),
        }
    }
}

static PROPERTY: LazyLock<Option<Regex>> = LazyLock::new(|| pattern(r"\{.+?\}"));
static NODE: LazyLock<Option<Regex>> = LazyLock::new(|| pattern(r"\(.+?\)"));
static PATH: LazyLock<Option<Regex>> = LazyLock::new(|| {
    pattern(
        r"(\([^\,\(\)]*?(\{.+\})?[^\,\(\)]*?\))(<?-)(\[.*?\])?(->?)(\([^\,\(\)]*?(\{.+\})?[^\,\(\)]*?\))",
    )
});
static NODE_RELATION_NODE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    pattern(r"^(\()+(?P<left_node>[^()]*?)\)(?P<relation>.*?)\((?P<right_node>[^()]*?)(\))+")
});
static RELATION_TYPE: LazyLock<Option<Regex>> =
    LazyLock::new(|| pattern(r":(?P<relation_type>.+?)?(\{.+\})?]"));

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Direction {
    Outgoing,
    Incoming,
    Bidirectional,
}

/// Fixes the direction of relationships in a generated query against the
/// relationships of the schema, as Python's `CypherQueryCorrector`. A
/// pattern that fits the schema in neither direction makes the whole query
/// empty, so the chain does not run it.
#[derive(Debug, Clone, Default)]
pub struct CypherQueryCorrector {
    schemas: Vec<CypherSchema>,
}

impl CypherQueryCorrector {
    /// A corrector for these relationships.
    pub fn new(schemas: Vec<CypherSchema>) -> Self {
        Self { schemas }
    }

    fn clean_node(node: &str) -> String {
        let node = replace_all(&PROPERTY, node, "");
        node.replace(['(', ')'], "").trim().to_owned()
    }

    fn detect_node_variables(query: &str) -> Vec<(String, Vec<String>)> {
        let mut found: Vec<(String, Vec<String>)> = Vec::new();
        let Some(regex) = NODE.as_ref() else { return found };
        for node in regex.find_iter(query).filter_map(std::result::Result::ok) {
            let node = Self::clean_node(node.as_str());
            let parts: Vec<&str> = node.split(':').collect();
            let Some((variable, labels)) = parts.split_first() else { continue };
            if variable.is_empty() {
                continue;
            }
            let labels = labels.iter().map(|l| (*l).to_owned());
            match found.iter_mut().find(|(v, _)| v == variable) {
                Some((_, existing)) => existing.extend(labels),
                None => found.push(((*variable).to_owned(), labels.collect())),
            }
        }
        found
    }

    fn extract_paths(query: &str) -> Vec<String> {
        let mut paths = Vec::new();
        let Some(regex) = PATH.as_ref() else { return paths };
        let mut index = 0usize;
        while let Some(rest) = query.get(index..) {
            let Ok(Some(captures)) = regex.captures(rest) else { break };
            let group = |i: usize| captures.get(i).map_or("", |m| m.as_str());
            let last = group(6);
            let path = [group(1), group(3), group(4), group(5), last].concat();
            let Some(found) = rest.find(&path) else { break };
            let next = index + found + path.len() - last.len();
            paths.push(path);
            if next <= index {
                break;
            }
            index = next;
        }
        paths
    }

    fn judge_direction(relation: &str) -> Direction {
        if relation.ends_with('>') {
            Direction::Outgoing
        } else if relation.starts_with('<') {
            Direction::Incoming
        } else {
            Direction::Bidirectional
        }
    }

    fn detect_labels(node: &str, variables: &[(String, Vec<String>)]) -> Vec<String> {
        let parts: Vec<&str> = node.split(':').collect();
        let variable = parts.first().copied().unwrap_or_default();
        if let Some((_, labels)) = variables.iter().find(|(v, _)| v == variable) {
            return labels.clone();
        }
        if variable.is_empty() && parts.len() > 1 {
            return parts[1..].iter().map(|l| (*l).to_owned()).collect();
        }
        Vec::new()
    }

    fn verify_schema(&self, from: &[String], relations: &[String], to: &[String]) -> bool {
        let strip = |items: &[String]| -> Vec<String> {
            items.iter().map(|l| l.trim_matches('`').to_owned()).collect()
        };
        let (from, relations, to) = (strip(from), strip(relations), strip(to));
        self.schemas.iter().any(|schema| {
            (from.is_empty() || from.contains(&schema.left_node))
                && (to.is_empty() || to.contains(&schema.right_node))
                && (relations.is_empty() || relations.contains(&schema.relation))
        })
    }

    fn detect_relation_types(relation: &str) -> (Direction, Vec<String>) {
        let direction = Self::judge_direction(relation);
        let types = RELATION_TYPE
            .as_ref()
            .and_then(|regex| regex.captures(relation).ok().flatten())
            .and_then(|c: Captures<'_>| c.name("relation_type").map(|m| m.as_str().to_owned()));
        match types {
            Some(types) => (
                direction,
                types.split('|').map(|t| t.trim().trim_matches('!').to_owned()).collect(),
            ),
            None => (direction, Vec::new()),
        }
    }

    /// The query with relationship directions fixed, or an empty string
    /// when a relationship fits the schema in neither direction.
    pub fn correct_query(&self, query: &str) -> String {
        let mut query = query.to_owned();
        let variables = Self::detect_node_variables(&query);
        let Some(regex) = NODE_RELATION_NODE.as_ref() else { return query };
        for path in Self::extract_paths(&query) {
            let mut start = 0usize;
            while start < path.len() {
                let Some(rest) = path.get(start..) else { break };
                let Ok(Some(captures)) = regex.captures(rest) else { break };
                let part = |name: &str| captures.name(name).map_or("", |m| m.as_str());
                let (left, relation, right) =
                    (part("left_node"), part("relation"), part("right_node"));
                let left_labels = Self::detect_labels(left, &variables);
                let right_labels = Self::detect_labels(right, &variables);
                let end = start + 4 + left.len() + relation.len() + right.len();
                // Python slices one character further, clamped at the end.
                let end = path
                    .get(end..)
                    .and_then(|t| t.chars().next())
                    .map_or(end, |c| end + c.len_utf8());
                let original = path.get(start..end.min(path.len())).unwrap_or_default().to_owned();
                let (direction, types) = Self::detect_relation_types(relation);
                let advance = left.len() + relation.len() + 2;
                if !types.is_empty() && types.concat().contains('*') {
                    start += advance;
                    continue;
                }
                match direction {
                    Direction::Outgoing => {
                        if !self.verify_schema(&left_labels, &types, &right_labels) {
                            if self.verify_schema(&right_labels, &types, &left_labels) {
                                let mut chars = relation.chars();
                                chars.next_back();
                                let corrected = format!("<{}", chars.as_str());
                                query = query
                                    .replace(&original, &original.replace(relation, &corrected));
                            } else {
                                return String::new();
                            }
                        }
                    }
                    Direction::Incoming => {
                        if !self.verify_schema(&right_labels, &types, &left_labels) {
                            if self.verify_schema(&left_labels, &types, &right_labels) {
                                let mut chars = relation.chars();
                                chars.next();
                                let corrected = format!("{}>", chars.as_str());
                                query = query
                                    .replace(&original, &original.replace(relation, &corrected));
                            } else {
                                return String::new();
                            }
                        }
                    }
                    Direction::Bidirectional => {
                        if !self.verify_schema(&left_labels, &types, &right_labels)
                            && !self.verify_schema(&right_labels, &types, &left_labels)
                        {
                            return String::new();
                        }
                    }
                }
                start += advance;
            }
        }
        query
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corrector() -> CypherQueryCorrector {
        CypherQueryCorrector::new(vec![
            CypherSchema::new("Person", "ACTED_IN", "Movie"),
            CypherSchema::new("Person", "FOLLOWS", "Person"),
        ])
    }

    #[test]
    fn extracts_cypher() {
        assert_eq!(extract_cypher("```cypher\nMATCH (n) RETURN n\n```"), "MATCH (n) RETURN n\n");
        assert_eq!(extract_cypher("MATCH (n) RETURN n"), "MATCH (n) RETURN n");
        assert_eq!(
            extract_cypher("MATCH (n:Data Science {first name: 'x'})-[:WORKS WITH]->(m)"),
            "MATCH (n:`Data Science`{`first name`: 'x'})-[:`WORKS WITH`]->(m)"
        );
    }

    #[test]
    fn corrects_directions() {
        let c = corrector();
        assert_eq!(
            c.correct_query("MATCH (m:Movie)-[:ACTED_IN]->(p:Person) RETURN p"),
            "MATCH (m:Movie)<-[:ACTED_IN]-(p:Person) RETURN p"
        );
        assert_eq!(
            c.correct_query("MATCH (p:Person)<-[:ACTED_IN]-(m:Movie) RETURN p"),
            "MATCH (p:Person)-[:ACTED_IN]->(m:Movie) RETURN p"
        );
        let fine = "MATCH (p:Person)-[:ACTED_IN]->(m:Movie) RETURN m";
        assert_eq!(c.correct_query(fine), fine);
        assert_eq!(c.correct_query("MATCH (p:Person)-[:DIRECTED]->(m:Movie) RETURN m"), "");
        let star = "MATCH (p:Person)-[:FOLLOWS*1..3]->(m:Movie) RETURN m";
        assert_eq!(c.correct_query(star), star);
        assert_eq!(
            c.correct_query("MATCH (a:Person)-[:ACTED_IN]-(m:Movie) RETURN a"),
            "MATCH (a:Person)-[:ACTED_IN]-(m:Movie) RETURN a"
        );
    }
}
