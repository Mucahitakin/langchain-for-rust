//! Reading and formatting the schema of a graph, as `neo4j_graphrag.schema`
//! does for Python's `Neo4jGraph`. It needs the APOC plugin
//! (`apoc.meta.data`).

use serde_json::{Map, Value, json};

use crate::client::{AccessMode, Neo4jClient, error_code};
use crate::value::py_repr;
use langchain_core::Result;

/// Label added by the knowledge graph builder of `neo4j_graphrag`; left out of
/// schemas.
pub const BASE_KG_BUILDER_LABEL: &str = "__KGBuilder__";
/// Secondary label of entities imported with `base_entity_label`; left out
/// of schemas.
pub const BASE_ENTITY_LABEL: &str = "__Entity__";
const EXCLUDED_LABELS: [&str; 2] = ["_Bloom_Perspective_", "_Bloom_Scene_"];
const EXCLUDED_RELS: [&str; 1] = ["_Bloom_HAS_SCENE_"];
const EXHAUSTIVE_SEARCH_LIMIT: i64 = 10_000;
/// Lists with this many items or more are dropped by sanitizing.
pub const LIST_LIMIT: usize = 128;
const DISTINCT_VALUE_LIMIT: i64 = 10;

const NODE_PROPERTIES_QUERY: &str = "CALL apoc.meta.data({sample: $SAMPLE}) \
YIELD label, other, elementType, type, property \
WHERE NOT type = 'RELATIONSHIP' AND elementType = 'node' \
AND NOT label IN $EXCLUDED_LABELS \
WITH label AS nodeLabel, collect({property:property, type:type}) AS properties \
RETURN {label: nodeLabel, properties: properties} AS output";

const REL_PROPERTIES_QUERY: &str = "CALL apoc.meta.data({sample: $SAMPLE}) \
YIELD label, other, elementType, type, property \
WHERE NOT type = 'RELATIONSHIP' AND elementType = 'relationship' \
AND NOT label in $EXCLUDED_LABELS \
WITH label AS relType, collect({property:property, type:type}) AS properties \
RETURN {type: relType, properties: properties} AS output";

const REL_QUERY: &str = "CALL apoc.meta.data({sample: $SAMPLE}) \
YIELD label, other, elementType, type, property \
WHERE type = 'RELATIONSHIP' AND elementType = 'node' \
UNWIND other AS other_node \
WITH * WHERE NOT label IN $EXCLUDED_LABELS \
AND NOT other_node IN $EXCLUDED_LABELS \
RETURN {start: label, type: property, end: toString(other_node)} AS output";

const INDEX_QUERY: &str = "CALL apoc.schema.nodes() YIELD label, properties, type, size, valuesSelectivity \
WHERE type = 'RANGE' RETURN *, \
size * valuesSelectivity as distinctValues";

const SCHEMA_COUNTS_QUERY: &str = "CALL apoc.meta.graph({sample: 1000, maxRels: 100}) \
YIELD nodes, relationships \
RETURN nodes, [rel in relationships | {name:apoc.any.property\
(rel, 'type'), count: apoc.any.property(rel, 'count')}] \
AS relationships";

/// Sampling of `apoc.meta.data` used by Python (`sample=1000`).
pub const DEFAULT_SAMPLE: i64 = 1000;

/// Removes lists with 128 items or more (embeddings, mostly) from a result,
/// as Python's `_value_sanitize` does. Returns `None` for such a list.
pub fn value_sanitize(value: &Value) -> Option<Value> {
    match value {
        Value::Object(map) => {
            let mut out = Map::new();
            for (key, item) in map {
                match item {
                    Value::Object(_) => {
                        if let Some(clean) = value_sanitize(item) {
                            out.insert(key.clone(), clean);
                        }
                    }
                    Value::Array(list) => {
                        if list.len() < LIST_LIMIT
                            && let Some(clean) = value_sanitize(item)
                        {
                            out.insert(key.clone(), clean);
                        }
                    }
                    other => {
                        out.insert(key.clone(), other.clone());
                    }
                }
            }
            Some(Value::Object(out))
        }
        Value::Array(list) => {
            if list.len() < LIST_LIMIT {
                Some(Value::Array(list.iter().filter_map(value_sanitize).collect()))
            } else {
                None
            }
        }
        other => Some(other.clone()),
    }
}

/// Sanitizes each row.
pub(crate) fn sanitize_rows(rows: Vec<Map<String, Value>>) -> Vec<Map<String, Value>> {
    rows.into_iter()
        .map(|row| match value_sanitize(&Value::Object(row)) {
            Some(Value::Object(map)) => map,
            _ => Map::new(),
        })
        .collect()
}

/// Runs a schema query, sanitizing when asked.
async fn query_database(
    client: &Neo4jClient,
    query: &str,
    params: Value,
    sanitize: bool,
) -> Result<Vec<Map<String, Value>>> {
    let params = match params {
        Value::Object(map) => map,
        _ => Map::new(),
    };
    let rows = client.run(query, &params, AccessMode::Write).await?.rows;
    Ok(if sanitize { sanitize_rows(rows) } else { rows })
}

fn outputs(rows: Vec<Map<String, Value>>) -> Vec<Value> {
    rows.into_iter().filter_map(|mut row| row.remove("output")).collect()
}

fn excluded_labels() -> Vec<&'static str> {
    let mut labels = EXCLUDED_LABELS.to_vec();
    labels.extend([BASE_ENTITY_LABEL, BASE_KG_BUILDER_LABEL]);
    labels
}

/// The structured schema of the graph, as Python's `get_structured_schema`:
///
/// ```json
/// {"node_props": {"Person": [{"property": "name", "type": "STRING"}]},
///  "rel_props": {"KNOWS": [{"property": "since", "type": "DATE"}]},
///  "relationships": [{"start": "Person", "type": "KNOWS", "end": "Person"}],
///  "metadata": {"constraint": [...], "index": [...]}}
/// ```
///
/// With `is_enhanced`, properties also carry example values, ranges or
/// distinct values.
pub async fn get_structured_schema(
    client: &Neo4jClient,
    is_enhanced: bool,
    sanitize: bool,
    sample: i64,
) -> Result<Value> {
    let node_properties = outputs(
        query_database(
            client,
            NODE_PROPERTIES_QUERY,
            json!({"EXCLUDED_LABELS": excluded_labels(), "SAMPLE": sample}),
            sanitize,
        )
        .await?,
    );
    let rel_properties = outputs(
        query_database(
            client,
            REL_PROPERTIES_QUERY,
            json!({"EXCLUDED_LABELS": EXCLUDED_RELS, "SAMPLE": sample}),
            sanitize,
        )
        .await?,
    );
    let relationships = outputs(
        query_database(
            client,
            REL_QUERY,
            json!({"EXCLUDED_LABELS": excluded_labels(), "SAMPLE": sample}),
            sanitize,
        )
        .await?,
    );
    let metadata = async {
        let constraint = query_database(client, "SHOW CONSTRAINTS", json!({}), sanitize).await?;
        let index = query_database(client, INDEX_QUERY, json!({}), sanitize).await?;
        Ok::<_, langchain_core::Error>((constraint, index))
    }
    .await;
    let (constraint, index) = match metadata {
        Ok(found) => found,
        Err(error) if error_code(&error).is_some_and(|c| c.starts_with("Neo.ClientError")) => {
            (Vec::new(), Vec::new())
        }
        Err(error) => return Err(error),
    };
    let keyed = |items: &[Value], key: &str| -> Map<String, Value> {
        items
            .iter()
            .filter_map(|item| {
                let name = item.get(key)?.as_str()?.to_owned();
                Some((name, item.get("properties").cloned().unwrap_or(Value::Array(Vec::new()))))
            })
            .collect()
    };
    let mut schema = json!({
        "node_props": keyed(&node_properties, "label"),
        "rel_props": keyed(&rel_properties, "type"),
        "relationships": relationships,
        "metadata": {"constraint": constraint, "index": index},
    });
    if is_enhanced {
        enhance_schema(client, &mut schema, sanitize).await?;
    }
    Ok(schema)
}

/// Python's `str()` of a value: text as it is, anything else as `repr`.
pub(crate) fn py_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => py_repr(other),
    }
}

fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        Some(Value::Bool(true)) => true,
    }
}

fn clean_string_values(text: &str) -> String {
    text.replace(['\n', '\r'], " ")
}

fn format_property(prop: &Value) -> Option<String> {
    let kind = prop.get("type").and_then(Value::as_str).unwrap_or_default();
    let values = prop.get("values").and_then(Value::as_array);
    if kind == "STRING" && truthy(prop.get("values")) {
        let values = values.map(Vec::as_slice).unwrap_or_default();
        let distinct = prop
            .get("distinct_count")
            .and_then(Value::as_f64)
            .unwrap_or((DISTINCT_VALUE_LIMIT + 1) as f64);
        if distinct > DISTINCT_VALUE_LIMIT as f64 {
            let first = values.first().map(py_str).unwrap_or_default();
            return Some(format!("Example: \"{}\"", clean_string_values(&first)));
        }
        let cleaned: Vec<Value> =
            values.iter().map(|v| Value::String(clean_string_values(&py_str(v)))).collect();
        return Some(format!("Available options: {}", py_repr(&Value::Array(cleaned))));
    }
    if matches!(kind, "INTEGER" | "FLOAT" | "DATE" | "DATE_TIME" | "LOCAL_DATE_TIME") {
        if truthy(prop.get("min")) && truthy(prop.get("max")) {
            let min = prop.get("min").map(py_str).unwrap_or_default();
            let max = prop.get("max").map(py_str).unwrap_or_default();
            return Some(format!("Min: {min}, Max: {max}"));
        }
        return Some(match values.and_then(|v| v.first()).filter(|_| truthy(prop.get("values"))) {
            Some(first) => format!("Example: \"{}\"", py_str(first)),
            None => String::new(),
        });
    }
    if kind == "LIST" {
        let min_size = prop.get("min_size");
        if !truthy(min_size) || min_size.and_then(Value::as_f64).unwrap_or(0.0) > LIST_LIMIT as f64
        {
            return None;
        }
        let max = prop.get("max_size").map(py_str).unwrap_or_default();
        return Some(format!(
            "Min Size: {}, Max Size: {max}",
            min_size.map(py_str).unwrap_or_default()
        ));
    }
    Some(String::new())
}

fn format_properties(props: Option<&Value>, is_enhanced: bool) -> Vec<String> {
    let mut lines = Vec::new();
    let Some(props) = props.and_then(Value::as_object) else { return lines };
    for (label, list) in props {
        let list = list.as_array().map(Vec::as_slice).unwrap_or_default();
        if is_enhanced {
            lines.push(format!("- **{label}**"));
            for prop in list {
                if let Some(example) = format_property(prop) {
                    let name = prop.get("property").map(py_str).unwrap_or_default();
                    let kind = prop.get("type").map(py_str).unwrap_or_default();
                    lines.push(format!("  - `{name}`: {kind} {example}"));
                }
            }
        } else {
            let joined: Vec<String> = list
                .iter()
                .map(|prop| {
                    format!(
                        "{}: {}",
                        prop.get("property").map(py_str).unwrap_or_default(),
                        prop.get("type").map(py_str).unwrap_or_default()
                    )
                })
                .collect();
            lines.push(format!("{label} {{{}}}", joined.join(", ")));
        }
    }
    lines
}

/// Formats a structured schema as Python's `format_schema` does:
///
/// ```text
/// Node properties:
/// Person {name: STRING}
/// Relationship properties:
/// KNOWS {since: DATE}
/// The relationships:
/// (:Person)-[:KNOWS]->(:Person)
/// ```
pub fn format_schema(schema: &Value, is_enhanced: bool) -> String {
    let rels: Vec<String> = schema
        .get("relationships")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|rel| {
            let part = |key: &str| rel.get(key).map(py_str).unwrap_or_default();
            format!("(:{})-[:{}]->(:{})", part("start"), part("type"), part("end"))
        })
        .collect();
    [
        "Node properties:".to_owned(),
        format_properties(schema.get("node_props"), is_enhanced).join("\n"),
        "Relationship properties:".to_owned(),
        format_properties(schema.get("rel_props"), is_enhanced).join("\n"),
        "The relationships:".to_owned(),
        rels.join("\n"),
    ]
    .join("\n")
}

/// Backtick-quotes an identifier put into Cypher, doubling backticks.
pub(crate) fn quote(name: &str) -> String {
    format!("`{}`", name.replace('`', "``"))
}

async fn build_str_clauses(
    client: &Neo4jClient,
    prop_name: &str,
    label_or_type: &str,
    exhaustive: bool,
    prop_index: &[Value],
    sanitize: bool,
) -> Result<(Vec<String>, Vec<String>)> {
    let mut with_clauses = Vec::new();
    let mut return_clauses = Vec::new();
    let first = prop_index.first();
    let small_index = first.is_some_and(|index| {
        index.get("size").and_then(Value::as_f64).unwrap_or(0.0) > 0.0
            && index.get("distinctValues").and_then(Value::as_f64).unwrap_or(f64::MAX)
                <= DISTINCT_VALUE_LIMIT as f64
    });
    if !exhaustive && small_index {
        let query = format!(
            "CALL apoc.schema.properties.distinct({}, {}) YIELD value",
            py_repr(&Value::String(label_or_type.to_owned())),
            py_repr(&Value::String(prop_name.to_owned()))
        );
        let rows = query_database(client, &query, json!({}), sanitize).await?;
        let values = rows.first().and_then(|row| row.get("value")).cloned().unwrap_or(json!([]));
        let count = values.as_array().map_or(0, Vec::len);
        return_clauses.push(format!("values: {}, distinct_count: {count}", py_repr(&values)));
    } else {
        let p = prop_name.replace('`', "``");
        with_clauses
            .push(format!("collect(distinct substring(toString(n.`{p}`), 0, 50)) AS `{p}_values`"));
        if exhaustive {
            return_clauses.push(format!(
                "values: `{p}_values`[..{DISTINCT_VALUE_LIMIT}], distinct_count: size(`{p}_values`)"
            ));
        } else {
            return_clauses.push(format!("values: `{p}_values`"));
        }
    }
    Ok((with_clauses, return_clauses))
}

fn build_num_date_clauses(
    prop_name: &str,
    exhaustive: bool,
    prop_index: &[Value],
) -> (Vec<String>, Vec<String>) {
    let p = prop_name.replace('`', "``");
    if prop_index.is_empty() && !exhaustive {
        (
            vec![format!("collect(distinct toString(n.`{p}`)) AS `{p}_values`")],
            vec![format!("values: `{p}_values`")],
        )
    } else {
        (
            vec![
                format!("min(n.`{p}`) AS `{p}_min`"),
                format!("max(n.`{p}`) AS `{p}_max`"),
                format!("count(distinct n.`{p}`) AS `{p}_distinct`"),
            ],
            vec![format!(
                "min: toString(`{p}_min`), max: toString(`{p}_max`), distinct_count: `{p}_distinct`"
            )],
        )
    }
}

/// The query of Python's `get_enhanced_schema_cypher`.
async fn enhanced_schema_cypher(
    client: &Neo4jClient,
    schema: &Value,
    label_or_type: &str,
    properties: &[Value],
    exhaustive: bool,
    is_relationship: bool,
    sanitize: bool,
) -> Result<String> {
    let name = label_or_type.replace('`', "``");
    let mut match_clause = if is_relationship {
        format!("MATCH ()-[n:`{name}`]->()")
    } else {
        format!("MATCH (n:`{name}`)")
    };
    if !exhaustive {
        match_clause.push_str(" WITH n LIMIT 5");
    }
    let mut with_clauses: Vec<String> = Vec::new();
    let mut return_clauses: Vec<String> = Vec::new();
    let mut output: Vec<(String, String)> = Vec::new();
    for prop in properties {
        let prop_name = prop.get("property").map(py_str).unwrap_or_default();
        let prop_type = prop.get("type").and_then(Value::as_str).unwrap_or_default();
        let prop_index: Vec<Value> = if exhaustive {
            Vec::new()
        } else {
            schema
                .pointer("/metadata/index")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter(|index| {
                    index.get("label").and_then(Value::as_str) == Some(label_or_type)
                        && index.get("properties") == Some(&json!([prop_name]))
                        && index.get("type").and_then(Value::as_str) == Some("RANGE")
                })
                .cloned()
                .collect()
        };
        match prop_type {
            "STRING" => {
                let (w, r) = build_str_clauses(
                    client,
                    &prop_name,
                    label_or_type,
                    exhaustive,
                    &prop_index,
                    sanitize,
                )
                .await?;
                with_clauses.extend(w);
                return_clauses.extend(r);
            }
            "INTEGER" | "FLOAT" | "DATE" | "DATE_TIME" | "LOCAL_DATE_TIME" => {
                let (w, r) = build_num_date_clauses(&prop_name, exhaustive, &prop_index);
                with_clauses.extend(w);
                return_clauses.extend(r);
            }
            "LIST" => {
                let p = prop_name.replace('`', "``");
                with_clauses.push(format!(
                    "min(size(n.`{p}`)) AS `{p}_size_min`, max(size(n.`{p}`)) AS `{p}_size_max`"
                ));
                return_clauses.push(format!("min_size: `{p}_size_min`, max_size: `{p}_size_max`"));
            }
            "BOOLEAN" | "POINT" | "DURATION" => continue,
            _ => {}
        }
        // As in Python, a type without clauses reuses the last one.
        if let Some(clause) = return_clauses.pop() {
            output.retain(|(name, _)| name != &prop_name);
            output.push((prop_name, format!("{{{clause}}}")));
        }
    }
    if output.is_empty() {
        return Ok(format!("{match_clause}\nRETURN {{}} AS output"));
    }
    let with_clause = if with_clauses.is_empty() {
        String::new()
    } else {
        format!("WITH {}", with_clauses.join(",\n     "))
    };
    let fields: Vec<String> = output
        .iter()
        .map(|(name, value)| format!("`{}`: {value}", name.replace('`', "``")))
        .collect();
    let return_clause = format!("RETURN {{{}}} AS output", fields.join(", "));
    Ok([match_clause, with_clause, return_clause].join("\n"))
}

async fn enhance_properties(
    client: &Neo4jClient,
    schema: &mut Value,
    item: &Value,
    is_relationship: bool,
    sanitize: bool,
) -> Result<()> {
    let name = item.get("name").map(py_str).unwrap_or_default();
    let count = item.get("count").and_then(Value::as_i64).unwrap_or(0);
    let excluded: &[&str] = if is_relationship { &EXCLUDED_RELS } else { &EXCLUDED_LABELS };
    if excluded.contains(&name.as_str()) {
        return Ok(());
    }
    let key = if is_relationship { "rel_props" } else { "node_props" };
    let props: Vec<Value> = schema
        .get(key)
        .and_then(|p| p.get(&name))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if props.is_empty() {
        return Ok(());
    }
    let query = enhanced_schema_cypher(
        client,
        schema,
        &name,
        &props,
        count < EXHAUSTIVE_SEARCH_LIMIT,
        is_relationship,
        sanitize,
    )
    .await?;
    let rows = match query_database(client, &query, json!({}), sanitize).await {
        Ok(rows) => rows,
        // Python ignores `CypherTypeError`s, which the schema-free data can cause.
        Err(error) if error_code(&error) == Some("Neo.ClientError.Statement.TypeError") => {
            return Ok(());
        }
        Err(error) => return Err(error),
    };
    let Some(info) = rows.first().and_then(|row| row.get("output")).and_then(Value::as_object)
    else {
        return Ok(());
    };
    if let Some(list) =
        schema.get_mut(key).and_then(|p| p.get_mut(&name)).and_then(Value::as_array_mut)
    {
        for prop in list {
            let prop_name = prop.get("property").map(py_str).unwrap_or_default();
            if let (Some(extra), Some(target)) =
                (info.get(&prop_name).and_then(Value::as_object), prop.as_object_mut())
            {
                for (k, v) in extra {
                    target.insert(k.clone(), v.clone());
                }
            }
        }
    }
    Ok(())
}

/// Adds property statistics to a structured schema, as Python's
/// `enhance_schema` does.
pub async fn enhance_schema(
    client: &Neo4jClient,
    schema: &mut Value,
    sanitize: bool,
) -> Result<()> {
    let counts = query_database(client, SCHEMA_COUNTS_QUERY, json!({}), sanitize).await?;
    let Some(first) = counts.first() else { return Ok(()) };
    let nodes = first.get("nodes").and_then(Value::as_array).cloned().unwrap_or_default();
    let rels = first.get("relationships").and_then(Value::as_array).cloned().unwrap_or_default();
    for node in &nodes {
        enhance_properties(client, schema, node, false, sanitize).await?;
    }
    for rel in &rels {
        enhance_properties(client, schema, rel, true, sanitize).await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_schemas() {
        let schema = json!({
            "node_props": {"Person": [{"property": "name", "type": "STRING"},
                                       {"property": "age", "type": "INTEGER"}]},
            "rel_props": {"KNOWS": [{"property": "since", "type": "DATE"}]},
            "relationships": [{"start": "Person", "type": "KNOWS", "end": "Person"}]
        });
        assert_eq!(
            format_schema(&schema, false),
            "Node properties:\nPerson {name: STRING, age: INTEGER}\nRelationship properties:\n\
             KNOWS {since: DATE}\nThe relationships:\n(:Person)-[:KNOWS]->(:Person)"
        );
        let enhanced = json!({
            "node_props": {"Person": [
                {"property": "name", "type": "STRING", "values": ["Ada", "Bob"], "distinct_count": 2},
                {"property": "age", "type": "INTEGER", "min": "1", "max": "9"},
                {"property": "v", "type": "LIST", "min_size": 200, "max_size": 200},
                {"property": "ok", "type": "BOOLEAN"}]},
            "rel_props": {},
            "relationships": []
        });
        assert_eq!(
            format_schema(&enhanced, true),
            "Node properties:\n- **Person**\n  - `name`: STRING Available options: ['Ada', 'Bob']\n  \
             - `age`: INTEGER Min: 1, Max: 9\n  - `ok`: BOOLEAN \nRelationship properties:\n\nThe relationships:\n"
        );
    }

    #[test]
    fn sanitizes_long_lists() {
        let long: Vec<i32> = (0..200).collect();
        let row = json!({"a": long, "b": [1, 2], "c": {"d": long}});
        assert_eq!(value_sanitize(&row), Some(json!({"b": [1, 2], "c": {}})));
    }
}
