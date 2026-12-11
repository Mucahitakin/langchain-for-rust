//! `DoclingLoader` with `ExportType::Markdown` against a mocked
//! docling-serve: the `DoclingDocument` JSON the service returns is written
//! as Markdown like docling-core's `export_to_markdown(image_placeholder="")`.

#![cfg(feature = "docling")]
#![allow(clippy::unwrap_used)]

use langchain_community::HttpConfig;
use langchain_community::document_loaders::{DoclingExportType, DoclingLoader};
use langchain_core::BaseLoader;
use langchain_core::utils::RetryPolicy;
use serde_json::{Value, json};
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn text(i: usize, parent: &str, label: &str, value: &str) -> Value {
    json!({"self_ref": format!("#/texts/{i}"), "parent": {"$ref": parent}, "children": [],
           "content_layer": "body", "label": label, "prov": [], "orig": value, "text": value})
}

fn refs(items: &[&str]) -> Value {
    Value::Array(items.iter().map(|r| json!({"$ref": r})).collect())
}

fn cell(r: i64, c: i64, value: &str, header: bool) -> Value {
    json!({"start_row_offset_idx": r, "end_row_offset_idx": r + 1, "start_col_offset_idx": c,
           "end_col_offset_idx": c + 1, "text": value, "column_header": header})
}

async fn load_markdown(doc: Value) -> String {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/convert/source"))
        .and(body_partial_json(json!({"options": {"to_formats": ["json"]}})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "document": {"filename": "a.pdf", "json_content": doc},
            "status": "success", "errors": [], "processing_time": 0.1
        })))
        .expect(1)
        .mount(&server)
        .await;
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    let loader = DoclingLoader::new(
        ["https://example.com/a.pdf"],
        DoclingExportType::Markdown,
        config,
        None,
    )
    .unwrap();
    let docs = loader.load().await.unwrap();
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0].metadata.get("source"), Some(&json!("https://example.com/a.pdf")));
    docs[0].page_content.clone()
}

/// Headings, escaping, lists, code, formulas, pictures, tables, links,
/// checkboxes, meta and furniture.
fn rich_document() -> Value {
    let mut t2 = text(2, "#/body", "paragraph", "Uses snake_case & <tags>\nsecond line");
    t2["meta"] = json!({"summary": {"text": "A summary"}});
    let mut t3 = text(3, "#/groups/0", "list_item", "first");
    t3["enumerated"] = json!(true);
    t3["marker"] = json!("1.");
    let mut t4 = text(4, "#/groups/0", "list_item", "second");
    t4["enumerated"] = json!(true);
    t4["marker"] = json!("2.");
    t4["children"] = refs(&["#/groups/1"]);
    let t5 = text(5, "#/groups/1", "list_item", "nested");
    let mut t6 = text(6, "#/body", "code", "print('a_b')");
    t6["code_language"] = json!("Python");
    let t7 = text(7, "#/body", "formula", "E=mc^2");
    let t8 = text(8, "#/pictures/0", "caption", "Figure 1: a_b");
    let t9 = text(9, "#/tables/0", "caption", "Table 1");
    let mut t10 = text(10, "#/body", "text", "click here");
    t10["formatting"] = json!({"bold": true, "italic": false, "underline": false, "strikethrough": false,
                               "script": "baseline"});
    t10["hyperlink"] = json!("https://Example.com/a_b");
    let mut t11 = text(11, "#/body", "page_header", "Header");
    t11["content_layer"] = json!("furniture");
    let t12 = text(12, "#/body", "checkbox_selected", "done");
    let mut t1 = text(1, "#/body", "section_header", "Intro");
    t1["level"] = json!(1);
    json!({
        "schema_name": "DoclingDocument", "version": "1.13.0", "name": "a",
        "body": {"self_ref": "#/body", "children": refs(&["#/texts/0", "#/texts/1", "#/texts/2", "#/groups/0",
            "#/texts/6", "#/texts/7", "#/pictures/0", "#/tables/0", "#/texts/10", "#/texts/11", "#/texts/12"]),
            "content_layer": "body", "name": "_root_", "label": "unspecified"},
        "groups": [
            {"self_ref": "#/groups/0", "parent": {"$ref": "#/body"}, "children": refs(&["#/texts/3", "#/texts/4"]),
             "content_layer": "body", "name": "list", "label": "list"},
            {"self_ref": "#/groups/1", "parent": {"$ref": "#/texts/4"}, "children": refs(&["#/texts/5"]),
             "content_layer": "body", "name": "list", "label": "list"}
        ],
        "texts": [text(0, "#/body", "title", "Doc Title"), t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12],
        "pictures": [{
            "self_ref": "#/pictures/0", "parent": {"$ref": "#/body"}, "children": refs(&["#/texts/8"]),
            "content_layer": "body", "label": "picture", "prov": [], "captions": refs(&["#/texts/8"]),
            "references": [], "footnotes": [],
            "annotations": [{"kind": "classification", "provenance": "model", "predicted_classes": [
                {"class_name": "pie_chart", "confidence": 0.1}, {"class_name": "bar_chart", "confidence": 0.9}]}]
        }],
        "tables": [{
            "self_ref": "#/tables/0", "parent": {"$ref": "#/body"}, "children": refs(&["#/texts/9"]),
            "content_layer": "body", "label": "table", "prov": [], "captions": refs(&["#/texts/9"]),
            "references": [], "footnotes": [],
            "data": {"num_rows": 3, "num_cols": 2, "table_cells": [
                cell(0, 0, "Name", true), cell(0, 1, "Score", true),
                cell(1, 0, "alpha", false), cell(1, 1, "10", false),
                cell(2, 0, "beta|x", false), cell(2, 1, "2.5", false)]}
        }],
        "key_value_items": [], "form_items": [], "pages": {}
    })
}

#[tokio::test]
async fn markdown_follows_docling_core() {
    let expected = [
        "# Doc Title",
        "## Intro",
        "Uses snake\\_case &amp; &lt;tags&gt;  \nsecond line\n\nA summary",
        "1. first\n2. second\n    - nested",
        "```python\nprint('a_b')\n```",
        "$$E=mc^2$$",
        "Figure 1: a\\_b\n\nBar chart",
        "Table 1\n\n| Name        |   Score |\n|-------------|---------|\n| alpha       |      10 |\n| beta&#124;x |     2.5 |",
        "[**click here**](https://example.com/a_b)",
        "- [x] done",
    ]
    .join("\n\n");
    assert_eq!(load_markdown(rich_document()).await, expected);
}

/// An item whose text is an inline group; documents before schema 1.11 get
/// the legacy separators between runs.
fn inline_document(version: &str) -> Value {
    let mut t0 = text(0, "#/body", "text", "");
    t0["children"] = refs(&["#/groups/0"]);
    let mut t2 = text(2, "#/groups/0", "text", "bold");
    t2["formatting"] = json!({"bold": true});
    let mut t3 = text(3, "#/groups/0", "text", "italic");
    t3["formatting"] = json!({"italic": true});
    json!({
        "version": version, "name": "a",
        "body": {"self_ref": "#/body", "children": refs(&["#/texts/0"])},
        "groups": [{"self_ref": "#/groups/0", "parent": {"$ref": "#/texts/0"},
                    "children": refs(&["#/texts/1", "#/texts/2", "#/texts/3"]), "label": "inline"}],
        "texts": [t0, text(1, "#/groups/0", "text", "Normal"), t2, t3]
    })
}

#[tokio::test]
async fn inline_runs_and_legacy_separators() {
    assert_eq!(load_markdown(inline_document("1.10.0")).await, "Normal **bold** *italic*");
    assert_eq!(load_markdown(inline_document("1.13.0")).await, "Normal**bold***italic*");
}

/// A rich table cell, a table footnote, list items outside a list and an
/// enumerated list without markers.
fn structure_document() -> Value {
    let mut li = Vec::new();
    for (i, parent, value) in [
        (2, "#/body", "orphan one"),
        (3, "#/body", "orphan two"),
        (5, "#/groups/1", "a"),
        (6, "#/groups/1", "b"),
    ] {
        let mut t = text(i, parent, "list_item", value);
        if parent != "#/body" {
            t["enumerated"] = json!(true);
            t["marker"] = json!("");
        }
        li.push(t);
    }
    let mut rich = cell(1, 0, "cell text", false);
    rich["ref"] = json!({"$ref": "#/groups/0"});
    json!({
        "version": "1.13.0", "name": "a",
        "body": {"self_ref": "#/body",
                 "children": refs(&["#/tables/0", "#/texts/4", "#/texts/2", "#/texts/3", "#/groups/1"])},
        "groups": [
            {"self_ref": "#/groups/0", "parent": {"$ref": "#/tables/0"},
             "children": refs(&["#/texts/0", "#/texts/1"]), "label": "unspecified"},
            {"self_ref": "#/groups/1", "parent": {"$ref": "#/body"},
             "children": refs(&["#/texts/5", "#/texts/6"]), "label": "list"}
        ],
        "texts": [text(0, "#/groups/0", "text", "cell"), text(1, "#/groups/0", "section_header", "text"),
                  li[0].clone(), li[1].clone(), text(4, "#/body", "footnote", "Note_1"), li[2].clone(), li[3].clone()],
        "tables": [{
            "self_ref": "#/tables/0", "parent": {"$ref": "#/body"}, "children": refs(&["#/groups/0"]),
            "label": "table", "footnotes": refs(&["#/texts/4"]),
            "data": {"num_rows": 2, "num_cols": 2, "table_cells": [
                cell(0, 0, "A", false), cell(0, 1, "B", false), rich, cell(1, 1, "x", false)]}
        }]
    })
}

#[tokio::test]
async fn rich_cells_footnotes_and_list_repairs() {
    let expected = [
        "| A          | B   |\n|------------|-----|\n| cell  text | x   |",
        "Note\\_1",
        "- orphan one\n- orphan two",
        "1. a\n2. b",
    ]
    .join("\n\n");
    assert_eq!(load_markdown(structure_document()).await, expected);
}

#[tokio::test]
async fn empty_and_invalid_documents() {
    assert_eq!(load_markdown(json!({"name": "empty"})).await, "");
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/convert/source"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "document": {"json_content": {"name": "a", "version": "1.99.0"}}, "status": "success", "errors": []
        })))
        .mount(&server)
        .await;
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    let loader = DoclingLoader::new(
        ["https://example.com/a.pdf"],
        DoclingExportType::Markdown,
        config,
        None,
    )
    .unwrap();
    assert!(loader.load().await.is_err());
}
