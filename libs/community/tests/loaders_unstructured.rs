//! The Unstructured partition API loader against a local server.

#![cfg(feature = "unstructured")]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_community::document_loaders::UnstructuredLoader;
use langchain_core::BaseLoader;
use serde_json::json;
use wiremock::matchers::{body_string_contains, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[tokio::test]
async fn partitions_files_through_the_api() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/general/v0/general"))
        .and(header("unstructured-api-key", "k"))
        .and(body_string_contains("name=\"files\"; filename=\""))
        .and(body_string_contains("name=\"strategy\"\r\n\r\nhi_res"))
        .and(body_string_contains("name=\"languages[]\"\r\n\r\neng"))
        .and(body_string_contains("name=\"languages[]\"\r\n\r\ndeu"))
        .and(body_string_contains("name=\"coordinates\"\r\n\r\nfalse"))
        .and(body_string_contains("name=\"split_pdf_concurrency_level\"\r\n\r\n5"))
        .and(body_string_contains("name=\"output_format\"\r\n\r\napplication/json"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([
            {"type": "Title", "element_id": "e1", "text": "Hello",
             "metadata": {"filename": "a.txt", "page_number": 1}},
            {"type": "NarrativeText", "element_id": "e2", "text": "World", "metadata": {}}
        ])))
        .mount(&server)
        .await;
    let dir = std::env::temp_dir().join(format!("unstructured-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("a.txt");
    std::fs::write(&file, "Hello\n\nWorld").unwrap();
    let loader = UnstructuredLoader::new([&file], Some(&"k".into()), Some(&server.uri()))
        .unwrap()
        .with_kwarg("strategy", json!("hi_res"))
        .with_kwarg("languages", json!(["eng", "deu"]))
        .with_post_processor(Arc::new(|t: String| t.to_uppercase()));
    let documents = loader.load().await.unwrap();
    assert_eq!(documents.len(), 2);
    assert_eq!(documents[0].page_content, "HELLO");
    let source = file.display().to_string();
    assert_eq!(documents[0].metadata["source"], json!(source));
    assert_eq!(documents[0].metadata["category"], "Title");
    assert_eq!(documents[0].metadata["element_id"], "e1");
    assert_eq!(documents[0].metadata["page_number"], 1);
    assert_eq!(documents[1].metadata["category"], "NarrativeText");
    let first = server.received_requests().await.unwrap()[0].body.clone();
    assert!(String::from_utf8_lossy(&first).contains("content-type: text/plain"));

    let loader =
        UnstructuredLoader::from_bytes([b"x".to_vec()], Some(&"k".into()), Some(&server.uri()))
            .unwrap()
            .with_kwarg("strategy", json!("hi_res"))
            .with_kwarg("languages", json!(["eng", "deu"]));
    let documents = loader.load().await.unwrap();
    assert!(documents[0].metadata.get("source").is_none());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Matches bodies (binary ones too) that contain `needle`.
fn bytes_contain(needle: String) -> impl Fn(&wiremock::Request) -> bool {
    move |request| request.body.windows(needle.len()).any(|w| w == needle.as_bytes())
}

/// A PDF of `pages` empty pages.
fn pdf(pages: usize) -> Vec<u8> {
    use lopdf::{Document, Object, dictionary};
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let kids: Vec<Object> = (0..pages)
        .map(|_| {
            doc.add_object(dictionary! {
                "Type" => "Page",
                "Parent" => pages_id,
                "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()],
            })
            .into()
        })
        .collect();
    doc.objects.insert(
        pages_id,
        Object::Dictionary(
            dictionary! {"Type" => "Pages", "Kids" => kids, "Count" => pages as i64},
        ),
    );
    let catalog = doc.add_object(dictionary! {"Type" => "Catalog", "Pages" => pages_id});
    doc.trailer.set("Root", catalog);
    let mut out = Vec::new();
    doc.save_to(&mut out).unwrap();
    out
}

#[tokio::test]
async fn splits_pdfs_into_page_batches() {
    let server = MockServer::start().await;
    for (page, text) in [("1", "first"), ("3", "second")] {
        Mock::given(method("POST"))
            .and(path("/general/v0/general"))
            .and(bytes_contain("name=\"split_pdf_page\"\r\n\r\nfalse".into()))
            .and(bytes_contain(format!("name=\"starting_page_number\"\r\n\r\n{page}\r\n")))
            .and(bytes_contain("content-type: application/pdf".into()))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"type": "Title", "element_id": text, "text": text, "metadata": {}}
            ])))
            .mount(&server)
            .await;
    }
    let loader = UnstructuredLoader::from_bytes([pdf(4)], None, Some(&server.uri())).unwrap();
    let documents = loader.load().await.unwrap();
    let texts: Vec<&str> = documents.iter().map(|d| d.page_content.as_str()).collect();
    assert_eq!(texts, ["first", "second"]);
    assert_eq!(server.received_requests().await.unwrap().len(), 2);

    // The temporary-file mode gives the same documents.
    let cache = std::env::temp_dir();
    let loader = UnstructuredLoader::from_bytes([pdf(4)], None, Some(&server.uri()))
        .unwrap()
        .with_kwarg("split_pdf_cache_tmp_data", json!(true))
        .with_kwarg("split_pdf_cache_tmp_data_dir", json!(cache.to_string_lossy()))
        .with_kwarg("split_pdf_concurrency_level", json!("not a number"));
    let documents = loader.load().await.unwrap();
    let texts: Vec<&str> = documents.iter().map(|d| d.page_content.as_str()).collect();
    assert_eq!(texts, ["first", "second"]);

    // A PDF that fits one batch is sent whole, as are other files.
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(bytes_contain("name=\"split_pdf_page\"\r\n\r\ntrue".into()))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .mount(&server)
        .await;
    let loader = UnstructuredLoader::from_bytes([pdf(2)], None, Some(&server.uri()))
        .unwrap()
        .with_kwarg("not_a_parameter", json!("dropped"));
    assert!(loader.load().await.unwrap().is_empty());
    let body =
        String::from_utf8_lossy(&server.received_requests().await.unwrap()[0].body).into_owned();
    assert!(!body.contains("not_a_parameter"));
}
