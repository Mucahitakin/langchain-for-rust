//! Reading PDF files, with the `pdf` feature.

#![cfg(feature = "pdf")]
#![allow(clippy::unwrap_used)]

mod common;

use std::sync::Arc;

use common::*;
use deepagents::backends::FilesystemBackend;
use deepagents::*;
use serde_json::json;

/// Builds a minimal PDF with one page per text, using the built-in Helvetica font.
fn make_pdf(pages: &[&str]) -> Vec<u8> {
    let page_count = pages.len();
    // Object numbers: 1 catalog, 2 pages, 3 font, then (page, content) pairs.
    let mut objects: Vec<String> = Vec::new();
    objects.push("<< /Type /Catalog /Pages 2 0 R >>".to_owned());
    let kids: Vec<String> = (0..page_count).map(|i| format!("{} 0 R", 4 + 2 * i)).collect();
    objects.push(format!("<< /Type /Pages /Kids [{}] /Count {page_count} >>", kids.join(" ")));
    objects.push(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_owned(),
    );
    for (i, text) in pages.iter().enumerate() {
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << /F1 3 0 R >> >> /Contents {} 0 R >>",
            5 + 2 * i
        ));
        let stream = format!("BT /F1 24 Tf 72 700 Td ({text}) Tj ET");
        objects.push(format!("<< /Length {} >>\nstream\n{stream}\nendstream", stream.len()));
    }
    let mut out = String::from("%PDF-1.4\n");
    let mut offsets = Vec::new();
    for (i, object) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.push_str(&format!("{} 0 obj\n{object}\nendobj\n", i + 1));
    }
    let xref = out.len();
    out.push_str(&format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1));
    for offset in offsets {
        out.push_str(&format!("{offset:010} 00000 n \n"));
    }
    out.push_str(&format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
        objects.len() + 1
    ));
    out.into_bytes()
}

#[tokio::test]
async fn read_file_reads_the_text_of_pdf_pages() {
    let dir = TempDir::new();
    std::fs::write(dir.0.join("report.pdf"), make_pdf(&["First page", "Second page"])).unwrap();
    std::fs::write(dir.0.join("broken.pdf"), "%PDF-1.4 nothing").unwrap();
    let model = fake(vec![
        calls(&[
            ("read_file", json!({"file_path": "/report.pdf"})),
            ("read_file", json!({"file_path": "/broken.pdf"})),
        ]),
        says("read"),
    ]);
    let agent = create_deep_agent(model)
        .without_general_purpose()
        .backend(Arc::new(FilesystemBackend::new(&dir.0).unwrap()))
        .build()
        .unwrap();
    let outcome = agent.run("read").await.unwrap();
    let results = results(outcome.messages());
    assert!(results[0].contains("--- page 2 ---"), "{results:?}");
    assert!(results[0].contains("First page") && results[0].contains("Second page"));
    assert!(results[1].starts_with("! "), "{results:?}");
}
