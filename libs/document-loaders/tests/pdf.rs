//! PDF loading, with the `pdf` feature.

#![cfg(feature = "pdf")]
#![allow(clippy::unwrap_used)]

use langchain_document_loaders::{DocumentLoader, Error, Limits, PdfLoader};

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

#[test]
fn pages_become_documents() {
    let pdf = make_pdf(&["Hello page one", "Second page"]);
    let docs = PdfLoader::from_bytes(pdf).with_source_name("doc.pdf").load().unwrap();
    assert_eq!(docs.len(), 2);
    assert_eq!(docs[0].page_content, "Hello page one");
    assert_eq!(docs[1].page_content, "Second page");
    assert_eq!(docs[1].metadata["page"], 2);
    assert_eq!(docs[1].metadata["total_pages"], 2);
    assert_eq!(docs[0].metadata["source"], "doc.pdf");
}

#[test]
fn page_limit() {
    let pdf = make_pdf(&["a", "b", "c"]);
    let limits = Limits::default().with_max_pages(2);
    let error = PdfLoader::from_bytes(pdf).with_limits(limits).load().unwrap_err();
    assert!(matches!(error, Error::LimitExceeded(_)), "{error}");
}

#[test]
fn malformed_input_is_an_error() {
    for input in
        [b"not a pdf".to_vec(), b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog".to_vec(), Vec::new()]
    {
        let error = PdfLoader::from_bytes(input).load().unwrap_err();
        assert!(matches!(error, Error::Parse { format: "pdf", .. }), "{error}");
    }
    // Lenient parsing may recover truncated files; every prefix must load or fail cleanly.
    let pdf = make_pdf(&["Recoverable text"]);
    for len in (0..pdf.len()).step_by(7) {
        match PdfLoader::from_bytes(pdf[..len].to_vec()).load() {
            Ok(_) | Err(Error::Parse { .. }) => {}
            Err(other) => panic!("unexpected error at {len}: {other}"),
        }
    }
}

#[test]
fn directory_loads_pdf() {
    let dir = std::env::temp_dir().join(format!("lc-doc-loaders-pdf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("a.pdf"), make_pdf(&["From dir"])).unwrap();
    let docs = langchain_document_loaders::DirectoryLoader::new(&dir).load();
    let _ = std::fs::remove_dir_all(&dir);
    let docs = docs.unwrap();
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0].page_content, "From dir");
}
