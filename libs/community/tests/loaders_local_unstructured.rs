//! Local Unstructured loaders (Excel, e-mail) and the Google Drive loader,
//! on files built in the test and a mocked Drive API.
#![allow(clippy::unwrap_used)]
#![cfg(all(
    feature = "unstructured-excel",
    feature = "unstructured-email",
    feature = "google-drive"
))]

use std::io::Write;
use std::sync::Arc;

use langchain_community::document_loaders::google_drive::{DriveSource, GoogleDriveLoader};
use langchain_community::document_loaders::unstructured_elements::UnstructuredMode;
use langchain_community::document_loaders::unstructured_email::{
    ContentSource, UnstructuredEmailLoader,
};
use langchain_community::document_loaders::unstructured_excel::UnstructuredExcelLoader;
use langchain_community::document_loaders::unstructured_nlp::set_spacy_pipeline;
use langchain_core::BaseLoader;
use langchain_http::HttpConfig;
use wiremock::matchers::{method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

/// A spaCy model whose tagger knows a list of verbs.
fn use_test_model() {
    let words = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/en_word_list_model");
    let model = langchain_text_splitters::SpacyPipeline::load(words).unwrap();
    set_spacy_pipeline(Some(Arc::new(model)));
}

fn temp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("lc-{}-{}-{name}", std::process::id(), fastrand::u64(..)))
}

/// A workbook with one sheet: a title row, a 2x3 table and a footer row.
fn xlsx() -> Vec<u8> {
    let files = [
        (
            "[Content_Types].xml",
            r#"<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>"#,
        ),
        (
            "_rels/.rels",
            r#"<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>"#,
        ),
        (
            "xl/workbook.xml",
            r#"<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Stanley" sheetId="1" r:id="rId1"/></sheets></workbook>"#,
        ),
        (
            "xl/_rels/workbook.xml.rels",
            r#"<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>"#,
        ),
        (
            "xl/worksheets/sheet1.xml",
            r#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row r="1"><c r="A1" t="inlineStr"><is><t>Stanley Cups</t></is></c></row>
<row r="2"><c r="A2" t="inlineStr"><is><t>Team</t></is></c><c r="B2" t="inlineStr"><is><t>Cups</t></is></c></row>
<row r="3"><c r="A3" t="inlineStr"><is><t>Blues &amp; Co</t></is></c><c r="B3"><v>1</v></c></row>
<row r="4"><c r="A4" t="inlineStr"><is><t>Kings</t></is></c><c r="B4"><v>2</v></c></row>
<row r="5"><c r="A5" t="inlineStr"><is><t>Total</t></is></c></row>
</sheetData></worksheet>"#,
        ),
    ];
    let mut out = std::io::Cursor::new(Vec::new());
    let mut zip = zip::ZipWriter::new(&mut out);
    for (name, body) in files {
        zip.start_file(name, zip::write::SimpleFileOptions::default()).unwrap();
        zip.write_all(body.as_bytes()).unwrap();
    }
    zip.finish().unwrap();
    out.into_inner()
}

#[tokio::test]
async fn excel_elements_and_single() {
    // No model is looked up or downloaded.
    use_test_model();
    let file = temp("cups.xlsx");
    std::fs::write(&file, xlsx()).unwrap();
    let docs =
        UnstructuredExcelLoader::new(&file, UnstructuredMode::Elements).load().await.unwrap();
    let cats: Vec<_> = docs.iter().map(|d| d.metadata["category"].as_str().unwrap()).collect();
    assert_eq!(cats, vec!["Title", "Table", "Title"]);
    assert_eq!(docs[1].page_content, "Team Cups Blues & Co 1 Kings 2");
    assert_eq!(
        docs[1].metadata["text_as_html"],
        "<table><tr><td>Team</td><td>Cups</td></tr><tr><td>Blues &amp; Co</td><td>1</td></tr><tr><td>Kings</td><td>2</td></tr></table>"
    );
    assert_eq!(docs[1].metadata["page_name"], "Stanley");
    assert_eq!(docs[1].metadata["page_number"], 1);
    assert_eq!(docs[1].metadata["filename"], file.file_name().unwrap().to_str().unwrap());
    let single =
        UnstructuredExcelLoader::new(&file, UnstructuredMode::Single).load().await.unwrap();
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].page_content, "Stanley Cups\n\nTeam Cups Blues & Co 1 Kings 2\n\nTotal");
    let whole = UnstructuredExcelLoader::new(&file, UnstructuredMode::Elements)
        .with_find_subtable(false)
        .load()
        .await
        .unwrap();
    assert_eq!(whole.len(), 1);
    assert!(
        whole[0].metadata["text_as_html"]
            .as_str()
            .unwrap()
            .contains("<tr><td>Stanley Cups</td><td/></tr>")
    );
    let _ = std::fs::remove_file(file);
}

const EML: &str = "From: Alice <alice@example.com>\r\nTo: bob@example.com, Carol <carol@example.com>\r\nSubject: Quarterly update\r\nMessage-ID: <abc@example.com>\r\nDate: Tue, 1 Oct 2024 10:00:00 +0000\r\nMIME-Version: 1.0\r\nContent-Type: multipart/alternative; boundary=\"b\"\r\n\r\n--b\r\nContent-Type: text/plain; charset=utf-8\r\n\r\nHello team\r\nThe numbers were reviewed yesterday by the board.\r\n--b\r\nContent-Type: text/html; charset=utf-8\r\n\r\n<html><body><h1>Update</h1><p>The numbers were reviewed yesterday by the board.</p><ul><li>One</li></ul></body></html>\r\n--b--\r\n";

#[tokio::test]
async fn email_html_and_plain() {
    use_test_model();
    let file = temp("mail.eml");
    std::fs::write(&file, EML).unwrap();
    let docs =
        UnstructuredEmailLoader::new(&file, UnstructuredMode::Elements).load().await.unwrap();
    let cats: Vec<_> = docs.iter().map(|d| d.metadata["category"].as_str().unwrap()).collect();
    assert_eq!(cats, vec!["Title", "NarrativeText", "ListItem"]);
    let m = &docs[0].metadata;
    assert_eq!(m["sent_from"], serde_json::json!(["Alice <alice@example.com>"]));
    assert_eq!(m["sent_to"], serde_json::json!(["bob@example.com", "Carol <carol@example.com>"]));
    assert_eq!(m["subject"], "Quarterly update");
    assert_eq!(m["email_message_id"], "abc@example.com");
    assert_eq!(m["filetype"], "message/rfc822");
    assert_eq!(m["last_modified"], "2024-10-01T10:00:00+00:00");
    assert_eq!(m["category_depth"], 0);
    assert_eq!(docs[1].metadata["parent_id"], m["element_id"]);
    assert_eq!(docs[2].metadata["category_depth"], 1);
    assert_eq!(docs[2].metadata["parent_id"], m["element_id"]);
    let plain = UnstructuredEmailLoader::new(&file, UnstructuredMode::Single)
        .with_content_source(ContentSource::Plain)
        .load()
        .await
        .unwrap();
    assert_eq!(
        plain[0].page_content,
        "Hello team\n\nThe numbers were reviewed yesterday by the board."
    );
    let _ = std::fs::remove_file(file);
}

#[tokio::test]
async fn drive_folder_sheet_and_doc() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/drive/v3/files"))
        .and(query_param("q", "'root1' in parents"))
        .and(query_param("pageSize", "1000"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"files": [
            {"id": "d1", "name": "Doc", "mimeType": "application/vnd.google-apps.document", "trashed": false},
            {"id": "s1", "name": "Sheet", "mimeType": "application/vnd.google-apps.spreadsheet", "trashed": false},
            {"id": "t1", "name": "Old", "mimeType": "application/vnd.google-apps.document", "trashed": true},
            {"id": "f2", "name": "Sub", "mimeType": "application/vnd.google-apps.folder"}
        ]})))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/drive/v3/files/d1"))
        .and(query_param("fields", "modifiedTime,name,webViewLink"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "name": "Doc", "modifiedTime": "2024-01-01T00:00:00Z", "webViewLink": "https://docs/d1"
        })))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/drive/v3/files/d1/export"))
        .and(query_param("mimeType", "text/plain"))
        .respond_with(ResponseTemplate::new(200).set_body_string("Doc text"))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v4/spreadsheets/s1"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "properties": {"title": "Book"},
            "sheets": [{"properties": {"sheetId": 7, "title": "Q1"}}]
        })))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v4/spreadsheets/s1/values/Q1"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "values": [["Name ", "Score"], [" Ann", "9 ", "extra"]]
        })))
        .mount(&server)
        .await;
    let config = || {
        let mut c = HttpConfig::new(server.uri());
        c.allow_insecure_http = true;
        c
    };
    let token: Arc<dyn langchain_http::TokenSource> = Arc::new(
        langchain_community::document_loaders::google_drive::GoogleCredentials::from_access_token(
            langchain_core::SecretString::new("t"),
        ),
    );
    let loader = GoogleDriveLoader::with_config(
        DriveSource::Folder("root1".into()),
        config(),
        config(),
        Some(token),
    )
    .unwrap();
    let docs = loader.load().await.unwrap();
    assert_eq!(docs.len(), 2);
    assert_eq!(docs[0].page_content, "Doc text");
    assert_eq!(docs[0].metadata["source"], "https://docs/d1");
    assert_eq!(docs[0].metadata["when"], "2024-01-01T00:00:00Z");
    assert_eq!(docs[1].page_content, "Name: Ann\nScore: 9\n: extra");
    assert_eq!(docs[1].metadata["source"], "https://docs.google.com/spreadsheets/d/s1/edit?gid=7");
    assert_eq!(docs[1].metadata["title"], "Book - Q1");
    assert_eq!(docs[1].metadata["row"], 1);
    assert!(
        GoogleDriveLoader::with_config(DriveSource::Files(vec![]), config(), config(), None)
            .is_err()
    );
    assert!(
        GoogleDriveLoader::with_config(
            DriveSource::Files(vec!["x".into()]),
            config(),
            config(),
            None
        )
        .unwrap()
        .with_file_types(&["pdf"])
        .is_err()
    );
}

/// A message with attachments, each a name, a content type and the content.
fn eml_with(attachments: &[(&str, &str, &[u8])]) -> String {
    let mut out = String::from(
        "From: a@example.com\r\nSubject: Files\r\nDate: Tue, 1 Oct 2024 10:00:00 +0000\r\n\
         MIME-Version: 1.0\r\nContent-Type: multipart/mixed; boundary=\"m\"\r\n\r\n--m\r\n\
         Content-Type: text/plain\r\n\r\nSee below\r\n",
    );
    for (name, kind, data) in attachments {
        out.push_str(&format!(
            "--m\r\nContent-Type: {kind}; name=\"{name}\"\r\nContent-Disposition: attachment; \
             filename=\"{name}\"\r\n"
        ));
        if *kind == "message/rfc822" {
            out.push_str(&format!("\r\n{}\r\n", std::str::from_utf8(data).unwrap()));
            continue;
        }
        let hex: String = data.iter().map(|b| format!("={b:02X}")).collect();
        let lines: Vec<&str> =
            hex.as_bytes().chunks(72).map(|line| std::str::from_utf8(line).unwrap()).collect();
        out.push_str("Content-Transfer-Encoding: quoted-printable\r\n\r\n");
        out.push_str(&lines.join("=\r\n"));
        out.push_str("\r\n");
    }
    out + "--m--\r\n"
}

#[tokio::test]
async fn email_attachments_of_every_type() {
    use_test_model();
    let file = temp("files.eml");
    let attachments: &[(&str, &str, &[u8])] = &[
        ("t.csv", "text/csv", b"a,b\n1,2\n"),
        ("t.tsv", "text/tab-separated-values", b"a\tb\n1\t2\n"),
        ("cups.xlsx", "application/octet-stream", &xlsx()),
        ("r.md", "text/markdown", b"# Head\n\n* item\n"),
        ("x.xml", "application/xml", b"<?xml version=\"1.0\"?><a><b>Leaf text</b></a>"),
        (
            "e.json",
            "application/json",
            b"[{\"type\": \"Title\", \"element_id\": \"x\", \"text\": \"Json\", \"metadata\": {}}]",
        ),
        ("inner.eml", "message/rfc822", EML.as_bytes()),
        // -- no partitioner, and one that is not installed --
        ("a.bin", "application/octet-stream", b"\x00\x01\x02\x03\xff\xfe"),
        ("p.pdf", "application/pdf", b"%PDF-1.7\n%%EOF\n"),
    ];
    std::fs::write(&file, eml_with(attachments)).unwrap();
    let docs =
        UnstructuredEmailLoader::new(&file, UnstructuredMode::Elements).load().await.unwrap();
    let name = file.file_name().unwrap().to_str().unwrap();
    let found: Vec<(&str, &str, &str)> = docs
        .iter()
        .map(|d| {
            let text = |key: &str| d.metadata[key].as_str().unwrap();
            (text("filename"), text("category"), d.page_content.as_str())
        })
        .collect();
    assert_eq!(
        found,
        vec![
            (name, "NarrativeText", "See below"),
            ("t.csv", "Table", "a b 1 2"),
            ("t.tsv", "Table", "a b 1 2"),
            ("cups.xlsx", "Title", "Stanley Cups"),
            ("cups.xlsx", "Table", "Team Cups Blues & Co 1 Kings 2"),
            ("cups.xlsx", "Title", "Total"),
            ("r.md", "Title", "Head"),
            ("r.md", "ListItem", "item"),
            ("x.xml", "Title", "Leaf text"),
            ("e.json", "Title", "Json"),
            ("inner.eml", "Title", "Update"),
            ("inner.eml", "NarrativeText", "The numbers were reviewed yesterday by the board."),
            ("inner.eml", "ListItem", "One"),
        ]
    );
    for doc in &docs[1..] {
        assert_eq!(doc.metadata["attached_to_filename"], name);
        assert_eq!(doc.metadata["last_modified"], "2024-10-01T10:00:00+00:00");
    }
    let _ = std::fs::remove_file(file);
}

#[tokio::test]
async fn an_attachment_that_cannot_be_read_fails_the_message() {
    use_test_model();
    let file = temp("broken.eml");
    std::fs::write(&file, eml_with(&[("x.xml", "application/xml", b"<?xml version=\"1.0\"?><a>")]))
        .unwrap();
    let error =
        UnstructuredEmailLoader::new(&file, UnstructuredMode::Elements).load().await.unwrap_err();
    assert!(error.to_string().contains("XMLSyntaxError"), "{error}");
    let docs = UnstructuredEmailLoader::new(&file, UnstructuredMode::Elements)
        .with_process_attachments(false)
        .load()
        .await
        .unwrap();
    assert_eq!(docs.len(), 1);
    let _ = std::fs::remove_file(file);
}
