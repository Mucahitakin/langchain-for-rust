//! DOCX, PPTX and EPUB loading, with the `docx`, `pptx` and `epub` features. Fixtures are built
//! in memory with the `zip` writer.

#![cfg(any(feature = "docx", feature = "pptx", feature = "epub"))]
#![allow(clippy::unwrap_used)]

use std::io::{Cursor, Write};

use langchain_document_loaders::{DocumentLoader, Error, Limits};
use serde_json::json;
use zip::CompressionMethod;
use zip::write::{SimpleFileOptions, ZipWriter};

/// Builds a ZIP archive from (name, contents) pairs, in the given order, with Deflate.
fn make_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    for (name, contents) in entries {
        writer.start_file(*name, options).unwrap();
        writer.write_all(contents).unwrap();
    }
    writer.finish().unwrap().into_inner()
}

fn is_parse(error: &Error) -> bool {
    matches!(error, Error::Parse { .. })
}

fn is_limit(error: &Error) -> bool {
    matches!(error, Error::LimitExceeded(_))
}

#[cfg(feature = "docx")]
mod docx {
    use langchain_document_loaders::DocxLoader;

    use super::*;

    const RELS: &str = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
</Relationships>"#;

    const CORE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/">
  <dc:title>My   Report</dc:title><dc:creator>Ada Lovelace</dc:creator>
</cp:coreProperties>"#;

    fn document(body: &str) -> String {
        format!(
            r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"><w:body>{body}</w:body></w:document>"#
        )
    }

    const BODY: &str = concat!(
        r#"<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Title &amp; More</w:t></w:r></w:p>"#,
        r#"<w:p><w:r><w:t xml:space="preserve">Hello </w:t></w:r><w:r><w:t>world</w:t></w:r><w:r><w:tab/><w:t>tabbed</w:t></w:r></w:p>"#,
        r#"<w:p></w:p><w:p/>"#,
        r#"<w:p><w:del><w:r><w:delText>gone</w:delText></w:r></w:del><w:r><w:instrText>PAGE</w:instrText></w:r><w:r><w:t>kept&#x2019;s</w:t></w:r></w:p>"#,
        r#"<w:tbl><w:tr><w:tc><w:p><w:r><w:t>A1</w:t></w:r></w:p><w:p><w:r><w:t>more</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>B1</w:t></w:r></w:p></w:tc></w:tr>"#,
        r#"<w:tr><w:tc><w:p/></w:tc><w:tc><w:p><w:r><w:t>B2</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"#,
        r#"<w:p><w:r><w:t>Line</w:t><w:br/><w:t>break</w:t></w:r></w:p>"#,
        r#"<mc:AlternateContent><mc:Choice Requires="wps"><w:p><w:r><w:t>Choice</w:t></w:r></w:p></mc:Choice>"#,
        r#"<mc:Fallback><w:p><w:r><w:t>Fallback</w:t></w:r></w:p></mc:Fallback></mc:AlternateContent>"#,
    );

    fn docx(body: &str) -> Vec<u8> {
        let document = document(body);
        make_zip(&[
            ("_rels/.rels", RELS.as_bytes()),
            ("word/document.xml", document.as_bytes()),
            ("docProps/core.xml", CORE.as_bytes()),
        ])
    }

    #[test]
    fn paragraphs_tables_and_metadata() {
        let docs = DocxLoader::from_bytes(docx(BODY)).with_source_name("r.docx").load().unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(
            docs[0].page_content,
            "Title & More\nHello world\ttabbed\n\nkept\u{2019}s\nA1 more\tB1\n\tB2\nLine\nbreak\nChoice"
        );
        assert_eq!(docs[0].metadata["source"], json!("r.docx"));
        assert_eq!(docs[0].metadata["title"], json!("My Report"));
        assert_eq!(docs[0].metadata["author"], json!("Ada Lovelace"));
    }

    #[test]
    fn without_relationships_or_properties() {
        let document = document(r"<w:p><w:r><w:t>Only text</w:t></w:r></w:p>");
        let data = make_zip(&[("word/document.xml", document.as_bytes())]);
        let docs = DocxLoader::from_bytes(data).load().unwrap();
        assert_eq!(docs[0].page_content, "Only text");
        assert_eq!(docs[0].metadata["source"], json!("<bytes>"));
        assert!(!docs[0].metadata.contains_key("title"));
        assert!(!docs[0].metadata.contains_key("author"));
    }

    #[test]
    fn entities_are_not_expanded() {
        let document = format!(
            "<!DOCTYPE w:document [<!ENTITY a \"aaaaaaaaaa\"><!ENTITY b \"&a;&a;&a;&a;\">]>{}",
            document(r"<w:p><w:r><w:t>x&b;y&nbsp;z</w:t></w:r></w:p>")
        );
        let data = make_zip(&[("word/document.xml", document.as_bytes())]);
        let docs = DocxLoader::from_bytes(data).load().unwrap();
        assert_eq!(docs[0].page_content, "xyz");
    }

    #[test]
    fn malformed_input() {
        let error = DocxLoader::from_bytes(b"not a zip file".to_vec()).load().unwrap_err();
        assert!(is_parse(&error), "{error}");

        let missing = make_zip(&[("word/other.xml", b"<x/>")]);
        let error = DocxLoader::from_bytes(missing).load().unwrap_err();
        assert!(is_parse(&error), "{error}");

        for broken in [
            "<w:document><w:body><w:p></w:body></w:document>",
            "<w:document><w:body>",
            "<w:document><w:t>&#0;</w:t></w:document>",
        ] {
            let data = make_zip(&[("word/document.xml", broken.as_bytes())]);
            let error = DocxLoader::from_bytes(data).load().unwrap_err();
            assert!(is_parse(&error), "{broken}: {error}");
        }

        let invalid_utf8 = make_zip(&[("word/document.xml", b"<w:t>\xff\xfe\xfd</w:t>")]);
        let error = DocxLoader::from_bytes(invalid_utf8).load().unwrap_err();
        assert!(is_parse(&error), "{error}");
    }

    #[test]
    fn utf16_part() {
        let text = document(r"<w:p><w:r><w:t>wide</w:t></w:r></w:p>");
        let mut data = vec![0xFF, 0xFE];
        data.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
        let docs =
            DocxLoader::from_bytes(make_zip(&[("word/document.xml", &data)])).load().unwrap();
        assert_eq!(docs[0].page_content, "wide");
    }

    #[test]
    fn decompression_bomb_is_rejected() {
        // About 1 MiB of text compresses to a few KiB.
        let body = format!("<w:p><w:r><w:t>{}</w:t></w:r></w:p>", "a".repeat(1 << 20));
        let data = docx(&body);
        assert!(data.len() < 64 * 1024);
        let limits = Limits::default().with_max_decompressed_bytes(64 * 1024);
        let error = DocxLoader::from_bytes(data.clone()).with_limits(limits).load().unwrap_err();
        assert!(is_limit(&error), "{error}");
        // The default limits accept it.
        assert_eq!(DocxLoader::from_bytes(data).load().unwrap()[0].page_content.len(), 1 << 20);
    }

    #[test]
    fn total_decompressed_bytes_are_bounded() {
        let body = format!("<w:p><w:r><w:t>{}</w:t></w:r></w:p>", "a".repeat(40_000));
        // The relationships part and the document fit, the core properties do not.
        let limit = (RELS.len() + document(&body).len() + 10) as u64;
        let limits = Limits::default().with_max_archive_bytes(limit);
        let error = DocxLoader::from_bytes(docx(&body)).with_limits(limits).load().unwrap_err();
        assert!(is_limit(&error), "{error}");
    }

    #[test]
    fn too_many_entries() {
        let document = document("");
        let names: Vec<String> = (0..20).map(|i| format!("junk/{i}.bin")).collect();
        let mut entries: Vec<(&str, &[u8])> =
            names.iter().map(|n| (n.as_str(), &b"x"[..])).collect();
        entries.push(("word/document.xml", document.as_bytes()));
        let data = make_zip(&entries);
        let limits = Limits::default().with_max_archive_entries(10);
        let error = DocxLoader::from_bytes(data.clone()).with_limits(limits).load().unwrap_err();
        assert!(is_limit(&error), "{error}");
        assert!(DocxLoader::from_bytes(data).load().is_ok());
    }

    #[test]
    fn xml_depth_is_bounded() {
        let deep = format!("<w:document>{}{}</w:document>", "<a>".repeat(300), "</a>".repeat(300));
        let data = make_zip(&[("word/document.xml", deep.as_bytes())]);
        let error = DocxLoader::from_bytes(data.clone()).load().unwrap_err();
        assert!(is_limit(&error), "{error}");
        let limits = Limits::default().with_max_xml_depth(400);
        assert!(DocxLoader::from_bytes(data).with_limits(limits).load().is_ok());
    }

    #[test]
    fn external_or_escaping_relationship_falls_back() {
        let rels = r#"<Relationships><Relationship Type="x/officeDocument" Target="../../etc/passwd"/></Relationships>"#;
        let document = document(r"<w:p><w:r><w:t>safe</w:t></w:r></w:p>");
        let data = make_zip(&[
            ("_rels/.rels", rels.as_bytes()),
            ("word/document.xml", document.as_bytes()),
        ]);
        assert_eq!(DocxLoader::from_bytes(data).load().unwrap()[0].page_content, "safe");
    }
}

#[cfg(feature = "pptx")]
mod pptx {
    use langchain_document_loaders::{PptxLoader, PptxMode};

    use super::*;

    fn slide(paragraphs: &[&str]) -> String {
        let body: String = paragraphs
            .iter()
            .map(|text| format!("<a:p><a:r><a:t>{text}</a:t></a:r></a:p>"))
            .collect();
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?><p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody>{body}</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#
        )
    }

    fn deck() -> Vec<u8> {
        let one = slide(&["One", "Bullet"]);
        let two = slide(&["Two"]).replace(
            "</p:spTree>",
            "<p:graphicFrame><a:tbl><a:tr><a:tc><a:txBody><a:p><a:r><a:t>c1</a:t></a:r></a:p></a:txBody></a:tc><a:tc><a:txBody><a:p><a:r><a:t>c2</a:t></a:r></a:p></a:txBody></a:tc></a:tr></a:tbl></p:graphicFrame></p:spTree>",
        );
        let three = slide(&[]);
        let ten = slide(&["Ten"]);
        let rels = r#"<Relationships><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/notesSlide7.xml"/></Relationships>"#;
        let notes = r#"<p:notes xmlns:a="a" xmlns:p="p"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Speaker note</a:t></a:r></a:p></p:txBody></p:sp><p:sp><p:txBody><a:p><a:fld type="slidenum"><a:t>1</a:t></a:fld></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:notes>"#;
        make_zip(&[
            ("ppt/slides/slide10.xml", ten.as_bytes()),
            ("ppt/slides/slide2.xml", two.as_bytes()),
            ("ppt/slideLayouts/slideLayout1.xml", slide(&["Layout"]).as_bytes()),
            ("ppt/slides/slide1.xml", one.as_bytes()),
            ("ppt/slides/slide3.xml", three.as_bytes()),
            ("ppt/slides/_rels/slide1.xml.rels", rels.as_bytes()),
            ("ppt/notesSlides/notesSlide7.xml", notes.as_bytes()),
        ])
    }

    #[test]
    fn whole_deck_in_numeric_order() {
        let docs = PptxLoader::from_bytes(deck()).load().unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].page_content, "One\nBullet\n\nTwo\nc1\tc2\n\nTen");
        assert_eq!(docs[0].metadata["total_slides"], json!(4));
        assert_eq!(docs[0].metadata["source"], json!("<bytes>"));
    }

    #[test]
    fn one_document_per_slide() {
        let docs = PptxLoader::from_bytes(deck()).split_slides().load().unwrap();
        let texts: Vec<&str> = docs.iter().map(|d| d.page_content.as_str()).collect();
        assert_eq!(texts, ["One\nBullet", "Two\nc1\tc2", "", "Ten"]);
        for (index, doc) in docs.iter().enumerate() {
            assert_eq!(doc.metadata["slide"], json!(index + 1));
            assert_eq!(doc.metadata["total_slides"], json!(4));
        }
    }

    #[test]
    fn speaker_notes() {
        let docs = PptxLoader::from_bytes(deck())
            .with_mode(PptxMode::Slides)
            .with_notes(true)
            .load()
            .unwrap();
        assert_eq!(docs[0].page_content, "One\nBullet\n\nSpeaker note");
        assert_eq!(docs[1].page_content, "Two\nc1\tc2");
    }

    #[test]
    fn slide_documents_are_bounded() {
        let limits = Limits::default().with_max_documents(3);
        let error =
            PptxLoader::from_bytes(deck()).split_slides().with_limits(limits).load().unwrap_err();
        assert!(is_limit(&error), "{error}");
        // The whole deck is one document.
        assert!(PptxLoader::from_bytes(deck()).with_limits(limits).load().is_ok());
    }

    #[test]
    fn malformed_slide() {
        let data = make_zip(&[("ppt/slides/slide1.xml", b"<p:sld><a:p></p:sld>")]);
        let error = PptxLoader::from_bytes(data).load().unwrap_err();
        assert!(is_parse(&error), "{error}");
        let error = PptxLoader::from_bytes(b"PK\x03\x04garbage".to_vec()).load().unwrap_err();
        assert!(is_parse(&error), "{error}");
    }

    #[test]
    fn empty_deck() {
        let data = make_zip(&[("ppt/presentation.xml", b"<p:presentation/>")]);
        let docs = PptxLoader::from_bytes(data).load().unwrap();
        assert_eq!(docs[0].page_content, "");
        assert_eq!(docs[0].metadata["total_slides"], json!(0));
    }
}

#[cfg(feature = "epub")]
mod epub {
    use langchain_document_loaders::{EpubLoader, EpubMode};

    use super::*;

    const CONTAINER: &str = r#"<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>
</container>"#;

    fn package(chapter_one_href: &str) -> String {
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>The Book</dc:title><dc:creator>Jane Doe</dc:creator><dc:creator>Second Author</dc:creator>
  </metadata>
  <manifest>
    <item id="c1" href="{chapter_one_href}" media-type="application/xhtml+xml"/>
    <item id="cover" href="cover.xhtml" media-type="application/xhtml+xml"/>
    <item id="c2" href="text/ch%202.xhtml" media-type="application/xhtml+xml"/>
    <item id="img" href="images/a.png" media-type="image/png"/>
  </manifest>
  <spine><itemref idref="cover"/><itemref idref="c2"/><itemref idref="c1"/><itemref idref="img"/><itemref idref="unknown"/></spine>
</package>"#
        )
    }

    const CHAPTER_ONE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Chapter One</title></head>
<body><h1>One</h1><p>First &amp; best.</p><script>ignored()</script></body></html>"#;

    const CHAPTER_TWO: &str =
        r"<html><head><title>Two</title></head><body><p>Second&nbsp;chapter.</p></body></html>";

    const COVER: &str = r#"<html><body><img src="../images/a.png"/></body></html>"#;

    fn book(chapter_one_href: &str) -> Vec<u8> {
        let package = package(chapter_one_href);
        make_zip(&[
            ("mimetype", b"application/epub+zip"),
            ("META-INF/container.xml", CONTAINER.as_bytes()),
            ("OEBPS/text/ch1.xhtml", CHAPTER_ONE.as_bytes()),
            ("OEBPS/content.opf", package.as_bytes()),
            ("OEBPS/cover.xhtml", COVER.as_bytes()),
            ("OEBPS/text/ch 2.xhtml", CHAPTER_TWO.as_bytes()),
            ("OEBPS/images/a.png", b"\x89PNG"),
        ])
    }

    #[test]
    fn chapters_in_spine_order() {
        let docs = EpubLoader::from_bytes(book("text/ch1.xhtml"))
            .with_source_name("book.epub")
            .load()
            .unwrap();
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].page_content, "Second chapter.");
        assert_eq!(docs[0].metadata["chapter"], json!(2));
        assert_eq!(docs[0].metadata["chapter_title"], json!("Two"));
        assert_eq!(docs[1].page_content, "One\n\nFirst & best.");
        assert_eq!(docs[1].metadata["chapter"], json!(3));
        assert_eq!(docs[1].metadata["chapter_title"], json!("Chapter One"));
        for doc in &docs {
            assert_eq!(doc.metadata["source"], json!("book.epub"));
            assert_eq!(doc.metadata["title"], json!("The Book"));
            assert_eq!(doc.metadata["author"], json!("Jane Doe"));
        }
    }

    #[test]
    fn whole_book() {
        let docs = EpubLoader::from_bytes(book("text/ch1.xhtml"))
            .with_mode(EpubMode::Whole)
            .load()
            .unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].page_content, "Second chapter.\n\nOne\n\nFirst & best.");
        assert_eq!(docs[0].metadata["title"], json!("The Book"));
        assert!(!docs[0].metadata.contains_key("chapter"));
    }

    #[test]
    fn path_escape_is_rejected() {
        for href in
            ["../../evil.xhtml", "../../../../Windows/win.ini", "http://example.com/x.xhtml"]
        {
            let error = EpubLoader::from_bytes(book(href)).load().unwrap_err();
            assert!(is_parse(&error), "{href}: {error}");
            assert!(error.to_string().contains("leaves the archive"), "{error}");
        }
        // An absolute path is relative to the archive root, never to the file system.
        let error = EpubLoader::from_bytes(book("/etc/passwd")).load().unwrap_err();
        assert!(error.to_string().contains("missing chapter etc/passwd"), "{error}");
    }

    #[test]
    fn package_path_escape_is_rejected() {
        let container = CONTAINER.replace("OEBPS/content.opf", "../content.opf");
        let data = make_zip(&[("META-INF/container.xml", container.as_bytes())]);
        let error = EpubLoader::from_bytes(data).load().unwrap_err();
        assert!(is_parse(&error), "{error}");
    }

    #[test]
    fn malformed_books() {
        let no_container = make_zip(&[("OEBPS/content.opf", b"<package/>")]);
        assert!(is_parse(&EpubLoader::from_bytes(no_container).load().unwrap_err()));

        let no_rootfile = make_zip(&[("META-INF/container.xml", b"<container/>")]);
        assert!(is_parse(&EpubLoader::from_bytes(no_rootfile).load().unwrap_err()));

        let broken_package = make_zip(&[
            ("META-INF/container.xml", CONTAINER.as_bytes()),
            ("OEBPS/content.opf", b"<package><manifest></package>"),
        ]);
        assert!(is_parse(&EpubLoader::from_bytes(broken_package).load().unwrap_err()));

        let missing_chapter = make_zip(&[
            ("META-INF/container.xml", CONTAINER.as_bytes()),
            ("OEBPS/content.opf", package("text/nope.xhtml").as_bytes()),
        ]);
        assert!(is_parse(&EpubLoader::from_bytes(missing_chapter).load().unwrap_err()));
    }

    #[test]
    fn chapter_bomb_is_rejected() {
        let package = package("text/big.xhtml");
        let big = format!("<html><body><p>{}</p></body></html>", "a".repeat(1 << 20));
        let data = make_zip(&[
            ("META-INF/container.xml", CONTAINER.as_bytes()),
            ("OEBPS/content.opf", package.as_bytes()),
            ("OEBPS/cover.xhtml", COVER.as_bytes()),
            ("OEBPS/text/ch 2.xhtml", CHAPTER_TWO.as_bytes()),
            ("OEBPS/text/big.xhtml", big.as_bytes()),
        ]);
        let limits = Limits::default().with_max_decompressed_bytes(100_000);
        let error = EpubLoader::from_bytes(data).with_limits(limits).load().unwrap_err();
        assert!(is_limit(&error), "{error}");
    }

    #[test]
    fn chapter_documents_are_bounded() {
        let limits = Limits::default().with_max_documents(1);
        let error =
            EpubLoader::from_bytes(book("text/ch1.xhtml")).with_limits(limits).load().unwrap_err();
        assert!(is_limit(&error), "{error}");
        assert!(
            EpubLoader::from_bytes(book("text/ch1.xhtml"))
                .whole_book()
                .with_limits(limits)
                .load()
                .is_ok()
        );
    }
}

#[cfg(all(feature = "docx", feature = "pptx", feature = "epub"))]
#[test]
fn directory_loader_uses_office_loaders() {
    use langchain_document_loaders::DirectoryLoader;

    let root = std::env::temp_dir().join(format!("lc-doc-loaders-office-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let document =
        r#"<w:document><w:body><w:p><w:r><w:t>docx text</w:t></w:r></w:p></w:body></w:document>"#;
    std::fs::write(root.join("a.docx"), make_zip(&[("word/document.xml", document.as_bytes())]))
        .unwrap();
    let slide = r#"<p:sld><a:p><a:r><a:t>pptx text</a:t></a:r></a:p></p:sld>"#;
    std::fs::write(root.join("b.PPTX"), make_zip(&[("ppt/slides/slide1.xml", slide.as_bytes())]))
        .unwrap();
    let docs = DirectoryLoader::new(&root).load();
    let _ = std::fs::remove_dir_all(&root);
    let texts: Vec<String> = docs.unwrap().into_iter().map(|d| d.page_content).collect();
    assert_eq!(texts, ["docx text", "pptx text"]);
}
