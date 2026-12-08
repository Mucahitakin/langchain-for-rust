//! HTML splitters, with inputs and outputs from the upstream Python tests.

#![allow(clippy::unwrap_used)]
#![cfg(feature = "html")]

use langchain_core::Document;
use langchain_text_splitters::{
    HtmlHeaderTextSplitter, HtmlSectionSplitter, HtmlSemanticPreservingSplitter, KeepSeparator,
    RecursiveCharacterTextSplitter, SplitterConfig,
};

fn doc(content: &str, metadata: &[(&str, &str)]) -> Document {
    let mut document = Document::new(content);
    for (k, v) in metadata {
        document = document.with_metadata(*k, *v);
    }
    document
}

fn header_splitter(n: usize) -> HtmlHeaderTextSplitter {
    HtmlHeaderTextSplitter::new((1..=n).map(|i| (format!("h{i}"), format!("Header {i}")))).unwrap()
}

#[test]
fn html_header_simple_headers_and_paragraphs() {
    let html = r"
            <html>
                <body>
                    <h1>Introduction</h1>
                    <p>This is the introduction.</p>
                    <h2>Background</h2>
                    <p>Background information.</p>
                    <h1>Conclusion</h1>
                    <p>Final thoughts.</p>
                </body>
            </html>
            ";
    assert_eq!(
        header_splitter(2).split_text(html),
        [
            doc("Introduction", &[("Header 1", "Introduction")]),
            doc("This is the introduction.", &[("Header 1", "Introduction")]),
            doc("Background", &[("Header 1", "Introduction"), ("Header 2", "Background")]),
            doc(
                "Background information.",
                &[("Header 1", "Introduction"), ("Header 2", "Background")]
            ),
            doc("Conclusion", &[("Header 1", "Conclusion")]),
            doc("Final thoughts.", &[("Header 1", "Conclusion")]),
        ]
    );
}

#[test]
fn html_header_nested_headers() {
    let html = r"
            <html>
                <body>
                    <div>
                        <h1>Main Title</h1>
                        <div>
                            <h2>Subsection</h2>
                            <p>Details of subsection.</p>
                            <div>
                                <h3>Sub-subsection</h3>
                                <p>More details.</p>
                            </div>
                        </div>
                    </div>
                    <h1>Another Main Title</h1>
                    <p>Content under another main title.</p>
                </body>
            </html>
            ";
    let sub = [("Header 1", "Main Title"), ("Header 2", "Subsection")];
    let subsub =
        [("Header 1", "Main Title"), ("Header 2", "Subsection"), ("Header 3", "Sub-subsection")];
    assert_eq!(
        header_splitter(3).split_text(html),
        [
            doc("Main Title", &[("Header 1", "Main Title")]),
            doc("Subsection", &sub),
            doc("Details of subsection.", &sub),
            doc("Sub-subsection", &subsub),
            doc("More details.", &subsub),
            doc("Another Main Title", &[("Header 1", "Another Main Title")]),
            doc("Content under another main title.", &[("Header 1", "Another Main Title")]),
        ]
    );
}

#[test]
fn html_header_no_headers() {
    let html = r"
            <html>
                <body>
                    <p>Paragraph one.</p>
                    <p>Paragraph two.</p>
                    <div>
                        <p>Paragraph three.</p>
                    </div>
                </body>
            </html>
            ";
    assert_eq!(
        header_splitter(1).split_text(html),
        [doc("Paragraph one.  \nParagraph two.  \nParagraph three.", &[])]
    );
    let html = r"
            <html>
                <body>
                    <p>Just some random text without headers.</p>
                    <div>
                        <span>More text here.</span>
                    </div>
                </body>
            </html>
            ";
    assert_eq!(
        header_splitter(3).split_text(html),
        [doc("Just some random text without headers.  \nMore text here.", &[])]
    );
}

#[test]
fn html_header_same_level_and_empty_sections() {
    let html = r"
            <html>
                <body>
                    <h1>Chapter 1</h1>
                    <p>Content of chapter 1.</p>
                    <h1>Chapter 2</h1>
                    <p>Content of chapter 2.</p>
                    <h1>Chapter 3</h1>
                    <p>Content of chapter 3.</p>
                </body>
            </html>
            ";
    let mut expected = Vec::new();
    for n in 1..=3 {
        let chapter = format!("Chapter {n}");
        expected.push(doc(&chapter, &[("Header 1", &chapter)]));
        expected.push(doc(&format!("Content of chapter {n}."), &[("Header 1", &chapter)]));
    }
    assert_eq!(header_splitter(1).split_text(html), expected);

    let html = r"
            <html>
                <body>
                    <h1>Header 1</h1>
                    <h2>Header 2</h2>
                    <h1>Header 3</h1>
                </body>
            </html>
            ";
    assert_eq!(
        header_splitter(2).split_text(html),
        [
            doc("Header 1", &[("Header 1", "Header 1")]),
            doc("Header 2", &[("Header 1", "Header 1"), ("Header 2", "Header 2")]),
            doc("Header 3", &[("Header 1", "Header 3")]),
        ]
    );
}

const NESTED_HTML: &str = r"<!DOCTYPE html>
            <html>
            <body>
                <div>
                    <h1>Foo</h1>
                    <p>Some intro text about Foo.</p>
                    <div>
                        <h2>Bar main section</h2>
                        <p>Some intro text about Bar.</p>
                        <h3>Bar subsection 1</h3>
                        <p>Some text about the first subtopic of Bar.</p>
                        <h3>Bar subsection 2</h3>
                        <p>Some text about the second subtopic of Bar.</p>
                    </div>
                    <div>
                        <h2>Baz</h2>
                        <p>Some text about Baz</p>
                    </div>
                    <br>
                    <p>Some concluding text about Foo</p>
                </div>
            </body>
            </html>";

#[test]
fn html_header_additional_nested_case() {
    let bar = [("Header 1", "Foo"), ("Header 2", "Bar main section")];
    let sub1 =
        [("Header 1", "Foo"), ("Header 2", "Bar main section"), ("Header 3", "Bar subsection 1")];
    let sub2 =
        [("Header 1", "Foo"), ("Header 2", "Bar main section"), ("Header 3", "Bar subsection 2")];
    assert_eq!(
        header_splitter(3).split_text(NESTED_HTML),
        [
            doc("Foo", &[("Header 1", "Foo")]),
            doc("Some intro text about Foo.", &[("Header 1", "Foo")]),
            doc("Bar main section", &bar),
            doc("Some intro text about Bar.", &bar),
            doc("Bar subsection 1", &sub1),
            doc("Some text about the first subtopic of Bar.", &sub1),
            doc("Bar subsection 2", &sub2),
            doc("Some text about the second subtopic of Bar.", &sub2),
            doc("Baz", &[("Header 1", "Foo"), ("Header 2", "Baz")]),
            doc("Some text about Baz  \nSome concluding text about Foo", &[("Header 1", "Foo")]),
        ]
    );
}

#[test]
fn html_header_return_each_element_and_file() {
    let splitter = header_splitter(1).with_return_each_element(true);
    let html = "<body><h1>T</h1><p>a</p><p>b</p></body>";
    assert_eq!(
        splitter.split_text(html),
        [
            doc("T", &[("Header 1", "T")]),
            doc("a", &[("Header 1", "T")]),
            doc("b", &[("Header 1", "T")])
        ]
    );
    let dir = std::env::temp_dir().join(format!("lc-html-split-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("page.html");
    std::fs::write(&path, html).unwrap();
    assert_eq!(splitter.split_text_from_file(&path).unwrap().len(), 3);
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(HtmlHeaderTextSplitter::new([("header", "x")]).is_err());
}

fn section_splitter() -> HtmlSectionSplitter {
    HtmlSectionSplitter::new([("h1", "Header 1"), ("h2", "Header 2")])
}

const BAR_SECTION: &str = "Bar main section \n Some intro text about Bar. \n \
    Bar subsection 1 \n Some text about the first subtopic of Bar. \n \
    Bar subsection 2 \n Some text about the second subtopic of Bar.";

#[test]
fn section_aware_happy_path_splitting_based_on_header_1_2() {
    let docs = section_splitter().split_text(NESTED_HTML).unwrap();
    assert_eq!(docs.len(), 3);
    assert_eq!(docs[0].metadata["Header 1"], "Foo");
    assert_eq!(docs[0].page_content, "Foo \n Some intro text about Foo.");
    assert_eq!(docs[1].page_content, BAR_SECTION);
    assert_eq!(docs[1].metadata["Header 2"], "Bar main section");
    assert_eq!(
        docs[2].page_content,
        "Baz \n Some text about Baz \n \n \n Some concluding text about Foo"
    );
    assert_eq!(docs[2].metadata["Header 2"], "Baz");
}

#[test]
fn happy_path_splitting_based_on_header_with_font_size() {
    for (span, first) in [
        ("<span style=\"font-size: 22px\">Foo</span>", "Foo \n Some intro text about Foo."),
        ("<span style=\"font-size: 22px\">\nFoo </span>", "Foo  \n Some intro text about Foo."),
    ] {
        let html = NESTED_HTML.replace("<h1>Foo</h1>", span);
        let docs = section_splitter().split_text(&html).unwrap();
        assert_eq!(docs.len(), 3);
        assert_eq!(docs[0].page_content, first);
        assert_eq!(docs[0].metadata["Header 1"], "Foo");
        assert_eq!(docs[1].page_content, BAR_SECTION);
        assert_eq!(docs[1].metadata["Header 2"], "Bar main section");
        assert_eq!(
            docs[2].page_content,
            "Baz \n Some text about Baz \n \n \n Some concluding text about Foo"
        );
        assert_eq!(docs[2].metadata["Header 2"], "Baz");
    }
}

#[test]
fn happy_path_splitting_with_duplicate_header_tag() {
    let html = r"<!DOCTYPE html>
        <html>
        <body>
            <div>
                <h1>Foo</h1>
                <p>Some intro text about Foo.</p>
                <div>
                    <h2>Bar main section</h2>
                    <p>Some intro text about Bar.</p>
                    <h3>Bar subsection 1</h3>
                    <p>Some text about the first subtopic of Bar.</p>
                    <h3>Bar subsection 2</h3>
                    <p>Some text about the second subtopic of Bar.</p>
                </div>
                <div>
                    <h2>Foo</h2>
                    <p>Some text about Baz</p>
                </div>
                <h1>Foo</h1>
                <br>
                <p>Some concluding text about Foo</p>
            </div>
        </body>
        </html>";
    let docs = section_splitter().split_text(html).unwrap();
    assert_eq!(docs.len(), 4);
    assert_eq!(docs[0].page_content, "Foo \n Some intro text about Foo.");
    assert_eq!(docs[0].metadata["Header 1"], "Foo");
    assert_eq!(docs[1].page_content, BAR_SECTION);
    assert_eq!(docs[1].metadata["Header 2"], "Bar main section");
    assert_eq!(docs[2].page_content, "Foo \n Some text about Baz");
    assert_eq!(docs[2].metadata["Header 2"], "Foo");
    assert_eq!(docs[3].page_content, "Foo \n \n Some concluding text about Foo");
    assert_eq!(docs[3].metadata["Header 1"], "Foo");
}

#[test]
fn section_splitter_documents_and_title() {
    let html =
        "<html><body><p>Intro words here</p><h1>Head</h1><p>one two three four</p></body></html>";
    let splitter = section_splitter().with_text_splitter(RecursiveCharacterTextSplitter::new(
        SplitterConfig::new(10, 0).unwrap(),
    ));
    let source = Document::new(html).with_metadata("Title", "My page");
    let docs = splitter.split_documents(&[source]).unwrap();
    let contents: Vec<_> = docs.iter().map(|d| d.page_content.as_str()).collect();
    assert_eq!(contents, ["Intro", "words", "here", "Head one", "two three", "four"]);
    assert_eq!(docs[0].metadata["Header 1"], "My page");
    assert_eq!(docs[0].metadata["Title"], "My page");
    assert_eq!(docs[3].metadata["Header 1"], "Head");
    // Without a Title the placeholder cannot be resolved, as in Python.
    assert!(splitter.split_documents(&[Document::new(html)]).is_err());
    // The text before the first header is reported under "h1".
    assert!(HtmlSectionSplitter::new([("h2", "Header 2")]).split_text(html).is_err());
}

fn semantic(headers: &[(&str, &str)]) -> HtmlSemanticPreservingSplitter {
    HtmlSemanticPreservingSplitter::new(headers.iter().copied())
}

const H1: &[(&str, &str)] = &[("h1", "Header 1")];

#[test]
fn html_splitter_with_custom_extractor() {
    let html = r#"
    <h1>Section 1</h1>
    <p>This is an iframe:</p>
    <iframe src="http://example.com"></iframe>
    "#;
    let splitter = semantic(H1).with_custom_handler("iframe", |tag| {
        let src = tag.attr("src").unwrap_or_default();
        format!("[iframe:{src}]({src})")
    });
    assert_eq!(
        splitter.split_text(html).unwrap(),
        [doc(
            "This is an iframe: [iframe:http://example.com](http://example.com)",
            &[("Header 1", "Section 1")]
        )]
    );
}

#[test]
fn html_splitter_with_href_links() {
    let html = r#"
    <h1>Section 1</h1>
    <p>This is a link to <a href="http://example.com">example.com</a></p>
    "#;
    assert_eq!(
        semantic(H1).with_preserve_links(true).split_text(html).unwrap(),
        [doc("This is a link to [example.com](http://example.com)", &[("Header 1", "Section 1")])]
    );
}

#[test]
fn html_splitter_with_nested_elements() {
    let html = r"
    <h1>Main Section</h1>
    <div>
        <p>Some text here.</p>
        <div>
            <p>Nested content.</p>
        </div>
    </div>
    ";
    assert_eq!(
        semantic(H1).split_text(html).unwrap(),
        [doc("Some text here. Nested content.", &[("Header 1", "Main Section")])]
    );
}

#[test]
fn html_splitter_with_preserved_elements() {
    let html = r"
    <h1>Section 1</h1>
    <table>
        <tr><td>Row 1</td></tr>
        <tr><td>Row 2</td></tr>
    </table>
    <ul>
        <li>Item 1</li>
        <li>Item 2</li>
    </ul>
    ";
    let splitter =
        semantic(H1).with_elements_to_preserve(["table", "ul"]).with_chunk_size(50, 0).unwrap();
    assert_eq!(
        splitter.split_text(html).unwrap(),
        [doc("Row 1 Row 2 Item 1 Item 2", &[("Header 1", "Section 1")])]
    );
}

#[test]
fn html_splitter_with_nested_preserved_elements() {
    let html = r"
    <article>
        <h1>Section 1</h1>
        <section>
            <p>Some context about the data:</p>
            <table>
                <tr><td>Col1</td><td>Col2</td></tr>
                <tr><td>Data1</td><td>Data2</td></tr>
            </table>
            <p>Conclusion about data.</p>
        </section>
    </article>
    ";
    let docs = semantic(H1).with_elements_to_preserve(["table"]).split_text(html).unwrap();
    assert_eq!(docs.len(), 1);
    for word in ["Col1", "Col2", "Data1", "Data2"] {
        assert!(docs[0].page_content.contains(word));
    }
    assert_eq!(docs[0].metadata, doc("", &[("Header 1", "Section 1")]).metadata);
}

#[test]
fn html_splitter_with_nested_div_preserved() {
    let html = r"
    <div>
        <h1>Header</h1>
        <p>outer text</p>
        <div>inner div content</div>
        <p>more outer text</p>
    </div>
    ";
    let docs = semantic(H1).with_elements_to_preserve(["div"]).split_text(html).unwrap();
    assert_eq!(docs.len(), 1);
    for text in ["inner div content", "outer text", "more outer text"] {
        assert!(docs[0].page_content.contains(text));
    }
}

#[test]
fn html_splitter_preserve_nested_in_paragraph() {
    let docs = semantic(&[])
        .with_elements_to_preserve(["code"])
        .split_text("<p>before <code>KEEP_THIS</code> after</p>")
        .unwrap();
    assert_eq!(docs.len(), 1);
    for text in ["before", "KEEP_THIS", "after"] {
        assert!(docs[0].page_content.contains(text));
    }
}

#[test]
fn html_splitter_with_no_further_splits() {
    let html = r"
    <h1>Section 1</h1>
    <p>Some content here.</p>
    <h1>Section 2</h1>
    <p>More content here.</p>
    ";
    assert_eq!(
        semantic(H1).split_text(html).unwrap(),
        [
            doc("Some content here.", &[("Header 1", "Section 1")]),
            doc("More content here.", &[("Header 1", "Section 2")]),
        ]
    );
}

#[test]
fn html_splitter_with_small_chunk_size() {
    let html = r"
    <h1>Section 1</h1>
    <p>This is some long text that should be split into multiple chunks due to the
    small chunk size.</p>
    ";
    let docs = semantic(H1).with_chunk_size(20, 5).unwrap().split_text(html).unwrap();
    let section = [("Header 1", "Section 1")];
    assert_eq!(
        docs,
        [
            "This is some long",
            "long text that",
            "that should be",
            "be split into",
            "into multiple",
            "chunks due to the",
            "the small chunk",
            "size.",
        ]
        .map(|c| doc(c, &section))
    );
}

#[test]
fn html_splitter_with_denylist_tags() {
    let html = r"
    <h1>Section 1</h1>
    <p>This paragraph should be kept.</p>
    <span>This span should be removed.</span>
    ";
    assert_eq!(
        semantic(H1).with_denylist_tags(["span"]).split_text(html).unwrap(),
        [doc("This paragraph should be kept.", &[("Header 1", "Section 1")])]
    );
}

#[test]
fn html_splitter_with_external_metadata() {
    let html = "\n    <h1>Section 1</h1>\n    <p>This is some content.</p>\n    ";
    assert_eq!(
        semantic(H1).with_external_metadata([("source", "example.com")]).split_text(html).unwrap(),
        [doc("This is some content.", &[("Header 1", "Section 1"), ("source", "example.com")])]
    );
}

#[test]
fn html_splitter_with_text_normalization() {
    let html =
        "\n    <h1>Section 1</h1>\n    <p>This is some TEXT that should be normalized!</p>\n    ";
    assert_eq!(
        semantic(H1).with_normalize_text(true).split_text(html).unwrap(),
        [doc("this is some text that should be normalized", &[("Header 1", "Section 1")])]
    );
}

#[test]
fn html_splitter_with_stopword_removal() {
    let html = "<h1>S</h1><p>This is some text that should be kept</p>";
    let splitter = semantic(H1).with_stopword_removal("english").unwrap();
    assert_eq!(splitter.split_text(html).unwrap(), [doc("This text kept", &[("Header 1", "S")])]);
    assert!(semantic(H1).with_stopword_removal("klingon").is_err());
}

#[test]
fn html_splitter_with_allowlist_tags() {
    let html = r"
    <h1>Section 1</h1>
    <p>This paragraph should be kept.</p>
    <span>This span should be kept.</span>
    <div>This div should be removed.</div>
    ";
    assert_eq!(
        semantic(H1).with_allowlist_tags(["p", "span"]).split_text(html).unwrap(),
        [doc(
            "This paragraph should be kept. This span should be kept.",
            &[("Header 1", "Section 1")]
        )]
    );
}

#[test]
fn html_splitter_with_empty_allowlist_tags() {
    let empty: [&str; 0] = [];
    assert_eq!(
        semantic(H1)
            .with_allowlist_tags(empty)
            .split_text("<html><body><h1>Title</h1><p>Body text</p></body></html>")
            .unwrap(),
        [doc("Body text", &[("Header 1", "Title")])]
    );
}

#[test]
fn html_splitter_with_mixed_preserve_and_filter() {
    let html = r"
    <h1>Section 1</h1>
    <table>
        <tr>
            <td>Keep this table</td>
            <td>Cell contents kept, span removed
                <span>This span should be removed.</span>
            </td>
        </tr>
    </table>
    <p>This paragraph should be kept.</p>
    <span>This span should be removed.</span>
    ";
    let splitter = semantic(H1).with_elements_to_preserve(["table"]).with_denylist_tags(["span"]);
    assert_eq!(
        splitter.split_text(html).unwrap(),
        [doc(
            "Keep this table Cell contents kept, span removed This paragraph should be kept.",
            &[("Header 1", "Section 1")]
        )]
    );
}

#[test]
fn html_splitter_with_no_headers() {
    let html = r"
    <p>This is content without any headers.</p>
    <p>It should still produce a valid document.</p>
    ";
    assert_eq!(
        semantic(&[]).split_text(html).unwrap(),
        [doc(
            "This is content without any headers. It should still produce a valid document.",
            &[]
        )]
    );
}

#[test]
fn html_splitter_with_media_preservation() {
    let html = r#"
    <h1>Section 1</h1>
    <p>This is an image:</p>
    <img src="http://example.com/image.png" />
    <p>This is a video:</p>
    <video src="http://example.com/video.mp4"></video>
    <p>This is audio:</p>
    <audio src="http://example.com/audio.mp3"></audio>
    "#;
    let splitter = semantic(H1)
        .with_preserve_images(true)
        .with_preserve_videos(true)
        .with_preserve_audio(true);
    assert_eq!(
        splitter.split_text(html).unwrap(),
        [doc(
            "This is an image: ![image:http://example.com/image.png](http://example.com/image.png) \
             This is a video: ![video:http://example.com/video.mp4](http://example.com/video.mp4) \
             This is audio: ![audio:http://example.com/audio.mp3](http://example.com/audio.mp3)",
            &[("Header 1", "Section 1")]
        )]
    );
}

#[test]
fn html_splitter_keep_separator_variants() {
    let html =
        "\n    <h1>Section 1</h1>\n    <p>This is some text. This is some other text.</p>\n    ";
    let section = [("Header 1", "Section 1")];
    let cases: [(Option<KeepSeparator>, [&str; 2]); 5] = [
        (Some(KeepSeparator::from(true)), ["This is some text", ". This is some other text."]),
        (Some(KeepSeparator::from(false)), ["This is some text", "This is some other text."]),
        (Some(KeepSeparator::Start), ["This is some text", ". This is some other text."]),
        (Some(KeepSeparator::End), ["This is some text.", "This is some other text."]),
        (None, ["This is some text", ". This is some other text."]),
    ];
    for (keep, expected) in cases {
        let mut splitter = semantic(H1).with_chunk_size(10, 0).unwrap().with_separators([". "]);
        if let Some(keep) = keep {
            splitter = splitter.with_keep_separator(keep);
        }
        assert_eq!(
            splitter.split_text(html).unwrap(),
            expected.map(|c| doc(c, &section)),
            "{keep:?}"
        );
    }
}

#[test]
fn html_splitter_preserved_elements_reverse_order() {
    let html = r"
    <h1>Section 1</h1>
    <table>
        <tr><td>Table 1 content</td></tr>
    </table>
    <p>Some text between tables</p>
    <table>
        <tr><td>Table 10 content</td></tr>
    </table>
    <ul>
        <li>List item 1</li>
        <li>List item 10</li>
    </ul>
    ";
    let docs = semantic(H1)
        .with_elements_to_preserve(["table", "ul"])
        .with_chunk_size(100, 0)
        .unwrap()
        .split_text(html)
        .unwrap();
    assert!(!docs.is_empty());
    let content = docs.iter().map(|d| d.page_content.as_str()).collect::<Vec<_>>().join(" ");
    for text in ["Table 1 content", "Table 10 content", "List item 1", "List item 10"] {
        assert!(content.contains(text));
    }
}

#[test]
fn html_splitter_replacement_order() {
    let body: String = (1..=14).map(|i| format!("<p>Hello{i}</p>\n")).collect();
    let docs =
        semantic(&[]).with_elements_to_preserve(["p"]).split_text(&format!("\n{body}")).unwrap();
    assert_eq!(docs.len(), 1);
    let expected = (1..=14).map(|i| format!("Hello{i}")).collect::<Vec<_>>().join(" ");
    assert_eq!(docs[0].page_content, expected);
}

#[test]
fn html_splitter_transform_documents_with_parent_metadata() {
    let source = Document::new("<h1>T</h1><p>x</p>").with_metadata("source", "a");
    let docs =
        semantic(H1).with_preserve_parent_metadata(true).transform_documents(&[source]).unwrap();
    assert_eq!(docs, [doc("x", &[("source", "a"), ("Header 1", "T")])]);
}

/// From `test_html_security.py`: DTDs and entities are never resolved.
#[test]
fn section_splitter_does_not_resolve_entities() {
    let splitter = HtmlSectionSplitter::new([("h1", "Header 1")]);
    let external = "<?xml version=\"1.0\"?>\n<!DOCTYPE html [\n  <!ENTITY external SYSTEM \
                    \"http://attacker.com/xxe\">\n]>\n<html>\n  <body>\n    <h1>Test</h1>\n    \
                    <p>&external;</p>\n  </body>\n</html>";
    let all: Vec<_> =
        splitter.split_text(external).unwrap().into_iter().map(|d| d.page_content).collect();
    assert!(!all.join(" ").contains("attacker.com"));

    let dtd = "<!DOCTYPE html [\n  <!ELEMENT html (body)>\n  <!ENTITY test \"This is a test \
               entity\">\n]>\n<html>\n  <body>\n    <h1>Header</h1>\n    <p>&test;</p>\n  \
               </body>\n</html>";
    let all: Vec<_> =
        splitter.split_text(dtd).unwrap().into_iter().map(|d| d.page_content).collect();
    assert!(!all.join(" ").contains("This is a test entity"));

    let docs = splitter.split_text("<html><body><p>Test content</p></body></html>").unwrap();
    assert_eq!(docs, [doc("Test content", &[("Header 1", "#TITLE#")])]);
}

#[test]
fn section_splitter_safe_default_font_size_conversion() {
    let html = "<html>\n<body>\n    <span style=\"font-size: 24px;\">Large Header</span>\n    \
                <p>Content under large text</p>\n    <span style=\"font-size: 18px;\">Small \
                Header</span>\n    <p>Content under small text</p>\n</body>\n</html>";
    let docs = HtmlSectionSplitter::new([("h1", "Header 1")]).split_text(html).unwrap();
    assert!(docs.iter().any(|d| d.metadata.values().any(|v| v == "Large Header")));
    assert_eq!(
        docs[0].page_content,
        "Large Header \n Content under large text \n Small Header \n Content under small text"
    );
}
