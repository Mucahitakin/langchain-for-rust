//! Markdown splitters, with inputs and outputs from the upstream Python tests.

#![allow(clippy::unwrap_used)]

use langchain_core::Document;
use langchain_text_splitters::{
    ExperimentalMarkdownSyntaxTextSplitter, MarkdownHeaderTextSplitter,
};

fn doc(content: &str, metadata: &[(&str, &str)]) -> Document {
    let mut document = Document::new(content);
    for (k, v) in metadata {
        document = document.with_metadata(*k, *v);
    }
    document
}

fn headers(n: usize) -> Vec<(String, String)> {
    (1..=n).map(|i| ("#".repeat(i), format!("Header {i}"))).collect()
}

#[test]
fn md_header_text_splitter_1() {
    let text =
        "# Foo\n\n    ## Bar\n\nHi this is Jim\n\nHi this is Joe\n\n ## Baz\n\n Hi this is Molly";
    let output = MarkdownHeaderTextSplitter::new(headers(2)).split_text(text);
    assert_eq!(
        output,
        [
            doc("Hi this is Jim  \nHi this is Joe", &[("Header 1", "Foo"), ("Header 2", "Bar")]),
            doc("Hi this is Molly", &[("Header 1", "Foo"), ("Header 2", "Baz")]),
        ]
    );
}

#[test]
fn md_header_text_splitter_2() {
    let text = "# Foo\n\n    ## Bar\n\nHi this is Jim\n\nHi this is Joe\n\n ### Boo \n\n \
                Hi this is Lance \n\n ## Baz\n\n Hi this is Molly";
    let output = MarkdownHeaderTextSplitter::new(headers(3)).split_text(text);
    assert_eq!(
        output,
        [
            doc("Hi this is Jim  \nHi this is Joe", &[("Header 1", "Foo"), ("Header 2", "Bar")]),
            doc(
                "Hi this is Lance",
                &[("Header 1", "Foo"), ("Header 2", "Bar"), ("Header 3", "Boo")]
            ),
            doc("Hi this is Molly", &[("Header 1", "Foo"), ("Header 2", "Baz")]),
        ]
    );
}

#[test]
fn md_header_text_splitter_3() {
    let text = "# Foo\n\n    ## Bar\n\nHi this is Jim\n\nHi this is Joe\n\n ### Boo \n\n \
                Hi this is Lance \n\n #### Bim \n\n Hi this is John \n\n ## Baz\n\n Hi this is Molly";
    let output = MarkdownHeaderTextSplitter::new(headers(4)).split_text(text);
    assert_eq!(
        output,
        [
            doc("Hi this is Jim  \nHi this is Joe", &[("Header 1", "Foo"), ("Header 2", "Bar")]),
            doc(
                "Hi this is Lance",
                &[("Header 1", "Foo"), ("Header 2", "Bar"), ("Header 3", "Boo")]
            ),
            doc(
                "Hi this is John",
                &[
                    ("Header 1", "Foo"),
                    ("Header 2", "Bar"),
                    ("Header 3", "Boo"),
                    ("Header 4", "Bim")
                ]
            ),
            doc("Hi this is Molly", &[("Header 1", "Foo"), ("Header 2", "Baz")]),
        ]
    );
}

#[test]
fn md_header_text_splitter_preserve_headers_1() {
    let text = "# Foo\n\n    ## Bat\n\nHi this is Jim\n\nHi Joe\n\n## Baz\n\n# Bar\n\n\
                This is Alice\n\nThis is Bob";
    let output =
        MarkdownHeaderTextSplitter::new(headers(1)).with_strip_headers(false).split_text(text);
    assert_eq!(
        output,
        [
            doc("# Foo  \n## Bat  \nHi this is Jim  \nHi Joe  \n## Baz", &[("Header 1", "Foo")]),
            doc("# Bar  \nThis is Alice  \nThis is Bob", &[("Header 1", "Bar")]),
        ]
    );
}

#[test]
fn md_header_text_splitter_preserve_headers_2() {
    let text = "# Foo\n\n    ## Bar\n\nHi this is Jim\n\nHi this is Joe\n\n### Boo \n\n\
                Hi this is Lance\n\n## Baz\n\nHi this is Molly\n    ## Buz\n# Bop";
    let output =
        MarkdownHeaderTextSplitter::new(headers(3)).with_strip_headers(false).split_text(text);
    assert_eq!(
        output,
        [
            doc(
                "# Foo  \n## Bar  \nHi this is Jim  \nHi this is Joe",
                &[("Header 1", "Foo"), ("Header 2", "Bar")]
            ),
            doc(
                "### Boo  \nHi this is Lance",
                &[("Header 1", "Foo"), ("Header 2", "Bar"), ("Header 3", "Boo")]
            ),
            doc("## Baz  \nHi this is Molly", &[("Header 1", "Foo"), ("Header 2", "Baz")]),
            doc("## Buz", &[("Header 1", "Foo"), ("Header 2", "Buz")]),
            doc("# Bop", &[("Header 1", "Bop")]),
        ]
    );
}

#[test]
fn md_header_text_splitter_fenced_code_block() {
    for fence in ["```", "~~~"] {
        let text = format!("# This is a Header\n\n{fence}\nfoo()\n# Not a header\nbar()\n{fence}");
        let output = MarkdownHeaderTextSplitter::new(headers(2)).split_text(&text);
        assert_eq!(
            output,
            [doc(
                &format!("{fence}\nfoo()\n# Not a header\nbar()\n{fence}"),
                &[("Header 1", "This is a Header")]
            )]
        );
    }
}

#[test]
fn md_header_text_splitter_fenced_code_block_interleaved() {
    for (fence, other) in [("```", "~~~"), ("~~~", "```")] {
        let text = format!(
            "# This is a Header\n\n{fence}\nfoo\n# Not a header\n{other}\n# Not a header\n{fence}"
        );
        let output = MarkdownHeaderTextSplitter::new(headers(2)).split_text(&text);
        assert_eq!(
            output,
            [doc(
                &format!("{fence}\nfoo\n# Not a header\n{other}\n# Not a header\n{fence}"),
                &[("Header 1", "This is a Header")]
            )]
        );
    }
}

#[test]
fn md_header_text_splitter_with_invisible_characters() {
    let text = "\u{feff}# Foo\n\nfoo()\n\u{feff}## Bar\n\nbar()";
    let output = MarkdownHeaderTextSplitter::new(headers(2)).split_text(text);
    assert_eq!(
        output,
        [
            doc("foo()", &[("Header 1", "Foo")]),
            doc("bar()", &[("Header 1", "Foo"), ("Header 2", "Bar")]),
        ]
    );
}

#[test]
fn md_header_text_splitter_with_custom_headers() {
    let text = "**Chapter 1**\n\nThis is the content for chapter 1.\n\n***Section 1.1***\n\n\
                This is the content for section 1.1.\n\n**Chapter 2**\n\n\
                This is the content for chapter 2.\n\n***Section 2.1***\n\n\
                This is the content for section 2.1.\n";
    let splitter =
        MarkdownHeaderTextSplitter::new([("**", "Bold Header"), ("***", "Bold Italic Header")])
            .with_custom_header_patterns([("**", 1), ("***", 2)]);
    assert_eq!(
        splitter.split_text(text),
        [
            doc("This is the content for chapter 1.", &[("Bold Header", "Chapter 1")]),
            doc(
                "This is the content for section 1.1.",
                &[("Bold Header", "Chapter 1"), ("Bold Italic Header", "Section 1.1")]
            ),
            doc("This is the content for chapter 2.", &[("Bold Header", "Chapter 2")]),
            doc(
                "This is the content for section 2.1.",
                &[("Bold Header", "Chapter 2"), ("Bold Italic Header", "Section 2.1")]
            ),
        ]
    );
}

#[test]
fn md_header_text_splitter_mixed_headers() {
    let text = "# Standard Header 1\n\nContent under standard header.\n\n**Custom Header 1**\n\n\
                Content under custom header.\n\n## Standard Header 2\n\n\
                Content under standard header 2.\n\n***Custom Header 2***\n\n\
                Content under custom header 2.\n";
    let splitter = MarkdownHeaderTextSplitter::new([
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("**", "Bold Header"),
        ("***", "Bold Italic Header"),
    ])
    .with_custom_header_patterns([("**", 1), ("***", 2)]);
    assert_eq!(
        splitter.split_text(text),
        [
            doc("Content under standard header.", &[("Header 1", "Standard Header 1")]),
            doc("Content under custom header.", &[("Bold Header", "Custom Header 1")]),
            doc(
                "Content under standard header 2.",
                &[("Bold Header", "Custom Header 1"), ("Header 2", "Standard Header 2")]
            ),
            doc(
                "Content under custom header 2.",
                &[("Bold Header", "Custom Header 1"), ("Bold Italic Header", "Custom Header 2")]
            ),
        ]
    );
}

#[test]
fn md_header_text_splitter_return_each_line() {
    let text = "# Foo\nline one\nline two\n## Bar\nline three";
    let output =
        MarkdownHeaderTextSplitter::new(headers(2)).with_return_each_line(true).split_text(text);
    assert_eq!(
        output,
        [
            doc("line one\nline two", &[("Header 1", "Foo")]),
            doc("line three", &[("Header 1", "Foo"), ("Header 2", "Bar")]),
        ]
    );
}

const EXPERIMENTAL_MARKDOWN_DOCUMENT: &str = "# My Header 1\nContent for header 1\n## Header 2\n\
    Content for header 2\n### Header 3\nContent for header 3\n## Header 2 Again\n\
    This should be tagged with Header 1 and Header 2 Again\n```python\n\
    def func_definition():\n   print('Keep the whitespace consistent')\n```\n\
    # Header 1 again\nWe should also split on the horizontal line\n----\n\
    This will be a new doc but with the same header metadata\n\nAnd it includes a new paragraph";

const CODE: &str =
    "```python\ndef func_definition():\n   print('Keep the whitespace consistent')\n```\n";

#[test]
fn experimental_markdown_syntax_text_splitter() {
    let expected = [
        doc("Content for header 1\n", &[("Header 1", "My Header 1")]),
        doc("Content for header 2\n", &[("Header 1", "My Header 1"), ("Header 2", "Header 2")]),
        doc(
            "Content for header 3\n",
            &[("Header 1", "My Header 1"), ("Header 2", "Header 2"), ("Header 3", "Header 3")],
        ),
        doc(
            "This should be tagged with Header 1 and Header 2 Again\n",
            &[("Header 1", "My Header 1"), ("Header 2", "Header 2 Again")],
        ),
        doc(
            CODE,
            &[("Code", "python"), ("Header 1", "My Header 1"), ("Header 2", "Header 2 Again")],
        ),
        doc("We should also split on the horizontal line\n", &[("Header 1", "Header 1 again")]),
        doc(
            "This will be a new doc but with the same header metadata\n\nAnd it includes a new paragraph",
            &[("Header 1", "Header 1 again")],
        ),
    ];
    assert_eq!(
        ExperimentalMarkdownSyntaxTextSplitter::default()
            .split_text(EXPERIMENTAL_MARKDOWN_DOCUMENT),
        expected
    );
    let empty: [(&str, &str); 0] = [];
    assert_eq!(
        ExperimentalMarkdownSyntaxTextSplitter::new(empty)
            .split_text(EXPERIMENTAL_MARKDOWN_DOCUMENT),
        expected
    );
}

#[test]
fn experimental_markdown_syntax_text_splitter_header_configuration() {
    let output = ExperimentalMarkdownSyntaxTextSplitter::new([("#", "Encabezamiento 1")])
        .split_text(EXPERIMENTAL_MARKDOWN_DOCUMENT);
    assert_eq!(
        output,
        [
            doc(
                "Content for header 1\n## Header 2\nContent for header 2\n### Header 3\n\
                 Content for header 3\n## Header 2 Again\n\
                 This should be tagged with Header 1 and Header 2 Again\n",
                &[("Encabezamiento 1", "My Header 1")]
            ),
            doc(CODE, &[("Code", "python"), ("Encabezamiento 1", "My Header 1")]),
            doc(
                "We should also split on the horizontal line\n",
                &[("Encabezamiento 1", "Header 1 again")]
            ),
            doc(
                "This will be a new doc but with the same header metadata\n\n\
                 And it includes a new paragraph",
                &[("Encabezamiento 1", "Header 1 again")]
            ),
        ]
    );
}

#[test]
fn experimental_markdown_syntax_text_splitter_with_headers() {
    let output = ExperimentalMarkdownSyntaxTextSplitter::default()
        .with_strip_headers(false)
        .split_text(EXPERIMENTAL_MARKDOWN_DOCUMENT);
    assert_eq!(
        output,
        [
            doc("# My Header 1\nContent for header 1\n", &[("Header 1", "My Header 1")]),
            doc(
                "## Header 2\nContent for header 2\n",
                &[("Header 1", "My Header 1"), ("Header 2", "Header 2")]
            ),
            doc(
                "### Header 3\nContent for header 3\n",
                &[("Header 1", "My Header 1"), ("Header 2", "Header 2"), ("Header 3", "Header 3")]
            ),
            doc(
                "## Header 2 Again\nThis should be tagged with Header 1 and Header 2 Again\n",
                &[("Header 1", "My Header 1"), ("Header 2", "Header 2 Again")]
            ),
            doc(
                CODE,
                &[("Code", "python"), ("Header 1", "My Header 1"), ("Header 2", "Header 2 Again")]
            ),
            doc(
                "# Header 1 again\nWe should also split on the horizontal line\n",
                &[("Header 1", "Header 1 again")]
            ),
            doc(
                "This will be a new doc but with the same header metadata\n\n\
                 And it includes a new paragraph",
                &[("Header 1", "Header 1 again")]
            ),
        ]
    );
}

#[test]
fn experimental_markdown_syntax_text_splitter_split_lines() {
    let output = ExperimentalMarkdownSyntaxTextSplitter::default()
        .with_return_each_line(true)
        .split_text(EXPERIMENTAL_MARKDOWN_DOCUMENT);
    let code = [("Code", "python"), ("Header 1", "My Header 1"), ("Header 2", "Header 2 Again")];
    assert_eq!(
        output,
        [
            doc("Content for header 1", &[("Header 1", "My Header 1")]),
            doc("Content for header 2", &[("Header 1", "My Header 1"), ("Header 2", "Header 2")]),
            doc(
                "Content for header 3",
                &[("Header 1", "My Header 1"), ("Header 2", "Header 2"), ("Header 3", "Header 3")]
            ),
            doc(
                "This should be tagged with Header 1 and Header 2 Again",
                &[("Header 1", "My Header 1"), ("Header 2", "Header 2 Again")]
            ),
            doc("```python", &code),
            doc("def func_definition():", &code),
            doc("   print('Keep the whitespace consistent')", &code),
            doc("```", &code),
            doc("We should also split on the horizontal line", &[("Header 1", "Header 1 again")]),
            doc(
                "This will be a new doc but with the same header metadata",
                &[("Header 1", "Header 1 again")]
            ),
            doc("And it includes a new paragraph", &[("Header 1", "Header 1 again")]),
        ]
    );
}

fn experimental_document(n: usize) -> String {
    format!(
        "# My Header 1 From Document {n}\nContent for header 1 from Document {n}\n\
         ## Header 2 From Document {n}\nContent for header 2 from Document {n}\n{CODE}\
         # Header 1 again From Document {n}\nWe should also split on the horizontal line\n----\n\
         This will be a new doc but with the same header metadata\n\nAnd it includes a new paragraph"
    )
}

#[test]
fn experimental_markdown_syntax_text_splitter_on_multi_files() {
    let splitters = [
        ExperimentalMarkdownSyntaxTextSplitter::default(),
        ExperimentalMarkdownSyntaxTextSplitter::default().with_strip_headers(false),
    ];
    for (strip, splitter) in [true, false].into_iter().zip(splitters) {
        let mut output = Vec::new();
        let mut expected = Vec::new();
        for n in 1..=2 {
            output.extend(splitter.split_text(&experimental_document(n)));
            let h1 = format!("My Header 1 From Document {n}");
            let h2 = format!("Header 2 From Document {n}");
            let again = format!("Header 1 again From Document {n}");
            let prefix = |header: String| if strip { String::new() } else { header };
            expected.extend([
                doc(
                    &format!(
                        "{}Content for header 1 from Document {n}\n",
                        prefix(format!("# {h1}\n"))
                    ),
                    &[("Header 1", &h1)],
                ),
                doc(
                    &format!(
                        "{}Content for header 2 from Document {n}\n",
                        prefix(format!("## {h2}\n"))
                    ),
                    &[("Header 1", &h1), ("Header 2", &h2)],
                ),
                doc(CODE, &[("Code", "python"), ("Header 1", &h1), ("Header 2", &h2)]),
                doc(
                    &format!(
                        "{}We should also split on the horizontal line\n",
                        prefix(format!("# {again}\n"))
                    ),
                    &[("Header 1", &again)],
                ),
                doc(
                    "This will be a new doc but with the same header metadata\n\n\
                     And it includes a new paragraph",
                    &[("Header 1", &again)],
                ),
            ]);
        }
        assert_eq!(output, expected, "strip_headers={strip}");
    }
}

#[test]
fn experimental_markdown_syntax_text_splitter_split_lines_on_multi_files() {
    let splitter = ExperimentalMarkdownSyntaxTextSplitter::default().with_return_each_line(true);
    let mut output = Vec::new();
    let mut expected = Vec::new();
    for n in 1..=2 {
        output.extend(splitter.split_text(&experimental_document(n)));
        let h1 = format!("My Header 1 From Document {n}");
        let h2 = format!("Header 2 From Document {n}");
        let again = format!("Header 1 again From Document {n}");
        let code = [("Code", "python"), ("Header 1", h1.as_str()), ("Header 2", h2.as_str())];
        expected.extend([
            doc(&format!("Content for header 1 from Document {n}"), &[("Header 1", &h1)]),
            doc(
                &format!("Content for header 2 from Document {n}"),
                &[("Header 1", &h1), ("Header 2", &h2)],
            ),
            doc("```python", &code),
            doc("def func_definition():", &code),
            doc("   print('Keep the whitespace consistent')", &code),
            doc("```", &code),
            doc("We should also split on the horizontal line", &[("Header 1", &again)]),
            doc(
                "This will be a new doc but with the same header metadata",
                &[("Header 1", &again)],
            ),
            doc("And it includes a new paragraph", &[("Header 1", &again)]),
        ]);
    }
    assert_eq!(output, expected);
}

#[test]
fn experimental_markdown_syntax_text_splitter_header_config_on_multi_files() {
    let splitter = ExperimentalMarkdownSyntaxTextSplitter::new([("#", "Encabezamiento 1")]);
    let mut output = Vec::new();
    let mut expected = Vec::new();
    for n in 1..=2 {
        output.extend(splitter.split_text(&experimental_document(n)));
        let h1 = format!("My Header 1 From Document {n}");
        let again = format!("Header 1 again From Document {n}");
        expected.extend([
            doc(
                &format!(
                    "Content for header 1 from Document {n}\n## Header 2 From Document {n}\n\
                     Content for header 2 from Document {n}\n"
                ),
                &[("Encabezamiento 1", &h1)],
            ),
            doc(CODE, &[("Code", "python"), ("Encabezamiento 1", &h1)]),
            doc("We should also split on the horizontal line\n", &[("Encabezamiento 1", &again)]),
            doc(
                "This will be a new doc but with the same header metadata\n\n\
                 And it includes a new paragraph",
                &[("Encabezamiento 1", &again)],
            ),
        ]);
    }
    assert_eq!(output, expected);
}

#[test]
fn experimental_drops_unclosed_code_blocks_and_keeps_crlf() {
    let splitter = ExperimentalMarkdownSyntaxTextSplitter::default();
    assert_eq!(
        splitter.split_text("# T\r\ntext\r\n```rust\nnever closed\n"),
        [doc("text\r\n", &[("Header 1", "T\r")])]
    );
}
