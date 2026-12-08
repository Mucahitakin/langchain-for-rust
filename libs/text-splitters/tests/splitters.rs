//! Behaviour of the public splitters, ported from Python's unit tests.

#![allow(clippy::unwrap_used)]

use langchain_core::Document;
use langchain_text_splitters::*;
use serde_json::{Map, Value, json};

fn config(size: usize, overlap: usize) -> SplitterConfig {
    SplitterConfig::new(size, overlap).unwrap()
}

fn recursive(size: usize, overlap: usize) -> RecursiveCharacterTextSplitter {
    RecursiveCharacterTextSplitter::new(config(size, overlap))
}

fn character(separator: &str, size: usize, overlap: usize) -> CharacterTextSplitter {
    CharacterTextSplitter::new(config(size, overlap), separator)
}

fn meta(pairs: &[(&str, Value)]) -> Map<String, Value> {
    pairs.iter().map(|(k, v)| ((*k).to_owned(), v.clone())).collect()
}

fn doc(content: &str, metadata: &[(&str, Value)]) -> Document {
    let mut document = Document::new(content);
    document.metadata = meta(metadata);
    document
}

#[test]
fn character_text_splitter_cases() {
    let split = |text, sep, size, overlap| character(sep, size, overlap).split_text(text).unwrap();
    assert_eq!(split("foo bar baz 123", " ", 7, 3), ["foo bar", "bar baz", "baz 123"]);
    assert_eq!(split("foo  bar", " ", 2, 0), ["foo", "bar"]);
    assert_eq!(split("f b", " ", 2, 0), ["f", "b"]);
    assert_eq!(split("foo bar baz a a", " ", 3, 1), ["foo", "bar", "baz", "a a"]);
    assert_eq!(split("a a foo bar baz", " ", 3, 1), ["a a", "foo", "bar", "baz"]);
    assert_eq!(split("foo bar baz 123", " ", 1, 1), ["foo", "bar", "baz", "123"]);
    assert_eq!(split("singleword", " ", 10, 0), ["singleword"]);
    assert_eq!(split("hello", " ", 5, 5), ["hello"]);
    assert!(split("", " ", 5, 0).is_empty());
    assert!(split(" ", " ", 5, 0).is_empty());
}

#[test]
fn character_text_splitter_separator_modes() {
    let run = |sep: &str, regex: bool, keep: KeepSeparator| {
        CharacterTextSplitter::new(config(1, 0).with_keep_separator(keep), sep)
            .with_separator_regex(regex)
            .split_text("foo.bar.baz.123")
            .unwrap()
    };
    for (sep, regex) in [("\\.", true), (".", false)] {
        assert_eq!(run(sep, regex, KeepSeparator::Start), ["foo", ".bar", ".baz", ".123"]);
        assert_eq!(run(sep, regex, true.into()), ["foo", ".bar", ".baz", ".123"]);
        assert_eq!(run(sep, regex, KeepSeparator::End), ["foo.", "bar.", "baz.", "123"]);
        assert_eq!(run(sep, regex, KeepSeparator::Discard), ["foo", "bar", "baz", "123"]);
    }
}

#[test]
fn character_text_splitter_lookaround_separators() {
    let text = "SCE191 First chunk. SCE103 Second chunk.";
    let splitter =
        CharacterTextSplitter::new(config(200, 0), r"(?=SCE\d{3})").with_separator_regex(true);
    assert_eq!(splitter.split_text(text).unwrap(), [text]);

    let run = |sep: &str, regex: bool, size: usize| {
        CharacterTextSplitter::new(config(size, 0), sep)
            .with_separator_regex(regex)
            .split_text("abcmiddef")
            .unwrap()
    };
    assert_eq!(run("(?<=mid)", true, 5), ["abcmid", "def"]);
    assert_eq!(run("(?<=mid)", true, 100), ["abcmiddef"]);
    assert_eq!(run("mid", false, 3), ["abc", "def"]);
    assert_eq!(run("mid", false, 100), ["abcmiddef"]);
}

#[test]
fn invalid_regex_fails_when_splitting() {
    let splitter = CharacterTextSplitter::new(config(5, 0), "(").with_separator_regex(true);
    assert!(splitter.split_text("a(b").is_err());
}

#[test]
fn recursive_keeps_separators_at_start_or_end() {
    let run = |keep: KeepSeparator| {
        RecursiveCharacterTextSplitter::with_separators(
            config(10, 0).with_keep_separator(keep),
            [",", "."],
        )
        .split_text("Apple,banana,orange and tomato.")
        .unwrap()
    };
    assert_eq!(run(KeepSeparator::Start), ["Apple", ",banana", ",orange and tomato", "."]);
    assert_eq!(run(KeepSeparator::End), ["Apple,", "banana,", "orange and tomato."]);
}

#[test]
fn rejects_bad_arguments_like_python() {
    let message = SplitterConfig::new(2, 4).unwrap_err().to_string();
    assert!(
        message.contains("Got a larger chunk overlap (4) than chunk size (2), should be smaller.")
    );
    assert!(
        SplitterConfig::new(0, 0).unwrap_err().to_string().contains("chunk_size must be > 0, got")
    );
    assert!(SplitterConfig::new(5, 5).is_ok());
}

#[test]
fn merges_splits() {
    let splits = ["foo", "bar", "baz"];
    assert_eq!(config(9, 2).merge_splits(&splits, " ").unwrap(), ["foo bar", "baz"]);
}

#[test]
fn creates_documents_with_metadata() {
    let splitter = character(" ", 3, 0);
    assert_eq!(
        splitter.create_documents(&["foo bar", "baz"], None).unwrap(),
        [doc("foo", &[]), doc("bar", &[]), doc("baz", &[])]
    );
    let metadatas = [meta(&[("source", json!("1"))]), meta(&[("source", json!("2"))])];
    let docs = splitter.create_documents(&["foo bar", "baz"], Some(&metadatas)).unwrap();
    assert_eq!(
        docs,
        [
            doc("foo", &[("source", json!("1"))]),
            doc("bar", &[("source", json!("1"))]),
            doc("baz", &[("source", json!("2"))]),
        ]
    );
}

#[test]
fn creates_documents_with_start_index() {
    let check = |splitter: &dyn TextSplitter, text: &str, expected: &[(&str, i64)]| {
        let docs = splitter.create_documents(&[text], None).unwrap();
        let expected: Vec<Document> =
            expected.iter().map(|(c, i)| doc(c, &[("start_index", json!(i))])).collect();
        assert_eq!(docs, expected);
        for d in &docs {
            let at = usize::try_from(d.metadata["start_index"].as_i64().unwrap()).unwrap();
            let found: String =
                text.chars().skip(at).take(d.page_content.chars().count()).collect();
            assert_eq!(found, d.page_content);
        }
    };
    let splitter = CharacterTextSplitter::new(config(7, 3).with_add_start_index(true), " ");
    check(&splitter, "foo bar baz 123", &[("foo bar", 0), ("bar baz", 4), ("baz 123", 8)]);
    let splitter = RecursiveCharacterTextSplitter::new(config(6, 0).with_add_start_index(true));
    check(
        &splitter,
        "w1 w1 w1 w1 w1 w1 w1 w1 w1",
        &[("w1 w1", 0), ("w1 w1", 6), ("w1 w1", 12), ("w1 w1", 18), ("w1", 24)],
    );
    // Offsets count characters, not bytes.
    let splitter = RecursiveCharacterTextSplitter::new(config(8, 0).with_add_start_index(true));
    check(&splitter, "şey bir\n\nşey iki", &[("şey bir", 0), ("şey iki", 9)]);
}

#[test]
fn metadata_is_not_shared() {
    let metadatas = [meta(&[("source", json!("1"))])];
    let mut docs = character(" ", 3, 0).create_documents(&["foo bar"], Some(&metadatas)).unwrap();
    docs[0].metadata.insert("foo".into(), json!(1));
    assert_eq!(docs[1].metadata, meta(&[("source", json!("1"))]));
}

fn iterative(keep: bool) -> Vec<String> {
    let size = 5 + usize::from(keep);
    let splitter = RecursiveCharacterTextSplitter::with_separators(
        config(size, 0).with_keep_separator(keep),
        ["X", "Y"],
    );
    let output = splitter.split_text("....5X..3Y...4X....5Y...").unwrap();
    assert!(output.iter().all(|c| c.chars().count() <= size));
    output
}

#[test]
fn iterative_text_splitter() {
    assert_eq!(iterative(true), ["....5", "X..3", "Y...4", "X....5", "Y..."]);
    assert_eq!(iterative(false), ["....5", "..3", "...4", "....5", "..."]);
    let text = "Hi.\n\nI'm Harrison.\n\nHow? Are? You?\nOkay then f f f f.\n\
        This is a weird text to write, but gotta test the splittingggg some how.\n\nBye!\n\n-H.";
    assert_eq!(
        recursive(10, 1).split_text(text).unwrap(),
        [
            "Hi.",
            "I'm",
            "Harrison.",
            "How? Are?",
            "You?",
            "Okay then",
            "f f f f.",
            "This is a",
            "weird",
            "text to",
            "write,",
            "but gotta",
            "test the",
            "splitting",
            "gggg",
            "some how.",
            "Bye!",
            "-H.",
        ]
    );
}

#[test]
fn splits_documents() {
    let splitter = character("", 1, 0);
    let docs = [
        doc("foo", &[("source", json!("1"))]),
        doc("bar", &[("source", json!("2"))]),
        doc("baz", &[("source", json!("1"))]),
    ];
    let expected: Vec<Document> = [("f", "1"), ("o", "1"), ("o", "1"), ("b", "2"), ("a", "2")]
        .into_iter()
        .chain([("r", "2"), ("b", "1"), ("a", "1"), ("z", "1")])
        .map(|(c, s)| doc(c, &[("source", json!(s))]))
        .collect();
    assert_eq!(splitter.split_documents(&docs).unwrap(), expected);
}

const FAKE_PYTHON_TEXT: &str = "
class Foo:

    def bar():


def foo():

def testing_func():

def bar():
";

#[test]
fn python_text_splitter() {
    let splitter = PythonCodeTextSplitter::new(config(30, 0));
    assert_eq!(
        splitter.split_text(FAKE_PYTHON_TEXT).unwrap(),
        ["class Foo:\n\n    def bar():", "def foo():", "def testing_func():", "def bar():"]
    );
}

const FAKE_JSX_TEXT: &str = "
import React from 'react';
import OtherComponent from './OtherComponent';

function MyComponent() {
  const [count, setCount] = React.useState(0);

  const handleClick = () => {
    setCount(count + 1);
  };

  return (
    <div>
      <h1>Counter: {count}</h1>
      <button onClick={handleClick}>
        Increment
      </button>
      <OtherComponent />
    </div>
  );
}

export default MyComponent;
";

fn stripped(chunks: &[String]) -> Vec<&str> {
    chunks.iter().map(|s| s.trim()).collect()
}

#[test]
fn jsx_text_splitter() {
    let splitter = JSFrameworkTextSplitter::new(config(30, 0), Vec::<String>::new());
    let first = splitter.split_text(FAKE_JSX_TEXT).unwrap();
    assert_eq!(
        stripped(&first),
        [
            "import React from 'react';\nimport OtherComponent from './OtherComponent';",
            "function MyComponent() {\n  const [count, setCount] = React.useState(0);",
            "const handleClick = () => {\n    setCount(count + 1);\n  };",
            "return (",
            "<div>",
            "<h1>Counter: {count}</h1>",
            "<button onClick={handleClick}>\n        Increment\n      </button>",
            "<OtherComponent />\n    </div>\n  );\n}",
            "export default MyComponent;",
        ]
    );
    assert_eq!(splitter.split_text(FAKE_JSX_TEXT).unwrap(), first);
    assert!(splitter.separators().is_empty());
}

#[test]
fn vue_text_splitter() {
    let text = "
<template>
  <div>
    <h1>{{ title }}</h1>
    <button @click=\"increment\">
      Count is: {{ count }}
    </button>
  </div>
</template>

<script>
export default {
  data() {
    return {
      title: 'Counter App',
      count: 0
    }
  },
  methods: {
    increment() {
      this.count++
    }
  }
}
</script>

<style>
button {
  color: blue;
}
</style>
";
    let splitter = JSFrameworkTextSplitter::new(config(30, 0), Vec::<String>::new());
    assert_eq!(
        stripped(&splitter.split_text(text).unwrap()),
        [
            "<template>",
            "<div>",
            "<h1>{{ title }}</h1>",
            "<button @click=\"increment\">\n      Count is: {{ count }}\n    </button>\n  </div>\n</template>",
            "<script>",
            "export",
            "default {\n  data() {\n    return {\n      title: 'Counter App',\n      count: 0\n    }\n  },\n  methods: {\n    increment() {\n      this.count++\n    }\n  }\n}\n</script>",
            "<style>\nbutton {\n  color: blue;\n}\n</style>",
        ]
    );
}

#[test]
fn svelte_text_splitter() {
    let text = "
<script>
  let count = 0

  function increment() {
    count += 1
  }
</script>

<main>
  <h1>Counter App</h1>
  <button on:click={increment}>
    Count is: {count}
  </button>
</main>

<style>
  button {
    color: blue;
  }
</style>
";
    let splitter = JSFrameworkTextSplitter::new(config(30, 0), Vec::<String>::new());
    assert_eq!(
        stripped(&splitter.split_text(text).unwrap()),
        [
            "<script>\n  let count = 0",
            "function increment() {\n    count += 1\n  }\n</script>",
            "<main>",
            "<h1>Counter App</h1>",
            "<button on:click={increment}>\n    Count is: {count}\n  </button>\n</main>",
            "<style>\n  button {\n    color: blue;\n  }\n</style>",
        ]
    );
}

fn code(language: Language, size: usize, text: &str) -> Vec<String> {
    RecursiveCharacterTextSplitter::from_language(config(size, 0), language)
        .unwrap()
        .split_text(text)
        .unwrap()
}

#[test]
fn python_code_splitter() {
    let text = "\ndef hello_world():\n    print(\"Hello, World!\")\n\n# Call the function\nhello_world()\n    ";
    assert_eq!(
        code(Language::Python, 16, text),
        [
            "def",
            "hello_world():",
            "print(\"Hello,",
            "World!\")",
            "# Call the",
            "function",
            "hello_world()"
        ]
    );
}

#[test]
fn golang_code_splitter() {
    let text = "\npackage main\n\nimport \"fmt\"\n\nfunc helloWorld() {\n    fmt.Println(\"Hello, World!\")\n}\n\nfunc main() {\n    helloWorld()\n}\n    ";
    assert_eq!(
        code(Language::Go, 16, text),
        [
            "package main",
            "import \"fmt\"",
            "func",
            "helloWorld() {",
            "fmt.Println(\"He",
            "llo,",
            "World!\")",
            "}",
            "func main() {",
            "helloWorld()",
            "}",
        ]
    );
}

#[test]
fn rst_code_splitter() {
    let text = "\nSample Document\n===============\n\nSection\n-------\n\nThis is the content of the section.\n\nLists\n-----\n\n- Item 1\n- Item 2\n- Item 3\n\nComment\n*******\nNot a comment\n\n.. This is a comment\n    ";
    assert_eq!(
        code(Language::Rst, 16, text),
        [
            "Sample Document",
            "===============",
            "Section",
            "-------",
            "This is the",
            "content of the",
            "section.",
            "Lists",
            "-----",
            "- Item 1",
            "- Item 2",
            "- Item 3",
            "Comment",
            "*******",
            "Not a comment",
            ".. This is a",
            "comment",
        ]
    );
    assert_eq!(code(Language::Rst, 16, "harry\n***\nbabylon is"), ["harry", "***\nbabylon is"]);
}

#[test]
fn proto_file_splitter() {
    let text = "\nsyntax = \"proto3\";\n\npackage example;\n\nmessage Person {\n    string name = 1;\n    int32 age = 2;\n    repeated string hobbies = 3;\n}\n    ";
    assert_eq!(
        code(Language::Proto, 16, text),
        [
            "syntax =",
            "\"proto3\";",
            "package",
            "example;",
            "message Person",
            "{",
            "string name",
            "= 1;",
            "int32 age =",
            "2;",
            "repeated",
            "string hobbies",
            "= 3;",
            "}",
        ]
    );
}

#[test]
fn javascript_and_typescript_code_splitters() {
    let js = "\nfunction helloWorld() {\n  console.log(\"Hello, World!\");\n}\n\n// Call the function\nhelloWorld();\n    ";
    assert_eq!(
        code(Language::JS, 16, js),
        [
            "function",
            "helloWorld() {",
            "console.log(\"He",
            "llo,",
            "World!\");",
            "}",
            "// Call the",
            "function",
            "helloWorld();",
        ]
    );
    let ts = "\nfunction helloWorld(): void {\n  console.log(\"Hello, World!\");\n}\n\n// Call the function\nhelloWorld();\n    ";
    assert_eq!(
        code(Language::TS, 16, ts),
        [
            "function",
            "helloWorld():",
            "void {",
            "console.log(\"He",
            "llo,",
            "World!\");",
            "}",
            "// Call the",
            "function",
            "helloWorld();",
        ]
    );
}

#[test]
fn cobol_code_splitter() {
    let text = "\nIDENTIFICATION DIVISION.\nPROGRAM-ID. HelloWorld.\nDATA DIVISION.\nWORKING-STORAGE SECTION.\n01 GREETING           PIC X(12)   VALUE 'Hello, World!'.\nPROCEDURE DIVISION.\nDISPLAY GREETING.\nSTOP RUN.\n    ";
    assert_eq!(
        code(Language::Cobol, 16, text),
        [
            "IDENTIFICATION",
            "DIVISION.",
            "PROGRAM-ID.",
            "HelloWorld.",
            "DATA DIVISION.",
            "WORKING-STORAGE",
            "SECTION.",
            "01 GREETING",
            "PIC X(12)",
            "VALUE 'Hello,",
            "World!'.",
            "PROCEDURE",
            "DIVISION.",
            "DISPLAY",
            "GREETING.",
            "STOP RUN.",
        ]
    );
}

#[test]
fn java_and_kotlin_code_splitters() {
    let java = "\npublic class HelloWorld {\n    public static void main(String[] args) {\n        System.out.println(\"Hello, World!\");\n    }\n}\n    ";
    assert_eq!(
        code(Language::Java, 16, java),
        [
            "public class",
            "HelloWorld {",
            "public",
            "static void",
            "main(String[]",
            "args) {",
            "System.out.prin",
            "tln(\"Hello,",
            "World!\");",
            "}\n}",
        ]
    );
    let kotlin = "\nclass HelloWorld {\n    companion object {\n        @JvmStatic\n        fun main(args: Array<String>) {\n            println(\"Hello, World!\")\n        }\n    }\n}\n    ";
    assert_eq!(
        code(Language::Kotlin, 16, kotlin),
        [
            "class",
            "HelloWorld {",
            "companion",
            "object {",
            "@JvmStatic",
            "fun",
            "main(args:",
            "Array<String>)",
            "{",
            "println(\"Hello,",
            "World!\")",
            "}\n    }",
            "}",
        ]
    );
}

#[test]
fn csharp_code_splitter() {
    let text = "
using System;
class Program
{
    static void Main()
    {
        int age = 30; // Change the age value as needed

        // Categorize the age without any console output
        if (age < 18)
        {
            // Age is under 18
        }
        else if (age >= 18 && age < 65)
        {
            // Age is an adult
        }
        else
        {
            // Age is a senior citizen
        }
    }
}
    ";
    assert_eq!(
        code(Language::CSharp, 16, text),
        [
            "using System;",
            "class Program\n{",
            "static void",
            "Main()",
            "{",
            "int age",
            "= 30; // Change",
            "the age value",
            "as needed",
            "//",
            "Categorize the",
            "age without any",
            "console output",
            "if (age",
            "< 18)",
            "{",
            "//",
            "Age is under 18",
            "}",
            "else if",
            "(age >= 18 &&",
            "age < 65)",
            "{",
            "//",
            "Age is an adult",
            "}",
            "else",
            "{",
            "//",
            "Age is a senior",
            "citizen",
            "}\n    }",
            "}",
        ]
    );
    let separators = RecursiveCharacterTextSplitter::get_separators_for_language(Language::CSharp);
    assert!(!separators.unwrap().contains(&"\nimplements ".to_owned()));
    let separators = RecursiveCharacterTextSplitter::get_separators_for_language(Language::Elixir);
    assert!(!separators.unwrap().contains(&"\nwhile ".to_owned()));
}

#[test]
fn cpp_scala_ruby_php_swift_rust_code_splitters() {
    let cpp = "\n#include <iostream>\n\nint main() {\n    std::cout << \"Hello, World!\" << std::endl;\n    return 0;\n}\n    ";
    assert_eq!(
        code(Language::Cpp, 16, cpp),
        [
            "#include",
            "<iostream>",
            "int main() {",
            "std::cout",
            "<< \"Hello,",
            "World!\" <<",
            "std::endl;",
            "return 0;\n}",
        ]
    );
    let scala = "\nobject HelloWorld {\n  def main(args: Array[String]): Unit = {\n    println(\"Hello, World!\")\n  }\n}\n    ";
    assert_eq!(
        code(Language::Scala, 16, scala),
        [
            "object",
            "HelloWorld {",
            "def",
            "main(args:",
            "Array[String]):",
            "Unit = {",
            "println(\"Hello,",
            "World!\")",
            "}\n}",
        ]
    );
    let ruby = "\ndef hello_world\n  puts \"Hello, World!\"\nend\n\nhello_world\n    ";
    assert_eq!(
        code(Language::Ruby, 16, ruby),
        ["def hello_world", "puts \"Hello,", "World!\"", "end", "hello_world"]
    );
    let php = "\n<?php\nfunction hello_world() {\n    echo \"Hello, World!\";\n}\n\nhello_world();\n?>\n    ";
    assert_eq!(
        code(Language::Php, 16, php),
        [
            "<?php",
            "function",
            "hello_world() {",
            "echo",
            "\"Hello,",
            "World!\";",
            "}",
            "hello_world();",
            "?>",
        ]
    );
    let swift = "\nfunc helloWorld() {\n    print(\"Hello, World!\")\n}\n\nhelloWorld()\n    ";
    assert_eq!(
        code(Language::Swift, 16, swift),
        ["func", "helloWorld() {", "print(\"Hello,", "World!\")", "}", "helloWorld()"]
    );
    let rust = "\nfn main() {\n    println!(\"Hello, World!\");\n}\n    ";
    assert_eq!(
        code(Language::Rust, 16, rust),
        ["fn main() {", "println!(\"Hello", ",", "World!\");", "}"]
    );
}

#[test]
fn r_code_splitter() {
    let text = "\nlibrary(dplyr)\n\nmy_func <- function(x) {\n    return(x + 1)\n}\n\nif (TRUE) {\n    print(\"Hello\")\n}\n    ";
    assert_eq!(
        code(Language::R, 16, text),
        [
            "library(dplyr)",
            "my_func <-",
            "function(x) {",
            "return(x +",
            "1)",
            "}",
            "if (TRUE) {",
            "print(\"Hello\")",
            "}",
        ]
    );
}

#[test]
fn markdown_code_splitter() {
    let text = "
# Sample Document

## Section

This is the content of the section.

## Lists

- Item 1
- Item 2
- Item 3

### Horizontal lines

***********
____________
-------------------

#### Code blocks
```
This is a code block

# sample code
a = 1
b = 2
```
    ";
    assert_eq!(
        code(Language::Markdown, 16, text),
        [
            "# Sample",
            "Document",
            "## Section",
            "This is the",
            "content of the",
            "section.",
            "## Lists",
            "- Item 1",
            "- Item 2",
            "- Item 3",
            "### Horizontal",
            "lines",
            "***********",
            "____________",
            "---------------",
            "----",
            "#### Code",
            "blocks",
            "```",
            "This is a code",
            "block",
            "# sample code",
            "a = 1\nb = 2",
            "```",
        ]
    );
    assert_eq!(
        code(Language::Markdown, 16, "harry\n***\nbabylon is"),
        ["harry", "***\nbabylon is"]
    );
}

#[test]
fn latex_and_html_code_splitters() {
    assert_eq!(
        code(Language::Latex, 16, "\nHi Harrison!\n\\chapter{1}\n"),
        ["Hi Harrison!", "\\chapter{1}"]
    );
    let html = r#"
<h1>Sample Document</h1>
    <h2>Section</h2>
        <p id="1234">Reference content.</p>

    <h2>Lists</h2>
        <ul>
            <li>Item 1</li>
            <li>Item 2</li>
            <li>Item 3</li>
        </ul>

        <h3>A block</h3>
            <div class="amazing">
                <p>Some text</p>
                <p>Some more text</p>
            </div>
    "#;
    assert_eq!(
        code(Language::Html, 60, html),
        [
            "<h1>Sample Document</h1>\n    <h2>Section</h2>",
            "<p id=\"1234\">Reference content.</p>",
            "<h2>Lists</h2>\n        <ul>",
            "<li>Item 1</li>\n            <li>Item 2</li>",
            "<li>Item 3</li>\n        </ul>",
            "<h3>A block</h3>",
            "<div class=\"amazing\">",
            "<p>Some text</p>",
            "<p>Some more text</p>\n            </div>",
        ]
    );
}

#[test]
fn solidity_lua_haskell_code_splitters() {
    let sol = "pragma solidity ^0.8.20;\n  contract HelloWorld {\n    function add(uint a, uint b) pure public returns(uint) {\n      return  a + b;\n    }\n  }\n  ";
    assert_eq!(
        code(Language::Sol, 16, sol),
        [
            "pragma solidity",
            "^0.8.20;",
            "contract",
            "HelloWorld {",
            "function",
            "add(uint a,",
            "uint b) pure",
            "public",
            "returns(uint) {",
            "return  a",
            "+ b;",
            "}\n  }",
        ]
    );
    let lua = "
local variable = 10

function add(a, b)
    return a + b
end

if variable > 5 then
    for i=1, variable do
        while i < variable do
            repeat
                print(i)
                i = i + 1
            until i >= variable
        end
    end
end
    ";
    assert_eq!(
        code(Language::Lua, 16, lua),
        [
            "local variable",
            "= 10",
            "function add(a,",
            "b)",
            "return a +",
            "b",
            "end",
            "if variable > 5",
            "then",
            "for i=1,",
            "variable do",
            "while i",
            "< variable do",
            "repeat",
            "print(i)",
            "i = i + 1",
            "until i >=",
            "variable",
            "end",
            "end\nend",
        ]
    );
    let haskell = "
        main :: IO ()
        main = do
          putStrLn \"Hello, World!\"

        -- Some sample functions
        add :: Int -> Int -> Int
        add x y = x + y
    ";
    assert_eq!(
        code(Language::Haskell, 16, haskell),
        [
            "main ::",
            "IO ()",
            "main = do",
            "putStrLn",
            "\"Hello, World!\"",
            "--",
            "Some sample",
            "functions",
            "add :: Int ->",
            "Int -> Int",
            "add x y = x",
            "+ y",
        ]
    );
}

#[test]
fn powershell_code_splitter() {
    let short = "\n# Check if a file exists\n$filePath = \"C:\\temp\\file.txt\"\nif (Test-Path $filePath) {\n    # File exists\n} else {\n    # File does not exist\n}\n    ";
    assert_eq!(
        code(Language::PowerShell, 60, short),
        [
            "# Check if a file exists\n$filePath = \"C:\\temp\\file.txt\"",
            "if (Test-Path $filePath) {\n    # File exists\n} else {",
            "# File does not exist\n}",
        ]
    );
    let long = "\n# Get a list of all processes and export to CSV\n$processes = Get-Process\n$processes | Export-Csv -Path \"C:\\temp\\processes.csv\" -NoTypeInformation\n\n# Read the CSV file and display its content\n$csvContent = Import-Csv -Path \"C:\\temp\\processes.csv\"\n$csvContent | ForEach-Object {\n    $_.ProcessName\n}\n\n# End of script\n    ";
    assert_eq!(
        code(Language::PowerShell, 60, long),
        [
            "# Get a list of all processes and export to CSV",
            "$processes = Get-Process",
            "$processes | Export-Csv -Path \"C:\\temp\\processes.csv\"",
            "-NoTypeInformation",
            "# Read the CSV file and display its content",
            "$csvContent = Import-Csv -Path \"C:\\temp\\processes.csv\"",
            "$csvContent | ForEach-Object {\n    $_.ProcessName\n}",
            "# End of script",
        ]
    );
}

#[test]
fn visualbasic6_code_splitter() {
    let text = "
Option Explicit

Public Function SumTwoIntegers(ByVal a As Integer, ByVal b As Integer) As Integer
    SumTwoIntegers = a + b
End Function

Public Sub Main()
    Dim i As Integer
    Dim limit As Integer

    i = 0
    limit = 50

    While i < limit
        i = SumTwoIntegers(i, 1)

        If i = limit \\ 2 Then
            MsgBox \"Halfway there! i = \" & i
        End If
    Wend

    MsgBox \"Done! Final value of i: \" & i
End Sub
";
    assert_eq!(
        code(Language::VisualBasic6, 16, text),
        [
            "Option Explicit",
            "Public Function",
            "SumTwoIntegers(",
            "ByVal",
            "a As Integer,",
            "ByVal b As",
            "Integer) As",
            "Integer",
            "SumTwoIntegers",
            "= a + b",
            "End Function",
            "Public Sub",
            "Main()",
            "Dim i As",
            "Integer",
            "Dim limit",
            "As Integer",
            "i = 0",
            "limit = 50",
            "While i <",
            "limit",
            "i =",
            "SumTwoIntegers(",
            "i,",
            "1)",
            "If i =",
            "limit \\ 2 Then",
            "MsgBox \"Halfway",
            "there! i = \" &",
            "i",
            "End If",
            "Wend",
            "MsgBox",
            "\"Done! Final",
            "value of i: \" &",
            "i",
            "End Sub",
        ]
    );
}

#[test]
fn languages_match_python() {
    assert_eq!(Language::ALL.len(), 28);
    for language in Language::ALL {
        assert_eq!(language.as_str().parse::<Language>().unwrap(), language);
        let separators = RecursiveCharacterTextSplitter::get_separators_for_language(language);
        assert_eq!(separators.is_err(), language == Language::Perl, "{language}");
    }
    let error = RecursiveCharacterTextSplitter::from_language(config(5, 0), Language::Perl);
    assert!(error.unwrap_err().to_string().contains("Language perl is not implemented yet!"));
    assert!("klingon".parse::<Language>().is_err());
    let python = RecursiveCharacterTextSplitter::get_separators_for_language(Language::Python);
    assert_eq!(python.unwrap(), ["\nclass ", "\ndef ", "\n\tdef ", "\n\n", "\n", " ", ""]);
}

#[test]
fn splits_text_on_tokens() {
    let encode = |text: &str| Ok(text.chars().map(u32::from).collect());
    let tokenizer = Tokenizer::new(3, 7, encode, |ids: &[u32]| {
        Ok(ids.iter().filter_map(|&i| char::from_u32(i)).collect())
    });
    assert_eq!(
        split_text_on_tokens("foo bar baz 123", &tokenizer).unwrap(),
        ["foo bar", "bar baz", "baz 123"]
    );
    let silent = Tokenizer::new(3, 7, encode, |_: &[u32]| Ok(String::new()));
    assert!(split_text_on_tokens("foo bar baz 123", &silent).unwrap().is_empty());
    let bad = Tokenizer::new(7, 7, encode, |_: &[u32]| Ok(String::new()));
    assert!(split_text_on_tokens("foo", &bad).is_err());
}

#[test]
fn huggingface_style_tokenizer_measures_length() {
    let tokenize = |text: &str| text.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
    let splitter = CharacterTextSplitter::from_huggingface_tokenizer(config(1, 0), tokenize, " ");
    assert_eq!(splitter.split_text("foo bar").unwrap(), ["foo", "bar"]);
}

struct CharTokenizer;

impl SentenceTransformersTokenizer for CharTokenizer {
    fn encode(&self, text: &str) -> langchain_core::Result<Vec<u32>> {
        Ok(std::iter::once(0).chain(text.chars().map(u32::from)).chain([1]).collect())
    }

    fn decode(&self, ids: &[u32]) -> langchain_core::Result<String> {
        Ok(ids.iter().filter_map(|&i| char::from_u32(i)).collect())
    }

    fn max_seq_length(&self) -> Option<usize> {
        Some(8)
    }
}

#[test]
fn sentence_transformers_windows_strip_special_tokens() {
    let defaults = SentenceTransformersTokenTextSplitter::default_config();
    assert_eq!(defaults.chunk_overlap(), 50);
    let splitter =
        SentenceTransformersTokenTextSplitter::new(config(8, 2), CharTokenizer, "chars", None)
            .unwrap();
    assert_eq!(splitter.count_tokens("Lorem").unwrap(), 7);
    assert_eq!(splitter.tokens_per_chunk(), 8);
    assert_eq!(splitter.split_text("abcdefghijkl").unwrap(), ["abcdefgh", "ghijkl"]);
    assert!(
        SentenceTransformersTokenTextSplitter::new(config(8, 2), CharTokenizer, "m", Some(9))
            .is_err()
    );
}

#[test]
fn recursive_json_splitter() {
    let splitter = RecursiveJsonSplitter::default();
    assert_eq!(
        splitter.split_json(&json!({"a": 1, "b": 2}), false).unwrap(),
        [json!({"a": 1, "b": 2})]
    );
    assert!(splitter.split_json(&json!({}), false).unwrap().is_empty());
    let small = RecursiveJsonSplitter::new(50, None);
    assert!(small.split_json(&Value::Null, false).unwrap().is_empty());
    assert!(small.split_json(&Value::Null, true).unwrap().is_empty());
    for (data, name) in [
        (json!([{"a": 1}, {"b": 2}]), "list"),
        (json!("hello world"), "str"),
        (json!(123), "int"),
        (json!(true), "bool"),
    ] {
        let message = small.split_json(&data, false).unwrap_err().to_string();
        assert!(message.contains(name), "{message}");
    }
    let message = small.split_json(&json!([1]), false).unwrap_err().to_string();
    assert!(message.contains("convert_lists=True"));
    let message = small.split_json(&json!("hello world"), true).unwrap_err().to_string();
    assert!(!message.contains("convert_lists"));
    assert_eq!(
        small.split_json(&json!([{"a": 1}, {"b": 2}]), true).unwrap(),
        [json!({"0": {"a": 1}, "1": {"b": 2}})]
    );

    let splitter = RecursiveJsonSplitter::new(300, None);
    let chunks = splitter
        .split_json(&json!({"config": {}, "metadata": {"author": "test", "tags": {}}, "content": "some text"}), false)
        .unwrap();
    assert_eq!(
        chunks,
        [json!({"config": {}, "metadata": {"author": "test", "tags": {}}, "content": "some text"})]
    );
}

#[test]
fn recursive_json_splitter_keeps_text_order_and_sizes() {
    let mut nested = serde_json::Map::new();
    for i in 0..20 {
        nested.insert(format!("k{i}"), json!(format!("v{i}")));
    }
    let data =
        json!({"key0": "x".repeat(50), "empty": {}, "key1": "y".repeat(50), "nested": nested});
    let splitter = RecursiveJsonSplitter::new(200, None);
    let texts = splitter.split_text(&data, false, true).unwrap();
    assert!(texts.iter().all(|t| t.chars().count() < 210));
    assert!(texts.iter().any(|t| t.contains("\"empty\": {}")));

    let texts = splitter.split_text_str(r#"{"z": 1, "a": {"ç": 2}}"#, false, true).unwrap();
    assert_eq!(texts, [r#"{"z": 1, "a": {"\u00e7": 2}}"#]);
    let texts = splitter.split_text_str(r#"{"z": 1, "a": {"ç": 2}}"#, false, false).unwrap();
    assert_eq!(texts, [r#"{"z": 1, "a": {"ç": 2}}"#]);

    // The second key no longer fits and the first chunk reached min_chunk_size.
    let texts = RecursiveJsonSplitter::new(50, Some(10))
        .split_text_str(
            &format!(r#"{{"b": "{}", "a": "{}"}}"#, "y".repeat(30), "x".repeat(30)),
            false,
            true,
        )
        .unwrap();
    assert_eq!(
        texts,
        [format!(r#"{{"b": "{}"}}"#, "y".repeat(30)), format!(r#"{{"a": "{}"}}"#, "x".repeat(30))]
    );
    let docs = RecursiveJsonSplitter::new(50, None)
        .create_documents(&[json!({"a": 1})], false, true, Some(&[meta(&[("s", json!(1))])]))
        .unwrap();
    assert_eq!(docs, [doc("{\"a\": 1}", &[("s", json!(1))])]);
}

#[test]
fn never_exceeds_the_size_or_loses_text() {
    let text = "Çok güzel 🦀 bir gün. ".repeat(40) + &"uzunkelime".repeat(30) + "\n\nson";
    let visible = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();
    for size in [1, 2, 7, 50, 10_000] {
        let chunks = recursive(size, 0).split_text(&text).unwrap();
        assert!(chunks.iter().all(|c| c.chars().count() <= size));
        assert_eq!(visible(&chunks.concat()), visible(&text), "size {size}");
    }
}

#[test]
fn keeps_whitespace_when_asked() {
    let splitter = CharacterTextSplitter::new(config(5, 0).with_strip_whitespace(false), "x");
    assert_eq!(splitter.split_text(" ab x cd ").unwrap(), [" ab ", " cd "]);
}

#[test]
fn uses_the_custom_length_function() {
    let config = config(2, 0).with_length_function(|s| s.split_whitespace().count());
    let splitter = CharacterTextSplitter::new(config, " ");
    assert_eq!(splitter.split_text("bir iki üç dört").unwrap(), ["bir iki", "üç dört"]);
}

#[test]
fn preset_splitters_use_literal_separators() {
    // Python's MarkdownTextSplitter does not set is_separator_regex, so
    // "\n#{1,6} " only matches literally and the text falls back to "\n\n".
    let splitter = MarkdownTextSplitter::new(config(20, 0));
    assert_eq!(
        splitter.split_text("# A\ntext one\n## B\ntext two").unwrap(),
        ["# A\ntext one\n## B", "text two"]
    );
    let latex = LatexTextSplitter::new(config(16, 0));
    assert_eq!(
        latex.split_text("\nHi Harrison!\n\\chapter{1}\n").unwrap(),
        // The literal LaTeX separators never match and the list has no
        // line separators, so Python splits on spaces, then characters.
        ["Hi", "Harrison!\n\\chap", "ter{1}"]
    );
}
