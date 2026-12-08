//! Recursive splitters preset for one language (Python's `latex.py`,
//! `python.py`, `markdown.py`'s `MarkdownTextSplitter`, and `jsx.py`).

use std::sync::LazyLock;

use fancy_regex::Regex;
use langchain_core::{Error, Result};

use crate::base::{KeepSeparator, SplitterConfig, TextSplitter};
use crate::recursive::{Separator, split_recursive};
use crate::{Language, RecursiveCharacterTextSplitter};

fn preset(config: SplitterConfig, language: Language) -> RecursiveCharacterTextSplitter {
    let separators = language.separators().unwrap_or_default();
    // Python passes the separators without `is_separator_regex=True`, so
    // they are matched literally.
    RecursiveCharacterTextSplitter::with_separators(config, separators.iter().copied())
}

macro_rules! preset_splitter {
    ($(#[$doc:meta])* $name:ident, $language:expr) => {
        $(#[$doc])*
        #[derive(Debug, Clone)]
        pub struct $name(RecursiveCharacterTextSplitter);

        impl $name {
            /// Creates the splitter.
            pub fn new(config: SplitterConfig) -> Self {
                Self(preset(config, $language))
            }

            /// The underlying recursive splitter.
            pub const fn inner(&self) -> &RecursiveCharacterTextSplitter {
                &self.0
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new(SplitterConfig::default())
            }
        }

        impl TextSplitter for $name {
            fn split_text(&self, text: &str) -> Result<Vec<String>> {
                self.0.split_text(text)
            }

            fn config(&self) -> &SplitterConfig {
                self.0.config()
            }
        }
    };
}

preset_splitter!(
    /// Splits along LaTeX layout elements (Python's `LatexTextSplitter`).
    ///
    /// Like Python, the [`Language::Latex`] separators are used as literal
    /// strings, not regular expressions.
    LatexTextSplitter,
    Language::Latex
);

preset_splitter!(
    /// Splits along Python syntax (Python's `PythonCodeTextSplitter`).
    PythonCodeTextSplitter,
    Language::Python
);

preset_splitter!(
    /// Splits along Markdown headings (Python's `MarkdownTextSplitter`).
    ///
    /// Like Python, the [`Language::Markdown`] separators are used as literal
    /// strings, not regular expressions.
    MarkdownTextSplitter,
    Language::Markdown
);

const JS_SEPARATORS: [&str; 22] = [
    "\nexport ",
    " export ",
    "\nfunction ",
    "\nasync function ",
    " async function ",
    "\nconst ",
    "\nlet ",
    "\nvar ",
    "\nclass ",
    " class ",
    "\nif ",
    " if ",
    "\nfor ",
    " for ",
    "\nwhile ",
    " while ",
    "\nswitch ",
    " switch ",
    "\ncase ",
    " case ",
    "\ndefault ",
    " default ",
];

static OPENING_TAG: LazyLock<std::result::Result<Regex, String>> = LazyLock::new(|| {
    crate::pyregex::compile(r"<\s*([a-zA-Z0-9]+)[^>]*>").map_err(|e| e.to_string())
});

/// Splits React (JSX), Vue, and Svelte code on component tags and
/// JavaScript syntax (Python's `JSFrameworkTextSplitter`).
///
/// Each call collects the opening tags in the text (`<Component`, `<div`)
/// and splits on, in order: the custom separators, JavaScript keywords, the
/// tags, then `<>`, blank lines, `&&\n` and `||\n`.
#[derive(Debug, Clone)]
pub struct JSFrameworkTextSplitter {
    config: SplitterConfig,
    separators: Vec<String>,
}

impl Default for JSFrameworkTextSplitter {
    /// Python's defaults: `chunk_size=2000`, `chunk_overlap=0`.
    fn default() -> Self {
        Self::new(SplitterConfig::default().with_overlap(0).with_size(2000), Vec::<String>::new())
    }
}

impl JSFrameworkTextSplitter {
    /// Creates a splitter with extra separators tried first.
    pub fn new<S: Into<String>>(
        config: SplitterConfig,
        separators: impl IntoIterator<Item = S>,
    ) -> Self {
        Self { config, separators: separators.into_iter().map(Into::into).collect() }
    }

    /// The custom separators (never changed by splitting).
    pub fn separators(&self) -> &[String] {
        &self.separators
    }
}

impl TextSplitter for JSFrameworkTextSplitter {
    fn split_text(&self, text: &str) -> Result<Vec<String>> {
        let regex = OPENING_TAG.as_ref().map_err(|e| Error::InvalidInput(e.clone()))?;
        let mut tags: Vec<String> = Vec::new();
        for tag in crate::pyregex::findall_group1(regex, text)? {
            if !tags.contains(&tag) {
                tags.push(tag);
            }
        }
        let mut separators: Vec<String> = self.separators.clone();
        separators.extend(JS_SEPARATORS.iter().map(|s| (*s).to_owned()));
        separators.extend(tags.iter().map(|tag| format!("<{tag}")));
        separators.extend(["<>", "\n\n", "&&\n", "||\n"].map(String::from));
        let keep = self.config.keep_separator_or(KeepSeparator::Start);
        let compiled = Separator::compile_all(&separators, false, keep);
        split_recursive(&self.config, keep, text, &compiled)
    }

    fn config(&self) -> &SplitterConfig {
        &self.config
    }
}
