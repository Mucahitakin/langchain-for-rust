//! Characters for the terminal, Python's `Glyphs`.

use crate::env::Env;

/// Glyphs used in output, with a Unicode and an ASCII set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Glyphs {
    /// `✓` or `[OK]`.
    pub checkmark: &'static str,
    /// `✗` or `[X]`.
    pub error: &'static str,
    /// `⚠` or `[!]`.
    pub warning: &'static str,
    /// `🔧` or `[T]`.
    pub tool: &'static str,
    /// `•` or `-`.
    pub bullet: &'static str,
    /// `…` or `...`.
    pub ellipsis: &'static str,
    /// `›` or `>`.
    pub cursor: &'static str,
}

/// Python's `UNICODE_GLYPHS`.
pub const UNICODE_GLYPHS: Glyphs = Glyphs {
    checkmark: "✓",
    error: "✗",
    warning: "⚠",
    tool: "🔧",
    bullet: "•",
    ellipsis: "…",
    cursor: "›",
};

/// Python's `ASCII_GLYPHS`.
pub const ASCII_GLYPHS: Glyphs = Glyphs {
    checkmark: "[OK]",
    error: "[X]",
    warning: "[!]",
    tool: "[T]",
    bullet: "-",
    ellipsis: "...",
    cursor: ">",
};

impl Glyphs {
    /// The set for this environment, Python's `get_glyphs`:
    /// `DEEPAGENTS_CODE_UI_CHARSET_MODE` (or `UI_CHARSET_MODE`) of `unicode`
    /// or `ascii`, else `auto`.
    ///
    /// For `auto`, Python asks the encoding of `sys.stdout`; Rust always
    /// writes UTF-8, so `auto` is Unicode unless `LANG`/`LC_ALL` name a
    /// non-UTF-8 locale.
    pub fn detect(env: &Env) -> Self {
        let mode = env
            .get("DEEPAGENTS_CODE_UI_CHARSET_MODE")
            .or_else(|| env.get("UI_CHARSET_MODE"))
            .filter(|mode| !mode.is_empty())
            .unwrap_or("auto")
            .to_lowercase();
        match mode.as_str() {
            "unicode" => UNICODE_GLYPHS,
            "ascii" => ASCII_GLYPHS,
            _ => {
                let lang = env
                    .get("LANG")
                    .filter(|l| !l.is_empty())
                    .or_else(|| env.get("LC_ALL"))
                    .unwrap_or("");
                if lang.is_empty() || lang.to_lowercase().contains("utf") {
                    UNICODE_GLYPHS
                } else {
                    ASCII_GLYPHS
                }
            }
        }
    }
}
