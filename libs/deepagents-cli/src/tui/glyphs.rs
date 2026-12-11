//! The full glyph set of the TUI, Python's `Glyphs` of `config.py` (the CLI's
//! [`crate::glyphs::Glyphs`] only carries the subset the line output uses).

use crate::glyphs::{ASCII_GLYPHS, Glyphs};

/// Characters drawn by the TUI, with a Unicode and an ASCII set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TuiGlyphs {
    /// `⏺` or `(*)`.
    pub tool_prefix: &'static str,
    /// `…` or `...`.
    pub ellipsis: &'static str,
    /// `✓` or `[OK]`.
    pub checkmark: &'static str,
    /// `✗` or `[X]`.
    pub error: &'static str,
    /// `○` or `[ ]`.
    pub circle_empty: &'static str,
    /// `●` or `[*]`.
    pub circle_filled: &'static str,
    /// `■` or `[#]`.
    pub square_filled: &'static str,
    /// `⎿` or `L`.
    pub output_prefix: &'static str,
    /// Spinner frames.
    pub spinner_frames: &'static [&'static str],
    /// `⏸` or `||`.
    pub pause: &'static str,
    /// `⚠` or `[!]`.
    pub warning: &'static str,
    /// `↑` or `^`.
    pub arrow_up: &'static str,
    /// `↓` or `v`.
    pub arrow_down: &'static str,
    /// `→` or `->`.
    pub arrow_right: &'static str,
    /// `·` or `|`.
    pub separator: &'static str,
    /// `├` or `|-`.
    pub tree_branch: &'static str,
    /// `└` or `` `- ``.
    pub tree_last: &'static str,
    /// `•` or `-`.
    pub bullet: &'static str,
    /// `›` or `>`.
    pub cursor: &'static str,
    /// Python's `checkbox_empty`.
    pub checkbox_empty: &'static str,
    /// Python's `checkbox_checked`.
    pub checkbox_checked: &'static str,
    /// `▾` or `v`, Python's `disclosure_expanded`.
    pub disclosure_expanded: &'static str,
    /// `▸` or `>`, Python's `disclosure_collapsed`.
    pub disclosure_collapsed: &'static str,
    /// `─` or `-`.
    pub box_horizontal: &'static str,
    /// `⋮` or `:`.
    pub hunk_break: &'static str,
    /// `↗` or `git:`.
    pub git_branch: &'static str,
    /// `…` or `.`, the gutter of a wrapped diff row.
    pub line_continuation: &'static str,
    /// The left border of transcript rows, Textual's `border-left: wide`.
    pub border_left: &'static str,
    /// The ASCII set is in use.
    pub ascii: bool,
}

/// Python's `UNICODE_GLYPHS`.
pub const UNICODE: TuiGlyphs = TuiGlyphs {
    tool_prefix: "⏺",
    ellipsis: "…",
    checkmark: "✓",
    error: "✗",
    circle_empty: "○",
    circle_filled: "●",
    square_filled: "■",
    output_prefix: "⎿",
    spinner_frames: &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"],
    pause: "⏸",
    warning: "⚠",
    arrow_up: "↑",
    arrow_down: "↓",
    arrow_right: "→",
    separator: "·",
    tree_branch: "├",
    tree_last: "└",
    bullet: "•",
    cursor: "›",
    checkbox_empty: "☐",
    checkbox_checked: "☑",
    disclosure_expanded: "\u{25be}",
    disclosure_collapsed: "\u{25b8}",
    box_horizontal: "─",
    hunk_break: "⋮",
    git_branch: "↗",
    line_continuation: "…",
    border_left: "▌",
    ascii: false,
};

/// Python's `ASCII_GLYPHS`.
pub const ASCII: TuiGlyphs = TuiGlyphs {
    tool_prefix: "(*)",
    ellipsis: "...",
    checkmark: "[OK]",
    error: "[X]",
    circle_empty: "[ ]",
    circle_filled: "[*]",
    square_filled: "[#]",
    output_prefix: "L",
    spinner_frames: &["(-)", "(\\)", "(|)", "(/)"],
    pause: "||",
    warning: "[!]",
    arrow_up: "^",
    arrow_down: "v",
    arrow_right: "->",
    separator: "|",
    tree_branch: "|-",
    tree_last: "`-",
    bullet: "-",
    cursor: ">",
    checkbox_empty: "[ ]",
    checkbox_checked: "[x]",
    disclosure_expanded: "v",
    disclosure_collapsed: ">",
    box_horizontal: "-",
    hunk_break: ":",
    git_branch: "git:",
    line_continuation: ".",
    border_left: "|",
    ascii: true,
};

impl TuiGlyphs {
    /// The set matching the CLI's detected [`Glyphs`].
    pub fn from_glyphs(glyphs: &Glyphs) -> Self {
        if *glyphs == ASCII_GLYPHS { ASCII } else { UNICODE }
    }
}
