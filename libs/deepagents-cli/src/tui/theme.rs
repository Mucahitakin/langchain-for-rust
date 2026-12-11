//! Colors of the TUI: the live palette of the active theme, Python's
//! `get_theme_colors` (the `langchain` theme until one is applied).

use std::sync::RwLock;

use ratatui::style::{Color, Modifier, Style};

/// The semantic colors of one theme, Python's `ThemeColors` (plus the diff
/// backgrounds and border the TUI paints).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Palette {
    /// `primary`.
    pub primary: Color,
    /// `secondary` (and `mode_command`).
    pub secondary: Color,
    /// `success`.
    pub success: Color,
    /// `warning` (and `tool`).
    pub warning: Color,
    /// `error` (and `mode_bash`).
    pub error: Color,
    /// `muted`.
    pub muted: Color,
    /// `mode_incognito`.
    pub incognito: Color,
    /// `skill`.
    pub skill: Color,
    /// `foreground`.
    pub foreground: Color,
    /// `panel`.
    pub panel: Color,
    /// The border (`LC_BORDER_LT` / `LC_LIGHT_BORDER`).
    pub border: Color,
    /// Diff added background.
    pub added_bg: Color,
    /// Diff removed background.
    pub removed_bg: Color,
}

/// Python's `DARK_COLORS` as the TUI paints them.
pub const DARK: Palette = Palette {
    primary: Color::Rgb(0x7A, 0xA2, 0xF7),
    secondary: Color::Rgb(0xBB, 0x9A, 0xF7),
    success: Color::Rgb(0x9E, 0xCE, 0x6A),
    warning: Color::Rgb(0xEB, 0x8B, 0x46),
    error: Color::Rgb(0xF7, 0x76, 0x8E),
    muted: Color::Rgb(0x54, 0x5C, 0x7E),
    incognito: Color::Rgb(0x2D, 0xD4, 0xBF),
    skill: Color::Rgb(0xA7, 0x8B, 0xFA),
    foreground: Color::Rgb(0xC0, 0xCA, 0xF5),
    panel: Color::Rgb(0x25, 0x28, 0x3B),
    border: Color::Rgb(0x3A, 0x3E, 0x57),
    added_bg: Color::Rgb(0x1F, 0x3A, 0x2A),
    removed_bg: Color::Rgb(0x3D, 0x1F, 0x29),
};

/// Python's `LIGHT_COLORS` as the TUI paints them.
pub const LIGHT: Palette = Palette {
    primary: Color::Rgb(0x2E, 0x5E, 0xAA),
    secondary: Color::Rgb(0x7C, 0x3A, 0xED),
    success: Color::Rgb(0x3A, 0x7D, 0x0A),
    warning: Color::Rgb(0xB4, 0x53, 0x09),
    error: Color::Rgb(0xBE, 0x18, 0x5D),
    muted: Color::Rgb(0x6B, 0x72, 0x80),
    incognito: Color::Rgb(0x0F, 0x76, 0x6E),
    skill: Color::Rgb(0x7C, 0x3A, 0xED),
    foreground: Color::Rgb(0x24, 0x28, 0x3B),
    panel: Color::Rgb(0xE0, 0xE1, 0xE6),
    border: Color::Rgb(0xC8, 0xCA, 0xD0),
    added_bg: Color::Rgb(0xDC, 0xFC, 0xE7),
    removed_bg: Color::Rgb(0xFE, 0xE2, 0xE2),
};

static ACTIVE: RwLock<Palette> = RwLock::new(DARK);

fn hex(value: Option<&str>, fallback: Color) -> Color {
    let Some(value) = value.and_then(|v| v.strip_prefix('#')).filter(|v| v.len() == 6) else {
        return fallback;
    };
    let byte = |i: usize| u8::from_str_radix(value.get(i..i + 2).unwrap_or("zz"), 16);
    match (byte(0), byte(2), byte(4)) {
        (Ok(r), Ok(g), Ok(b)) => Color::Rgb(r, g, b),
        _ => fallback,
    }
}

impl Palette {
    /// The palette of a registered theme.
    pub fn of(entry: &crate::configuration::ThemeEntry) -> Self {
        let base = if entry.dark { DARK } else { LIGHT };
        Self {
            primary: hex(entry.color("primary"), base.primary),
            secondary: hex(entry.color("secondary"), base.secondary),
            success: hex(entry.color("success"), base.success),
            warning: hex(entry.color("warning"), base.warning),
            error: hex(entry.color("error"), base.error),
            muted: hex(entry.color("muted"), base.muted),
            incognito: hex(entry.color("mode_incognito"), base.incognito),
            skill: hex(entry.color("skill"), base.skill),
            foreground: hex(entry.color("foreground"), base.foreground),
            panel: hex(entry.color("panel"), base.panel),
            border: base.border,
            added_bg: base.added_bg,
            removed_bg: base.removed_bg,
        }
    }
}

/// Applies a palette to everything drawn from now on.
pub fn set_palette(palette: Palette) {
    if let Ok(mut active) = ACTIVE.write() {
        *active = palette;
    }
}

/// The active palette.
pub fn palette() -> Palette {
    ACTIVE.read().map_or(DARK, |p| *p)
}

/// `primary`.
pub fn primary() -> Color {
    palette().primary
}
/// `secondary` and `mode_command`.
pub fn secondary() -> Color {
    palette().secondary
}
/// `success`.
pub fn success() -> Color {
    palette().success
}
/// `warning` and `tool`.
pub fn warning() -> Color {
    palette().warning
}
/// `error` and `mode_bash`.
pub fn error() -> Color {
    palette().error
}
/// `muted`.
pub fn muted() -> Color {
    palette().muted
}
/// `mode_incognito`.
pub fn incognito() -> Color {
    palette().incognito
}
/// `skill`.
pub fn skill() -> Color {
    palette().skill
}
/// The foreground.
pub fn foreground() -> Color {
    palette().foreground
}
/// `panel`.
pub fn panel() -> Color {
    palette().panel
}
/// The border.
pub fn border() -> Color {
    palette().border
}
/// Diff added background.
pub fn added_bg() -> Color {
    palette().added_bg
}
/// Diff removed background.
pub fn removed_bg() -> Color {
    palette().removed_bg
}

/// Rich's `dim`.
pub fn dim() -> Style {
    Style::default().add_modifier(Modifier::DIM)
}

/// Rich's `bold`.
pub fn bold() -> Style {
    Style::default().add_modifier(Modifier::BOLD)
}

/// Rich's `italic`.
pub fn italic() -> Style {
    Style::default().add_modifier(Modifier::ITALIC)
}

/// A foreground color.
pub fn fg(color: Color) -> Style {
    Style::default().fg(color)
}
