//! The theme registry and theme-name resolution, Python's `theme` registry
//! and `configuration/theme_resolution.py`.

use super::casefold;
use super::value::PyValue;

/// Python's `theme.DEFAULT_THEME`.
pub const DEFAULT_THEME: &str = "langchain";

/// Textual's `BUILTIN_THEMES`, in registry order.
const TEXTUAL_THEMES: [&str; 21] = [
    "textual-dark",
    "textual-light",
    "nord",
    "gruvbox",
    "catppuccin-mocha",
    "dracula",
    "tokyo-night",
    "monokai",
    "flexoki",
    "catppuccin-latte",
    "catppuccin-frappe",
    "catppuccin-macchiato",
    "solarized-light",
    "solarized-dark",
    "rose-pine",
    "rose-pine-moon",
    "rose-pine-dawn",
    "atom-one-dark",
    "atom-one-light",
    "ansi-dark",
    "ansi-light",
];

/// Python's `_TEXTUAL_THEME_LABELS`.
const TEXTUAL_THEME_LABELS: [(&str, &str); 9] = [
    ("textual-dark", "Textual Dark"),
    ("textual-light", "Textual Light"),
    ("ansi-dark", "Terminal ANSI Dark"),
    ("ansi-light", "Terminal ANSI Light"),
    ("catppuccin-frappe", "Catppuccin Frappé"),
    ("rose-pine", "Rosé Pine"),
    ("rose-pine-dawn", "Rosé Pine Dawn"),
    ("rose-pine-moon", "Rosé Pine Moon"),
    ("tokyo-night", "Tokyo Night"),
];

/// `ThemeColors` field names.
const COLOR_FIELDS: [&str; 18] = [
    "primary",
    "secondary",
    "accent",
    "panel",
    "success",
    "warning",
    "error",
    "muted",
    "mode_bash",
    "mode_command",
    "mode_incognito",
    "skill",
    "skill_hover",
    "tool",
    "tool_hover",
    "foreground",
    "background",
    "surface",
];

/// One registered theme, Python's `ThemeEntry`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThemeEntry {
    /// The display label.
    pub label: String,
    /// Whether it is a user-defined theme.
    pub custom: bool,
    /// Python's `dark`.
    pub dark: bool,
    /// The resolved `ThemeColors`, `#RRGGBB` by field name in
    /// `COLOR_FIELDS` order (Python's `get_theme_colors`).
    pub colors: Vec<(String, String)>,
}

impl ThemeEntry {
    /// One color by `ThemeColors` field name.
    pub fn color(&self, field: &str) -> Option<&str> {
        self.colors.iter().find(|(k, _)| k == field).map(|(_, v)| v.as_str())
    }
}

/// Python's `DARK_COLORS`, in [`COLOR_FIELDS`] order.
const DARK_COLORS: [&str; 18] = [
    "#7AA2F7", "#BB9AF7", "#9ECE6A", "#25283B", "#9ECE6A", "#EB8B46", "#F7768E", "#545C7E",
    "#F7768E", "#BB9AF7", "#2DD4BF", "#A78BFA", "#C4B5FD", "#EB8B46", "#FFCB91", "#C0CAF5",
    "#11121D", "#1A1B2E",
];

/// Python's `LIGHT_COLORS`, in [`COLOR_FIELDS`] order.
const LIGHT_COLORS: [&str; 18] = [
    "#2E5EAA", "#7C3AED", "#3A7D0A", "#E0E1E6", "#3A7D0A", "#B45309", "#BE185D", "#6B7280",
    "#BE185D", "#7C3AED", "#0F766E", "#7C3AED", "#6D28D9", "#B45309", "#78350F", "#24283B",
    "#F5F5F7", "#EAEAEE",
];

/// Textual's built-in themes: `(name, dark, primary, secondary, warning,
/// error, success, accent, foreground, background, surface, panel)`; `""`
/// where the theme leaves the value to Textual's defaults or uses an ANSI
/// name (both fall back to the base palette, Python's `_hex_or`).
type TextualTheme = (&'static str, bool, [&'static str; 10]);
const TEXTUAL_PALETTES: [TextualTheme; 21] = [
    (
        "textual-dark",
        true,
        ["#0178D4", "#004578", "#ffa62b", "#ba3c5b", "#4EBF71", "#ffa62b", "#e0e0e0", "", "", ""],
    ),
    (
        "textual-light",
        false,
        [
            "#004578", "#0178D4", "#ffa62b", "#ba3c5b", "#4EBF71", "#ffa62b", "", "#E0E0E0",
            "#D8D8D8", "#D0D0D0",
        ],
    ),
    (
        "nord",
        true,
        [
            "#88C0D0", "#81A1C1", "#EBCB8B", "#BF616A", "#A3BE8C", "#B48EAD", "#D8DEE9", "#2E3440",
            "#3B4252", "#434C5E",
        ],
    ),
    (
        "gruvbox",
        true,
        [
            "#85A598", "#A89A85", "#fe8019", "#fb4934", "#b8bb26", "#fabd2f", "#fbf1c7", "#282828",
            "#3c3836", "#504945",
        ],
    ),
    (
        "catppuccin-mocha",
        true,
        [
            "#F5C2E7", "#cba6f7", "#FAE3B0", "#F28FAD", "#ABE9B3", "#fab387", "#cdd6f4", "#181825",
            "#313244", "#45475a",
        ],
    ),
    (
        "dracula",
        true,
        [
            "#BD93F9", "#6272A4", "#FFB86C", "#FF5555", "#50FA7B", "#FF79C6", "#F8F8F2", "#282A36",
            "#2B2E3B", "#313442",
        ],
    ),
    (
        "tokyo-night",
        true,
        [
            "#BB9AF7", "#7AA2F7", "#E0AF68", "#F7768E", "#9ECE6A", "#FF9E64", "#a9b1d6", "#1A1B26",
            "#24283B", "#414868",
        ],
    ),
    (
        "monokai",
        true,
        [
            "#AE81FF", "#F92672", "#FD971F", "#F92672", "#A6E22E", "#66D9EF", "#d6d6d6", "#272822",
            "#2e2e2e", "#3E3D32",
        ],
    ),
    (
        "flexoki",
        true,
        [
            "#205EA6", "#24837B", "#AD8301", "#AF3029", "#66800B", "#9B76C8", "#FFFCF0", "#100F0F",
            "#1C1B1A", "#282726",
        ],
    ),
    (
        "catppuccin-latte",
        false,
        [
            "#8839EF", "#DC8A78", "#DF8E1D", "#D20F39", "#40A02B", "#FE640B", "#4C4F69", "#EFF1F5",
            "#E6E9EF", "#CCD0DA",
        ],
    ),
    (
        "catppuccin-frappe",
        true,
        [
            "#CA9EE6", "#EF9F76", "#E5C890", "#E78284", "#A6D189", "#F4B8E4", "#C6D0F5", "#303446",
            "#414559", "#51576D",
        ],
    ),
    (
        "catppuccin-macchiato",
        true,
        [
            "#C6A0F6", "#F5A97F", "#EED49F", "#ED8796", "#A6DA95", "#F5BDE6", "#CAD3F5", "#24273A",
            "#363A4F", "#494D64",
        ],
    ),
    (
        "solarized-light",
        false,
        [
            "#268bd2", "#2aa198", "#cb4b16", "#dc322f", "#859900", "#6c71c4", "#586e75", "#fdf6e3",
            "#eee8d5", "#eee8d5",
        ],
    ),
    (
        "solarized-dark",
        true,
        [
            "#268bd2", "#2aa198", "#cb4b16", "#dc322f", "#859900", "#6c71c4", "#839496", "#002b36",
            "#073642", "#073642",
        ],
    ),
    (
        "rose-pine",
        true,
        [
            "#c4a7e7", "#31748f", "#f6c177", "#eb6f92", "#9ccfd8", "#ebbcba", "#e0def4", "#191724",
            "#1f1d2e", "#26233a",
        ],
    ),
    (
        "rose-pine-moon",
        true,
        [
            "#c4a7e7", "#3e8fb0", "#f6c177", "#eb6f92", "#9ccfd8", "#ea9a97", "#e0def4", "#232136",
            "#2a273f", "#393552",
        ],
    ),
    (
        "rose-pine-dawn",
        false,
        [
            "#907aa9", "#286983", "#ea9d34", "#b4637a", "#56949f", "#d7827e", "#575279", "#faf4ed",
            "#fffaf3", "#f2e9e1",
        ],
    ),
    (
        "atom-one-dark",
        true,
        [
            "#61AFEF", "#C678DD", "#DEB25B", "#F06262", "#62F062", "#A378C2", "#ABB2BF", "#282C34",
            "#3B414D", "#4F5666",
        ],
    ),
    (
        "atom-one-light",
        false,
        [
            "#4078F2", "#A626A4", "#D8D938", "#F23F3F", "#6CF23F", "#bf9232", "#383A42", "#FAFAFA",
            "#E0E0E0", "#CCCCCC",
        ],
    ),
    ("ansi-dark", true, ["", "", "", "", "", "", "", "", "", ""]),
    ("ansi-light", false, ["", "", "", "", "", "", "", "", "", ""]),
];

fn base_colors(dark: bool) -> Vec<(String, String)> {
    let base = if dark { DARK_COLORS } else { LIGHT_COLORS };
    COLOR_FIELDS.iter().zip(base).map(|(k, v)| ((*k).to_owned(), v.to_owned())).collect()
}

/// Python's `_colors_from_textual_theme` for a built-in Textual theme.
fn textual_colors(dark: bool, values: &[&str; 10]) -> Vec<(String, String)> {
    let [
        primary,
        secondary,
        warning,
        error,
        success,
        accent,
        foreground,
        background,
        surface,
        panel,
    ] = *values;
    let mut colors = base_colors(dark);
    let mut set = |field: &str, value: &str| {
        if is_hex_color(value)
            && let Some(slot) = colors.iter_mut().find(|(k, _)| k == field)
        {
            slot.1 = value.to_owned();
        }
    };
    set("primary", primary);
    set("secondary", secondary);
    set("accent", accent);
    set("panel", panel);
    set("success", success);
    set("warning", warning);
    set("error", error);
    set("mode_bash", error);
    set("mode_command", secondary);
    set("tool", warning);
    set("foreground", foreground);
    set("background", background);
    set("surface", surface);
    colors
}

/// Python's `ThemeColors.merged`.
fn merged(base: &[(String, String)], overrides: &[(&str, &str)]) -> Vec<(String, String)> {
    base.iter()
        .map(|(k, v)| {
            let value = overrides.iter().find(|(o, _)| o == k).map_or(v.as_str(), |(_, o)| *o);
            (k.clone(), value.to_owned())
        })
        .collect()
}

/// Registered themes by name, in registry order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThemeRegistry {
    entries: Vec<(String, ThemeEntry)>,
}

fn title(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut start = true;
    for c in text.chars() {
        if c.is_alphabetic() {
            if start {
                out.extend(c.to_uppercase());
            } else {
                out.extend(c.to_lowercase());
            }
            start = false;
        } else {
            out.push(c);
            start = true;
        }
    }
    out
}

fn is_hex_color(value: &str) -> bool {
    value.len() == 7 && value.starts_with('#') && value[1..].chars().all(|c| c.is_ascii_hexdigit())
}

impl ThemeRegistry {
    /// The built-in themes plus the `[themes]` table (managed policy merged
    /// over `config.toml`), Python's `_build_registry`.
    pub fn build(themes_section: Option<&PyValue>) -> Self {
        let mut entries: Vec<(String, ThemeEntry)> = vec![
            (
                "langchain".into(),
                ThemeEntry {
                    label: "LangChain Dark".into(),
                    custom: false,
                    dark: true,
                    colors: base_colors(true),
                },
            ),
            (
                "langchain-light".into(),
                ThemeEntry {
                    label: "LangChain Light".into(),
                    custom: false,
                    dark: false,
                    colors: base_colors(false),
                },
            ),
        ];
        for name in TEXTUAL_THEMES {
            let label = TEXTUAL_THEME_LABELS
                .iter()
                .find(|(key, _)| *key == name)
                .map_or_else(|| title(&name.replace('-', " ")), |(_, label)| (*label).to_owned());
            let (dark, colors) = TEXTUAL_PALETTES
                .iter()
                .find(|(n, _, _)| *n == name)
                .map_or((true, base_colors(true)), |(_, dark, values)| {
                    (*dark, textual_colors(*dark, values))
                });
            entries.push((name.to_owned(), ThemeEntry { label, custom: false, dark, colors }));
        }
        let builtin_count = entries.len();
        let Some(PyValue::Dict(themes)) = themes_section else { return Self { entries } };
        for (name, section) in themes {
            let Some(fields) = section.as_dict() else { continue };
            let colors_valid = fields.iter().all(|(key, value)| match value {
                PyValue::Str(text) if COLOR_FIELDS.contains(&key.as_str()) => is_hex_color(text),
                _ => true,
            });
            let overrides: Vec<(&str, &str)> = fields
                .iter()
                .filter_map(|(key, value)| match value {
                    PyValue::Str(text) if COLOR_FIELDS.contains(&key.as_str()) => {
                        Some((key.as_str(), text.as_str()))
                    }
                    _ => None,
                })
                .collect();
            if let Some(slot) = entries[..builtin_count].iter_mut().find(|(n, _)| n == name) {
                // Python's built-in override: colors only, and only the
                // LangChain themes read them (Textual's resolve live).
                if colors_valid
                    && !overrides.is_empty()
                    && matches!(name.as_str(), "langchain" | "langchain-light")
                {
                    slot.1.colors = merged(&slot.1.colors, &overrides);
                }
                continue;
            }
            let Some(PyValue::Str(label)) = section.get("label") else { continue };
            if label.trim().is_empty() || !colors_valid {
                continue;
            }
            let dark = matches!(section.get("dark"), Some(PyValue::Bool(true)));
            let entry = ThemeEntry {
                label: label.clone(),
                custom: true,
                dark,
                colors: merged(&base_colors(dark), &overrides),
            };
            match entries.iter_mut().find(|(n, _)| n == name) {
                Some(slot) => slot.1 = entry,
                None => entries.push((name.clone(), entry)),
            }
        }
        Self { entries }
    }

    /// Registered names and entries.
    pub fn entries(&self) -> &[(String, ThemeEntry)] {
        &self.entries
    }
}

/// Python's `resolve_theme_name`: a registered key by key or label,
/// case-insensitively, with `textual-ansi` migrated to `ansi-light`.
pub fn resolve_theme_name(value: &PyValue, registry: &ThemeRegistry) -> Option<String> {
    let PyValue::Str(raw) = value else { return None };
    let mut name = raw.trim();
    if name == "textual-ansi" {
        name = "ansi-light";
    }
    if registry.entries.iter().any(|(key, _)| key == name) {
        return Some(name.to_owned());
    }
    let folded = casefold(name);
    registry
        .entries
        .iter()
        .find(|(key, entry)| casefold(key) == folded || casefold(&entry.label) == folded)
        .map(|(key, _)| key.clone())
}

/// Python's `resolve_terminal_mapping`.
pub fn resolve_terminal_mapping(
    ui: &PyValue,
    term_program: &str,
    registry: &ThemeRegistry,
) -> Option<String> {
    let mapping = ui.get("terminal_themes")?;
    if !mapping.is_dict() || term_program.is_empty() {
        return None;
    }
    resolve_theme_name(mapping.get(term_program)?, registry)
}

#[cfg(test)]
mod palette_tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn textual_and_user_colors_follow_python() {
        let user = super::super::value::parse_toml(
            "[mine]\nlabel = \"Mine\"\ndark = true\nprimary = \"#112233\"\n[langchain]\nprimary = \"#445566\"\n",
        );
        let user = user.unwrap();
        let registry = ThemeRegistry::build(Some(&user));
        let get =
            |name: &str| registry.entries().iter().find(|(k, _)| k == name).unwrap().1.clone();
        let nord = get("nord");
        assert!(nord.dark);
        assert_eq!(nord.color("primary"), Some("#88C0D0"));
        assert_eq!(nord.color("mode_bash"), Some("#BF616A"));
        assert_eq!(nord.color("muted"), Some("#545C7E"));
        let ansi = get("ansi-light");
        assert_eq!(ansi.color("primary"), Some("#2E5EAA"));
        let mine = get("mine");
        assert!(mine.custom && mine.dark);
        assert_eq!(mine.color("primary"), Some("#112233"));
        assert_eq!(mine.color("secondary"), Some("#BB9AF7"));
        assert_eq!(get("langchain").color("primary"), Some("#445566"));
    }
}
