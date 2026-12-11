//! Help screens, Python's `ui.show_*_help`.

use crate::paths::Paths;

#[path = "help_texts.rs"]
mod texts;

/// The documentation link.
pub const DOCS_URL: &str = "https://docs.langchain.com/oss/python/deepagents/code";

/// Command groups whose bare invocation shows their help, Python's
/// `_HELP_SPECS` (`config` acts without a subcommand). Returns the parser
/// path whose screen to show.
pub fn bare_group(path: &str) -> Option<&'static str> {
    Some(match path {
        "help" => "help",
        "agents" => "agents",
        "skills" => "skills",
        "plugin" => "plugin",
        "threads" => "threads",
        "mcp" => "mcp",
        "auth" => "auth",
        "tools" => "tools",
        _ => return None,
    })
}

/// The help screen of a parser path (`""` for the main parser).
pub fn screen(path: &str, paths: &Paths, prog: &str, _width: usize) -> String {
    let path = if path.is_empty() { "" } else { path };
    let text = texts::SCREENS.iter().find(|(p, _)| *p == path).map_or("", |(_, t)| *t);
    let home = paths.display(&paths.root);
    text.replace("{VERSION}", crate::cli::VERSION).replace("{HOME}", &home).replace("{PROG}", prog)
}

/// The main help screen.
pub fn main_help(paths: &Paths) -> String {
    screen("", paths, "dcode", 78)
}
