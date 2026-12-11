//! What a subcommand gets from the command line: the parsed arguments and
//! the environment of this run.

use std::path::Path;

use crate::args::Namespace;
use crate::cli::Stdin;
use crate::config::Config;
use crate::env::Env;
use crate::glyphs::Glyphs;
use crate::paths::Paths;

/// The context of a subcommand, Python's `args` plus the module globals
/// (`PATHS`, the active environment, the console) it reads.
#[derive(Debug, Clone, Copy)]
pub struct CommandContext<'a> {
    /// The parsed namespace (all subparser values merged in).
    pub ns: &'a Namespace,
    /// The canonical command path, aliases resolved (`"skills list"`).
    pub command: &'a str,
    /// The profile directories.
    pub paths: &'a Paths,
    /// `config.toml`.
    pub config: &'a Config,
    /// The environment snapshot (`.env` files and stored credentials applied).
    pub env: &'a Env,
    /// The working directory.
    pub cwd: &'a Path,
    /// `--json`.
    pub json_output: bool,
    /// Standard input.
    pub stdin: &'a Stdin,
    /// Standard output is a terminal.
    pub stdout_is_terminal: bool,
    /// The command name, `dcode` or `deepagents-code`.
    pub prog: &'a str,
    /// Glyphs for the terminal's charset.
    pub glyphs: &'a Glyphs,
    /// argparse's formatter width.
    pub width: usize,
}
