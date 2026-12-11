//! Command-line arguments, Python's `build_parser` and `parse_args`, on the
//! [`argparse`] port.

use serde_json::Value;

use crate::argparse::{self, Kind, ParserSpec, Stop, Values};

/// Parsed options by destination, Python's `argparse.Namespace`: the main
/// parser's and every subcommand's values in one map, as argparse merges
/// them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Namespace {
    values: Values,
}

impl Namespace {
    /// A namespace of these values.
    pub fn new(values: Values) -> Self {
        Self { values }
    }

    /// A value.
    pub fn get(&self, dest: &str) -> Option<&Value> {
        self.values.get(dest).filter(|v| !v.is_null())
    }

    /// A flag; false when absent.
    pub fn flag(&self, dest: &str) -> bool {
        matches!(self.values.get(dest), Some(Value::Bool(true)))
    }

    /// A tri-state flag: `None` when absent or `None`.
    pub fn tri(&self, dest: &str) -> Option<bool> {
        self.values.get(dest).and_then(Value::as_bool)
    }

    /// A string value.
    pub fn text(&self, dest: &str) -> Option<&str> {
        self.values.get(dest).and_then(Value::as_str)
    }

    /// An integer value.
    pub fn int(&self, dest: &str) -> Option<i64> {
        self.values.get(dest).and_then(Value::as_i64)
    }

    /// Repeated values.
    pub fn list(&self, dest: &str) -> Vec<String> {
        match self.values.get(dest) {
            Some(Value::Array(items)) => {
                items.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect()
            }
            _ => Vec::new(),
        }
    }

    /// Sets a value, as code after parsing does in Python.
    pub fn set_text(&mut self, dest: &str, value: impl Into<String>) {
        self.values.insert(dest.into(), Value::String(value.into()));
    }

    /// Sets any value.
    pub fn set(&mut self, dest: &str, value: Value) {
        self.values.insert(dest.into(), value);
    }

    /// All values.
    pub fn values(&self) -> &Values {
        &self.values
    }
}

/// The parsed command line.
#[derive(Debug, Clone, PartialEq)]
pub struct Args {
    /// Every value, Python's namespace.
    pub main: Namespace,
    /// The subcommand path with aliases resolved, such as
    /// `["threads", "list"]`; empty for a session.
    pub command: Vec<String>,
}

impl Args {
    /// The subcommand path joined by spaces.
    pub fn command_path(&self) -> String {
        self.command.join(" ")
    }
}

/// A usage error (exit code 2), help to show (exit code 0), or the version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseOutcome {
    /// `error: ...` of the parser at this path.
    Error {
        /// The parser's subcommand path.
        parser: &'static str,
        /// The message.
        message: String,
    },
    /// `-h` of the parser at this path.
    Help {
        /// The parser's subcommand path.
        parser: &'static str,
        /// argparse's generated help rather than the command line's screen.
        argparse_help: bool,
    },
    /// `-v`/`--version`.
    Version,
}

/// The subcommand path from the namespace: each parser's subcommand `dest`
/// with aliases mapped to the primary name.
fn command_path(ns: &Values) -> Vec<String> {
    let mut path = Vec::new();
    let mut parser: &ParserSpec = &argparse::spec::P_MAIN;
    while let Some(action) = parser.actions.iter().find(|a| a.kind == Kind::SubParsers) {
        let Some(name) = ns.get(action.dest).and_then(Value::as_str) else { break };
        let Some(sub) =
            action.subparsers.iter().find(|s| s.name == name || s.aliases.contains(&name))
        else {
            break;
        };
        path.push(sub.name.to_owned());
        parser = sub.parser;
    }
    path
}

/// Parses the arguments after the program name.
///
/// # Errors
///
/// A usage error, a request for help, or the version.
pub fn parse_args(argv: &[String]) -> Result<Args, ParseOutcome> {
    match argparse::parse_args(argv) {
        Ok(values) => {
            let command = command_path(&values);
            Ok(Args { main: Namespace::new(values), command })
        }
        Err(Stop::Error { parser, message }) => Err(ParseOutcome::Error { parser, message }),
        Err(Stop::Help { parser, argparse_help }) => {
            Err(ParseOutcome::Help { parser, argparse_help })
        }
        Err(Stop::Version) => Err(ParseOutcome::Version),
    }
}

/// Python's `positive_int`.
///
/// # Errors
///
/// argparse's message.
pub fn positive_int(value: &str) -> Result<u64, String> {
    let parsed = argparse::py_int(value)
        .ok_or_else(|| format!("invalid int value: {}", argparse::py_repr(value)))?;
    if parsed < 1 {
        return Err(format!("must be a positive integer (>= 1), got {parsed}"));
    }
    u64::try_from(parsed).map_err(|e| e.to_string())
}

/// Python's `non_negative_int`.
///
/// # Errors
///
/// argparse's message.
pub fn non_negative_int(value: &str) -> Result<u64, String> {
    let parsed = argparse::py_int(value)
        .ok_or_else(|| format!("invalid int value: {}", argparse::py_repr(value)))?;
    if parsed < 0 {
        return Err(format!("must be a non-negative integer (>= 0), got {parsed}"));
    }
    u64::try_from(parsed).map_err(|e| e.to_string())
}
