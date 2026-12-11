//! JSON text as Python's `json.dumps` writes it.

use langchain_core::{Error, Result};
use serde::Serialize;

/// Separators and escaping of `json.dumps`.
#[derive(Clone, Copy)]
pub(crate) struct Style {
    /// `", "` and `": "` (Python's default) when `true`, `","` and `":"`
    /// (`separators=(",", ":")`) when `false`.
    pub spaced: bool,
    /// Escapes non-ASCII characters as `\uXXXX`, Python's default
    /// `ensure_ascii=True`.
    pub ascii: bool,
}

/// `json.dumps(value)`.
pub(crate) const DEFAULT: Style = Style { spaced: true, ascii: true };
/// `json.dumps(value, separators=(",", ":"))`.
pub(crate) const COMPACT: Style = Style { spaced: false, ascii: true };
/// `json.dumps(value, ensure_ascii=False)`.
pub(crate) const UNICODE: Style = Style { spaced: true, ascii: false };

/// `value` as `json.dumps` with `style` writes it.
pub(crate) fn dumps(value: &impl Serialize, style: Style) -> Result<String> {
    let mut out = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, Formatter(style));
    value.serialize(&mut serializer).map_err(|e| Error::InvalidInput(e.to_string()))?;
    String::from_utf8(out).map_err(|e| Error::InvalidInput(e.to_string()))
}

struct Formatter(Style);

impl serde_json::ser::Formatter for Formatter {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        match (first, self.0.spaced) {
            (true, _) => Ok(()),
            (false, true) => writer.write_all(b", "),
            (false, false) => writer.write_all(b","),
        }
    }

    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        match (first, self.0.spaced) {
            (true, _) => Ok(()),
            (false, true) => writer.write_all(b", "),
            (false, false) => writer.write_all(b","),
        }
    }

    fn begin_object_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
    ) -> std::io::Result<()> {
        writer.write_all(if self.0.spaced { b": " } else { b":" })
    }

    fn write_string_fragment<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        fragment: &str,
    ) -> std::io::Result<()> {
        if !self.0.ascii {
            return writer.write_all(fragment.as_bytes());
        }
        for c in fragment.chars() {
            if c.is_ascii() {
                writer.write_all(&[c as u8])?;
            } else {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    write!(writer, "\\u{unit:04x}")?;
                }
            }
        }
        Ok(())
    }
}
