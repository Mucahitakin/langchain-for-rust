//! Paths as the model sees them.

use std::fmt;

use langchain::{Error, Result};

/// A normalized absolute path with `/` between its parts, independent of the
/// operating system. It never contains `..` or anything else with a special
/// meaning to a file system.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VirtualPath(String);

impl VirtualPath {
    /// Checks and normalizes a path. The leading `/` may be missing.
    pub fn parse(path: &str) -> Result<Self> {
        let mut normal = String::with_capacity(path.len() + 1);
        for part in path.split('/').filter(|part| !part.is_empty() && *part != ".") {
            check(part).map_err(|why| Error::Tool(format!("invalid path: {why}")))?;
            normal.push('/');
            normal.push_str(part);
        }
        if normal.len() > 4096 {
            return Err(Error::Tool("invalid path: it is too long".into()));
        }
        if normal.is_empty() {
            normal.push('/');
        }
        Ok(Self(normal))
    }

    /// The top directory.
    pub fn root() -> Self {
        Self("/".into())
    }

    /// The path, starting with `/`.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The path without the leading `/`; empty for the top directory.
    pub fn relative(&self) -> &str {
        &self.0[1..]
    }

    /// The last part; empty for the top directory.
    pub fn name(&self) -> &str {
        self.0.rsplit('/').next().unwrap_or_default()
    }

    /// Adds a relative path.
    pub fn join(&self, path: &str) -> Result<Self> {
        Self::parse(&format!("{}/{path}", self.0))
    }

    /// Returns the rest as an absolute path if this is `dir` or below it.
    pub fn within(&self, dir: &Self) -> Option<Self> {
        if dir.0 == "/" {
            return Some(self.clone());
        }
        match self.0.strip_prefix(&dir.0)? {
            "" => Some(Self::root()),
            rest if rest.starts_with('/') => Some(Self(rest.to_owned())),
            _ => None,
        }
    }
}

impl fmt::Display for VirtualPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

fn check(part: &str) -> Result<(), &'static str> {
    if part == ".." {
        return Err("`..` is not allowed");
    }
    // `\` and `:` separate directories, drives, and streams on Windows.
    if part.chars().any(|c| c.is_control() || matches!(c, '\\' | ':')) {
        return Err("it contains a character that is not allowed");
    }
    // Windows drops these, so that two spellings would name one file.
    if part.ends_with(['.', ' ']) {
        return Err("a name ends with a dot or space");
    }
    let stem = part.split('.').next().unwrap_or(part).trim_end().to_ascii_uppercase();
    let numbered = |prefix: &str| {
        stem.strip_prefix(prefix).is_some_and(|n| {
            n.chars().count() == 1 && n.chars().all(|c| c.is_ascii_digit() || "¹²³".contains(c))
        })
    };
    if matches!(&*stem, "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$")
        || numbered("COM")
        || numbered("LPT")
    {
        return Err("a name is reserved for a device");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_or_rejects() {
        let parse = |p: &str| VirtualPath::parse(p).map(|p| p.0);
        for (path, expected) in
            [("", "/"), ("/", "/"), ("a//b/./c/", "/a/b/c"), ("/.env", "/.env"), ("/ş", "/ş")]
        {
            assert_eq!(parse(path).unwrap(), expected);
        }
        for path in [
            "..",
            "/a/../b",
            "C:/x",
            "a\\b",
            "x:stream",
            "a\0",
            "a\n",
            "a.",
            "a ",
            "nul",
            "/x/COM1.txt",
            "con .txt",
        ] {
            assert!(parse(path).is_err(), "{path:?}");
        }
    }

    #[test]
    fn knows_what_is_inside() {
        let path = |p| VirtualPath::parse(p).unwrap();
        assert_eq!(path("/a/b").within(&path("/a")), Some(path("/b")));
        assert_eq!(path("/a").within(&path("/a")), Some(path("/")));
        assert_eq!(path("/ab").within(&path("/a")), None);
    }
}
