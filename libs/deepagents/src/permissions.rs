//! Which files an agent may use.

use globset::{GlobBuilder, GlobSet, GlobSetBuilder};
use langchain::{Error, Result};

use crate::VirtualPath;

/// Kind of use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operation {
    /// Listing, reading, and searching.
    Read,
    /// Creating, editing, and deleting.
    Write,
}

/// What a rule decides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    /// Go ahead.
    Allow,
    /// Refuse. Listings and searches leave the file out.
    Deny,
    /// Ask for approval, like a tool that requires it. Listings and searches
    /// leave the file out.
    Ask,
}

/// A rule for some paths.
#[derive(Debug, Clone)]
pub struct Permission {
    /// Uses it applies to.
    pub operations: Vec<Operation>,
    /// Patterns for absolute paths: `*` and `?` stay within a directory, `**`
    /// crosses directories, and `{a,b}` is a choice. `/x/**` does not include
    /// `/x` itself.
    pub paths: Vec<String>,
    /// The decision.
    pub access: Access,
}

impl Permission {
    /// Creates a rule.
    pub fn new<'a>(
        access: Access,
        operations: &[Operation],
        paths: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        let paths = paths.into_iter().map(str::to_owned).collect();
        Self { operations: operations.to_vec(), paths, access }
    }
}

/// Ordered rules; the first one that matches decides, and without a match the
/// use is allowed. They cover the file tools only, not your own tools or
/// commands.
///
/// `Deny` and `Ask` ignore upper and lower case, because some file systems do.
#[derive(Debug, Clone, Default)]
pub struct Permissions(Vec<(Vec<Operation>, GlobSet, Access)>);

impl Permissions {
    /// Compiles rules.
    pub fn new(rules: impl IntoIterator<Item = Permission>) -> Result<Self> {
        let compile = |rule: Permission| {
            let mut set = GlobSetBuilder::new();
            for path in &rule.paths {
                if !path.starts_with('/') {
                    return Err(Error::Config(format!("pattern `{path}` must start with `/`")));
                }
                set.add(glob(path, rule.access != Access::Allow)?);
            }
            let set = set.build().map_err(|e| Error::Config(e.to_string()))?;
            Ok((rule.operations, set, rule.access))
        };
        Ok(Self(rules.into_iter().map(compile).collect::<Result<_>>()?))
    }

    /// Decides about one path.
    pub fn check(&self, operation: Operation, path: &VirtualPath) -> Access {
        self.0
            .iter()
            .find(|(operations, set, _)| {
                operations.contains(&operation) && set.is_match(path.as_str())
            })
            .map_or(Access::Allow, |(_, _, access)| *access)
    }
}

pub(crate) fn glob(pattern: &str, ignore_case: bool) -> Result<globset::Glob> {
    GlobBuilder::new(pattern)
        .literal_separator(true)
        .backslash_escape(true)
        .case_insensitive(ignore_case)
        .build()
        .map_err(|e| Error::InvalidInput(format!("invalid pattern: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_matching_rule_decides() {
        use Operation::*;
        let rules = Permissions::new([
            Permission::new(Access::Allow, &[Read], ["/secrets/public/*"]),
            Permission::new(Access::Deny, &[Read, Write], ["/secrets/**", "/**/.env"]),
            Permission::new(Access::Ask, &[Write], ["/src/**/*.{rs,toml}"]),
        ])
        .unwrap();
        for (operation, path, expected) in [
            (Read, "/secrets/public/a", Access::Allow),
            (Read, "/secrets/public/a/b", Access::Deny),
            (Write, "/secrets/public/a", Access::Deny),
            (Read, "/SECRETS/x", Access::Deny),
            (Read, "/.env", Access::Deny),
            (Read, "/a/b/.ENV", Access::Deny),
            (Write, "/src/a.rs", Access::Ask),
            (Write, "/src/a/b.toml", Access::Ask),
            (Read, "/src/a.rs", Access::Allow),
        ] {
            let path = VirtualPath::parse(path).unwrap();
            assert_eq!(rules.check(operation, &path), expected, "{path}");
        }
        assert!(Permissions::new([Permission::new(Access::Deny, &[Read], ["secrets"])]).is_err());
    }
}
