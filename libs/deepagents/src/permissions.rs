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
    /// Ask for approval, like a tool that requires it, Python's
    /// `"interrupt"`. A listing, search, or delete asks when what it may
    /// reach below its path overlaps the rule's, or when it names no path.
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
pub struct Permissions(Vec<Rule>);

/// A compiled [`Permission`].
#[derive(Debug, Clone)]
struct Rule {
    operations: Vec<Operation>,
    set: GlobSet,
    /// The patterns, in the order of `set`.
    patterns: Vec<String>,
    access: Access,
}

/// Python's list equality of `FilesystemPermission` rules: the same
/// operations, paths, and decisions, in the same order.
impl PartialEq for Permissions {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && self.0.iter().zip(&other.0).all(|(a, b)| {
                a.operations == b.operations && a.patterns == b.patterns && a.access == b.access
            })
    }
}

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
            Ok(Rule { operations: rule.operations, set, patterns: rule.paths, access: rule.access })
        };
        Ok(Self(rules.into_iter().map(compile).collect::<Result<_>>()?))
    }

    /// Decides about one path.
    pub fn check(&self, operation: Operation, path: &VirtualPath) -> Access {
        self.rule(operation, path).map_or(Access::Allow, |rule| rule.access)
    }

    /// The rule that decides about one path.
    fn rule(&self, operation: Operation, path: &VirtualPath) -> Option<&Rule> {
        self.0
            .iter()
            .find(|rule| rule.operations.contains(&operation) && rule.set.is_match(path.as_str()))
    }

    /// The patterns of the rule that denies `operation` on `path`, Python's
    /// `_find_delete_deny_patterns_for_leaf`; empty if it is not denied.
    pub(crate) fn deny_patterns(&self, operation: Operation, path: &VirtualPath) -> Vec<&str> {
        let Some(rule) = self.rule(operation, path).filter(|rule| rule.access == Access::Deny)
        else {
            return Vec::new();
        };
        let matches = rule.set.matches(path.as_str());
        matches
            .into_iter()
            .filter_map(|index| rule.patterns.get(index))
            .map(String::as_str)
            .collect()
    }

    /// Whether there are no rules.
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Deny-write patterns that block deleting `target`, Python's
    /// `_find_delete_deny_patterns`.
    ///
    /// Without entries below it (`has_descendants` false, only once the
    /// backend confirmed a plain file) the first matching rule decides, as for
    /// writing. Otherwise every rule denying writes counts, whatever the rules
    /// before it decide: a literal pattern blocks when its subtree and the
    /// target's overlap, in either direction; a wildcard pattern when it
    /// matches the target, its anchor lies inside the target, or it could
    /// match the target's descendants or an ancestor between its anchor and
    /// the target. Sibling globs that can never match inside the target, such
    /// as `/work/*.log` for `/work/notes.txt`, do not block.
    pub(crate) fn delete_deny_patterns(
        &self,
        target: &VirtualPath,
        has_descendants: bool,
    ) -> Vec<&str> {
        if !has_descendants {
            return self.deny_patterns(Operation::Write, target);
        }
        let mut denying: Vec<&str> = Vec::new();
        for rule in &self.0 {
            if rule.access != Access::Deny || !rule.operations.contains(&Operation::Write) {
                continue;
            }
            for (index, pattern) in rule.patterns.iter().enumerate() {
                if denying.contains(&pattern.as_str()) {
                    continue;
                }
                let anchor = glob_anchor(pattern);
                let overlaps = if pattern.contains(GLOB_WILDCARD_CHARS) {
                    let matches = |path: &str| rule.set.matches(path).contains(&index);
                    wildcard_delete_overlap(pattern, &anchor, target.as_str(), matches)
                } else {
                    paths_overlap(target.as_str(), &anchor)
                };
                if overlaps {
                    denying.push(pattern);
                }
            }
        }
        denying
    }

    /// Whether a call that works on everything below `path` reaches a rule
    /// asking about `operation`, Python's `_make_bulk_when_predicate`: the
    /// subtree of the path and that of the rule's anchor overlap.
    pub(crate) fn asks_within(&self, operation: Operation, path: &VirtualPath) -> bool {
        self.ask_anchors(operation).any(|anchor| paths_overlap(path.as_str(), &anchor))
    }

    /// Whether any rule asks about `operation`.
    pub(crate) fn may_ask(&self, operation: Operation) -> bool {
        self.ask_anchors(operation).next().is_some()
    }

    /// Python's `_bulk_pattern_fires`: whether a `glob` pattern reaches what
    /// a rule asks about wherever it is searched from. An absolute pattern
    /// is checked by its anchor; a relative one that climbs with `..` cannot
    /// be localized.
    pub(crate) fn pattern_may_ask(&self, operation: Operation, pattern: &str) -> bool {
        let pattern = pattern.replace('\\', "/");
        if pattern.starts_with('/') {
            let own = glob_anchor(&pattern);
            return self.ask_anchors(operation).any(|anchor| paths_overlap(&own, &anchor));
        }
        pattern.split('/').any(|part| part == "..")
    }

    /// The anchors of the patterns of the rules asking about `operation`.
    fn ask_anchors(&self, operation: Operation) -> impl Iterator<Item = String> + '_ {
        self.0
            .iter()
            .filter(move |rule| rule.access == Access::Ask && rule.operations.contains(&operation))
            .flat_map(|rule| &rule.patterns)
            .map(|pattern| glob_anchor(pattern))
    }
}

/// Python's `_GLOB_WILDCARD_CHARS`.
const GLOB_WILDCARD_CHARS: [char; 4] = ['*', '?', '[', '{'];

/// The components of an absolute path, as `PurePosixPath(path).parts`
/// without the root.
fn components(path: &str) -> Vec<&str> {
    path.split('/').filter(|part| !part.is_empty() && *part != ".").collect()
}

/// Python's `_glob_anchor`: the longest leading directory of `pattern`
/// without wildcards, `/` when it starts with one.
pub(crate) fn glob_anchor(pattern: &str) -> String {
    let safe: Vec<&str> = components(pattern)
        .into_iter()
        .take_while(|part| !part.contains(GLOB_WILDCARD_CHARS))
        .collect();
    format!("/{}", safe.join("/"))
}

/// Whether `path` is `base` or below it, component by component, as
/// `PurePosixPath.is_relative_to`. As the deny and ask rules do, upper and
/// lower case are not told apart.
fn is_within(path: &str, base: &str) -> bool {
    let (path, base) = (components(path), components(base));
    base.len() <= path.len()
        && base.iter().zip(&path).all(|(base, part)| base.to_lowercase() == part.to_lowercase())
}

/// Python's `_paths_overlap`: one subtree contains the other.
fn paths_overlap(path: &str, anchor: &str) -> bool {
    is_within(path, anchor) || is_within(anchor, path)
}

/// Python's `_wildcard_delete_overlap`: whether the matches of a wildcard
/// pattern intersect the subtree deleted at `target`. `matches` matches a
/// path against the pattern.
fn wildcard_delete_overlap(
    pattern: &str,
    anchor: &str,
    target: &str,
    matches: impl Fn(&str) -> bool,
) -> bool {
    // Anchored at the root, such as `/**/x`: it can match anywhere.
    if anchor == "/" || matches(target) || is_within(anchor, target) {
        return true;
    }
    if !is_within(target, anchor) {
        return false;
    }
    // Below the anchor, only a single component without `**` has a fixed
    // depth; others could match descendants of the target.
    let anchor_parts = components(anchor).len();
    let pattern_parts = components(pattern);
    let suffix = pattern_parts.get(anchor_parts..).unwrap_or_default();
    if suffix.len() != 1 || suffix.iter().any(|part| part.contains("**")) {
        return true;
    }
    // An ancestor of the target that matches is a denied directory around it.
    let target_parts = components(target);
    (anchor_parts..target_parts.len())
        .any(|depth| matches(&format!("/{}", target_parts[..depth].join("/"))))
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
