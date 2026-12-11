//! Leaving middleware out of assembled stacks, Python's
//! `_excluded_middleware.py`.

use std::collections::BTreeSet;
use std::sync::Arc;

use langchain::agents::middleware::Middleware;
use langchain::utils::python::repr_str;
use langchain::{Error, Result};

use super::HarnessProfile;
use super::harness::scaffolding_rejection;

/// Middleware the agent cannot work without, Python's
/// `_REQUIRED_MIDDLEWARE_NAMES`: `FilesystemMiddleware` backs the file tools
/// and enforces permissions, `SubAgentMiddleware` the `task` tool.
pub const REQUIRED_MIDDLEWARE_NAMES: [&str; 2] = ["FilesystemMiddleware", "SubAgentMiddleware"];

/// Python's `_validate_excluded_middleware_config`: fails when the profile
/// excludes required scaffolding.
pub fn validate_excluded_middleware_config(profile: &HarnessProfile) -> Result<()> {
    let forbidden: Vec<String> = profile
        .excluded_middleware
        .iter()
        .filter(|name| REQUIRED_MIDDLEWARE_NAMES.contains(&name.as_str()))
        .map(|name| format!("{} (string)", repr_str(name)))
        .collect();
    if forbidden.is_empty() { Ok(()) } else { Err(scaffolding_rejection(forbidden)) }
}

/// Python's `_apply_excluded_middleware`: the stack without the middleware
/// whose [`Middleware::name`] the profile excludes. The names that matched
/// are added to `matched`, for
/// [`verify_excluded_middleware_coverage`] after every stack of an agent has
/// been filtered.
///
/// Python also refuses a name that matched instances of several classes in
/// one stack; two middleware of a Rust agent cannot share a name, so the
/// agent builder refuses that instead.
pub fn apply_excluded_middleware(
    stack: Vec<Arc<dyn Middleware>>,
    profile: &HarnessProfile,
    matched: Option<&mut BTreeSet<String>>,
) -> Vec<Arc<dyn Middleware>> {
    if profile.excluded_middleware.is_empty() {
        return stack;
    }
    let mut found = BTreeSet::new();
    let kept = stack
        .into_iter()
        .filter(|middleware| {
            let name = middleware.name();
            if profile.excluded_middleware.contains(&name) {
                found.insert(name);
                false
            } else {
                true
            }
        })
        .collect();
    if let Some(matched) = matched {
        matched.extend(found);
    }
    kept
}

/// Python's `_verify_excluded_middleware_coverage`: fails when an excluded
/// name matched nothing in any stack, likely a typo or a stale profile.
/// Required scaffolding and names starting with `_`, refused earlier, are
/// not reported again.
pub fn verify_excluded_middleware_coverage(
    excluded: &BTreeSet<String>,
    matched: &BTreeSet<String>,
) -> Result<()> {
    let unmatched: Vec<String> = excluded
        .iter()
        .filter(|name| {
            !matched.contains(*name)
                && !REQUIRED_MIDDLEWARE_NAMES.contains(&name.as_str())
                && !name.starts_with('_')
        })
        .map(|name| format!("{} (string)", repr_str(name)))
        .collect();
    if unmatched.is_empty() {
        return Ok(());
    }
    Err(Error::Config(format!(
        "HarnessProfile.excluded_middleware entries matched no middleware across any assembled \
         stack: {}. Typo or stale profile — every exclusion must correspond to a middleware \
         actually present at runtime. (Tip: use class-form exclusion when the class is \
         available to catch typos at import time.)",
        unmatched.join(", ")
    )))
}
