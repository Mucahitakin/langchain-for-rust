//! Marketplaces, Python's `plugins/marketplace.py`: source parsing, Git
//! clones (with the `git` executable, as Python runs it), catalog downloads
//! over HTTPS, and catalog parsing.

use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use serde_json::Value;

use super::manifest::{resolve_relative_path, validate_name};
use super::store::{ensure_marketplace_cache_dir, opaque_cache_key};
use super::url::{redact_url_credentials, redact_urls_in_text, urlparse};
use super::{
    MarketplacePluginEntry, MarketplaceSource, PluginContext, PluginError, PluginMarketplace,
    PluginResult, PluginSource,
};
use crate::skills::pyjson;
use crate::skills::util::{expanduser, path_str, resolve};

const MARKETPLACE_RELATIVE_PATHS: [&[&str]; 3] = [
    &[".claude-plugin", "marketplace.json"],
    &[".agents", "plugins", "marketplace.json"],
    &[".agents", "plugins", "api_marketplace.json"],
];
/// Checks a fresh clone before it replaces the cache.
type Validate<'a> = &'a dyn Fn(&Path) -> PluginResult<()>;

/// `(git ref, clone URL, subpath)` of a plugin's repository source.
pub type RepositoryCheckout = (Option<String>, String, Option<String>);

const GIT_TIMEOUT: Duration = Duration::from_secs(120);

static SSH_GIT: LazyLock<Option<regex::Regex>> =
    LazyLock::new(|| regex::Regex::new(r"^([A-Za-z0-9._-]+@[^:]+:.+?(?:\.git)?)(?:#(.+))?$").ok());
static GITHUB_REPO: LazyLock<Option<regex::Regex>> =
    LazyLock::new(|| regex::Regex::new(r"^[^/\s]+/[^/\s]+$").ok());

fn err(message: impl Into<String>) -> PluginError {
    PluginError::Marketplace(message.into())
}

/// Python's `parse_marketplace_source`.
///
/// # Errors
///
/// An empty or unsupported source.
pub fn parse_marketplace_source(
    ctx: &PluginContext<'_>,
    raw: &str,
) -> PluginResult<MarketplaceSource> {
    let value = raw.trim();
    if value.is_empty() {
        return Err(err("Please enter a marketplace source"));
    }
    if let Some(caps) = SSH_GIT.as_ref().and_then(|re| re.captures(value)) {
        return Ok(MarketplaceSource::Repository {
            source_type: "git".into(),
            value: caps.get(1).map(|m| m.as_str().to_owned()).unwrap_or_default(),
            git_ref: caps.get(2).map(|m| m.as_str().to_owned()),
        });
    }
    if value.starts_with("http://") {
        return Err(err("Remote marketplace sources must use https"));
    }
    if value.starts_with("https://") {
        let (url, git_ref) = value.split_once('#').unwrap_or((value, ""));
        let git_ref = (!git_ref.is_empty()).then(|| git_ref.to_owned());
        let parsed = urlparse(url).map_err(|_| err("Invalid marketplace URL"))?;
        let path = parsed.path.clone();
        if path.ends_with(".git") || path.contains("/_git/") {
            return Ok(MarketplaceSource::Repository {
                source_type: "git".into(),
                value: url.to_owned(),
                git_ref,
            });
        }
        if matches!(parsed.hostname().as_deref(), Some("github.com" | "www.github.com")) {
            let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
            if parts.len() == 2 {
                let mut git = parsed.clone();
                git.path = format!("/{}.git", parts.join("/"));
                return Ok(MarketplaceSource::Repository {
                    source_type: "git".into(),
                    value: git.unparse(),
                    git_ref,
                });
            }
            if parts.len() > 2 {
                return Err(err("GitHub marketplace URLs must contain exactly owner/repo"));
            }
        }
        return Ok(MarketplaceSource::Url { value: url.to_owned() });
    }
    if ["./", "../", "/", "~"].iter().any(|p| value.starts_with(p)) {
        return source_from_path(ctx, value);
    }
    let candidate = expanduser(value, ctx.env);
    let candidate = if candidate.is_absolute() { candidate } else { ctx.cwd.join(candidate) };
    if candidate.exists() {
        return source_from_path(ctx, value);
    }
    let replaced = value.replacen('#', "@", 1);
    let (repo, git_ref) = match replaced.split_once('@') {
        Some((repo, r)) => (repo.to_owned(), Some(r.to_owned())),
        None => (replaced.clone(), None),
    };
    if value.contains('/')
        && !value.contains(':')
        && !value.starts_with('@')
        && GITHUB_REPO.as_ref().is_some_and(|re| re.is_match(&repo))
    {
        return Ok(MarketplaceSource::Repository {
            source_type: "github".into(),
            value: repo,
            git_ref,
        });
    }
    Err(err("Invalid marketplace source format. Try: owner/repo, https://..., or ./path"))
}

fn source_from_path(ctx: &PluginContext<'_>, value: &str) -> PluginResult<MarketplaceSource> {
    let path = resolve(&expanduser(value, ctx.env), ctx.cwd);
    let shown = path_str(&path);
    if !path.exists() {
        return Err(err(format!("Path does not exist: {shown}")));
    }
    if path.is_file() {
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            return Err(err(format!("File path must point to a .json marketplace file: {shown}")));
        }
        return Ok(MarketplaceSource::Local { source_type: "file".into(), value: shown });
    }
    if path.is_dir() {
        return Ok(MarketplaceSource::Local { source_type: "directory".into(), value: shown });
    }
    Err(err(format!("Path is neither a file nor a directory: {shown}")))
}

fn root_for_marketplace_file(path: &Path) -> PathBuf {
    let parts: Vec<String> =
        path.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    for relative in MARKETPLACE_RELATIVE_PATHS {
        if parts.len() >= relative.len()
            && parts[parts.len() - relative.len()..]
                .iter()
                .zip(relative.iter())
                .all(|(a, b)| a == b)
        {
            let mut root = path.to_path_buf();
            for _ in 0..relative.len() {
                root.pop();
            }
            return root;
        }
    }
    path.parent().map(Path::to_path_buf).unwrap_or_default()
}

fn load_marketplace_file(ctx: &PluginContext<'_>, path: &Path) -> PluginResult<PluginMarketplace> {
    let resolved = resolve(path, ctx.cwd);
    load_marketplace_from_path(&root_for_marketplace_file(&resolved), &resolved)
}

/// `git` with the snapshot's environment, prompts disabled.
///
/// # Errors
///
/// No `git`, a failure to run it, or a non-zero exit.
pub fn run_git(ctx: &PluginContext<'_>, args: &[String]) -> PluginResult<()> {
    let git = crate::skills::util::which("git", ctx.env)
        .ok_or_else(|| err("Git is required to add repository-backed plugin marketplaces"))?;
    let mut command = std::process::Command::new(&git);
    command
        .args(args)
        .env_clear()
        .envs(ctx.env.vars())
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_ASKPASS", "")
        .current_dir(ctx.cwd)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let mut child = command
        .spawn()
        .map_err(|e| err(format!("Failed to run git: {}", redact_urls_in_text(&e.to_string()))))?;
    let read = |pipe: Option<Box<dyn std::io::Read + Send>>| {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            if let Some(mut pipe) = pipe {
                let _ = pipe.read_to_end(&mut bytes);
            }
            String::from_utf8_lossy(&bytes).into_owned()
        })
    };
    let out = read(child.stdout.take().map(|p| Box::new(p) as Box<dyn std::io::Read + Send>));
    let errs = read(child.stderr.take().map(|p| Box::new(p) as Box<dyn std::io::Read + Send>));
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if started.elapsed() >= GIT_TIMEOUT => {
                let _ = child.kill();
                let _ = child.wait();
                let mut argv = vec![crate::paths::py_repr(&path_str(&git))];
                argv.extend(args.iter().map(|a| crate::paths::py_repr(a)));
                let detail = format!(
                    "Command '[{}]' timed out after {} seconds",
                    argv.join(", "),
                    GIT_TIMEOUT.as_secs()
                );
                return Err(err(format!("Failed to run git: {}", redact_urls_in_text(&detail))));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => {
                return Err(err(format!(
                    "Failed to run git: {}",
                    redact_urls_in_text(&e.to_string())
                )));
            }
        }
    };
    let stdout = out.join().unwrap_or_default();
    let stderr = errs.join().unwrap_or_default();
    if !status.success() {
        let detail = [stderr.trim(), stdout.trim()]
            .into_iter()
            .find(|s| !s.is_empty())
            .unwrap_or("unknown git error");
        return Err(err(format!("Git command failed: {}", redact_urls_in_text(detail))));
    }
    Ok(())
}

fn remove_tree(path: &Path) {
    let _ = std::fs::remove_dir_all(path);
}

/// Python's `_clone_repository_to_cache`.
fn clone_repository_to_cache(
    ctx: &PluginContext<'_>,
    git_ref: Option<&str>,
    git_url: &str,
    cache_key: &str,
    validate: Option<Validate<'_>>,
) -> PluginResult<PathBuf> {
    let cache_dir = ensure_marketplace_cache_dir(ctx)?;
    let name = format!("repository-{}", opaque_cache_key(cache_key));
    let cache_path = cache_dir.join(&name);
    let temp = cache_dir.join(format!(".{name}.{}", crate::skills::util::random_suffix()));
    std::fs::create_dir(&temp).map_err(|e| super::store::os_error(&e, &temp))?;
    let mut args: Vec<String> =
        ["clone", "--depth", "1", "--recurse-submodules", "--shallow-submodules"]
            .into_iter()
            .map(str::to_owned)
            .collect();
    if let Some(git_ref) = git_ref.filter(|r| !r.is_empty()) {
        args.extend(["--branch".to_owned(), git_ref.to_owned()]);
    }
    args.extend([git_url.to_owned(), path_str(&temp)]);
    let result = (|| -> PluginResult<()> {
        run_git(ctx, &args)?;
        if let Some(validate) = validate {
            validate(&temp)?;
        }
        let backup = cache_dir.join(format!(".{name}.backup"));
        if backup.exists() {
            remove_tree(&backup);
        }
        if cache_path.exists() {
            std::fs::rename(&cache_path, &backup)
                .map_err(|e| super::store::os_error(&e, &cache_path))?;
        }
        if let Err(e) = std::fs::rename(&temp, &cache_path) {
            if backup.exists() && !cache_path.exists() {
                let _ = std::fs::rename(&backup, &cache_path);
            }
            return Err(super::store::os_error(&e, &temp));
        }
        if backup.exists() {
            remove_tree(&backup);
        }
        Ok(())
    })();
    if let Err(error) = result {
        remove_tree(&temp);
        return Err(error);
    }
    Ok(cache_path)
}

fn materialize_marketplace_repository(
    ctx: &PluginContext<'_>,
    source_type: &str,
    value: &str,
    git_ref: Option<&str>,
    git_url: &str,
) -> PluginResult<PathBuf> {
    let validate = |root: &Path| load_marketplace(ctx, root).map(|_| ());
    clone_repository_to_cache(
        ctx,
        git_ref,
        git_url,
        &format!("marketplace-{source_type}-{value}"),
        Some(&validate),
    )
}

fn download_error(url: &str, detail: &str) -> PluginError {
    err(format!(
        "Failed to download marketplace from {}: {}",
        redact_url_credentials(url),
        redact_urls_in_text(detail)
    ))
}

/// Python's `_download_marketplace`: the catalog cached as
/// `marketplace-url-<sha256>.json`.
fn download_marketplace(ctx: &PluginContext<'_>, url: &str) -> PluginResult<PathBuf> {
    let parsed = urlparse(url).unwrap_or_default();
    if parsed.scheme != "https" {
        return Err(err(format!(
            "Marketplace URL must use https: {}",
            redact_url_credentials(url)
        )));
    }
    let cache_path = ensure_marketplace_cache_dir(ctx)?
        .join(format!("marketplace-url-{}.json", opaque_cache_key(url)));
    let target = url.to_owned();
    let fetched = std::thread::spawn(move || fetch_https(&target))
        .join()
        .unwrap_or_else(|_| Err(FetchError::Other("download thread failed".into())));
    let body = match fetched {
        Ok(body) => body,
        Err(FetchError::Redirect(to)) => {
            return Err(err(format!(
                "Marketplace redirect must use https: {}",
                redact_url_credentials(&to)
            )));
        }
        Err(FetchError::Other(detail)) => return Err(download_error(url, &detail)),
    };
    let text = String::from_utf8_lossy(&body).into_owned();
    let data = pyjson::loads(&text).map_err(|e| download_error(url, &e))?;
    if !data.is_object() {
        return Err(err(format!(
            "Marketplace URL must return a JSON object: {}",
            redact_url_credentials(url)
        )));
    }
    if let Some(parent) = cache_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| super::store::os_error(&e, parent))?;
    }
    std::fs::write(&cache_path, format!("{}\n", pyjson::dumps(&data, 2, true)))
        .map_err(|e| super::store::os_error(&e, &cache_path))?;
    Ok(cache_path)
}

enum FetchError {
    Redirect(String),
    Other(String),
}

fn fetch_https(url: &str) -> Result<Vec<u8>, FetchError> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| FetchError::Other(e.to_string()))?;
    runtime.block_on(async {
        let redirect = std::sync::Arc::new(std::sync::Mutex::new(None::<String>));
        let seen = redirect.clone();
        let policy = reqwest::redirect::Policy::custom(move |attempt| {
            if attempt.url().scheme() != "https" {
                if let Ok(mut slot) = seen.lock() {
                    *slot = Some(attempt.url().to_string());
                }
                return attempt.stop();
            }
            if attempt.previous().len() > 10 {
                return attempt.error("too many redirects");
            }
            attempt.follow()
        });
        let client = reqwest::Client::builder()
            .redirect(policy)
            .timeout(Duration::from_secs(10))
            .user_agent("dcode-plugin-manager")
            .build()
            .map_err(|e| FetchError::Other(format!("<urlopen error {e}>")))?;
        let response = client
            .get(url)
            .send()
            .await
            .map_err(|e| FetchError::Other(format!("<urlopen error {e}>")))?;
        if let Some(to) = redirect.lock().ok().and_then(|mut s| s.take()) {
            return Err(FetchError::Redirect(to));
        }
        let status = response.status();
        if !status.is_success() {
            return Err(FetchError::Other(format!(
                "HTTP Error {}: {}",
                status.as_u16(),
                status.canonical_reason().unwrap_or("")
            )));
        }
        response.bytes().await.map(|b| b.to_vec()).map_err(|e| FetchError::Other(e.to_string()))
    })
}

/// Python's `materialize_marketplace_source`: the catalog and its local
/// install location.
///
/// # Errors
///
/// When loading, cloning, downloading or parsing fails.
pub fn materialize_marketplace_source(
    ctx: &PluginContext<'_>,
    source: &MarketplaceSource,
) -> PluginResult<(PluginMarketplace, PathBuf)> {
    match source {
        MarketplaceSource::Local { source_type, value } if source_type == "directory" => {
            let root = resolve(&expanduser(value, ctx.env), ctx.cwd);
            Ok((load_marketplace(ctx, &root)?, root))
        }
        MarketplaceSource::Local { value, .. } => {
            let path = resolve(&expanduser(value, ctx.env), ctx.cwd);
            Ok((load_marketplace_file(ctx, &path)?, path))
        }
        MarketplaceSource::Url { value } => {
            let path = download_marketplace(ctx, value)?;
            let marketplace = load_marketplace_file(ctx, &path)?;
            reject_url_marketplace_with_local_plugins(ctx, &marketplace, value)?;
            Ok((marketplace, path))
        }
        MarketplaceSource::Repository { source_type, value, git_ref } => {
            let git_url = if source_type == "github" {
                format!("https://github.com/{value}.git")
            } else {
                value.clone()
            };
            let root = materialize_marketplace_repository(
                ctx,
                source_type,
                value,
                git_ref.as_deref(),
                &git_url,
            )?;
            Ok((load_marketplace(ctx, &root)?, root))
        }
    }
}

fn reject_url_marketplace_with_local_plugins(
    ctx: &PluginContext<'_>,
    marketplace: &PluginMarketplace,
    url: &str,
) -> PluginResult<()> {
    let mut local: Vec<&str> = marketplace
        .plugins
        .iter()
        .filter(|p| matches!(p.source, PluginSource::Local { .. }))
        .map(|p| p.name.as_str())
        .collect();
    if local.is_empty() {
        let mut unsupported = Vec::new();
        for plugin in &marketplace.plugins {
            if plugin_repository_source(ctx, plugin)?.is_none() {
                unsupported.push(plugin.name.as_str());
            }
        }
        if unsupported.is_empty() {
            return Ok(());
        }
        unsupported.sort_unstable();
        return Err(err(format!(
            "Marketplace URL {} contains plugins with unsupported remote sources: [{}]",
            redact_url_credentials(url),
            unsupported.join(", ")
        )));
    }
    local.sort_unstable();
    Err(err(format!(
        "Marketplace URL {} only downloads the catalog JSON, but plugins [{}] use local relative \
         sources. Use a git repository or local directory for this marketplace.",
        redact_url_credentials(url),
        local.join(", ")
    )))
}

/// Python's `load_marketplace_location`: a cached directory or JSON file.
///
/// # Errors
///
/// A missing or invalid catalog.
pub fn load_marketplace_location(
    ctx: &PluginContext<'_>,
    path: &Path,
) -> PluginResult<PluginMarketplace> {
    let resolved = resolve(&expanduser(&path.to_string_lossy(), ctx.env), ctx.cwd);
    if resolved.is_file() {
        return load_marketplace_file(ctx, &resolved);
    }
    load_marketplace(ctx, &resolved)
}

/// Python's `find_marketplace_manifest`.
pub fn find_marketplace_manifest(root: &Path) -> Option<PathBuf> {
    MARKETPLACE_RELATIVE_PATHS
        .iter()
        .map(|parts| parts.iter().fold(root.to_path_buf(), |p, part| p.join(part)))
        .find(|p| p.is_file())
}

/// Python's `_plugin_repository_source`: `(git ref, clone URL, subpath)`.
///
/// # Errors
///
/// A source that does not parse.
pub fn plugin_repository_source(
    ctx: &PluginContext<'_>,
    plugin: &MarketplacePluginEntry,
) -> PluginResult<Option<RepositoryCheckout>> {
    let PluginSource::Repository { source_type, location, git_ref, path } = &plugin.source else {
        return Ok(None);
    };
    let raw = match git_ref.as_deref().filter(|r| !r.is_empty()) {
        Some(r) => format!("{location}#{r}"),
        None => location.clone(),
    };
    let parsed = parse_marketplace_source(ctx, &raw)?;
    let MarketplaceSource::Repository { source_type: kind, value, git_ref } = parsed else {
        return Ok(None);
    };
    let git_url = if source_type == "github" || kind == "github" {
        format!("https://github.com/{value}.git")
    } else {
        value
    };
    Ok(Some((git_ref, git_url, path.clone())))
}

fn resolve_source_path(
    ctx: &PluginContext<'_>,
    marketplace: &PluginMarketplace,
    declaration: &str,
    root: &Path,
    field: &str,
    rejections: &mut Vec<String>,
) -> Option<PathBuf> {
    match resolve_relative_path(declaration, root, false, ctx.cwd) {
        Ok(path) => Some(path),
        Err(reason) => {
            tracing::warn!("Marketplace {}: ignoring {field}: {reason}", marketplace.name);
            rejections.push(format!("{field}: {reason}"));
            None
        }
    }
}

/// Python's `materialize_plugin_source`: the plugin root, `None` for an
/// unsupported or unusable source (reasons for rejected paths go to
/// `rejections`).
///
/// # Errors
///
/// A failed clone.
pub fn materialize_plugin_source(
    ctx: &PluginContext<'_>,
    marketplace: &PluginMarketplace,
    plugin: &MarketplacePluginEntry,
    rejections: &mut Vec<String>,
) -> PluginResult<Option<PathBuf>> {
    if let PluginSource::Local { path } = &plugin.source {
        let mut base = marketplace.root.clone();
        if let Some(Value::String(plugin_root)) = marketplace.metadata.get("pluginRoot")
            && let Some(found) = resolve_source_path(
                ctx,
                marketplace,
                plugin_root,
                &marketplace.root,
                "metadata.pluginRoot",
                rejections,
            )
        {
            base = found;
        }
        return Ok(resolve_source_path(
            ctx,
            marketplace,
            path,
            &base,
            &format!("plugins.{}.source", plugin.name),
            rejections,
        ));
    }
    let Some((git_ref, git_url, subpath)) = plugin_repository_source(ctx, plugin)? else {
        return Ok(None);
    };
    let root = clone_repository_to_cache(
        ctx,
        git_ref.as_deref(),
        &git_url,
        &format!("plugin-source-{}-{}-{}", marketplace.name, plugin.name, plugin.source.py_repr()),
        None,
    )?;
    let Some(subpath) = subpath else { return Ok(Some(root)) };
    Ok(resolve_source_path(
        ctx,
        marketplace,
        &subpath,
        &root,
        &format!("plugins.{}.source.path", plugin.name),
        rejections,
    ))
}

/// Python's `unresolved_source_message`.
pub fn unresolved_source_message(
    plugin_id: &str,
    plugin: &MarketplacePluginEntry,
    rejections: &[String],
) -> String {
    if !rejections.is_empty() {
        return format!(
            "Plugin {plugin_id} has an unusable source path ({})",
            rejections.join("; ")
        );
    }
    format!(
        "Plugin {plugin_id} has unsupported source {}; use a local path, GitHub repository, or \
         Git repository source",
        redact_urls_in_text(&plugin.source.py_repr())
    )
}

fn optional_source_string(
    source: &serde_json::Map<String, Value>,
    field: &str,
    plugin_name: &str,
    warnings: &mut Vec<String>,
) -> Result<Option<String>, ()> {
    match source.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => {
            warnings.push(format!(
                "Skipping marketplace plugin {plugin_name}: source.{field} must be a string"
            ));
            Err(())
        }
    }
}

fn parse_plugin_source(
    value: Option<&Value>,
    plugin_name: &str,
    warnings: &mut Vec<String>,
) -> Option<PluginSource> {
    let source = match value {
        Some(Value::String(path)) => return Some(PluginSource::Local { path: path.clone() }),
        Some(Value::Object(source)) => source,
        _ => {
            warnings.push(format!("Skipping marketplace plugin {plugin_name}: missing source"));
            return None;
        }
    };
    let kind = source.get("source");
    let path = optional_source_string(source, "path", plugin_name, warnings);
    let git_ref = optional_source_string(source, "ref", plugin_name, warnings);
    let (Ok(path), Ok(git_ref)) = (path, git_ref) else { return None };
    if kind == Some(&Value::String("local".into())) {
        let Some(path) = path else {
            warnings.push(format!(
                "Skipping marketplace plugin {plugin_name}: local source requires path"
            ));
            return None;
        };
        return Some(PluginSource::Local { path });
    }
    let source_type = match kind.and_then(Value::as_str) {
        Some(kind @ ("github" | "git-subdir" | "url")) => kind.to_owned(),
        _ => {
            let repr = kind.map_or_else(|| "None".to_owned(), pyjson::py_repr);
            warnings.push(format!(
                "Skipping marketplace plugin {plugin_name}: unsupported source {repr}"
            ));
            return None;
        }
    };
    let repo = optional_source_string(source, "repo", plugin_name, warnings);
    let url = optional_source_string(source, "url", plugin_name, warnings);
    let (Ok(repo), Ok(url)) = (repo, url) else { return None };
    let location = if source_type == "github" {
        let Some(repo) = repo else {
            warnings.push(format!(
                "Skipping marketplace plugin {plugin_name}: github source requires repo"
            ));
            return None;
        };
        repo
    } else {
        let Some(url) = url else {
            warnings.push(format!(
                "Skipping marketplace plugin {plugin_name}: {source_type} source requires url"
            ));
            return None;
        };
        url
    };
    Some(PluginSource::Repository { source_type, location, git_ref, path })
}

fn parse_entry(entry: &Value, warnings: &mut Vec<String>) -> Option<MarketplacePluginEntry> {
    let Value::Object(map) = entry else {
        warnings.push(format!(
            "Skipping marketplace plugin entry: expected object, got {}",
            pyjson::type_name(entry)
        ));
        return None;
    };
    let name_repr = map.get("name").map_or_else(|| "None".to_owned(), pyjson::py_repr);
    let source = parse_plugin_source(map.get("source"), &name_repr, warnings)?;
    let name = match validate_name(map.get("name"), None, true) {
        Ok(name) => name,
        Err(e) => {
            warnings.push(format!("Skipping marketplace plugin with invalid name: {e}"));
            return None;
        }
    };
    let author = match map.get("author") {
        Some(v @ (Value::Object(_) | Value::String(_))) => Some(v.clone()),
        _ => None,
    };
    Some(MarketplacePluginEntry {
        name,
        source,
        description: map.get("description").and_then(Value::as_str).map(str::to_owned),
        author,
        display_name: map.get("displayName").and_then(Value::as_str).map(str::to_owned),
    })
}

fn load_marketplace_from_path(
    root: &Path,
    manifest_path: &Path,
) -> PluginResult<PluginMarketplace> {
    let shown = path_str(manifest_path);
    let text = match std::fs::read(manifest_path) {
        Ok(bytes) => String::from_utf8(bytes).map_err(|e| {
            err(format!(
                "Could not read marketplace manifest {shown}: 'utf-8' codec can't decode byte \
                 0x{:02x} in position {}: invalid start byte",
                e.as_bytes().get(e.utf8_error().valid_up_to()).copied().unwrap_or(0),
                e.utf8_error().valid_up_to()
            ))
        })?,
        Err(e) => {
            return Err(err(format!(
                "Could not read marketplace manifest {shown}: {}",
                crate::skills::util::py_os_error(&e, manifest_path)
            )));
        }
    };
    let raw =
        pyjson::loads(&text).map_err(|e| err(format!("Invalid JSON syntax in {shown}: {e}")))?;
    let Value::Object(raw) = raw else {
        return Err(err(format!("Marketplace manifest {shown} must be a JSON object")));
    };
    let name = validate_name(raw.get("name"), None, false).map_err(|e| err(e.message()))?;
    let Some(Value::Array(entries)) = raw.get("plugins") else {
        return Err(err(format!("Marketplace {name} must contain a plugins array")));
    };
    let mut warnings = Vec::new();
    let plugins: Vec<MarketplacePluginEntry> =
        entries.iter().filter_map(|e| parse_entry(e, &mut warnings)).collect();
    for warning in &warnings {
        tracing::warn!("{warning}");
    }
    Ok(PluginMarketplace {
        name,
        root: root.to_path_buf(),
        manifest_path: manifest_path.to_path_buf(),
        metadata: super::json_object(raw.get("metadata")),
        plugins,
        warnings,
    })
}

/// Python's `load_marketplace`.
///
/// # Errors
///
/// No catalog under `root`, or an invalid one.
pub fn load_marketplace(ctx: &PluginContext<'_>, root: &Path) -> PluginResult<PluginMarketplace> {
    let root = resolve(&expanduser(&root.to_string_lossy(), ctx.env), ctx.cwd);
    let Some(manifest_path) = find_marketplace_manifest(&root) else {
        return Err(err(format!("No marketplace manifest found under {}", path_str(&root))));
    };
    load_marketplace_from_path(&root, &manifest_path)
}
