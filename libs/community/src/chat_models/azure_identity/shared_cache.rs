//! `SharedTokenCacheCredential`: the accounts and refresh tokens of the
//! MSAL token cache shared with Microsoft developer tools, kept by
//! `msal-extensions` in `%LOCALAPPDATA%\.IdentityService\msal.cache.nocae`
//! under DPAPI on Windows, in the Keychain on macOS and in libsecret on
//! Linux (else in the plain file).

use std::time::Duration;

use langchain_core::SecretString;
use serde_json::Value;

use super::{Attempt, Failure, authority, env};
use crate::oauth::until_unix;

/// `DEVELOPER_SIGN_ON_CLIENT_ID`.
const DEVELOPER_SIGN_ON_CLIENT_ID: &str = "04b07795-8ddb-461a-bbee-02f9e1bf7b46";
/// `_DEFAULT_CACHE_NAME + CACHE_NON_CAE_SUFFIX`.
const CACHE_NAME: &str = "msal.cache.nocae";

const MULTIPLE_ACCOUNTS: &str = "SharedTokenCacheCredential authentication unavailable. Multiple \
                                 accounts\nwere found in the cache. Use username and tenant id \
                                 to disambiguate.";
const NO_ACCOUNTS: &str =
    "SharedTokenCacheCredential authentication unavailable. No accounts were found in the cache.";

/// Why the persisted cache could not be read.
#[derive(Debug)]
pub(super) enum LoadError {
    /// The persistence cannot be built: "Shared token cache unavailable".
    Unavailable,
    /// Reading or decrypting it failed.
    Failed(String),
}

/// `KNOWN_ALIASES` of the authority's host.
fn environment_aliases(host: &str) -> Vec<String> {
    const GROUPS: [&[&str]; 3] = [
        &["login.chinacloudapi.cn", "login.partner.microsoftonline.cn"],
        &[
            "login.microsoftonline.com",
            "login.windows.net",
            "login.microsoft.com",
            "sts.windows.net",
        ],
        &["login.microsoftonline.us", "login.usgovcloudapi.net"],
    ];
    GROUPS
        .iter()
        .find(|g| g.contains(&host))
        .map_or_else(|| vec![host.to_owned()], |g| g.iter().map(|a| (*a).to_owned()).collect())
}

/// The `netloc` of the authority.
fn authority_host(authority: &str) -> String {
    let rest = authority.split_once("://").map_or(authority, |(_, r)| r);
    rest.split('/').next().unwrap_or_default().to_owned()
}

/// Python's `int()` of a cache field.
fn py_int(value: &Value) -> Result<i64, String> {
    match value {
        Value::String(s) => s
            .trim()
            .parse::<i64>()
            .map_err(|_| format!("invalid literal for int() with base 10: '{s}'")),
        #[allow(clippy::cast_possible_truncation)]
        Value::Number(n) => n
            .as_i64()
            .or_else(|| n.as_f64().map(|f| f.trunc() as i64))
            .ok_or_else(|| "int() argument out of range".to_owned()),
        Value::Bool(b) => Ok(i64::from(*b)),
        other => Err(format!(
            "int() argument must be a string, a bytes-like object or a real number, not '{}'",
            match other {
                Value::Null => "NoneType",
                Value::Array(_) => "list",
                _ => "dict",
            }
        )),
    }
}

/// The entries of one credential type, in the cache's order.
fn entries<'a>(cache: &'a Value, kind: &str) -> Vec<&'a Value> {
    cache.get(kind).and_then(Value::as_object).map(|m| m.values().collect()).unwrap_or_default()
}

fn text<'a>(entry: &'a Value, key: &str) -> Option<&'a str> {
    entry.get(key).and_then(Value::as_str)
}

/// `_account_to_string` (formatted by Python, then unused by the
/// message).
#[cfg(test)]
fn account_to_string(account: &Value) -> String {
    let username = text(account, "username").map_or_else(|| "None".to_owned(), str::to_owned);
    let parts: Vec<&str> =
        text(account, "home_account_id").unwrap_or_default().split('.').collect();
    let tenant = if parts.len() == 2 { parts[1] } else { "" };
    format!("(username: {username}, tenant: {tenant})")
}

/// What the cache offers for a scope.
#[derive(Debug, PartialEq)]
pub(super) enum Selection {
    /// A cached access token and its `expires_on`.
    Cached(String, i64),
    /// The refresh tokens of the account, to redeem in order, its user
    /// name, and the expired access tokens the search evicts.
    Refresh(Vec<String>, Option<String>, Vec<Value>),
}

/// `_get_account`, `_get_cached_access_token` and `_get_refresh_tokens`
/// over a deserialized cache.
pub(super) fn select(
    cache: &Value,
    aliases: &[String],
    username: Option<&str>,
    tenant_id: Option<&str>,
    scope: &str,
    now: i64,
) -> Result<Selection, Failure> {
    let in_authority = |kind: &str| -> Vec<&Value> {
        entries(cache, kind)
            .into_iter()
            .filter(|e| text(e, "environment").is_some_and(|env| aliases.iter().any(|a| a == env)))
            .collect()
    };
    // `_get_accounts_having_matching_refresh_tokens`.
    let refresh_tokens = in_authority("RefreshToken");
    let all_accounts = in_authority("Account");
    let mut accounts: Vec<(&str, &Value)> = Vec::new();
    for refresh_token in &refresh_tokens {
        let Some(home) = text(refresh_token, "home_account_id").filter(|h| !h.is_empty()) else {
            continue;
        };
        for account in &all_accounts {
            if text(account, "home_account_id") == Some(home)
                && refresh_token.get("family_id").is_some()
            {
                match accounts.iter_mut().find(|(id, _)| *id == home) {
                    Some(slot) => slot.1 = account,
                    None => accounts.push((home, account)),
                }
            }
        }
    }
    if accounts.is_empty() {
        return Err(Failure::Unavailable(NO_ACCOUNTS.into()));
    }
    // `_filtered_accounts`.
    let filtered: Vec<&Value> = accounts
        .iter()
        .map(|(_, a)| *a)
        .filter(|a| username.is_none_or(|u| text(a, "username") == Some(u)))
        .filter(|a| {
            tenant_id.is_none_or(|t| {
                let parts: Vec<&str> =
                    text(a, "home_account_id").unwrap_or_default().split('.').collect();
                parts.len() == 2 && parts[1] == t
            })
        })
        .collect();
    let [account] = filtered.as_slice() else {
        let message = if username.is_some() || tenant_id.is_some() {
            let u = username.map(|u| format!(" username: {u}")).unwrap_or_default();
            let t = tenant_id.map(|t| format!(" tenant: {t}")).unwrap_or_default();
            if filtered.is_empty() {
                format!(
                    "SharedTokenCacheCredential authentication unavailable. No account\nmatching \
                     the specified{u}{t} was found in the cache."
                )
            } else {
                format!(
                    "SharedTokenCacheCredential authentication unavailable. Multiple \
                     accounts\nmatching the specified{u}{t} were found in the cache."
                )
            }
        } else {
            // `MULTIPLE_ACCOUNTS` has no placeholder for the accounts.
            MULTIPLE_ACCOUNTS.to_owned()
        };
        return Err(Failure::Unavailable(message));
    };
    let Some(home) = text(account, "home_account_id") else {
        return Err(Failure::Unavailable(no_token(account)));
    };
    let cache_error = |e: String| Failure::Unavailable(format!("Error accessing cached data: {e}"));
    // `_get_cached_access_token`: `TokenCache.search` skips expired tokens
    // and tokens with an `ext_cache_key`.
    let mut expired = Vec::new();
    for entry in entries(cache, "AccessToken") {
        let expires_on =
            py_int(entry.get("expires_on").ok_or_else(|| cache_error("'expires_on'".into()))?)
                .map_err(cache_error)?;
        if expires_on < now {
            expired.push(entry.clone());
            continue;
        }
        if text(entry, "home_account_id") != Some(home)
            || !text(entry, "target").unwrap_or_default().split_whitespace().any(|t| t == scope)
            || entry.get("ext_cache_key").is_some()
        {
            continue;
        }
        if expires_on - 300 > now {
            let secret = entry
                .get("secret")
                .and_then(Value::as_str)
                .ok_or_else(|| cache_error("'secret'".into()))?;
            return Ok(Selection::Cached(secret.to_owned(), expires_on));
        }
    }
    let secrets: Vec<String> = entries(cache, "RefreshToken")
        .into_iter()
        .filter(|e| text(e, "home_account_id") == Some(home))
        .filter_map(|e| text(e, "secret").map(str::to_owned))
        .collect();
    Ok(Selection::Refresh(secrets, text(account, "username").map(str::to_owned), expired))
}

/// `NO_TOKEN` for an account.
fn no_token(account: &Value) -> String {
    let username = text(account, "username").unwrap_or("None");
    format!(
        "Token acquisition failed for user '{username}'. To fix, re-authenticate\nthrough \
         developer tooling supporting Azure single sign on"
    )
}

/// Where `msal-extensions` keeps the cache: the file (or, on macOS and
/// Linux, the signal file next to the secret) and its lock file.
fn cache_location() -> Option<std::path::PathBuf> {
    #[cfg(windows)]
    let base = std::env::var_os("LOCALAPPDATA").map(std::path::PathBuf::from);
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    let base = std::env::var_os("HOME").map(std::path::PathBuf::from);
    #[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
    let base: Option<std::path::PathBuf> = None;
    Some(base?.join(".IdentityService").join(CACHE_NAME))
}

/// A file read, `None` when it does not exist (`PersistenceNotFound`).
#[cfg_attr(not(any(windows, target_os = "linux")), allow(dead_code))]
fn read_optional(path: &std::path::Path) -> Result<Option<Vec<u8>>, LoadError> {
    match std::fs::read(path) {
        Ok(data) => Ok(Some(data)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(LoadError::Failed(e.to_string())),
    }
}

#[cfg_attr(not(any(windows, target_os = "macos", target_os = "linux")), allow(dead_code))]
fn utf8(data: Vec<u8>) -> Result<String, LoadError> {
    String::from_utf8(data).map_err(|e| LoadError::Failed(e.to_string()))
}

/// `_open` and write: the file truncated, created `0o600`.
#[cfg_attr(not(any(windows, target_os = "linux")), allow(dead_code))]
fn write_private(path: &std::path::Path, data: &[u8]) -> Result<(), String> {
    use std::io::Write as _;
    let mut options = std::fs::OpenOptions::new();
    options.read(true).write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let mut file = options.open(path).map_err(|e| e.to_string())?;
    file.write_all(data).map_err(|e| e.to_string())
}

/// `FilePersistence.touch` (`Path.touch(mode=0o600)`): the signal file's
/// modification time, for `time_last_modified`.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn touch(path: &std::path::Path) -> Result<(), String> {
    use std::os::unix::fs::OpenOptionsExt as _;
    let file = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .mode(0o600)
        .open(path)
        .map_err(|e| e.to_string())?;
    file.set_modified(std::time::SystemTime::now()).map_err(|e| e.to_string())
}

/// The platform's persistence of the cache.
struct Persistence {
    location: std::path::PathBuf,
    /// Linux: the Secret Service, unless unusable (then the plain file).
    #[cfg(target_os = "linux")]
    service: Option<secret_service::SecretService<'static>>,
}

#[cfg(target_os = "linux")]
const SECRET_ATTRIBUTES: [(&str, &str); 2] =
    [("MsalClientID", "Microsoft.Developer.IdentityService"), ("xdg:schema", CACHE_NAME)];

/// msal-extensions' `libsecret.trial_run()`: stores "Test Data" under the
/// "Test Schema" attributes in the default collection, reads it back and
/// clears it; any failure means libsecret does not work here.
#[cfg(target_os = "linux")]
async fn libsecret_trial_run(service: &secret_service::SecretService<'_>) -> bool {
    const PAYLOAD: &[u8] = b"Test Data";
    let attributes = std::collections::HashMap::from([
        ("attr1", "foo"),
        ("attr2", "bar"),
        ("xdg:schema", "Test Schema"),
    ]);
    let Ok(collection) = service.get_default_collection().await else { return false };
    // `password_store_sync`: label "", replacing an item of these attributes.
    if collection.create_item("", attributes.clone(), PAYLOAD, true, "text/plain").await.is_err() {
        return false;
    }
    // `password_lookup_sync`: the first item, unlocked.
    let Ok(found) = service.search_items(attributes.clone()).await else { return false };
    let item = match (found.unlocked.first(), found.locked.first()) {
        (Some(item), _) => item,
        (None, Some(item)) => {
            if item.unlock().await.is_err() {
                return false;
            }
            item
        }
        (None, None) => return false,
    };
    if !item.get_secret().await.is_ok_and(|secret| secret == PAYLOAD) {
        return false;
    }
    // `password_clear_sync`: every item of these attributes.
    let Ok(found) = service.search_items(attributes).await else { return false };
    for item in found.unlocked.iter().chain(found.locked.iter()) {
        if item.delete().await.is_err() {
            return false;
        }
    }
    true
}

impl Persistence {
    /// `_get_persistence` with `allow_unencrypted=True`; the directory is
    /// created as `FilePersistence` creates it.
    async fn new() -> Result<Self, LoadError> {
        if !cfg!(any(windows, target_os = "macos", target_os = "linux")) {
            return Err(LoadError::Unavailable);
        }
        let location = cache_location().ok_or(LoadError::Unavailable)?;
        if let Some(dir) = location.parent() {
            std::fs::create_dir_all(dir).map_err(|_| LoadError::Unavailable)?;
        }
        #[cfg(target_os = "linux")]
        let service = match secret_service::SecretService::connect(
            secret_service::EncryptionType::Dh,
        )
        .await
        {
            // `LibsecretPersistence` runs `trial_run()` first; a failure
            // falls back to the plain file (`allow_unencrypted=True`).
            Ok(service) if libsecret_trial_run(&service).await => Some(service),
            _ => None,
        };
        Ok(Self {
            location,
            #[cfg(target_os = "linux")]
            service,
        })
    }

    fn lock_location(&self) -> std::path::PathBuf {
        let mut path = self.location.clone().into_os_string();
        path.push(".lockfile");
        path.into()
    }

    /// `load`: `None` for `PersistenceNotFound`.
    async fn load(&self) -> Result<Option<String>, LoadError> {
        #[cfg(windows)]
        {
            let Some(data) = read_optional(&self.location)? else { return Ok(None) };
            let plain = windows_dpapi::decrypt_data(&data, windows_dpapi::Scope::User, None)
                .map_err(|e| {
                    LoadError::Failed(format!(
                        "Decryption failed: {e} App developer may consider this guidance: \
                         https://github.com/AzureAD/microsoft-authentication-extensions-for-python/wiki/PersistenceDecryptionError"
                    ))
                })?;
            utf8(plain).map(Some)
        }
        #[cfg(target_os = "macos")]
        {
            const ERR_SEC_ITEM_NOT_FOUND: i32 = -25300;
            // `time_last_modified` of the signal file comes first.
            if !self.location.exists() {
                return Ok(None);
            }
            match security_framework::passwords::get_generic_password(
                KEYCHAIN_SERVICE,
                KEYCHAIN_ACCOUNT,
            ) {
                Ok(data) => utf8(data).map(Some),
                Err(e) if e.code() == ERR_SEC_ITEM_NOT_FOUND => Ok(None),
                Err(e) => Err(LoadError::Failed(e.to_string())),
            }
        }
        #[cfg(target_os = "linux")]
        {
            let Some(service) = &self.service else {
                return read_optional(&self.location)?.map(utf8).transpose();
            };
            if !self.location.exists() {
                return Ok(None);
            }
            let failed = |e: secret_service::Error| LoadError::Failed(e.to_string());
            let found = service
                .search_items(std::collections::HashMap::from(SECRET_ATTRIBUTES))
                .await
                .map_err(failed)?;
            let item = match (found.unlocked.first(), found.locked.first()) {
                (Some(item), _) => item,
                (None, Some(item)) => {
                    item.unlock().await.map_err(failed)?;
                    item
                }
                (None, None) => return Ok(None),
            };
            utf8(item.get_secret().await.map_err(failed)?).map(Some)
        }
        #[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
        {
            Err(LoadError::Unavailable)
        }
    }

    /// `save`.
    async fn save(&self, content: &str) -> Result<(), String> {
        #[cfg(windows)]
        {
            let data =
                windows_dpapi::encrypt_data(content.as_bytes(), windows_dpapi::Scope::User, None)
                    .map_err(|e| format!("Encryption failed: {e} Consider disable encryption."))?;
            write_private(&self.location, &data)
        }
        #[cfg(target_os = "macos")]
        {
            security_framework::passwords::set_generic_password(
                KEYCHAIN_SERVICE,
                KEYCHAIN_ACCOUNT,
                content.as_bytes(),
            )
            .map_err(|e| e.to_string())?;
            touch(&self.location)
        }
        #[cfg(target_os = "linux")]
        {
            let Some(service) = &self.service else {
                return write_private(&self.location, content.as_bytes());
            };
            let collection = service.get_default_collection().await.map_err(|e| e.to_string())?;
            collection
                .create_item(
                    "MSALCache",
                    std::collections::HashMap::from(SECRET_ATTRIBUTES),
                    content.as_bytes(),
                    true,
                    "text/plain",
                )
                .await
                .map_err(|e| e.to_string())?;
            touch(&self.location)
        }
        #[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
        {
            let _ = content;
            Err("A persistent cache is not available in this environment.".into())
        }
    }
}

#[cfg(target_os = "macos")]
const KEYCHAIN_SERVICE: &str = "Microsoft.Developer.IdentityService";
#[cfg(target_os = "macos")]
const KEYCHAIN_ACCOUNT: &str = "MSALCache";

/// `CrossPlatLock`: the lock file created exclusively (waiting up to five
/// seconds), locked (`portalocker`, five seconds), stamped with the process
/// id and program, then unlocked and removed.
struct CrossPlatLock {
    path: std::path::PathBuf,
    file: Option<std::fs::File>,
}

impl CrossPlatLock {
    async fn acquire(path: std::path::PathBuf) -> Result<Self, String> {
        use std::io::Write as _;
        let interval = Duration::from_millis(250);
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(_) => break,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    tokio::time::sleep(interval).await;
                }
                // `open(path, 'x')` raising anything else propagates.
                Err(e) => return Err(e.to_string()),
            }
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut file = loop {
            let file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&path)
                .map_err(|e| e.to_string())?;
            match file.try_lock() {
                Ok(()) => break file,
                Err(_) if std::time::Instant::now() < deadline => {
                    drop(file);
                    tokio::time::sleep(interval).await;
                }
                Err(e) => return Err(format!("Failed to lock {}: {e}", path.display())),
            }
        };
        let program = std::env::args().next().unwrap_or_default();
        file.write_all(format!("{} {program}", std::process::id()).as_bytes())
            .map_err(|e| e.to_string())?;
        Ok(Self { path, file: Some(file) })
    }
}

impl Drop for CrossPlatLock {
    fn drop(&mut self) {
        if let Some(file) = self.file.take() {
            let _ = file.unlock();
        }
        let _ = std::fs::remove_file(&self.path);
    }
}

/// `json.dumps(cache, indent=4)` (ASCII only, `", "`/`": "` separators).
fn python_json(value: &Value, indent: usize, out: &mut String) {
    let pad = |n: usize| " ".repeat(n * 4);
    match value {
        Value::Object(map) if !map.is_empty() => {
            out.push_str("{\n");
            for (i, (key, item)) in map.iter().enumerate() {
                out.push_str(&pad(indent + 1));
                python_string(key, out);
                out.push_str(": ");
                python_json(item, indent + 1, out);
                out.push_str(if i + 1 < map.len() { ",\n" } else { "\n" });
            }
            out.push_str(&pad(indent));
            out.push('}');
        }
        Value::Array(items) if !items.is_empty() => {
            out.push_str("[\n");
            for (i, item) in items.iter().enumerate() {
                out.push_str(&pad(indent + 1));
                python_json(item, indent + 1, out);
                out.push_str(if i + 1 < items.len() { ",\n" } else { "\n" });
            }
            out.push_str(&pad(indent));
            out.push(']');
        }
        Value::Object(_) => out.push_str("{}"),
        Value::Array(_) => out.push_str("[]"),
        Value::String(s) => python_string(s, out),
        other => out.push_str(&other.to_string()),
    }
}

/// A JSON string with `ensure_ascii`.
fn python_string(text: &str, out: &mut String) {
    use std::fmt::Write as _;
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `TokenCache.key_makers`.
fn cache_key(kind: &str, entry: &Value) -> String {
    let field = |name: &str| text(entry, name).unwrap_or_default();
    let key = match kind {
        "RefreshToken" => [
            field("home_account_id"),
            field("environment"),
            "RefreshToken",
            field("client_id"),
            "",
            field("target"),
        ]
        .join("-"),
        "AccessToken" => {
            let ext = field("ext_cache_key");
            let mut parts = vec![
                field("home_account_id"),
                field("environment"),
                if ext.is_empty() { "AccessToken" } else { "atext" },
                field("client_id"),
                field("realm"),
                field("target"),
            ];
            if !ext.is_empty() {
                parts.push(ext);
            }
            parts.join("-")
        }
        "IdToken" => [
            field("home_account_id"),
            field("environment"),
            "IdToken",
            field("client_id"),
            field("realm"),
            "",
        ]
        .join("-"),
        "Account" => [field("home_account_id"), field("environment"), field("realm")].join("-"),
        _ => return format!("appmetadata-{}-{}", field("environment"), field("client_id")),
    };
    key.to_lowercase()
}

/// `PersistedTokenCache`: the in-memory cache and its persistence.
struct PersistedTokenCache {
    persistence: Persistence,
    cache: Value,
}

impl PersistedTokenCache {
    /// `_reload_if_necessary`: the persisted cache, if there is one.
    async fn reload(&mut self) -> Result<(), LoadError> {
        match self.persistence.load().await? {
            Some(text) if !text.is_empty() => {
                self.cache =
                    serde_json::from_str(&text).map_err(|e| LoadError::Failed(e.to_string()))?;
            }
            Some(_) => self.cache = Value::Object(serde_json::Map::new()),
            None => {}
        }
        Ok(())
    }

    /// `search`'s reload: three attempts half a second apart.
    async fn reload_for_search(&mut self) -> Result<(), LoadError> {
        let mut attempt = 1;
        loop {
            match self.reload().await {
                Err(LoadError::Failed(_)) if attempt < 3 => {
                    attempt += 1;
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
                other => return other,
            }
        }
    }

    /// `modify` under the lock file: reloaded, changed (or the entry
    /// removed when `new` is `None`), then saved.
    async fn modify(&mut self, kind: &str, old: &Value, new: Option<&Value>) -> Result<(), String> {
        let _lock = CrossPlatLock::acquire(self.persistence.lock_location()).await?;
        self.reload().await.map_err(|e| match e {
            LoadError::Failed(m) => m,
            LoadError::Unavailable => "Persistence unavailable".into(),
        })?;
        let key = cache_key(kind, old);
        if !self.cache.is_object() {
            self.cache = Value::Object(serde_json::Map::new());
        }
        let root = self.cache.as_object_mut().ok_or("cache is not an object")?;
        let entries = root.entry(kind).or_insert_with(|| Value::Object(serde_json::Map::new()));
        let entries = entries.as_object_mut().ok_or("cache entries are not an object")?;
        match new {
            Some(new) => {
                let mut merged = old.as_object().cloned().unwrap_or_default();
                for (k, v) in new.as_object().into_iter().flatten() {
                    merged.insert(k.clone(), v.clone());
                }
                entries.insert(key, Value::Object(merged));
            }
            None => {
                entries.shift_remove(&key);
            }
        }
        let mut text = String::new();
        python_json(&self.cache, 0, &mut text);
        self.persistence.save(&text).await
    }
}

/// `decode_part`: base64url without padding, as JSON.
fn decode_part(part: &str) -> Result<Value, String> {
    use base64::Engine as _;
    let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(part.trim_end_matches('='))
        .map_err(|e| e.to_string())?;
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}

/// The POST of `AadClient`, retried as azure-core's `RetryPolicy` retries
/// (three times on 408, 429, 500, 502, 503 and 504 or a connection error,
/// after 0, 1.6 and 3.2 seconds or `Retry-After`): the status and the
/// decoded content (`None` for an empty body).
async fn post_token_request(url: &str, form: &[(&str, &str)]) -> Result<Option<Value>, String> {
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| e.to_string())?;
    let body = {
        let mut encoded = url::form_urlencoded::Serializer::new(String::new());
        for (name, value) in form {
            encoded.append_pair(name, value);
        }
        encoded.finish()
    };
    let mut errors = 0u32;
    loop {
        let sent = client
            .post(url)
            .header("Content-Type", "application/x-www-form-urlencoded")
            .body(body.clone())
            .send()
            .await;
        let retry_after = match &sent {
            Ok(r) if [408, 429, 500, 502, 503, 504].contains(&r.status().as_u16()) => Some(
                r.headers()
                    .get("retry-after")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|v| v.trim().parse::<f64>().ok()),
            ),
            Ok(_) => None,
            Err(e) if e.is_connect() || e.is_timeout() => Some(None),
            Err(_) => None,
        };
        if let Some(retry_after) = retry_after
            && errors < 3
        {
            errors += 1;
            let backoff = if errors <= 1 { 0.0 } else { 0.8 * 2f64.powi((errors - 1) as i32) };
            tokio::time::sleep(Duration::from_secs_f64(retry_after.unwrap_or(backoff).max(0.0)))
                .await;
            continue;
        }
        let response = sent.map_err(|e| e.to_string())?;
        let body = response.bytes().await.map_err(|e| e.to_string())?;
        if body.iter().all(u8::is_ascii_whitespace) {
            return Ok(None);
        }
        return serde_json::from_slice(&body)
            .map(Some)
            .map_err(|e| format!("JSON is invalid: {e}"));
    }
}

/// `AadClient.obtain_token_by_refresh_token` and `_process_response`:
/// the cache's refresh token evicted on `invalid_grant` or replaced by the
/// new one, then the reply added to the cache as MSAL adds it.
async fn redeem(
    persisted: &mut PersistedTokenCache,
    authority: &str,
    scope: &str,
    refresh_token: &str,
) -> Result<(SecretString, Duration), String> {
    let token_endpoint = format!("{authority}/organizations/oauth2/v2.0/token");
    let now = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
    };
    let request_time = now();
    let content = post_token_request(
        &token_endpoint,
        &[
            ("grant_type", "refresh_token"),
            ("refresh_token", refresh_token),
            ("scope", scope),
            ("client_id", DEVELOPER_SIGN_ON_CLIENT_ID),
            ("client_info", "1"),
        ],
    )
    .await?;
    let Some(Value::Object(mut content)) = content else {
        return Err("No response content from Microsoft Entra ID".into());
    };
    let search_error = |e: LoadError| match e {
        LoadError::Failed(m) => m,
        LoadError::Unavailable => "Persistence unavailable".into(),
    };
    let matching = |cache: &Value| -> Vec<Value> {
        entries(cache, "RefreshToken")
            .into_iter()
            .filter(|e| text(e, "secret") == Some(refresh_token))
            .cloned()
            .collect()
    };
    if content.get("error").and_then(Value::as_str) == Some("invalid_grant") {
        persisted.reload_for_search().await.map_err(search_error)?;
        for invalid in matching(&persisted.cache) {
            persisted.modify("RefreshToken", &invalid, None).await?;
        }
    }
    if let Some(new_refresh_token) = content.get("refresh_token").cloned() {
        persisted.reload_for_search().await.map_err(search_error)?;
        if let [entry] = matching(&persisted.cache).as_slice() {
            let update = serde_json::json!({
                "secret": new_refresh_token,
                "last_modification_time": now().to_string(),
            });
            persisted.modify("RefreshToken", entry, Some(&update)).await?;
            content.remove("refresh_token");
        }
    }
    // `_raise_for_error`, with the secrets scrubbed.
    let scrub = |content: &mut serde_json::Map<String, Value>| {
        for secret in ["access_token", "refresh_token"] {
            if let Some(value) = content.get_mut(secret) {
                *value = Value::String("***".into());
            }
        }
    };
    if let Some(error) = content.get("error").cloned() {
        scrub(&mut content);
        let as_text = |v: &Value| v.as_str().map_or_else(|| v.to_string(), str::to_owned);
        return Err(match content.get("error_description") {
            Some(description) => {
                format!("Microsoft Entra ID error '({}) {}'", as_text(&error), as_text(description))
            }
            None => format!("Microsoft Entra ID error '{}'", Value::Object(content.clone())),
        });
    }
    let expires_on = if let Some(v) = content.get("expires_on") {
        py_int(v)?
    } else if let Some(v) = content.get("expires_in") {
        request_time + py_int(v)?
    } else {
        scrub(&mut content);
        return Err(format!(
            "Unexpected response from Microsoft Entra ID: {}",
            Value::Object(content.clone())
        ));
    };
    let expires_in = match content.get("expires_in").filter(|v| !is_falsy(v)) {
        Some(v) => py_int(v)?,
        None => expires_on - request_time,
    };
    if !content.contains_key("refresh_in") && expires_in >= 7200 {
        content.insert("refresh_in".into(), Value::from(expires_in.div_euclid(2)));
    }
    let access_token =
        content.get("access_token").and_then(Value::as_str).ok_or("'access_token'")?.to_owned();
    add_to_cache(persisted, &content, &token_endpoint, scope, request_time).await?;
    #[allow(clippy::cast_precision_loss)]
    Ok((SecretString::new(access_token), until_unix(expires_on as f64)))
}

/// Python truthiness of a JSON value.
fn is_falsy(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Bool(b) => !b,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
    }
}

/// `TokenCache.add` (`__add`) of a token reply: access token, account,
/// ID token, refresh token and app metadata, each a `modify`.
async fn add_to_cache(
    persisted: &mut PersistedTokenCache,
    response: &serde_json::Map<String, Value>,
    token_endpoint: &str,
    scope: &str,
    now: i64,
) -> Result<(), String> {
    use serde_json::json;
    // `canonicalize`: the lower-case host and the first path segment.
    let rest = token_endpoint.split_once("://").map_or(token_endpoint, |(_, r)| r);
    let (host, path) = rest.split_once('/').unwrap_or((rest, ""));
    let environment = host.split(':').next().unwrap_or_default().to_lowercase();
    let realm = path.split('/').next().unwrap_or_default().to_owned();
    let get = |k: &str| response.get(k).filter(|v| !v.is_null());
    let id_token = get("id_token").and_then(Value::as_str);
    let claims = match id_token {
        Some(token) => decode_part(token.split('.').nth(1).unwrap_or_default())?,
        None => json!({}),
    };
    // `__parse_account`.
    let (client_info, home_account_id) = match get("client_info").and_then(Value::as_str) {
        Some(info) => {
            let info = decode_part(info)?;
            match (text(&info, "uid"), text(&info, "utid")) {
                (Some(uid), Some(utid)) => {
                    let home = format!("{uid}.{utid}");
                    (Some(info.clone()), Value::String(home))
                }
                _ => (None, Value::Null),
            }
        }
        None => (None, Value::Null),
    };
    let (client_info, home_account_id) = match (client_info, claims.get("sub")) {
        (Some(info), _) => (Some(info), home_account_id),
        (None, Some(sub)) if claims.as_object().is_some_and(|c| !c.is_empty()) => {
            (Some(json!({"uid": sub})), sub.clone())
        }
        (None, _) => (None, Value::Null),
    };
    let mut scopes: Vec<&str> = scope.split_whitespace().collect();
    scopes.sort_unstable();
    let target = scopes.join(" ");
    if let Some(access_token) = get("access_token").and_then(Value::as_str) {
        let default_expires_in = match get("expires_on").filter(|v| !is_falsy(v)) {
            Some(v) => py_int(v)? - now,
            None => 600,
        };
        let expires_in = match response.get("expires_in") {
            Some(v) => py_int(v)?,
            None => default_expires_in,
        };
        let ext_expires_in = match response.get("ext_expires_in") {
            Some(v) => py_int(v)?,
            None => expires_in,
        };
        let mut at = json!({
            "credential_type": "AccessToken",
            "secret": access_token,
            "home_account_id": home_account_id,
            "environment": environment,
            "client_id": DEVELOPER_SIGN_ON_CLIENT_ID,
            "target": target,
            "realm": realm,
            "token_type": response.get("token_type").cloned().unwrap_or_else(|| json!("Bearer")),
            "cached_at": now.to_string(),
            "expires_on": (now + expires_in).to_string(),
            "extended_expires_on": (now + ext_expires_in).to_string(),
        });
        if let Some(refresh_in) = response.get("refresh_in") {
            at["refresh_on"] = Value::String((now + py_int(refresh_in)?).to_string());
        }
        persisted.modify("AccessToken", &at, Some(&at)).await?;
    }
    if client_info.is_some() {
        let username = claims
            .get("preferred_username")
            .or_else(|| claims.get("upn"))
            .filter(|v| !is_falsy(v))
            .cloned()
            .unwrap_or_else(|| json!(""));
        let account = json!({
            "home_account_id": home_account_id,
            "environment": environment,
            "realm": realm,
            "local_account_id": claims.get("oid").or_else(|| claims.get("sub")).cloned().unwrap_or(Value::Null),
            "username": username,
            "authority_type": if realm == "adfs" { "ADFS" } else { "MSSTS" },
        });
        persisted.modify("Account", &account, Some(&account)).await?;
    }
    if let Some(id_token) = id_token {
        let idt = json!({
            "credential_type": "IdToken",
            "secret": id_token,
            "home_account_id": home_account_id,
            "environment": environment,
            "realm": realm,
            "client_id": DEVELOPER_SIGN_ON_CLIENT_ID,
        });
        persisted.modify("IdToken", &idt, Some(&idt)).await?;
    }
    if let Some(refresh_token) = get("refresh_token").and_then(Value::as_str) {
        let mut rt = json!({
            "credential_type": "RefreshToken",
            "secret": refresh_token,
            "home_account_id": home_account_id,
            "environment": environment,
            "client_id": DEVELOPER_SIGN_ON_CLIENT_ID,
            "target": target,
            "last_modification_time": now.to_string(),
        });
        if let Some(foci) = response.get("foci") {
            rt["family_id"] = foci.clone();
        }
        persisted.modify("RefreshToken", &rt, Some(&rt)).await?;
    }
    let mut app_metadata = json!({
        "client_id": DEVELOPER_SIGN_ON_CLIENT_ID,
        "environment": environment,
    });
    if let Some(foci) = response.get("foci") {
        app_metadata["family_id"] = foci.clone();
    }
    persisted.modify("AppMetadata", &app_metadata, Some(&app_metadata)).await
}

/// `SharedTokenCacheCredential.get_token` inside `DefaultAzureCredential`
/// (user name `AZURE_USERNAME`, tenant `AZURE_TENANT_ID`), with the cache
/// changes MSAL persists under the lock file.
pub(super) async fn shared_token_cache(scope: &str) -> Attempt {
    if !cfg!(any(windows, target_os = "macos", target_os = "linux")) {
        return Err(Failure::Unavailable(
            "Shared token cache is not supported on this platform.".into(),
        ));
    }
    let Ok(persistence) = Persistence::new().await else {
        return Err(Failure::Unavailable("Shared token cache unavailable".into()));
    };
    let mut persisted =
        PersistedTokenCache { persistence, cache: Value::Object(serde_json::Map::new()) };
    match persisted.reload_for_search().await {
        Ok(()) => {}
        Err(LoadError::Unavailable) => {
            return Err(Failure::Unavailable("Shared token cache unavailable".into()));
        }
        Err(LoadError::Failed(e)) => {
            return Err(Failure::Failed(format!("Authentication failed: {e}")));
        }
    }
    let authority = authority();
    let aliases = environment_aliases(&authority_host(&authority));
    let username = env("AZURE_USERNAME");
    let tenant_id = env("AZURE_TENANT_ID");
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX));
    let selection =
        select(&persisted.cache, &aliases, username.as_deref(), tenant_id.as_deref(), scope, now)?;
    match selection {
        #[allow(clippy::cast_precision_loss)]
        Selection::Cached(token, expires_on) => {
            Ok((SecretString::new(token), until_unix(expires_on as f64)))
        }
        Selection::Refresh(refresh_tokens, account_username, expired) => {
            // The search that found no token evicts the expired ones.
            for at in &expired {
                persisted.modify("AccessToken", at, None).await.map_err(|e| {
                    Failure::Unavailable(format!("Error accessing cached data: {e}"))
                })?;
            }
            if let Some(refresh_token) = refresh_tokens.first() {
                // Inside the chain any failure makes the credential
                // unavailable.
                return redeem(&mut persisted, &authority, scope, refresh_token)
                    .await
                    .map_err(Failure::Unavailable);
            }
            let account = serde_json::json!({"username": account_username});
            Err(Failure::Unavailable(no_token(&account)))
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    fn aliases() -> Vec<String> {
        environment_aliases(&authority_host("https://login.microsoftonline.com"))
    }

    fn cache() -> Value {
        json!({
            "Account": {
                "a": {"home_account_id": "uid1.tid1", "environment": "login.windows.net", "username": "u1"},
                "b": {"home_account_id": "uid2.tid2", "environment": "login.microsoftonline.com", "username": "u2"},
                "c": {"home_account_id": "uid3.tid3", "environment": "login.chinacloudapi.cn", "username": "u3"}
            },
            "RefreshToken": {
                "r1": {"home_account_id": "uid1.tid1", "environment": "login.microsoftonline.com", "secret": "rt1", "family_id": "1"},
                "r2": {"home_account_id": "uid2.tid2", "environment": "login.microsoftonline.com", "secret": "rt2", "family_id": "1"},
                "r3": {"home_account_id": "uid3.tid3", "environment": "login.chinacloudapi.cn", "secret": "rt3", "family_id": "1"},
                "r4": {"home_account_id": "uid2.tid2", "environment": "login.microsoftonline.com", "secret": "rt4"}
            },
            "AccessToken": {
                "x": {"home_account_id": "uid2.tid2", "target": "s1 https://x/.default", "secret": "at", "expires_on": "1500"},
                "y": {"home_account_id": "uid2.tid2", "target": "https://y/.default", "secret": "near", "expires_on": "1200"}
            }
        })
    }

    fn unavailable(result: Result<Selection, Failure>) -> String {
        match result {
            Err(Failure::Unavailable(m)) => m,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn selects_accounts_tokens_and_messages() {
        let cache = cache();
        let aliases = aliases();
        assert!(aliases.contains(&"sts.windows.net".to_owned()));
        assert_eq!(environment_aliases("example.com"), vec!["example.com".to_owned()]);
        let m = unavailable(select(&cache, &aliases, None, None, "https://x/.default", 1000));
        assert!(m.contains("Multiple accounts\nwere found"));
        let m = unavailable(select(&cache, &aliases, Some("u3"), None, "s", 1000));
        assert!(
            m.ends_with("No account\nmatching the specified username: u3 was found in the cache.")
        );
        assert_eq!(
            select(&cache, &aliases, Some("u2"), None, "https://x/.default", 1000).unwrap(),
            Selection::Cached("at".into(), 1500)
        );
        // Within five minutes of expiry the refresh tokens are used.
        assert_eq!(
            select(&cache, &aliases, None, Some("tid2"), "https://y/.default", 1000).unwrap(),
            Selection::Refresh(vec!["rt2".into(), "rt4".into()], Some("u2".into()), vec![])
        );
        // An expired token is skipped.
        assert_eq!(
            select(&cache, &aliases, Some("u1"), None, "https://x/.default", 2000).unwrap(),
            Selection::Refresh(
                vec!["rt1".into()],
                Some("u1".into()),
                vec![cache["AccessToken"]["x"].clone(), cache["AccessToken"]["y"].clone()]
            )
        );
        let m = unavailable(select(&json!({}), &aliases, None, None, "s", 0));
        assert_eq!(m, NO_ACCOUNTS);
        let mut bad = cache.clone();
        bad["AccessToken"]["x"]["expires_on"] = json!("soon");
        let m = unavailable(select(&bad, &aliases, Some("u2"), None, "s", 0));
        assert!(m.starts_with("Error accessing cached data: invalid literal"));
        assert_eq!(account_to_string(&cache["Account"]["a"]), "(username: u1, tenant: tid1)");
    }

    #[test]
    fn python_json_and_cache_keys() {
        let mut out = String::new();
        python_json(&json!({"a": {"b": ["x\u{e9}", 1]}, "c": {}, "d": []}), 0, &mut out);
        assert_eq!(
            out,
            "{\n    \"a\": {\n        \"b\": [\n            \"x\\u00e9\",\n            1\n        ]\n    },\n    \"c\": {},\n    \"d\": []\n}"
        );
        let rt = json!({"home_account_id": "U.T", "environment": "Login", "client_id": "C", "target": "S"});
        assert_eq!(cache_key("RefreshToken", &rt), "u.t-login-refreshtoken-c--s");
        assert_eq!(cache_key("Account", &json!({"home_account_id": "U", "realm": "R"})), "u--r");
        assert_eq!(
            cache_key("AppMetadata", &json!({"environment": "E", "client_id": "C"})),
            "appmetadata-E-C"
        );
    }

    fn test_cache(dir: &std::path::Path, cache: Value) -> PersistedTokenCache {
        PersistedTokenCache {
            persistence: Persistence {
                location: dir.join(CACHE_NAME),
                #[cfg(target_os = "linux")]
                service: None,
            },
            cache,
        }
    }

    #[tokio::test]
    async fn redeems_and_writes_back_under_the_lock() {
        use base64::Engine as _;
        use wiremock::matchers::{body_string_contains, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};
        let dir = std::env::temp_dir().join(format!("lc-shared-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let server = MockServer::start().await;
        let b64 = base64::engine::general_purpose::URL_SAFE_NO_PAD;
        let client_info = b64.encode(br#"{"uid":"uid2","utid":"tid2"}"#);
        Mock::given(method("POST"))
            .and(path("/organizations/oauth2/v2.0/token"))
            .and(body_string_contains("refresh_token=rt2"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "access_token": "new-at", "expires_in": 7200, "refresh_token": "rt2-new",
                "client_info": client_info, "foci": "1", "token_type": "Bearer",
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/organizations/oauth2/v2.0/token"))
            .and(body_string_contains("refresh_token=bad"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error": "invalid_grant", "error_description": "expired",
            })))
            .mount(&server)
            .await;
        let mut persisted = test_cache(&dir, cache());
        let (token, _) =
            redeem(&mut persisted, &server.uri(), "https://y/.default", "rt2").await.unwrap();
        assert_eq!(token.expose(), "new-at");
        // What was saved is what a reload reads.
        persisted.cache = json!({});
        persisted.reload().await.unwrap();
        let saved = persisted.cache.clone();
        // MSAL keys the update by the entry's fields, not the fixture's key.
        let rt_key = "uid2.tid2-login.microsoftonline.com-refreshtoken---";
        assert_eq!(saved["RefreshToken"][rt_key]["secret"], "rt2-new");
        assert_eq!(saved["RefreshToken"][rt_key]["family_id"], "1");
        let host = server.uri().trim_start_matches("http://").split(':').next().unwrap().to_owned();
        let at_key = format!(
            "uid2.tid2-{host}-accesstoken-{DEVELOPER_SIGN_ON_CLIENT_ID}-organizations-https://y/.default"
        );
        assert_eq!(saved["AccessToken"][&at_key]["secret"], "new-at");
        assert!(saved["AccessToken"][&at_key]["refresh_on"].is_string());
        assert_eq!(saved["Account"][format!("uid2.tid2-{host}-organizations")]["username"], "");
        assert_eq!(
            saved["AppMetadata"][format!("appmetadata-{host}-{DEVELOPER_SIGN_ON_CLIENT_ID}")]["family_id"],
            "1"
        );
        assert!(!dir.join(format!("{CACHE_NAME}.lockfile")).exists());
        // `invalid_grant` evicts the refresh token.
        persisted.cache["RefreshToken"]["r9"] = json!({"credential_type": "RefreshToken", "secret": "bad", "home_account_id": "z", "environment": "e", "client_id": "c"});
        persisted
            .modify(
                "RefreshToken",
                &persisted.cache["RefreshToken"]["r9"].clone(),
                Some(&json!({})),
            )
            .await
            .unwrap();
        let error = redeem(&mut persisted, &server.uri(), "s", "bad").await.unwrap_err();
        assert_eq!(error, "Microsoft Entra ID error '(invalid_grant) expired'");
        assert!(
            entries(&persisted.cache, "RefreshToken")
                .iter()
                .all(|e| text(e, "secret") != Some("bad"))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
