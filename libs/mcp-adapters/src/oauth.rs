//! OAuth 2.1 for HTTP connections, the MCP SDK's `OAuthClientProvider`
//! (`mcp.client.auth`): protected resource metadata (RFC 9728),
//! authorization server metadata (RFC 8414 / OpenID discovery), dynamic
//! client registration (RFC 7591) or a client ID metadata document, the
//! authorization code grant with PKCE (S256), resource indicators
//! (RFC 8707), token refresh and scope step-up.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use base64::Engine as _;
use langchain_core::{Error, Result, SecretString};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use tokio::sync::Mutex;
use url::Url;

use crate::config::{AuthChallenge, McpAuth};

/// The `MCP-Protocol-Version` of metadata discovery requests, the SDK's
/// `LATEST_PROTOCOL_VERSION` (the newest revision of any era).
const DISCOVERY_PROTOCOL_VERSION: &str = "2026-07-28";

/// What a client says about itself when it registers, the MCP SDK's
/// `OAuthClientMetadata` (RFC 7591). Fields that are `None` are left out of
/// the registration request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OAuthClientMetadata {
    /// Where the authorization server sends the browser back; the first one
    /// is used.
    pub redirect_uris: Vec<String>,
    /// How the client authenticates at the token endpoint: `none`,
    /// `client_secret_post` (the default) or `client_secret_basic`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_endpoint_auth_method: Option<String>,
    /// The grants the client uses.
    #[serde(default = "default_grant_types")]
    pub grant_types: Vec<String>,
    /// The response types the client uses.
    #[serde(default = "default_response_types")]
    pub response_types: Vec<String>,
    /// The scope asked for, space-separated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    /// Name shown to the user.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_name: Option<String>,
    /// Home page of the client.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_uri: Option<String>,
    /// Logo of the client.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logo_uri: Option<String>,
    /// Contacts of the client's owner.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contacts: Option<Vec<String>>,
    /// Terms of service.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tos_uri: Option<String>,
    /// Privacy policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_uri: Option<String>,
    /// Identifier of the client software.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub software_id: Option<String>,
    /// Version of the client software.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub software_version: Option<String>,
}

fn default_grant_types() -> Vec<String> {
    vec!["authorization_code".into(), "refresh_token".into()]
}

fn default_response_types() -> Vec<String> {
    vec!["code".into()]
}

impl OAuthClientMetadata {
    /// Metadata with one redirect URI and the SDK's defaults:
    /// `client_secret_post`, the `authorization_code` and `refresh_token`
    /// grants and the `code` response type.
    pub fn new(redirect_uri: impl Into<String>) -> Self {
        Self {
            redirect_uris: vec![redirect_uri.into()],
            token_endpoint_auth_method: Some("client_secret_post".into()),
            grant_types: default_grant_types(),
            response_types: default_response_types(),
            scope: None,
            client_name: None,
            client_uri: None,
            logo_uri: None,
            contacts: None,
            tos_uri: None,
            policy_uri: None,
            software_id: None,
            software_version: None,
        }
    }
}

/// A registered client, the MCP SDK's `OAuthClientInformationFull`.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct OAuthClientInformation {
    /// The client identifier.
    pub client_id: String,
    /// The client secret, if one was issued.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_secret: Option<String>,
    /// When the identifier was issued, in seconds since the epoch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_id_issued_at: Option<i64>,
    /// When the secret expires, in seconds since the epoch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_secret_expires_at: Option<i64>,
    /// The authorization server the client was registered with. Never read
    /// from the wire.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub issuer: Option<String>,
    /// The registered metadata.
    #[serde(flatten)]
    pub metadata: OAuthClientMetadata,
}

impl std::fmt::Debug for OAuthClientInformation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OAuthClientInformation")
            .field("client_id", &self.client_id)
            .field("client_secret", &self.client_secret.as_ref().map(|_| "[REDACTED]"))
            .field("issuer", &self.issuer)
            .field("metadata", &self.metadata)
            .finish_non_exhaustive()
    }
}

/// Tokens from the token endpoint, the MCP SDK's `OAuthToken`.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct OAuthToken {
    /// The access token.
    pub access_token: String,
    /// Always `Bearer`.
    #[serde(default = "bearer")]
    pub token_type: String,
    /// Lifetime of the access token, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_in: Option<i64>,
    /// The granted scope.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    /// The refresh token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh_token: Option<String>,
}

fn bearer() -> String {
    "Bearer".into()
}

impl std::fmt::Debug for OAuthToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OAuthToken")
            .field("token_type", &self.token_type)
            .field("expires_in", &self.expires_in)
            .field("scope", &self.scope)
            .field("refresh_token", &self.refresh_token.is_some())
            .finish_non_exhaustive()
    }
}

/// Where tokens and the registered client are kept, the MCP SDK's
/// `TokenStorage`.
#[async_trait]
pub trait TokenStorage: Send + Sync {
    /// The stored tokens.
    async fn get_tokens(&self) -> Result<Option<OAuthToken>>;
    /// Stores tokens.
    async fn set_tokens(&self, tokens: Option<OAuthToken>) -> Result<()>;
    /// The stored client.
    async fn get_client_info(&self) -> Result<Option<OAuthClientInformation>>;
    /// Stores the client.
    async fn set_client_info(&self, client_info: Option<OAuthClientInformation>) -> Result<()>;
}

/// Keeps tokens and the client in memory.
#[derive(Debug, Default)]
pub struct InMemoryTokenStorage {
    tokens: Mutex<Option<OAuthToken>>,
    client_info: Mutex<Option<OAuthClientInformation>>,
}

impl InMemoryTokenStorage {
    /// Empty storage.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl TokenStorage for InMemoryTokenStorage {
    async fn get_tokens(&self) -> Result<Option<OAuthToken>> {
        Ok(self.tokens.lock().await.clone())
    }

    async fn set_tokens(&self, tokens: Option<OAuthToken>) -> Result<()> {
        *self.tokens.lock().await = tokens;
        Ok(())
    }

    async fn get_client_info(&self) -> Result<Option<OAuthClientInformation>> {
        Ok(self.client_info.lock().await.clone())
    }

    async fn set_client_info(&self, client_info: Option<OAuthClientInformation>) -> Result<()> {
        *self.client_info.lock().await = client_info;
        Ok(())
    }
}

/// What the authorization server sent back to the redirect URI, the MCP
/// SDK's `AuthorizationCodeResult`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorizationCode {
    /// The authorization code.
    pub code: String,
    /// The `state` parameter.
    pub state: Option<String>,
    /// The `iss` parameter (RFC 9207).
    pub iss: Option<String>,
}

/// Sends the user to the authorization server and receives the answer:
/// the provider's `redirect_handler` and `callback_handler`.
#[async_trait]
pub trait OAuthInteraction: Send + Sync {
    /// Shows or opens the authorization URL.
    async fn redirect(&self, authorization_url: &str) -> Result<()>;
    /// Waits for the authorization server's answer at the redirect URI.
    async fn callback(&self) -> Result<AuthorizationCode>;
}

#[derive(Default)]
struct FlowState {
    initialized: bool,
    tokens: Option<OAuthToken>,
    expires_at: Option<f64>,
    client_info: Option<OAuthClientInformation>,
    resource_metadata: Option<Map<String, Value>>,
    oauth_metadata: Option<Map<String, Value>>,
    auth_server_url: Option<String>,
    client_metadata: Option<OAuthClientMetadata>,
    /// The `MCP-Protocol-Version` of the latest request, the SDK's
    /// `context.protocol_version`.
    protocol_version: Option<String>,
}

/// OAuth 2.1 credentials for an MCP server, the MCP SDK's
/// `OAuthClientProvider`; give it to
/// [`HttpConnection::auth`](crate::HttpConnection::auth).
///
/// Before a session is opened it supplies the stored access token, after
/// refreshing it with the refresh token when it expired. When the server
/// refuses the session (401, or 403 `insufficient_scope`), it discovers the
/// server's authorization server, registers the client (dynamic client
/// registration, or the client ID metadata document when the server
/// supports it and a URL is configured), runs the authorization code grant
/// with PKCE through the [`OAuthInteraction`], stores the tokens and lets
/// the session be opened again.
pub struct OAuthClientProvider {
    server_url: String,
    client_metadata: OAuthClientMetadata,
    storage: Arc<dyn TokenStorage>,
    interaction: Arc<dyn OAuthInteraction>,
    client_metadata_url: Option<String>,
    http: reqwest::Client,
    state: Mutex<FlowState>,
}

impl std::fmt::Debug for OAuthClientProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OAuthClientProvider")
            .field("server_url", &self.server_url)
            .field("client_metadata", &self.client_metadata)
            .field("client_metadata_url", &self.client_metadata_url)
            .finish_non_exhaustive()
    }
}

fn flow_error(message: impl Into<String>) -> Error {
    Error::Transport { message: message.into(), retryable: false }
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or_default()
}

fn origin(url: &Url) -> String {
    let mut base = format!("{}://{}", url.scheme(), url.host_str().unwrap_or_default());
    if let Some(port) = url.port() {
        base.push_str(&format!(":{port}"));
    }
    base
}

impl OAuthClientProvider {
    /// A provider for the MCP server at `server_url`.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] when the URL is not valid or the HTTP client cannot
    /// be built.
    pub fn new(
        server_url: impl Into<String>,
        client_metadata: OAuthClientMetadata,
        storage: Arc<dyn TokenStorage>,
        interaction: Arc<dyn OAuthInteraction>,
    ) -> Result<Self> {
        let server_url = server_url.into();
        Url::parse(&server_url)
            .map_err(|e| Error::Config(format!("the MCP server URL is not valid: {e}")))?;
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .connect_timeout(Duration::from_secs(10))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| Error::Config(format!("the HTTP client could not be created: {e}")))?;
        Ok(Self {
            server_url,
            client_metadata,
            storage,
            interaction,
            client_metadata_url: None,
            http,
            state: Mutex::new(FlowState::default()),
        })
    }

    /// Uses a client ID metadata document at this URL instead of dynamic
    /// registration when the authorization server supports it, the SDK's
    /// `client_metadata_url`.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] unless it is an HTTPS URL with a path other than
    /// `/`.
    pub fn with_client_metadata_url(mut self, url: impl Into<String>) -> Result<Self> {
        let url = url.into();
        let valid = Url::parse(&url).is_ok_and(|parsed| {
            parsed.scheme() == "https" && !parsed.path().is_empty() && parsed.path() != "/"
        });
        if !valid {
            return Err(Error::Config(format!(
                "client_metadata_url must be a valid HTTPS URL with a non-root pathname, got: {url}"
            )));
        }
        self.client_metadata_url = Some(url);
        Ok(self)
    }

    async fn initialize(&self, state: &mut FlowState) -> Result<()> {
        if !state.initialized {
            state.tokens = self.storage.get_tokens().await?;
            state.client_info = self.storage.get_client_info().await?;
            state.expires_at = None;
            state.initialized = true;
        }
        Ok(())
    }

    fn token_valid(state: &FlowState) -> bool {
        state.tokens.as_ref().is_some_and(|t| !t.access_token.is_empty())
            && state.expires_at.is_none_or(|expiry| now() <= expiry)
    }

    async fn store_tokens(&self, state: &mut FlowState, tokens: OAuthToken) -> Result<()> {
        state.expires_at = tokens.expires_in.map(|seconds| now() + seconds as f64);
        self.storage.set_tokens(Some(tokens.clone())).await?;
        state.tokens = Some(tokens);
        Ok(())
    }

    fn auth_base_url(&self) -> String {
        Url::parse(&self.server_url).map(|u| origin(&u)).unwrap_or_default()
    }

    fn endpoint(&self, state: &FlowState, key: &str, fallback: &str) -> String {
        state
            .oauth_metadata
            .as_ref()
            .and_then(|m| m.get(key))
            .and_then(Value::as_str)
            .map_or_else(|| format!("{}{fallback}", self.auth_base_url()), str::to_owned)
    }

    /// The `resource` parameter (RFC 8707): the server URL, or the
    /// protected resource's identifier when it is a parent of it.
    fn resource(&self, state: &FlowState) -> String {
        let canonical = canonical_resource(&self.server_url);
        if let Some(prm) =
            state.resource_metadata.as_ref().and_then(|m| m.get("resource")).and_then(Value::as_str)
            && is_parent_resource(prm, &canonical)
        {
            return prm.to_owned();
        }
        canonical
    }

    fn client_auth(
        client_info: &OAuthClientInformation,
        body: &mut Vec<(String, String)>,
    ) -> Result<Option<String>> {
        let method = client_info.metadata.token_endpoint_auth_method.as_deref();
        match (method, client_info.client_secret.as_deref()) {
            (Some("client_secret_basic"), Some(secret)) => {
                let encode = |s: &str| {
                    url::form_urlencoded::byte_serialize(s.as_bytes())
                        .collect::<String>()
                        .replace('+', "%20")
                };
                let raw = format!("{}:{}", encode(&client_info.client_id), encode(secret));
                body.retain(|(k, _)| k != "client_secret");
                Ok(Some(format!("Basic {}", base64::engine::general_purpose::STANDARD.encode(raw))))
            }
            (Some("client_secret_post"), Some(secret)) => {
                body.push(("client_secret".into(), secret.to_owned()));
                Ok(None)
            }
            // `private_key_jwt` adds its assertion in the provider that
            // implements it, not here, as in the SDK's `prepare_token_auth`.
            (
                None
                | Some("none" | "client_secret_basic" | "client_secret_post" | "private_key_jwt"),
                _,
            ) => Ok(None),
            (Some(other), _) => Err(flow_error(format!(
                "Registered client uses unsupported token_endpoint_auth_method '{other}'"
            ))),
        }
    }

    async fn token_request(
        &self,
        url: &str,
        mut body: Vec<(String, String)>,
        client_info: &OAuthClientInformation,
    ) -> Result<reqwest::Response> {
        let authorization = Self::client_auth(client_info, &mut body)?;
        let form = form_encode(body.iter().map(|(k, v)| (k.as_str(), v.as_str())));
        let mut request = self
            .http
            .post(url)
            .header("Content-Type", "application/x-www-form-urlencoded")
            .body(form);
        if let Some(authorization) = authorization {
            request = request.header("Authorization", authorization);
        }
        request.send().await.map_err(|e| flow_error(format!("token request failed: {e}")))
    }

    async fn refresh(&self, state: &mut FlowState) -> Result<bool> {
        let (Some(tokens), Some(client_info)) = (state.tokens.clone(), state.client_info.clone())
        else {
            return Ok(false);
        };
        let Some(refresh_token) = tokens.refresh_token.clone() else { return Ok(false) };
        let url = self.endpoint(state, "token_endpoint", "/token");
        let mut body = vec![
            ("grant_type".into(), "refresh_token".into()),
            ("refresh_token".into(), refresh_token.clone()),
            ("client_id".into(), client_info.client_id.clone()),
        ];
        if include_resource(state) {
            body.push(("resource".into(), self.resource(state)));
        }
        let response = self.token_request(&url, body, &client_info).await?;
        // A failed refresh forgets the tokens of this flow (`clear_tokens`),
        // not those in storage.
        if response.status().as_u16() != 200 {
            tracing::warn!("Token refresh failed: {}", response.status().as_u16());
            state.tokens = None;
            state.expires_at = None;
            return Ok(false);
        }
        let text = response.text().await.unwrap_or_default();
        let Ok(mut refreshed) = serde_json::from_str::<OAuthToken>(&text) else {
            tracing::error!("Invalid refresh response");
            state.tokens = None;
            state.expires_at = None;
            return Ok(false);
        };
        if refreshed.scope.is_none() {
            refreshed.scope.clone_from(&tokens.scope);
        }
        if refreshed.refresh_token.is_none() {
            refreshed.refresh_token = Some(refresh_token);
        }
        self.store_tokens(state, refreshed).await?;
        Ok(true)
    }

    async fn get_json(&self, url: &str) -> Result<(u16, Option<Map<String, Value>>)> {
        let response = self
            .http
            .get(url)
            .header("MCP-Protocol-Version", DISCOVERY_PROTOCOL_VERSION)
            .send()
            .await
            .map_err(|e| flow_error(format!("OAuth discovery failed: {e}")))?;
        let status = response.status().as_u16();
        let body = response.text().await.unwrap_or_default();
        Ok((status, serde_json::from_str(&body).ok()))
    }

    /// Steps 1 and 2: the protected resource and authorization server
    /// metadata.
    async fn discover(&self, state: &mut FlowState, challenge: &AuthChallenge) -> Result<()> {
        let server = Url::parse(&self.server_url)
            .map_err(|e| Error::Config(format!("the MCP server URL is not valid: {e}")))?;
        let www_url = www_auth_field(&challenge.www_authenticate, "resource_metadata");
        let mut server_error = None;
        for url in protected_resource_urls(www_url.as_deref(), &server) {
            let (status, body) = self.get_json(&url).await?;
            if status >= 500 || status == 429 {
                server_error = Some(status);
            }
            // `ProtectedResourceMetadata` requires `resource` and
            // `authorization_servers`; a body without them is tried as the
            // next URL.
            if status == 200
                && let Some(body) = body
                && body.get("authorization_servers").and_then(Value::as_array).is_some()
                && let Some(resource) = body.get("resource").and_then(Value::as_str)
            {
                let canonical = canonical_resource(&self.server_url);
                if !resource.is_empty() && !is_parent_resource(resource, &canonical) {
                    return Err(flow_error(format!(
                        "Protected resource {resource} does not match expected {canonical}"
                    )));
                }
                state.auth_server_url = body
                    .get("authorization_servers")
                    .and_then(|a| a.get(0))
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                state.resource_metadata = Some(body);
                server_error = None;
                break;
            }
        }
        if let Some(status) = server_error {
            return Err(flow_error(format!(
                "Protected resource metadata request failed: HTTP {status}"
            )));
        }
        let mut expected_issuer = self.expected_issuer(state);
        // SEP-2352: credentials registered with another issuer are dropped
        // (with the tokens and that server's metadata) so the flow registers
        // again; storage keeps them until new ones replace them.
        if let Some(info) = &state.client_info
            && !credentials_match_issuer(
                info,
                &expected_issuer,
                self.client_metadata_url.as_deref(),
            )
        {
            state.client_info = None;
            state.tokens = None;
            state.expires_at = None;
            state.oauth_metadata = None;
        }
        for url in authorization_server_urls(state.auth_server_url.as_deref(), &server) {
            let (status, body) = self.get_json(&url).await?;
            if status == 200 {
                let Some(body) = body else { continue };
                let issuer = body.get("issuer").and_then(Value::as_str).unwrap_or_default();
                // On the legacy path a root issuer rendered with its trailing
                // slash names the same origin.
                if state.auth_server_url.is_none() && issuers_match(issuer, &expected_issuer) {
                    issuer.clone_into(&mut expected_issuer);
                }
                if !issuers_match(issuer, &expected_issuer) {
                    return Err(flow_error(format!(
                        "Authorization server metadata issuer mismatch: {issuer} != \
                         {expected_issuer}"
                    )));
                }
                state.oauth_metadata = Some(body);
                break;
            }
            // 3xx (redirects are not followed) and 4xx: not served here, try
            // the next candidate; anything else stops discovery.
            if !(300..500).contains(&status) {
                break;
            }
        }
        Ok(())
    }

    /// The issuer metadata and credentials must belong to, the SDK's
    /// `_expected_issuer`: the advertised authorization server, or on the
    /// legacy path the server's origin.
    fn expected_issuer(&self, state: &FlowState) -> String {
        state.auth_server_url.clone().unwrap_or_else(|| self.auth_base_url())
    }

    async fn register(&self, state: &mut FlowState) -> Result<OAuthClientInformation> {
        let metadata =
            state.client_metadata.clone().unwrap_or_else(|| self.client_metadata.clone());
        let supports_cimd = state
            .oauth_metadata
            .as_ref()
            .and_then(|m| m.get("client_id_metadata_document_supported"))
            .and_then(Value::as_bool)
            == Some(true);
        // SEP-2352: the issuer to bind the credentials to, once metadata
        // for it was found.
        let discovered_issuer = state.oauth_metadata.as_ref().map(|_| self.expected_issuer(state));
        if let Some(url) = self.client_metadata_url.as_ref().filter(|_| supports_cimd) {
            let mut metadata = metadata;
            metadata.token_endpoint_auth_method = Some("none".into());
            return Ok(OAuthClientInformation {
                client_id: url.clone(),
                client_secret: None,
                client_id_issued_at: None,
                client_secret_expires_at: None,
                issuer: discovered_issuer,
                metadata,
            });
        }
        let fallback_base = self.auth_base_url();
        let registration_endpoint = state
            .oauth_metadata
            .as_ref()
            .and_then(|m| m.get("registration_endpoint"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let url = registration_endpoint
            .map_or_else(|| format!("{fallback_base}/register"), str::to_owned);
        // The binding is recorded only when the registration reached the
        // discovered server: through its own registration endpoint, or a
        // `/register` fallback on the issuer's own origin.
        let issuer = discovered_issuer.filter(|issuer| {
            registration_endpoint.is_some()
                || Url::parse(issuer).is_ok_and(|u| origin(&u) == fallback_base)
        });
        let body = serde_json::to_string(&metadata)
            .map_err(|e| flow_error(format!("Registration failed: {e}")))?;
        let response = self
            .http
            .post(&url)
            .header("Content-Type", "application/json")
            .body(body)
            .send()
            .await
            .map_err(|e| flow_error(format!("Registration failed: {e}")))?;
        let status = response.status().as_u16();
        let text = response.text().await.unwrap_or_default();
        if status != 200 && status != 201 {
            return Err(flow_error(format!("Registration failed: {status} {text}")));
        }
        let mut value: Value = serde_json::from_str(&text)
            .map_err(|e| flow_error(format!("Invalid registration response: {e}")))?;
        if let Some(object) = value.as_object_mut() {
            object.remove("issuer");
        }
        let mut info: OAuthClientInformation = serde_json::from_value(value)
            .map_err(|e| flow_error(format!("Invalid registration response: {e}")))?;
        check_registration_usable(&info)?;
        info.issuer = issuer;
        Ok(info)
    }

    async fn authorize(
        &self,
        state: &mut FlowState,
        client_info: &OAuthClientInformation,
    ) -> Result<()> {
        let verifier = pkce_verifier();
        let challenge = pkce_challenge(&verifier);
        let oauth_state = random_token(32);
        // The redirect URI and scope come from the client's own metadata,
        // the SDK's `context.client_metadata`, not the stored registration.
        let metadata = state.client_metadata.as_ref().unwrap_or(&self.client_metadata);
        let redirect_uri =
            metadata.redirect_uris.first().cloned().ok_or_else(|| {
                flow_error("No redirect URIs provided for authorization code grant")
            })?;
        let scope = metadata.scope.clone();
        let mut params: Vec<(&str, String)> = vec![
            ("response_type", "code".into()),
            ("client_id", client_info.client_id.clone()),
            ("redirect_uri", redirect_uri.clone()),
            ("state", oauth_state.clone()),
            ("code_challenge", challenge),
            ("code_challenge_method", "S256".into()),
        ];
        if include_resource(state) {
            params.push(("resource", self.resource(state)));
        }
        if let Some(scope) = &scope {
            params.push(("scope", scope.clone()));
            if scope.split_whitespace().any(|s| s == "offline_access") {
                params.push(("prompt", "consent".into()));
            }
        }
        let endpoint = self.endpoint(state, "authorization_endpoint", "/authorize");
        let query = form_encode(params.iter().map(|(k, v)| (*k, v.as_str())));
        let authorization_url = format!("{endpoint}?{query}");
        self.interaction.redirect(&authorization_url).await?;
        let answer = self.interaction.callback().await?;
        let state_matches = answer
            .state
            .as_deref()
            .is_some_and(|got| constant_time_eq(got.as_bytes(), oauth_state.as_bytes()));
        if !state_matches {
            return Err(flow_error(format!(
                "State parameter mismatch: {} != {oauth_state}",
                answer.state.as_deref().unwrap_or("None")
            )));
        }
        let expected_issuer =
            state.oauth_metadata.as_ref().and_then(|m| m.get("issuer")).and_then(Value::as_str);
        let iss_required = state
            .oauth_metadata
            .as_ref()
            .and_then(|m| m.get("authorization_response_iss_parameter_supported"))
            .and_then(Value::as_bool)
            == Some(true);
        match (&answer.iss, expected_issuer) {
            (Some(iss), expected) if Some(iss.as_str()) != expected => {
                return Err(flow_error(format!(
                    "Authorization response iss mismatch: {iss} != {}",
                    expected.unwrap_or("None")
                )));
            }
            (None, _) if iss_required => {
                return Err(flow_error(
                    "Authorization response missing iss parameter advertised by the \
                     authorization server",
                ));
            }
            _ => {}
        }
        if answer.code.is_empty() {
            return Err(flow_error("No authorization code received"));
        }
        let url = self.endpoint(state, "token_endpoint", "/token");
        let mut body = vec![
            ("grant_type".into(), "authorization_code".into()),
            ("code".into(), answer.code.clone()),
            ("redirect_uri".into(), redirect_uri),
            ("client_id".into(), client_info.client_id.clone()),
            ("code_verifier".into(), verifier),
        ];
        if include_resource(state) {
            body.push(("resource".into(), self.resource(state)));
        }
        let response = self.token_request(&url, body, client_info).await?;
        let status = response.status().as_u16();
        let text = response.text().await.unwrap_or_default();
        if status != 200 && status != 201 {
            return Err(flow_error(format!("Token exchange failed ({status}): {text}")));
        }
        let mut tokens: OAuthToken = serde_json::from_str(&text)
            .map_err(|e| flow_error(format!("Invalid token response: {e}")))?;
        if tokens.scope.is_none() {
            tokens.scope = scope;
        }
        self.store_tokens(state, tokens).await
    }
}

#[async_trait]
impl McpAuth for OAuthClientProvider {
    async fn headers(&self) -> Result<BTreeMap<String, SecretString>> {
        self.request_headers(None).await
    }

    /// The start of the SDK's `_auth_flow` for one request: it records the
    /// request's protocol version, refreshes an expired token that can be
    /// refreshed (a failed refresh reloads storage next time) and adds a
    /// valid token.
    async fn request_headers(
        &self,
        protocol_version: Option<&str>,
    ) -> Result<BTreeMap<String, SecretString>> {
        let mut state = self.state.lock().await;
        self.initialize(&mut state).await?;
        state.protocol_version = protocol_version.map(str::to_owned);
        let can_refresh = state.client_info.is_some()
            && state
                .tokens
                .as_ref()
                .is_some_and(|t| t.refresh_token.as_deref().is_some_and(|r| !r.is_empty()));
        if !Self::token_valid(&state) && can_refresh && !self.refresh(&mut state).await? {
            state.initialized = false;
        }
        let mut headers = BTreeMap::new();
        if Self::token_valid(&state)
            && let Some(tokens) = &state.tokens
        {
            headers.insert(
                "Authorization".to_owned(),
                SecretString::new(format!("Bearer {}", tokens.access_token)),
            );
        }
        Ok(headers)
    }

    async fn on_unauthorized(&self, challenge: &AuthChallenge) -> Result<bool> {
        let step_up = challenge.status == 403;
        if step_up
            && www_auth_field(&challenge.www_authenticate, "error").as_deref()
                != Some("insufficient_scope")
        {
            return Ok(false);
        }
        let mut state = self.state.lock().await;
        self.initialize(&mut state).await?;
        let granted = state.tokens.as_ref().and_then(|t| t.scope.clone());
        if !step_up || state.oauth_metadata.is_none() {
            self.discover(&mut state, challenge).await?;
        }
        let challenged = client_metadata_scopes(
            www_auth_field(&challenge.www_authenticate, "scope"),
            state.resource_metadata.as_ref(),
            state.oauth_metadata.as_ref(),
            &self.client_metadata.grant_types,
        );
        let mut metadata =
            state.client_metadata.clone().unwrap_or_else(|| self.client_metadata.clone());
        if step_up {
            let union = scope_union(&[
                metadata.scope.as_deref(),
                granted.as_deref(),
                challenged.as_deref(),
            ]);
            metadata.scope = union;
        } else if challenged.is_some() {
            metadata.scope = challenged;
        }
        state.client_metadata = Some(metadata);
        let client_info = match state.client_info.clone() {
            Some(info) => info,
            None => {
                let info = self.register(&mut state).await?;
                self.storage.set_client_info(Some(info.clone())).await?;
                state.client_info = Some(info.clone());
                info
            }
        };
        self.authorize(&mut state, &client_info).await?;
        Ok(true)
    }
}

/// Whether a registration this flow completed can be used, the SDK's
/// `check_registration_usable`: a token endpoint auth method the
/// authorization code flow can apply, and a secret for a secret-based one.
fn check_registration_usable(info: &OAuthClientInformation) -> Result<()> {
    let method = info.metadata.token_endpoint_auth_method.as_deref();
    let repr = |m: Option<&str>| m.map_or_else(|| "None".to_owned(), |m| format!("'{m}'"));
    if !matches!(method, None | Some("none" | "client_secret_post" | "client_secret_basic")) {
        return Err(flow_error(format!(
            "Authorization server registered the client with unsupported \
             token_endpoint_auth_method {}",
            repr(method)
        )));
    }
    if matches!(method, Some("client_secret_post" | "client_secret_basic"))
        && info.client_secret.is_none()
    {
        return Err(flow_error(format!(
            "Authorization server registered the client for {} but issued no client_secret",
            repr(method)
        )));
    }
    Ok(())
}

/// A field of a `WWW-Authenticate` header, quoted or not, the SDK's
/// `extract_field_from_www_auth`.
pub(crate) fn www_auth_field(header: &str, field: &str) -> Option<String> {
    let mut search = header;
    while let Some(index) = search.find(field) {
        let rest = &search[index + field.len()..];
        if let Some(rest) = rest.strip_prefix('=') {
            if let Some(quoted) = rest.strip_prefix('"') {
                if let Some(end) = quoted.find('"')
                    && end > 0
                {
                    return Some(quoted[..end].to_owned());
                }
            } else {
                let end = rest.find(|c: char| c.is_whitespace() || c == ',').unwrap_or(rest.len());
                if end > 0 {
                    return Some(rest[..end].to_owned());
                }
            }
        }
        search = &search[index + field.len()..];
    }
    None
}

fn protected_resource_urls(www_url: Option<&str>, server: &Url) -> Vec<String> {
    let mut urls = Vec::new();
    if let Some(url) = www_url.filter(|u| !u.is_empty()) {
        urls.push(url.to_owned());
    }
    let base = origin(server);
    let path = server.path();
    if !path.is_empty() && path != "/" {
        urls.push(format!("{base}/.well-known/oauth-protected-resource{path}"));
    }
    urls.push(format!("{base}/.well-known/oauth-protected-resource"));
    urls
}

fn authorization_server_urls(auth_server: Option<&str>, server: &Url) -> Vec<String> {
    let Some(parsed) = auth_server.and_then(|a| Url::parse(a).ok()) else {
        return vec![format!("{}/.well-known/oauth-authorization-server", origin(server))];
    };
    let base = origin(&parsed);
    let path = parsed.path().trim_end_matches('/');
    if path.is_empty() {
        vec![
            format!("{base}/.well-known/oauth-authorization-server"),
            format!("{base}/.well-known/openid-configuration"),
        ]
    } else {
        vec![
            format!("{base}/.well-known/oauth-authorization-server{path}"),
            format!("{base}/.well-known/openid-configuration{path}"),
            format!("{base}{path}/.well-known/openid-configuration"),
        ]
    }
}

/// The SDK's `get_client_metadata_scopes`.
fn client_metadata_scopes(
    www_scope: Option<String>,
    resource_metadata: Option<&Map<String, Value>>,
    oauth_metadata: Option<&Map<String, Value>>,
    grant_types: &[String],
) -> Option<String> {
    let joined = |metadata: Option<&Map<String, Value>>| {
        metadata
            .and_then(|m| m.get("scopes_supported"))
            .and_then(Value::as_array)
            .map(|scopes| scopes.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(" "))
    };
    let selected =
        www_scope.or_else(|| joined(resource_metadata)).or_else(|| joined(oauth_metadata))?;
    let offline = oauth_metadata
        .and_then(|m| m.get("scopes_supported"))
        .and_then(Value::as_array)
        .is_some_and(|s| s.iter().any(|v| v.as_str() == Some("offline_access")));
    if offline
        && grant_types.iter().any(|g| g == "refresh_token")
        && !selected.split_whitespace().any(|s| s == "offline_access")
    {
        return Some(format!("{selected} offline_access"));
    }
    Some(selected)
}

fn scope_union(scopes: &[Option<&str>]) -> Option<String> {
    let mut seen: Vec<&str> = Vec::new();
    let mut any = false;
    for scope in scopes.iter().flatten() {
        any = true;
        for part in scope.split_whitespace() {
            if !seen.contains(&part) {
                seen.push(part);
            }
        }
    }
    any.then(|| seen.join(" "))
}

/// The SDK's `issuers_match`: equal, or a root issuer with and without its
/// trailing slash.
fn issuers_match(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let (shorter, longer) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    longer.strip_suffix('/') == Some(shorter)
        && Url::parse(shorter).is_ok_and(|u| origin(&u) == shorter)
}

fn credentials_match_issuer(
    info: &OAuthClientInformation,
    issuer: &str,
    client_metadata_url: Option<&str>,
) -> bool {
    if client_metadata_url.is_some_and(|url| url == info.client_id) {
        return true;
    }
    info.issuer.as_deref().is_none_or(|registered| issuers_match(registered, issuer))
}

/// Whether OAuth requests carry `resource` (RFC 8707), the SDK's
/// `should_include_resource_param`: with protected resource metadata, or
/// once a request carried protocol version `2025-06-18` or newer.
fn include_resource(state: &FlowState) -> bool {
    if state.resource_metadata.is_some() {
        return true;
    }
    const KNOWN: [&str; 5] = ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25", "2026-07-28"];
    let position = |version: &str| KNOWN.iter().position(|known| *known == version);
    match (state.protocol_version.as_deref().and_then(position), position("2025-06-18")) {
        (Some(version), Some(minimum)) => version >= minimum,
        _ => false,
    }
}

/// The server URL without fragment, the SDK's `resource_url_from_server_url`.
fn canonical_resource(server_url: &str) -> String {
    match Url::parse(server_url) {
        Ok(mut url) => {
            url.set_fragment(None);
            let text = url.to_string();
            if url.path() == "/" && !server_url.ends_with('/') {
                text.trim_end_matches('/').to_owned()
            } else {
                text
            }
        }
        Err(_) => server_url.to_owned(),
    }
}

/// Whether `parent` identifies `resource` or a resource containing it, the
/// SDK's `check_resource_allowed`.
fn is_parent_resource(parent: &str, resource: &str) -> bool {
    let (Ok(parent), Ok(resource)) = (Url::parse(parent), Url::parse(resource)) else {
        return false;
    };
    if origin(&parent) != origin(&resource) {
        return false;
    }
    let parent_path = parent.path().trim_end_matches('/');
    let path = resource.path();
    parent_path.is_empty()
        || path == parent_path
        || path.strip_prefix(parent_path).is_some_and(|rest| rest.starts_with('/'))
}

fn form_encode<'a>(pairs: impl Iterator<Item = (&'a str, &'a str)>) -> String {
    let mut serializer = url::form_urlencoded::Serializer::new(String::new());
    for (key, value) in pairs {
        serializer.append_pair(key, value);
    }
    serializer.finish()
}

fn random_token(bytes: usize) -> String {
    let mut buffer = vec![0u8; bytes];
    let _ = getrandom::fill(&mut buffer);
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(buffer)
}

/// 128 characters of `[A-Za-z0-9-._~]`, the SDK's `PKCEParameters.generate`.
fn pkce_verifier() -> String {
    const CHARS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~";
    let mut verifier = String::with_capacity(128);
    while verifier.len() < 128 {
        let mut buffer = [0u8; 64];
        let _ = getrandom::fill(&mut buffer);
        // Rejection sampling keeps the choice uniform: 66 characters, 3 × 66 = 198.
        for byte in buffer {
            if usize::from(byte) < 198 && verifier.len() < 128 {
                verifier.push(char::from(CHARS[usize::from(byte) % CHARS.len()]));
            }
        }
    }
    verifier
}

fn pkce_challenge(verifier: &str) -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()))
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn reads_www_authenticate_fields() {
        let header = r#"Bearer error="insufficient_scope", scope="read write", resource_metadata=https://a/x"#;
        assert_eq!(www_auth_field(header, "scope").as_deref(), Some("read write"));
        assert_eq!(www_auth_field(header, "resource_metadata").as_deref(), Some("https://a/x"));
        assert_eq!(www_auth_field(header, "error").as_deref(), Some("insufficient_scope"));
        assert_eq!(www_auth_field("Bearer", "scope"), None);
    }

    #[test]
    fn discovery_urls_follow_the_sdk_order() {
        let server = Url::parse("https://mcp.example.com/v1/mcp").unwrap();
        assert_eq!(
            protected_resource_urls(Some("https://m/prm"), &server),
            [
                "https://m/prm",
                "https://mcp.example.com/.well-known/oauth-protected-resource/v1/mcp",
                "https://mcp.example.com/.well-known/oauth-protected-resource",
            ]
        );
        assert_eq!(
            authorization_server_urls(Some("https://auth.example.com/tenant/"), &server),
            [
                "https://auth.example.com/.well-known/oauth-authorization-server/tenant",
                "https://auth.example.com/.well-known/openid-configuration/tenant",
                "https://auth.example.com/tenant/.well-known/openid-configuration",
            ]
        );
        assert_eq!(
            authorization_server_urls(None, &server),
            ["https://mcp.example.com/.well-known/oauth-authorization-server"]
        );
    }

    #[test]
    fn selects_scopes_like_the_sdk() {
        let asm: Map<String, Value> = serde_json::from_value(
            serde_json::json!({"scopes_supported": ["a", "offline_access"]}),
        )
        .unwrap();
        let grants = default_grant_types();
        assert_eq!(
            client_metadata_scopes(Some("x".into()), None, Some(&asm), &grants).as_deref(),
            Some("x offline_access")
        );
        assert_eq!(
            client_metadata_scopes(None, None, Some(&asm), &grants).as_deref(),
            Some("a offline_access")
        );
        assert_eq!(client_metadata_scopes(None, None, None, &grants), None);
        assert_eq!(scope_union(&[Some("a b"), None, Some("b c")]).as_deref(), Some("a b c"));
    }

    #[test]
    fn matches_issuers_and_resources() {
        assert!(issuers_match("https://a.example", "https://a.example/"));
        assert!(!issuers_match("https://a.example/x", "https://a.example/x/"));
        assert!(is_parent_resource("https://a.example/", "https://a.example/mcp"));
        assert!(is_parent_resource("https://a.example/mcp", "https://a.example/mcp"));
        assert!(!is_parent_resource("https://a.example/mc", "https://a.example/mcp"));
        assert!(!is_parent_resource("https://b.example/", "https://a.example/mcp"));
    }

    #[test]
    fn sends_resource_like_the_sdk() {
        let mut state = FlowState::default();
        assert!(!include_resource(&state));
        state.protocol_version = Some("2025-03-26".into());
        assert!(!include_resource(&state));
        state.protocol_version = Some("2025-06-18".into());
        assert!(include_resource(&state));
        state.protocol_version = Some("unknown".into());
        assert!(!include_resource(&state));
        state.resource_metadata = Some(Map::new());
        assert!(include_resource(&state));
    }

    #[test]
    fn pkce_parameters() {
        let verifier = pkce_verifier();
        assert_eq!(verifier.len(), 128);
        assert_eq!(
            pkce_challenge("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"),
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        );
    }
}
