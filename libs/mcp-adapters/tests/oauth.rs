//! Tests of the OAuth flow of `OAuthClientProvider` against the MCP SDK's
//! `mcp.client.auth.oauth2` behaviour, with mock authorization servers.

#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use langchain_mcp_adapters::oauth::{
    AuthorizationCode, InMemoryTokenStorage, OAuthClientInformation, OAuthClientMetadata,
    OAuthClientProvider, OAuthInteraction, TokenStorage,
};
use langchain_mcp_adapters::{AuthChallenge, McpAuth};
use serde_json::json;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

/// Answers the authorization request at once, echoing `state` and an
/// optional `iss`.
struct Browser {
    seen: Mutex<Option<String>>,
    iss: Option<String>,
}

impl Browser {
    fn new(iss: Option<&str>) -> Arc<Self> {
        Arc::new(Self { seen: Mutex::new(None), iss: iss.map(str::to_owned) })
    }
}

#[async_trait]
impl OAuthInteraction for Browser {
    async fn redirect(&self, authorization_url: &str) -> langchain_core::Result<()> {
        *self.seen.lock().unwrap() = Some(authorization_url.to_owned());
        Ok(())
    }

    async fn callback(&self) -> langchain_core::Result<AuthorizationCode> {
        let url = self.seen.lock().unwrap().clone().unwrap();
        let state = url::Url::parse(&url)
            .unwrap()
            .query_pairs()
            .find(|(k, _)| k == "state")
            .map(|(_, v)| v.into_owned());
        Ok(AuthorizationCode { code: "code-1".into(), state, iss: self.iss.clone() })
    }
}

fn challenge(base: &str) -> AuthChallenge {
    AuthChallenge {
        server_url: format!("{base}/mcp"),
        status: 401,
        www_authenticate: "Bearer".into(),
    }
}

async fn mount_token(server: &MockServer) {
    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": "at-1", "token_type": "Bearer",
        })))
        .mount(server)
        .await;
}

fn provider(
    base: &str,
    storage: Arc<InMemoryTokenStorage>,
    browser: Arc<Browser>,
) -> OAuthClientProvider {
    OAuthClientProvider::new(
        format!("{base}/mcp"),
        OAuthClientMetadata::new("http://localhost:3000/callback"),
        storage,
        browser,
    )
    .unwrap()
}

async fn error_of(provider: &OAuthClientProvider, base: &str) -> String {
    provider.on_unauthorized(&challenge(base)).await.unwrap_err().to_string()
}

/// On the legacy path (no protected resource metadata) the SDK validates
/// the metadata issuer against the server's origin.
#[tokio::test]
async fn legacy_metadata_must_name_the_server_origin() {
    let server = MockServer::start().await;
    let base = server.uri();
    Mock::given(method("GET"))
        .and(path("/.well-known/oauth-authorization-server"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "issuer": "https://other.example",
            "authorization_endpoint": format!("{base}/authorize"),
            "token_endpoint": format!("{base}/token"),
        })))
        .mount(&server)
        .await;
    let provider = provider(&base, Arc::new(InMemoryTokenStorage::new()), Browser::new(None));
    let error = error_of(&provider, &base).await;
    assert!(
        error.contains(&format!(
            "Authorization server metadata issuer mismatch: https://other.example != {base}"
        )),
        "{error}"
    );
}

/// The legacy path accepts the origin rendered with a trailing slash.
#[tokio::test]
async fn legacy_metadata_accepts_a_root_issuer_with_a_slash() {
    let server = MockServer::start().await;
    let base = server.uri();
    Mock::given(method("GET"))
        .and(path("/.well-known/oauth-authorization-server"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "issuer": format!("{base}/"),
            "authorization_endpoint": format!("{base}/authorize"),
            "token_endpoint": format!("{base}/token"),
            "registration_endpoint": format!("{base}/register"),
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/register"))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({
            "client_id": "c", "redirect_uris": ["http://localhost:3000/callback"],
            "token_endpoint_auth_method": "none",
        })))
        .mount(&server)
        .await;
    mount_token(&server).await;
    let storage = Arc::new(InMemoryTokenStorage::new());
    let provider = provider(&base, storage.clone(), Browser::new(None));
    assert!(provider.on_unauthorized(&challenge(&base)).await.unwrap());
    // The binding is the origin, the SDK's `_expected_issuer()`.
    let info = storage.get_client_info().await.unwrap().unwrap();
    assert_eq!(info.issuer.as_deref(), Some(base.as_str()));
}

/// A redirect (3xx) from a metadata candidate moves on to the next one, as
/// the SDK's `handle_auth_metadata_response` does.
#[tokio::test]
async fn a_redirected_metadata_candidate_tries_the_next() {
    let server = MockServer::start().await;
    let base = server.uri();
    Mock::given(method("GET"))
        .and(path("/.well-known/oauth-protected-resource/mcp"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "resource": format!("{base}/mcp"),
            "authorization_servers": [base.clone()],
        })))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/.well-known/oauth-authorization-server"))
        .respond_with(ResponseTemplate::new(302).insert_header("Location", "/elsewhere"))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/.well-known/openid-configuration"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "issuer": base.clone(),
            "authorization_endpoint": format!("{base}/oidc/authorize"),
            "token_endpoint": format!("{base}/token"),
            "registration_endpoint": format!("{base}/register"),
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/register"))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({
            "client_id": "c", "redirect_uris": ["http://localhost:3000/callback"],
        })))
        .mount(&server)
        .await;
    mount_token(&server).await;
    let browser = Browser::new(None);
    let provider = provider(&base, Arc::new(InMemoryTokenStorage::new()), browser.clone());
    assert!(provider.on_unauthorized(&challenge(&base)).await.unwrap());
    let url = browser.seen.lock().unwrap().clone().unwrap();
    assert!(url.starts_with(&format!("{base}/oidc/authorize?")), "{url}");
}

/// A registration assigning `private_key_jwt` cannot be used by this flow,
/// the SDK's `check_registration_usable`.
#[tokio::test]
async fn a_registration_with_an_unusable_auth_method_is_refused() {
    let server = MockServer::start().await;
    let base = server.uri();
    Mock::given(method("GET"))
        .and(path("/.well-known/oauth-authorization-server"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "issuer": base.clone(),
            "authorization_endpoint": format!("{base}/authorize"),
            "token_endpoint": format!("{base}/token"),
            "registration_endpoint": format!("{base}/register"),
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/register"))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({
            "client_id": "c", "redirect_uris": ["http://localhost:3000/callback"],
            "token_endpoint_auth_method": "private_key_jwt",
        })))
        .mount(&server)
        .await;
    let provider = provider(&base, Arc::new(InMemoryTokenStorage::new()), Browser::new(None));
    let error = error_of(&provider, &base).await;
    assert!(
        error.contains(
            "Authorization server registered the client with unsupported \
             token_endpoint_auth_method 'private_key_jwt'"
        ),
        "{error}"
    );
}

/// The redirect URI comes from the provider's own client metadata, not
/// from a stored registration, and a mismatched `iss` is reported as the SDK
/// reports it.
#[tokio::test]
async fn authorization_uses_the_configured_redirect_uri_and_checks_iss() {
    let server = MockServer::start().await;
    let base = server.uri();
    Mock::given(method("GET"))
        .and(path("/.well-known/oauth-authorization-server"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "issuer": base.clone(),
            "authorization_endpoint": format!("{base}/authorize"),
            "token_endpoint": format!("{base}/token"),
        })))
        .mount(&server)
        .await;
    mount_token(&server).await;
    let storage = Arc::new(InMemoryTokenStorage::new());
    let stored: OAuthClientInformation = serde_json::from_value(json!({
        "client_id": "pre", "redirect_uris": ["http://localhost:9999/stored"],
    }))
    .unwrap();
    storage.set_client_info(Some(stored)).await.unwrap();

    let browser = Browser::new(None);
    let first = provider(&base, storage.clone(), browser.clone());
    assert!(first.on_unauthorized(&challenge(&base)).await.unwrap());
    let url = browser.seen.lock().unwrap().clone().unwrap();
    let redirect = url::Url::parse(&url)
        .unwrap()
        .query_pairs()
        .find(|(k, _)| k == "redirect_uri")
        .map(|(_, v)| v.into_owned());
    assert_eq!(redirect.as_deref(), Some("http://localhost:3000/callback"));

    let browser = Browser::new(Some("https://evil.example"));
    let second = provider(&base, storage, browser);
    let error = error_of(&second, &base).await;
    assert!(
        error.contains(&format!(
            "Authorization response iss mismatch: https://evil.example != {base}"
        )),
        "{error}"
    );
}
