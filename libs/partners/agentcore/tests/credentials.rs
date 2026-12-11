//! The credential chain, with temporary files and local servers.

#![allow(clippy::unwrap_used)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use langchain_agentcore_codeinterpreter::{ChainSigner, CredentialChain, EnvLookup};
use serde_json::{Value, json};
use wiremock::matchers::{body_string_contains, header, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// A fresh home directory with `.aws/config` and `.aws/credentials`.
fn home(config: &str, credentials: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("agentcore-creds-{}-{n}", std::process::id()));
    let aws = dir.join(".aws");
    std::fs::create_dir_all(aws.join("sso").join("cache")).unwrap();
    std::fs::write(aws.join("config"), config).unwrap();
    std::fs::write(aws.join("credentials"), credentials).unwrap();
    dir
}

fn env(home: &Path, pairs: &[(&str, &str)]) -> EnvLookup {
    let mut map: HashMap<String, String> =
        pairs.iter().map(|(k, v)| ((*k).into(), (*v).into())).collect();
    map.insert("HOME".into(), home.display().to_string());
    map.entry("AWS_EC2_METADATA_DISABLED".into()).or_insert_with(|| "true".into());
    Arc::new(move |name: &str| map.get(name).cloned())
}

async fn resolve(
    env: EnvLookup,
    profile: Option<&str>,
) -> (String, Option<String>, Option<SystemTime>, &'static str) {
    let chain = CredentialChain::new(env, profile.map(str::to_owned), "us-east-1");
    let found = chain.resolve().await.unwrap().unwrap();
    (
        found.credentials.access_key_id().to_owned(),
        found.credentials.session_token().map(|t| t.expose().to_owned()),
        found.expiry,
        found.method,
    )
}

fn sts_reply(action: &str, key: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_string(format!(
        "<{action}Response xmlns=\"https://sts.amazonaws.com/doc/2011-06-15/\"><{action}Result>\
         <Credentials><AccessKeyId>{key}</AccessKeyId><SecretAccessKey>secret</SecretAccessKey>\
         <SessionToken>token-{key}</SessionToken><Expiration>2099-01-01T00:00:00Z</Expiration>\
         </Credentials></{action}Result></{action}Response>"
    ))
}

fn y2099() -> SystemTime {
    UNIX_EPOCH + Duration::from_secs(4_070_908_800)
}

#[tokio::test]
async fn environment_then_files_in_botocore_order() {
    let dir = home(
        "[default]\naws_access_key_id = CONFIG\naws_secret_access_key = s\n\
         [profile other]\naws_access_key_id = OTHERCONFIG\naws_secret_access_key = s\n",
        "[default]\naws_access_key_id = SHARED\naws_secret_access_key = s\naws_session_token = t\n",
    );
    let with_env = env(&dir, &[("AWS_ACCESS_KEY_ID", "ENV"), ("AWS_SECRET_ACCESS_KEY", "s")]);
    assert_eq!(resolve(with_env.clone(), None).await.0, "ENV");
    // An explicit profile skips the environment variables.
    let found = resolve(with_env, Some("default")).await;
    assert_eq!(
        (found.0.as_str(), found.1.as_deref(), found.3),
        ("SHARED", Some("t"), "shared-credentials-file")
    );
    let found = resolve(env(&dir, &[("AWS_PROFILE", "other")]), None).await;
    assert_eq!((found.0.as_str(), found.3), ("OTHERCONFIG", "config-file"));

    let partial = env(&dir, &[("AWS_ACCESS_KEY_ID", "ENV")]);
    let error = CredentialChain::new(partial, None, "us-east-1").resolve().await.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Partial credentials found in env, missing: AWS_SECRET_ACCESS_KEY")
    );
    let error = CredentialChain::new(env(&dir, &[]), Some("nope".into()), "us-east-1")
        .resolve()
        .await
        .unwrap_err();
    assert!(error.to_string().contains("The config profile (nope) could not be found"));
    let empty = home("", "");
    assert!(
        CredentialChain::new(env(&empty, &[]), None, "us-east-1")
            .resolve()
            .await
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn assumes_roles_through_source_profiles() {
    let sts = MockServer::start().await;
    Mock::given(method("POST"))
        .and(body_string_contains("Action=AssumeRole&"))
        .and(body_string_contains("RoleArn=arn%3Aaws%3Aiam%3A%3A1%3Arole%2Fbase"))
        .and(body_string_contains("RoleSessionName=botocore-session-"))
        .and(header("content-type", "application/x-www-form-urlencoded; charset=utf-8"))
        .respond_with(sts_reply("AssumeRole", "BASE"))
        .expect(1)
        .mount(&sts)
        .await;
    Mock::given(method("POST"))
        .and(body_string_contains("RoleArn=arn%3Aaws%3Aiam%3A%3A1%3Arole%2Ftop"))
        .and(body_string_contains("RoleSessionName=mine"))
        .and(body_string_contains("ExternalId=ext"))
        .respond_with(sts_reply("AssumeRole", "TOP"))
        .expect(1)
        .mount(&sts)
        .await;
    let dir = home(
        "[profile top]\nrole_arn = arn:aws:iam::1:role/top\nsource_profile = base\n\
         role_session_name = mine\nexternal_id = ext\n\
         [profile base]\nrole_arn = arn:aws:iam::1:role/base\nsource_profile = keys\n",
        "[keys]\naws_access_key_id = KEYS\naws_secret_access_key = s\n",
    );
    let found = resolve(
        env(&dir, &[("AWS_PROFILE", "top"), ("AWS_ENDPOINT_URL_STS", sts.uri().as_str())]),
        None,
    )
    .await;
    assert_eq!(
        (found.0.as_str(), found.1.as_deref(), found.3),
        ("TOP", Some("token-TOP"), "assume-role")
    );
    assert_eq!(found.2, Some(y2099()));
    let requests = sts.received_requests().await.unwrap();
    let auth =
        |i: usize| requests[i].headers.get("authorization").unwrap().to_str().unwrap().to_owned();
    // The base role is assumed with the static keys, the top one with the
    // base role's credentials, both signed for STS.
    assert!(
        auth(0).contains("Credential=KEYS/") && auth(0).contains("/us-east-1/sts/aws4_request")
    );
    assert!(auth(1).contains("Credential=BASE/"));

    let looping = home(
        "[profile a]\nrole_arn = arn:aws:iam::1:role/a\nsource_profile = b\n\
         [profile b]\nrole_arn = arn:aws:iam::1:role/b\nsource_profile = a\n",
        "",
    );
    let error = CredentialChain::new(
        env(&looping, &[("AWS_ENDPOINT_URL_STS", sts.uri().as_str())]),
        Some("a".into()),
        "us-east-1",
    )
    .resolve()
    .await
    .unwrap_err();
    assert!(error.to_string().contains("Infinite loop in profile configuration"), "{error}");
}

#[tokio::test]
async fn exchanges_web_identity_tokens() {
    let sts = MockServer::start().await;
    Mock::given(method("POST"))
        .and(body_string_contains("Action=AssumeRoleWithWebIdentity"))
        .and(body_string_contains("WebIdentityToken=jwt-value"))
        .and(body_string_contains("RoleSessionName=pod"))
        .respond_with(sts_reply("AssumeRoleWithWebIdentity", "WEB"))
        .expect(1)
        .mount(&sts)
        .await;
    let dir = home("", "");
    let token = dir.join("token");
    std::fs::write(&token, "jwt-value\n").unwrap();
    let token = token.display().to_string();
    let found = resolve(
        env(
            &dir,
            &[
                ("AWS_WEB_IDENTITY_TOKEN_FILE", token.as_str()),
                ("AWS_ROLE_ARN", "arn:aws:iam::1:role/web"),
                ("AWS_ROLE_SESSION_NAME", "pod"),
                ("AWS_ENDPOINT_URL_STS", sts.uri().as_str()),
            ],
        ),
        None,
    )
    .await;
    assert_eq!((found.0.as_str(), found.3), ("WEB", "assume-role-with-web-identity"));
    // The call is not signed.
    let requests = sts.received_requests().await.unwrap();
    assert!(requests[0].headers.get("authorization").is_none());
}

fn sha1_hex(text: &str) -> String {
    use sha1::Digest;
    sha1::Sha1::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

async fn role_credentials(sso: &MockServer, token: &str) {
    Mock::given(method("GET"))
        .and(path("/federation/credentials"))
        .and(query_param("role_name", "Dev"))
        .and(query_param("account_id", "123"))
        .and(header("x-amz-sso_bearer_token", token))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"roleCredentials": {
            "accessKeyId": "SSO", "secretAccessKey": "s", "sessionToken": "t",
            "expiration": 4_070_908_800_000u64
        }})))
        .expect(1)
        .mount(sso)
        .await;
}

#[tokio::test]
async fn reads_sso_tokens_and_refreshes_sso_sessions() {
    let sso = MockServer::start().await;
    role_credentials(&sso, "cached").await;
    let dir = home(
        "[profile legacy]\nsso_start_url = https://start\nsso_region = us-east-1\n\
         sso_account_id = 123\nsso_role_name = Dev\n",
        "",
    );
    let cache = dir.join(".aws").join("sso").join("cache");
    std::fs::write(
        cache.join(format!("{}.json", sha1_hex("https://start"))),
        json!({"accessToken": "cached", "expiresAt": "2099-01-01T00:00:00UTC"}).to_string(),
    )
    .unwrap();
    let found = resolve(
        env(&dir, &[("AWS_PROFILE", "legacy"), ("AWS_ENDPOINT_URL_SSO", sso.uri().as_str())]),
        None,
    )
    .await;
    assert_eq!((found.0.as_str(), found.2, found.3), ("SSO", Some(y2099()), "sso"));

    // An expired token of an sso-session is refreshed and written back.
    let sso = MockServer::start().await;
    role_credentials(&sso, "fresh").await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .and(wiremock::matchers::body_json(json!({
            "grantType": "refresh_token", "clientId": "cid", "clientSecret": "cs", "refreshToken": "r1"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "accessToken": "fresh", "expiresIn": 3600, "refreshToken": "r2", "tokenType": "Bearer"
        })))
        .expect(1)
        .mount(&sso)
        .await;
    let dir = home(
        "[profile dev]\nsso_session = corp\nsso_account_id = 123\nsso_role_name = Dev\n\
         [sso-session corp]\nsso_start_url = https://corp\nsso_region = eu-west-1\n",
        "",
    );
    let file =
        dir.join(".aws").join("sso").join("cache").join(format!("{}.json", sha1_hex("corp")));
    std::fs::write(
        &file,
        json!({
            "accessToken": "old", "expiresAt": "2020-01-01T00:00:00Z", "clientId": "cid",
            "clientSecret": "cs", "refreshToken": "r1", "registrationExpiresAt": "2099-01-01T00:00:00Z"
        })
        .to_string(),
    )
    .unwrap();
    let uri = sso.uri();
    let pairs = [
        ("AWS_PROFILE", "dev"),
        ("AWS_ENDPOINT_URL_SSO", uri.as_str()),
        ("AWS_ENDPOINT_URL_SSO_OIDC", uri.as_str()),
    ];
    assert_eq!(resolve(env(&dir, &pairs), None).await.0, "SSO");
    let cached: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    assert_eq!(
        (cached["accessToken"].as_str(), cached["refreshToken"].as_str()),
        (Some("fresh"), Some("r2"))
    );

    // Without a usable token the error tells to log in again.
    std::fs::remove_file(&file).unwrap();
    let error =
        CredentialChain::new(env(&dir, &pairs), None, "us-east-1").resolve().await.unwrap_err();
    assert!(error.to_string().contains("To refresh this SSO session run aws sso login"));
}

#[tokio::test]
async fn runs_credential_processes() {
    let dir = home("", "");
    let output = r#"{"Version": 1, "AccessKeyId": "PROC", "SecretAccessKey": "s", "SessionToken": "t", "Expiration": "2099-01-01T00:00:00Z"}"#;
    let script = if cfg!(windows) {
        let script = dir.join("creds.cmd");
        std::fs::write(&script, format!("@echo off\r\necho {output}\r\n")).unwrap();
        script
    } else {
        let script = dir.join("creds.sh");
        std::fs::write(&script, format!("#!/bin/sh\necho '{output}'\n")).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        script
    };
    let config = format!("[profile proc]\ncredential_process = \"{}\"\n", script.display());
    std::fs::write(dir.join(".aws").join("config"), config).unwrap();
    let found = resolve(env(&dir, &[("AWS_PROFILE", "proc")]), None).await;
    assert_eq!((found.0.as_str(), found.2, found.3), ("PROC", Some(y2099()), "custom-process"));
}

fn container_reply(key: &str, expiry: SystemTime) -> ResponseTemplate {
    let expiration = chrono::DateTime::<chrono::Utc>::from(expiry)
        .to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    ResponseTemplate::new(200).set_body_json(json!({
        "AccessKeyId": key, "SecretAccessKey": "s", "Token": "t", "Expiration": expiration
    }))
}

#[tokio::test]
async fn reads_container_credentials_and_refreshes_them() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/creds"))
        .and(header("authorization", "pod-token"))
        .respond_with(container_reply("CONTAINER", SystemTime::now() + Duration::from_secs(300)))
        .mount(&server)
        .await;
    let dir = home("", "");
    let token = dir.join("auth");
    std::fs::write(&token, "pod-token\n").unwrap();
    let uri = format!("{}/creds", server.uri());
    let token = token.display().to_string();
    let lookup = env(
        &dir,
        &[
            ("AWS_CONTAINER_CREDENTIALS_FULL_URI", uri.as_str()),
            ("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", token.as_str()),
        ],
    );
    assert_eq!(resolve(lookup.clone(), None).await.3, "container-role");
    // Credentials that expire within 10 minutes are fetched again.
    let signer = ChainSigner::new(
        CredentialChain::new(lookup, None, "us-east-1"),
        "us-east-1",
        "bedrock-agentcore",
    );
    signer.credentials().await.unwrap();
    signer.credentials().await.unwrap();
    assert_eq!(server.received_requests().await.unwrap().len(), 3);

    let error = CredentialChain::new(
        env(&dir, &[("AWS_CONTAINER_CREDENTIALS_FULL_URI", "http://example.com/x")]),
        None,
        "us-east-1",
    )
    .resolve()
    .await
    .unwrap_err();
    assert!(error.to_string().contains("Unsupported host 'http://example.com/x'"));
}

#[tokio::test]
async fn reads_instance_metadata_with_imdsv2_and_falls_back_to_v1() {
    let server = MockServer::start().await;
    Mock::given(method("PUT"))
        .and(path("/latest/api/token"))
        .and(header("x-aws-ec2-metadata-token-ttl-seconds", "21600"))
        .respond_with(ResponseTemplate::new(200).set_body_string("imds-token"))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/latest/meta-data/iam/security-credentials/"))
        .and(header("x-aws-ec2-metadata-token", "imds-token"))
        .respond_with(ResponseTemplate::new(200).set_body_string("my-role\n"))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/latest/meta-data/iam/security-credentials/my-role"))
        .and(header("x-aws-ec2-metadata-token", "imds-token"))
        .respond_with(container_reply("INSTANCE", y2099()))
        .mount(&server)
        .await;
    let dir = home("", "");
    let lookup = env(
        &dir,
        &[
            ("AWS_EC2_METADATA_DISABLED", "false"),
            ("AWS_EC2_METADATA_SERVICE_ENDPOINT", server.uri().as_str()),
        ],
    );
    let found = resolve(lookup, None).await;
    assert_eq!((found.0.as_str(), found.3), ("INSTANCE", "iam-role"));

    let v1 = MockServer::start().await;
    Mock::given(method("PUT")).respond_with(ResponseTemplate::new(404)).mount(&v1).await;
    Mock::given(method("GET"))
        .and(path("/latest/meta-data/iam/security-credentials/"))
        .respond_with(ResponseTemplate::new(200).set_body_string("r"))
        .mount(&v1)
        .await;
    Mock::given(method("GET"))
        .and(path("/latest/meta-data/iam/security-credentials/r"))
        .respond_with(container_reply("V1", y2099()))
        .mount(&v1)
        .await;
    let lookup = env(
        &dir,
        &[
            ("AWS_EC2_METADATA_DISABLED", "false"),
            ("AWS_EC2_METADATA_SERVICE_ENDPOINT", v1.uri().as_str()),
        ],
    );
    assert_eq!(resolve(lookup, None).await.0, "V1");
    let requests = v1.received_requests().await.unwrap();
    assert!(requests[1].headers.get("x-aws-ec2-metadata-token").is_none());
}
