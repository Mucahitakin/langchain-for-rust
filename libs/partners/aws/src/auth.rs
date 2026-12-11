//! How requests are authenticated, as `create_aws_client` chooses.

use std::fmt;
use std::sync::Arc;

use langchain_core::{Error, Result, SecretString};
use langchain_http::aws_sigv4::{AwsCredentials, SigV4Signer, region_from_env};
use langchain_http::{HttpClient, HttpConfig};

use crate::credentials::{ChainSigner, CredentialChain, EnvLookup, process_env};
use crate::{SIGNING_SERVICE, runtime_endpoint};

/// Environment variable of a Bedrock API key (`AWS_BEARER_TOKEN_BEDROCK`).
const API_KEY_ENV: &str = "AWS_BEARER_TOKEN_BEDROCK";

/// Credentials for Bedrock.
#[derive(Clone)]
pub enum BedrockAuth {
    /// An access key, signing requests with Signature Version 4.
    Credentials(AwsCredentials),
    /// A Bedrock API key, sent as `Authorization: Bearer <key>` (Python's
    /// `api_key`, botocore's `httpBearerAuth`). It wins over access keys.
    ApiKey(SecretString),
    /// botocore's default credential chain (`boto3.Session()`, or
    /// `boto3.Session(profile_name=credentials_profile_name)`): environment
    /// variables, assume-role and web identity profiles, SSO, the shared
    /// files, `credential_process`, ECS/EKS container roles and IMDS, with
    /// temporary credentials refreshed before they expire.
    Chain {
        /// `credentials_profile_name`; an explicit profile skips the
        /// environment variables, as in botocore.
        profile: Option<String>,
        /// Where variables are read.
        env: EnvLookup,
    },
}

impl fmt::Debug for BedrockAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Credentials(credentials) => {
                f.debug_tuple("Credentials").field(credentials).finish()
            }
            Self::ApiKey(_) => f.write_str("ApiKey([REDACTED])"),
            Self::Chain { profile, .. } => {
                f.debug_struct("Chain").field("profile", profile).finish_non_exhaustive()
            }
        }
    }
}

impl BedrockAuth {
    /// As `create_aws_client` without explicit keys: a Bedrock API key from
    /// `AWS_BEARER_TOKEN_BEDROCK` if set, else botocore's default credential
    /// chain ([`BedrockAuth::Chain`]), resolved at the first request.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var(API_KEY_ENV).ok().map(|v| v.trim().to_owned());
        match key.filter(|k| !k.is_empty()) {
            Some(key) => Ok(Self::ApiKey(SecretString::new(key))),
            None => Ok(Self::chain(None)),
        }
    }

    /// The default credential chain with `profile`
    /// (`credentials_profile_name`), reading the process environment.
    pub fn chain(profile: Option<String>) -> Self {
        Self::Chain { profile, env: process_env() }
    }
}

/// `region`, else `AWS_REGION` or `AWS_DEFAULT_REGION`, else the profile's `region`.
pub(crate) fn resolve_region(region: Option<&str>, auth: &BedrockAuth) -> Result<String> {
    if let Some(region) = region.map(str::trim).filter(|r| !r.is_empty()) {
        return Ok(region.to_owned());
    }
    if let Ok(region) = region_from_env() {
        return Ok(region);
    }
    // botocore's scoped config: the profile's `region` in `~/.aws/config`.
    let (env, profile) = match auth {
        BedrockAuth::Chain { profile, env } => (env.clone(), profile.clone()),
        _ => (process_env(), None),
    };
    CredentialChain::new(env, profile, "").profile_region().ok_or_else(|| {
        Error::Config(
            "no AWS region: set `region_name`, AWS_REGION or AWS_DEFAULT_REGION, or `region` \
             in the AWS config file"
                .into(),
        )
    })
}

/// A client for the Bedrock runtime of `region`, or of `config`'s base URL
/// when one is given (Python's `endpoint_url`).
pub(crate) fn client(
    name: &'static str,
    auth: &BedrockAuth,
    region: &str,
    config: Option<HttpConfig>,
) -> Result<HttpClient> {
    let config = config.unwrap_or_else(|| crate::botocore_http_config(runtime_endpoint(region)));
    let http = HttpClient::new(name, config)?.with_error_code_header("x-amzn-errortype");
    match auth {
        BedrockAuth::ApiKey(key) => http.with_secret("authorization", "Bearer ", key),
        BedrockAuth::Credentials(credentials) => {
            let signer = SigV4Signer::new(credentials.clone(), region, SIGNING_SERVICE)?;
            let mut http =
                http.with_signer(Arc::new(signer)).with_redacted(credentials.secret_access_key());
            if let Some(token) = credentials.session_token() {
                http = http.with_redacted(token);
            }
            Ok(http)
        }
        BedrockAuth::Chain { profile, env } => {
            let chain = CredentialChain::new(env.clone(), profile.clone(), region);
            Ok(http.with_signer(Arc::new(ChainSigner::new(chain, region, SIGNING_SERVICE))))
        }
    }
}
