//! Gemini chat models and embeddings on Google Cloud Vertex AI, like
//! `@langchain/google-vertexai`.
//!
//! Requests go to
//! `https://{location}-aiplatform.googleapis.com/v1/projects/{project}/locations/{location}/publishers/google/models/{model}`
//! (`https://aiplatform.googleapis.com/v1/...` for the `global` location),
//! with an OAuth access token from [`GoogleCredentials`]. The chat wire format
//! is Gemini's, shared with `langchain-google-genai`.
//!
//! [`ChatVertexAi::from_env`] and [`VertexAiEmbeddings::from_env`] use
//! Application Default Credentials (see
//! [`GoogleCredentials::application_default`]), the project from
//! `GOOGLE_CLOUD_PROJECT` (or the service account key's `project_id`), and
//! the location from `GOOGLE_CLOUD_LOCATION` (default `us-central1`).
//!
//! Data blocks of user messages go as LangChain's `ChatVertexAI` sends them:
//! URLs as `fileData` (MIME type guessed from the extension when missing; an
//! image `data:` URL as `inlineData`), base64 data as `inlineData`. A file id
//! fails the request with [`Error::InvalidInput`], as in LangChain, and tool
//! results are sent as text. LangChain downloads image `http(s)` URLs and
//! inlines their bytes; this library never fetches anything and sends them as
//! `fileData`.

mod auth;
mod chat;
mod embeddings;
mod llm_string;
mod profiles;

pub use auth::{CLOUD_PLATFORM_SCOPE, GoogleCredentials};
pub use chat::{ChatVertexAi, STORAGE_URL};
pub use embeddings::VertexAiEmbeddings;
pub use langchain_google_genai::{GeminiSettings, TaskType};
pub use langchain_http::HttpConfig;

use std::sync::Arc;

use langchain_core::{Error, Result};
use langchain_http::HttpClient;

/// Name of the provider, in errors and in the blocks of its replies.
pub const PROVIDER: &str = "google_vertexai";
/// Location used when none is given.
pub const DEFAULT_LOCATION: &str = "us-central1";

const PROJECT_VARIABLE: &str = "GOOGLE_CLOUD_PROJECT";
const LOCATION_VARIABLE: &str = "GOOGLE_CLOUD_LOCATION";
const MAX_NAME_CHARS: usize = 256;

/// The API root for `location`, such as
/// `https://us-central1-aiplatform.googleapis.com/v1`, or
/// `https://aiplatform.googleapis.com/v1` for `global`.
pub fn endpoint(location: &str) -> Result<String> {
    let location = location_name(location)?;
    Ok(if location == "global" {
        "https://aiplatform.googleapis.com/v1".to_owned()
    } else {
        format!("https://{location}-aiplatform.googleapis.com/v1")
    })
}

/// A client and the resource path of one publisher model.
struct Target {
    http: HttpClient,
    model: String,
    /// `/projects/{p}/locations/{l}/publishers/google/models/{m}`.
    resource: String,
    /// The credentials, for other Google APIs (GCS object metadata).
    source: Arc<GoogleCredentials>,
    arguments: llm_string::Arguments,
}

impl Target {
    fn new(
        model: String,
        project: &str,
        location: &str,
        credentials: &GoogleCredentials,
        config: HttpConfig,
    ) -> Result<Self> {
        let arguments =
            llm_string::Arguments::new(&model, project, location, &endpoint(location)?, &config);
        let model = model_name(&model)?;
        let project = project_name(project)?;
        let location = location_name(location)?;
        let source = Arc::new(credentials.clone());
        let http = HttpClient::new(PROVIDER, config)?.with_allow_nan(true).with_token_source(
            "authorization",
            "Bearer ",
            Arc::clone(&source) as _,
        );
        let resource =
            format!("/projects/{project}/locations/{location}/publishers/google/models/{model}");
        Ok(Self { http, model, resource, source, arguments })
    }

    /// Settings from the environment, with Application Default Credentials.
    fn from_env(model: String) -> Result<Self> {
        let credentials = GoogleCredentials::application_default()?;
        let project = env(PROJECT_VARIABLE)
            .or_else(|| credentials.project_id().map(str::to_owned))
            .ok_or_else(|| {
                Error::Config(format!(
                    "environment variable {PROJECT_VARIABLE} is not set, and the credentials \
                     name no project"
                ))
            })?;
        let location = env(LOCATION_VARIABLE).unwrap_or_else(|| DEFAULT_LOCATION.to_owned());
        let config = HttpConfig::new(endpoint(&location)?);
        Self::new(model, &project, &location, &credentials, config)
    }
}

/// The project of a model without one: `GOOGLE_CLOUD_PROJECT`, or else the
/// one the credentials name.
pub fn project_from_env(credentials: &GoogleCredentials) -> Result<String> {
    env(PROJECT_VARIABLE).or_else(|| credentials.project_id().map(str::to_owned)).ok_or_else(
        || {
            Error::Config(format!(
                "environment variable {PROJECT_VARIABLE} is not set, and the credentials name no project"
            ))
        },
    )
}

/// The location of a model without one: `GOOGLE_CLOUD_LOCATION`, or else
/// `us-central1`, LangChain's default.
pub fn location_from_env() -> String {
    env(LOCATION_VARIABLE).unwrap_or_else(|| DEFAULT_LOCATION.to_owned())
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().map(|v| v.trim().to_owned()).filter(|v| !v.is_empty())
}

fn invalid(what: &str, allowed: &str) -> Error {
    Error::Config(format!("the {what} may only contain {allowed}"))
}

/// The bare model name, which becomes part of the URL path.
fn model_name(model: &str) -> Result<String> {
    let model = model.trim();
    let bare = model
        .strip_prefix("publishers/google/models/")
        .or_else(|| model.strip_prefix("models/"))
        .unwrap_or(model);
    let valid = !bare.is_empty()
        && bare.len() <= MAX_NAME_CHARS
        && bare.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | '@'))
        && bare.chars().any(|c| c.is_ascii_alphanumeric())
        && !bare.contains("..");
    if !valid {
        return Err(invalid("model name", "ASCII letters, digits, `.`, `-`, `_` and `@`"));
    }
    Ok(bare.to_owned())
}

/// Project ids are lowercase letters, digits and `-`; older domain-scoped
/// ids look like `example.com:project`, and project numbers are digits.
fn project_name(project: &str) -> Result<&str> {
    let project = project.trim();
    let valid = !project.is_empty()
        && project.len() <= MAX_NAME_CHARS
        && project.starts_with(|c: char| c.is_ascii_alphanumeric())
        && project
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '-' | '.' | ':'))
        && !project.contains("..");
    if valid {
        Ok(project)
    } else {
        Err(invalid("project id", "lowercase ASCII letters, digits, `-`, `.` and `:`"))
    }
}

/// Locations such as `us-central1`, `europe-west4` or `global`. The name
/// becomes part of the host name, so nothing else is accepted.
fn location_name(location: &str) -> Result<&str> {
    let location = location.trim();
    let valid = !location.is_empty()
        && location.len() <= 63
        && location.starts_with(|c: char| c.is_ascii_lowercase())
        && location.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
        && !location.ends_with('-');
    if valid {
        Ok(location)
    } else {
        Err(invalid("location", "lowercase ASCII letters, digits and `-`"))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn names_cannot_change_the_url() {
        assert_eq!(model_name("publishers/google/models/gemini-x").unwrap(), "gemini-x");
        assert_eq!(model_name("textembedding-gecko@003").unwrap(), "textembedding-gecko@003");
        for bad in ["", "a/b", "../x", "m?x=1", "m:x", "m#", "m n", ".."] {
            assert!(model_name(bad).is_err(), "{bad}");
        }
        assert!(project_name("my-proj-1").is_ok());
        assert!(project_name("example.com:proj").is_ok());
        for bad in ["", "a/b", "A", "p?x", "-p", "p..q", "p#"] {
            assert!(project_name(bad).is_err(), "{bad}");
        }
        assert_eq!(
            endpoint("europe-west4").unwrap(),
            "https://europe-west4-aiplatform.googleapis.com/v1"
        );
        assert_eq!(endpoint("global").unwrap(), "https://aiplatform.googleapis.com/v1");
        for bad in ["", "evil.com/", "a.b", "us@x", "US", "x-", "1us"] {
            assert!(endpoint(bad).is_err(), "{bad}");
        }
    }
}
