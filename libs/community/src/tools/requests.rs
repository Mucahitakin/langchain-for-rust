//! Tools that send HTTP requests to any URL, LangChain's `RequestsGetTool`,
//! `RequestsPostTool`, `RequestsPatchTool`, `RequestsPutTool` and
//! `RequestsDeleteTool`, with the `RequestsToolkit` that bundles them and the
//! `GenericRequestsWrapper` they share.
//!
//! **Security:** these tools let the model make arbitrary requests on behalf
//! of the machine that runs them, including to internal services only that
//! machine can reach. As in Python, each tool must be created with
//! `allow_dangerous_requests` set, and you should route the requests
//! through a proxy and not accept input from untrusted sources without
//! sandboxing.
//!
//! As in Python, the body of the reply is returned whatever its HTTP status;
//! redirects are followed. A POST, PATCH or PUT whose input cannot be read,
//! or whose request fails, answers with a description of the error (Python's
//! `repr(e)`) instead of failing.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result};
use reqwest::Method;
use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::common::{definition, parse_args};

/// The error of a tool created without `allow_dangerous_requests`.
pub const DANGEROUS_REQUESTS_ERROR: &str = "You must set allow_dangerous_requests to True to use \
     this tool. Requests can be dangerous and can lead to security vulnerabilities. For example, \
     users can ask a server to make a request to an internal server. It's recommended to use \
     requests through a proxy server and avoid accepting inputs from untrusted sources without \
     proper sandboxing.Please see: https://python.langchain.com/docs/security for further \
     security information.";

const GET_DESCRIPTION: &str = "A portal to the internet. Use this when you need to get specific
    content from a website. Input should be a  url (i.e. https://www.google.com).
    The output will be the text response of the GET request.
    ";

const POST_DESCRIPTION: &str = "Use this when you want to POST to a website.
    Input should be a json string with two keys: \"url\" and \"data\".
    The value of \"url\" should be a string, and the value of \"data\" should be a dictionary of
    key-value pairs you want to POST to the url.
    Be careful to always use double quotes for strings in the json string
    The output will be the text response of the POST request.
    ";

const PATCH_DESCRIPTION: &str = "Use this when you want to PATCH to a website.
    Input should be a json string with two keys: \"url\" and \"data\".
    The value of \"url\" should be a string, and the value of \"data\" should be a dictionary of
    key-value pairs you want to PATCH to the url.
    Be careful to always use double quotes for strings in the json string
    The output will be the text response of the PATCH request.
    ";

const PUT_DESCRIPTION: &str = "Use this when you want to PUT to a website.
    Input should be a json string with two keys: \"url\" and \"data\".
    The value of \"url\" should be a string, and the value of \"data\" should be a dictionary of
    key-value pairs you want to PUT to the url.
    Be careful to always use double quotes for strings in the json string.
    The output will be the text response of the PUT request.
    ";

const DELETE_DESCRIPTION: &str = "A portal to the internet.
    Use this when you need to make a DELETE request to a URL.
    Input should be a specific url, and the output will be the text
    response of the DELETE request.
    ";

/// How a reply is returned, the wrapper's `response_content_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResponseContentType {
    /// The body as text, `"text"` (`TextRequestsWrapper`).
    #[default]
    Text,
    /// The body parsed as JSON and returned as JSON text, `"json"`
    /// (`JsonRequestsWrapper`).
    Json,
}

/// What the requests tools share, LangChain's `GenericRequestsWrapper`:
/// headers sent with every request, optional basic credentials, TLS
/// verification and the content type of the replies.
#[derive(Clone)]
pub struct GenericRequestsWrapper {
    client: reqwest::Client,
    headers: HeaderMap,
    auth: Option<(String, Option<String>)>,
    response_content_type: ResponseContentType,
}

impl fmt::Debug for GenericRequestsWrapper {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GenericRequestsWrapper")
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .field("auth", &self.auth.is_some())
            .field("response_content_type", &self.response_content_type)
            .finish_non_exhaustive()
    }
}

impl GenericRequestsWrapper {
    /// A wrapper that returns text, `TextRequestsWrapper()`.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] when the HTTP client cannot be built.
    pub fn new() -> Result<Self> {
        Self::with_verify(true)
    }

    /// A wrapper that verifies TLS certificates only when `verify` is set,
    /// Python's `verify`.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] when the HTTP client cannot be built.
    pub fn with_verify(verify: bool) -> Result<Self> {
        let client = reqwest::Client::builder()
            .tls_danger_accept_invalid_certs(!verify)
            .build()
            .map_err(|e| Error::Config(format!("the HTTP client could not be created: {e}")))?;
        Ok(Self::with_client(client))
    }

    /// A wrapper around your own client, Python's `aiosession`.
    pub fn with_client(client: reqwest::Client) -> Self {
        Self {
            client,
            headers: HeaderMap::new(),
            auth: None,
            response_content_type: ResponseContentType::Text,
        }
    }

    /// Sends these headers with every request, Python's `headers`.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] for a header name or value HTTP does not allow.
    pub fn with_headers(mut self, headers: &BTreeMap<String, String>) -> Result<Self> {
        for (name, value) in headers {
            let name = HeaderName::from_bytes(name.as_bytes())
                .map_err(|_| Error::Config(format!("`{name}` is not a valid header name")))?;
            let value = HeaderValue::from_str(value)
                .map_err(|_| Error::Config(format!("the value of `{name}` is not valid")))?;
            self.headers.insert(name, value);
        }
        Ok(self)
    }

    /// Sends basic credentials with every request, Python's
    /// `auth=(user, password)`.
    #[must_use]
    pub fn with_basic_auth(mut self, user: impl Into<String>, password: Option<String>) -> Self {
        self.auth = Some((user.into(), password));
        self
    }

    /// Returns replies as text or as JSON, Python's `response_content_type`.
    #[must_use]
    pub fn with_response_content_type(mut self, content_type: ResponseContentType) -> Self {
        self.response_content_type = content_type;
        self
    }

    /// Sends a request and returns the reply as the wrapper's content type,
    /// whatever its status.
    async fn request(&self, method: Method, url: &str, data: Option<&Value>) -> Result<String> {
        let mut request = self.client.request(method, url).headers(self.headers.clone());
        if let Some((user, password)) = &self.auth {
            request = request.basic_auth(user, password.as_ref());
        }
        if let Some(data) = data {
            let body = serde_json::to_vec(data)
                .map_err(|e| Error::InvalidInput(format!("the data cannot be encoded: {e}")))?;
            request = request.header(CONTENT_TYPE, "application/json").body(body);
        }
        let response = request.send().await.map_err(|e| Error::Tool(e.to_string()))?;
        let text = response.text().await.map_err(|e| Error::Tool(e.to_string()))?;
        match self.response_content_type {
            ResponseContentType::Text => Ok(text),
            ResponseContentType::Json => {
                let value: Value = serde_json::from_str(&text).map_err(|e| {
                    Error::Tool(format!("JSONDecodeError('{}')", python_quote(&e.to_string())))
                })?;
                Ok(value.to_string())
            }
        }
    }
}

/// Python's `_clean_url`: quotes stripped from both ends.
fn clean_url(url: &str) -> &str {
    url.trim_matches(|c| c == '"' || c == '\'')
}

fn python_quote(text: &str) -> String {
    text.replace('\\', "\\\\").replace('\'', "\\'")
}

/// Arguments of the GET and DELETE tools.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct UrlInput {
    /// The URL.
    pub url: String,
}

/// Arguments of the POST, PATCH and PUT tools.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct TextInput {
    /// A JSON string with the keys `url` and `data`.
    pub text: String,
}

/// One of the requests tools.
#[derive(Clone)]
struct RequestsTool {
    definition: ToolDefinition,
    method: Method,
    wrapper: GenericRequestsWrapper,
}

impl fmt::Debug for RequestsTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RequestsTool")
            .field("name", &self.definition.name)
            .field("requests_wrapper", &self.wrapper)
            .finish()
    }
}

impl RequestsTool {
    fn new(
        method: Method,
        wrapper: GenericRequestsWrapper,
        allow_dangerous_requests: bool,
    ) -> Result<Self> {
        if !allow_dangerous_requests {
            return Err(Error::Config(DANGEROUS_REQUESTS_ERROR.into()));
        }
        let definition = match method {
            Method::GET => definition::<UrlInput>("requests_get", GET_DESCRIPTION),
            Method::POST => definition::<TextInput>("requests_post", POST_DESCRIPTION),
            Method::PATCH => definition::<TextInput>("requests_patch", PATCH_DESCRIPTION),
            Method::PUT => definition::<TextInput>("requests_put", PUT_DESCRIPTION),
            _ => definition::<UrlInput>("requests_delete", DELETE_DESCRIPTION),
        };
        Ok(Self { definition, method, wrapper })
    }

    /// A POST, PATCH or PUT: the errors become the answer, as `repr(e)`.
    async fn send_data(&self, text: &str) -> String {
        let data: Value = match serde_json::from_str(text) {
            Ok(data) => data,
            Err(e) => return format!("JSONDecodeError('{}')", python_quote(&e.to_string())),
        };
        let Value::Object(fields) = &data else {
            return format!(
                "TypeError('{} indices must be integers or slices, not str')",
                python_type(&data)
            );
        };
        let Some(url) = fields.get("url") else { return "KeyError('url')".into() };
        let Some(url) = url.as_str() else {
            return format!(
                "AttributeError(\"'{}' object has no attribute 'strip'\")",
                python_type(url)
            );
        };
        let Some(body) = fields.get("data") else { return "KeyError('data')".into() };
        match self.wrapper.request(self.method.clone(), clean_url(url), Some(body)).await {
            Ok(reply) => reply,
            Err(Error::Tool(message)) => message,
            Err(other) => other.to_string(),
        }
    }
}

fn python_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

#[async_trait]
impl Tool for RequestsTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        match self.method {
            Method::POST | Method::PATCH | Method::PUT => {
                let TextInput { text } = parse_args(args)?;
                Ok(self.send_data(&text).await)
            }
            _ => {
                let UrlInput { url } = parse_args(args)?;
                self.wrapper.request(self.method.clone(), clean_url(&url), None).await
            }
        }
    }
}

macro_rules! requests_tool {
    ($name:ident, $method:expr, $python:literal) => {
        #[doc = concat!("LangChain's `", $python, "`.")]
        #[derive(Debug, Clone)]
        pub struct $name(RequestsTool);

        impl $name {
            /// The tool; it refuses to exist unless `allow_dangerous_requests`
            /// is set.
            ///
            /// # Errors
            ///
            /// [`Error::Config`] with [`DANGEROUS_REQUESTS_ERROR`] without
            /// `allow_dangerous_requests`.
            pub fn new(
                requests_wrapper: GenericRequestsWrapper,
                allow_dangerous_requests: bool,
            ) -> Result<Self> {
                RequestsTool::new($method, requests_wrapper, allow_dangerous_requests).map(Self)
            }
        }

        #[async_trait]
        impl Tool for $name {
            fn definition(&self) -> &ToolDefinition {
                &self.0.definition
            }

            async fn call(&self, args: Value) -> Result<String> {
                self.0.call(args).await
            }
        }
    };
}

requests_tool!(RequestsGetTool, Method::GET, "RequestsGetTool");
requests_tool!(RequestsPostTool, Method::POST, "RequestsPostTool");
requests_tool!(RequestsPatchTool, Method::PATCH, "RequestsPatchTool");
requests_tool!(RequestsPutTool, Method::PUT, "RequestsPutTool");
requests_tool!(RequestsDeleteTool, Method::DELETE, "RequestsDeleteTool");

/// The five requests tools over one wrapper, LangChain's `RequestsToolkit`.
#[derive(Debug, Clone)]
pub struct RequestsToolkit {
    requests_wrapper: GenericRequestsWrapper,
    allow_dangerous_requests: bool,
}

impl RequestsToolkit {
    /// The toolkit. Its tools refuse to exist unless
    /// `allow_dangerous_requests` is set.
    pub fn new(requests_wrapper: GenericRequestsWrapper, allow_dangerous_requests: bool) -> Self {
        Self { requests_wrapper, allow_dangerous_requests }
    }

    /// The GET, POST, PATCH, PUT and DELETE tools, in that order,
    /// `get_tools()`.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] with [`DANGEROUS_REQUESTS_ERROR`] without
    /// `allow_dangerous_requests`.
    pub fn get_tools(&self) -> Result<Vec<Arc<dyn Tool>>> {
        let wrapper = || self.requests_wrapper.clone();
        let allow = self.allow_dangerous_requests;
        Ok(vec![
            Arc::new(RequestsGetTool::new(wrapper(), allow)?),
            Arc::new(RequestsPostTool::new(wrapper(), allow)?),
            Arc::new(RequestsPatchTool::new(wrapper(), allow)?),
            Arc::new(RequestsPutTool::new(wrapper(), allow)?),
            Arc::new(RequestsDeleteTool::new(wrapper(), allow)?),
        ])
    }
}
