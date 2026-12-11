//! The gateway client, like `openshell.SandboxClient` of the Python SDK.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use langchain_core::{Error, Result};
use serde_json::Value;
use tokio_stream::StreamExt;
use tonic::client::Grpc;
use tonic::codegen::http::uri::PathAndQuery;
use tonic::metadata::MetadataValue;
use tonic::transport::{Certificate, Channel, ClientTlsConfig, Endpoint, Identity};
use tonic::{Code, Request, Status};
use tonic_prost::ProstCodec;

use crate::auth::{ClientCredentialsAuth, OidcFileBearer, OidcRefresher, TokenProvider};
use crate::proto::{
    self, CreateSandboxRequest, DeleteSandboxRequest, DeleteSandboxResponse, ExecPayload,
    ExecSandboxEvent, ExecSandboxRequest, GetSandboxRequest, SandboxPhase, SandboxResponse,
    SandboxSpec, WorkspaceSelector,
};

pub(crate) const PROVIDER: &str = "openshell";

/// An error of the SDK itself, `SandboxError` in Python.
pub(crate) fn sandbox_error(message: impl Into<String>) -> Error {
    Error::Provider {
        provider: PROVIDER.into(),
        status: None,
        message: message.into(),
        retryable: false,
        retry_after: None,
    }
}

/// The name of a status code in Python's `grpc.StatusCode`.
fn python_code(code: Code) -> &'static str {
    match code {
        Code::Ok => "OK",
        Code::Cancelled => "CANCELLED",
        Code::Unknown => "UNKNOWN",
        Code::InvalidArgument => "INVALID_ARGUMENT",
        Code::DeadlineExceeded => "DEADLINE_EXCEEDED",
        Code::NotFound => "NOT_FOUND",
        Code::AlreadyExists => "ALREADY_EXISTS",
        Code::PermissionDenied => "PERMISSION_DENIED",
        Code::ResourceExhausted => "RESOURCE_EXHAUSTED",
        Code::FailedPrecondition => "FAILED_PRECONDITION",
        Code::Aborted => "ABORTED",
        Code::OutOfRange => "OUT_OF_RANGE",
        Code::Unimplemented => "UNIMPLEMENTED",
        Code::Internal => "INTERNAL",
        Code::Unavailable => "UNAVAILABLE",
        Code::DataLoss => "DATA_LOSS",
        Code::Unauthenticated => "UNAUTHENTICATED",
    }
}

/// Turns a failed RPC into an error whose message reads like the Python
/// `grpc` error (`_InactiveRpcError` for unary calls,
/// `_MultiThreadedRendezvous` for streams); `NOT_FOUND` gets status 404 so
/// callers can tell it apart.
pub fn status_error(status: &Status, streaming: bool) -> Error {
    let code = status.code();
    let kind = if streaming { "_MultiThreadedRendezvous" } else { "_InactiveRpcError" };
    Error::Provider {
        provider: PROVIDER.into(),
        status: (code == Code::NotFound).then_some(404),
        message: format!(
            "<{kind} of RPC that terminated with:\n\tstatus = StatusCode.{}\n\tdetails = \"{}\"\n>",
            python_code(code),
            status.message()
        ),
        retryable: matches!(code, Code::Unavailable | Code::ResourceExhausted),
        retry_after: None,
    }
}

/// The error as Python prints `f"{type(exc).__name__}: {exc}"`: failed
/// RPCs are `GatewayError`s, errors of the SDK `SandboxError`s.
pub fn python_error_text(error: &Error) -> String {
    match error {
        Error::Provider { provider, message, .. } if provider == PROVIDER => {
            let kind = if message.starts_with("<_") { "GatewayError" } else { "SandboxError" };
            format!("{kind}: {message}")
        }
        Error::InvalidInput(message) => format!("ValueError: {message}"),
        other => other.to_string(),
    }
}

/// Whether an error is a failed RPC with status `NOT_FOUND`.
pub fn is_not_found(error: &Error) -> bool {
    matches!(error, Error::Provider { status: Some(404), .. })
}

/// TLS material of the channel. With no fields set the system roots are
/// trusted.
#[derive(Debug, Clone, Default)]
pub struct TlsConfig {
    /// PEM certificate of a custom CA.
    pub ca: Option<Vec<u8>>,
    /// PEM client certificate and key, for mutual TLS.
    pub identity: Option<(Vec<u8>, Vec<u8>)>,
}

/// Options of [`OpenShellClient::from_config_home_with`], the keyword
/// arguments of the SDK's `from_active_cluster`.
#[derive(Debug)]
pub struct ClusterOptions {
    /// Refresh OIDC tokens (default); otherwise fail once they expire.
    pub auto_refresh: bool,
    /// Write refreshed tokens back to `oidc_token.json` (default).
    pub write_back: bool,
    /// Skip TLS certificate checks of OIDC discovery and refresh calls.
    pub insecure: bool,
    /// Use OAuth client credentials instead of the CLI's token.
    pub client_credentials: Option<ClientCredentialsAuth>,
}

impl Default for ClusterOptions {
    fn default() -> Self {
        Self { auto_refresh: true, write_back: true, insecure: false, client_credentials: None }
    }
}

/// Whether `endpoint` (`host:port` or `unix:...`) is local.
fn is_local_endpoint(endpoint: &str) -> bool {
    if endpoint.starts_with("unix:") {
        return true;
    }
    let (_, host, _) = parse_endpoint(&format!("grpc://{endpoint}"));
    let host = host.trim_start_matches('[').trim_end_matches(']');
    host.eq_ignore_ascii_case("localhost")
        || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// A sandbox as the SDK's `SandboxRef` describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxRef {
    /// Immutable id.
    pub id: String,
    /// Name.
    pub name: String,
    /// Workspace.
    pub workspace: String,
    /// Phase.
    pub phase: SandboxPhase,
}

impl SandboxRef {
    fn from_proto(sandbox: Option<proto::Sandbox>) -> Self {
        let sandbox = sandbox.unwrap_or_default();
        let meta = sandbox.metadata.unwrap_or_default();
        let phase = sandbox.status.map_or(0, |s| s.phase);
        Self {
            id: meta.id,
            name: meta.name,
            workspace: meta.workspace,
            phase: SandboxPhase::try_from(phase).unwrap_or(SandboxPhase::Unknown),
        }
    }
}

/// The result of a command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecResult {
    /// Exit code.
    pub exit_code: i32,
    /// Standard output, decoded with replacement characters.
    pub stdout: String,
    /// Standard error, decoded with replacement characters.
    pub stderr: String,
}

/// A command for [`OpenShellClient::exec`].
#[derive(Debug, Clone, Default)]
pub struct ExecRequest {
    /// Argument vector; must not be empty.
    pub command: Vec<String>,
    /// Working directory.
    pub workdir: Option<String>,
    /// Standard input.
    pub stdin: Option<Vec<u8>>,
    /// Time limit in whole seconds; `None` for none.
    pub timeout_seconds: Option<u64>,
}

/// A client of one gateway. Cloning shares the channel.
#[derive(Clone)]
pub struct OpenShellClient {
    channel: Channel,
    bearer: Option<TokenProvider>,
    timeout: Duration,
}

impl fmt::Debug for OpenShellClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenShellClient")
            .field("bearer", &self.bearer.is_some())
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

/// `$XDG_CONFIG_HOME`, or `~/.config`.
fn config_home() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(dir));
    }
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|v| !v.is_empty())
        .map(|home| PathBuf::from(home).join(".config"))
        .ok_or_else(|| sandbox_error("could not find the home directory"))
}

/// The active gateway: `$OPENSHELL_GATEWAY`, else the `active_gateway` file.
fn active_gateway(config_home: &Path) -> Result<String> {
    if let Some(name) = std::env::var("OPENSHELL_GATEWAY").ok().filter(|v| !v.is_empty()) {
        return Ok(name);
    }
    let value = std::fs::read_to_string(config_home.join("openshell").join("active_gateway"))
        .map_err(|_| sandbox_error("no active gateway configured"))?;
    let value = value.trim();
    if value.is_empty() {
        return Err(sandbox_error("no active gateway configured"));
    }
    Ok(value.to_owned())
}

/// Scheme, host and port of an endpoint URL, as `urlparse` reads them.
fn parse_endpoint(url: &str) -> (String, String, Option<u16>) {
    let (scheme, rest) = url.split_once("://").unwrap_or(("", url));
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let authority = authority.rsplit_once('@').map_or(authority, |(_, host)| host);
    let (host, port) = if let Some(rest) = authority.strip_prefix('[') {
        let (host, after) = rest.split_once(']').unwrap_or((rest, ""));
        (format!("[{host}]"), after.strip_prefix(':'))
    } else {
        match authority.rsplit_once(':') {
            Some((host, port)) => (host.to_owned(), Some(port)),
            None => (authority.to_owned(), None),
        }
    };
    let port = port.and_then(|p| p.parse().ok());
    (scheme.to_lowercase(), host.to_lowercase(), port)
}

fn read(path: &Path) -> Result<Option<Vec<u8>>> {
    if !path.exists() {
        return Ok(None);
    }
    std::fs::read(path)
        .map(Some)
        .map_err(|e| sandbox_error(format!("could not read {}: {e}", path.display())))
}

impl OpenShellClient {
    /// A client of the gateway at `endpoint` (`host:port`), over TLS when
    /// `tls` is given and plaintext otherwise, adding `authorization: Bearer`
    /// from `bearer` to every call. `timeout` limits each call (30 seconds
    /// in the SDK). The connection is made on first use.
    pub fn new(
        endpoint: &str,
        tls: Option<TlsConfig>,
        bearer: Option<TokenProvider>,
        timeout: Duration,
    ) -> Result<Self> {
        let scheme = if tls.is_some() { "https" } else { "http" };
        let mut builder = Endpoint::from_shared(format!("{scheme}://{endpoint}"))
            .map_err(|e| Error::Config(format!("invalid OpenShell endpoint {endpoint}: {e}")))?;
        if let Some(tls) = tls {
            let mut config = ClientTlsConfig::new();
            match tls.ca {
                Some(ca) => config = config.ca_certificate(Certificate::from_pem(ca)),
                None => config = config.with_native_roots(),
            }
            if let Some((cert, key)) = tls.identity {
                config = config.identity(Identity::from_pem(cert, key));
            }
            builder = builder
                .tls_config(config)
                .map_err(|e| Error::Config(format!("invalid OpenShell TLS material: {e}")))?;
        }
        Ok(Self { channel: builder.connect_lazy(), bearer, timeout })
    }

    /// A client of a gateway registered by the OpenShell CLI, like
    /// `SandboxClient.from_active_cluster`: `gateway`, else
    /// `$OPENSHELL_GATEWAY`, else the `active_gateway` file, read from
    /// `$XDG_CONFIG_HOME/openshell` (by default `~/.config/openshell`).
    ///
    /// An `https` gateway is reached over TLS with the mutual TLS files in
    /// its `mtls` directory when present. An OIDC gateway's token is read
    /// from `oidc_token.json` before every call; it is not refreshed here,
    /// so an expired token fails until `openshell gateway login` runs again.
    pub fn from_active_cluster(gateway: Option<&str>, timeout: Duration) -> Result<Self> {
        Self::from_config_home(&config_home()?, gateway, timeout)
    }

    /// Like [`from_active_cluster`](Self::from_active_cluster) with the
    /// configuration under `home` instead of `$XDG_CONFIG_HOME`.
    pub fn from_config_home(home: &Path, gateway: Option<&str>, timeout: Duration) -> Result<Self> {
        Self::from_config_home_with(home, gateway, timeout, ClusterOptions::default())
    }

    /// A client using OAuth client credentials, which need TLS unless the
    /// gateway is local, like `SandboxClient(client_credentials=...)`.
    pub fn with_client_credentials(
        endpoint: &str,
        tls: Option<TlsConfig>,
        auth: ClientCredentialsAuth,
        timeout: Duration,
    ) -> Result<Self> {
        if tls.is_none() && !is_local_endpoint(endpoint) {
            return Err(sandbox_error(
                "OAuth client credentials require TLS for non-loopback gateway endpoints",
            ));
        }
        Self::new(endpoint, tls, Some(Arc::new(auth)), timeout)
    }

    /// Like [`from_config_home`](Self::from_config_home) with the SDK's
    /// options: OIDC tokens are refreshed (and written back) by default.
    pub fn from_config_home_with(
        home: &Path,
        gateway: Option<&str>,
        timeout: Duration,
        options: ClusterOptions,
    ) -> Result<Self> {
        let name = match gateway.filter(|g| !g.is_empty()) {
            Some(name) => name.to_owned(),
            None => active_gateway(home)?,
        };
        let dir = home.join("openshell").join("gateways").join(&name);
        let metadata: Value = std::fs::read_to_string(dir.join("metadata.json"))
            .map_err(|_| sandbox_error(format!("gateway '{name}' not found")))
            .and_then(|text| {
                serde_json::from_str(&text)
                    .map_err(|e| sandbox_error(format!("gateway '{name}' metadata: {e}")))
            })?;
        let url = metadata
            .get("gateway_endpoint")
            .and_then(Value::as_str)
            .ok_or_else(|| sandbox_error(format!("gateway '{name}' metadata missing endpoint")))?;
        let (scheme, host, port) = parse_endpoint(url);
        let host = if host.is_empty() { "127.0.0.1".to_owned() } else { host };
        let port = port.unwrap_or(if scheme == "https" { 443 } else { 80 });
        let tls = if scheme == "https" {
            let mtls = dir.join("mtls");
            let ca = read(&mtls.join("ca.crt"))?;
            let cert = read(&mtls.join("tls.crt"))?;
            let key = read(&mtls.join("tls.key"))?;
            Some(match (ca, cert, key) {
                (Some(ca), Some(cert), Some(key)) => {
                    TlsConfig { ca: Some(ca), identity: Some((cert, key)) }
                }
                (Some(ca), _, _) => TlsConfig { ca: Some(ca), identity: None },
                _ => TlsConfig::default(),
            })
        } else {
            None
        };
        let oidc = metadata.get("auth_mode").and_then(Value::as_str) == Some("oidc");
        let endpoint = format!("{host}:{port}");
        if let Some(mut auth) = options.client_credentials {
            if !oidc {
                return Err(sandbox_error(format!("gateway '{name}' is not configured for OIDC")));
            }
            auth.apply_gateway_metadata(&metadata, options.insecure);
            return Self::with_client_credentials(&endpoint, tls, auth, timeout);
        }
        let bearer: Option<TokenProvider> = if !oidc {
            None
        } else if options.auto_refresh {
            Some(Arc::new(OidcRefresher::new(
                dir.clone(),
                name.clone(),
                options.write_back,
                options.insecure,
            )?))
        } else {
            Some(Arc::new(OidcFileBearer { dir: dir.clone(), gateway: name.clone() }))
        };
        Self::new(&endpoint, tls, bearer, timeout)
    }

    async fn request<T>(&self, message: T, timeout: Duration) -> Result<Request<T>> {
        let mut request = Request::new(message);
        request.set_timeout(timeout);
        if let Some(bearer) = &self.bearer {
            let value = MetadataValue::try_from(format!("Bearer {}", bearer.token().await?))
                .map_err(|_| sandbox_error("the bearer token is not a valid header value"))?;
            request.metadata_mut().insert("authorization", value);
        }
        Ok(request)
    }

    async fn unary<Req, Resp>(&self, method: &'static str, message: Req) -> Result<Resp>
    where
        Req: prost::Message + Send + Sync + 'static,
        Resp: prost::Message + Default + Send + Sync + 'static,
    {
        let request = self.request(message, self.timeout).await?;
        let mut grpc = Grpc::new(self.channel.clone());
        let call = async {
            grpc.ready().await.map_err(|e| Status::unavailable(e.to_string()))?;
            let path = PathAndQuery::from_static(method);
            grpc.unary(request, path, ProstCodec::<Req, Resp>::default()).await
        };
        match tokio::time::timeout(self.timeout, call).await {
            Ok(Ok(response)) => Ok(response.into_inner()),
            Ok(Err(status)) => Err(status_error(&status, false)),
            Err(_) => Err(status_error(&Status::deadline_exceeded("Deadline Exceeded"), false)),
        }
    }

    /// Creates a sandbox with the default spec in `workspace`.
    pub async fn create(&self, workspace: &str, name: Option<&str>) -> Result<SandboxRef> {
        let request = CreateSandboxRequest {
            spec: Some(SandboxSpec {}),
            name: name.unwrap_or_default().to_owned(),
            labels: Default::default(),
            workspace_scope: Some(scope(workspace)?),
        };
        let response: SandboxResponse =
            self.unary("/openshell.v1.OpenShell/CreateSandbox", request).await?;
        let sandbox = SandboxRef::from_proto(response.sandbox);
        if sandbox.id.is_empty() {
            return Err(sandbox_error("CreateSandbox returned empty sandbox id"));
        }
        Ok(sandbox)
    }

    /// Reads a sandbox by name.
    pub async fn get(&self, name: &str, workspace: &str) -> Result<SandboxRef> {
        let request =
            GetSandboxRequest { name: name.to_owned(), workspace_scope: Some(scope(workspace)?) };
        let response: SandboxResponse =
            self.unary("/openshell.v1.OpenShell/GetSandbox", request).await?;
        Ok(SandboxRef::from_proto(response.sandbox))
    }

    /// Deletes a sandbox by name. Returns the deleted sandbox's id, `None`
    /// when it was already gone.
    pub async fn delete(
        &self,
        name: &str,
        workspace: &str,
        allow_missing: bool,
    ) -> Result<Option<String>> {
        let request = DeleteSandboxRequest {
            name: name.to_owned(),
            workspace_scope: Some(scope(workspace)?),
            allow_missing,
        };
        let response: DeleteSandboxResponse =
            self.unary("/openshell.v1.OpenShell/DeleteSandbox", request).await?;
        Ok(Some(response.sandbox_id).filter(|id| !id.is_empty()))
    }

    /// Polls once every `interval` (a second in the SDK) until the sandbox is
    /// ready or completed, failing if it stops, errs or `timeout` passes.
    pub async fn wait_ready(
        &self,
        name: &str,
        workspace: &str,
        timeout: Duration,
        interval: Duration,
    ) -> Result<SandboxRef> {
        let deadline = tokio::time::Instant::now() + timeout;
        while tokio::time::Instant::now() < deadline {
            let sandbox = self.get(name, workspace).await?;
            match sandbox.phase {
                SandboxPhase::Ready | SandboxPhase::Completed => return Ok(sandbox),
                SandboxPhase::Stopped => {
                    return Err(sandbox_error(format!(
                        "sandbox {name} stopped before becoming ready"
                    )));
                }
                SandboxPhase::Error => {
                    return Err(sandbox_error(format!("sandbox {name} entered error phase")));
                }
                _ => tokio::time::sleep(interval).await,
            }
        }
        Err(sandbox_error(format!("sandbox {name} was not ready within timeout")))
    }

    /// Runs a command and collects its output. The call may take the
    /// command's time limit plus 10 seconds, or the client timeout if longer.
    pub async fn exec(
        &self,
        sandbox: &str,
        workspace: &str,
        exec: ExecRequest,
    ) -> Result<ExecResult> {
        if exec.command.is_empty() {
            return Err(sandbox_error("command must not be empty"));
        }
        let limit = exec.timeout_seconds.filter(|t| *t > 0);
        let message = ExecSandboxRequest {
            sandbox: sandbox.to_owned(),
            command: exec.command,
            workdir: exec.workdir.unwrap_or_default(),
            environment: Default::default(),
            stdin: exec.stdin.unwrap_or_default(),
            no_login_shell: false,
            workspace_scope: Some(scope(workspace)?),
            execution_timeout: limit.map(|seconds| proto::Duration {
                seconds: i64::try_from(seconds).unwrap_or(i64::MAX),
                nanos: 0,
            }),
        };
        let mut deadline = self.timeout;
        if let Some(seconds) = limit
            && Duration::from_secs(seconds + 10) > deadline
        {
            deadline = Duration::from_secs(seconds + 10);
        }
        let request = self.request(message, deadline).await?;
        let mut grpc = Grpc::new(self.channel.clone());
        let call = async {
            grpc.ready().await.map_err(|e| Status::unavailable(e.to_string()))?;
            let path = PathAndQuery::from_static("/openshell.v1.OpenShell/ExecSandbox");
            let codec = ProstCodec::<ExecSandboxRequest, ExecSandboxEvent>::default();
            let mut stream = grpc.server_streaming(request, path, codec).await?.into_inner();
            let (mut stdout, mut stderr, mut exit_code) = (Vec::new(), Vec::new(), None);
            while let Some(event) = stream.next().await {
                match event?.payload {
                    Some(ExecPayload::Stdout(data)) => stdout.extend(data.data),
                    Some(ExecPayload::Stderr(data)) => stderr.extend(data.data),
                    Some(ExecPayload::Exit(exit)) => exit_code = Some(exit.exit_code),
                    None => {}
                }
            }
            Ok::<_, Status>((stdout, stderr, exit_code))
        };
        let (stdout, stderr, exit_code) = match tokio::time::timeout(deadline, call).await {
            Ok(Ok(collected)) => collected,
            Ok(Err(status)) => return Err(status_error(&status, true)),
            Err(_) => {
                return Err(status_error(&Status::deadline_exceeded("Deadline Exceeded"), true));
            }
        };
        let exit_code = exit_code
            .ok_or_else(|| sandbox_error("ExecSandbox stream ended without an exit event"))?;
        Ok(ExecResult {
            exit_code,
            stdout: String::from_utf8_lossy(&stdout).into_owned(),
            stderr: String::from_utf8_lossy(&stderr).into_owned(),
        })
    }
}

fn scope(workspace: &str) -> Result<WorkspaceSelector> {
    if workspace.is_empty() {
        return Err(Error::InvalidInput("workspace must be non-empty".into()));
    }
    Ok(WorkspaceSelector::named(workspace))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_endpoints_like_urlparse() {
        assert_eq!(
            parse_endpoint("https://GW.example:8443/x"),
            ("https".into(), "gw.example".into(), Some(8443))
        );
        assert_eq!(parse_endpoint("http://127.0.0.1"), ("http".into(), "127.0.0.1".into(), None));
        assert_eq!(parse_endpoint("https://[::1]:9"), ("https".into(), "[::1]".into(), Some(9)));
    }
}
