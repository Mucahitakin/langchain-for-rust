//! The messages of the `openshell.v1.OpenShell` gRPC service this crate
//! uses, written by hand from `proto/openshell.proto` and
//! `proto/datamodel.proto` of NVIDIA OpenShell (Apache-2.0) with the same
//! field numbers. Fields this crate does not read or set are left out; prost
//! skips them when decoding.

use std::collections::HashMap;

/// Full name of the service.
pub const SERVICE: &str = "openshell.v1.OpenShell";

/// `openshell.datamodel.v1.WorkspaceSelector`, naming one workspace (the
/// `workspace` member of its `selection` oneof).
#[derive(Clone, PartialEq, prost::Message)]
pub struct WorkspaceSelector {
    /// One named workspace.
    #[prost(string, optional, tag = "1")]
    pub workspace: Option<String>,
}

impl WorkspaceSelector {
    /// Selects `workspace`.
    pub fn named(workspace: &str) -> Self {
        Self { workspace: Some(workspace.to_owned()) }
    }
}

/// `openshell.datamodel.v1.ObjectMeta`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct ObjectMeta {
    /// Immutable id.
    #[prost(string, tag = "1")]
    pub id: String,
    /// Name, unique in its workspace.
    #[prost(string, tag = "2")]
    pub name: String,
    /// Labels.
    #[prost(map = "string, string", tag = "4")]
    pub labels: HashMap<String, String>,
    /// Workspace.
    #[prost(string, tag = "7")]
    pub workspace: String,
}

/// `openshell.v1.SandboxSpec`; every field is left at its default, as the
/// Python SDK's `_default_spec` does.
#[derive(Clone, PartialEq, prost::Message)]
pub struct SandboxSpec {}

/// `openshell.v1.SandboxPhase`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, prost::Enumeration)]
#[repr(i32)]
pub enum SandboxPhase {
    /// Not set.
    Unspecified = 0,
    /// Being provisioned.
    Provisioning = 1,
    /// Ready for commands.
    Ready = 2,
    /// Failed.
    Error = 3,
    /// Being deleted.
    Deleting = 4,
    /// Unknown.
    Unknown = 5,
    /// Stopping.
    Stopping = 6,
    /// Stopped.
    Stopped = 7,
    /// Starting.
    Starting = 8,
    /// The main process completed.
    Completed = 9,
}

/// `openshell.v1.SandboxStatus`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct SandboxStatus {
    /// Phase.
    #[prost(enumeration = "SandboxPhase", tag = "6")]
    pub phase: i32,
}

/// `openshell.v1.Sandbox`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct Sandbox {
    /// Identity.
    #[prost(message, optional, tag = "1")]
    pub metadata: Option<ObjectMeta>,
    /// Status.
    #[prost(message, optional, tag = "3")]
    pub status: Option<SandboxStatus>,
}

/// `openshell.v1.CreateSandboxRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct CreateSandboxRequest {
    /// Spec.
    #[prost(message, optional, tag = "1")]
    pub spec: Option<SandboxSpec>,
    /// Name; the gateway picks one when empty.
    #[prost(string, tag = "2")]
    pub name: String,
    /// Labels.
    #[prost(map = "string, string", tag = "3")]
    pub labels: HashMap<String, String>,
    /// Workspace.
    #[prost(message, optional, tag = "7")]
    pub workspace_scope: Option<WorkspaceSelector>,
}

/// `openshell.v1.SandboxResponse`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct SandboxResponse {
    /// The sandbox.
    #[prost(message, optional, tag = "1")]
    pub sandbox: Option<Sandbox>,
    /// Service URLs by name.
    #[prost(map = "string, string", tag = "2")]
    pub service_urls: HashMap<String, String>,
}

/// `openshell.v1.GetSandboxRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct GetSandboxRequest {
    /// Name.
    #[prost(string, tag = "1")]
    pub name: String,
    /// Workspace.
    #[prost(message, optional, tag = "2")]
    pub workspace_scope: Option<WorkspaceSelector>,
}

/// `openshell.v1.DeleteSandboxRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct DeleteSandboxRequest {
    /// Name.
    #[prost(string, tag = "1")]
    pub name: String,
    /// Workspace.
    #[prost(message, optional, tag = "2")]
    pub workspace_scope: Option<WorkspaceSelector>,
    /// Succeed when the sandbox does not exist.
    #[prost(bool, tag = "3")]
    pub allow_missing: bool,
}

/// `openshell.v1.DeleteSandboxResponse`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct DeleteSandboxResponse {
    /// `DeletionOutcome`.
    #[prost(int32, tag = "2")]
    pub outcome: i32,
    /// Id of the deleted sandbox; empty when it was already absent.
    #[prost(string, tag = "3")]
    pub sandbox_id: String,
}

/// `google.protobuf.Duration`.
#[derive(Clone, Copy, PartialEq, Eq, prost::Message)]
pub struct Duration {
    /// Seconds.
    #[prost(int64, tag = "1")]
    pub seconds: i64,
    /// Nanoseconds.
    #[prost(int32, tag = "2")]
    pub nanos: i32,
}

/// `openshell.v1.ExecSandboxRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct ExecSandboxRequest {
    /// Sandbox name.
    #[prost(string, tag = "1")]
    pub sandbox: String,
    /// Argument vector.
    #[prost(string, repeated, tag = "2")]
    pub command: Vec<String>,
    /// Working directory.
    #[prost(string, tag = "3")]
    pub workdir: String,
    /// Environment.
    #[prost(map = "string, string", tag = "4")]
    pub environment: HashMap<String, String>,
    /// Standard input.
    #[prost(bytes = "vec", tag = "6")]
    pub stdin: Vec<u8>,
    /// Skip the login shell.
    #[prost(bool, tag = "10")]
    pub no_login_shell: bool,
    /// Workspace.
    #[prost(message, optional, tag = "12")]
    pub workspace_scope: Option<WorkspaceSelector>,
    /// Time limit of the command.
    #[prost(message, optional, tag = "105")]
    pub execution_timeout: Option<Duration>,
}

/// `openshell.v1.ExecSandboxStdout` and `ExecSandboxStderr`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct ExecData {
    /// Bytes.
    #[prost(bytes = "vec", tag = "1")]
    pub data: Vec<u8>,
}

/// `openshell.v1.ExecSandboxExit`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct ExecExit {
    /// Exit code.
    #[prost(int32, tag = "1")]
    pub exit_code: i32,
}

/// The `payload` oneof of [`ExecSandboxEvent`].
#[derive(Clone, PartialEq, prost::Oneof)]
pub enum ExecPayload {
    /// Standard output.
    #[prost(message, tag = "1")]
    Stdout(ExecData),
    /// Standard error.
    #[prost(message, tag = "2")]
    Stderr(ExecData),
    /// Exit.
    #[prost(message, tag = "3")]
    Exit(ExecExit),
}

/// `openshell.v1.ExecSandboxEvent`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct ExecSandboxEvent {
    /// Payload.
    #[prost(oneof = "ExecPayload", tags = "1, 2, 3")]
    pub payload: Option<ExecPayload>,
}
