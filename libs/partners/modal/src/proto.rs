//! The messages of the `modal.client.ModalClient` and
//! `modal.task_command_router.TaskCommandRouter` gRPC services this crate
//! uses, written by hand from `modal_proto/api.proto` and
//! `modal_proto/task_command_router.proto` of the Modal client 1.5.5
//! (Apache-2.0) with the same field numbers. Fields this crate does not read
//! or set are left out; prost skips them when decoding.

use std::collections::HashMap;

/// Full name of the control plane service.
pub const SERVICE: &str = "modal.client.ModalClient";

/// Full name of the worker-side command router service.
pub const ROUTER_SERVICE: &str = "modal.task_command_router.TaskCommandRouter";

/// `ClientType.CLIENT_TYPE_CLIENT`: the Python SDK outside containers.
pub const CLIENT_TYPE_CLIENT: i32 = 1;

/// `ObjectCreationType.OBJECT_CREATION_TYPE_UNSPECIFIED`: only look up.
pub const OBJECT_CREATION_TYPE_UNSPECIFIED: i32 = 0;
/// `ObjectCreationType.OBJECT_CREATION_TYPE_CREATE_IF_MISSING`.
pub const OBJECT_CREATION_TYPE_CREATE_IF_MISSING: i32 = 1;

/// `DeploymentNamespace.DEPLOYMENT_NAMESPACE_GLOBAL`, where the base images
/// live.
pub const DEPLOYMENT_NAMESPACE_GLOBAL: i32 = 3;

/// `NetworkAccess.NetworkAccessType.OPEN`.
pub const NETWORK_ACCESS_OPEN: i32 = 1;

/// `TaskExecStdoutConfig.TASK_EXEC_STDOUT_CONFIG_PIPE`.
pub const STDOUT_CONFIG_PIPE: i32 = 1;
/// `TaskExecStderrConfig.TASK_EXEC_STDERR_CONFIG_PIPE`.
pub const STDERR_CONFIG_PIPE: i32 = 1;
/// `TaskExecStdioFileDescriptor.TASK_EXEC_STDIO_FILE_DESCRIPTOR_STDOUT`.
pub const FD_STDOUT: i32 = 0;
/// `TaskExecStdioFileDescriptor.TASK_EXEC_STDIO_FILE_DESCRIPTOR_STDERR`.
pub const FD_STDERR: i32 = 1;

/// `GenericResult.GenericStatus`.
pub mod generic_status {
    /// No result yet.
    pub const UNSPECIFIED: i32 = 0;
    /// Finished.
    pub const SUCCESS: i32 = 1;
    /// Failed.
    pub const FAILURE: i32 = 2;
    /// Stopped from outside.
    pub const TERMINATED: i32 = 3;
    /// Ran out of time.
    pub const TIMEOUT: i32 = 4;
    /// Evicted by the memory manager.
    pub const MEMORY_MANAGER_EVICTION: i32 = 8;
}

/// `google.protobuf.Empty`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct Empty {}

/// `google.protobuf.Any`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct Any {
    /// Type of `value`.
    #[prost(string, tag = "1")]
    pub type_url: String,
    /// The packed message.
    #[prost(bytes = "vec", tag = "2")]
    pub value: Vec<u8>,
}

/// `Warning`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct Warning {
    /// `WarningType`.
    #[prost(int32, tag = "1")]
    pub r#type: i32,
    /// Text.
    #[prost(string, tag = "2")]
    pub message: String,
}

/// `ClientHelloResponse`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct ClientHelloResponse {
    /// Deprecated warning text.
    #[prost(string, tag = "1")]
    pub warning: String,
    /// Image builder version of the workspace.
    #[prost(string, tag = "2")]
    pub image_builder_version: String,
    /// Warnings to print.
    #[prost(message, repeated, tag = "4")]
    pub server_warnings: Vec<Warning>,
}

/// `RPCStatus`, the `grpc-status-details-bin` of Modal errors.
#[derive(Clone, PartialEq, prost::Message)]
pub struct RpcStatus {
    /// Status code.
    #[prost(int32, tag = "1")]
    pub code: i32,
    /// Message.
    #[prost(string, tag = "2")]
    pub message: String,
    /// Typed details, such as an [`RpcRetryPolicy`].
    #[prost(message, repeated, tag = "3")]
    pub details: Vec<Any>,
}

/// `RPCRetryPolicy`: the server asks to retry after a delay.
#[derive(Clone, PartialEq, prost::Message)]
pub struct RpcRetryPolicy {
    /// Seconds to wait.
    #[prost(float, tag = "1")]
    pub retry_after_secs: f32,
}

/// `GenericResult`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct GenericResult {
    /// [`generic_status`].
    #[prost(int32, tag = "1")]
    pub status: i32,
    /// Exception text.
    #[prost(string, tag = "2")]
    pub exception: String,
    /// Exit code.
    #[prost(int32, tag = "3")]
    pub exitcode: i32,
    /// Traceback text.
    #[prost(string, tag = "4")]
    pub traceback: String,
}

/// `AppGetOrCreateRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct AppGetOrCreateRequest {
    /// Name of the app.
    #[prost(string, tag = "1")]
    pub app_name: String,
    /// Environment, empty for the workspace default.
    #[prost(string, tag = "2")]
    pub environment_name: String,
    /// `ObjectCreationType`.
    #[prost(int32, tag = "3")]
    pub object_creation_type: i32,
}

/// `AppGetOrCreateResponse`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct AppGetOrCreateResponse {
    /// Id of the app.
    #[prost(string, tag = "1")]
    pub app_id: String,
}

/// `EnvironmentGetOrCreateRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct EnvironmentGetOrCreateRequest {
    /// Name, empty for the workspace default.
    #[prost(string, tag = "1")]
    pub deployment_name: String,
    /// `ObjectCreationType`.
    #[prost(int32, tag = "2")]
    pub object_creation_type: i32,
}

/// `EnvironmentSettings`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct EnvironmentSettings {
    /// Image builder version, such as `2025.06`.
    #[prost(string, tag = "1")]
    pub image_builder_version: String,
    /// Suffix of web endpoints.
    #[prost(string, tag = "2")]
    pub webhook_suffix: String,
}

/// `EnvironmentMetadata`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct EnvironmentMetadata {
    /// Name.
    #[prost(string, tag = "1")]
    pub name: String,
    /// Settings.
    #[prost(message, optional, tag = "2")]
    pub settings: Option<EnvironmentSettings>,
}

/// `EnvironmentGetOrCreateResponse`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct EnvironmentGetOrCreateResponse {
    /// Id.
    #[prost(string, tag = "1")]
    pub environment_id: String,
    /// Metadata.
    #[prost(message, optional, tag = "2")]
    pub metadata: Option<EnvironmentMetadata>,
}

/// `GPUConfig`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct GpuConfig {
    /// Deprecated `GPUType`.
    #[prost(int32, tag = "1")]
    pub r#type: i32,
    /// Number of GPUs.
    #[prost(uint32, tag = "2")]
    pub count: u32,
    /// Name of the GPU type.
    #[prost(string, tag = "4")]
    pub gpu_type: String,
}

/// `ImageContextFile`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct ImageContextFile {
    /// Path in the build context.
    #[prost(string, tag = "1")]
    pub filename: String,
    /// Content.
    #[prost(bytes = "vec", tag = "2")]
    pub data: Vec<u8>,
}

/// `ImageRegistryConfig`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct ImageRegistryConfig {
    /// `RegistryAuthType`.
    #[prost(int32, tag = "1")]
    pub registry_auth_type: i32,
    /// Secret with the registry credentials.
    #[prost(string, tag = "2")]
    pub secret_id: String,
}

/// `Image`, the definition of one image layer.
#[derive(Clone, PartialEq, prost::Message)]
pub struct Image {
    /// Dockerfile commands.
    #[prost(string, repeated, tag = "6")]
    pub dockerfile_commands: Vec<String>,
    /// Files the commands copy.
    #[prost(message, repeated, tag = "7")]
    pub context_files: Vec<ImageContextFile>,
    /// Secrets of the build.
    #[prost(string, repeated, tag = "12")]
    pub secret_ids: Vec<String>,
    /// Mount with the build context.
    #[prost(string, tag = "15")]
    pub context_mount_id: String,
    /// GPUs of the build.
    #[prost(message, optional, tag = "16")]
    pub gpu_config: Option<GpuConfig>,
    /// Registry access.
    #[prost(message, optional, tag = "17")]
    pub image_registry_config: Option<ImageRegistryConfig>,
    /// Container runtime.
    #[prost(string, optional, tag = "19")]
    pub runtime: Option<String>,
    /// Debug the runtime.
    #[prost(bool, tag = "20")]
    pub runtime_debug: bool,
    /// Docker build arguments.
    #[prost(map = "string, string", tag = "22")]
    pub build_args: HashMap<String, String>,
}

/// `ImageGetOrCreateRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct ImageGetOrCreateRequest {
    /// The image.
    #[prost(message, optional, tag = "2")]
    pub image: Option<Image>,
    /// App the image belongs to.
    #[prost(string, tag = "4")]
    pub app_id: String,
    /// Existing id (ignored by the server).
    #[prost(string, tag = "5")]
    pub existing_image_id: String,
    /// Function that builds the image.
    #[prost(string, tag = "6")]
    pub build_function_id: String,
    /// Rebuild even when cached.
    #[prost(bool, tag = "7")]
    pub force_build: bool,
    /// `DeploymentNamespace`.
    #[prost(int32, tag = "8")]
    pub namespace: i32,
    /// Image builder version.
    #[prost(string, tag = "9")]
    pub builder_version: String,
    /// Allow publishing to the global namespace.
    #[prost(bool, tag = "10")]
    pub allow_global_deployment: bool,
    /// Ignore the cache without overwriting it.
    #[prost(bool, tag = "11")]
    pub ignore_cache: bool,
}

/// `ImageGetOrCreateResponse`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct ImageGetOrCreateResponse {
    /// Id of the image.
    #[prost(string, tag = "1")]
    pub image_id: String,
    /// Build result, when already built.
    #[prost(message, optional, tag = "2")]
    pub result: Option<GenericResult>,
}

/// `ImageJoinStreamingRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct ImageJoinStreamingRequest {
    /// Id of the image.
    #[prost(string, tag = "1")]
    pub image_id: String,
    /// Seconds the server waits.
    #[prost(float, tag = "2")]
    pub timeout: f32,
    /// Last log entry seen.
    #[prost(string, tag = "3")]
    pub last_entry_id: String,
    /// Logs of finished builds too.
    #[prost(bool, tag = "4")]
    pub include_logs_for_finished: bool,
}

/// `ImageJoinStreamingResponse`; build logs are skipped.
#[derive(Clone, PartialEq, prost::Message)]
pub struct ImageJoinStreamingResponse {
    /// Build result, once finished.
    #[prost(message, optional, tag = "1")]
    pub result: Option<GenericResult>,
    /// Id of this entry.
    #[prost(string, tag = "3")]
    pub entry_id: String,
    /// End of the stream.
    #[prost(bool, tag = "4")]
    pub eof: bool,
}

/// `Resources`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct Resources {
    /// Memory request.
    #[prost(uint32, tag = "2")]
    pub memory_mb: u32,
    /// CPU request.
    #[prost(uint32, tag = "3")]
    pub milli_cpu: u32,
    /// GPUs.
    #[prost(message, optional, tag = "4")]
    pub gpu_config: Option<GpuConfig>,
    /// Memory limit.
    #[prost(uint32, tag = "5")]
    pub memory_mb_max: u32,
    /// Disk.
    #[prost(uint32, tag = "6")]
    pub ephemeral_disk_mb: u32,
    /// CPU limit.
    #[prost(uint32, tag = "7")]
    pub milli_cpu_max: u32,
    /// RDMA.
    #[prost(bool, tag = "8")]
    pub rdma: bool,
}

/// `PortSpec`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct PortSpec {
    /// Port.
    #[prost(uint32, tag = "1")]
    pub port: u32,
    /// Without TLS.
    #[prost(bool, tag = "2")]
    pub unencrypted: bool,
}

/// `PortSpecs`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct PortSpecs {
    /// Ports.
    #[prost(message, repeated, tag = "1")]
    pub ports: Vec<PortSpec>,
}

/// `NetworkAccess`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct NetworkAccess {
    /// `NetworkAccessType`.
    #[prost(int32, tag = "1")]
    pub network_access_type: i32,
    /// Allowed CIDRs.
    #[prost(string, repeated, tag = "2")]
    pub allowed_cidrs: Vec<String>,
    /// Allowed domains.
    #[prost(string, repeated, tag = "3")]
    pub allowed_domains: Vec<String>,
}

/// `Sandbox`, the definition of a sandbox.
#[derive(Clone, PartialEq, prost::Message)]
pub struct SandboxDefinition {
    /// Entrypoint; empty keeps the image's `CMD`.
    #[prost(string, repeated, tag = "1")]
    pub entrypoint_args: Vec<String>,
    /// Mounts.
    #[prost(string, repeated, tag = "2")]
    pub mount_ids: Vec<String>,
    /// Image.
    #[prost(string, tag = "3")]
    pub image_id: String,
    /// Secrets.
    #[prost(string, repeated, tag = "4")]
    pub secret_ids: Vec<String>,
    /// Resources.
    #[prost(message, optional, tag = "5")]
    pub resources: Option<Resources>,
    /// Lifetime in seconds.
    #[prost(uint32, tag = "7")]
    pub timeout_secs: u32,
    /// Working directory.
    #[prost(string, optional, tag = "8")]
    pub workdir: Option<String>,
    /// Debug the runtime.
    #[prost(bool, tag = "10")]
    pub runtime_debug: bool,
    /// Ports to open (the `open_ports_oneof` member).
    #[prost(message, optional, tag = "20")]
    pub open_ports: Option<PortSpecs>,
    /// Outbound network.
    #[prost(message, optional, tag = "22")]
    pub network_access: Option<NetworkAccess>,
    /// Snapshots.
    #[prost(bool, tag = "24")]
    pub enable_snapshot: bool,
    /// Cloud provider.
    #[prost(string, tag = "26")]
    pub cloud_provider_str: String,
    /// Container runtime.
    #[prost(string, optional, tag = "28")]
    pub runtime: Option<String>,
    /// Verbose logs.
    #[prost(bool, tag = "29")]
    pub verbose: bool,
    /// Name.
    #[prost(string, optional, tag = "30")]
    pub name: Option<String>,
    /// Idle lifetime in seconds.
    #[prost(uint32, optional, tag = "33")]
    pub idle_timeout_secs: Option<u32>,
    /// `config["worker_id"]`, for internal debugging.
    #[prost(string, tag = "19")]
    pub worker_id: String,
    /// Custom domain.
    #[prost(string, tag = "36")]
    pub custom_domain: String,
    /// `MODAL_IDENTITY_TOKEN`.
    #[prost(bool, tag = "37")]
    pub include_oidc_identity_token: bool,
    /// Inbound CIDRs.
    #[prost(string, repeated, tag = "39")]
    pub inbound_cidr_allowlist: Vec<String>,
}

/// `SandboxTag`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct SandboxTag {
    /// Name.
    #[prost(string, tag = "1")]
    pub tag_name: String,
    /// Value.
    #[prost(string, tag = "2")]
    pub tag_value: String,
}

/// `SandboxCreateRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct SandboxCreateRequest {
    /// App.
    #[prost(string, tag = "1")]
    pub app_id: String,
    /// Definition.
    #[prost(message, optional, tag = "2")]
    pub definition: Option<SandboxDefinition>,
    /// Deprecated environment.
    #[prost(string, tag = "3")]
    pub environment_name: String,
    /// Tags.
    #[prost(message, repeated, tag = "4")]
    pub tags: Vec<SandboxTag>,
}

/// `SandboxCreateV2Request`, without ephemeral secrets and bucket
/// credentials.
#[derive(Clone, PartialEq, prost::Message)]
pub struct SandboxCreateV2Request {
    /// App.
    #[prost(string, tag = "1")]
    pub app_id: String,
    /// Definition.
    #[prost(message, optional, tag = "2")]
    pub definition: Option<SandboxDefinition>,
    /// Tags.
    #[prost(message, repeated, tag = "4")]
    pub tags: Vec<SandboxTag>,
}

/// `SandboxCreateV2Response`, without tunnels.
#[derive(Clone, PartialEq, prost::Message)]
pub struct SandboxCreateV2Response {
    /// Id.
    #[prost(string, tag = "1")]
    pub sandbox_id: String,
    /// Task, when already scheduled.
    #[prost(string, tag = "3")]
    pub task_id: String,
    /// Metadata.
    #[prost(message, optional, tag = "4")]
    pub metadata: Option<SandboxHandleMetadata>,
    /// `CommandRouterAccess` for the new task, when the server minted one.
    #[prost(message, optional, tag = "5")]
    pub command_router_access: Option<CommandRouterAccessResponse>,
}

/// `SandboxHandleMetadata`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct SandboxHandleMetadata {
    /// Result, once finished.
    #[prost(message, optional, tag = "1")]
    pub result: Option<GenericResult>,
    /// App.
    #[prost(string, tag = "2")]
    pub app_id: String,
}

/// `SandboxCreateResponse`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct SandboxCreateResponse {
    /// Id.
    #[prost(string, tag = "1")]
    pub sandbox_id: String,
    /// Metadata.
    #[prost(message, optional, tag = "2")]
    pub metadata: Option<SandboxHandleMetadata>,
}

/// `SandboxWaitRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct SandboxWaitRequest {
    /// Id.
    #[prost(string, tag = "1")]
    pub sandbox_id: String,
    /// Seconds the server waits; 0 to poll.
    #[prost(float, tag = "2")]
    pub timeout: f32,
}

/// `SandboxWaitResponse`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct SandboxWaitResponse {
    /// Result, once finished.
    #[prost(message, optional, tag = "1")]
    pub result: Option<GenericResult>,
    /// Metadata.
    #[prost(message, optional, tag = "2")]
    pub metadata: Option<SandboxHandleMetadata>,
}

/// `SandboxTerminateRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct SandboxTerminateRequest {
    /// Id.
    #[prost(string, tag = "1")]
    pub sandbox_id: String,
}

/// `SandboxTerminateResponse`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct SandboxTerminateResponse {
    /// Result of a sandbox that had already finished.
    #[prost(message, optional, tag = "1")]
    pub existing_result: Option<GenericResult>,
}

/// `SandboxGetTaskIdRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct SandboxGetTaskIdRequest {
    /// Id.
    #[prost(string, tag = "1")]
    pub sandbox_id: String,
    /// Seconds the server waits.
    #[prost(float, optional, tag = "2")]
    pub timeout: Option<f32>,
    /// Wait for the readiness probe.
    #[prost(bool, tag = "3")]
    pub wait_until_ready: bool,
}

/// `SandboxGetTaskIdResponse`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct SandboxGetTaskIdResponse {
    /// Task, once scheduled.
    #[prost(string, optional, tag = "1")]
    pub task_id: Option<String>,
    /// Result of a finished task.
    #[prost(message, optional, tag = "2")]
    pub task_result: Option<GenericResult>,
}

/// `TaskGetCommandRouterAccessRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct TaskGetCommandRouterAccessRequest {
    /// Task.
    #[prost(string, tag = "1")]
    pub task_id: String,
}

/// `TaskGetCommandRouterAccessResponse` (and the identical fields of
/// `SandboxGetCommandRouterAccessResponse`).
#[derive(Clone, PartialEq, prost::Message)]
pub struct CommandRouterAccessResponse {
    /// Bearer token for the router.
    #[prost(string, tag = "1")]
    pub jwt: String,
    /// URL of the router.
    #[prost(string, tag = "2")]
    pub url: String,
}

/// `SandboxGetCommandRouterAccessRequest.target`.
#[derive(Clone, PartialEq, prost::Oneof)]
pub enum RouterTarget {
    /// By sandbox.
    #[prost(string, tag = "1")]
    SandboxId(String),
    /// By task.
    #[prost(string, tag = "2")]
    TaskId(String),
}

/// `SandboxGetCommandRouterAccessRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct SandboxGetCommandRouterAccessRequest {
    /// Sandbox or task.
    #[prost(oneof = "RouterTarget", tags = "1, 2")]
    pub target: Option<RouterTarget>,
}

/// `AuthTokenGetRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct AuthTokenGetRequest {}

/// `AuthTokenGetResponse`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct AuthTokenGetResponse {
    /// JWT for V2 sandbox calls.
    #[prost(string, tag = "1")]
    pub token: String,
}

/// `TaskExecStartRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct TaskExecStartRequest {
    /// Task.
    #[prost(string, tag = "1")]
    pub task_id: String,
    /// Id chosen by the client.
    #[prost(string, tag = "2")]
    pub exec_id: String,
    /// Program and arguments.
    #[prost(string, repeated, tag = "3")]
    pub command_args: Vec<String>,
    /// `TaskExecStdoutConfig`.
    #[prost(int32, tag = "4")]
    pub stdout_config: i32,
    /// `TaskExecStderrConfig`.
    #[prost(int32, tag = "5")]
    pub stderr_config: i32,
    /// Time limit.
    #[prost(uint32, optional, tag = "6")]
    pub timeout_secs: Option<u32>,
    /// Working directory.
    #[prost(string, optional, tag = "7")]
    pub workdir: Option<String>,
    /// Secrets.
    #[prost(string, repeated, tag = "8")]
    pub secret_ids: Vec<String>,
    /// Debug the runtime.
    #[prost(bool, tag = "10")]
    pub runtime_debug: bool,
    /// Sidecar container, empty for the main one.
    #[prost(string, tag = "11")]
    pub container_id: String,
    /// Environment variables.
    #[prost(map = "string, string", tag = "12")]
    pub env: HashMap<String, String>,
}

/// `TaskExecStartResponse`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct TaskExecStartResponse {}

/// `TaskExecStdioReadRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct TaskExecStdioReadRequest {
    /// Task.
    #[prost(string, tag = "1")]
    pub task_id: String,
    /// Exec.
    #[prost(string, tag = "2")]
    pub exec_id: String,
    /// Bytes already read.
    #[prost(uint64, tag = "3")]
    pub offset: u64,
    /// [`FD_STDOUT`] or [`FD_STDERR`].
    #[prost(int32, tag = "4")]
    pub file_descriptor: i32,
}

/// `TaskExecStdioReadResponse`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct TaskExecStdioReadResponse {
    /// Output.
    #[prost(bytes = "vec", tag = "1")]
    pub data: Vec<u8>,
}

/// `TaskExecWaitRequest` (and `TaskExecPollRequest`, `TaskExecStdinStatusRequest`).
#[derive(Clone, PartialEq, prost::Message)]
pub struct TaskExecRef {
    /// Task.
    #[prost(string, tag = "1")]
    pub task_id: String,
    /// Exec.
    #[prost(string, tag = "2")]
    pub exec_id: String,
}

/// `exit_status` of `TaskExecWaitResponse` and `TaskExecPollResponse`.
#[derive(Clone, PartialEq, prost::Oneof)]
pub enum ExitStatus {
    /// Exit code.
    #[prost(int32, tag = "1")]
    Code(i32),
    /// Signal that ended the process.
    #[prost(int32, tag = "2")]
    Signal(i32),
}

/// `TaskExecWaitResponse` (and `TaskExecPollResponse`).
#[derive(Clone, PartialEq, prost::Message)]
pub struct TaskExecExit {
    /// Exit status, once finished.
    #[prost(oneof = "ExitStatus", tags = "1, 2")]
    pub exit_status: Option<ExitStatus>,
}

/// `TaskExecStdinWriteStreamStart`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct StdinWriteStreamStart {
    /// Task.
    #[prost(string, tag = "1")]
    pub task_id: String,
    /// Exec.
    #[prost(string, tag = "2")]
    pub exec_id: String,
    /// Offset of the first byte sent.
    #[prost(uint64, tag = "3")]
    pub offset: u64,
}

/// `TaskExecStdinWriteStreamEnd`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct StdinWriteStreamEnd {}

/// `payload` of `TaskExecStdinWriteStreamRequest`.
#[derive(Clone, PartialEq, prost::Oneof)]
pub enum StdinPayload {
    /// First message.
    #[prost(message, tag = "1")]
    Start(StdinWriteStreamStart),
    /// Data.
    #[prost(bytes = "vec", tag = "2")]
    Data(Vec<u8>),
    /// Closes stdin.
    #[prost(message, tag = "3")]
    End(StdinWriteStreamEnd),
}

/// `TaskExecStdinWriteStreamRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct StdinWriteStreamRequest {
    /// Start, data or end.
    #[prost(oneof = "StdinPayload", tags = "1, 2, 3")]
    pub payload: Option<StdinPayload>,
}

/// `TaskExecStdinWriteStreamResponse`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct StdinWriteStreamResponse {}

/// `TaskExecStdinStatusResponse`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct StdinStatusResponse {
    /// Bytes the process got.
    #[prost(uint64, tag = "1")]
    pub num_bytes_written: u64,
    /// Stdin is closed.
    #[prost(bool, tag = "2")]
    pub closed: bool,
}
