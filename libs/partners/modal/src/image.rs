//! The default sandbox image, `modal.Image.debian_slim()`: the Dockerfile
//! commands of each image builder version, and its build through
//! `ImageGetOrCreate` and `ImageJoinStreaming`.

use crate::client::{ModalClient, Retry};
use crate::config::py_repr;
use crate::error::{ModalError, ModalResult};
use crate::proto::{self, generic_status};

/// Python series of the default image. The Python client uses the series
/// of its own interpreter (`Image.debian_slim()` with no `python_version`);
/// this crate pins 3.13, which every builder version from 2024.10 on
/// supports. With builder 2025.06 (and `PREVIEW`) it resolves to 3.13.3.
pub const DEFAULT_PYTHON_VERSION: &str = "3.13";

/// Image builder versions this client supports (`ImageBuilderVersion`).
pub const BUILDER_VERSIONS: [&str; 5] = ["2023.12", "2024.04", "2024.10", "2025.06", "PREVIEW"];

/// Where the Modal requirements are copied in older images.
const CONTAINER_REQUIREMENTS_PATH: &str = "/modal_requirements.txt";

/// `SUPPORTED_PYTHON_SERIES`.
fn supported_series(version: &str) -> &'static [&'static str] {
    match version {
        "PREVIEW" | "2025.06" => &["3.10", "3.11", "3.12", "3.13", "3.14", "3.14t"],
        "2024.10" => &["3.10", "3.11", "3.12", "3.13"],
        _ => &["3.10", "3.11", "3.12"],
    }
}

/// `base-images.json`: `(debian, python versions, package tools)`.
fn base_images(version: &str) -> (&'static str, &'static [&'static str], &'static str) {
    match version {
        "PREVIEW" | "2025.06" => (
            "bookworm",
            &["3.9.22", "3.10.17", "3.11.12", "3.12.10", "3.13.3", "3.14.2"],
            "pip wheel uv",
        ),
        "2024.10" => {
            ("bookworm", &["3.9.20", "3.10.15", "3.11.10", "3.12.6", "3.13.0"], "pip wheel uv")
        }
        "2024.04" => ("bookworm", &["3.9.19", "3.10.14", "3.11.8", "3.12.2"], "pip wheel uv"),
        _ => ("bullseye", &["3.9.15", "3.10.8", "3.11.0", "3.12.1"], "pip"),
    }
}

/// The container requirements of builder versions up to 2024.10
/// (`modal/builder/<version>.txt` of the Python client).
fn requirements(version: &str, python_version: &str) -> &'static str {
    match version {
        "2024.10" => include_str!("../builder/2024.10.txt"),
        "2024.04" => include_str!("../builder/2024.04.txt"),
        _ if python_version.starts_with("3.12") => include_str!("../builder/2023.12.312.txt"),
        _ => include_str!("../builder/2023.12.txt"),
    }
}

/// `_validate_python_version` for `Image.debian_slim`.
fn validate_python_version(python_version: &str, builder_version: &str) -> ModalResult<String> {
    let invalid = |message: String| ModalError::new("InvalidError", message);
    let valid = {
        let core = python_version.strip_suffix('t').unwrap_or(python_version);
        let core = match core.find("rc") {
            Some(i) if core[i + 2..].chars().all(|c| c.is_ascii_digit()) => &core[..i],
            _ => core,
        };
        let parts: Vec<&str> = core.split('.').collect();
        parts.first() == Some(&"3")
            && (2..=3).contains(&parts.len())
            && parts[1..]
                .iter()
                .all(|p| (1..=2).contains(&p.len()) && p.chars().all(|c| c.is_ascii_digit()))
    };
    if !valid {
        return Err(invalid(format!("Invalid Python version: {}", py_repr(python_version))));
    }
    if python_version.ends_with('t') {
        return Err(invalid("Free threaded Python is not supported with Image.debian_slim".into()));
    }
    let components: Vec<&str> = python_version.split('.').collect();
    let series = format!("{}.{}", components[0], components[1]);
    let supported = supported_series(builder_version);
    if !supported.contains(&series.as_str()) {
        let list = supported.iter().map(|s| py_repr(s)).collect::<Vec<_>>().join(", ");
        return Err(invalid(format!(
            "Unsupported Python version: {}. When using the {} Image builder, Modal supports the \
             following series: [{list}].",
            py_repr(python_version),
            py_repr(builder_version)
        )));
    }
    Ok(python_version.to_owned())
}

/// `_dockerhub_python_version`: a full version for a series.
fn dockerhub_python_version(builder_version: &str, python_version: &str) -> ModalResult<String> {
    let python_version = validate_python_version(python_version, builder_version)?;
    let components: Vec<&str> = python_version.split('.').collect();
    if components.len() > 2 {
        return Ok(python_version);
    }
    let series = format!("{}.{}", components[0], components[1]);
    let (_, versions, _) = base_images(builder_version);
    versions
        .iter()
        .find(|v| v.rsplit_once('.').is_some_and(|(s, _)| s == series))
        .map(|v| (*v).to_owned())
        .ok_or_else(|| ModalError::new("KeyError", py_repr(&series)))
}

/// `_get_modal_requirements_command`.
fn requirements_command(version: &str) -> String {
    let prefix = match version {
        "2023.12" => "pip install",
        "2024.04" => "pip install --no-cache --no-deps",
        _ => "uv pip install --system --compile-bytecode --no-cache --no-deps",
    };
    format!("{prefix} -r {CONTAINER_REQUIREMENTS_PATH}")
}

/// Files of a Docker build context: path and content.
pub type ContextFiles = Vec<(String, Vec<u8>)>;

/// The Dockerfile of `Image.debian_slim(python_version)` for a builder
/// version, and its context files.
pub fn debian_slim_dockerfile(
    builder_version: &str,
    python_version: &str,
) -> ModalResult<(Vec<String>, ContextFiles)> {
    // Python compares the versions as strings; "PREVIEW" sorts after dates.
    let old = builder_version <= "2024.10";
    let full_python_version = dockerhub_python_version(builder_version, python_version)?;
    let (debian, _, package_tools) = base_images(builder_version);
    let mut context_files = Vec::new();
    if old {
        context_files.push((
            CONTAINER_REQUIREMENTS_PATH.to_owned(),
            requirements(builder_version, python_version).as_bytes().to_vec(),
        ));
    }
    let mut commands = vec![format!("FROM python:{full_python_version}-slim-{debian}")];
    if old {
        commands.push(format!("COPY {CONTAINER_REQUIREMENTS_PATH} {CONTAINER_REQUIREMENTS_PATH}"));
    }
    commands.extend([
        "RUN apt-get update".to_owned(),
        "RUN apt-get install -y gcc gfortran build-essential".to_owned(),
        format!("RUN pip install --upgrade {package_tools}"),
    ]);
    if old {
        commands.push(format!("RUN {}", requirements_command(builder_version)));
    }
    commands.push(
        "RUN echo 'debconf debconf/frontend select Noninteractive' | debconf-set-selections"
            .to_owned(),
    );
    if old && builder_version > "2023.12" {
        commands.push(format!("RUN rm {CONTAINER_REQUIREMENTS_PATH}"));
    }
    if !old {
        commands.push(format!("CMD [\"sleep\", \"{}\"]", 48 * 3600));
    }
    Ok((commands, context_files))
}

/// `_get_image_builder_version`: the local override, else the server's.
fn image_builder_version(client: &ModalClient, server_version: &str) -> ModalResult<String> {
    let local = client.config().get("image_builder_version").filter(|v| !v.is_empty());
    let (version, source) = match &local {
        Some(version) => {
            let source = if client.config().env("MODAL_IMAGE_BUILDER_VERSION").is_some() {
                " (based on your `MODAL_IMAGE_BUILDER_VERSION` environment variable)".to_owned()
            } else {
                format!(
                    " (based on your local config file at `{}`)",
                    client.config().path().display()
                )
            };
            (version.clone(), source)
        }
        None => (server_version.to_owned(), String::new()),
    };
    if BUILDER_VERSIONS.contains(&version.as_str()) {
        return Ok(version);
    }
    let suggestion = if local.is_some() {
        "or remove your local configuration"
    } else if version.as_str() < BUILDER_VERSIONS[0] {
        "your image builder version using the Modal dashboard"
    } else {
        "your client library (pip install --upgrade modal)"
    };
    let suggested = BUILDER_VERSIONS[..4].iter().map(|v| py_repr(v)).collect::<Vec<_>>().join(", ");
    Err(ModalError::new(
        "VersionError",
        format!(
            "This version of the modal client supports the following image builder versions: \
             {{{suggested}}}.\n\nYou are using {}{source}. Please update {suggestion}.",
            py_repr(&version)
        ),
    ))
}

/// Builds (or finds) the default image for `app_id` and returns its id; it
/// is cached on the client, as the Python client hydrates `_default_image`
/// once.
pub(crate) async fn default_image(client: &ModalClient, app_id: &str) -> ModalResult<String> {
    let mut cached = client.default_image().lock().await;
    if let Some(id) = cached.as_ref() {
        return Ok(id.clone());
    }
    let id = load_debian_slim(client, app_id, DEFAULT_PYTHON_VERSION).await?;
    *cached = Some(id.clone());
    Ok(id)
}

async fn load_debian_slim(
    client: &ModalClient,
    app_id: &str,
    python_version: &str,
) -> ModalResult<String> {
    let environment = client.config().environment();
    let server_version = client.environment_builder_version(&environment).await?;
    let builder_version = image_builder_version(client, &server_version)?;
    let (commands, context_files) = debian_slim_dockerfile(&builder_version, python_version)?;
    let config = client.config();
    let image = proto::Image {
        dockerfile_commands: commands,
        context_files: context_files
            .into_iter()
            .map(|(filename, data)| proto::ImageContextFile { filename, data })
            .collect(),
        secret_ids: Vec::new(),
        context_mount_id: String::new(),
        gpu_config: Some(proto::GpuConfig::default()),
        image_registry_config: Some(proto::ImageRegistryConfig::default()),
        runtime: config.get("function_runtime"),
        runtime_debug: config.flag("function_runtime_debug"),
        build_args: Default::default(),
    };
    let request = proto::ImageGetOrCreateRequest {
        image: Some(image),
        app_id: app_id.to_owned(),
        existing_image_id: String::new(),
        build_function_id: String::new(),
        force_build: config.flag("force_build"),
        namespace: proto::DEPLOYMENT_NAMESPACE_GLOBAL,
        builder_version,
        allow_global_deployment: config.env("MODAL_IMAGE_ALLOW_GLOBAL_DEPLOYMENT").as_deref()
            == Some("1"),
        ignore_cache: config.flag("ignore_cache"),
    };
    let response: proto::ImageGetOrCreateResponse = client
        .unary(
            "/modal.client.ModalClient/ImageGetOrCreate",
            request,
            Some(Retry::default()),
            vec![],
        )
        .await?;
    let image_id = response.image_id;
    let result = match response.result.filter(|r| r.status != generic_status::UNSPECIFIED) {
        Some(result) => result,
        None => {
            tracing::debug!("Waiting for image {image_id}");
            await_build(client, &image_id).await?
        }
    };
    let build_error = |message: String| ModalError::new("ImageBuildError", message);
    match result.status {
        generic_status::SUCCESS => Ok(image_id),
        generic_status::FAILURE | generic_status::MEMORY_MANAGER_EVICTION => {
            Err(build_error(if result.exception.is_empty() {
                format!(
                    "Image build for {image_id} failed.\nView the build logs:\n  modal image logs {image_id}"
                )
            } else {
                format!(
                    "Image build for {image_id} failed with the exception:\n{}",
                    result.exception
                )
            }))
        }
        generic_status::TERMINATED => Err(build_error(if result.exception.is_empty() {
            format!(
                "Image build for {image_id} terminated due to external shut-down. Please try again."
            )
        } else {
            format!(
                "Image build for {image_id} terminated due to external shut-down with the \
                 exception:\n{}",
                result.exception
            )
        })),
        generic_status::TIMEOUT => Err(build_error(format!(
            "Image build for {image_id} timed out. Please try again with a larger `timeout` parameter."
        ))),
        other => Err(build_error(format!("Unknown status {other}!"))),
    }
}

/// `_image_await_build_result`: follows the build until it has a result,
/// retrying the stream up to three times on server errors.
async fn await_build(client: &ModalClient, image_id: &str) -> ModalResult<proto::GenericResult> {
    let mut last_entry_id = String::new();
    let mut result: Option<proto::GenericResult> = None;
    let mut retries = 0;
    while result.is_none() {
        let joined: ModalResult<()> = async {
            let request = proto::ImageJoinStreamingRequest {
                image_id: image_id.to_owned(),
                timeout: 55.0,
                last_entry_id: last_entry_id.clone(),
                include_logs_for_finished: false,
            };
            let mut stream = client
                .server_stream::<_, proto::ImageJoinStreamingResponse>(
                    "/modal.client.ModalClient/ImageJoinStreaming",
                    request,
                )
                .await?;
            while let Some(response) =
                stream.message().await.map_err(|status| crate::error::from_status(&status))?
            {
                if !response.entry_id.is_empty() {
                    last_entry_id = response.entry_id;
                }
                if let Some(r) = response.result.filter(|r| r.status != generic_status::UNSPECIFIED)
                {
                    result = Some(r);
                }
            }
            Ok(())
        }
        .await;
        if let Err(error) = joined {
            if !matches!(error.kind, "ServiceError" | "InternalError") {
                return Err(error);
            }
            retries += 1;
            if retries >= 3 {
                return Err(error);
            }
        }
    }
    result.ok_or_else(|| ModalError::new("ImageBuildError", "no result"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_the_2025_06_dockerfile() -> ModalResult<()> {
        let (commands, files) = debian_slim_dockerfile("2025.06", DEFAULT_PYTHON_VERSION)?;
        assert_eq!(
            commands,
            [
                "FROM python:3.13.3-slim-bookworm",
                "RUN apt-get update",
                "RUN apt-get install -y gcc gfortran build-essential",
                "RUN pip install --upgrade pip wheel uv",
                "RUN echo 'debconf debconf/frontend select Noninteractive' | debconf-set-selections",
                "CMD [\"sleep\", \"172800\"]",
            ]
        );
        assert!(files.is_empty());
        Ok(())
    }

    #[test]
    fn builds_older_dockerfiles_with_requirements() -> ModalResult<()> {
        let (commands, files) = debian_slim_dockerfile("2024.10", "3.13")?;
        assert_eq!(
            commands,
            [
                "FROM python:3.13.0-slim-bookworm",
                "COPY /modal_requirements.txt /modal_requirements.txt",
                "RUN apt-get update",
                "RUN apt-get install -y gcc gfortran build-essential",
                "RUN pip install --upgrade pip wheel uv",
                "RUN uv pip install --system --compile-bytecode --no-cache --no-deps -r \
                 /modal_requirements.txt",
                "RUN echo 'debconf debconf/frontend select Noninteractive' | debconf-set-selections",
                "RUN rm /modal_requirements.txt",
            ]
        );
        assert_eq!(files[0].0, "/modal_requirements.txt");
        assert!(String::from_utf8_lossy(&files[0].1).contains("grpclib==0.4.7"));
        let (commands, _) = debian_slim_dockerfile("2023.12", "3.11")?;
        assert_eq!(commands[0], "FROM python:3.11.0-slim-bullseye");
        assert_eq!(commands[5], "RUN pip install -r /modal_requirements.txt");
        assert!(!commands.iter().any(|c| c.starts_with("RUN rm")));
        let error = debian_slim_dockerfile("2024.04", "3.13").err();
        assert_eq!(
            error.map(|e| e.message),
            Some(
                "Unsupported Python version: '3.13'. When using the '2024.04' Image builder, \
                 Modal supports the following series: ['3.10', '3.11', '3.12']."
                    .to_owned()
            )
        );
        Ok(())
    }
}
