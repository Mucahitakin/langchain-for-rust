//! The formats unstructured hands to other programs: pandoc, called as
//! pypandoc does, for EPUB, ODT, Org, reStructuredText and RTF, and the
//! `soffice` of LibreOffice for `.doc` and `.ppt`.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use langchain_core::{Error, Result};

use super::super::unstructured_elements::py_strip;
use super::Failure;

type Converted<T> = std::result::Result<T, Failure>;

/// `tempfile.TemporaryDirectory()`
pub(super) struct TemporaryDirectory(PathBuf);

impl TemporaryDirectory {
    pub(super) fn new() -> Result<Self> {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let base = std::env::temp_dir();
        for _ in 0..100 {
            let time = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |time| time.subsec_nanos());
            let count = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = base.join(format!("tmp{:x}{time:x}{count:x}", std::process::id()));
            #[cfg_attr(not(unix), allow(unused_mut))]
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(io_error(&error)),
            }
        }
        Err(Error::InvalidInput("FileExistsError: No usable temporary directory name found".into()))
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        if let Err(error) = std::fs::remove_dir_all(&self.0) {
            tracing::warn!("Could not remove {}: {error}", self.0.display());
        }
    }
}

fn io_error(error: &std::io::Error) -> Error {
    Error::InvalidInput(format!("OSError: {error}"))
}

/// Runs a program without a window and takes what it writes.
fn run(program: &OsStr, arguments: &[&OsStr]) -> std::io::Result<Output> {
    let mut command = Command::new(program);
    command.args(arguments).stdin(Stdio::null());
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut command, 0x0800_0000);
    command.output()
}

/// The pandoc in use.
struct Pandoc {
    path: PathBuf,
    version: Vec<u64>,
}

impl Pandoc {
    /// The version a program gives for itself.
    fn probe(path: PathBuf) -> Option<Self> {
        let output = run(path.as_os_str(), &["--version".as_ref()]).ok()?;
        if !output.status.success() {
            return None;
        }
        let text = String::from_utf8(output.stdout).ok()?;
        let version = text.lines().next()?.split_whitespace().find_map(|word| {
            let numbers: Option<Vec<u64>> = word
                .split('.')
                .map(|n| n.parse().ok().filter(|_| n.bytes().all(|b| b.is_ascii_digit())))
                .collect();
            numbers.filter(|numbers| numbers.len() > 1)
        })?;
        Some(Self { path, version })
    }

    /// `_ensure_pandoc_path`: the newest of the programs found, or the one
    /// `PYPANDOC_PANDOC` names.
    fn find() -> Option<Self> {
        let variable = |name| std::env::var_os(name).filter(|value| !value.is_empty());
        if let Some(path) = variable("PYPANDOC_PANDOC") {
            return Self::probe(path.into());
        }
        let mut paths = vec![PathBuf::from("pandoc")];
        if let Some(home) = std::env::home_dir() {
            if cfg!(windows) {
                paths.push(home.join("AppData\\Local\\Pandoc\\pandoc.exe"));
            } else if cfg!(target_os = "macos") {
                paths.push(home.join("Applications/pandoc/pandoc"));
            } else {
                paths.push(home.join("bin/pandoc"));
                paths.push(home.join(".bin/pandoc"));
            }
        }
        if cfg!(windows) {
            for folder in ["ProgramFiles", "ProgramFiles(x86)"] {
                paths.extend(variable(folder).map(|p| PathBuf::from(p).join("Pandoc\\pandoc.exe")));
            }
        }
        let mut best: Option<Self> = None;
        for found in paths.into_iter().filter_map(Self::probe) {
            let padded = |version: &[u64]| {
                let mut version = version.to_vec();
                version.resize(version.len().max(3), 0);
                version
            };
            if best.as_ref().is_none_or(|b| padded(&found.version) > padded(&b.version)) {
                best = Some(found);
            }
        }
        best
    }

    fn get() -> Option<&'static Self> {
        static PANDOC: OnceLock<Option<Pandoc>> = OnceLock::new();
        PANDOC.get_or_init(Self::find).as_ref()
    }

    /// `--list-input-formats`
    fn input_formats(&self) -> Result<Vec<String>> {
        let output = run(self.path.as_os_str(), &["--list-input-formats".as_ref()])
            .map_err(|error| io_error(&error))?;
        let text = String::from_utf8_lossy(&output.stdout);
        Ok(text.lines().map(|line| line.trim().to_owned()).collect())
    }

    /// `pypandoc.convert_file`, the error being that of its `RuntimeError`.
    fn convert(
        &self,
        source: &Path,
        from: &str,
        to: &str,
        target: Option<&Path>,
        sandbox: bool,
    ) -> Result<std::result::Result<String, String>> {
        let formats = self.input_formats()?;
        if !formats.iter().any(|format| format == from) {
            return Ok(Err(format!(
                "Invalid input format! Got \"{from}\" but expected one of these: {}",
                formats.join(", ")
            )));
        }
        let mut arguments = vec![format!("--from={from}").into(), format!("--to={to}").into()];
        arguments.push(source.as_os_str().to_owned());
        if let Some(target) = target {
            let mut output = std::ffi::OsString::from("--output=");
            output.push(target);
            arguments.push(output);
        }
        if sandbox {
            if self.version.as_slice() >= [2, 15].as_slice() {
                arguments.push("--sandbox".into());
            } else {
                tracing::warn!(
                    "Sandbox argument was used, but pandoc version is too low. Ignoring argument."
                );
            }
        }
        let arguments: Vec<&OsStr> = arguments.iter().map(AsRef::as_ref).collect();
        let output = run(self.path.as_os_str(), &arguments).map_err(|error| io_error(&error))?;
        let messages = String::from_utf8_lossy(&output.stderr);
        if !output.status.success() {
            return Ok(Err(format!(
                "Pandoc died with exitcode \"{}\" during conversion: {messages}",
                output.status.code().unwrap_or(-1)
            )));
        }
        if !messages.is_empty() {
            tracing::warn!("{messages}");
        }
        Ok(Ok(String::from_utf8_lossy(&output.stdout).into_owned()))
    }
}

/// The program, which the `pypandoc-binary` of unstructured's extras brings:
/// there is none only where the extra is not installed.
fn pandoc(function: &str, extra: &str) -> Converted<&'static Pandoc> {
    Pandoc::get().ok_or_else(|| {
        Failure::Skip(format!(
            "ImportError: {function}() is not available because one or more dependencies are not \
             installed. Use: pip install \"unstructured[{extra}]\" (including quotes) to install \
             the required dependencies (no pandoc was found: install it and add it to your PATH)"
        ))
    })
}

/// `convert_file_to_html_text_using_pandoc`
pub(super) fn to_html(data: &[u8], format: &str) -> Converted<String> {
    let pandoc = pandoc(&format!("partition_{format}"), format)?;
    let directory = TemporaryDirectory::new()?;
    let source = directory.path().join(format!("tmp_file.{format}"));
    std::fs::write(&source, data).map_err(|error| io_error(&error))?;
    let error = match pandoc.convert(&source, format, "html", None, true)? {
        Ok(html) => return Ok(html),
        Err(error) => error,
    };
    if format == "epub"
        && (["Couldn't extract ePub file", "No entry on path"].iter().any(|m| error.contains(m))
            || ["exitcode 64", "exitcode \"64\"", "exitcode '64'"]
                .iter()
                .any(|m| error.contains(m)))
    {
        let message = format!("UnprocessableEntityError: Invalid EPUB file: {error}");
        return Err(Error::Parse(message).into());
    }
    let version = pandoc.version.iter().map(u64::to_string).collect::<Vec<_>>().join(".");
    let more = if format == "rtf" && !pandoc.input_formats()?.iter().any(|f| f == "rtf") {
        "Support for RTF files is not available in the current pandoc installation. It was \
         introduced in pandoc 2.14.2.\nReference: \
         https://pandoc.org/releases.html#pandoc-2.14.2-2021-08-21"
    } else {
        ""
    };
    Err(Error::InvalidInput(format!(
        "RuntimeError: {error}\n\n{more}\n\nCurrent version of pandoc: {version}\nMake sure you \
         have the right version installed in your system. Please follow the pandoc installation \
         instructions in README.md to install the right version."
    ))
    .into())
}

/// `_convert_odt_to_docx`: the document at `document.docx` in a directory.
pub(super) fn odt_to_docx(data: &[u8], directory: &Path) -> Converted<PathBuf> {
    let pandoc = pandoc("partition_odt", "odt")?;
    let source = directory.join("document.odt");
    std::fs::write(&source, data).map_err(|error| io_error(&error))?;
    let target = directory.join("document.docx");
    let mut converted = pandoc.convert(&source, "odt", "docx", Some(&target), true)?;
    let unprotected =
        std::env::var("ALLOW_PANDOC_NO_SANDBOX").is_ok_and(|value| value.to_lowercase() == "true");
    if converted.is_err() && unprotected {
        converted = pandoc.convert(&source, "odt", "docx", Some(&target), false)?;
    }
    match converted {
        Ok(_) => Ok(target),
        Err(error) => Err(Error::InvalidInput(format!("RuntimeError: {error}")).into()),
    }
}

/// `_is_soffice_running`
fn is_soffice_running() -> bool {
    let output = if cfg!(windows) {
        run("tasklist".as_ref(), &["/FO", "CSV", "/NH"].map(OsStr::new))
    } else {
        run("ps".as_ref(), &["-A", "-o", "comm="].map(OsStr::new))
    };
    output.is_ok_and(|output| {
        String::from_utf8_lossy(&output.stdout).to_lowercase().contains("soffice")
    })
}

/// `convert_office_doc`, which only logs when the program fails.
pub(super) fn office(source: &Path, directory: &Path, format: &str) -> Converted<()> {
    let convert = || -> Converted<(Output, String)> {
        let arguments: [&OsStr; 6] = [
            "--headless".as_ref(),
            "--convert-to".as_ref(),
            format.as_ref(),
            "--outdir".as_ref(),
            directory.as_os_str(),
            source.as_os_str(),
        ];
        let output = run("soffice".as_ref(), &arguments).map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                Failure::Skip(
                    "FileNotFoundError: soffice command was not found. Please install \
                     libreoffice\non your system and try again.\n\n\
                     - Install instructions: https://www.libreoffice.org/get-help/install-howto/\n\
                     - Mac: https://formulae.brew.sh/cask/libreoffice\n\
                     - Debian: https://wiki.debian.org/LibreOffice"
                        .into(),
                )
            } else {
                io_error(&error).into()
            }
        })?;
        let message = py_strip(&String::from_utf8_lossy(&output.stdout)).to_owned();
        Ok((output, message))
    };
    let (mut output, mut message) = convert()?;
    // -- nothing on the standard output means another soffice was in the way --
    for _ in 0..100 {
        if !message.is_empty() {
            break;
        }
        if is_soffice_running() {
            std::thread::sleep(Duration::from_millis(100));
        } else {
            (output, message) = convert()?;
        }
    }
    tracing::info!("{message}");
    if !output.status.success() || message.is_empty() {
        tracing::error!(
            "soffice failed to convert to format {format} with code {}: {}",
            output.status.code().unwrap_or(-1),
            py_strip(&String::from_utf8_lossy(&output.stderr))
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporary_directories_go_away() {
        let directory = TemporaryDirectory::new().unwrap();
        let path = directory.path().to_owned();
        std::fs::write(path.join("file"), b"x").unwrap();
        assert_ne!(TemporaryDirectory::new().unwrap().path(), path);
        drop(directory);
        assert!(!path.exists());
    }
}
