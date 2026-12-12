//! Installing a model wheel at run time, as `unstructured.nlp.tokenize`
//! (0.27.39) does when `spacy.load` does not find the model.

use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use langchain_core::{Error, Result};
use sha2::{Digest, Sha256};

use super::model::{package_data, spacy_models_dir};
use super::{SPACY_DEFAULT_MAX_LENGTH, SpacyPipeline};

/// `_DOWNLOAD_TIMEOUT_SECONDS`, the socket timeout.
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(120);

/// A pinned model wheel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpacyModelWheel<'a> {
    /// The package name, such as `en_core_web_sm`.
    pub name: &'a str,
    /// Where the wheel is downloaded from.
    pub url: &'a str,
    /// The SHA-256 of the wheel, in lower-case hex.
    pub sha256: &'a str,
}

fn failed(message: String) -> Error {
    Error::Config(message)
}

impl SpacyPipeline {
    /// `spacy.load(wheel.name, exclude=exclude)`, installing the wheel into
    /// [`spacy_models_dir`](super::spacy_models_dir) first when the model
    /// is missing. Installations are serialized between processes by
    /// a lock file in that folder. The call blocks during the download.
    ///
    /// # Errors
    /// When the wheel cannot be downloaded, has another hash or cannot be
    /// written, or when the installed model cannot be loaded.
    pub fn load_or_install(wheel: &SpacyModelWheel<'_>, exclude: &[&str]) -> Result<Self> {
        match Self::load_excluding(wheel.name, exclude) {
            Err(error) if super::is_spacy_os_error(&error) => {}
            loaded => return loaded,
        }
        let dir = spacy_models_dir()
            .ok_or_else(|| failed("no folder to install spaCy models into".to_owned()))?;
        load_or_install_in(&dir, wheel, exclude)
    }
}

fn load_installed(dir: &Path, name: &str, exclude: &[&str]) -> Result<SpacyPipeline> {
    let data = package_data(&dir.join(name))?
        .ok_or_else(|| failed(format!("{name} is not in {}", dir.display())))?;
    let (tokenizer, model) = super::model::load(&data, exclude)?;
    Ok(SpacyPipeline {
        tokenizer,
        sentencizer: None,
        model: Some(model),
        max_length: SPACY_DEFAULT_MAX_LENGTH,
    })
}

fn load_or_install_in(
    dir: &Path,
    wheel: &SpacyModelWheel<'_>,
    exclude: &[&str],
) -> Result<SpacyPipeline> {
    let name = wheel.name;
    let not_writable = |e: std::io::Error| {
        failed(format!(
            "Failed to install {name} to {}: {e}. Ensure the site-packages directory is writable, \
             or pre-install the model with: python -m spacy download {name}",
            dir.display()
        ))
    };
    std::fs::create_dir_all(dir).map_err(not_writable)?;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .append(true)
        .open(dir.join(format!("{name}.install.lock")))
        .map_err(not_writable)?;
    // Released when `lock` is dropped.
    lock.lock().map_err(not_writable)?;
    // Another process may have installed it while this one waited.
    if let Ok(nlp) = load_installed(dir, name, exclude) {
        return Ok(nlp);
    }
    tracing::info!("Downloading spaCy model {name} from {}", wheel.url);
    let bytes = download(wheel.url).map_err(|e| {
        failed(format!(
            "Failed to download spaCy model from {}: {e}. Check your network connection and try \
             again, or pre-install the model with: python -m spacy download {name}",
            wheel.url
        ))
    })?;
    let sha256: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    if sha256 != wheel.sha256 {
        return Err(failed(format!(
            "Hash mismatch for {name}: expected {}, got {sha256}",
            wheel.sha256
        )));
    }
    let staging = dir.join(format!(".{name}.staging"));
    let installed = unpack(&bytes, &staging).and_then(|()| move_all(&staging, dir));
    let _ = std::fs::remove_dir_all(&staging);
    installed.map_err(not_writable)?;
    tracing::info!("Installed {name}");
    load_installed(dir, name, exclude).map_err(|e| {
        failed(format!(
            "Installed {name} but spacy.load() still failed. Check site-packages permissions and \
             installation integrity. ({e})"
        ))
    })
}

/// Downloads on a thread of its own, so that it also works when the caller
/// is inside an async runtime.
fn download(url: &str) -> std::result::Result<Vec<u8>, String> {
    let url = url.to_owned();
    let thread = std::thread::Builder::new()
        .name("spacy-model-download".to_owned())
        .spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| e.to_string())?;
            runtime
                .block_on(async {
                    let client = reqwest::Client::builder()
                        .connect_timeout(DOWNLOAD_TIMEOUT)
                        .read_timeout(DOWNLOAD_TIMEOUT)
                        .build()?;
                    let response = client.get(url).send().await?.error_for_status()?;
                    Ok(response.bytes().await?.to_vec())
                })
                .map_err(|e: reqwest::Error| e.to_string())
        })
        .map_err(|e| e.to_string())?;
    thread.join().unwrap_or_else(|_| Err("the download thread failed".to_owned()))
}

/// Extracts the wheel into the new folder `staging`.
fn unpack(wheel: &[u8], staging: &Path) -> std::io::Result<()> {
    if staging.exists() {
        std::fs::remove_dir_all(staging)?;
    }
    std::fs::create_dir_all(staging)?;
    let mut archive = zip::ZipArchive::new(Cursor::new(wheel)).map_err(std::io::Error::other)?;
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index).map_err(std::io::Error::other)?;
        let path: PathBuf = entry
            .enclosed_name()
            .ok_or_else(|| std::io::Error::other(format!("unsafe path {:?}", entry.name())))?;
        let path = staging.join(path);
        if entry.is_dir() {
            std::fs::create_dir_all(&path)?;
            continue;
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut data = Vec::new();
        entry.read_to_end(&mut data)?;
        std::fs::File::create(&path)?.write_all(&data)?;
    }
    Ok(())
}

/// Moves what was extracted to `dir`, replacing the remnants of an earlier
/// installation that failed.
fn move_all(staging: &Path, dir: &Path) -> std::io::Result<()> {
    for item in std::fs::read_dir(staging)? {
        let item = item?;
        let target = dir.join(item.file_name());
        if target.is_dir() {
            std::fs::remove_dir_all(&target)?;
        } else if target.exists() {
            std::fs::remove_file(&target)?;
        }
        std::fs::rename(item.path(), target)?;
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::net::TcpListener;

    use super::*;

    const PACKAGE: &str =
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/spacy/en_test_model");

    fn add(zip: &mut zip::ZipWriter<Cursor<Vec<u8>>>, dir: &Path, prefix: &str) {
        for item in std::fs::read_dir(dir).unwrap() {
            let item = item.unwrap();
            let name = format!("{prefix}/{}", item.file_name().to_str().unwrap());
            if item.path().is_dir() {
                add(zip, &item.path(), &name);
            } else {
                zip.start_file(name, zip::write::SimpleFileOptions::default()).unwrap();
                zip.write_all(&std::fs::read(item.path()).unwrap()).unwrap();
            }
        }
    }

    /// Serves `body` to `requests` requests on the loopback interface.
    fn serve(body: Vec<u8>, requests: usize) -> (String, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/model.whl", listener.local_addr().unwrap());
        let thread = std::thread::spawn(move || {
            for _ in 0..requests {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = Vec::new();
                let mut buffer = [0u8; 1024];
                while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                    let n = stream.read(&mut buffer).unwrap();
                    request.extend_from_slice(&buffer[..n]);
                }
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                stream.write_all(head.as_bytes()).unwrap();
                stream.write_all(&body).unwrap();
            }
        });
        (url, thread)
    }

    #[test]
    fn installs_once_and_checks_the_hash() {
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        add(&mut zip, Path::new(PACKAGE), "en_test_model");
        let body = zip.finish().unwrap().into_inner();
        let sha256: String = Sha256::digest(&body).iter().map(|b| format!("{b:02x}")).collect();
        let (url, server) = serve(body, 2);
        let dir = std::env::temp_dir().join(format!("lc-spacy-install-{}", std::process::id()));
        // A remnant of a failed installation.
        std::fs::create_dir_all(dir.join("en_test_model").join("old")).unwrap();

        let wrong = SpacyModelWheel { name: "en_test_model", url: &url, sha256: "00" };
        let error = load_or_install_in(&dir, &wrong, &[]).unwrap_err().to_string();
        assert!(error.contains("Hash mismatch for en_test_model: expected 00"), "{error}");

        let wheel = SpacyModelWheel { sha256: &sha256, ..wrong };
        let nlp = load_or_install_in(&dir, &wheel, &[]).unwrap();
        assert_eq!(nlp.call("The cat ran.").unwrap().tags().unwrap().len(), 4);
        assert!(!dir.join("en_test_model").join("old").exists());
        server.join().unwrap();

        // Installed now: the closed server is not asked again.
        load_or_install_in(&dir, &wheel, &["parser"]).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
