//! `KonlpyTextSplitter`: Korean sentences found by Kkma, through the
//! KoNLPy installed by the user.
//!
//! Kkma is a Java library. As KoNLPy does with JPype, this starts a Java
//! virtual machine inside the process (through the `jni` crate) and calls
//! `kr.lucypark.kkma.KkmaInterface`, the class KoNLPy ships for it, on the
//! same jars. Nothing of either is bundled or downloaded: `pip install
//! konlpy` and a Java runtime are needed, as in Python, but not JPype or a
//! Python interpreter. KoNLPy is licensed under the GPL, version 3 or later,
//! and Kkma under the GPL, version 2 or later; check what that means for a
//! program that runs them in its process before distributing one.
//!
//! The package is looked up as Python's `import konlpy` would find it: in
//! `PYTHONPATH`, the site-packages of the active virtual or conda
//! environment and of the `python` on `PATH`, and the user site-packages.
//! [`KonlpyTextSplitter::with_package`] names its folder instead. The JVM is
//! the one JPype's `getDefaultJVMPath` finds: the one of `JAVA_HOME`, else
//! the default one of the registry (Windows), of `/usr/bin/java` or of the
//! usual folders.
//!
//! A process has one JVM, kept until it exits. When `jni` already runs one,
//! it is used, as KoNLPy uses the one JPype runs; otherwise it starts with
//! KoNLPy's options (`-Dfile.encoding=UTF8 -ea -Xmx1024m`). `KkmaInterface`
//! discards what the JVM prints to `System.out` from then on.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use jni::objects::{JClass, JClassLoader, JList, JObject, JString, JValue};
use jni::refs::Global;
use jni::{Env, InitArgsBuilder, JavaVM, jni_sig, jni_str};
use langchain_core::{Error, Result};

use crate::base::{SplitterConfig, TextSplitter};
use crate::py_str;

/// Splits Korean text into sentences with KoNLPy's Kkma and merges them into
/// chunks. Python `KonlpyTextSplitter`.
///
/// ```no_run
/// # fn demo() -> langchain_core::Result<()> {
/// use langchain_text_splitters::{KonlpyTextSplitter, SplitterConfig, TextSplitter};
///
/// let splitter = KonlpyTextSplitter::new(SplitterConfig::new(200, 0)?, "\n\n")?;
/// let chunks = splitter.split_text("그래도 계속 공부합니다. 재밌으니까!")?;
/// # Ok(())
/// # }
/// ```
pub struct KonlpyTextSplitter {
    config: SplitterConfig,
    separator: String,
    kkma: Kkma,
}

impl fmt::Debug for KonlpyTextSplitter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KonlpyTextSplitter")
            .field("config", &self.config)
            .field("separator", &self.separator)
            .finish_non_exhaustive()
    }
}

impl KonlpyTextSplitter {
    /// `KonlpyTextSplitter(separator, **kwargs)`; Python's default separator
    /// is `"\n\n"`. Starts the JVM if none runs yet.
    ///
    /// # Errors
    /// Python's "Konlpy is not installed" when the package is not found, and
    /// JPype's errors when there is no usable JVM.
    pub fn new(config: SplitterConfig, separator: impl Into<String>) -> Result<Self> {
        let package = package_dirs()
            .into_iter()
            .map(|dir| dir.join("konlpy"))
            .find(|dir| is_package(dir))
            .ok_or_else(not_installed)?;
        Self::with_package(config, separator, &package)
    }

    /// [`KonlpyTextSplitter::new`] with the `konlpy` package folder (the one
    /// holding `__init__.py` and `java`) given instead of looked up.
    ///
    /// # Errors
    /// As [`KonlpyTextSplitter::new`].
    pub fn with_package(
        config: SplitterConfig,
        separator: impl Into<String>,
        package: &Path,
    ) -> Result<Self> {
        if !is_package(package) {
            return Err(not_installed());
        }
        Ok(Self { config, separator: separator.into(), kkma: Kkma::new(package)? })
    }
}

impl TextSplitter for KonlpyTextSplitter {
    fn split_text(&self, text: &str) -> Result<Vec<String>> {
        let splits = self.kkma.sentences(text)?;
        self.config.merge_splits(&splits, &self.separator)
    }

    fn config(&self) -> &SplitterConfig {
        &self.config
    }
}

/// `konlpy.tag.Kkma`.
struct Kkma {
    vm: JavaVM,
    /// `self.jki`, a `KkmaInterface`.
    interface: Global<JObject<'static>>,
}

type Class = Arc<Global<JClass<'static>>>;

/// The `KkmaInterface` class of each KoNLPy folder: Kkma keeps its
/// dictionaries in static fields, so a folder must be loaded once.
static CLASSES: Mutex<BTreeMap<PathBuf, Class>> = Mutex::new(BTreeMap::new());

impl Kkma {
    fn new(package: &Path) -> Result<Self> {
        let package = real_path(package);
        // Held while the JVM starts, so that only one is started.
        let mut classes = CLASSES.lock().unwrap_or_else(PoisonError::into_inner);
        let vm = java_vm()?;
        let class = match classes.get(&package) {
            Some(class) => Arc::clone(class),
            None => {
                let paths = class_path(&package)?;
                let class = vm
                    .attach_current_thread(|env| load_interface(env, &paths))
                    .map_err(java_error)?;
                let class = Arc::new(class);
                classes.insert(package, Arc::clone(&class));
                class
            }
        };
        let interface = vm
            .attach_current_thread(|env| {
                let interface = env.new_object(&**class, jni_sig!("()V"), &[])?;
                env.new_global_ref(interface)
            })
            .map_err(java_error)?;
        Ok(Self { vm, interface })
    }

    /// `Kkma.sentences`.
    fn sentences(&self, phrase: &str) -> Result<Vec<String>> {
        self.vm
            .attach_current_thread(|env| {
                let phrase = env.new_string(py_str::strip(phrase))?;
                let sentences = env
                    .call_method(
                        &self.interface,
                        jni_str!("morphAnalyzer"),
                        jni_sig!("(Ljava/lang/String;)Ljava/util/List;"),
                        &[JValue::Object(&phrase)],
                    )?
                    .l()?;
                // What `morphAnalyzer` returns for an empty text.
                if sentences.is_null() {
                    return Ok(Vec::new());
                }
                let sentences = env.cast_local::<JList>(sentences)?;
                (0..sentences.size(env)?)
                    .map(|i| env.with_local_frame(8, |env| sentence(env, &sentences, i)))
                    .collect()
            })
            .map_err(java_error)
    }
}

/// `sentences.get(i).getSentence()`.
fn sentence(env: &mut Env<'_>, sentences: &JList<'_>, i: i32) -> jni::errors::Result<String> {
    let item = env
        .call_method(
            sentences,
            jni_str!("get"),
            jni_sig!("(I)Ljava/lang/Object;"),
            &[JValue::Int(i)],
        )?
        .l()?;
    let text = env
        .call_method(&item, jni_str!("getSentence"), jni_sig!("()Ljava/lang/String;"), &[])?
        .l()?;
    env.cast_local::<JString>(text)?.try_to_string(env)
}

/// `KkmaInterface`, loaded from `paths` by a class loader of its own. A
/// `java.class.path` option would be read in the platform's encoding, which
/// not every path can be written in.
fn load_interface(
    env: &mut Env<'_>,
    paths: &[String],
) -> jni::errors::Result<Global<JClass<'static>>> {
    let length = i32::try_from(paths.len()).unwrap_or(i32::MAX);
    let urls = env.new_object_array(length, jni_str!("java/net/URL"), JObject::null())?;
    for (i, path) in paths.iter().enumerate() {
        let path = env.new_string(path)?;
        let file = env.new_object(
            jni_str!("java/io/File"),
            jni_sig!("(Ljava/lang/String;)V"),
            &[JValue::Object(&path)],
        )?;
        let uri =
            env.call_method(&file, jni_str!("toURI"), jni_sig!("()Ljava/net/URI;"), &[])?.l()?;
        let url =
            env.call_method(&uri, jni_str!("toURL"), jni_sig!("()Ljava/net/URL;"), &[])?.l()?;
        urls.set_element(env, i, &url)?;
    }
    let loader = env.new_object(
        jni_str!("java/net/URLClassLoader"),
        jni_sig!("([Ljava/net/URL;)V"),
        &[JValue::Object(&urls)],
    )?;
    let loader = env.cast_local::<JClassLoader>(loader)?;
    let name = env.new_string("kr.lucypark.kkma.KkmaInterface")?;
    let class = loader.load_class(env, &name)?;
    env.new_global_ref(class)
}

/// The running JVM, or a new one. `konlpy.jvm.init_jvm` with its defaults.
fn java_vm() -> Result<JavaVM> {
    if let Ok(vm) = JavaVM::singleton() {
        return Ok(vm);
    }
    let path = Finder::host().jvm_path()?;
    let options = InitArgsBuilder::new()
        .option("-Dfile.encoding=UTF8")
        .option("-ea")
        .option("-Xmx1024m")
        .build()
        .map_err(|e| Error::Config(e.to_string()))?;
    JavaVM::with_libjvm(options, || Ok(path)).map_err(|e| Error::Config(e.to_string()))
}

/// A Java exception as JPype words it, or the error of the call.
fn java_error(error: jni::errors::Error) -> Error {
    match error {
        jni::errors::Error::CaughtJavaException { name, msg, .. } => {
            Error::Value(format!("{name}: {msg}"))
        }
        other => Error::Value(other.to_string()),
    }
}

/// Python's `ImportError`.
fn not_installed() -> Error {
    Error::Config(
        "Konlpy is not installed, please install it with `pip install konlpy`.".to_owned(),
    )
}

fn is_package(dir: &Path) -> bool {
    dir.join("__init__.py").is_file()
}

/// The class path of `init_jvm`: the `java` folder, its `bin` and its jars.
fn class_path(package: &Path) -> Result<Vec<String>> {
    let java = package.join("java");
    let mut jars: Vec<PathBuf> = std::fs::read_dir(&java)
        .map_err(|e| Error::Config(format!("{}: {e}", java.display())))?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "jar"))
        .collect();
    jars.sort();
    let bin = java.join("bin");
    [java, bin]
        .into_iter()
        .chain(jars)
        .map(|path| {
            path.into_os_string().into_string().map_err(|path| {
                Error::Config(format!("the path {} is not Unicode", path.display()))
            })
        })
        .collect()
}

/// The folders Python would have on `sys.path`, as far as they can be known
/// without running it.
fn package_dirs() -> Vec<PathBuf> {
    let var = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty());
    let list = |name: &str| -> Vec<PathBuf> {
        var(name)
            .map(|v| std::env::split_paths(&v).filter(|p| !p.as_os_str().is_empty()).collect())
            .unwrap_or_default()
    };
    let mut dirs = list("PYTHONPATH");
    for name in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        dirs.extend(var(name).into_iter().flat_map(|prefix| site_packages(Path::new(&prefix))));
    }
    for dir in list("PATH") {
        if ["python.exe", "python3", "python"].iter().any(|exe| dir.join(exe).is_file()) {
            dirs.extend(site_packages(&dir));
            dirs.extend(dir.parent().into_iter().flat_map(site_packages));
        }
    }
    if cfg!(windows) {
        let versions = var("APPDATA").map(|dir| subdirs(&Path::new(&dir).join("Python")));
        dirs.extend(versions.into_iter().flatten().map(|dir| dir.join("site-packages")));
    } else if let Some(home) = var("HOME") {
        dirs.extend(site_packages(&Path::new(&home).join(".local")));
    }
    dirs
}

/// The site-packages folders of a Python prefix.
fn site_packages(prefix: &Path) -> Vec<PathBuf> {
    if cfg!(windows) {
        return vec![prefix.join("Lib").join("site-packages")];
    }
    ["lib", "lib64"]
        .iter()
        .flat_map(|lib| subdirs(&prefix.join(lib)))
        .flat_map(|dir| [dir.join("site-packages"), dir.join("dist-packages")])
        .collect()
}

/// The `python3*` folders of `dir`, last name first.
fn subdirs(dir: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = entries(dir)
        .into_iter()
        .filter(|(name, _)| name.to_lowercase().starts_with("python3"))
        .map(|(_, path)| path)
        .collect();
    found.reverse();
    found
}

/// The names in `dir` with their paths, sorted; none if it cannot be read.
fn entries(dir: &Path) -> Vec<(String, PathBuf)> {
    let mut found: Vec<(String, PathBuf)> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| (entry.file_name().to_string_lossy().into_owned(), entry.path()))
        .collect();
    found.sort();
    found
}

/// `os.path.realpath`: without the `\\?\` prefix Windows adds, which Java
/// does not take.
fn real_path(path: &Path) -> PathBuf {
    let Ok(real) = std::fs::canonicalize(path) else { return path.to_path_buf() };
    let Some(text) = real.to_str() else { return real };
    match (text.strip_prefix(r"\\?\UNC\"), text.strip_prefix(r"\\?\")) {
        (Some(share), _) => PathBuf::from(format!(r"\\{share}")),
        (_, Some(local)) => PathBuf::from(local),
        _ => real,
    }
}

/// Why a way to find the JVM failed.
#[derive(Debug, PartialEq, Eq)]
enum Missing {
    /// `JVMNotFoundException`, which lets the next way be tried.
    NotFound,
    /// `JVMNotSupportedException`, reported if no other way works.
    NotSupported(String),
    /// An `OSError`, which ends the search.
    Failed(String),
}

/// JPype's `JVMFinder` (`jpype/_jvmfinder.py`) of one platform.
struct Finder {
    java_home: Option<PathBuf>,
    library: &'static str,
    /// `/usr/bin/java`, where the platform has one.
    java: Option<PathBuf>,
    locations: Vec<PathBuf>,
}

impl Finder {
    fn host() -> Self {
        let paths = |paths: &[&str]| paths.iter().map(PathBuf::from).collect();
        let (library, java, locations) = if cfg!(windows) {
            ("jvm.dll", None, Vec::new())
        } else if cfg!(target_os = "macos") {
            ("libjli.dylib", Some("/usr/bin/java"), paths(&["/Library/Java/JavaVirtualMachines"]))
        } else {
            let locations = paths(&["/usr/lib/jvm", "/usr/java", "/opt/sun"]);
            ("libjvm.so", Some("/usr/bin/java"), locations)
        };
        Self {
            java_home: std::env::var_os("JAVA_HOME").filter(|v| !v.is_empty()).map(PathBuf::from),
            library,
            java: java.map(PathBuf::from),
            locations,
        }
    }

    /// `get_jvm_path`.
    fn jvm_path(&self) -> Result<PathBuf> {
        let ways: [&dyn Fn() -> std::result::Result<Option<PathBuf>, Missing>; 4] =
            [&|| self.java_home_jvm(), &|| Ok(from_registry()), &|| self.bin_jvm(), &|| {
                self.known_location_jvm()
            }];
        let mut not_supported = None;
        for way in ways {
            let found = way().and_then(|found| {
                found.as_deref().map_or(Ok(()), check)?;
                Ok(found)
            });
            match found {
                Ok(Some(path)) => return Ok(path),
                Ok(None) | Err(Missing::NotFound) => {}
                Err(Missing::NotSupported(message)) => not_supported = Some(message),
                Err(Missing::Failed(message)) => return Err(Error::Config(message)),
            }
        }
        Err(Error::Config(not_supported.unwrap_or_else(|| {
            format!(
                "No JVM shared library file ({}) found. Try setting up the JAVA_HOME environment \
                 variable properly.",
                self.library
            )
        })))
    }

    /// `_get_from_java_home`.
    fn java_home_jvm(&self) -> std::result::Result<Option<PathBuf>, Missing> {
        match &self.java_home {
            Some(home) if home.exists() => self.find_libjvm(&real_path(home)).map(Some),
            _ => Ok(None),
        }
    }

    /// `_get_from_bin`.
    fn bin_jvm(&self) -> std::result::Result<Option<PathBuf>, Missing> {
        let Some(java) = self.java.as_deref().filter(|java| java.exists()) else {
            return Ok(None);
        };
        let java = real_path(java);
        match java.parent().and_then(Path::parent) {
            Some(home) => self.find_libjvm(home).map(Some),
            None => Ok(None),
        }
    }

    /// `_get_from_known_locations`: the first folder named like a Java
    /// installation; as in JPype, one without a JVM ends the search.
    fn known_location_jvm(&self) -> std::result::Result<Option<PathBuf>, Missing> {
        self.locations
            .iter()
            .flat_map(|parent| entries(parent))
            .map(|(_, path)| real_path(&path))
            .filter(|path| path.is_dir())
            .find(|path| {
                let name = path.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
                ["jre", "jdk", "java"].iter().any(|java| name.contains(java))
            })
            .map(|home| self.find_libjvm(&home))
            .transpose()
    }

    /// `find_libjvm`: the library nearest to `home`.
    fn find_libjvm(&self, home: &Path) -> std::result::Result<PathBuf, Missing> {
        let mut broken = None;
        let mut level = vec![home.to_path_buf()];
        while !level.is_empty() {
            let mut below = Vec::new();
            for dir in level {
                let mut library = None;
                for (name, path) in entries(&dir) {
                    if path.is_dir() {
                        // `os.walk` does not follow links to folders.
                        if !path.is_symlink() {
                            below.push(path);
                        }
                    } else if name == self.library {
                        library = Some(path);
                    }
                }
                let name = dir.file_name().unwrap_or_default().to_string_lossy().into_owned();
                match library {
                    Some(_) if ["cacao", "jamvm"].contains(&name.as_str()) => broken = Some(name),
                    Some(library) => return Ok(library),
                    None => {}
                }
            }
            level = below;
        }
        Err(broken.map_or(Missing::NotFound, |name| {
            Missing::NotSupported(format!(
                "Sorry '{name}' is known to be broken. Please ensure your JAVA_HOME contains at \
                 least another JVM implementation (eg. server)"
            ))
        }))
    }
}

/// `WindowsJVMFinder._get_from_registry`.
#[cfg(windows)]
fn from_registry() -> Option<PathBuf> {
    [r"SOFTWARE\JavaSoft\Java Runtime Environment", r"SOFTWARE\JavaSoft\JRE"].iter().find_map(
        |location| {
            let runtime = windows_registry::LOCAL_MACHINE.open(location).ok()?;
            let version = runtime.get_string("CurrentVersion").ok()?;
            runtime.open(version).ok()?.get_string("RuntimeLib").ok().map(PathBuf::from)
        },
    )
}

#[cfg(not(windows))]
fn from_registry() -> Option<PathBuf> {
    None
}

/// The `check` of the platform's finder: `_checkJVMArch` on Windows, nothing
/// elsewhere.
fn check(library: &Path) -> std::result::Result<(), Missing> {
    if !cfg!(windows) {
        return Ok(());
    }
    let file = std::fs::read(library)
        .map_err(|e| Missing::Failed(format!("{}: {e}", library.display())))?;
    check_machine(&file, cfg!(target_pointer_width = "64"))
}

/// Whether the Windows library `file` is of the word size of this program.
fn check_machine(file: &[u8], is_64: bool) -> std::result::Result<(), Missing> {
    let not_supported = |message: &str| Err(Missing::NotSupported(message.to_owned()));
    if !file.starts_with(b"MZ") {
        return not_supported("JVM not valid");
    }
    let machine = file
        .get(60..64)
        .and_then(|bytes| <[u8; 4]>::try_from(bytes).ok())
        .and_then(|bytes| usize::try_from(u32::from_le_bytes(bytes)).ok())
        .and_then(|header| header.checked_add(4))
        .and_then(|at| file.get(at..at.checked_add(2)?))
        .and_then(|bytes| <[u8; 2]>::try_from(bytes).ok())
        .map(u16::from_le_bytes);
    match machine {
        Some(332) if is_64 => not_supported("JVM mismatch, python is 64 bit and JVM is 32 bit."),
        Some(512 | 34404 | 43620) if !is_64 => {
            not_supported("JVM mismatch, python is 32 bit and JVM is 64 bit.")
        }
        Some(332 | 512 | 34404 | 43620) => Ok(()),
        _ => not_supported("Unable to determine JVM Type"),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    /// An empty folder of this test, deleted when dropped.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("lc-konlpy-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(real_path(&dir))
        }

        fn file(&self, path: &str, content: &[u8]) -> PathBuf {
            let path = path.split('/').fold(self.0.clone(), |dir, part| dir.join(part));
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, content).unwrap();
            path
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn finder(java_home: Option<PathBuf>, locations: Vec<PathBuf>) -> Finder {
        Finder { java_home, library: "libjvm.test", java: None, locations }
    }

    /// The first bytes of a Windows library for `machine`.
    fn library(machine: u16) -> Vec<u8> {
        let mut file = b"MZ".to_vec();
        file.resize(60, 0);
        file.extend(64_u32.to_le_bytes());
        file.extend(b"PE\0\0");
        file.extend(machine.to_le_bytes());
        file
    }

    #[test]
    fn a_missing_package_is_python_s_import_error() {
        let folder = Folder::new("missing");
        let config = SplitterConfig::new(100, 0).unwrap();
        let error = KonlpyTextSplitter::with_package(config, "\n\n", &folder.0).unwrap_err();
        assert!(
            error
                .to_string()
                .ends_with("Konlpy is not installed, please install it with `pip install konlpy`."),
            "{error}"
        );
    }

    #[test]
    fn the_class_path_is_konlpy_s() {
        let folder = Folder::new("classes");
        let jar = folder.file("java/kkma-2.0.jar", b"");
        let first = folder.file("java/aho-corasick.jar", b"");
        folder.file("java/data/tags.txt", b"");
        let expected: Vec<String> =
            [folder.0.join("java"), folder.0.join("java").join("bin"), first, jar]
                .iter()
                .map(|path| path.to_str().unwrap().to_owned())
                .collect();
        assert_eq!(class_path(&folder.0).unwrap(), expected);
        assert!(!expected[0].starts_with(r"\\?\"));
    }

    #[test]
    fn the_nearest_library_of_java_home_is_used() {
        let folder = Folder::new("home");
        folder.file("a/deep/down/libjvm.test", b"");
        folder.file("b/cacao/libjvm.test", b"");
        let near = folder.file("lib/server/libjvm.test", b"");
        assert_eq!(finder(None, Vec::new()).find_libjvm(&folder.0), Ok(near));
    }

    #[test]
    fn broken_and_missing_libraries_have_jpype_s_errors() {
        let folder = Folder::new("broken");
        folder.file("jre/jamvm/libjvm.test", b"");
        let error = finder(Some(folder.0.clone()), Vec::new()).jvm_path();
        if !cfg!(windows) {
            let error = error.unwrap_err().to_string();
            assert!(error.contains("Sorry 'jamvm' is known to be broken."), "{error}");
        }
        // As in JPype, the first Java folder of a location decides.
        let places = Folder::new("places");
        places.file("notes/libjvm.test", b"");
        places.file("jdk-1/readme", b"");
        places.file("jdk-2/lib/libjvm.test", b"");
        let found = finder(None, vec![places.0.clone()]).known_location_jvm();
        assert_eq!(found, Err(Missing::NotFound));
        let none = finder(Some(places.0.join("none")), Vec::new());
        assert_eq!(none.java_home_jvm(), Ok(None));
        if !cfg!(windows) {
            let error = none.jvm_path().unwrap_err().to_string();
            assert!(
                error.ends_with(
                    "No JVM shared library file (libjvm.test) found. Try setting up the \
                     JAVA_HOME environment variable properly."
                ),
                "{error}"
            );
        }
    }

    #[test]
    fn windows_libraries_must_have_the_program_s_word_size() {
        let message = |file: &[u8], is_64| match check_machine(file, is_64) {
            Err(Missing::NotSupported(message)) => message,
            other => format!("{other:?}"),
        };
        assert_eq!(check_machine(&library(34404), true), Ok(()));
        assert_eq!(check_machine(&library(43620), true), Ok(()));
        assert_eq!(check_machine(&library(332), false), Ok(()));
        assert!(message(&library(332), true).contains("python is 64 bit and JVM is 32 bit"));
        assert!(message(&library(34404), false).contains("python is 32 bit and JVM is 64 bit"));
        assert_eq!(message(&library(1), true), "Unable to determine JVM Type");
        assert_eq!(message(b"MZ", true), "Unable to determine JVM Type");
        assert_eq!(message(b"\x7fELF", true), "JVM not valid");
    }
}
