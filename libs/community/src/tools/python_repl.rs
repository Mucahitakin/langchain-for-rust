//! `PythonREPL` (`langchain_experimental.utilities.python`, once
//! `langchain_community.utilities.python`), `PythonREPLTool` and
//! `PythonAstREPLTool` (`langchain_experimental.tools.python.tool`).
//!
//! Python runs the code in its own process with `exec`/`eval`. Here a
//! persistent Python interpreter runs it with the same functions, so
//! globals and locals live on between calls, `print` output is captured
//! from `sys.stdout`, errors are formatted by Python itself (`repr(e)`, or
//! `"{type}: {message}"` for the AST tool) and `PythonREPL.run` with a
//! timeout runs the command in a `multiprocessing.Process` it terminates,
//! as Python does.
//!
//! **This needs a Python interpreter** (3.9 or later): `python` on Windows
//! and `python3` elsewhere, found on `PATH`, or the one given with
//! `with_interpreter`. It is started on the first call and kept until the
//! object is dropped. The code is run with the full rights of the process:
//! only use it with trusted input.
//!
//! Differences that remain: output Python code writes to the real standard
//! output outside of the capture (for example in the statements before the
//! last one of the AST tool) is copied to this process's standard output;
//! `input()` reads end of file; values that are not strings returned by
//! the AST tool become JSON text (else `str()`), as a tool call stringifies
//! them; and if the interpreter exits (`os._exit`) the next call starts a
//! new one with empty namespaces.

use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

use super::common::{definition, parse_args};

/// The program run in the interpreter: the functions of the Python
/// sources, and a loop answering one JSON request per line.
const DRIVER: &str = r#"
import ast
import json
import multiprocessing
import os
import re
import sys
from contextlib import redirect_stdout
from io import StringIO


def sanitize_input(query):
    query = re.sub(r"^(\s|`)*(?i:python)?\s*", "", query)
    query = re.sub(r"(\s|`)*$", "", query)
    return query


def worker(command, globals, locals, queue):
    old_stdout = sys.stdout
    sys.stdout = mystdout = StringIO()
    try:
        cleaned_command = sanitize_input(command)
        exec(cleaned_command, globals, locals)
        sys.stdout = old_stdout
        queue.put(mystdout.getvalue())
    except Exception as e:
        sys.stdout = old_stdout
        queue.put(repr(e))


def repl_run(globals, locals, command, timeout):
    queue = multiprocessing.Queue()
    if timeout is not None:
        p = multiprocessing.Process(target=worker, args=(command, globals, locals, queue))
        p.start()
        p.join(timeout)
        if p.is_alive():
            p.terminate()
            return "Execution timed out"
    else:
        worker(command, globals, locals, queue)
    return queue.get()


def ast_run(globals, locals, query, sanitize):
    try:
        if sanitize:
            query = sanitize_input(query)
        tree = ast.parse(query)
        module = ast.Module(tree.body[:-1], type_ignores=[])
        exec(ast.unparse(module), globals, locals)
        module_end = ast.Module(tree.body[-1:], type_ignores=[])
        module_end_str = ast.unparse(module_end)
        io_buffer = StringIO()
        try:
            with redirect_stdout(io_buffer):
                ret = eval(module_end_str, globals, locals)
                if ret is None:
                    return io_buffer.getvalue()
                else:
                    return ret
        except Exception:
            with redirect_stdout(io_buffer):
                exec(module_end_str, globals, locals)
            return io_buffer.getvalue()
    except Exception as e:
        return "{}: {}".format(type(e).__name__, str(e))


def stringify(value):
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return str(value)


def main():
    token = sys.argv[1]
    requests = sys.stdin.buffer
    sys.stdin = open(os.devnull)
    out = sys.stdout
    sessions = {}
    while True:
        line = requests.readline()
        if not line:
            break
        request = json.loads(line)
        try:
            namespaces = sessions.get(request["session"])
            if namespaces is None:
                if request["kind"] == "module":
                    module = {"__name__": "langchain_experimental.tools.python.tool"}
                    exec("import ast\nimport re\nimport sys", module)
                    namespaces = (module, None)
                else:
                    namespaces = ({}, {})
                sessions[request["session"]] = namespaces
            if request["op"] == "repl":
                result = {"ok": repl_run(namespaces[0], namespaces[1], request["code"], request["timeout"])}
            else:
                result = {"ok": stringify(ast_run(namespaces[0], namespaces[1], request["code"], request["sanitize"]))}
        except BaseException as e:
            result = {"raise": "{}: {}".format(type(e).__name__, str(e))}
        out.flush()
        sys.__stdout__.write(token + json.dumps(result) + "\n")
        sys.__stdout__.flush()


if __name__ == "__main__":
    main()
"#;

/// The default interpreter: `python` on Windows, `python3` elsewhere.
fn default_program() -> PathBuf {
    PathBuf::from(if cfg!(windows) { "python" } else { "python3" })
}

/// `sanitize_input`: whitespace and backticks removed from both ends, and a
/// leading `python` (any case), as `re.sub(r"^(\s|`)*(?i:python)?\s*", "")`
/// and `re.sub(r"(\s|`)*$", "")` do.
pub fn sanitize_input(query: &str) -> String {
    // Python's `\s` in a `str` pattern: `str.isspace()`.
    let space = |c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c);
    let rest = query.trim_start_matches(|c| space(c) || c == '`');
    let rest = match rest.get(..6) {
        Some(word) if word.eq_ignore_ascii_case("python") => &rest[6..],
        _ => rest,
    };
    let rest = rest.trim_start_matches(space);
    rest.trim_end_matches(|c| space(c) || c == '`').to_owned()
}

/// The driver script, written once per process to a new file of the
/// temporary directory (so `multiprocessing` can import it to spawn), and
/// removed when the last interpreter using it is gone.
struct DriverFile(PathBuf);

impl DriverFile {
    fn create() -> Result<Self> {
        use std::io::Write as _;
        let dir = std::env::temp_dir();
        for attempt in 0..100u32 {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.subsec_nanos());
            let path = dir
                .join(format!("langchain_python_repl_{}_{nanos}_{attempt}.py", std::process::id()));
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut file) => {
                    file.write_all(DRIVER.as_bytes())
                        .map_err(|e| Error::Config(format!("cannot write the REPL driver: {e}")))?;
                    return Ok(Self(path));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => {
                    return Err(Error::Config(format!("cannot write the REPL driver: {e}")));
                }
            }
        }
        Err(Error::Config("cannot create the REPL driver file".into()))
    }
}

impl Drop for DriverFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A running interpreter.
struct Running {
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    token: String,
    _driver: DriverFile,
}

/// One interpreter process, started on first use, shared by the sessions
/// (namespaces) that use it.
struct Interpreter {
    program: PathBuf,
    args: Vec<String>,
    running: Mutex<Option<Running>>,
}

impl Interpreter {
    fn new(program: PathBuf, args: Vec<String>) -> Arc<Self> {
        Arc::new(Self { program, args, running: Mutex::new(None) })
    }

    async fn start(&self) -> Result<Running> {
        let driver = DriverFile::create()?;
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let token = format!("\u{1}langchain-repl-{}-{nanos}\u{1}", std::process::id());
        let mut child = Command::new(&self.program)
            .args(&self.args)
            .arg(&driver.0)
            .arg(&token)
            .env("PYTHONIOENCODING", "utf-8")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::inherit())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| {
                Error::Config(format!(
                    "cannot start the Python interpreter `{}` (set it with \
                     `with_interpreter`): {e}",
                    self.program.display()
                ))
            })?;
        let stdin = child.stdin.take().ok_or_else(|| Error::Config("no stdin".into()))?;
        let stdout = child.stdout.take().ok_or_else(|| Error::Config("no stdout".into()))?;
        Ok(Running { _child: child, stdin, stdout: BufReader::new(stdout), token, _driver: driver })
    }

    /// Sends one request and reads its answer: the result text, or the
    /// exception Python would have raised to the caller.
    async fn call(&self, request: Value) -> Result<String> {
        let mut guard = self.running.lock().await;
        if guard.is_none() {
            *guard = Some(self.start().await?);
        }
        let Some(running) = guard.as_mut() else {
            return Err(Error::Config("the Python interpreter is not running".into()));
        };
        let outcome = exchange(running, &request).await;
        if outcome.is_err() {
            // The interpreter is gone: the next call starts another.
            *guard = None;
        }
        let reply = outcome?;
        if let Some(text) = reply.get("ok").and_then(Value::as_str) {
            return Ok(text.to_owned());
        }
        let raised = reply.get("raise").and_then(Value::as_str).unwrap_or("error");
        Err(Error::Tool(raised.to_owned()))
    }
}

async fn exchange(running: &mut Running, request: &Value) -> Result<Value> {
    use std::io::Write as _;
    let gone = |e: std::io::Error| Error::Tool(format!("the Python interpreter exited: {e}"));
    let mut line = request.to_string();
    line.push('\n');
    running.stdin.write_all(line.as_bytes()).await.map_err(gone)?;
    running.stdin.flush().await.map_err(gone)?;
    let mut buffer = Vec::new();
    loop {
        buffer.clear();
        let read = running.stdout.read_until(b'\n', &mut buffer).await.map_err(gone)?;
        if read == 0 {
            return Err(Error::Tool("the Python interpreter exited".into()));
        }
        let text = String::from_utf8_lossy(&buffer);
        // Output written to the real standard output is passed on.
        match text.find(&running.token) {
            Some(at) => {
                if at > 0 {
                    let _ = std::io::stdout().write_all(text[..at].as_bytes());
                }
                let answer = text[at + running.token.len()..].trim_end();
                return serde_json::from_str(answer)
                    .map_err(|e| Error::Parse(format!("unexpected REPL answer: {e}")));
            }
            None => {
                let _ = std::io::stdout().write_all(text.as_bytes());
            }
        }
    }
}

fn next_session() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// `PythonREPL`: a standalone Python REPL with its own globals and locals.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::tools::python_repl::PythonREPL;
///
/// let repl = PythonREPL::new();
/// repl.run("x = 2", None).await?;
/// assert_eq!(repl.run("print(x * 21)", None).await?, "42\n");
/// # Ok(())
/// # }
/// ```
#[allow(clippy::upper_case_acronyms)]
pub struct PythonREPL {
    interpreter: Arc<Interpreter>,
    session: String,
    kind: &'static str,
}

impl fmt::Debug for PythonREPL {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PythonREPL").field("program", &self.interpreter.program).finish()
    }
}

impl Default for PythonREPL {
    fn default() -> Self {
        Self::new()
    }
}

impl PythonREPL {
    /// A REPL with empty globals and locals, on the default interpreter.
    pub fn new() -> Self {
        Self::with_interpreter(default_program(), Vec::<String>::new())
    }

    /// A REPL on `program`, started with `args` before the driver script
    /// (for example `-X utf8`).
    pub fn with_interpreter(
        program: impl Into<PathBuf>,
        args: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self {
            interpreter: Interpreter::new(
                program.into(),
                args.into_iter().map(Into::into).collect(),
            ),
            session: format!("repl-{}", next_session()),
            kind: "dicts",
        }
    }

    /// `PythonREPL.sanitize_input`.
    pub fn sanitize_input(query: &str) -> String {
        sanitize_input(query)
    }

    /// `run`: what `command` prints, `repr` of the exception it raises, or,
    /// with a `timeout`, `"Execution timed out"` when a separate process
    /// running it (whose changes to the namespaces are not kept) outlives
    /// it.
    pub async fn run(&self, command: &str, timeout: Option<Duration>) -> Result<String> {
        self.interpreter
            .call(json!({
                "op": "repl",
                "session": self.session,
                "kind": self.kind,
                "code": command,
                "timeout": timeout.map(|t| t.as_secs_f64()),
            }))
            .await
    }
}

const REPL_TOOL_DESCRIPTION: &str = "A Python shell. Use this to execute python commands. Input \
     should be a valid python command. If you want to see the output of a value, you should print \
     it out with `print(...)`.";

const AST_TOOL_DESCRIPTION: &str = "A Python shell. Use this to execute python commands. Input \
     should be a valid python command. When using this tool, sometimes output is abbreviated - \
     make sure it does not look abbreviated before using it in your answer.";

/// Arguments of [`PythonREPLTool`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct PythonREPLInput {
    /// The Python command.
    pub query: String,
}

/// `PythonInputs` of [`PythonAstREPLTool`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct PythonInputs {
    /// code snippet to run
    pub query: String,
}

/// `PythonREPLTool` (`Python_REPL`): runs the query in a [`PythonREPL`],
/// sanitized unless `sanitize_input` is off.
///
/// Its default REPL, as `_get_default_python_repl`, shares one namespace
/// (the tool module's globals, no separate locals) between every default
/// tool of the process.
#[allow(clippy::upper_case_acronyms)]
pub struct PythonREPLTool {
    definition: ToolDefinition,
    python_repl: PythonREPL,
    sanitize_input: bool,
}

impl fmt::Debug for PythonREPLTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PythonREPLTool").field("name", &self.definition.name).finish()
    }
}

impl Default for PythonREPLTool {
    fn default() -> Self {
        Self::new()
    }
}

impl PythonREPLTool {
    /// The tool on the shared default REPL.
    pub fn new() -> Self {
        static DEFAULT: OnceLock<Arc<Interpreter>> = OnceLock::new();
        let interpreter =
            DEFAULT.get_or_init(|| Interpreter::new(default_program(), Vec::new())).clone();
        let repl = PythonREPL { interpreter, session: "module".into(), kind: "module" };
        Self::with_repl(repl)
    }

    /// The tool on `python_repl`.
    pub fn with_repl(python_repl: PythonREPL) -> Self {
        Self {
            definition: definition::<PythonREPLInput>("Python_REPL", REPL_TOOL_DESCRIPTION),
            python_repl,
            sanitize_input: true,
        }
    }

    /// Whether queries are sanitized first (`sanitize_input`, default true).
    #[must_use]
    pub fn with_sanitize_input(mut self, sanitize: bool) -> Self {
        self.sanitize_input = sanitize;
        self
    }

    /// The tool's REPL.
    pub fn python_repl(&self) -> &PythonREPL {
        &self.python_repl
    }
}

#[async_trait]
impl Tool for PythonREPLTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let PythonREPLInput { mut query } = parse_args(args)?;
        if self.sanitize_input {
            query = sanitize_input(&query);
        }
        self.python_repl.run(&query, None).await
    }
}

/// `PythonAstREPLTool` (`python_repl_ast`): runs every statement but the
/// last, then evaluates the last one, returning its value (or what it
/// prints when it is `None` or not an expression), or `"{type}: {message}"`
/// of an exception. Globals and locals are the tool's own.
#[allow(clippy::upper_case_acronyms)]
pub struct PythonAstREPLTool {
    definition: ToolDefinition,
    interpreter: Arc<Interpreter>,
    session: String,
    sanitize_input: bool,
}

impl fmt::Debug for PythonAstREPLTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PythonAstREPLTool").field("name", &self.definition.name).finish()
    }
}

impl Default for PythonAstREPLTool {
    fn default() -> Self {
        Self::new()
    }
}

impl PythonAstREPLTool {
    /// The tool, with empty globals and locals, on the default interpreter.
    pub fn new() -> Self {
        Self::with_interpreter(default_program(), Vec::<String>::new())
    }

    /// The tool on `program`, started with `args`.
    pub fn with_interpreter(
        program: impl Into<PathBuf>,
        args: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self {
            definition: definition::<PythonInputs>("python_repl_ast", AST_TOOL_DESCRIPTION),
            interpreter: Interpreter::new(
                program.into(),
                args.into_iter().map(Into::into).collect(),
            ),
            session: format!("ast-{}", next_session()),
            sanitize_input: true,
        }
    }

    /// Whether queries are sanitized first (`sanitize_input`, default true).
    #[must_use]
    pub fn with_sanitize_input(mut self, sanitize: bool) -> Self {
        self.sanitize_input = sanitize;
        self
    }
}

#[async_trait]
impl Tool for PythonAstREPLTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let PythonInputs { query } = parse_args(args)?;
        self.interpreter
            .call(json!({
                "op": "ast",
                "session": self.session,
                "kind": "dicts",
                "code": query,
                "sanitize": self.sanitize_input,
            }))
            .await
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn sanitizes_like_the_python_regexes() {
        assert_eq!(sanitize_input("```python\nprint(1)\n```"), "print(1)");
        assert_eq!(sanitize_input("  `PyThOn  x = 1 ` "), "x = 1");
        assert_eq!(sanitize_input("pythonic = 1"), "ic = 1");
        assert_eq!(sanitize_input("\u{1c}print(2)\t"), "print(2)");
        assert_eq!(sanitize_input("```"), "");
        assert_eq!(sanitize_input("pyth"), "pyth");
    }
}
