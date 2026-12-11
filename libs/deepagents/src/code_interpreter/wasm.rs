//! Python's `quickjs_rs` host (`_engine.py`, `_transform.py`,
//! `_wasmtime.py`): QuickJS compiled to WebAssembly, the same guest
//! `quickjs_rs` 0.3.0 runs (`quickjs-guest/`), driven through its integer ABI
//! by wasmtime. A context is one wasm instance; its whole state is the
//! instance's linear memory, so a snapshot is a copy of that memory.

use std::sync::OnceLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};
use wasmtime::{
    AsContext, AsContextMut, Caller, Engine, Instance, Linker, Module, Store, StoreContextMut,
    Trap, TypedFunc, Val, WasmParams, WasmResults,
};

use super::engine::Host;

/// The engine, `quickjs_rs/_guest.wasm`, built by `quickjs-guest/build.sh`.
static GUEST_WASM: &[u8] = include_bytes!("../../quickjs-guest/dist/quickjs_wasm.wasm");
/// The source transform, `quickjs_rs/_transform.wasm`.
static TRANSFORM_WASM: &[u8] =
    include_bytes!("../../quickjs-guest/dist/quickjs_wasm_transform.wasm");

pub(crate) const STATUS_OK: i32 = 0;
pub(crate) const STATUS_JS_ERROR: i32 = 1;
pub(crate) const STATUS_BAD_INPUT: i32 = 2;
/// What `host_call` returns when the host function failed.
pub(crate) const HOST_CALL_ERROR: i32 = -1;
pub(crate) const NULL_HANDLE: i32 = 0;

/// `SNAP_MAGIC`, `QuickJS Fine-Grained Snapshot`.
const SNAP_MAGIC: &[u8; 4] = b"QFGS";
const SNAP_FORMAT_VERSION: u32 = 1;
/// `struct.Struct("<4sI32sQI")`.
const SNAP_HEADER: usize = 4 + 4 + 32 + 8 + 4;
const PAGE: usize = 65536;

/// `FLAG_TOP_LEVEL_CONST_TO_VAR` of the transform.
pub(crate) const TOP_LEVEL_CONST_TO_VAR: u32 = 1 << 9;
const TRANSFORM_UNCHANGED: i32 = 1;

/// Errors of the host, Python's `_engine` exceptions.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Fault {
    /// `JSError(name, message, stack)`.
    Js { name: String, message: String, stack: Option<String> },
    /// `MarshalError`.
    Marshal(String),
    /// `QuickJSError` and `InvalidHandleError`.
    Engine(String),
    /// The instance trapped, which wasmtime raises in Python.
    Trap(String),
}

impl Fault {
    pub(crate) fn js(name: &str, message: impl Into<String>) -> Self {
        Self::Js { name: name.into(), message: message.into(), stack: None }
    }
}

impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Js { name, message, .. } => write!(f, "{name}: {message}"),
            Self::Marshal(message) | Self::Engine(message) | Self::Trap(message) => {
                f.write_str(message)
            }
        }
    }
}

pub(crate) type Result<T> = std::result::Result<T, Fault>;

fn trap(error: &wasmtime::Error) -> Fault {
    match error.downcast_ref::<Trap>() {
        Some(trap) => Fault::Trap(format!("wasm trap: {trap}")),
        None => Fault::Trap(format!("{error:#}")),
    }
}

/// What every context shares, Python's `shared_wasmtime_engine` and
/// `shared_wasm_artifact`: the engine, the compiled modules and linkers.
struct Shared {
    engine: Engine,
    guest: Module,
    linker: Linker<Data>,
    build_id: [u8; 32],
    transform: Module,
    transform_linker: Linker<()>,
}

static SHARED: OnceLock<std::result::Result<Shared, String>> = OnceLock::new();

fn shared() -> Result<&'static Shared> {
    SHARED
        .get_or_init(|| {
            let engine = Engine::default();
            let guest = Module::new(&engine, GUEST_WASM).map_err(|e| format!("{e:#}"))?;
            let transform = Module::new(&engine, TRANSFORM_WASM).map_err(|e| format!("{e:#}"))?;
            let mut linker = Linker::new(&engine);
            define_wasi(&mut linker).map_err(|e| format!("{e:#}"))?;
            define_env(&mut linker).map_err(|e| format!("{e:#}"))?;
            let mut transform_linker = Linker::new(&engine);
            define_wasi(&mut transform_linker).map_err(|e| format!("{e:#}"))?;
            Ok(Shared {
                engine,
                guest,
                linker,
                build_id: Sha256::digest(GUEST_WASM).into(),
                transform,
                transform_linker,
            })
        })
        .as_ref()
        .map_err(|e| Fault::Engine(e.clone()))
}

/// The SHA-256 of the engine, which a snapshot records.
#[cfg(test)]
fn build_id() -> [u8; 32] {
    Sha256::digest(GUEST_WASM).into()
}

/// State of a store: its instance and the REPL host.
pub(crate) struct Data {
    instance: Option<Instance>,
    pub(crate) host: Host,
}

/// A store context of the engine, from the store or inside an import.
pub(crate) type Cx<'a> = StoreContextMut<'a, Data>;

const WASI_SUCCESS: i32 = 0;
const WASI_EBADF: i32 = 8;
const WASI_EFAULT: i32 = 21;
const WASI_EINVAL: i32 = 28;
const WASI_ESPIPE: i32 = 70;

/// The memory of the calling instance.
fn caller_memory<T>(caller: &mut Caller<'_, T>) -> Option<wasmtime::Memory> {
    caller.get_export("memory").and_then(wasmtime::Extern::into_memory)
}

fn write_bytes<T>(caller: &mut Caller<'_, T>, ptr: i32, bytes: &[u8]) -> i32 {
    let Some(memory) = caller_memory(caller) else { return WASI_EFAULT };
    match memory.write(caller, ptr as u32 as usize, bytes) {
        Ok(()) => WASI_SUCCESS,
        Err(_) => WASI_EFAULT,
    }
}

fn read_bytes<T>(caller: &mut Caller<'_, T>, ptr: i32, len: usize) -> Option<Vec<u8>> {
    let memory = caller_memory(caller)?;
    let mut buffer = vec![0; len];
    memory.read(caller, ptr as u32 as usize, &mut buffer).ok()?;
    Some(buffer)
}

/// The WASI functions the guests import, as wasmtime's `define_wasi` gives
/// them to a store with stdout and stderr inherited and nothing else: no
/// files, no arguments, an empty environment.
fn define_wasi<T: 'static>(linker: &mut Linker<T>) -> wasmtime::Result<()> {
    const WASI: &str = "wasi_snapshot_preview1";
    linker.func_wrap(
        WASI,
        "clock_time_get",
        |mut caller: Caller<'_, T>, clock: i32, _precision: i64, out: i32| -> i32 {
            let nanos = match clock {
                0 => SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |since| since.as_nanos() as u64),
                1..=3 => monotonic_nanos(),
                _ => return WASI_EINVAL,
            };
            write_bytes(&mut caller, out, &nanos.to_le_bytes())
        },
    )?;
    linker.func_wrap(
        WASI,
        "clock_res_get",
        |mut caller: Caller<'_, T>, clock: i32, out: i32| -> i32 {
            if !(0..=3).contains(&clock) {
                return WASI_EINVAL;
            }
            write_bytes(&mut caller, out, &1u64.to_le_bytes())
        },
    )?;
    linker.func_wrap(
        WASI,
        "random_get",
        |mut caller: Caller<'_, T>, ptr: i32, len: i32| -> i32 {
            let bytes: Vec<u8> = (0..len as u32).map(|_| fastrand::u8(..)).collect();
            write_bytes(&mut caller, ptr, &bytes)
        },
    )?;
    linker.func_wrap(
        WASI,
        "fd_write",
        |mut caller: Caller<'_, T>, fd: i32, iovs: i32, count: i32, written: i32| -> i32 {
            use std::io::Write;
            if fd != 1 && fd != 2 {
                return WASI_EBADF;
            }
            let Some(table) = read_bytes(&mut caller, iovs, count as u32 as usize * 8) else {
                return WASI_EFAULT;
            };
            let mut total = 0u32;
            for entry in table.as_chunks::<8>().0 {
                let ptr = i32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
                let len = u32::from_le_bytes([entry[4], entry[5], entry[6], entry[7]]);
                let Some(bytes) = read_bytes(&mut caller, ptr, len as usize) else {
                    return WASI_EFAULT;
                };
                let _ = if fd == 1 {
                    std::io::stdout().write_all(&bytes)
                } else {
                    std::io::stderr().write_all(&bytes)
                };
                total = total.wrapping_add(len);
            }
            write_bytes(&mut caller, written, &total.to_le_bytes())
        },
    )?;
    linker.func_wrap(WASI, "fd_close", |_: Caller<'_, T>, _fd: i32| -> i32 { WASI_EBADF })?;
    linker.func_wrap(
        WASI,
        "fd_seek",
        |_: Caller<'_, T>, fd: i32, _offset: i64, _whence: i32, _out: i32| -> i32 {
            if (0..=2).contains(&fd) { WASI_ESPIPE } else { WASI_EBADF }
        },
    )?;
    linker.func_wrap(
        WASI,
        "fd_fdstat_get",
        |mut caller: Caller<'_, T>, fd: i32, out: i32| -> i32 {
            if !(0..=2).contains(&fd) {
                return WASI_EBADF;
            }
            // A character device, no flags, all rights of a stream.
            let mut stat = [0u8; 24];
            stat[0] = 2;
            stat[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
            write_bytes(&mut caller, out, &stat)
        },
    )?;
    for name in ["environ_sizes_get", "args_sizes_get"] {
        linker.func_wrap(
            WASI,
            name,
            |mut caller: Caller<'_, T>, count: i32, size: i32| -> i32 {
                let status = write_bytes(&mut caller, count, &0u32.to_le_bytes());
                if status != WASI_SUCCESS {
                    return status;
                }
                write_bytes(&mut caller, size, &0u32.to_le_bytes())
            },
        )?;
    }
    for name in ["environ_get", "args_get"] {
        linker.func_wrap(WASI, name, |_: Caller<'_, T>, _: i32, _: i32| -> i32 { WASI_SUCCESS })?;
    }
    linker.func_wrap(WASI, "sched_yield", |_: Caller<'_, T>| -> i32 { WASI_SUCCESS })?;
    linker.func_wrap(WASI, "proc_exit", |_: Caller<'_, T>, code: i32| -> wasmtime::Result<()> {
        Err(wasmtime::Error::msg(format!("proc_exit({code})")))
    })?;
    Ok(())
}

/// Nanoseconds of a monotonic clock.
fn monotonic_nanos() -> u64 {
    static START: OnceLock<(Instant, u64)> = OnceLock::new();
    let (start, base) = START.get_or_init(|| {
        let base = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
        (Instant::now(), base)
    });
    base.saturating_add(start.elapsed().as_nanos() as u64)
}

/// The four `env` imports of the engine. Each runs on the instance that
/// called it, as `_CUR.inst` routes them in Python.
fn define_env(linker: &mut Linker<Data>) -> wasmtime::Result<()> {
    linker.func_wrap(
        "env",
        "host_call",
        |mut caller: Caller<'_, Data>, name: i32, len: i32, this: i32, argc: i32, argv: i32| {
            let cx = caller.as_context_mut();
            super::engine::host_call(cx, name, len, this, argc, argv)
        },
    )?;
    linker.func_wrap("env", "host_interrupt", |caller: Caller<'_, Data>| -> i32 {
        i32::from(caller.data().host.interrupted())
    })?;
    // No module loader is installed: every import fails to resolve.
    linker.func_wrap(
        "env",
        "host_module_normalize",
        |_: Caller<'_, Data>, _: i32, _: i32, _: i32, _: i32, _: i32| -> i32 { 0 },
    )?;
    linker.func_wrap(
        "env",
        "host_module_load",
        |_: Caller<'_, Data>, _: i32, _: i32, _: i32| 0i32,
    )?;
    Ok(())
}

/// One context: a store with its own instance of the engine, Python's
/// `_Instance`.
pub(crate) struct Vm {
    store: Store<Data>,
    transformer: Transformer,
}

impl Vm {
    /// A fresh instance, with QuickJS's memory and stack limits set before
    /// its runtime is made, as `QjsRuntime._new_instance`.
    pub(crate) fn new(host: Host, memory_limit: Option<usize>, stack_limit: usize) -> Result<Self> {
        let shared = shared()?;
        let mut store = Store::new(&shared.engine, Data { instance: None, host });
        let instance =
            shared.linker.instantiate(&mut store, &shared.guest).map_err(|e| trap(&e))?;
        store.data_mut().instance = Some(instance);
        let mut vm = Self { store, transformer: Transformer::default() };
        let mut cx = vm.cx();
        if let Some(limit) = memory_limit {
            call::<i32, ()>(&mut cx, "set_memory_limit", limit as i32)?;
        }
        call::<i32, ()>(&mut cx, "set_max_stack_size", stack_limit as i32)?;
        Ok(vm)
    }

    pub(crate) fn cx(&mut self) -> Cx<'_> {
        self.store.as_context_mut()
    }

    pub(crate) fn host(&self) -> &Host {
        &self.store.data().host
    }

    pub(crate) fn host_mut(&mut self) -> &mut Host {
        &mut self.store.data_mut().host
    }

    /// `_Instance.transform_eval_source`: a failed transform is a
    /// `SyntaxError` with the transform's message.
    pub(crate) fn transform(&mut self, name: &str, source: &str, flags: u32) -> Result<String> {
        self.transformer.transform(name, source, flags).map_err(|e| Fault::js("SyntaxError", e))
    }

    /// `_Instance.snapshot`: the header, then all of linear memory.
    pub(crate) fn snapshot(&mut self) -> Result<Vec<u8>> {
        let instance = instance(&self.store.as_context())?;
        let memory = memory(&mut self.store.as_context_mut(), instance)?;
        let sp = stack_pointer(&mut self.store, instance)?;
        let value = match sp.get(&mut self.store) {
            Val::I32(value) => value as u32,
            _ => return Err(Fault::Engine("__stack_pointer is not an i32".into())),
        };
        let image = memory.data(&self.store);
        let mut out = Vec::with_capacity(SNAP_HEADER + image.len());
        out.extend_from_slice(SNAP_MAGIC);
        out.extend_from_slice(&SNAP_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&shared()?.build_id);
        out.extend_from_slice(&(image.len() as u64).to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
        out.extend_from_slice(image);
        Ok(out)
    }

    /// `_Instance.restore`: checks the header in order, failing closed, and
    /// then replaces linear memory and the stack pointer.
    pub(crate) fn restore(&mut self, snapshot: &[u8]) -> Result<()> {
        let header = check_snapshot(snapshot)?;
        let instance = instance(&self.store.as_context())?;
        let memory = memory(&mut self.store.as_context_mut(), instance)?;
        let current = memory.data_size(&self.store);
        if header.memory_size > current {
            let pages = (header.memory_size - current).div_ceil(PAGE);
            memory.grow(&mut self.store, pages as u64).map_err(|e| trap(&e))?;
        }
        memory.data_mut(&mut self.store)[..header.memory_size]
            .copy_from_slice(&snapshot[SNAP_HEADER..]);
        stack_pointer(&mut self.store, instance)?
            .set(&mut self.store, Val::I32(header.stack_pointer as i32))
            .map_err(|e| trap(&e))
    }
}

struct Header {
    memory_size: usize,
    stack_pointer: u32,
}

/// The header checks of `_Instance.restore`, with its messages.
fn check_snapshot(snapshot: &[u8]) -> Result<Header> {
    if snapshot.len() < SNAP_HEADER {
        return Err(Fault::Engine("snapshot shorter than header".into()));
    }
    let word = |at: usize| {
        u32::from_le_bytes([snapshot[at], snapshot[at + 1], snapshot[at + 2], snapshot[at + 3]])
    };
    if &snapshot[..4] != SNAP_MAGIC {
        return Err(Fault::Engine(format!("bad snapshot magic {}", python_bytes(&snapshot[..4]))));
    }
    let version = word(4);
    if version != SNAP_FORMAT_VERSION {
        return Err(Fault::Engine(format!(
            "unsupported snapshot format version {version} (this build expects \
             {SNAP_FORMAT_VERSION})"
        )));
    }
    if snapshot[8..40] != shared()?.build_id {
        return Err(Fault::Engine(
            "snapshot build_id mismatch — it was taken from a different guest wasm build \
             (rebuilding the guest invalidates snapshots)"
                .into(),
        ));
    }
    let mut size = [0u8; 8];
    size.copy_from_slice(&snapshot[40..48]);
    let memory_size = u64::from_le_bytes(size);
    let image = (snapshot.len() - SNAP_HEADER) as u64;
    if image != memory_size {
        return Err(Fault::Engine(format!(
            "snapshot image length {image} != header memory_size {memory_size}"
        )));
    }
    let stack_pointer = word(48);
    if u64::from(stack_pointer) > memory_size {
        return Err(Fault::Engine(format!("snapshot stack_pointer {stack_pointer} out of range")));
    }
    Ok(Header { memory_size: memory_size as usize, stack_pointer })
}

/// Python's `repr` of bytes.
pub(crate) fn python_bytes(bytes: &[u8]) -> String {
    let quote = if bytes.contains(&b'\'') && !bytes.contains(&b'"') { '"' } else { '\'' };
    let mut out = format!("b{quote}");
    for &byte in bytes {
        match byte {
            b'\\' => out.push_str("\\\\"),
            b'\t' => out.push_str("\\t"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\'' if quote == '\'' => out.push_str("\\'"),
            0x20..=0x7e => out.push(byte as char),
            _ => out.push_str(&format!("\\x{byte:02x}")),
        }
    }
    out.push(quote);
    out
}

fn instance(cx: &impl AsContext<Data = Data>) -> Result<Instance> {
    cx.as_context().data().instance.ok_or_else(|| Fault::Engine("the context is closed".into()))
}

fn memory(cx: &mut impl AsContextMut, instance: Instance) -> Result<wasmtime::Memory> {
    instance
        .get_memory(cx, "memory")
        .ok_or_else(|| Fault::Engine("the engine exports no memory".into()))
}

fn stack_pointer(cx: &mut impl AsContextMut, instance: Instance) -> Result<wasmtime::Global> {
    instance
        .get_global(cx, "__stack_pointer")
        .ok_or_else(|| Fault::Engine("the engine exports no __stack_pointer".into()))
}

/// Calls an export, `_Instance.c`.
pub(crate) fn call<P: WasmParams, R: WasmResults>(
    cx: &mut Cx<'_>,
    name: &str,
    params: P,
) -> Result<R> {
    let instance = instance(cx)?;
    let function: TypedFunc<P, R> = instance
        .get_typed_func(&mut *cx, name)
        .map_err(|e| Fault::Engine(format!("export {name}: {e:#}")))?;
    function.call(&mut *cx, params).map_err(|e| trap(&e))
}

/// `_Instance.read`: bounds-checked.
pub(crate) fn read(cx: &mut Cx<'_>, ptr: i32, len: i32) -> Result<Vec<u8>> {
    let instance = instance(cx)?;
    let memory = memory(cx, instance)?;
    let size = memory.data_size(&*cx);
    let (start, length) = (ptr as u32 as usize, len as u32 as usize);
    if ptr < 0 || len < 0 || start + length > size {
        return Err(Fault::Engine(format!("out-of-range guest read ptr={ptr} len={len}")));
    }
    Ok(memory.data(&*cx)[start..start + length].to_vec())
}

fn write(cx: &mut Cx<'_>, ptr: i32, bytes: &[u8]) -> Result<()> {
    let instance = instance(cx)?;
    let memory = memory(cx, instance)?;
    memory
        .write(&mut *cx, ptr as u32 as usize, bytes)
        .map_err(|_| Fault::Engine(format!("out-of-range guest write ptr={ptr}")))
}

/// `_Instance.alloc_write`.
pub(crate) fn alloc_write(cx: &mut Cx<'_>, bytes: &[u8]) -> Result<i32> {
    let ptr: i32 = call(cx, "qjs_alloc", bytes.len() as i32)?;
    if ptr == 0 && !bytes.is_empty() {
        return Err(Fault::Engine("qjs_alloc returned null".into()));
    }
    if !bytes.is_empty() {
        write(cx, ptr, bytes)?;
    }
    Ok(ptr)
}

pub(crate) fn free(cx: &mut Cx<'_>, ptr: i32, len: usize) -> Result<()> {
    call(cx, "qjs_free", (ptr, len as i32))
}

/// `_Instance.alloc_out`.
pub(crate) fn alloc_out(cx: &mut Cx<'_>, size: i32) -> Result<i32> {
    call(cx, "qjs_alloc", size)
}

pub(crate) fn read_i32(cx: &mut Cx<'_>, ptr: i32) -> Result<i32> {
    let bytes = read(cx, ptr, 4)?;
    Ok(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

pub(crate) fn read_u64(cx: &mut Cx<'_>, ptr: i32) -> Result<u64> {
    let bytes = read(cx, ptr, 8)?;
    let mut word = [0u8; 8];
    word.copy_from_slice(&bytes);
    Ok(u64::from_le_bytes(word))
}

/// `_Instance.take_result`: the result buffer, emptied.
pub(crate) fn take_result(cx: &mut Cx<'_>) -> Result<Vec<u8>> {
    let len: i32 = call(cx, "qjs_last_len", ())?;
    let bytes = if len != 0 {
        let ptr: i32 = call(cx, "qjs_last_ptr", ())?;
        read(cx, ptr, len)?
    } else {
        Vec::new()
    };
    call::<(), ()>(cx, "qjs_result_free", ())?;
    Ok(bytes)
}

/// Calls an export with a byte buffer and an out slot, freeing both, and
/// gives the status and what the slot holds.
pub(crate) fn with_bytes_out(cx: &mut Cx<'_>, name: &str, bytes: &[u8]) -> Result<(i32, i32)> {
    let ptr = alloc_write(cx, bytes)?;
    let out = alloc_out(cx, 4)?;
    let status: Result<i32> = call(cx, name, (ptr, bytes.len() as i32, out));
    let slot = status.as_ref().ok().map(|_| read_i32(cx, out));
    free(cx, ptr, bytes.len())?;
    free(cx, out, 4)?;
    let status = status?;
    Ok((status, slot.transpose()?.unwrap_or(NULL_HANDLE)))
}

/// Calls an export with a handle and an out slot of `size` bytes.
pub(crate) fn with_out<R>(
    cx: &mut Cx<'_>,
    name: &str,
    handle: i32,
    size: i32,
    read_slot: impl FnOnce(&mut Cx<'_>, i32) -> Result<R>,
) -> Result<(i32, R)> {
    let out = alloc_out(cx, size)?;
    let result = (|| {
        let status: i32 = call(cx, name, (handle, out))?;
        Ok((status, read_slot(cx, out)?))
    })();
    free(cx, out, size as usize)?;
    result
}

/// Python's `SourceTransformer`: its own store of the transform guest,
/// made on first use, with a cache of what it gave.
#[derive(Default)]
struct Transformer {
    store: Option<(Store<()>, Instance)>,
    cache: std::collections::HashMap<(String, [u8; 32], u32), String>,
}

impl Transformer {
    fn transform(
        &mut self,
        name: &str,
        source: &str,
        flags: u32,
    ) -> std::result::Result<String, String> {
        if flags == 0 {
            return Ok(source.to_owned());
        }
        let key = (name.to_owned(), Sha256::digest(source.as_bytes()).into(), flags);
        if let Some(cached) = self.cache.get(&key) {
            return Ok(cached.clone());
        }
        let result = self.run(name, source, flags);
        match &result {
            Ok(code) => {
                self.cache.insert(key, code.clone());
            }
            // A trap can poison the store: make a new one next time.
            Err(_) => self.store = None,
        }
        result
    }

    fn run(&mut self, name: &str, source: &str, flags: u32) -> std::result::Result<String, String> {
        if self.store.is_none() {
            let shared = shared().map_err(|e| e.to_string())?;
            let mut store = Store::new(&shared.engine, ());
            let instance = shared
                .transform_linker
                .instantiate(&mut store, &shared.transform)
                .map_err(|e| format!("{e:#}"))?;
            self.store = Some((store, instance));
        }
        let Some((store, instance)) = self.store.as_mut() else {
            return Err("source transformer is closed".into());
        };
        let instance = *instance;
        let mut cx = store.as_context_mut();
        let call_raw = |cx: &mut StoreContextMut<'_, ()>, name: &str, params: &[Val]| {
            let function = instance
                .get_func(&mut *cx, name)
                .ok_or_else(|| format!("transform export {name} is missing"))?;
            let mut results = vec![Val::I32(0); function.ty(&*cx).results().len()];
            function.call(&mut *cx, params, &mut results).map_err(|e| format!("{e:#}"))?;
            Ok::<_, String>(match results.first() {
                Some(Val::I32(value)) => *value,
                _ => 0,
            })
        };
        let memory = instance
            .get_memory(&mut cx, "memory")
            .ok_or_else(|| "the transform exports no memory".to_owned())?;
        let put = |cx: &mut StoreContextMut<'_, ()>, bytes: &[u8]| {
            let ptr = call_raw(cx, "qjst_alloc", &[Val::I32(bytes.len() as i32)])?;
            if ptr == 0 && !bytes.is_empty() {
                return Err("qjst_alloc returned null".to_owned());
            }
            if !bytes.is_empty() {
                memory.write(&mut *cx, ptr as u32 as usize, bytes).map_err(|e| e.to_string())?;
            }
            Ok(ptr)
        };
        let name_ptr = put(&mut cx, name.as_bytes())?;
        let source_ptr = put(&mut cx, source.as_bytes())?;
        let take = |cx: &mut StoreContextMut<'_, ()>, ptr: &str, len: &str| {
            let length = call_raw(cx, len, &[])? as u32 as usize;
            let start = call_raw(cx, ptr, &[])? as u32 as usize;
            if length == 0 {
                return Ok(Vec::new());
            }
            let data = memory.data(&*cx);
            data.get(start..start + length)
                .map(<[u8]>::to_vec)
                .ok_or_else(|| format!("out-of-range transform read ptr={start} len={length}"))
        };
        let outcome = (|| {
            let status = call_raw(
                &mut cx,
                "qjst_transform",
                &[
                    Val::I32(name_ptr),
                    Val::I32(name.len() as i32),
                    Val::I32(source_ptr),
                    Val::I32(source.len() as i32),
                    Val::I32(flags as i32),
                ],
            )?;
            if status == TRANSFORM_UNCHANGED {
                return Ok(source.to_owned());
            }
            if status == STATUS_OK {
                let bytes = take(&mut cx, "qjst_result_ptr", "qjst_result_len")?;
                return Ok(String::from_utf8_lossy(&bytes).into_owned());
            }
            let error = take(&mut cx, "qjst_error_ptr", "qjst_error_len")?;
            let error = String::from_utf8_lossy(&error).into_owned();
            Err(if error.is_empty() { format!("transform failed status={status}") } else { error })
        })();
        call_raw(&mut cx, "qjst_free", &[Val::I32(name_ptr), Val::I32(name.len() as i32)])?;
        call_raw(&mut cx, "qjst_free", &[Val::I32(source_ptr), Val::I32(source.len() as i32)])?;
        call_raw(&mut cx, "qjst_result_free", &[])?;
        outcome
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    /// The engine is the quickjs-rs 0.3.0 wheel's `_guest.wasm`, so
    /// snapshots carry the build_id Python's carry.
    #[test]
    fn the_build_id_is_that_of_the_python_wheel() {
        let hex: String = build_id().iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(hex, "bcf62008d2620e1f3f22d8af4e5ad3146fe9725516be4d1b632d296ff3ca51d5");
    }

    #[test]
    fn snapshot_headers_are_checked_in_order() {
        let id = build_id();
        let mut good = Vec::new();
        good.extend_from_slice(SNAP_MAGIC);
        good.extend_from_slice(&1u32.to_le_bytes());
        good.extend_from_slice(&id);
        good.extend_from_slice(&4u64.to_le_bytes());
        good.extend_from_slice(&4u32.to_le_bytes());
        good.extend_from_slice(&[1, 2, 3, 4]);
        assert!(check_snapshot(&good).is_ok());
        let message = |bytes: &[u8]| check_snapshot(bytes).err().unwrap().to_string();
        assert_eq!(message(b"QFGS"), "snapshot shorter than header");
        let mut bad = good.clone();
        bad[0] = b'X';
        assert_eq!(message(&bad), "bad snapshot magic b'XFGS'");
        let mut bad = good.clone();
        bad[4] = 2;
        assert!(message(&bad).starts_with("unsupported snapshot format version 2"));
        let mut bad = good.clone();
        bad[8] ^= 1;
        assert!(message(&bad).starts_with("snapshot build_id mismatch"));
        let mut bad = good.clone();
        bad.pop();
        assert_eq!(message(&bad), "snapshot image length 3 != header memory_size 4");
        let mut bad = good.clone();
        bad[48] = 5;
        assert_eq!(message(&bad), "snapshot stack_pointer 5 out of range");
    }

    #[test]
    fn bytes_print_as_python_prints_them() {
        assert_eq!(python_bytes(b"ab\n\x00'"), "b\"ab\\n\\x00'\"");
        assert_eq!(python_bytes(b"it's \"x\""), "b'it\\'s \"x\"'");
    }
}
