# QuickJS guest of the code interpreter

The JavaScript engine of `deepagents`' `code-interpreter` feature is the
one Python's `langchain_quickjs` runs: [quickjs-rs](https://github.com/langchain-ai/quickjs-rs)
0.3.0 (commit `e086fb48f9f2b56ff1ca14de8484a32208192bba`, tag `v0.3.0`),
QuickJS compiled to WebAssembly and run by wasmtime.

- `quickjs-wasm/` and `quickjs-wasm-transform/` are quickjs-rs's
  `crates/quickjs-wasm` and `crates/quickjs-wasm-transform`, unchanged.
  Copyright (c) 2026 LangChain, Inc., MIT license: see `LICENSE`.
- `dist/` holds the engine `src/code_interpreter/wasm.rs` embeds, so that
  building `deepagents` needs neither the wasm target nor a C toolchain. Its
  files are the exact bytes of the guests in the official quickjs-rs 0.3.0
  wheel, the version `langchain-quickjs` pins (`quickjs-rs>=0.3.0,<0.4.0`):
  - wheel: `quickjs_rs-0.3.0-py3-none-any.whl` from
    <https://files.pythonhosted.org/packages/9b/d6/fbe8a0d925ddf1f0277cad24ed55292cd2a8fcd9ae00ddb6253a60f29f6a/quickjs_rs-0.3.0-py3-none-any.whl>,
    sha256 `a6d18a3cb7fabefb52fb507a33d262a300bfde76d42ce906467259b12af85060`
    (as PyPI's metadata lists it);
  - `dist/quickjs_wasm.wasm` is the wheel's `quickjs_rs/_guest.wasm`,
    sha256 `bcf62008d2620e1f3f22d8af4e5ad3146fe9725516be4d1b632d296ff3ca51d5`;
  - `dist/quickjs_wasm_transform.wasm` is the wheel's
    `quickjs_rs/_transform.wasm`, sha256
    `cdab04b3d0e0186bcff0dd6d042a9ef04ac7f37aa5e9c79bff749067dc46ede2`.
- `build.sh` builds the same guests from the source here, into `out/`; see
  its header for what it needs. Its output works the same but is not
  byte-identical to the wheel's.

A snapshot of a context records the SHA-256 of the engine
(`dist/quickjs_wasm.wasm`) as its build_id and is refused by any other
build, as in quickjs-rs. With the wheel's bytes, snapshots move between
Python's `langchain_quickjs` and this crate in both directions.
