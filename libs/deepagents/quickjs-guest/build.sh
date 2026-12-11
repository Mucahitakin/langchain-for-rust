#!/usr/bin/env bash
# Rebuilds dist/quickjs_wasm.wasm and dist/quickjs_wasm_transform.wasm from
# the vendored quickjs-rs 0.3.0 guest crates, as quickjs-rs's
# scripts/build_guest.py does, with every local path remapped so that the
# output does not depend on where it is built.
#
# Needs:
#   - the rustc release named in toolchain.txt, with the wasm32-wasip1
#     target (`rustup target add wasm32-wasip1`): another release builds
#     different bytes, and so a different build_id;
#   - WASI_SDK: an extracted wasi-sdk 24.0
#     (https://github.com/WebAssembly/wasi-sdk/releases/tag/wasi-sdk-24),
#     the C toolchain rquickjs-sys compiles QuickJS with. Without it
#     rquickjs-sys downloads that release itself.
#
# CARGO_TARGET_DIR is honoured; it defaults to ./target.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
target=${CARGO_TARGET_DIR:-$here/target}
out=${OUT:-$here/out}
toolchain=$(tr -d '[:space:]' < "$here/toolchain.txt")
case "$(rustc --version)" in
  "rustc $toolchain "*) ;;
  *) echo "rustc $toolchain is needed, found: $(rustc --version)" >&2; exit 1 ;;
esac
cargo_home=${CARGO_HOME:-$HOME/.cargo}
rustup_home=${RUSTUP_HOME:-$HOME/.rustup}

# Every spelling of a path a compiler may record: as given, and on Windows
# also with backslashes and with forward slashes after the drive.
spellings() {
  printf '%s\n' "$1"
  if command -v cygpath > /dev/null; then
    cygpath -w "$1"
    cygpath -m "$1"
  fi
}

remap() {
  local from=$1 to=$2 flag=$3 spelling
  while IFS= read -r spelling; do
    printf ' %s%s=%s' "$flag" "$spelling" "$to"
  done < <(spellings "$from")
}

rust_remaps="$(remap "$cargo_home" /cargo --remap-path-prefix=)"
rust_remaps+="$(remap "$rustup_home" /rustup --remap-path-prefix=)"
rust_remaps+="$(remap "$here" /quickjs-guest --remap-path-prefix=)"
c_remaps="$(remap "$target" /target -ffile-prefix-map=)"
c_remaps+="$(remap "$cargo_home" /cargo -ffile-prefix-map=)"

if [ -n "${WASI_SDK:-}" ]; then
  sysroot=$(spellings "$WASI_SDK/share/wasi-sysroot" | tail -n 1)
  c_remaps+="$(remap "$WASI_SDK" /wasi-sdk -ffile-prefix-map=)"
  export CFLAGS_wasm32_wasip1="--sysroot=$sysroot$c_remaps"
fi

build() {
  local crate=$1 artifact=$2 link_args=$3
  echo "building $crate (wasm32-wasip1)" >&2
  # RUSTFLAGS replaces the crate's .cargo/config.toml flags, so the link
  # arguments it sets are given here too.
  (cd "$here/$crate" &&
    CARGO_TARGET_DIR="$target" RUSTFLAGS="$link_args$rust_remaps" \
      cargo build --release --locked --target wasm32-wasip1)
  mkdir -p "$here/dist"
  cp "$target/wasm32-wasip1/release/$artifact" "$here/dist/$artifact"
  sha256sum "$here/dist/$artifact" >&2
}

build quickjs-wasm quickjs_wasm.wasm \
  "-C link-arg=--export=__stack_pointer -C link-arg=--import-undefined"
build quickjs-wasm-transform quickjs_wasm_transform.wasm ""
