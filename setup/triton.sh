#!/usr/bin/env bash
# The triton image's two steps: LLVM 23 (the fork's published install for this host's architecture,
# x86_64 or aarch64, never built here) and
# triton v3.8.0 with its tensor numel limit raised (versions.env TRITON_MAX_TENSOR_NUMEL) and its frontend's bf16
# edits, built against it with its symbols exposed for the extension.
#     setup/triton.sh [-j N] [llvm|triton ...]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=versions.env
source "$HERE/versions.env"

JOBS=$(nproc)
STEPS=()
while [ $# -gt 0 ]; do
  case "$1" in
    -j) JOBS="$2"; shift 2 ;;
    llvm|triton) STEPS+=("$1"); shift ;;
    *) echo "unknown argument: $1 (llvm, triton)" >&2; exit 2 ;;
  esac
done
[ ${#STEPS[@]} -eq 0 ] && STEPS=(llvm triton)
want() { for s in "${STEPS[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }

# The nlohmann/json headers Triton's configure wants, at its own pin, for an offline build.
json() {
  [ "$(cat "$TRITON_ROOT/cmake/json-version.txt")" = "$TRITON_JSON_VERSION" ] \
    || { echo "triton pins nlohmann/json $(cat "$TRITON_ROOT/cmake/json-version.txt"), versions.env $TRITON_JSON_VERSION" >&2; exit 1; }
  [ "$(cat "$JSON_INSTALL/.json-version" 2>/dev/null || true)" = "$TRITON_JSON_VERSION" ] && return 0
  rm -rf "$JSON_INSTALL"; mkdir -p "$JSON_INSTALL"
  curl -fsSL --retry 3 -o "$JSON_INSTALL/include.zip" \
    "https://github.com/nlohmann/json/releases/download/$TRITON_JSON_VERSION/include.zip"
  echo "$TRITON_JSON_SHA256  $JSON_INSTALL/include.zip" | sha256sum -c --quiet
  "$PYTHON" -m zipfile -e "$JSON_INSTALL/include.zip" "$JSON_INSTALL"; rm "$JSON_INSTALL/include.zip"
  test -f "$JSON_INSTALL/include/nlohmann/json.hpp"
  echo "$TRITON_JSON_VERSION" > "$JSON_INSTALL/.json-version"
}

# Triton refuses a block tensor over TRITON_MAX_TENSOR_NUMEL (1<<20) in its frontend and in the
# MLIR verifier; this machine's tiles are bigger, so both constants are set to versions.env's.
numel_limit() {
  local py="$TRITON_ROOT/python/triton/_utils.py" h="$TRITON_ROOT/include/triton/Dialect/Triton/IR/Traits.h"
  sed -i -E "s/^TRITON_MAX_TENSOR_NUMEL = [0-9]+$/TRITON_MAX_TENSOR_NUMEL = $TRITON_MAX_TENSOR_NUMEL/" "$py"
  sed -i -E "s/^int constexpr maxTensorNumElements = [0-9]+;$/int constexpr maxTensorNumElements = $TRITON_MAX_TENSOR_NUMEL;/" "$h"
  grep -q "^TRITON_MAX_TENSOR_NUMEL = $TRITON_MAX_TENSOR_NUMEL$" "$py" \
    && grep -q "^int constexpr maxTensorNumElements = $TRITON_MAX_TENSOR_NUMEL;$" "$h" \
    || { echo "triton's numel limit is not where setup/triton.sh expects it" >&2; exit 1; }
}

# tl.exp refuses bf16 in Triton's frontend, though its math.exp takes any float and the EUP computes it in bf16.
bf16_exponential() {
  local py="$TRITON_ROOT/python/triton/language/math.py"
  sed -i -E '/^@_check_dtype/{N;/"exponential"/s/\["fp32"/["bf16", "fp32"/}' "$py"
  grep -B1 '"exponential"' "$py" | grep -q '"bf16"' \
    || { echo "tl.exp's dtypes are not where setup/triton.sh expects them" >&2; exit 1; }
}

# Triton's frontend widens bf16 to f32 for a maximum, a minimum, a clamp, a cumsum and a cumprod, as "hardware doesn't
# support FMAX, FMIN, CMP for bfloat16", and a Python number beside a tensor to an f32 tensor for a maximum and a
# minimum. Upstream drops both after v3.8.0 (versions.env TRITON_BACKPORTS). Its standard.py part rests on a later
# _pick_sum_dtype, one that names a float's own type, so there the widening alone is dropped. tl.max and tl.min, as
# upstream's, still widen a float narrower than 32 bits.
bf16_extremes() {
  local std="$TRITON_ROOT/python/triton/language/standard.py" c
  local part=(python/triton/language ":!python/triton/language/standard.py")
  for c in $TRITON_BACKPORTS; do git fetch -q --depth 2 origin "$c"; done
  # The files they change are checked out again first, so a second run applies them to v3.8.0 too.
  for c in $TRITON_BACKPORTS; do git diff --name-only "$c~1" "$c" -- "${part[@]}"; done | sort -u | xargs git checkout -q HEAD --
  for c in $TRITON_BACKPORTS; do git diff "$c~1" "$c" -- "${part[@]}" | git apply; done
  sed -i -E '/^    input = core\._promote_bfloat16_to_float32\(input\)$/d' "$std"
  ! grep -rq "_promote_bfloat16_to_float32" "$TRITON_ROOT/python/triton/language" \
    || { echo "Triton's widening of bf16 is not where setup/triton.sh expects it" >&2; exit 1; }
}

# The nvidia backend compiles a GSan CUDA runtime with clang++; nothing here runs it, so a stub
# that writes an empty module stands in for the clang++ the LLVM asset does not ship.
gsan_clangxx() {
  if [ -x "$LLVM_INSTALL/bin/clang++" ]; then echo "$LLVM_INSTALL/bin/clang++"; return 0; fi
  mkdir -p "$TRITON_BUILD"
  printf '%s\n' '#!/bin/sh' \
    'while [ $# -gt 1 ]; do [ "$1" = -o ] && { echo "; GSan runtime stub: this Triton was built without clang++" > "$2"; exit 0; }; shift; done; exit 1' \
    > "$TRITON_BUILD/gsan-stub-clang++"
  chmod +x "$TRITON_BUILD/gsan-stub-clang++"; echo "$TRITON_BUILD/gsan-stub-clang++"
}

# cmake 3.31, ninja and pybind11 in a venv, beside the distribution's cmake 3.26 that TOGSim keeps.
[ -x "$BUILD_TOOLS/bin/cmake" ] || { "$PYTHON" -m venv "$BUILD_TOOLS"; "$BUILD_TOOLS/bin/pip" install -q --upgrade pip; }
"$BUILD_TOOLS/bin/pip" install -q "cmake==3.31.6" ninja "pybind11==3.1.0"
BT=$BUILD_TOOLS

if want llvm; then
  if [ "$(cat "$LLVM_INSTALL/.llvm-sha" 2>/dev/null || true)" = "$LLVM_SHA" ]; then
    echo "  LLVM already at $LLVM_SHA"
  else
    rm -rf "$LLVM_INSTALL"; mkdir -p "$LLVM_INSTALL"
    # One asset per host architecture: llc runs here, so it is this machine's.
    case "$(uname -m)" in
      x86_64) LLVM_ARCH=x64 ;;
      aarch64) LLVM_ARCH=arm64 ;;
      *) echo "no LLVM install is published for a $(uname -m) host" >&2; exit 1 ;;
    esac
    SLUG="${LLVM_REPO#*github.com[:/]}"; SLUG="${SLUG%.git}"
    URL="https://github.com/$SLUG/releases/download/llvm23-${LLVM_SHA:0:12}/llvm-install-linux-$LLVM_ARCH.tar.gz"
    curl -fsSL --retry 3 "$URL" | tar -xz -C "$LLVM_INSTALL" --strip-components=1 \
      || { echo "no asset at $URL -- publish it from $SLUG first" >&2; exit 1; }
    echo "$LLVM_SHA" > "$LLVM_INSTALL/.llvm-sha"
  fi
  "$PYTHON" -m pip install -q "nanobind==$NANOBIND_VERSION" pybind11 PyYAML
  "$LLVM_INSTALL/bin/llc" --version | sed -n 2p
  test -d "$LLVM_INSTALL/python_packages/mlir_core/mlir"
fi

if want triton; then
  mkdir -p "$TRITON_ROOT"; cd "$TRITON_ROOT"
  [ -d .git ] || { git init -q; git remote add origin "$TRITON_REPO"; }
  if [ "$(git rev-parse HEAD 2>/dev/null || true)" != "$TRITON_SHA" ]; then
    git fetch -q --depth 1 origin "$TRITON_SHA"; git checkout -q FETCH_HEAD
  fi
  json
  numel_limit
  bf16_exponential
  bf16_extremes

  # -Wno-error=attributes: gluon_ir.cc's pybind11 fields warn under EXT=ON and the build is -Werror.
  LD="-B$LLVM_INSTALL/bin -fuse-ld=lld"
  "$BT/bin/cmake" -G Ninja -S "$TRITON_ROOT" -B "$TRITON_BUILD" -DCMAKE_MAKE_PROGRAM="$BT/bin/ninja" \
    -DCMAKE_BUILD_TYPE=TritonRelBuildWithAsserts \
    -DLLVM_SYSPATH="$LLVM_INSTALL" -DLLVM_DIR="$LLVM_INSTALL/lib/cmake/llvm" \
    -DMLIR_DIR="$LLVM_INSTALL/lib/cmake/mlir" -DLLD_DIR="$LLVM_INSTALL/lib/cmake/lld" \
    -DTRITON_EXT_ENABLED=ON -DCMAKE_CXX_FLAGS="-Wno-error=attributes" \
    -DTRITON_BUILD_UT=OFF -DTRITON_BUILD_PROTON=OFF -DTRITON_BUILD_PYTHON_MODULE=ON \
    -DTRITON_CODEGEN_BACKENDS="nvidia;amd" -DTRITON_WHEEL_DIR="$TRITON_BUILD/wheel" \
    -DTRITON_CACHE_PATH="$TRITON_BUILD/.triton-cache" -DTRITON_OFFLINE_BUILD=ON \
    -DJSON_SYSPATH="$JSON_INSTALL" -DTRITON_GSAN_CLANGXX="$(gsan_clangxx)" \
    -DPython3_EXECUTABLE="$PYTHON" -Dpybind11_DIR="$("$BT/bin/python" -m pybind11 --cmakedir)" \
    -DCMAKE_EXE_LINKER_FLAGS="$LD" -DCMAKE_SHARED_LINKER_FLAGS="$LD" -DCMAKE_MODULE_LINKER_FLAGS="$LD" >/dev/null
  # TableGen outputs first: libtriton.so misses an edge to some of them and a wide build races past.
  "$BT/bin/ninja" -C "$TRITON_BUILD" -j"$JOBS" \
    $("$BT/bin/ninja" -C "$TRITON_BUILD" -t targets all | sed -n 's/^\([^:]*\.inc\): .*/\1/p')
  "$BT/bin/ninja" -C "$TRITON_BUILD" -j"$JOBS" libtriton.so
  find "$TRITON_BUILD" -name '*.o' -delete

  # A link, not a copy: the extension links to this very file, and two copies would be two MLIRs.
  ln -sfn "$TRITON_BUILD/libtriton.so" "$TRITON_ROOT/python/triton/_C/libtriton.so"
  for b in amd nvidia; do
    ln -sfnT "$TRITON_ROOT/third_party/$b/backend" "$TRITON_ROOT/python/triton/backends/$b"
    for x in "$TRITON_ROOT/third_party/$b/language"/*; do
      ln -sfnT "$x" "$TRITON_ROOT/python/triton/language/extra/$(basename "$x")"
    done
  done
  echo "  $TRITON_BUILD/libtriton.so"
fi
