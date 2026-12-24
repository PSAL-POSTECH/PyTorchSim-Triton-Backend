#!/usr/bin/env bash
# The prebuilt image's tag: the toolchain tag it is FROM, the steps it runs, its stages in the Dockerfile,
# what those steps build -- the Coprocessor submodule's tree and the files the prebuilt stage copies --
# and the torch PyTorchSim's bundle names (its bundle.json, less the commits a new bundle moves).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -z "$(git -C third_party/Coprocessor rev-parse --show-prefix 2>/dev/null || echo none)" ] || {
  echo "prebuilt_tag.sh: third_party/Coprocessor is not a checked-out submodule; run git submodule update --init third_party/Coprocessor" >&2
  exit 1
}
code() { grep -hvE '^\s*(#|$)' "$@"; }
stages=$(sed -n '/^# =* prebuilt =*$/,/^# =* compiler =*$/p' setup/Dockerfile)
[ -n "$stages" ] || { echo "prebuilt_tag.sh: setup/Dockerfile has no prebuilt section" >&2; exit 1; }
P=pytorchsim_triton_compiler
{ setup/toolchain_tag.sh
  code setup/toolchain.sh setup/versions.env
  code <<<"$stages"
  git -C third_party/Coprocessor rev-parse 'HEAD^{tree}'
  python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["torch"])' validation/pytorchsim/bundle.json
  for path in $P/__init__.py $P/pipeline/__init__.py $P/pipeline/toolchain.py $P/pipeline/stage.py \
              $P/pipeline/stats.py $P/pipeline/timer.py $P/pipeline/parallel_stage.py $P/contract/__init__.py \
              $P/contract/machine.py \
              $P/contract/target.py $P/contract/failure.py $P/contract/stage_error.py $P/contract/stop.py \
              $P/dialect/src $P/targets $P/triton_extension/CMakeLists.txt $P/triton_extension/include $P/triton_extension/lib; do
    git rev-parse "HEAD:$path"
  done
} | sha256sum | cut -c1-12
