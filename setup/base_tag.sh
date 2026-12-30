#!/usr/bin/env bash
# The base image's tag: the triton tag it is FROM, its stages in the Dockerfile, the step they run, and the torch
# PyTorchSim's bundle names (its bundle.json, less the commits a new bundle moves).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
code() { grep -hvE '^\s*(#|$)' "$@"; }
stages=$(sed -n '/^# =* base =*$/,/^# =* toolchain =*$/p' setup/Dockerfile)
[ -n "$stages" ] || { echo "base_tag.sh: setup/Dockerfile has no base section" >&2; exit 1; }
{ setup/triton_tag.sh
  code setup/toolchain.sh
  code <<<"$stages"
  python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["torch"])' validation/pytorchsim/bundle.json
} | sha256sum | cut -c1-12
