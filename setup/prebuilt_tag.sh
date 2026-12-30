#!/usr/bin/env bash
# The prebuilt image's tag: the base tag it is FROM, the toolchain tag it builds in, the steps it runs, its stages in
# the Dockerfile, and what those steps build -- the Coprocessor submodule's tree and the files the prebuilt stage copies.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -z "$(git -C third_party/Coprocessor rev-parse --show-prefix 2>/dev/null || echo none)" ] || {
  echo "prebuilt_tag.sh: third_party/Coprocessor is not a checked-out submodule; run git submodule update --init third_party/Coprocessor" >&2
  exit 1
}
code() { grep -hvE '^\s*(#|$)' "$@"; }
stages=$(sed -n '/^# =* prebuilt =*$/,/^# =* compiler =*$/p' setup/Dockerfile)
[ -n "$stages" ] || { echo "prebuilt_tag.sh: setup/Dockerfile has no prebuilt section" >&2; exit 1; }
# What the stages' COPY lines take from the tree, but for the three that are taken below by what decides them.
copied=$(sed -e ':a' -e '/\\$/{N;s/\\\n//;ta' -e '}' <<<"$stages" |
  awk '$1 == "COPY" && $2 !~ /^--from/ {for (i = 2; i < NF; i++) print $i}' |
  grep -vxE 'setup/(versions\.env|toolchain\.sh)|third_party/Coprocessor')
{ setup/base_tag.sh
  setup/toolchain_tag.sh
  code setup/toolchain.sh setup/versions.env
  code <<<"$stages"
  git -C third_party/Coprocessor rev-parse 'HEAD^{tree}'
  for path in $copied; do git rev-parse "HEAD:$path"; done
} | sha256sum | cut -c1-12
