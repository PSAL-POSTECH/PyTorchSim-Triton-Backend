#!/usr/bin/env bash
# The tag of one of setup/Dockerfile's images: a hash of its section there, of what the section copies from the tree,
# and of the tags of the images it is FROM. An image is built when one of these changes, and else taken from the
# registry.
#   setup/image_tag.sh triton|base|toolchain|prebuilt
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source setup/versions.env
die() { echo "image_tag.sh: $*" >&2; exit 1; }
code() { grep -vE '^\s*(#|$)' "$@"; }

content() {  # of a path of the tree
  case "$1" in
    validation/pytorchsim/bundle.json)  # its one field that the build reads; the others change with every pin of it
      python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["torch"])' "$1" ;;
    setup/*) code "$1" ;;
    third_party/TOGSim | third_party/Coprocessor)
      [ -e "$1/.git" ] || die "$1 is not checked out; run git submodule update --init $1"
      git -C "$1" rev-parse 'HEAD^{tree}' ;;
    *) git -C "$(dirname "$1")" rev-parse "HEAD:./$(basename "$1")" ;;
  esac
}

tag() {  # of the image $1
  local steps from paths i
  steps=$(sed -n "/^# =* $1 =*\$/,/^# =\{9\}/p" setup/Dockerfile | code | sed -e ':a' -e '/\\$/{N;s/\\\n//;ba' -e '}')
  ! grep -iE '^add |--mount=type=bind' <<<"$steps" >&2 || die "the $1 section reads files by other means than COPY"
  from=$(sed -nE 's/^FROM \$\{([A-Z_]+)_IMAGE\}.*/\1/p' <<<"$steps" | sort -u)
  paths=$(awk 'tolower($1) == "copy" && $2 !~ /^--from/ {for (i = 2; i < NF; i++) print $i}' <<<"$steps")
  [ -n "$from" ] || die "setup/Dockerfile has no $1 section"
  { echo "$steps"
    for i in $from; do [ "$i" = COPROCESSOR_ENV ] && echo "$COPROCESSOR_ENV_IMAGE" || tag "${i,,}"; done
    for i in $paths; do content "$i"; done
  } | sha256sum | cut -c1-12
}

tag "${1:?triton, base, toolchain or prebuilt}"
