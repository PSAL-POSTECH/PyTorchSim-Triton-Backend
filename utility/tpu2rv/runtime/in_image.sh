#!/bin/sh
# in_image.sh <link|run|tog> <dir>...: runtime/steps.sh on the kernels built in these directories, here if this is the compiler's
# image, else in a container of it.
#   COPROCESSOR     the Coprocessor checkout whose v6e model runs (default: third_party/Coprocessor); built once a commit, in cache/
#   SIMULATORS      a directory with another gem5.opt and qemu-riscv64 than the image's
#   TPU2RV_IMAGE    the compiler's image (default: main's)
#   TPU2RV_DOCKER   what starts a container (default: docker run --rm)
set -e
H=$(cd "$(dirname "$0")/.." && pwd); what=$1; shift
COP=$(cd "${COPROCESSOR:-$H/../../third_party/Coprocessor}" && pwd)
V=$(git -C "$COP" rev-parse --short=12 HEAD)$(git -C "$COP" diff --quiet HEAD -- include src examples || echo "-dirty-$(git -C "$COP" diff HEAD -- include src examples | md5sum | cut -c1-8)")
[ -z "$SIMULATORS" ] || SIMULATORS=$(cd "$SIMULATORS" && pwd)
mkdir -p "$H/cache"
if [ -d /opt/coprocessor-env ]; then
  RT="$H/runtime" COP="$COP" LIB="$H/cache/libtpuv6e-$V.so" SIM="$SIMULATORS" exec bash "$H/runtime/steps.sh" "$what" "$@"
fi
chmod a+rwX "$H/cache" "$@"
n=0; for d; do n=$((n + 1)); set -- "$@" -v "$d:/d/$n"; done; shift $n
[ -z "$SIMULATORS" ] || set -- "$@" -v "$SIMULATORS:/sim:ro" -e SIM=/sim
dirs=$(seq -f /d/%g $n)
exec ${TPU2RV_DOCKER:-docker run --rm} -v "$H/runtime:/rt:ro" -v "$H/cache:/cache" -v "$COP:/cop:ro" "$@" \
  -e HOME=/tmp -e RT=/rt -e COP=/cop -e LIB="/cache/libtpuv6e-$V.so" --entrypoint bash \
  "${TPU2RV_IMAGE:-ghcr.io/psal-postech/pytorchsim-triton-backend:main}" /rt/steps.sh "$what" $dirs
