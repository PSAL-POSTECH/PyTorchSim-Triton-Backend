#!/bin/sh
# usage: declcheck.sh <out dir> <run>...      run = name:lib:decl:spec
#   Differential check of the generic scheduler's unit declarations against the C++ unit models (declcheck.py), run
#   where the compiler's tree and a Coprocessor build are (e.g. the compiler image). lib: a Coprocessor model library
#   (e.g. $PYTORCHSIM_COPROCESSOR_BUILD/libtpuv6e.so); decl: a unit name (generic_sched/units/<name>.py) or a path;
#   spec: specs/<x>.py. Env: SEEDS (1,2,3), NSEQ (256), DJOBS (8). Writes <out>/<name>/ per run, <out>/tables/
#   (summarize.py), <out>/run.log. Refuses an existing <out>.
D=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$D/../../.." && pwd)
O=$1; shift
[ -e "$O" ] && { echo "$O exists: pick a new one" >&2; exit 1; }
mkdir -p "$O"
g++ -std=gnu++17 -O2 -I"$ROOT/third_party/Coprocessor/include" "$D/diffh.cc" -ldl -o "$O/diffh" > "$O/build.log" 2>&1 \
  || { cat "$O/build.log"; exit 1; }
dirs=""; rc=0
for r in "$@"; do
  name=${r%%:*}; rest=${r#*:}; lib=${rest%%:*}; rest=${rest#*:}; decl=${rest%%:*}; spec=${rest#*:}
  echo "== $name lib=$lib decl=$decl spec=$spec $(date +%T)" >> "$O/run.log"
  DIFFH="$O/diffh" python3 "$D/declcheck.py" --lib "$lib" --decl "$decl" --spec "$spec" --out "$O/$name" \
    --seeds "${SEEDS:-1,2,3}" --nseq "${NSEQ:-256}" --jobs "${DJOBS:-8}" >> "$O/run.log" 2>&1 || rc=1
  echo "rc=$? $(date +%T)" >> "$O/run.log"
  dirs="$dirs $O/$name"
done
python3 "$D/summarize.py" "$O/tables" $dirs >> "$O/run.log" 2>&1 || rc=1
tail -30 "$O/run.log"
exit $rc
