# steps.sh <link|run|tog> <dir>..., in the compiler's image: `link` makes the two programs of every tile's kernel.S, `run` runs
# them, `tog` runs the kernels' TOGs. A step's log is <step>.log where it works. RT, COP, LIB, SIM: as in_image.sh gives them.
what=$1; shift
export C=/opt/coprocessor-env; export GCC=$C/riscv/bin/riscv64-unknown-elf-gcc TOG=/workspace/pytorchsim-triton-compiler/third_party/TOGSim
export G=${SIM:+$SIM/gem5.opt} Q=${SIM:+$SIM/qemu-riscv64} RT COP LIB
: "${G:=$C/gem5/build/RISCV/gem5.opt}" "${Q:=$C/qemu/bin/qemu-riscv64}"
link() { cd $1 && $GCC -c -march=rv64gcv_zfh -mabi=lp64d kernel.S -o kernel.o || return
  for t in values timing; do
    $GCC -specs $C/riscv-musl/lib/elf-gcc.specs -static -no-pie -O2 -march=rv64gc -mabi=lp64d $([ $t = timing ] && echo -DTIMED) -I. $RT/main.c kernel.o \
      -Wl,--section-start=.spad=0x40000000 -o $t.elf || return
  done; rm -f kernel.o; }
run() { cd $1 || return
  [ ! -f in.raw ] || PYTORCHSIM_EXTLIB=$LIB PYTORCHSIM_MACHINE_CONFIG=$1/../../machine.yml PYTORCHSIM_BASE_PATH=$1 $Q values.elf in.raw out.raw || return
  $G -r --stdout-file=sto.log -d gem5 $COP/examples/tpuv6e/gem5/machine.py -c $1/timing.elf --model $LIB --machine-config $1/../../machine.yml; }
tog() { cd $1 && g++ -std=c++20 -shared -fPIC -O1 -I$TOG/include tog.cpp -o tog.so && cd $TOG &&
  build/bin/Simulator --config configs/tpuv6e.yml --tog_so $1/tog.so --cycle_table $1/cycles.tsv --unit_table /dev/null; }
export -f link run tog
if [ $what = run ] && [ ! -f $LIB ]; then
  [ $(uname -m) != x86_64 ] || X86="-mavx2 -mfma"
  (cd $COP && g++ -std=c++17 -O3 -DNDEBUG -fPIC -shared -fvisibility=hidden -fvisibility-inlines-hidden -ffp-contract=off $X86 -Iinclude -Iexamples \
    examples/tpuv6e/tpuv6e.cc src/cp.cc -o $LIB.$$ -lmvec -lm) && mv $LIB.$$ $LIB || exit 1
fi
if [ $what = tog ]; then for d; do echo $d/tog; done; else for d; do ls -S $d/tiles/*/kernel.S; done | xargs -n 1 dirname; fi |
  xargs -P 4 -I{} bash -c "$what {} > {}/$what.log 2>&1"
r=$?; chmod -R a+rwX "$@" ${LIB%/*}; exit $r
