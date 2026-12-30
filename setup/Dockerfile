# syntax=docker/dockerfile:1.7
# Six stages, each running steps of the scripts beside this file; each is FROM the one before but toolchain (FROM
# triton) and prebuilt (FROM base, with what it builds in the toolchain). All but system and compiler are images of
# their own, tagged by setup/image_tag.sh with a hash of what they are built from, and built when it changes:
#   system     FROM the Coprocessor environment image (QEMU, gem5, RISC-V toolchain):
#              the distribution layer (setup/system.sh)
#   triton     LLVM 23 downloaded, triton v3.8.0 built (setup/triton.sh), by .github/workflows/triton-image.yml alone
#   base       the triton image less what only builds, and PyTorchSim's torch, in five layers
#   toolchain  TOGSim, the third_party/TOGSim submodule (setup/togsim.sh)
#   prebuilt   the base with TOGSim, the accelerator model, the dialect and the extension
#   compiler   the compiler's checkout over the prebuilt image; doctor + smoke -- every push. It is also what
#              PyTorchSim's CI pulls (<sha>-runtime): its torch is the one PyTorchSim states.
# Locally: docker build -f setup/Dockerfile --target compiler \
#            --build-arg COPROCESSOR_ENV_IMAGE=$(. setup/versions.env; echo $COPROCESSOR_ENV_IMAGE) .
# CI (.github/workflows/images.yml) passes TRITON_IMAGE / BASE_IMAGE / TOOLCHAIN_IMAGE / PREBUILT_IMAGE to start above
# a stage in the registry; COPROCESSOR_ENV_IMAGE=scratch then, since FROM may not be blank and `system` is never built.
ARG COPROCESSOR_ENV_IMAGE=scratch
ARG SYSTEM_IMAGE=system
ARG TRITON_IMAGE=triton
ARG BASE_IMAGE=base
ARG TOOLCHAIN_IMAGE=toolchain
ARG PREBUILT_IMAGE=prebuilt

# =============================================================== system ======
FROM ${COPROCESSOR_ENV_IMAGE} AS system

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /workspace

# Only what system.sh reads (versions.env reads the submodule's, so that file comes too).
COPY setup/system.sh setup/versions.env /workspace/pytorchsim-triton-compiler/setup/
COPY third_party/Coprocessor/setup/versions.env /workspace/pytorchsim-triton-compiler/third_party/Coprocessor/setup/versions.env
RUN /workspace/pytorchsim-triton-compiler/setup/system.sh

# =============================================================== triton ======
FROM ${SYSTEM_IMAGE} AS triton

ARG JOBS=24
WORKDIR /workspace

COPY setup/versions.env setup/toolchain.sh setup/triton.sh /workspace/pytorchsim-triton-compiler/setup/

RUN /workspace/pytorchsim-triton-compiler/setup/toolchain.sh -j ${JOBS} llvm triton

# ================================================================= base ======
# What of the triton image the compiler runs on, and PyTorchSim's torch: 1 GB that a new TOGSim, model or dialect leaves
# as it is, so none of it is pushed or pulled again with them.
#
# Deleted here, then copied up FROM scratch, so the deleted bytes are in no layer at all:
#   LLVM 23's install but llc, opt, mlir-translate (toolchain.py's LLVM_BIN) and its python_packages
#     (the MLIR bindings); lib, include, src, share are what the dialect and the extension build against
#   the LLVM 22 (clang) the Coprocessor environment carries beside its RISC-V GCC, which is the one
#     the route calls (toolchain.py's RISCV_*)
#   libtriton.so's debug info (TritonRelBuildWithAsserts, setup/triton.sh)
#   what built the images: build-tools, nlohmann-json, triton's .git, conan's packages, pip's cache
# torch: the smoke cases take their reference values from it, and PyTorchSim runs on it.
FROM ${TRITON_IMAGE} AS base-tree
COPY setup/versions.env setup/toolchain.sh /workspace/pytorchsim-triton-compiler/setup/
COPY validation/pytorchsim/bundle.json /workspace/pytorchsim-triton-compiler/validation/pytorchsim/bundle.json
RUN /workspace/pytorchsim-triton-compiler/setup/toolchain.sh torch && rm -rf /workspace/pytorchsim-triton-compiler
RUN I=/opt/pytorchsim/llvm-project/build/install && R=/opt/coprocessor-env/riscv && \
    find "$I/bin" -mindepth 1 -maxdepth 1 ! -name llc ! -name opt ! -name mlir-translate -exec rm -rf {} + && \
    rm -rf "$I/lib" "$I/include" "$I/src" "$I/share" && \
    find "$R/bin" -mindepth 1 -maxdepth 1 \( ! -name 'riscv64-unknown-elf-*' -o -name 'riscv64-unknown-elf-clang*' \) \
        -exec rm -rf {} + && \
    rm -rf "$R"/lib/libclang.so* "$R"/lib/libLTO.so* "$R"/lib/libRemarks.so* "$R/lib/LLVMgold.so" \
           "$R/lib/clang" "$R/lib/cmake" "$R/lib/libear" "$R/lib/libscanbuild" && \
    strip --strip-debug /opt/pytorchsim/triton-src/build/libtriton.so && \
    rm -rf /opt/pytorchsim/build-tools /opt/pytorchsim/nlohmann-json /opt/pytorchsim/triton-src/.git /root/.conan /root/.cache

# The tree less its four big directories, which go up as layers of their own: no blob is most of the image,
# and the five download side by side.
FROM base-tree AS base-rest
RUN rm -rf /opt/coprocessor-env /opt/pytorchsim/llvm-project /opt/pytorchsim/triton-src /usr/local/lib/python3.11/dist-packages/torch

FROM scratch AS base
COPY --from=base-rest / /
COPY --from=base-tree /usr/local/lib/python3.11/dist-packages/torch /usr/local/lib/python3.11/dist-packages/torch
COPY --from=base-tree /opt/coprocessor-env /opt/coprocessor-env
COPY --from=base-tree /opt/pytorchsim/llvm-project /opt/pytorchsim/llvm-project
COPY --from=base-tree /opt/pytorchsim/triton-src /opt/pytorchsim/triton-src
# The triton image's config, which a copy of its tree does not carry.
ENV PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    COPROCESSOR_ENV_ROOT=/opt/coprocessor-env \
    DEBIAN_FRONTEND=noninteractive
WORKDIR /workspace
CMD ["/bin/bash"]

# ============================================================ toolchain ======
FROM ${TRITON_IMAGE} AS toolchain

ARG JOBS=24
ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /workspace

# TOGSim is built where the compiler looks for it: in the submodule's tree, under the checkout the
# compiler stage copies over it (the build directory is not in the context, so it stays).
COPY setup/versions.env setup/togsim.sh /workspace/pytorchsim-triton-compiler/setup/
COPY third_party/TOGSim /workspace/pytorchsim-triton-compiler/third_party/TOGSim
RUN /workspace/pytorchsim-triton-compiler/setup/togsim.sh -j ${JOBS}

# ============================================================= prebuilt ======
# What the compiler builds and does not change per push: the accelerator model, the pytorchsim dialect and the
# extension, from only what toolchain.sh's vcix, dialect and ext steps read (setup/image_tag.sh takes the
# list from here). Their builds are outside the checkout; ext links two names in triton-src into it, which the compiler
# stage's copy fills. The vcix step imports the package for target.models(), hence its files.
FROM ${TOOLCHAIN_IMAGE} AS prebuilt-build

ARG JOBS=24
WORKDIR /workspace

COPY setup/versions.env setup/toolchain.sh /workspace/pytorchsim-triton-compiler/setup/
COPY third_party/Coprocessor /workspace/pytorchsim-triton-compiler/third_party/Coprocessor
COPY pytorchsim_triton_compiler/__init__.py /workspace/pytorchsim-triton-compiler/pytorchsim_triton_compiler/
COPY pytorchsim_triton_compiler/contract/__init__.py pytorchsim_triton_compiler/contract/machine.py \
     pytorchsim_triton_compiler/contract/target.py pytorchsim_triton_compiler/contract/failure.py \
     pytorchsim_triton_compiler/contract/stage_error.py pytorchsim_triton_compiler/contract/stop.py \
     /workspace/pytorchsim-triton-compiler/pytorchsim_triton_compiler/contract/
COPY pytorchsim_triton_compiler/pipeline/__init__.py pytorchsim_triton_compiler/pipeline/toolchain.py \
     pytorchsim_triton_compiler/pipeline/stage.py pytorchsim_triton_compiler/pipeline/stats.py \
     pytorchsim_triton_compiler/pipeline/timer.py pytorchsim_triton_compiler/pipeline/parallel_stage.py \
     /workspace/pytorchsim-triton-compiler/pytorchsim_triton_compiler/pipeline/
COPY pytorchsim_triton_compiler/pipeline/target_specific/__init__.py \
     /workspace/pytorchsim-triton-compiler/pytorchsim_triton_compiler/pipeline/target_specific/
COPY pytorchsim_triton_compiler/pipeline/target_specific/tpu/__init__.py \
     pytorchsim_triton_compiler/pipeline/target_specific/tpu/compiler.py \
     /workspace/pytorchsim-triton-compiler/pytorchsim_triton_compiler/pipeline/target_specific/tpu/
COPY pytorchsim_triton_compiler/pipeline/target_specific/host/__init__.py \
     pytorchsim_triton_compiler/pipeline/target_specific/host/compiler.py \
     /workspace/pytorchsim-triton-compiler/pytorchsim_triton_compiler/pipeline/target_specific/host/
COPY pytorchsim_triton_compiler/dialect/src /workspace/pytorchsim-triton-compiler/pytorchsim_triton_compiler/dialect/src
COPY pytorchsim_triton_compiler/targets /workspace/pytorchsim-triton-compiler/pytorchsim_triton_compiler/targets
COPY pytorchsim_triton_compiler/triton_extension/CMakeLists.txt \
     /workspace/pytorchsim-triton-compiler/pytorchsim_triton_compiler/triton_extension/
COPY pytorchsim_triton_compiler/triton_extension/include \
     /workspace/pytorchsim-triton-compiler/pytorchsim_triton_compiler/triton_extension/include
COPY pytorchsim_triton_compiler/triton_extension/lib \
     /workspace/pytorchsim-triton-compiler/pytorchsim_triton_compiler/triton_extension/lib
RUN /workspace/pytorchsim-triton-compiler/setup/toolchain.sh -j ${JOBS} vcix dialect ext && \
    mkdir /built && cd / && cp -a --parents workspace/pytorchsim-triton-compiler/third_party \
        opt/pytorchsim/coprocessor-build opt/pytorchsim/pytorchsim-dialect-build opt/pytorchsim/pytorchsim-triton-ext-build \
        opt/pytorchsim/triton-src/python/triton/backends/pytorchsim \
        opt/pytorchsim/triton-src/python/triton/language/extra/pytorchsim /built

# Over the base, only what the toolchain stage and the one above built, and the two links ext makes in triton-src.
FROM ${BASE_IMAGE} AS prebuilt
COPY --from=prebuilt-build /built/ /
# The tree is the compiler's defaults (/opt/pytorchsim, /opt/coprocessor-env); the machine is a choice.
ENV PYTORCHSIM_COMPILE_TARGET=tpuv6e

# ============================================================= compiler ======
# CI times the kernels in the prebuilt image, the tree laid over it: what a run depends on, an ENV say, goes there.
FROM ${PREBUILT_IMAGE} AS compiler
WORKDIR /workspace

COPY . /workspace/pytorchsim-triton-compiler
RUN cd /workspace/pytorchsim-triton-compiler && python3 -m pip install --no-deps -e .

# doctor: everything is where the compiler looks. smoke/: the route runs down each lowering --
# elementwise (add, mul, relu), the matrix unit (gemm, bmm, int8 gemm and its dequantizing
# epilogue), the vector reduction (reduce). Every smoke kernel passes, however many there are.
RUN python3 /workspace/pytorchsim-triton-compiler/pytorchsim-triton-compiler doctor && \
    cd /workspace/pytorchsim-triton-compiler && \
    n=$(ls tests/cases/smoke/*.py | wc -l) && \
    python3 tests/run.py tests/cases/smoke/*.py --no-baseline -j 6 --workdir /tmp/smoke \
        | tee /tmp/smoke.out && grep -q "^$n of $n passing" /tmp/smoke.out && rm -rf /tmp/smoke /tmp/smoke.out
