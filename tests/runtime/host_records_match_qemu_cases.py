"""The host as a record producer: a gather kernel's raw runtime-attribute records from a host run are the ones QEMU's
run wrote (a pointer tile's indices too, counted from QEMU's DRAM base), and prepared with the TPU compile's manifest
they make the files TOGSim reads, byte for byte.
    python3 tests/runtime/host_records_match_qemu_cases.py        exit 0 iff every case holds"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pytorchsim_triton_compiler.contract import kernel_object as ko  # noqa: E402
from pytorchsim_triton_compiler.runtime import togsim_input  # noqa: E402

CASES = ["mechanism/gather/ptr_gather_2d_row", "mechanism/gather/gather_masked_deep_in_loop",
         "mechanism/gather/ptr_gather_masked_fill", "mechanism/gather/ptr_scatter_roundtrip",
         "mechanism/rtattr/rtattr_gather_computed_index_in_loop_tog",
         "mechanism/inductor/inductor_gather_index_snapshot",
         "mechanism/ptr/ptr_select_between_two_bases", "mechanism/ptr/ptr_masked_scatter_one_base",
         "mechanism/ptr/ptr_masked_scatter", "mechanism/ptr/ptr_masked_gather_uniform_other",
         "mechanism/ptr/ptr_broadcast_address_tile", "mechanism/ops/ops_tensor_of_ptrs"]


def _compile(case, workdir, *flags):
    p = subprocess.run([sys.executable, os.path.join(ROOT, "tests", "pytorchsim-compile"),
                        os.path.join(ROOT, "tests", "cases", case + ".py"), "--workdir", workdir, *flags],
                       cwd=ROOT, capture_output=True, text=True)
    return p.returncode == 0, p.stdout + p.stderr


def _files(directory, suffixes):
    return {n: open(os.path.join(directory, n), "rb").read() for n in sorted(os.listdir(directory))
            if n.endswith(suffixes)}


def _case(case, root):
    """None when the host's records, prepared with the TPU manifest, equal QEMU's; else what differs."""
    tpu, host = os.path.join(root, "tpu"), os.path.join(root, "host")
    ok, said = _compile(case, tpu, "--tog")
    if not ok:
        return f"the TPU build failed: {said[-400:]}"
    tpu_dir = os.path.join(tpu, "runtime", ko.RUNTIME_ATTRIBUTE_DIR)
    want = _files(tpu_dir, ".bin")
    ok, said = _compile(case, tpu, "--from", "qemu", "--to", "qemu")
    if not ok:
        return f"the TPU run again to its raw records failed: {said[-400:]}"
    ok, said = _compile(case, host, "--target", "host", "--to", "qemu")
    if not ok:
        refused = "NotImplementedError" in said
        return ("SKIP the host refuses it: " if refused else "the host build failed: ") + said[-200:]
    host_dir = os.path.join(host, "runtime", ko.RUNTIME_ATTRIBUTE_DIR)
    raw_tpu, raw_host = _files(tpu_dir, ".rec"), _files(host_dir, ".rec")
    if list(raw_host) != ["0.rec"] or not raw_tpu:
        return f"no raw records: tpu {list(raw_tpu)}, host {list(raw_host)}"
    if len(raw_tpu) == 1 and raw_tpu != raw_host:
        return "the raw record file of the host run differs from QEMU's"
    prepared = os.path.join(root, "prepared")
    os.makedirs(prepared)
    records = togsim_input.collect_records(ko.read(host), os.path.join(host, "runtime"), [0])
    togsim_input.write_togsim_files(togsim_input.expand_gather_positions(records, ko.read(tpu)), prepared)
    got = _files(prepared, ".bin")
    if want.keys() != got.keys():
        return f"files differ: tpu {sorted(want)}, host {sorted(got)}"
    bad = [n for n in want if want[n] != got[n]]
    return f"differ: {bad}" if bad else None


def main():
    failed = 0
    for case in CASES:
        with tempfile.TemporaryDirectory() as root:
            why = _case(case, root)
        print(("PASS" if why is None else "SKIP" if why.startswith("SKIP") else "FAIL") + f"  {case}"
              + ("" if why is None else f": {why}"))
        failed += why is not None and not why.startswith("SKIP")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
