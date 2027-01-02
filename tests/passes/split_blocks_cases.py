"""llc keeps the order of a block's instructions whatever the number of values that live at once, once split_blocks has cut
it, and a phi names the last piece of the block it takes a value from.
    python3 tests/passes/split_blocks_cases.py        exit 0 iff every case holds"""
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402
from pytorchsim_triton_compiler.pipeline.codegen.riscv import build, split_blocks  # noqa: E402


def _sums(n):
    """`n` loads, each doubled at once, and the doubles stored behind the last."""
    lines = [f"  %p{i} = getelementptr i8, ptr %0, i64 {32 * i}\n  %x{i} = load <8 x float>, ptr %p{i}, align 32\n"
             f"  %y{i} = fadd <8 x float> %x{i}, %x{i}" for i in range(n)]
    lines += [f"  store <8 x float> %y{i}, ptr %p{i}, align 32" for i in range(n)]
    return "define void @f(ptr %0) {\n" + "\n".join(lines) + "\n  ret void\n}"


def _mir(ll):
    """llc's MIR of `ll` behind its instruction selection."""
    done = subprocess.run([toolchain.LLC, "-march=riscv64", "-mattr=+v,+zvl256b", "-O3", "--riscv-v-vector-bits-max=256",
                           *build.LLC_SCHEDULE_FLAGS, build.LLC_KEEPS_BLOCKS, "-stop-after=finalize-isel", "-", "-o", "-"],
                          input=ll, capture_output=True, text=True, check=True)
    return done.stdout


def _selected(mir):
    """The vector loads and sums of `mir` in their order."""
    return re.findall(r"= .*?\b(VL1RE32_V|PseudoVLE32_V|PseudoVFADD)", mir)


def llc_keeps_the_order_of_a_block_whose_values_all_wait():
    ll = _sums(2 * split_blocks.BLOCK)
    kept = _selected(_mir(split_blocks.split(ll)))
    assert len(kept) == 4 * split_blocks.BLOCK, len(kept)
    assert all("VFADD" in x for x in kept[1::2]) and not any("VFADD" in x for x in kept[::2])


def a_short_block_is_left_as_it_is():
    ll = _sums(split_blocks.BLOCK // 5)
    assert split_blocks.split(ll) == ll


def a_phi_names_the_last_piece():
    body = "\n".join(f"  %a{i} = add i64 %0, {i}" for i in range(split_blocks.BLOCK + 1))
    ll = split_blocks.split("define i64 @f(i64 %0) {\n" + body + "\n  br label %2\n\n2:\n  %3 = phi i64 [ 0, %1 ], [ %4, %2 ]\n"
                            "  %x = phi [2 x i64] [ [i64 3, i64 1], %1 ], [ %x, %2 ]\n"
                            "  %4 = add i64 %3, 1\n  %5 = icmp eq i64 %4, 9\n  br i1 %5, label %6, label %2\n\n6:\n"
                            "  ret i64 %4\n}")
    piece = re.search(r"^(split\d+):$", ll, re.M)[1]
    assert f"%3 = phi i64 [ 0, %{piece} ], [ %4, %2 ]" in ll, ll[-300:]
    assert f"%x = phi [2 x i64] [ [i64 3, i64 1], %{piece} ], [ %x, %2 ]" in ll, ll[-300:]


def _loop(first):
    """The blocks behind llc and behind `join` of a loop that starts with the lines `first`, before many loads."""
    body = "\n".join([*first, *(f"  %a{i} = load volatile i64, ptr %0" for i in range(3 * split_blocks.BLOCK))])
    cut = _mir(split_blocks.split("define void @f(ptr %0) {\n  br label %2\n\n2:\n" + body + "\n  %3 = icmp eq i64 %a0, %a9\n"
                                  "  br i1 %3, label %4, label %2\n\n4:\n  ret void\n}"))
    whole = split_blocks.join(cut)
    assert re.findall("= LD .*", whole) == re.findall("= LD .*", cut)
    held, = [b for b in whole.split("\n  bb.")[1:] if "= LD " in b]
    assert f"%bb.{re.match('[0-9]+', held)[0]}(" in re.search("successors: (.*)", held)[1], held[:300]
    return [len(re.findall(r"^  bb\.\d+", x, re.M)) for x in (cut, whole)]


def the_parts_of_a_block_are_one_again_behind_llc():
    assert _loop([]) == [6, 3], _loop([])


def a_part_the_loop_goes_back_to_stays_a_block():
    # llc leaves nothing of the first part, whose sums nothing reads: the second is where the loop starts.
    cut, whole = _loop([f"  %b{i} = add i64 1, {i}" for i in range(split_blocks.BLOCK)])
    assert cut > whole <= 4, (cut, whole)


def llc_copies_a_register_whole():
    # two masks that wait together: each goes to v0 before its select
    ll = ("define <8 x float> @f(<8 x float> %0, <8 x float> %1) {\n  %a = fcmp olt <8 x float> %0, %1\n"
          "  %b = fcmp olt <8 x float> %1, zeroinitializer\n  %c = select <8 x i1> %a, <8 x float> %0, <8 x float> %1\n"
          "  %d = select <8 x i1> %b, <8 x float> %c, <8 x float> %0\n  %e = select <8 x i1> %a, <8 x float> %d, <8 x float> %1\n"
          "  ret <8 x float> %e\n}")
    done = subprocess.run([toolchain.LLC, "-march=riscv64", "-mattr=+v,+zvl256b", "-O3", "--riscv-v-vector-bits-max=256",
                           *build.LLC_SCHEDULE_FLAGS, build.LLC_MOVES_REGISTERS, "-", "-o", "-"],
                          input=ll, capture_output=True, text=True, check=True).stdout
    assert "vmv1r.v" in done and "vmv.v.v" not in done, done


CASES = [llc_keeps_the_order_of_a_block_whose_values_all_wait, a_short_block_is_left_as_it_is, a_phi_names_the_last_piece,
         the_parts_of_a_block_are_one_again_behind_llc, a_part_the_loop_goes_back_to_stays_a_block,
         llc_copies_a_register_whole]


def main():
    bad = 0
    for case in CASES:
        try:
            case()
            print(f"ok    {case.__name__}")
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:300]}")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
