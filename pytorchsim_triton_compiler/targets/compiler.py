"""What a target answers (Target), the base of the one class each target's backend/compiler.py defines, as a
Triton backend's compiler.py defines its BaseBackend subclass; the passes ask it through targets.target()."""
import abc

from ..contract.target import TargetError


def _in_scratchpad(value):
    from ..passes.utils.bank_layout import in_scratchpad
    return in_scratchpad(value.type)


class PassGateError(TargetError):
    """The subtarget's target cannot run the pipelines as declared."""


class Target(abc.ABC):
    """What a target answers: its passes (LOWER_PASSES, TO_CUSTOM), the codegen that builds its output (CODEGEN), and
    its dialect and DMA descriptor where it has them; a target is refused when made without an abstract member, and an
    op its passes leave is refused where they end (passes.TargetPasses)."""

    # Data movement: the DMA and its descriptor; a target with none (the host's) states none of these.
    DMA_DIMS = None
    INDEX_KEY = None

    def read_bank(self, module, source, lane, offset, subtarget):
        """The element of scratchpad buffer `source` at element `offset` (index value, its static offset in) of lane
        `lane`'s bank (index value; None: the buffer's one bank), read by an op the kernel runs."""
        raise NotImplementedError(f"{type(self).__name__} reads no lane's bank")

    def is_dma_instruction(self, op):
        """Whether `op` is one of the instructions the target's DMA is written with; none here."""
        return False

    def dma_descriptor(self, op):
        """The descriptor operand of `op`, the instruction that configures a DMA from it; None for any other op."""
        return None

    def insn(self, func7, rs1, rs2):
        """The DMA instruction as inline asm spells it."""
        raise NotImplementedError(f"{type(self).__name__} has no DMA instruction")

    def walk(self, op, vectorlane):
        """(dims, DRAM strides, lead) a transfer's descriptor walks: what TOGSim times."""
        raise NotImplementedError(f"{type(self).__name__} has no DMA descriptor")

    def sram_footprints(self, op, vectorlane, interval_of):
        """What a transfer touches in each lane's bank, as its descriptor states it: nothing known here."""
        return [(v, None) for v in op.operands if _in_scratchpad(v)]

    # The target's own passes, each a module with run(module, **opts), in the order they run.
    @property
    @abc.abstractmethod
    def LOWER_PASSES(self):
        """The passes that lower every pytorchsim op the target computes (layout converts, dots, reductions,
        gathers, lane ids) to ops of its own or to plain ones."""

    TRANSPOSED_WEIGHTS = False
    """Whether the matrix unit pushes weights transposed: the anchor then keeps a transposed B's K on the lanes
    (its transposed-weights option) and the matmul lowering pushes it so."""

    FP8_WEIGHTS = False
    """Whether the matrix unit takes 8-bit float weights under wider inputs: fold_widen_into_dot then hands a dot
    the 8-bit B its extf widened, and the matmul lowering pushes it in its own format."""

    K_BOUND_WEIGHTS = False
    """Whether the matrix unit's weights may be masked past a run-time row as they are pushed: fold_row_mask_into_dot
    then hands a dot the tile a select by k < bound made zero past the bound, and its bound (the dot's k_bound)."""

    def converts_fp8(self, subtarget):
        """Whether the target's own units convert 8-bit floats on `subtarget`, whose isa need not then name the
        convert extension (contract.target.FP8_EXTENSION); a convert they leave is fp8_to_zvfp8's, which refuses it
        on a machine without the extension. No here."""
        return False

    @property
    @abc.abstractmethod
    def TO_CUSTOM(self):
        """The target-specific layer, in order: common passes and the TargetPasses marker (passes.lower.TARGET_LOWER)
        where LOWER_PASSES run."""

    CODEGEN = "riscv"
    """The codegen (codegen/<name>/) that lowers this target's output to LLVM and builds it."""

    DIALECT = None

    # Speed.

    def max_lmul(self, loop):
        """The widest LMUL `loop` may take for what it computes; None: the kernel's."""
        return None
