"""tpu-lower-transfer: every pytorchsim.transfer replaced by the togsim.transfer record the TOG reads, which holds the
TPU's DMA (lower_dma) the transfer is written as, and the dims, DRAM strides, lead and lane dim its descriptor
walks. After it no pytorchsim.transfer is left."""
from ....dialect.pytorchsim import TransferOp
from ....support.passes import pass_name
from ....support.descriptor import TransferFacts
from ....support.ir_utils import walk_ops
from ....support.vcix import i64
from ....support.descriptor import DMA_DIMS
from . import lower_dma

NAME = pass_name(__name__)
MARKERS = (TransferOp.OPERATION_NAME,)
FORBIDS = (TransferOp.OPERATION_NAME,)


def run(module, vectorlane=None, **_):
    """Each transfer refused when legalize-transfers left it cut or wider than the descriptor, then replaced by its
    record, at the same place: the same operands and attributes, its walk, and its DMA written in its block."""
    from mlir.ir import ArrayAttr, InsertionPoint, Operation
    if vectorlane is None:
        raise ValueError(f"{NAME} needs the lane count: a gather's descriptor names how many lanes hold "
                         f"its index. Pass vectorlane=machine.VECTORLANE_SIZE.")
    top = module.operation.regions[0].blocks[0]
    transfers = [o.operation for o in walk_ops(top) if o.operation.name == TransferOp.OPERATION_NAME]
    for op in transfers:
        facts = TransferFacts(op)
        if facts.delinearize:
            raise RuntimeError(f"a cut transfer reached {NAME}: pytorchsim-legalize-transfers "
                               f"splits every cut into its pieces: {op}")
        if len(facts.tile_shape) > DMA_DIMS:
            raise RuntimeError(
                f"a transfer of rank {len(facts.tile_shape)} reached {NAME}: "
                f"pytorchsim-legalize-transfers runs before it and leaves every uncut "
                f"transfer at rank <= {DMA_DIMS}: {op}")
    written = []
    for op in transfers:
        attrs = {op.attributes[i].name: op.attributes[i].attr for i in range(len(op.attributes))}
        dims, strides, lead, lane_dim = lower_dma.walk(op, vectorlane)
        attrs.update(dims=ArrayAttr.get([i64(d) for d in dims]), strides=ArrayAttr.get([i64(d) for d in strides]),
                     lead=i64(lead), lane_dim=i64(lane_dim))
        record = Operation.create("togsim.transfer", results=[r.type for r in op.results], operands=list(op.operands),
                                  attributes=attrs, regions=1, loc=op.location, ip=InsertionPoint(op))
        written.append((op, record.regions[0].blocks.append()))
        for old, new in zip(op.results, record.results):
            old.replace_all_uses_with(new)
    lower_dma.lower_transfers(module, written, vectorlane)
    for op in transfers:
        op.erase()
