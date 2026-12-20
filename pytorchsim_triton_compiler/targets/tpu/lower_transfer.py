"""tpu-lower-transfer: every pytorchsim.transfer written as the TPU's DMA (lower_dma) where it stands and replaced by
the togsim.transfer record the TOG reads. After it no pytorchsim.transfer is left."""
from ...dialect.pytorchsim import TransferOp
from ...passes import pass_name
from ...passes.utils.descriptor import TransferFacts
from ...passes.utils.ir_utils import walk_ops
from . import lower_dma

NAME = pass_name(__name__)
MARKERS = (TransferOp.OPERATION_NAME,)
FORBIDS = (TransferOp.OPERATION_NAME,)


def run(module, vectorlane=None, **_):
    """Each transfer refused when legalize-transfers left it cut or wider than the descriptor, then written and
    replaced by its record: the same operands and attributes, at the same place."""
    from mlir.ir import InsertionPoint, Operation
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
        if len(facts.tile_shape) > lower_dma.DMA_DIMS:
            raise RuntimeError(
                f"a transfer of rank {len(facts.tile_shape)} reached {NAME}: "
                f"pytorchsim-legalize-transfers runs before it and leaves every uncut "
                f"transfer at rank <= {lower_dma.DMA_DIMS}: {op}")
    lower_dma.lower_transfers(module, transfers, vectorlane)
    for op in transfers:
        attrs = {op.attributes[i].name: op.attributes[i].attr for i in range(len(op.attributes))}
        record = Operation.create("togsim.transfer", results=[r.type for r in op.results], operands=list(op.operands),
                                  attributes=attrs, loc=op.location, ip=InsertionPoint(op))
        for old, new in zip(op.results, record.results):
            old.replace_all_uses_with(new)
        op.erase()
