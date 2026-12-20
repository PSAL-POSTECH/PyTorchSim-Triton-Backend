"""tpu-lower-wait: every pytorchsim.wait replaced by the togsim.wait record the TOG reads, at the same place: a wait
writes no instruction. After it no pytorchsim.wait is left."""
from ...dialect.pytorchsim import WaitOp
from ...passes.utils.ir_utils import walk_ops

MARKERS = (WaitOp.OPERATION_NAME,)
FORBIDS = (WaitOp.OPERATION_NAME,)


def run(module, **_):
    """Each wait as a togsim.wait of the same operands and attributes."""
    from mlir.ir import InsertionPoint, Operation
    for op in [o.operation for o in walk_ops(module.operation.regions[0].blocks[0])
               if o.operation.name == WaitOp.OPERATION_NAME]:
        attrs = {op.attributes[i].name: op.attributes[i].attr for i in range(len(op.attributes))}
        Operation.create("togsim.wait", results=[], operands=list(op.operands), attributes=attrs,
                         loc=op.location, ip=InsertionPoint(op))
        op.erase()
