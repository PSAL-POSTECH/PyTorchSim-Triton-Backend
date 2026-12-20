"""The `togsim` dialect: the tile-operation graph's ops, TOGSim API calls one each (pipeline/tog/ builds
them from a lowered kernel, emit_cpp writes them as C++). Its op classes come from TogsimOps.td
through the same build and extension as `pytorchsim`; registering either registers both."""
from . import pytorchsim as _pytorchsim
from .pytorchsim import _load_generated

_load_generated("_togsim_ops_gen")
from ._togsim_ops_gen import *  # noqa: E402,F401,F403

register = _pytorchsim.register

assert (TransferOp.OPERATION_NAME, WaitOp.OPERATION_NAME, AccessOp.OPERATION_NAME) == (
    _pytorchsim.RECORD_TRANSFER, _pytorchsim.RECORD_WAIT, _pytorchsim.RECORD_ACCESS)

DMA    = "togsim.dma"
COMPUTE = "togsim.compute"
MEMORY_BAR = "togsim.memory_barrier"
ATTRIBUTE = "togsim.attribute_read"

OP_NAMES = (DMA, COMPUTE, MEMORY_BAR)

ATTR_DIR       = "dir"
ATTR_DIMS      = "dims"
ATTR_DYN_DIMS  = "dyn_dims"
ATTR_STRIDES   = "strides"
ATTR_LEAD      = "lead"
ATTR_ELEM      = "elem"
ATTR_IS_ASYNC  = "is_async"
ATTR_TILE_ID   = "tile_id"
ATTR_COMPUTE_TYPE = "compute_type"
ATTR_READ_BUFS  = "read_bufs"
ATTR_WRITE_BUFS = "write_bufs"
ATTR_ARG_ID    = "arg_id"
ATTR_INDIRECT  = "indirect"
ATTR_GATHER    = "gather"
ATTR_INDEX_BUF = "index_buf"
ATTR_BUFFER_COUNT = "togsim.buffer_count"
ATTR_RUNTIME_ATTRIBUTES = "togsim.runtime_attribute_ranks"
ATTR_ON_CHIP_BUFFERS = "togsim.on_chip_buffers"
ATTR_SKIPPABLE = "togsim.skippable"
ATTR_GATHER_POSITIONS = "togsim.gather_positions"

DIR_LOAD  = 0
DIR_STORE = 1
