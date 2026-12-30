"""togsim-lower-computes: each compute node of the kernel as a togsim.compute with its tile id, compute type
and the buffers it reads and writes."""
from . import dependence_analysis as dep
from ...dialect import togsim as ts
from ...support.ir_utils import i32, i64_array, str_attr
from ...support.vcix import i64
from .tog_builder import COMPUTE_TYPE_NAME, _find_kernel, ir, tile_ids


def _build_compute(ctx, compute_node, tile_id, type_name, read_bufs, write_bufs):
    front = compute_node.operations[0]
    attrs = {
        ts.ATTR_TILE_ID: i64(tile_id),
        ts.ATTR_COMPUTE_TYPE: i32(int(compute_node.compute_type)),
        "compute_type_name": str_attr(type_name),
        ts.ATTR_READ_BUFS: i64_array(read_bufs),
        ts.ATTR_WRITE_BUFS: i64_array(write_bufs),
    }
    ir.Operation.create(
        ts.COMPUTE,
        results=[],
        operands=[],
        attributes=attrs,
        loc=ir.Location.unknown(ctx),
        ip=ir.InsertionPoint(front),
    )


def _build_computes(ctx, builder, bufs, ids):
    for tile_id, cn in zip(ids, builder.compute_nodes, strict=True):
        reads, writes = dep.compute_buffers(cn)
        _build_compute(ctx, cn, tile_id, COMPUTE_TYPE_NAME[cn.compute_type],
                      sorted(i for b, lanes in reads.items() for i in bufs.within(b, lanes)),
                      sorted(i for b in writes for i in bufs.within(b)))
    return len(ids)


def run(module, state, **_):
    state.bufs.parts = dep.lane_parts(state.block)
    _build_computes(module.context, state.builder, state.bufs, tile_ids(state.builder, _find_kernel(module)))
