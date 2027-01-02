"""tts.{load,store,gather,scatter}, and loads and stores through a tile of pointers -> pytorchsim.transfer. One whose
DRAM side is a scratchpad argument's slot stands for its access until pytorchsim-lower-scratchpad-accesses. An indexed
store whose tensor fits in the scratchpad is a pytorchsim.scatter into the tensor's tile (_rewrite_scatter)."""

import math
from collections import namedtuple

from ...contract.stop import Reason, Refusal
from ...dialect.pytorchsim import (
    DRAM_ARG_POINTER_TILE, PER_AXIS, POINTER_TILE_BASE, BasisElement, Direction, GatherOp, ScatterOp, TransferOp,
    delinearization_basis, delinearization_entry,
    delinearized_offset, direction_attr, direction_in, is_load, is_load_kind, operand_number)
from .resolve_masks import SUBVIEW_FLOOR, WRAPS_PAST_THE_MASK
from ...support.ir_utils import (
    const_int, elem_bits, elem_bytes, elementwise_generic, elem_type, funcs, holds_type, indexing_maps, int_array,
    is_shaped,
    is_type, name_of,
    op_of, operand_segments, parallel_iterator, producer, rank_of, splat, walk)
from ...support.tts_access import (
    GATHER_PTR_OP, KDYN, MAX_WRAP_CHUNKS, Fatal, build_select, get_base_offset, get_descriptor, get_dram_arg,
    get_dram_strides, get_flat_shape, get_gather_ptr_facts, get_mask_window, get_ptr_op, get_steps,
    is_buffer, split_access_operands, build_read_masked_offset)
from ...contract.scratchpad import argument_symbol, scalar_symbol
from ...support.carried_reads import read_where_taken
from ...support.linear_layout import get_bases, spell
from ...support.liveness import program_ids, values_of
from ...support.scratchpad_arguments import ArgumentAccessRefused, argument_sizes, scratchpad_arguments, slot_type

FORBIDS = ("tts.*", "tt.*", "ttx.*")

SUBVIEW_ACCESS = ("tts.load", "tts.store")
_ACCESS_OPS = SUBVIEW_ACCESS + ("tts.gather", "tts.scatter", "pytorchsim.transfer")
_ELEMENTWISE_OPS = ("linalg.generic", "linalg.fill", "linalg.broadcast", "tensor.empty")
_ADDRESS_OPS = ("builtin.unrealized_conversion_cast", "memref.reinterpret_cast", "tts.make_tptr",
                "tts.make_gather_scatter_tptr")
_PTR_CARRIERS = ("linalg.fill", "linalg.generic", "tensor.empty")
_PTR_IDENTITY = ("tptr.inttoptr", "tptr.ptrtoint")
_ADDRESS_AGNOSTIC = ("arith.select",)

SCALAR_INDICES = 1024
"""The indices XLA moves to the scalar memory at once: a gather of more moves them a part at a time, inside its loop."""

_Access = namedtuple("_Access", "op ptr kind sizes elem dram arg_index")
_PointerAccess = namedtuple("_PointerAccess", "kind addr value mask fill")


class FillVaries(Fatal, Refusal):
    """A tensor load whose other= varies per element."""
    reason = Reason.FILL_VARIES


class PointerTileUnconverted(Fatal, Refusal):
    """A tile of pointers through an op this pass does not rewrite."""
    reason = Reason.POINTER_TILE_UNCONVERTED


def run(module, arg_numels=None, lanes=None, grid=(), **opts):
    """The table of contents, in the file's order: per function 1 tiles of pointers, 2 every access into a
    transfer, 3 the scalar pointers left, 4 the reads of a slot a loop carries.
    The masks are resolved by pytorchsim-resolve-masks before."""
    from mlir.ir import Location

    if arg_numels is None:
        raise Fatal("arg_numels required: {arg index -> element count} for the "
                     "DRAM args (the memref<*xf32> params are unranked).")

    loc = Location.unknown()
    with loc:
        for func in funcs(module):
            held = scratchpad_arguments(func, lanes)
            for dot in [o for o in walk(func.operation) if o.name == _DOT and len(o.results) == 1]:
                _take_dot_operands(dot)
            cx = _Ctx(func, arg_numels, held, lanes, grid)
            _declare_slots(module, cx, held)
            _rewrite_pointer_tiles(cx, func, loc)
            accesses = _get_ordered_accesses(func)
            pointer = lambda op: get_ptr_op(op).operands[0] if op.operation.name == "tts.store" else op.operands[0]
            cx.stored |= {cx.base_memref(pointer(op))[1] for op in accesses if not len(op.results)}
            for op in accesses:
                _rewrite_access(cx, op)
            _declare_scalar_copies(module, cx)
            _lower_ptr_to_int(cx, func)
            _drop_dead_ptr_casts(func)
            read_where_taken(func)

    from mlir.passmanager import PassManager
    PassManager.parse(
        "builtin.module(func.func(canonicalize,cse))").run(module.operation)
    return module


class _Ctx:

    def __init__(self, func, arg_numels, held, lanes, grid):
        from mlir.ir import IndexType, IntegerType
        self.func, self.lanes, self.one_program = func, lanes, all(n in (None, 1) for n in grid or ())
        self.known = program_ids(func, grid)
        self.arg_numels = arg_numels
        self.held = held
        self.entry = func.operation.regions[0].blocks[0]
        self.block_args = list(self.entry.arguments)
        # A DRAM argument is numbered among the TENSORS, in `dram_arg`, `arg_numels` and TOGSim's
        # layout alike: a scalar parameter between two tensors is no argument of the DRAM.
        self.tensor_args = [a for a in self.block_args if is_buffer(a.type)]
        self.i64 = IntegerType.get_signless(64)
        self.idx = IndexType.get()
        self._consts, self._flats, self._copies = {}, {}, {}
        self.wide_index = {}
        self.flat_index = {}
        self.staged = {}
        self.claimed_index = set()
        self.scalar_reads, self.stored = {}, set()     # argument -> a scalar read of it; the arguments written
        self.read_in_order = {}     # a tile whose element i is that of a scratchpad argument -> the argument

    def _i64_arr(self, vals):
        from mlir.ir import AttrBuilder
        return AttrBuilder.get("I64ArrayAttr")([int(v) for v in vals], context=None)

    def const(self, v):
        """An index constant, hoisted to the entry block and reused."""
        from mlir.ir import InsertionPoint, IntegerAttr
        from mlir.dialects import arith
        if v not in self._consts:
            with InsertionPoint.at_block_begin(self.entry):
                self._consts[v] = arith.ConstantOp(
                    self.idx, IntegerAttr.get(self.idx, v)).result
        return self._consts[v]

    def flat_view(self, memref_arg, arg_index):
        """rank-1 memref<Nxelem> over the whole DRAM tensor; a scratchpad argument's slot."""
        from mlir.ir import InsertionPoint, MemRefType, ShapedType
        from mlir.dialects import memref
        if arg_index in self._flats:
            return self._flats[arg_index]
        numel = self.arg_numels[arg_index]
        elem = ShapedType(memref_arg.type).element_type
        with InsertionPoint.at_block_begin(self.entry):
            v = memref.GetGlobalOp(slot_type(self.held[arg_index], elem), argument_symbol(arg_index)).result \
                if arg_index in self.held else memref.ReinterpretCastOp(
                MemRefType.get([numel], elem), memref_arg, [], [], [],
                static_offsets=[0], static_sizes=[numel],
                static_strides=[1]).result
        self._flats[arg_index] = v
        return v

    def scalar_copy(self, arg_index):
        """The scalar instructions' copy of a scratchpad argument."""
        from mlir.ir import InsertionPoint
        from mlir.dialects import memref
        if arg_index not in self._copies:
            with InsertionPoint.at_block_begin(self.entry):
                self._copies[arg_index] = memref.GetGlobalOp(self.scalar_copy_type(arg_index), scalar_symbol(arg_index)).result
        return self._copies[arg_index]

    def scalar_copy_type(self, arg_index):
        """The memref type of the scalar instructions' copy of a scratchpad argument, its elements in memory order."""
        from mlir.ir import MemRefType, ShapedType
        return MemRefType.get([self.arg_numels[arg_index]], ShapedType(self.tensor_args[arg_index].type).element_type)

    def any_argument(self):
        """The DRAM operand a tile of pointers' transfer carries because the op needs one: the first
        argument's view."""
        i = next((i for i in range(len(self.tensor_args)) if i not in self.held), None)
        if i is None:
            raise ArgumentAccessRefused("a tile of pointers in a kernel whose tensors are all in the scratchpad")
        return self.flat_view(self.tensor_args[i], i)

    def base_memref(self, base):
        """A pointer base -> the memref arg behind its unrealized_conversion_cast, and that arg's
        index."""
        return get_dram_arg(base, self.tensor_args)

    def bounds_and_pad(self, access_op, sizes, elem):
        """The bounds + `other=` fill of one tts.load/store -> (bounded dims, bounds operands, runtime
        fill operand or None, static fill bits)."""
        from mlir.dialects import arith
        dims, lows, mask_ops, low_ops, other = _get_mask_subview(access_op, sizes)
        covers = _covered_axes(dims, lows, sizes)
        fill, dyn_pad = 0, False
        if other is not None and dims and not all(covers):
            bits = _get_pad_bits(other, elem)
            fill, dyn_pad = (0, True) if bits is None else (bits, False)
        axes, bounds = self._bounds_operands(access_op, dims, lows, covers,
                                           mask_ops, low_ops)
        pad_op = (_build_pad_i64(other, elem, arith, self.i64)
                   if dyn_pad else None)
        return axes, bounds, pad_op, fill

    def _bounds_operands(self, access_op, dims, lows, covers, mask_ops, low_ops):
        from mlir.dialects import arith
        axes, bounds = [], []
        mit, lit = iter(mask_ops), iter(low_ops)
        for axis, m in enumerate(dims):
            if covers[axis]:
                continue
            lo = lows[axis]
            low = next(lit) if lo == KDYN else self.const(lo)
            if m == KDYN or lo == KDYN:
                extent = next(mit) if m == KDYN else self.const(m)
                high = arith.AddIOp(low, extent).result
            else:
                high = self.const(lo + m)
            axes.append(axis)
            bounds += [low, high]
        return axes, bounds

    def _runtime_attrs(self, attrs, bounded_dims, fill, dyn_stride_axes):
        from mlir.ir import IntegerAttr
        from ...support.ir_utils import _i64_signed
        if bounded_dims:
            attrs["bounded_dims"] = self._i64_arr(bounded_dims)
            attrs["pad"] = IntegerAttr.get(self.i64, _i64_signed(fill))
        if dyn_stride_axes:
            attrs["dyn_stride_axes"] = self._i64_arr(dyn_stride_axes)

    def stride_attrs(self, dstride):
        """Split a dram_strides list into (static list, dynamic axes, ops)."""
        from mlir.dialects import arith
        axes = [i for i, s in enumerate(dstride) if not isinstance(s, int)]
        ops = [arith.IndexCastOp(self.i64, dstride[i]).result for i in axes]
        return [0 if not isinstance(s, int) else s for s in dstride], axes, ops

    def _flat_offset(self, offsets):
        from mlir.dialects import arith
        if all(isinstance(o, int) for o in offsets):
            return self.const(sum(offsets))
        acc = None
        for o in offsets:
            if isinstance(o, int):
                if o == 0:
                    continue
                term = self.const(o)
            else:
                term = o
            acc = term if acc is None else arith.AddIOp(acc, term).result
        return acc if acc is not None else self.const(0)

    def base_attrs(self, kind, dstride, arg_index):
        """THE CONTRACT: every transfer carries direction, dram_arg and dram_strides -- the three its
        ODS requires -- and no hardware."""
        from mlir.ir import IntegerAttr
        return {
            "direction": direction_attr(kind),
            "dram_arg": IntegerAttr.get(self.i64, arg_index),
            "dram_strides": self._i64_arr(dstride),
        }

    def transfer(self, dram, dram_offset, scratchpad, attrs, index=None, masked=(),
                 fill=None, strides=(), offset_stride=None):
        """One transfer, async from the start: legalize-transfers gives it its semaphore and its wait."""
        from mlir.ir import RankedTensorType
        load = "direction" in attrs and is_load_kind(direction_in(attrs["direction"]))
        if not load:
            self.stored.add(attrs["dram_arg"].value)
        yields = isinstance(scratchpad.type, RankedTensorType) and load
        return TransferOp(
            scratchpad.type if yields else None, dram, dram_offset, scratchpad, self.const(0),
            self.const(0), list(masked), list(strides), gather_indices=index,
            dyn_pad=fill, dyn_offset_stride=offset_stride, async_=True, **attrs).operation

    def note_staging(self, tile, scratchpad, tx):
        """Record that `tx` filled `scratchpad`, which `tile` reads -- so that _widen_index_to_tile can
        ASK which transfer staged an index instead of pattern-matching the IR back for it (rule
        9/14)."""
        if tile is not None:
            self.staged[tile] = (scratchpad, tx)


def _declare_slots(module, cx, held):
    """The global of each scratchpad argument's slot, at the module's top."""
    from mlir.ir import InsertionPoint, Operation, ShapedType, StringAttr, TypeAttr
    for k, layout in held.items():
        elem = ShapedType(cx.tensor_args[k].type).element_type
        with InsertionPoint.at_block_begin(module.operation.regions[0].blocks[0]):
            Operation.create("memref.global", results=[], operands=[], attributes={
                "sym_name": StringAttr.get(argument_symbol(k)), "type": TypeAttr.get(slot_type(layout, elem))})


def _declare_scalar_copies(module, cx):
    """The global of the scalar instructions' copy of each scratchpad argument they read, which the launch's prologue fills
    (tpu-fill-scalar-memory) before the first program: refused for one a program writes, whose copy would be old."""
    from mlir.ir import (
        DenseElementsAttr, FloatAttr, FloatType, InsertionPoint, IntegerAttr, Operation, RankedTensorType, StringAttr, TypeAttr)
    for k, read in cx.scalar_reads.items():
        if k in cx.stored:
            raise ArgumentAccessRefused(f"scratchpad argument {k} is read by the scalar instructions, from the copy made "
                                        f"before the first program, and written by the kernel: {read}")
        ty = cx.scalar_copy_type(k)
        elem = ty.element_type
        zero = FloatAttr.get(elem, 0.0) if isinstance(elem, FloatType) else IntegerAttr.get(elem, 0)
        with InsertionPoint.at_block_begin(module.operation.regions[0].blocks[0]):
            Operation.create("memref.global", results=[], operands=[], attributes={
                "sym_name": StringAttr.get(scalar_symbol(k)), "sym_visibility": StringAttr.get("private"), "type": TypeAttr.get(ty),
                "initial_value": DenseElementsAttr.get_splat(RankedTensorType.get(ty.shape, elem), zero)})


def _refuse_scratchpad(cx, arg_index, form, op):
    """Refuse `op`, which accesses argument `arg_index` in a `form` that is no view of a slot, when it is in the
    scratchpad."""
    if arg_index in cx.held:
        raise ArgumentAccessRefused(f"scratchpad argument {arg_index} is accessed by {form}: {op}")


def _rewrite_pointer_tiles(cx, func, loc):
    from mlir.ir import IntegerType
    i64 = IntegerType.get_signless(64)
    ops = walk(func.operation)
    _refuse_other_carriers(ops)
    # Named before the first rewrite: erasing a generic frees the ops of its body, which `ops` holds too.
    for name, op in [(op.name, op) for op in ops if op.name in ("linalg.fill", "linalg.generic")]:
        if name == "linalg.fill":
            _rewrite_ptr_fill(op, i64, loc)
            continue
        access = _get_pointer_access(op)
        body = _get_generic_body_op(op)
        if access is not None:
            _rewrite_pointer_access(cx, op, access, loc)
        elif not (_rewrite_tptr_ptradd(op, i64, loc)
                  or _rewrite_address_move(op, i64, loc)
                  or (body is not None and body.name in _PTR_IDENTITY
                      and _rewrite_ptr_identity(op, body))
                  or (body is not None and body.name in _ADDRESS_AGNOSTIC
                      and _has_pointers(op)
                      and _rewrite_address_agnostic(op, body, i64, loc))):
            _refuse_undissolved(op)


def _rewrite_ptr_fill(op, i64, loc):
    from mlir.ir import InsertionPoint, Operation, ShapedType
    from mlir.dialects import tensor
    if not (op.results and _is_pointer_tile(op.results[0])
            and _is_pointer(op.operands[0].type)):
        return False
    shape = list(ShapedType(op.results[0].type).shape)
    from mlir.ir import RankedTensorType
    with InsertionPoint(op):
        addr = Operation.create("tptr.ptrtoint", results=[i64],
                                operands=[op.operands[0]], loc=loc).results[0]
        tmpl = Operation.create("tensor.empty", results=[RankedTensorType.get(
            shape, i64, RankedTensorType(op.results[0].type).encoding)]).results[0]
        new = splat(addr, tmpl, loc)
    tmpl.owner.erase()
    op.results[0].replace_all_uses_with(new)
    op.operation.erase()
    return True


def _rewrite_pointer_access(cx, op, access, loc):
    from mlir.ir import InsertionPoint, ShapedType
    load = access.kind is Direction.load
    ty = ShapedType((op.results[0] if load else access.value).type)
    elem, sizes = ty.element_type, list(ty.shape)
    fill = None
    with InsertionPoint(op):
        if access.fill is not None:
            fill = _build_uniform_scalar(access.fill)
            if fill is None:
                raise FillVaries(
                    "a tensor tt.load whose `other=` varies per element is not "
                    "wired; the fill is a single value and splatting the wrong one "
                    "would be silent: %s" % op)
        idx = _build_pointer_index(access.addr, elem, sizes, op, loc)
        acc = _Access(op, None, Direction.load if load else Direction.store, sizes, elem,
                      cx.any_argument(), DRAM_ARG_POINTER_TILE)
        tx = _rewrite_gather(
            cx, acc, idx, [] if access.mask is None else [(access.mask, 1)], [],
            [0] * len(sizes), value=None if load else access.value)
    if fill is None:
        return
    got = tx.results[0]
    with InsertionPoint.after(tx):
        sel = build_select(access.mask, got, splat(fill, got, loc), loc)
    got.replace_all_uses_except(sel, op_of(sel.owner).operation)


def _rewrite_tptr_ptradd(op, i64, loc):
    from mlir.ir import InsertionPoint, IntegerType, Operation, ShapedType
    from mlir.dialects import arith
    ops = _get_block_ops(op.regions[0])
    if not ops or ops[-1].name != "linalg.yield":
        return False
    body, yielded = ops[:-1], ops[-1].operands[0]
    if not any(o.name == "tptr.ptradd" for o in body):
        return False
    ins = list(op.operands)[:operand_segments(op)[0]]
    old = list(op.regions[0].blocks[0].arguments)

    def rebuilt_chain(*args):
        seen = dict(zip(old, args))
        for o in body:
            if o.name == "tptr.ptradd":
                a = seen.get(o.operands[0], o.operands[0])
                b = seen.get(o.operands[1], o.operands[1])
                w, ww = IntegerType(b.type).width, IntegerType(i64).width
                if w != ww:
                    b = (arith.ExtSIOp(i64, b) if w < ww else arith.TruncIOp(i64, b)).result
                seen[o.results[0]] = arith.AddIOp(a, b).result
            else:
                seen[o.results[0]] = Operation.create(
                    o.name, results=[o.results[0].type],
                    operands=[seen.get(x, x) for x in o.operands],
                    attributes=dict(o.attributes.items()),
                    loc=loc).results[0]
        return seen.get(yielded, yielded)

    with InsertionPoint(op):
        new = elementwise_generic(ins, i64, rebuilt_chain, loc,
                                  list(ShapedType(op.results[0].type).shape),
                                  like=op)
    op.results[0].replace_all_uses_with(new)
    op.operation.erase()
    return True


def _rewrite_address_move(op, i64, loc):
    moved = _build_address_move(op, i64, loc)
    if moved is None:
        return False
    op.results[0].replace_all_uses_with(moved)
    op.operation.erase()
    return True


def _rewrite_ptr_identity(op, body):
    if not (_is_pointer(body.operands[0].type)
            or _is_pointer(body.results[0].type)):
        return False
    if operand_segments(op)[0] != 1:
        raise Fatal("a pointer cast generic with %d inputs is not the "
                     "one-in-one-out form this rewrites: %s"
                     % (operand_segments(op)[0], op))
    src = op.operands[0]
    if not _is_i64_tensor(src):
        raise Fatal(
            "a pointer cast generic whose input is not an i64 tile: the "
            "chain feeding it was not dissolved, and replacing its uses "
            "would hand a pointer tensor downstream: %s" % op)
    op.results[0].replace_all_uses_with(src)
    op.operation.erase()
    return True


def _rewrite_address_agnostic(op, body, i64, loc):
    from mlir.ir import InsertionPoint, Operation, ShapedType
    ins = list(op.operands)[:operand_segments(op)[0]]
    old = list(op.regions[0].blocks[0].arguments)
    if any(_is_pointer(o.type) and o not in old for o in body.operands):
        raise Fatal("an address-agnostic body reads a pointer that is not one "
                     "of its own arguments, which this cannot retype: %s" % op)

    def rebuilt_op(*args):
        seen = dict(zip(old, args))
        return Operation.create(
            body.name, results=[i64],
            operands=[seen.get(o, o) for o in body.operands],
            attributes=dict(body.attributes.items()),
            loc=loc).results[0]

    with InsertionPoint(op):
        new = elementwise_generic(ins, i64, rebuilt_op, loc,
                                  list(ShapedType(op.results[0].type).shape),
                                  like=op)
    op.results[0].replace_all_uses_with(new)
    op.operation.erase()
    return True


def _refuse_other_carriers(ops):
    for op in ops:
        if op.name in _PTR_CARRIERS:
            continue
        vals = (list(op.operands) + list(op.results)
                + [a for r in op.regions for b in r.blocks for a in b.arguments])
        if any(_is_pointer_tile(v) for v in vals):
            raise PointerTileUnconverted("a tile of pointers passes through `%s`, and this pass "
                         "rewrites only linalg.fill and linalg.generic, so it would "
                         "reach bufferize still typed over !ptr.ptr: %s" % (op.name, op))


def _refuse_undissolved(op):
    if not _has_pointers(op):
        return
    names = ", ".join(o.name for o in _get_block_ops(op.regions[0]))
    raise Fatal("a linalg.generic over a tensor of pointers whose body is "
                 "`%s` has no arm in this pass, so it would reach bufferize "
                 "still typed over !ptr.ptr: %s" % (names, op))


def _get_pointer_access(op):
    if len(op.regions) != 1 or len(op.regions[0].blocks) != 1:
        return None
    blk = op.regions[0].blocks[0]
    tile = dict(zip(blk.arguments, op.operands))
    body = _get_block_ops(op.regions[0])
    ops, yielded = body[:-1], list(body[-1].operands)
    mask = fill = None
    if len(ops) == 1 and ops[0].name == "scf.if" and not ops[0].results:
        mask, ops = ops[0].operands[0], _get_block_ops(ops[0].regions[0])[:-1]
    elif (len(ops) == 2 and ops[1].name == "scf.if"
          and len(ops[1].results) == 1 and yielded == [ops[1].results[0]]):
        taken = _get_block_ops(ops[1].regions[0])
        other = _get_block_ops(ops[1].regions[1])
        if len(taken) != 2 or len(other) != 1:
            return None
        mask, fill = ops[1].operands[0], other[0].operands[0]
        ops, yielded = [ops[0], taken[0]], list(taken[1].operands)
    if len(ops) != 2 or ops[0].name != "tptr.to_memref":
        return None
    conv, acc = ops
    if conv.operands[0] not in tile or (mask is not None and mask not in tile):
        return None
    addr = tile[conv.operands[0]]
    mask = None if mask is None else tile[mask]
    fill = tile.get(fill, fill)
    if (acc.name == "memref.load" and acc.operands[0] == conv.results[0]
            and yielded == [acc.results[0]]):
        return _PointerAccess(Direction.load, addr, None, mask, fill)
    if (acc.name == "memref.store" and acc.operands[1] == conv.results[0]
            and not yielded and acc.operands[0] in tile):
        return _PointerAccess(Direction.store, addr, tile[acc.operands[0]], mask, None)
    return None


def _get_generic_body_op(gen):
    if len(gen.regions) != 1:
        return None
    ops = _get_block_ops(gen.regions[0])
    if len(ops) != 2 or ops[-1].name != "linalg.yield":
        return None
    return ops[0]


def _get_block_ops(region):
    if len(region.blocks) != 1:
        return []
    return [o.operation for o in region.blocks[0].operations]


def _build_pointer_index(addr, elem, sizes, op, loc):
    from mlir.dialects import arith
    from mlir.ir import IntegerAttr, IntegerType
    size = elem_bytes(elem)
    shift = size.bit_length() - 1
    if 1 << shift != size:
        raise Fatal("element size %d is not a power of two, so an address cannot "
                     "be turned into an element index by a shift: %s" % (size, op))
    i64 = IntegerType.get_signless(64)

    def const(v):
        return splat(arith.ConstantOp(i64, IntegerAttr.get(i64, v)).result, addr, loc)
    return elementwise_generic(
        [addr, const(POINTER_TILE_BASE), const(shift)], i64,
        lambda a, b, s: arith.ShRSIOp(arith.SubIOp(a, b).result, s).result, loc, sizes)


def _build_uniform_scalar(v):
    from mlir.dialects import arith
    from mlir.ir import DenseElementsAttr, ShapedType
    if not is_shaped(v):
        return v
    op = producer(v)
    name = name_of(op)
    if name in ("linalg.fill", "tensor.splat", "tt.splat"):
        return op.operands[0]
    if name != "arith.constant":
        return None
    try:
        attr = DenseElementsAttr(op.attributes["value"])
    except (KeyError, ValueError, TypeError):
        return None
    if not attr.is_splat:
        return None
    return arith.ConstantOp(ShapedType(v.type).element_type,
                            attr.get_splat_value()).result


def _build_address_move(op, i64, loc):
    from mlir.ir import InsertionPoint, ShapedType
    if not op.results or not _is_pointer_tile(op.results[0]):
        return None
    res = op.results[0]
    if list(operand_segments(op)) != [1, 1]:
        return None
    blk = op.regions[0].blocks[0]
    yld = _get_block_ops(op.regions[0])[-1]
    if len(yld.operands) != 1 or yld.operands[0] != blk.arguments[0]:
        return None
    src = op.operands[0]
    with InsertionPoint(op):
        return elementwise_generic([src], i64, lambda a: a, loc,
                                   list(ShapedType(res.type).shape), like=op)


def _has_pointers(op):
    args = [a for r in op.regions for b in r.blocks for a in b.arguments]
    return (any(_is_pointer_tile(v) for v in list(op.operands) + list(op.results))
            or any(_is_pointer(a.type) for a in args))


def _is_pointer_tile(v):
    from mlir.ir import ShapedType
    return rank_of(v) is not None and _is_pointer(ShapedType(v.type).element_type)


def _is_pointer(ty):
    return is_type(ty, "ptr", "ptr")


def _is_i64_tensor(v):
    from mlir.ir import IntegerType, ShapedType
    if rank_of(v) is None:
        return False
    try:
        return IntegerType(ShapedType(v.type).element_type).width == 64
    except (TypeError, ValueError):
        return False


def _get_ordered_accesses(func):
    loads, stores, full_gs = [], [], []
    for op in walk(func.operation):
        n = op.operation.name
        if n == "tts.load":
            loads.append(op)
        elif n == "tts.store":
            stores.append(op)
        elif n in ("tts.gather", "tts.scatter"):
            full_gs.append(op)
    via = [get_ptr_op(o).name == GATHER_PTR_OP for o in loads]
    return ([o for o, g in zip(loads, via) if not g]
            + [o for o, g in zip(loads, via) if g]
            + full_gs + stores)


def _rewrite_access(cx, access_op):
    kind = Direction.load if len(access_op.results) else Direction.store
    name = access_op.operation.name
    if name in ("tts.gather", "tts.scatter"):
        _rewrite_unstructured(cx, access_op, kind)
        return
    ptr = get_ptr_op(access_op)
    if ptr.name == GATHER_PTR_OP:
        _rewrite_partial_unstructured(cx, access_op, ptr, kind)
        return
    _rewrite_affine(cx, access_op, ptr, kind)


def _rewrite_affine(cx, access_op, build_tptr_op, kind):
    from mlir.ir import InsertionPoint
    sizes, strides, offsets, wrap = get_descriptor(build_tptr_op)
    step = get_steps(build_tptr_op)
    sdims = {d for d, k in enumerate(step) if k}
    wdims = {d for d, w in enumerate(wrap)
             if not (isinstance(w, int) and w == 0)}
    if WRAPS_PAST_THE_MASK in access_op.attributes:
        wdims -= set(int_array(access_op.attributes[WRAPS_PAST_THE_MASK]))
    flat = get_flat_shape(build_tptr_op)
    base = get_base_offset(build_tptr_op)
    runs = None
    dstride = get_dram_strides(sizes, strides)
    for d in sdims:
        dstride[d] = 0
    if wdims or sdims or flat is not None:
        if flat is None:
            runs = _get_delinearization_facts(access_op, sizes, strides, offsets,
                              wrap, wdims, step, sdims, dstride)
        if runs is None:
            return _rewrite_per_element(cx, access_op, build_tptr_op, kind, sizes,
                                     strides, offsets, wrap, wdims, flat, sdims)
    if base is not None:
        offsets = list(offsets) + [base]
    acc = _get_access(cx, access_op, kind, build_tptr_op.operands[0],
                  build_tptr_op, sizes)
    floor = (tuple(int_array(access_op.attributes[SUBVIEW_FLOOR])) if SUBVIEW_FLOOR in access_op.attributes else None)
    with InsertionPoint(access_op):
        _rewrite_into_transfer(cx, acc, cx._flat_offset(offsets), dstride,
                note=True, cut=runs, floor=floor)


def _get_delinearization_facts(access_op, sizes, strides, offsets, wrap, wdims,
               step, sdims, dstride):
    if _narrowed_at_runtime(access_op) & (wdims | sdims):
        return None
    facts, total = [[] for _ in sizes], 1
    for d in sorted(wdims | sdims):
        got = _get_axis_delinearization(sizes, strides, offsets, wrap, step, d, dstride[d],
                            d in wdims, d in sdims)
        if got is None:
            return None
        facts[d], count = got
        total *= count
    if total > MAX_WRAP_CHUNKS:
        return None
    if name_of(access_op) == "tts.store" and _revisits_a_row(
            sizes, facts, wdims, get_mask_window(access_op, sizes)):
        return None
    return facts


def _narrowed_at_runtime(access_op):
    """The axes a mask bounds by a runtime value: a chunk's subview is static, so a delinearized axis takes a
    static bounds only (pytorchsim-legalize-transfers intersects it with each chunk's subview)."""
    if "static_mask_dims" not in access_op.attributes:
        return set()
    hi = int_array(access_op.attributes["static_mask_dims"])
    lo = (int_array(access_op.attributes["static_mask_lows"])
          if "static_mask_lows" in access_op.attributes else [0] * len(hi))
    return {d for d in range(len(hi)) if KDYN in (lo[d], hi[d])}


def _get_axis_delinearization(sizes, strides, offsets, wrap, step, d, dstride, wraps, steps):
    """Axis `d`'s basis elements and how many runs they make: the rest of the axis at its stride, wrapping
    at W from its offset if it wraps, over a K-row basis element of stride 0 if it steps once every K rows."""
    n, st = const_int(sizes[d]), const_int(strides[d])
    K = step[d] if steps else 1
    if n is None or st is None or n < 1 or (steps and K <= 1):
        return None
    walk_at = st if steps else dstride
    outer, runs = BasisElement(0, walk_at, 0, 0), -(-n // K)
    if wraps:
        W, o = const_int(wrap[d]), const_int(offsets[d])
        if None in (W, o) or W <= 0:
            return None
        outer = BasisElement(0, walk_at, W, o)
        if not steps:
            runs = abs((o + (n - 1) * st) // W - o // W) + 1
    return delinearization_entry([outer] + ([BasisElement(K, 0, 0, 0)] if steps else [])), runs


def _revisits_a_row(sizes, facts, wdims, window):
    for d in sorted(wdims):
        n = const_int(sizes[d])
        if n is None or n < 1:
            continue
        basis = delinearization_basis(facts[d])
        lo, hi = window[d]
        lo, hi = (0, n) if KDYN in (lo, hi) else (max(lo, 0), min(hi, n))
        if len({delinearized_offset(basis, p) for p in range(lo, hi)}) != hi - lo:
            return True
    return False


def _rewrite_per_element(cx, access_op, build_tptr_op, kind, sizes, strides,
                      offsets, wrap, wdims, flat, sdims=frozenset()):
    from mlir.ir import InsertionPoint
    rank = len(sizes)
    acc = _get_access(cx, access_op, kind, build_tptr_op.operands[0],
                  build_tptr_op, sizes)
    inside = set(range(rank)) if flat is not None else set(wdims) | set(sdims)
    dstride = get_dram_strides(sizes, strides)
    for d in inside:
        dstride[d] = 0
    with InsertionPoint(access_op):
        idx_t = _build_address_tile(sizes, strides, offsets, wrap, wdims, flat,
                              inside, stepv=get_steps(build_tptr_op), sdims=sdims,
                              encoding=_get_access_encoding(access_op))
        _rewrite_gather(
            cx, acc,
            idx_t, [],
            _outside_offsets(offsets, wdims, flat,
                             get_base_offset(build_tptr_op)), dstride)


def _build_address_tile(sizes, strides, offsets, wrap, wdims, flat, inside,
                  gathered=None, stepv=None, sdims=frozenset(), encoding=None):
    from mlir.ir import (
        AffineMap, AffineMapAttr, ArrayAttr, DenseI32ArrayAttr, IndexType, IntegerAttr, IntegerType,
        InsertionPoint, Operation, RankedTensorType)
    from mlir.dialects import arith, linalg, tensor
    i64 = IntegerType.get_signless(64)
    rank = len(sizes)

    def as_i64(v):
        if isinstance(v, int):
            return arith.ConstantOp(i64, IntegerAttr.get(i64, v)).result
        return arith.IndexCastOp(i64, v).result

    from mlir.ir import ShapedType
    tile_ty = RankedTensorType.get(sizes, i64, encoding)
    empty = Operation.create("tensor.empty", results=[tile_ty]).results[0]
    ident = AffineMapAttr.get(AffineMap.get_identity(rank))
    ins = [] if gathered is None else [gathered[0]]
    gen = Operation.create(
        "linalg.generic", results=[tile_ty], operands=ins + [empty],
        attributes={
            "indexing_maps": ArrayAttr.get([ident] * (len(ins) + 1)),
            "iterator_types": ArrayAttr.get(
                [parallel_iterator()] * rank),
            "operandSegmentSizes": DenseI32ArrayAttr.get([len(ins), 1])},
        regions=1)
    arg_tys = ([ShapedType(gathered[0].type).element_type] if ins else []) + [i64]
    blk = gen.regions[0].blocks.append(*arg_tys)
    with InsertionPoint(blk):
        acc = None
        if gathered is not None:
            idx = blk.arguments[0]
            if elem_bits(ShapedType(gathered[0].type).element_type) < 64:
                idx = arith.ExtSIOp(i64, idx).result
            acc = arith.MulIOp(idx, as_i64(gathered[1])).result
        for d in sorted(inside):
            idx = Operation.create(
                "linalg.index", results=[IndexType.get()], operands=[],
                attributes={"dim": IntegerAttr.get(i64, d)}).results[0]
            pos = arith.IndexCastOp(i64, idx).result
            if d in sdims:
                pos = arith.DivSIOp(pos, as_i64(stepv[d])).result
            step = arith.MulIOp(pos, as_i64(strides[d])).result
            if d in wdims or flat is not None:
                step = arith.AddIOp(as_i64(offsets[d]), step).result
            if d in wdims:
                step = arith.RemSIOp(step, as_i64(wrap[d])).result
            acc = step if acc is None else arith.AddIOp(acc, step).result
        if acc is None:
            acc = arith.ConstantOp(i64, IntegerAttr.get(i64, 0)).result
        if flat is not None:
            acc = arith.RemSIOp(acc, as_i64(flat)).result
        linalg.YieldOp([acc])
    return gen.results[0]


def _outside_offsets(offsets, wdims, flat, base):
    rest = [0 if (flat is not None or d in wdims) else o
            for d, o in enumerate(offsets)]
    return rest + ([base] if base is not None else [])


def _rewrite_partial_unstructured(cx, access_op, gs_op, kind=Direction.load):
    from mlir.ir import InsertionPoint, IntegerAttr, ShapedType
    sizes, offsets, strides, wrap, wdims, gs_mask, gs_base = get_gather_ptr_facts(
        gs_op)
    _, _, _, elem_mask = split_access_operands(access_op)
    gather_dim = IntegerAttr(gs_op.attributes["gather_scatter_dim"]).value
    acc = _get_access(cx, access_op, kind, gs_op.operands[0], gs_op, sizes)
    idx_t = gs_op.operands[1]
    has_masked_offset = False
    if gs_mask is not None:
        if not wdims:
            with InsertionPoint(access_op):
                idx_t = _rewrite_masked_offsets(
                    cx, idx_t, gs_mask, acc.arg_index, acc.elem,
                    access_op, stride=strides[gather_dim], kind=kind)
            has_masked_offset = True
    ish = ShapedType(idx_t.type)
    widen_idx = None
    one_per_row = _is_one_entry_per_row(cx, idx_t, ish, sizes, gather_dim)
    if not one_per_row and list(ish.shape) != sizes:
        if list(ish.shape) != [sizes[gather_dim]]:
            raise Fatal(
                f"gather index shape {list(ish.shape)} is neither the "
                f"tile {sizes} nor one value per gathered row: {gs_op}")
        wide = None if wdims else _widen_index_load(
            cx, idx_t, sizes, gather_dim, _get_access_encoding(access_op))
        if wide is not None:
            idx_t = wide
            ish = ShapedType(idx_t.type)
        else:
            widen_idx = True
    dstride = get_dram_strides(sizes, strides)
    dstride[gather_dim] = 0
    ostride = strides[gather_dim]
    flat = list(offsets)
    for d in wdims:
        dstride[d] = 0
        flat[d] = 0
    if gs_base is not None:
        flat.append(gs_base)
    with InsertionPoint(access_op):
        enc = _get_access_encoding(access_op)
        if widen_idx:
            idx_t = _broadcast_to_tile(idx_t, sizes, [gather_dim], enc)
        if wdims:
            idx_t = _fold_wrap_into_index(sizes, strides, offsets, wrap,
                                          wdims, idx_t, ostride, enc)
            ostride = 1
        masks = _get_remaining_masks(gs_mask, elem_mask, sizes, gather_dim, wdims,
                                 ostride, enc)
        _rewrite_gather(cx, acc, idx_t, masks, flat, dstride,
                       ostride=ostride, has_masked_offset=has_masked_offset,
                       gather_dim=gather_dim if one_per_row else None)


def _is_one_entry_per_row(cx, idx_t, ish, sizes, gather_dim):
    key = (idx_t, tuple(sizes), gather_dim)
    if key not in cx.flat_index:
        cx.flat_index[key] = (list(ish.shape) == [sizes[gather_dim]]
                              and _is_flat_index_ok(idx_t, sizes, gather_dim))
    return cx.flat_index[key]


def _is_flat_index_ok(idx_t, sizes, gather_dim):
    from mlir.ir import IntegerAttr
    for use in idx_t.uses:
        gs = op_of(use.owner)
        if name_of(gs) != "tts.make_gather_scatter_tptr":
            continue
        if int_array(gs.attributes["sizes"])[IntegerAttr(gs.attributes["gather_scatter_dim"]).value] != sizes[gather_dim]:
            return False
        if "static_shape" not in gs.attributes:
            return False
        if any(w != 0 for w in int_array(gs.attributes["static_shape"])):
            return False
        for r in gs.results:
            for u in r.uses:
                acc = op_of(u.owner)
                if name_of(acc) not in ("tts.load", "tts.store"):
                    return False
                if split_access_operands(acc)[3] is not None:
                    return False
    return True


def _widen_index_load(cx, idx_t, sizes, gather_dim, enc):
    key = (idx_t, tuple(sizes), gather_dim)
    if key not in cx.wide_index:
        cx.wide_index[key] = _widen_index_to_tile(cx, idx_t, sizes, gather_dim, enc)
    return cx.wide_index[key]


def _widen_index_to_tile(cx, idx_t, sizes, gather_dim, enc):
    from mlir.ir import ShapedType

    src = op_of(idx_t.owner)
    elem = ShapedType(idx_t.type).element_type
    if idx_t in cx.staged:
        return _widen_staged_index(cx, src, idx_t, sizes, gather_dim, elem, enc)
    return None


def _has_axis_facts(tx):
    """Whether `tx` states a per-axis fact beyond the dram_strides every transfer carries."""
    for name in PER_AXIS:
        if name == "dram_strides" or name not in tx.attributes:
            continue
        try:
            if len(tx.attributes[name]):
                return True
        except TypeError:
            return True
    return False


def _widen_staged_index(cx, src, idx_t, sizes, gather_dim, elem, enc):
    from mlir.ir import InsertionPoint, RankedTensorType
    init, tx = cx.staged[idx_t]
    alloc = op_of(init.owner)
    ds = tx.attributes["dram_strides"]
    if len(ds) != 1 or _has_axis_facts(tx):
        return None
    strd = [0] * len(sizes)
    strd[gather_dim] = ds[0].value
    wide_t = RankedTensorType.get(sizes, elem, enc)
    if (len(list(init.uses)) == 1
            and _can_widen_in_place(idx_t, sizes, gather_dim)):
        tx.attributes["dram_strides"] = cx._i64_arr(strd)
        init.set_type(wide_t)
        idx_t.set_type(wide_t)
        return idx_t
    with InsertionPoint(src):
        a2 = alloc.clone()
        a2.results[0].set_type(wide_t)
        tx2 = tx.clone()
        tx2.operands[operand_number(tx2, "sram")] = a2.results[0]
        tx2.results[0].set_type(wide_t)
        tx2.attributes["dram_strides"] = cx._i64_arr(strd)
    wide = tx2.results[0]
    cx.note_staging(wide, a2.results[0], tx2)
    return wide


def _can_widen_in_place(idx_t, sizes, gather_dim):
    from mlir.ir import IntegerAttr
    for use in idx_t.uses:
        o = op_of(use.owner)
        if name_of(o) != "tts.make_gather_scatter_tptr":
            return False
        if int_array(o.attributes["sizes"]) != sizes:
            return False
        if IntegerAttr(o.attributes["gather_scatter_dim"]).value != gather_dim:
            return False
    return True


def _broadcast_to_tile(v, sizes, kept, encoding=None):
    """`v`, whose axes are the axes `kept` of a tile of `sizes`, broadcast along the others."""
    from mlir.dialects import linalg
    from mlir.ir import InsertionPoint, Operation, RankedTensorType, ShapedType
    elem = ShapedType(v.type).element_type
    ty = RankedTensorType.get(sizes, elem, encoding)
    empty = Operation.create("tensor.empty", results=[ty]).results[0]
    bop = linalg.BroadcastOp(
        result=[ty], input=v, init=empty,
        dimensions=[d for d in range(len(sizes)) if d not in kept])
    blk = bop.regions[0].blocks.append(elem, elem)
    with InsertionPoint(blk):
        linalg.YieldOp([blk.arguments[0]])
    return bop.results[0]


def _fold_wrap_into_index(sizes, strides, offsets, wrap, wdims, idx_t,
                          scale, encoding=None):
    return _build_address_tile(sizes, strides, offsets, wrap, wdims, None,
                         set(wdims), gathered=(idx_t, scale), encoding=encoding)


def _get_remaining_masks(gs_mask, elem_mask, sizes, gather_dim, wdims, ostride,
                         encoding=None):
    masks = []
    if gs_mask is not None and wdims:
        masks.append((_broadcast_to_tile(gs_mask, sizes, [gather_dim], encoding), 1))
    if elem_mask is not None:
        masks.append((elem_mask, ostride))
    return masks


def _rewrite_unstructured(cx, access_op, kind):
    from mlir.ir import InsertionPoint, ShapedType
    is_gather = is_load_kind(kind)
    if rank_of(access_op.operands[1]) is None:
        return _rewrite_scalar(cx, access_op, is_gather)
    scatter_mask = (None if is_gather or len(access_op.operands) <= 3
                    else access_op.operands[3])
    base = access_op.operands[0]
    if is_gather:
        offsets_t = access_op.operands[1]
        tile_ty = ShapedType(access_op.results[0].type)
    else:
        offsets_t = access_op.operands[1]
        value_t = access_op.operands[2]
        tile_ty = ShapedType(value_t.type)
    sizes = list(tile_ty.shape)
    rank = len(sizes)
    acc = _get_access(cx, access_op, kind, base, None, sizes,
                  None if is_gather else value_t)
    with InsertionPoint(access_op):
        _rewrite_gather(
            cx, acc, offsets_t, [(scatter_mask, 1)] if scatter_mask is not None else [],
            [], [0] * rank, value=None if is_gather else value_t)


def _rewrite_scalar(cx, access_op, is_gather):
    """A scalar read or write is a one-element transfer through the scratchpad, as every DRAM access is. The scalar core
    writes one lane alone, so what is written to a scratchpad argument is a tile every lane fills, masked off with the
    element it held. An element of an argument longer than one may be in any lane: the scalar instructions read it in
    their copy of the argument."""
    from mlir.ir import InsertionPoint, IndexType, RankedTensorType
    from mlir.dialects import arith, bufferization, linalg, memref, tensor
    mask = (None if is_gather or len(access_op.operands) <= 3
            else access_op.operands[3])

    dram_arg, arg_index = cx.base_memref(access_op.operands[0])
    copied = is_gather and arg_index in cx.held and cx.arg_numels[arg_index] > 1
    from mlir.ir import ShapedType
    want = (access_op.results[0].type if is_gather
            else access_op.operands[2].type)
    arg_elem = ShapedType(dram_arg.type).element_type
    if elem_bytes(want) != elem_bytes(arg_elem):
        raise Fatal(f"scalar access wants a {want} out of a {arg_elem} buffer "
                     f"and a memref.load has no element size to scale: "
                     f"{access_op}")
    dram = None if copied else cx.flat_view(dram_arg, arg_index)
    off = access_op.operands[1]
    scalar = RankedTensorType.get([], want)

    def read():
        scratchpad = bufferization.AllocTensorOp(scalar, []).result
        tx = cx.transfer(dram, idx, scratchpad, cx.base_attrs(Direction.load, [1], arg_index))
        return tensor.ExtractOp(tx.results[0], []).result

    with InsertionPoint(access_op):
        idx = (off if isinstance(off.type, IndexType)
               else arith.IndexCastOp(cx.idx, off).result)
        if copied:
            cx.scalar_reads.setdefault(arg_index, str(access_op))
            got = memref.LoadOp(cx.scalar_copy(arg_index), [idx]).result
            if want != arg_elem:
                got = arith.BitcastOp(want, got).result
        elif is_gather:
            got = read()
        else:
            # A write mask bounds the one element, [0, mask ? 1 : 0), as a tile's mask bounds its
            # axes: masked off, the transfer moves nothing -- no read of the element, no write past
            # the buffer -- and the TOG still sees one transfer, as it has no branch.
            value, tile = access_op.operands[2], bufferization.AllocTensorOp(scalar, []).result
            if arg_index in cx.held:
                value = value if mask is None else arith.SelectOp(mask, value, read()).result
                scratchpad, mask = linalg.fill(value, outs=[tile]), None
            else:
                scratchpad = tensor.InsertOp(value, tile, []).result
            attrs, masked = cx.base_attrs(Direction.store, [1], arg_index), ()
            if mask is not None:
                one = arith.SelectOp(mask, cx.const(1), cx.const(0)).result
                masked = (cx.const(0), one)
                cx._runtime_attrs(attrs, [0], 0, [])
            cx.transfer(dram, idx, scratchpad, attrs, masked=masked)
    if is_gather:
        access_op.results[0].replace_all_uses_with(got)
    access_op.operation.erase()


def _rewrite_gather(cx, acc, idx_t, masks, rest, dstride, ostride=1,
                   value=None, gather_dim=None, has_masked_offset=False):
    flat = cx._flat_offset(rest)
    for mask, masked_offset_stride in masks:
        idx_t = _rewrite_masked_offsets(cx, idx_t, mask, acc.arg_index, acc.elem,
                                     acc.op, stride=masked_offset_stride, kind=acc.kind, base=flat)
        has_masked_offset = True
    if not is_load_kind(acc.kind):
        value = acc.op.operands[1] if value is None else value
        value = value if len(acc.sizes) == 1 else _before_conversions(value)
    get_form, rewrite = (_get_gather_form, _rewrite_slot_gather) if is_load_kind(acc.kind) \
        else (_get_scatter_form, _rewrite_scatter)
    form = get_form(cx, acc, idx_t, ostride, rest, dstride, None if masks else gather_dim, value)
    if form is not None:
        return rewrite(cx, acc, idx_t, ostride, rest, value, form)
    return _rewrite_into_transfer(cx, acc, flat, dstride,
            index=_build_index_buffer(cx, idx_t),
            ostride=ostride, value=value,
            gather_dim=None if masks else gather_dim,
            dram_bound=has_masked_offset and (not is_load_kind(acc.kind)
                                   or acc.arg_index == DRAM_ARG_POINTER_TILE))


_WholeForm = namedtuple("_WholeForm", "axis shape extent strides bases rows loops skipped first bounded",
                        defaults=([], 0, None, ()))
"""An indexed access made in the scratchpad: the tile axis the index picks, the shape of the tile that holds the tensor
with `extent` of that axis used, its strides in the tensor and its bases, the rows of a lane it, unless it is the slot
itself, and the accessed tile's copy take, the loops it is carried through, the windows the access's offset skips,
the element the tile starts at where it holds a part of each row, else None, and (axis, elements used) of each other
axis its mask cuts short."""


def _get_scatter_form(cx, acc, idx_t, ostride, rest, dstride, gather_dim, value):
    """The _WholeForm of the indexed store `acc`, or None, which leaves it an indexed DMA: programs that ran at once
    would each write the whole tensor back, and another access in its loops would miss what is not stored yet. A mask
    may leave out whole windows of a tensor the scratchpad holds."""
    if acc.arg_index == DRAM_ARG_POINTER_TILE or not cx.one_program:
        return None
    if len(acc.sizes) > 1 and name_of(acc.op) in SUBVIEW_ACCESS and \
            set(cx.bounds_and_pad(acc.op, acc.sizes, acc.elem)[0]) - {gather_dim if acc.arg_index in cx.held else None}:
        return None
    form = _get_whole_form(cx, acc, idx_t, ostride, rest, dstride, gather_dim, value)
    loops = _get_carrying_loops(cx, acc)
    return None if form is None or loops is None else form._replace(loops=loops)


def _get_gather_form(cx, acc, idx_t, ostride, rest, dstride, gather_dim, _value):
    """The form of the indexed load `acc` of a tensor the scratchpad holds, or None: one of an element or a window an
    index. A tensor in DRAM is read by an indexed DMA."""
    if acc.arg_index not in cx.held or name_of(acc.op) not in SUBVIEW_ACCESS:
        return None
    return _get_whole_form(cx, acc, idx_t, ostride, rest, dstride, gather_dim, acc.op.results[0])


def _get_whole_form(cx, acc, idx_t, ostride, rest, dstride, gather_dim, tile):
    """The form of the indexed access `acc` of `tile` in a tile of the whole tensor, or None where none fits. A tensor
    the scratchpad holds has no indexed DMA to fall back on: whether its tiles fit is told by their allocation."""
    from ...contract import machine
    from mlir.ir import ShapedType
    if not isinstance(ostride, int) or elem_bits(acc.elem) < 8 or acc.elem != ShapedType(acc.dram.type).element_type:
        return None
    form = _get_flat_form(cx, acc, idx_t) if len(acc.sizes) == 1 \
        else _get_window_form(cx, acc, ostride, rest, dstride, gather_dim, tile)
    if form is None:
        return None
    fits = acc.arg_index in cx.held or _lane_bytes(cx, acc, form) <= machine.subtarget().spad_budget
    return form if fits else None


def _get_flat_form(cx, acc, idx_t):
    """The form of an access of a one-dimensional tile, laid out as TritonGPU lays one."""
    from mlir.ir import RankedTensorType
    enc, extent = RankedTensorType(idx_t.type).encoding, cx.arg_numels[acc.arg_index]
    if enc is not None and get_bases(enc) != _get_flat_bases(acc.sizes[0], cx.lanes):
        return None
    size = 1 << (extent - 1).bit_length()
    return _WholeForm(0, [size], extent, [1], enc and _get_flat_bases(size, cx.lanes),
                        -(-size // cx.lanes))


def _get_window_form(cx, acc, ostride, rest, dstride, axis, value):
    """The form of an access of one window per index, or None unless the strides nest into the whole tensor, each window
    whole or a part _is_in_place, and one axis is spread over the lanes, folded into rows where it is longer, so no
    element leaves its lane. The index is the outermost axis of a lane's rows, a window's rows together."""
    from mlir.ir import RankedTensorType
    enc = RankedTensorType(value.type).encoding
    minor = [d for d, n in enumerate(acc.sizes) if n > 1 and dstride[d] == 1]
    bases = enc and get_bases(enc)
    if bases and minor and _get_own_load(value):
        bases = _get_minor_lane_bases(acc.sizes, minor[0], cx.lanes)
    if axis is None or not bases or not all(isinstance(x, int) for x in dstride) \
            or name_of(acc.op) not in SUBVIEW_ACCESS:
        return None
    spread = {d for basis in bases[1] for d, step in enumerate(basis) if step}
    if len(spread) != 1 or axis in spread:
        return None
    steps = sorted([(ostride, axis)] + [(dstride[d], d) for d, n in enumerate(acc.sizes) if d != axis and n > 1])
    ends = [stride for stride, _ in steps[1:]] + [cx.arg_numels[acc.arg_index]]
    at = steps.index((ostride, axis))
    extent = ends[at] // ostride
    used = _get_used_sizes(acc)
    runs = [stride * (extent if d == axis else used[d]) for stride, d in steps]
    parts = [k for k, (run, end) in enumerate(zip(runs, ends)) if run != end]
    skipped = sum(o if isinstance(o, int) else const_int(o) or 0 for o in rest) // ostride
    first = cx._flat_offset(rest + [-skipped * ostride])
    starts, lane_axis = values_of(first, cx.known), spread.pop()
    in_rows = _is_in_rows(cx, acc, steps, lane_axis, starts, ostride - runs[at - 1])
    shape = [1 << (extent - 1).bit_length() if d == axis else n for d, n in enumerate(acc.sizes)]
    if steps[0][0] != 1 or parts not in ([], [at - 1]) or (parts or starts != {0}) and not in_rows or \
            _leaves_a_row(cx, acc, steps, runs, None if shape[axis] == extent else axis):
        return None
    in_place = in_rows and shape[axis] == extent and (
        cx.held[acc.arg_index].columns == cx.lanes or shape[lane_axis] <= cx.held[acc.arg_index].columns)
    held = math.prod(acc.sizes) + (0 if in_place else math.prod(shape))
    return _WholeForm(axis, shape, extent, [ostride if d == axis else st for d, st in enumerate(dstride)],
                        _get_window_bases(bases, axis, shape),
                        held // min(shape[lane_axis], cx.lanes), skipped=skipped, first=first if parts else None,
                        bounded=[(d, n) for d, n in enumerate(used) if d != axis and n != acc.sizes[d]])


def _get_used_sizes(acc):
    """The sizes of the tile of `acc`, a load's as far as its mask, one that starts at 0, is known to go."""
    if not is_load_kind(acc.kind):
        return acc.sizes
    return [hi if lo == 0 and isinstance(hi, int) and 0 < hi < n else n
            for n, (lo, hi) in zip(acc.sizes, get_mask_window(acc.op, acc.sizes))]


def _is_in_rows(cx, acc, steps, lane_axis, starts, last):
    """Whether the windows of the load `acc`, which start at one of `starts`, none past `last`, are whole rows of the
    slot, or whole lane rounds of one from lane 0 on, along `lane_axis`, and the other `steps` whole rows."""
    slot, n = cx.held.get(acc.arg_index) if is_load_kind(acc.kind) else None, acc.sizes[lane_axis]
    if slot is None or slot.step != 1 or not starts or n % slot.columns and n % cx.lanes or \
            any(step != 1 if d == lane_axis else step % slot.columns for step, d in steps):
        return False
    return all(0 <= v <= last and slot.position(v)[0] == 0 and (
        v % slot.columns + n <= slot.columns or v % slot.columns == n % slot.columns == 0) for v in starts)


def _leaves_a_row(cx, acc, steps, runs, bounded):
    """Whether an axis that steps through a row of the slot of `acc` goes on into the next in no whole lane rounds and
    rows, or is `bounded`. In a slot as wide as the lanes, whose rows are one run, steps of one stay in it."""
    slot = cx.held.get(acc.arg_index)
    return slot is not None and slot.step == 1 and any(
        step % slot.columns and run > slot.columns and (step != 1 or slot.columns != cx.lanes) and (
            d == bounded or not slot.runs_over_rows(max(step, cx.lanes), run // max(step, cx.lanes)))
        for (step, d), run in zip(steps, runs))


def _get_minor_lane_bases(sizes, minor, lanes):
    """The bases the v6e gives a tile of `sizes`: axis `minor` over the lanes, a lane's rows the other axes, innermost
    first, then the rounds of a `minor` longer than the lanes."""
    bit = lambda d, b: [1 << b if k == d and 1 << b < sizes[d] else 0 for k in range(len(sizes))]
    bits = lambda d, first=0: [bit(d, b) for b in range(first, (sizes[d] - 1).bit_length())]
    lane_bits = lanes.bit_length() - 1
    return ([x for d in reversed(range(len(sizes))) if d != minor for x in bits(d)] + bits(minor, lane_bits),
            [bit(minor, b) for b in range(lane_bits)])


def _before_conversions(v):
    """The tile `v` is, elements and all, before any conversion of its layout."""
    while name_of(producer(v)) == "ttg.convert_layout":
        v = producer(v).operands[0]
    return v


def _get_own_load(v):
    """The load that makes `v` for one reader, into a tile of its own: its layout is free. Else None."""
    load = producer(v)
    if name_of(load) != TransferOp.OPERATION_NAME:
        return None
    fresh = name_of(producer(load.operands[2])) == "bufferization.alloc_tensor"
    return load if fresh and len(list(v.uses)) == len(list(load.operands[2].uses)) == 1 else None


def _get_window_bases(bases, axis, shape):
    """`bases` for a tile of `shape` whose axis `axis` is the outermost of a lane's rows."""
    return ([basis for basis in bases[0] if not basis[axis]]
            + [[1 << b if d == axis else 0 for d in range(len(shape))] for b in range(shape[axis].bit_length() - 1)],
            bases[1])


def _get_carrying_loops(cx, acc):
    """The scf.for loops around `acc`, outermost first, through which its tensor's tile is carried, loaded before them
    and stored after; None where another access in them, or a pointer this does not follow, reaches the tensor."""
    loops, op = [], op_of(acc.op.parent)
    while op != cx.func.operation:
        if op.name != "scf.for":
            return None if loops or _is_in_loop(cx, op) else []
        loops.insert(0, op)
        op = op_of(op.parent)
    if not loops:
        return []
    todo, inside = [cx.tensor_args[acc.arg_index]], {op for op in map(op_of, walk(loops[0]))}
    while todo:
        for use in todo.pop().uses:
            user = op_of(use.owner)
            if user.name in _ADDRESS_OPS:
                todo += list(user.results)
            elif user != op_of(acc.op) and (user in inside or user.name not in _ACCESS_OPS):
                return None
    return loops


def _is_in_loop(cx, op):
    """Whether `op` is inside a loop of the kernel."""
    while op != cx.func.operation:
        if op.name in ("scf.for", "scf.while"):
            return True
        op = op_of(op.parent)
    return False


def _lane_bytes(cx, acc, form):
    """The bytes of a lane the tile of the whole tensor, one the slot is not itself, takes with every tile the kernel
    makes."""
    from mlir.ir import RankedTensorType, ShapedType
    share = lambda n, elem: -(-n // cx.lanes) * elem_bytes(elem)
    made = [ShapedType(r.type) for op in walk(cx.func.operation) for r in op.results
            if isinstance(r.type, RankedTensorType) and ShapedType(r.type).has_static_shape
            and not holds_type(r, "ptr", "ptr") and not holds_type(r, "tt", "ptr") and not _is_fused_away(r)]
    return form.rows * elem_bytes(acc.elem) + sum(share(math.prod(t.shape), t.element_type) for t in made)


def _is_fused_away(tile):
    """Whether `tile` takes no room of its own: a view, or what an elementwise op makes for elementwise ops alone, which
    are one loop nest once fused."""
    name = name_of(producer(tile))
    return name in ("tensor.expand_shape", "tensor.collapse_shape") or (
        name in _ELEMENTWISE_OPS and all(op_of(use.owner).name in _ELEMENTWISE_OPS for use in tile.uses))


def _get_flat_bases(n, lanes):
    """The (register bases, lane bases) TritonGPU gives a one-dimensional tile of `n`: element i on lane i % lanes."""
    return ([[1 << b] for b in range(lanes.bit_length() - 1, (n - 1).bit_length())],
            [[1 << b if 1 << b < n else 0] for b in range(lanes.bit_length() - 1)])


def _load_whole(cx, acc, form):
    """The tile of the tensor of `acc`, or of the part of each row its windows take, loaded."""
    from mlir.dialects import bufferization
    from mlir.ir import Attribute, RankedTensorType
    whole = RankedTensorType.get(form.shape, acc.elem, form.bases and Attribute.parse(spell(form.bases)))
    return _move_whole(cx, acc, form, Direction.load, bufferization.AllocTensorOp(whole, []).result).results[0]


def _move_whole(cx, acc, form, kind, tile):
    """The transfer between the tensor of `acc` and `tile`, which holds all of it or a part of each row."""
    attrs = cx.base_attrs(kind, form.strides, acc.arg_index)
    short = sorted([*form.bounded, *([(form.axis, form.extent)] if form.shape[form.axis] != form.extent else [])])
    cx._runtime_attrs(attrs, [d for d, _ in short], 0, [])
    bounds = [cx.const(v) for _, n in short for v in (0, n)]
    return cx.transfer(acc.dram, cx.const(0) if form.first is None else form.first, tile, attrs, masked=bounds)


def _rewrite_slot_gather(cx, acc, idx_t, ostride, rest, _value, form):
    """The indexed load `acc` of a tensor the scratchpad holds, taken from its tile element by element or window by
    window (pytorchsim.gather): nothing leaves the scratchpad. Where its mask is off it holds the pad."""
    from mlir.dialects import bufferization
    from mlir.ir import Attribute, InsertionPoint, IntegerAttr, RankedTensorType
    out = acc.op.results[0]
    ty = RankedTensorType(out.type)
    with InsertionPoint(acc.op):
        whole = _load_whole(cx, acc, form)
        bases = form.bases and (_get_flat_bases(acc.sizes[0], cx.lanes) if len(acc.sizes) == 1
                                else _get_window_bases(form.bases, form.axis, acc.sizes))
        copied = _get_copied_index(cx, idx_t, ostride, rest) if len(acc.sizes) == 1 else None
        if copied is not None:
            cx.scalar_reads.setdefault(copied, str(acc.op))
            index = cx.scalar_copy(copied)
        else:
            index = _build_element_index(cx, idx_t, ostride, rest, [], acc.op.location) if len(acc.sizes) == 1 \
                else _build_window_index(cx, idx_t, form.skipped)
            index = _clamp_index(index, form.extent, acc.op.location)
        init = bufferization.AllocTensorOp(RankedTensorType.get(
            acc.sizes, acc.elem, bases and Attribute.parse(spell(bases))), []).result
        got = GatherOp(init.type, whole, index, init, IntegerAttr.get(cx.i64, form.axis)).result
        got = _build_masked(cx, acc, got)
        out.replace_all_uses_with(_in_layout(got, get_bases(ty.encoding)) if bases else got)
    acc.op.operation.erase()
    _erase_ptr_if_dead(acc.ptr)
    while copied is not None and not list(idx_t.uses):
        made = producer(idx_t)
        cx.read_in_order.pop(idx_t, None)
        if name_of(made) == TransferOp.OPERATION_NAME:
            return made.erase()
        idx_t = made.operands[0]
        made.erase()


def _rewrite_scatter(cx, acc, idx_t, ostride, rest, value, form):
    """The indexed store `acc` as the v6e runs a scatter: the tensor loaded whole, each element or window put at its
    index in order (pytorchsim.scatter, whose last write of a place stays), and the tensor stored, both outside the
    loops it is carried through."""
    from mlir.dialects import arith, scf
    from mlir.ir import Attribute, InsertionPoint, RankedTensorType
    src = value
    outside = InsertionPoint(form.loops[0]) if form.loops else InsertionPoint(acc.op)
    with outside:
        tile = _load_whole(cx, acc, form)
    loops, tile = _carry_through(form.loops, tile)
    count = None
    with InsertionPoint(acc.op):
        if len(acc.sizes) == 1:
            index, count = _build_scatter_index(cx, acc, idx_t, ostride, rest)
        else:
            index = _build_window_index(cx, idx_t, form.skipped)
            axes, bounds = cx.bounds_and_pad(acc.op, acc.sizes, acc.elem)[:2]
            if axes:
                index = elementwise_generic([index], elem_type(index), lambda i: _build_inside(
                    cx, [(1, *bounds)], i, arith.ConstantOp(i.type, -1).result), acc.op.location)
            bases = _get_window_bases(form.bases, form.axis, acc.sizes)
            load = _get_own_load(src)
            if load is not None:
                ty = RankedTensorType(src.type)
                ty = RankedTensorType.get(list(ty.shape), ty.element_type, Attribute.parse(spell(bases)))
                load.operands[2].set_type(ty)
                src.set_type(ty)
            src = _in_layout(src, bases)
        dims = [n for n in argument_sizes(cx.func, acc.arg_index) or () if n != 1]
        rows = len(acc.sizes) > 1 and len(dims) == 2 and dims[1] == ostride
        put = ScatterOp(tile.type, src, index, tile, count=count, matrix_rows=rows).result
    for loop in reversed(loops):
        last = op_of(list(loop.regions[0].blocks[0].operations)[-1])
        with InsertionPoint(last):
            scf.YieldOp(list(last.operands) + [put])
        last.erase()
        put = loop.results[len(loop.results) - 1]
    with InsertionPoint.after(loops[0]) if loops else InsertionPoint(acc.op):
        tx = _move_whole(cx, acc, form, Direction.store, put)
    _retire_access(acc.op, acc.kind, tx, acc.ptr)
    return tx


def _carry_through(loops, tile):
    """`loops`, outermost first, rebuilt to carry `tile` as their last value, and that value inside the innermost; the
    yields are the caller's to extend."""
    from mlir.ir import InsertionPoint, Operation
    made = []
    for loop in loops:
        new = Operation.create("scf.for", results=[r.type for r in loop.results] + [tile.type],
                               operands=list(loop.operands) + [tile], attributes=dict(loop.attributes.items()),
                               regions=1, loc=loop.location, ip=InsertionPoint(loop))
        old = loop.regions[0].blocks[0]
        body = new.regions[0].blocks.append(*[a.type for a in old.arguments], tile.type)
        for a, b in zip(old.arguments, body.arguments):
            a.replace_all_uses_with(b)
        for op in list(old.operations):
            body.append(op)
        for a, b in zip(loop.results, new.results):
            a.replace_all_uses_with(b)
        loop.erase()
        made.append(new)
        tile = body.arguments[len(body.arguments) - 1]
    return made, tile


def _in_layout(v, bases):
    """`v` laid out by `bases`, converted where it is not."""
    from mlir.ir import Attribute, Operation, RankedTensorType
    ty = RankedTensorType(v.type)
    if get_bases(ty.encoding) == bases:
        return v
    return Operation.create("ttg.convert_layout", operands=[v], results=[
        RankedTensorType.get(list(ty.shape), ty.element_type, Attribute.parse(spell(bases)))]).results[0]


def _clamp_index(index, extent, loc):
    """`index` in [0, `extent`) as 32-bit integers, as XLA clamps the start indices of a gather."""
    from mlir.dialects import arith
    from mlir.ir import IntegerType
    ity, i32 = elem_type(index), IntegerType.get_signless(32)

    def clamp(i):
        low = arith.MaxSIOp(i, arith.ConstantOp(ity, 0).result).result
        i = arith.MinSIOp(low, arith.ConstantOp(ity, extent - 1).result).result
        return arith.TruncIOp(i32, i).result if elem_bits(ity) > 32 else i
    return elementwise_generic([index], i32 if elem_bits(ity) > 32 else ity, clamp, loc)


def _get_copied_index(cx, idx_t, ostride, rest):
    """The scratchpad argument whose element i is entry i of the index `idx_t` of a gather, where the scalar
    instructions may read it in the copy the launch's prologue makes, as XLA's read up to SCALAR_INDICES; else None."""
    while name_of(producer(idx_t)) in ("ttg.convert_layout", "arith.extsi"):
        idx_t = producer(idx_t).operands[0]
    k = cx.read_in_order.get(idx_t)
    plain = ostride == 1 and not any(not isinstance(o, int) or o for o in rest)
    return k if plain and k is not None and k not in cx.stored and cx.arg_numels[k] <= SCALAR_INDICES else None


def _build_window_index(cx, idx_t, shift):
    """The window of the tensor each of `idx_t` names, `shift` past it, as one row every lane holds."""
    from mlir.dialects import arith, tensor
    from mlir.ir import Attribute, RankedTensorType
    ity, n = elem_type(idx_t), idx_t.type.shape[0]
    bits, lane_bits = range(n.bit_length() - 1), cx.lanes.bit_length() - 1
    idx_t = _in_layout(idx_t, ([[1 << b] for b in bits], [[0]] * lane_bits))
    row = Attribute.parse(spell(([[0, 1 << b] for b in bits], [[0, 0]] * lane_bits)))
    idx_t = tensor.ExpandShapeOp(RankedTensorType.get([1, n], ity, row), idx_t, [[0, 1]], [], [1, n]).result
    return idx_t if not shift else elementwise_generic(
        [idx_t], ity, lambda i: arith.AddIOp(i, arith.ConstantOp(ity, shift).result).result, idx_t.owner.location)


def _build_scatter_index(cx, acc, idx_t, ostride, rest):
    """(the element of the tensor each of `idx_t` names; -1, which names none, where the store's mask bounds the tile,
    the constant bound from which on that is all of them or None)."""
    bounds = cx.bounds_and_pad(acc.op, acc.sizes, acc.elem) if name_of(acc.op) in SUBVIEW_ACCESS else ([], [])
    bounds = _by_axis(*bounds[:2])
    ends = [end for end in (const_int(high) for _, _, high in bounds) if end is not None]
    return _build_element_index(cx, idx_t, ostride, rest, bounds, acc.op.location), min(ends, default=None)


def _by_axis(axes, bounds):
    """[(axis, low, high)] of bounds given as (axes, [low, high, ...])."""
    return [(axis, bounds[2 * k], bounds[2 * k + 1]) for k, axis in enumerate(axes)]


def _build_element_index(cx, idx_t, ostride, rest, bounds, loc):
    """`idx_t` * `ostride` past the offsets `rest`, -1 outside the `bounds` [(axis, low, high)]."""
    from mlir.dialects import arith
    if ostride == 1 and not bounds and all(isinstance(o, int) for o in rest) and not sum(rest):
        return idx_t
    ity, flat = elem_type(idx_t), cx._flat_offset(rest)

    def place(idx):
        at = arith.AddIOp(arith.MulIOp(idx, arith.ConstantOp(ity, ostride).result).result,
                          arith.IndexCastOp(ity, flat).result).result
        return _build_inside(cx, bounds, at, arith.ConstantOp(ity, -1).result) if bounds else at
    return elementwise_generic([idx_t], ity, place, loc)


def _build_inside(cx, bounds, x, other):
    """In the body of an elementwise linalg.generic, `x` inside the `bounds` [(axis, low, high)] and `other` outside."""
    from mlir.dialects import arith
    from mlir.ir import IndexType, Operation, IntegerAttr
    inside = None
    for axis, low, high in bounds:
        i = Operation.create("linalg.index", results=[IndexType.get()], operands=[],
                             attributes={"dim": IntegerAttr.get(cx.i64, axis)}).results[0]
        for pred, bound in ((arith.CmpIPredicate.sge, low), (arith.CmpIPredicate.slt, high)):
            here = arith.CmpIOp(pred, i, bound).result
            inside = here if inside is None else arith.AndIOp(inside, here).result
    return arith.SelectOp(inside, x, other).result


def _build_masked(cx, acc, tile):
    """`tile` with the pad of the load `acc` where its mask is off."""
    from mlir.dialects import arith
    from mlir.ir import FloatType, IntegerType
    axes, bounds, pad, fill = cx.bounds_and_pad(acc.op, acc.sizes, acc.elem)
    if not axes:
        return tile
    word = IntegerType.get_signless(elem_bits(acc.elem))
    if pad is None:
        pad = arith.ConstantOp(word, fill - (1 << word.width) if fill >> (word.width - 1) else fill).result
    elif word.width < 64:
        pad = arith.TruncIOp(word, pad).result
    pad = arith.BitcastOp(acc.elem, pad).result if isinstance(acc.elem, FloatType) else pad
    return elementwise_generic([tile], acc.elem, lambda x: _build_inside(cx, _by_axis(axes, bounds), x, pad),
                               acc.op.location)


def _rewrite_masked_offsets(cx, offsets_t, mask, arg_index, tile_elem, access_op,
                         stride=1, kind=Direction.store, base=None):
    """offsets_t with each masked-off entry moved to its masked offset: a read's in its tensor's first row whatever `base` the
    transfer adds (build_read_masked_offset), a write's past its tensor's end (_masked_offset)."""
    from mlir.ir import (
        AffineMap, AffineMapAttr, ArrayAttr, DenseI32ArrayAttr, Operation, RankedTensorType, ShapedType)
    from mlir.dialects import arith, linalg, tensor

    st = ShapedType(offsets_t.type)
    shape, elem = list(st.shape), st.element_type
    if is_load_kind(kind) and arg_index != DRAM_ARG_POINTER_TILE:
        cst = build_read_masked_offset(base, stride, elem, access_op.location)
    else:
        masked_offset = _masked_offset(cx, arg_index, tile_elem, access_op, stride)
        if not (-2 ** 31 <= masked_offset < 2 ** 31) and elem_bits(elem) <= 32:
            raise Fatal(f"parking offset {masked_offset} does not fit the index element "
                         f"{elem}: {access_op}")
        cst = arith.ConstantOp(elem, masked_offset).result
    rank = len(shape)
    ident = AffineMapAttr.get(AffineMap.get_identity(rank))
    par = parallel_iterator()

    has_masked_offset = splat(cst, offsets_t, access_op.location)
    masked_offset_ty = RankedTensorType.get(shape, elem, RankedTensorType(offsets_t.type).encoding)
    empty2 = Operation.create("tensor.empty", results=[masked_offset_ty]).results[0]
    gen = Operation.create(
        "linalg.generic", results=[masked_offset_ty],
        operands=[mask, offsets_t, has_masked_offset, empty2],
        attributes={"indexing_maps": ArrayAttr.get([ident] * 4),
                    "iterator_types": ArrayAttr.get([par] * rank),
                    "operandSegmentSizes": DenseI32ArrayAttr.get([3, 1])},
        regions=1)
    i1 = ShapedType(mask.type).element_type
    blk = gen.regions[0].blocks.append(i1, elem, elem, elem)
    from mlir.ir import InsertionPoint as _IP
    with _IP(blk):
        linalg.YieldOp([arith.SelectOp(blk.arguments[0], blk.arguments[1],
                                       blk.arguments[2]).result])
    return gen.results[0]


def _masked_offset(cx, arg_index, elem, access_op, stride=1):
    from mlir.ir import ShapedType
    if arg_index == DRAM_ARG_POINTER_TILE:
        return -(1 << 60)
    arg_elem = ShapedType(cx.tensor_args[arg_index].type).element_type
    total = cx.arg_numels[arg_index] * elem_bytes(arg_elem)
    masked_offset = (((total + 63) // 64) * 64) // elem_bytes(elem)
    if stride != 1:
        if not isinstance(stride, int) or stride < 1:
            raise Fatal(f"cannot park a masked scatter whose gathered stride "
                         f"{stride} is not a positive constant: {access_op}")
        masked_offset = -(-masked_offset // stride)
    return masked_offset


def _build_index_buffer(cx, idx_t):
    from mlir.ir import IntegerType, ShapedType
    from mlir.dialects import bufferization
    ish = ShapedType(idx_t.type)
    elem = ish.element_type
    if not isinstance(elem, IntegerType):
        raise Fatal(f"an indirect transfer's index tile is {elem}, which "
                     f"is not an integer, so the DMA's index field cannot "
                     f"describe it: {idx_t}")
    if elem_bytes(elem) not in (4, 8):
        raise Fatal(
            f"an indirect transfer's index tile is {elem}, which the DMA "
            f"descriptor's indirect_esize cannot name -- it dispatches on "
            f"1, 2, 4 and 8 bytes and asserts otherwise. "
            f"tts.make_gather_scatter_tptr is supposed to have refused this "
            f"upstream, so its ODS has changed: {idx_t}")
    src = _already_a_tile(idx_t)
    if src is not None and src not in cx.claimed_index:
        cx.claimed_index.add(src)
        return src
    dest = bufferization.AllocTensorOp(idx_t.type, [], copy=idx_t).result
    cx.claimed_index.add(dest)
    return dest


def _already_a_tile(idx_t):
    o = producer(idx_t)
    if (name_of(o) != TransferOp.OPERATION_NAME
            or not is_load(o)):
        return None
    return idx_t


def _rewrite_into_transfer(cx, acc, dram_offset, dstride, index=None, ostride=None, value=None,
            note=False, gather_dim=None, cut=None, dram_bound=False, floor=None):
    from mlir.ir import IntegerAttr, IntegerType
    from mlir.dialects import arith
    i64 = IntegerType.get_signless(64)
    if name_of(acc.op) in SUBVIEW_ACCESS:
        bounded_dims, bounds, pad_op, fill = cx.bounds_and_pad(
            acc.op, acc.sizes, acc.elem)
    else:
        bounded_dims, bounds, pad_op, fill = [], [], None, 0
    if floor is not None:
        bounded_dims, bounds = _build_floor_bounds(cx, bounded_dims, bounds, acc.sizes, floor, dram_offset)
    dstride, dyn_stride_axes, dyn_stride_ops = cx.stride_attrs(dstride)
    for form, found in (("an index per element", index is not None),
                        ("a wrapping or stepping address", cut and not is_load_kind(acc.kind)),
                        ("a stride known only at run time", dyn_stride_axes),
                        ("an offset below the tensor", floor is not None)):
        if found:
            _refuse_scratchpad(cx, acc.arg_index, form, acc.op)
    scratchpad = _build_tile_buffer(acc.op, acc.kind, acc.sizes, acc.elem, value)
    attrs = cx.base_attrs(acc.kind, dstride, acc.arg_index)
    ostride_op = None
    if index is not None:
        if not isinstance(ostride, int):
            attrs["offset_stride"] = IntegerAttr.get(i64, 0)
            ostride_op = arith.IndexCastOp(i64, ostride).result
        else:
            if not 0 <= ostride <= 0xFFFF:
                raise Fatal(f"offset_stride {ostride} does not fit the "
                             f"descriptor's uint16 field: {acc.op}")
            attrs["offset_stride"] = IntegerAttr.get(i64, ostride)
        if gather_dim is not None:
            attrs["gather_dim"] = IntegerAttr.get(i64, gather_dim)
    cx._runtime_attrs(attrs, bounded_dims, fill, dyn_stride_axes)
    tx = cx.transfer(acc.dram, dram_offset, scratchpad, attrs, index=index, masked=bounds,
                     fill=pad_op, strides=dyn_stride_ops,
                     offset_stride=ostride_op)
    if dram_bound:
        tx.opview.dram_bound = True
    if cut:
        from mlir.ir import ArrayAttr, DenseI64ArrayAttr
        tx.opview.delinearize = ArrayAttr.get([DenseI64ArrayAttr.get(f) for f in cut])
    retired = _retire_access(acc.op, acc.kind, tx, acc.ptr)
    if is_load_kind(acc.kind) and acc.arg_index in cx.held and dstride == [1] and const_int(dram_offset) == 0:
        cx.read_in_order[retired] = acc.arg_index
    if note:
        cx.note_staging(retired, scratchpad, tx)
    return tx


def _build_floor_bounds(cx, axes, bounds, sizes, floor, dram_offset):
    """`axes`, `bounds` with the lower end of `floor`'s axis raised to its first position inside the tensor,
    ceil(-dram_offset / stride): a position below it addresses before the tensor and takes the pad."""
    from mlir.dialects import arith
    axis, stride = floor
    zero = cx.const(0)
    first = arith.MaxSIOp(zero, arith.CeilDivSIOp(arith.SubIOp(zero, dram_offset).result, cx.const(stride)).result).result
    axes, bounds = list(axes), list(bounds)
    if axis in axes:
        at = 2 * axes.index(axis)
        low = arith.MaxSIOp(bounds[at], first).result
        bounds[at:at + 2] = [low, arith.MaxSIOp(bounds[at + 1], low).result]
        return axes, bounds
    low = arith.MinSIOp(first, cx.const(sizes[axis])).result
    at = 2 * sum(1 for a in axes if a < axis)
    axes.insert(at // 2, axis)
    bounds[at:at] = [low, cx.const(sizes[axis])]
    return axes, bounds


def _build_alloc(sizes, elem, encoding):
    from mlir.ir import RankedTensorType
    from mlir.dialects import bufferization
    return bufferization.AllocTensorOp(RankedTensorType.get(sizes, elem, encoding), []).result


def _build_tile_buffer(access_op, kind, sizes, elem, value=None):
    from mlir.ir import RankedTensorType
    if is_load_kind(kind):
        loaded = RankedTensorType(access_op.results[0].type)
        if list(loaded.shape) != list(sizes):
            raise Fatal(f"an access whose result is not its tile {sizes}: {access_op}")
        return _build_alloc(sizes, elem, loaded.encoding)
    return access_op.operands[1] if value is None else value


def _retire_access(access_op, kind, tx, ptr_op=None):
    t = None
    if is_load_kind(kind):
        t = tx.results[0]
        access_op.results[0].replace_all_uses_with(t)
    access_op.operation.erase()
    if ptr_op is not None:
        _erase_ptr_if_dead(ptr_op)
    return t


def _erase_ptr_if_dead(ptr_op):
    if any(len(list(r.uses)) for r in ptr_op.results):
        return
    ptr_op.operation.erase()


def _get_access(cx, access_op, kind, base, ptr_op, sizes, value=None):
    dram_arg, arg_index = cx.base_memref(base)
    return _Access(access_op, ptr_op, kind, sizes,
                   _get_tile_elem(access_op, kind, dram_arg, value),
                   cx.flat_view(dram_arg, arg_index), arg_index)


def _get_tile_elem(access_op, kind, dram_arg, value=None):
    from mlir.ir import ShapedType
    if is_load_kind(kind):
        v = access_op.results[0]
    else:
        v = access_op.operands[1] if value is None else value
    return ShapedType(v.type).element_type


def _lower_ptr_to_int(cx, func):
    from mlir.ir import InsertionPoint, IntegerType
    from mlir.dialects import arith, memref
    i64 = IntegerType.get_signless(64)
    n = 0
    for op in walk(func.operation):
        if op.name not in ("tt.ptr_to_int", "tptr.ptrtoint"):
            continue
        if rank_of(op.results[0]) is not None:
            raise Fatal(f"a TENSOR tt.ptr_to_int outlived _rewrite_pointer_tiles, "
                         f"which dissolves those first: {op}")
        dram_arg, arg_index = cx.base_memref(op.operands[0])
        _refuse_scratchpad(cx, arg_index, "its address", op)
        dram = cx.flat_view(dram_arg, arg_index)
        with InsertionPoint(op):
            base = memref.ExtractAlignedPointerAsIndexOp(dram).result
            addr = arith.IndexCastOp(i64, base).result
        op.results[0].replace_all_uses_with(addr)
        op.operation.erase()
        n += 1
    return n


def _drop_dead_ptr_casts(func):
    from mlir.ir import InsertionPoint, Operation
    for op in [o for o in walk(func.operation)
               if name_of(o) == "builtin.unrealized_conversion_cast"
               and o.results and holds_type(o.results[0], "ptr", "ptr")]:
        up = op_of(getattr(op.operands[0], "owner", None))
        if (up is None
                or name_of(up) != "builtin.unrealized_conversion_cast"
                or not holds_type(op.operands[0], "tt", "ptr")):
            continue
        with InsertionPoint(op):
            new = Operation.create(
                "builtin.unrealized_conversion_cast",
                results=[op.results[0].type], operands=[up.operands[0]],
                loc=op.location).results[0]
        op.results[0].replace_all_uses_with(new)
        op.operation.erase()
    for op in [o for o in walk(func.operation)
               if name_of(o) == "builtin.unrealized_conversion_cast"
               and o.results and holds_type(o.results[0], "tt", "ptr")]:
        if not any(True for _ in op.results[0].uses):
            op.operation.erase()


def _get_mask_subview(access_op, sizes):
    dims = (int_array(access_op.attributes["static_mask_dims"])
            if "static_mask_dims" in access_op.attributes else [])
    lows = (int_array(access_op.attributes["static_mask_lows"])
            if "static_mask_lows" in access_op.attributes
            else [0] * len(dims))
    if len(lows) != len(dims):
        raise Fatal(f"static_mask_lows has {len(lows)} entries for "
                     f"{len(dims)} extents: {access_op}")
    mask_ops, low_ops, other, _ = split_access_operands(access_op)
    n_dyn = sum(1 for m in dims if m == KDYN)
    if len(mask_ops) != n_dyn:
        raise Fatal(f"{len(mask_ops)} mask operands but static_mask_dims "
                     f"asks for {n_dyn}: {access_op}")
    n_low = sum(1 for m in lows if m == KDYN)
    if len(low_ops) != n_low:
        raise Fatal(f"{len(low_ops)} mask_lows operands but static_mask_lows "
                     f"asks for {n_low}: {access_op}")
    if dims and len(dims) != len(sizes):
        raise Fatal(f"static_mask_dims has {len(dims)} entries for a "
                     f"rank-{len(sizes)} tile: {access_op}")
    return dims, lows, mask_ops, low_ops, other


def _covered_axes(dims, lows, sizes):
    return [lo == 0 and m != KDYN and m >= s
            for lo, m, s in zip(lows, dims, sizes)]


def _get_pad_bits(other, elem_type):
    import struct
    from mlir.ir import FloatAttr, FloatType, IntegerAttr, IntegerType
    owner = getattr(other, "owner", None)
    owner = op_of(owner)
    if name_of(owner) != "arith.constant":
        return None
    attr = owner.attributes["value"]
    if isinstance(elem_type, IntegerType):
        width = IntegerType(elem_type).width
        return IntegerAttr(attr).value & ((1 << width) - 1)
    if not isinstance(elem_type, FloatType):
        raise Fatal(f"`other=` of non-numeric type {elem_type} not supported")
    v = FloatAttr(attr).value
    if str(elem_type) == "bf16":
        return int.from_bytes(struct.pack("<f", v), "little") >> 16
    if FloatType(elem_type).width == 8 and v == 0.0:
        return 0x80 if struct.pack("<d", v)[7] & 0x80 else 0
    fmt = {16: "<e", 32: "<f", 64: "<d"}.get(FloatType(elem_type).width)
    if fmt is None:
        raise Fatal(f"`other=` on element type {elem_type} not supported "
                     f"(no host encoding for its bit pattern)")
    return int.from_bytes(struct.pack(fmt, v), "little")


def _build_pad_i64(other, elem_type, arith, i64):
    from mlir.ir import IntegerType, FloatType
    if isinstance(elem_type, IntegerType):
        width, v = IntegerType(elem_type).width, other
    elif isinstance(elem_type, FloatType):
        width = FloatType(elem_type).width
        v = arith.BitcastOp(IntegerType.get_signless(width), other).result
    else:
        raise Fatal(f"runtime `other=` of non-numeric type {elem_type}")
    return arith.ExtUIOp(i64, v).result if width < 64 else v


def _get_access_encoding(access_op):
    from mlir.ir import RankedTensorType
    tile = access_op.results[0] if len(access_op.results) else access_op.operands[1]
    return RankedTensorType(tile.type).encoding if isinstance(tile.type, RankedTensorType) else None


_DOT = "pytorchsim.dot"
_SLT, _SGT = 2, 4


def _take_dot_operands(dot):
    """The dot's B as the tile it is made of: an 8-bit float tile widened to A's element (an extf, through a transpose
    too) as that tile, and a tile selected by k + offset < bound along K, zeros elsewhere, as that tile with the dot's
    k_bound (bound - offset), unless something but such dots reads the selected tile, which is then made whichever way
    the dot reads it; the ops left erased when nothing else reads them."""
    from mlir.dialects import arith
    from mlir.ir import InsertionPoint, Operation
    _take_narrow_b(dot)
    got = _bounded_b(dot)
    select = producer(dot.operands[1])
    if got is None or any(u.operand_number != 1 or _bounded_b(op_of(u.owner)) is None for u in select.results[0].uses):
        return
    tile, bound, offset, broadcast = got
    d = op_of(dot)
    with InsertionPoint(d), d.location:
        if offset is not None:
            bound = arith.SubIOp(bound, offset).result
        new = Operation.create(_DOT, results=[r.type for r in d.results],
                               operands=[d.operands[0], tile, d.operands[2], bound],
                               attributes={a.name: a.attr for a in d.attributes})
    d.results[0].replace_all_uses_with(new.results[0])
    d.erase()
    for o in (select, broadcast):
        if all(not list(r.uses) for r in o.results):
            o.erase()


def _bounded_b(op):
    """What _rows_selected says of the B of `op`, a dot without a k_bound; None when it is no such dot or no such B."""
    from ...support.indexing_maps import MATMUL_K, matmul_axis
    if name_of(op) != _DOT or len(op.operands) != 3:
        return None
    try:
        k_axis = matmul_axis(op, 1, MATMUL_K)
    except ValueError:
        return None
    return None if _k_on_lanes(op.operands[1].type, k_axis) else _rows_selected(producer(op.operands[1]), k_axis)


def _take_narrow_b(dot):
    """`dot`'s B, when an extf of an 8-bit float tile to A's element type or a linalg.transpose of one, as the 8-bit
    tile (transposed the same way)."""
    from mlir.dialects import linalg, tensor
    from mlir.ir import InsertionPoint, RankedTensorType
    a, b = dot.operands[0], dot.operands[1]
    want = RankedTensorType(a.type).element_type
    owner = producer(b)
    perm = None
    if owner is not None and owner.name == "linalg.transpose":
        perm = owner.attributes["permutation"]
        widen = producer(owner.operands[0])
    else:
        widen = owner
    narrow = _widened(widen, want)
    if narrow is None:
        return
    if perm is not None:
        init_t = RankedTensorType(owner.operands[1].type)
        with InsertionPoint(op_of(dot)), op_of(dot).location:
            elt = RankedTensorType(narrow.type).element_type
            empty = tensor.EmptyOp(list(init_t.shape), elt, encoding=init_t.encoding).result
            moved = linalg.transpose(narrow, outs=[empty], permutation=int_array(perm))
            narrow = moved.results[0] if hasattr(moved, "results") else moved
    dot.operands[1] = narrow
    for o in ([owner] if perm is not None else []) + [widen]:
        if all(not list(r.uses) for r in o.results):
            o.erase()


def _widened(op, want):
    """The 8-bit float tile `op` widens to `want`, when `op` is a linalg.generic of one input whose body is that extf
    alone; else None."""
    from mlir.ir import AffineMap, Float8E4M3FNType, Float8E5M2Type, RankedTensorType
    if op is None or op.name != "linalg.generic" or len(op.operands) != 2 or len(op.results) != 1:
        return None
    if [o.operation.name for o in op.regions[0].blocks[0].operations] != ["arith.extf", "linalg.yield"]:
        return None
    rank = RankedTensorType(op.results[0].type).rank
    if any(m != AffineMap.get_identity(rank) for m in (indexing_maps(op) or [])):
        return None
    src = op.operands[0]
    try:
        elt = RankedTensorType(src.type).element_type
    except (TypeError, ValueError):
        return None
    if not any(_is(elt, t) for t in (Float8E4M3FNType, Float8E5M2Type)):
        return None
    return src if RankedTensorType(op.results[0].type).element_type == want else None


def _is(elt, cls):
    try:
        cls(elt)
        return True
    except (TypeError, ValueError):
        return False


def _rows_selected(op, k_axis):
    """(tile, bound, offset or None, broadcast) when `op` is a linalg.generic selecting a rank-2 tile by a mask
    broadcast from a 1-D k + offset < bound along `k_axis` against a zero fill; else None."""
    from mlir.ir import AffineMap
    if not _generic(op, 3, ["arith.select"]):
        return None
    args = list(op.regions[0].blocks[0].arguments)
    if [args.index(v) if v in args else None for v in _body(op)[0].operands] != [0, 1, 2]:
        return None
    rank = len(op.results[0].type.shape)
    if rank != 2 or any(m != AffineMap.get_identity(rank) for m in indexing_maps(op)):
        return None
    mask, tile, zero = op.operands[0], op.operands[1], op.operands[2]
    if not _zero_fill(zero):
        return None
    broadcast = producer(mask)
    rows = _broadcast_rows(broadcast, k_axis)
    got = None if rows is None else _below_bound(producer(rows))
    return None if got is None else (tile, got[0], got[1], broadcast)


def _broadcast_rows(op, k_axis):
    """The 1-D mask `op` (a generic of one input that yields it) broadcasts along every axis but `k_axis`; else None."""
    from mlir.ir import AffineDimExpr
    if not _generic(op, 1, []):
        return None
    maps = indexing_maps(op)
    if len(maps[0].results) != 1 or not isinstance(maps[0].results[0], AffineDimExpr):
        return None
    return op.operands[0] if AffineDimExpr(maps[0].results[0]).position == k_axis else None


def _below_bound(op):
    """(bound, offset or None) of a generic comparing a row index (_row_index) below a fill (slt, or sgt the other
    way round); else None."""
    from mlir.ir import IntegerAttr
    if not _generic(op, 2, ["arith.cmpi"]):
        return None
    cmp = _body(op)[0]
    args = list(op.regions[0].blocks[0].arguments)
    order = [args.index(v) if v in args else None for v in cmp.operands]
    pred = IntegerAttr(cmp.attributes["predicate"]).value
    if sorted(order, key=lambda x: -1 if x is None else x) != [0, 1]:
        return None
    lo, hi = (order[0], order[1]) if pred == _SLT else (order[1], order[0]) if pred == _SGT else (None, None)
    if lo is None:
        return None
    offset = _row_index(producer(op.operands[lo]))
    bound = _fill_value(op.operands[hi])
    return None if offset is False or bound is None else (bound, offset)


def _row_index(op):
    """None for a 1-D index tile (linalg.index of dim 0, cast), the scalar it adds for that tile plus a fill, False
    for anything else."""
    from mlir.ir import IntegerAttr
    if _generic(op, 0, ["linalg.index", "arith.index_cast"]):
        return None if IntegerAttr(_body(op)[0].attributes["dim"]).value == 0 else False
    if not _generic(op, 2, ["arith.addi"]):
        return False
    args = list(op.regions[0].blocks[0].arguments)
    order = [args.index(v) if v in args else None for v in _body(op)[0].operands]
    if sorted(order, key=lambda x: -1 if x is None else x) != [0, 1]:
        return False
    for idx, c in ((0, 1), (1, 0)):
        if _row_index(producer(op.operands[idx])) is None:
            value = _fill_value(op.operands[c])
            return False if value is None else value
    return False


def _generic(op, n_in, body):
    """Whether `op` is a linalg.generic of `n_in` inputs, one output, whose body is the ops `body` and a yield."""
    if op is None or name_of(op) != "linalg.generic" or len(op.results) != 1 or operand_segments(op)[0] != n_in:
        return False
    return [o.operation.name for o in op.regions[0].blocks[0].operations] == list(body) + ["linalg.yield"]


def _body(op):
    return [o.operation for o in op.regions[0].blocks[0].operations][:-1]


def _fill_value(v):
    """The scalar a linalg.fill fills `v` with, or None."""
    op = producer(v)
    return op.operands[0] if op is not None and name_of(op) == "linalg.fill" else None


def _zero_fill(v):
    """Whether `v` is a linalg.fill of a constant whose bits are all zero."""
    from mlir.ir import FloatAttr, IntegerAttr
    value = _fill_value(v)
    c = producer(value) if value is not None else None
    if c is None or name_of(c) != "arith.constant":
        return False
    for cls in (FloatAttr, IntegerAttr):
        try:
            x = cls(c.attributes["value"]).value
        except (TypeError, ValueError):
            continue
        return x == 0 and str(x)[0] != "-"
    return False


def _k_on_lanes(ty, k_axis):
    """Whether the tile type `ty` lays any lane bit on `k_axis` (its K then rides the lanes: the select stays)."""
    from mlir.ir import RankedTensorType
    from ...support.linear_layout import get_bases
    enc = RankedTensorType(ty).encoding
    bases = get_bases(enc) if enc is not None else None
    return bases is None or any(b[k_axis] for b in bases[1])
