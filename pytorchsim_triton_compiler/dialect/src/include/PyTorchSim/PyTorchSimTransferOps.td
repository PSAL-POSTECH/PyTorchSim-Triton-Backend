#ifndef PYTORCHSIM_TRANSFER_OPS
#define PYTORCHSIM_TRANSFER_OPS

include "PyTorchSim/PyTorchSimDialect.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

// The transfer and the wait as one definition: pytorchsim's ops, and togsim's records the target-specific layer
// leaves in their place for the TOG, each a def over these classes in its own dialect.

// Which way a transfer moves: DRAM into the scratchpad, out to DRAM, or out to the memory the core's scalar
// instructions read, which cannot read the scratchpad.
def PyTorchSim_Direction : I32EnumAttr<"Direction", "which way a transfer moves",
    [I32EnumAttrCase<"load", 0>, I32EnumAttrCase<"store", 1>, I32EnumAttrCase<"scalar", 2>]> {
  let cppNamespace = "::pytorchsim";
  let genSpecializedAttr = 0;
}
def PyTorchSim_DirectionAttr : EnumAttr<PyTorchSim_Dialect, PyTorchSim_Direction, "direction">;

// `extraArguments`, `extraRegions`, `extraTraits` and `extraDescription` are what one dialect's transfer adds to
// the shared ones.
class PyTorchSim_TransferBase<Dialect dialect, string mnemonic, dag extraArguments = (ins),
                              dag extraRegions = (region), list<Trait> extraTraits = [],
                              string extraDescription = "">
    : Op<dialect, mnemonic, !listconcat([DestinationStyleOpInterface, AttrSizedOperandSegments,
                                         DeclareOpInterfaceMethods<MemoryEffectsOpInterface>], extraTraits)> {
  let summary = "One DMA between DRAM and a scratchpad tile.";
  let description = !strconcat([{
    `direction` is load (DRAM into the scratchpad), store, or scalar, a store whose `dram` is the scalar
    instructions' memory. The scratchpad side `sram` is
    the operand every axis reader relates; the DRAM side carries no layout, only `dram_strides`. A tensor tile and one result is the
    form above bufferization, a memref tile and no result the form below.
    Past the six fixed slots: the `gather_indices` (read at `offset_stride`), a
    [low, high] `bounds` per `bounded_dims` entry, a runtime `dyn_pad`, one
    `dyn_strides` value per `dyn_stride_axes` entry, a runtime offset stride.
    A `delinearize` states an axis's DRAM offset by a basis, outer to inner, each element a
    (radix, stride, modulus, phase) record: the outermost radix 0 is the rest
    of the axis, a modulus 0 an affine element, and the axis's `dram_strides` entry is
    its inner element's. A `subview` moves only that rectangle of the tile,
    `dram_offset` addressing its first element; a `delinearize` is what
    legalize-transfers turns into such chunks, so the two never meet.
    A chunk bounded on an axis its subview covers is a pad chunk: the bounds are
    static and miss the subview, so every element of the subview takes the pad.
    `runtime_attribute` is the id of the togsim.runtime_attribute.index record of its gather indices.
  }], extraDescription);
  let arguments = !con((ins AnyMemRef:$dram, Index:$dram_offset,
                       AnyType:$sram, Index:$sram_offset,
                       Index:$semaphore,
                       Optional<AnyShaped>:$gather_indices,
                       Variadic<Index>:$bounds,
                       Optional<I64>:$dyn_pad,
                       Variadic<I64>:$dyn_strides,
                       Optional<I64>:$dyn_offset_stride,
                       PyTorchSim_DirectionAttr:$direction,
                       I64Attr:$dram_arg,
                       I64ArrayAttr:$dram_strides,
                       OptionalAttr<I64ArrayAttr>:$bounded_dims,
                       OptionalAttr<I64Attr>:$pad,
                       OptionalAttr<I64ArrayAttr>:$dyn_stride_axes,
                       OptionalAttr<I64Attr>:$offset_stride,
                       OptionalAttr<I64Attr>:$gather_dim,
                       OptionalAttr<I64ArrayAttr>:$chunk_sizes,
                       OptionalAttr<TypedArrayAttrBase<DenseI64ArrayAttr,
                           "one basis per tile axis, empty where it is not delinearized">>:$delinearize,
                       OptionalAttr<TypedArrayAttrBase<DenseI64ArrayAttr,
                           "one [lo, hi] per tile axis, empty where the whole axis moves">>:$subview,
                       UnitAttr:$dram_bound,
                       OptionalAttr<BoolAttr>:$async,
                       OptionalAttr<I32Attr>:$runtime_attribute), extraArguments);
  let regions = extraRegions;
  let results = (outs Optional<AnyType>:$tile);
  let hasVerifier = 1;
  let extraClassDeclaration = [{

    ::mlir::MutableOperandRange getDpsInitsMutable();
  }];
}

class PyTorchSim_WaitBase<Dialect dialect, string mnemonic>
    : Op<dialect, mnemonic, [MemoryEffects<[MemRead<PyTorchSim_Semaphore>, MemWrite<PyTorchSim_Semaphore>]>]> {
  let summary = "Block until every transfer signalled on `semaphore` since its last wait has landed.";
  let description = [{
    A transfer signals `semaphore` with the elements it moves; one wait covers every transfer signalled
    on `semaphore` since its previous wait, in any completion order, and `amount` is their sum.
    `in_flight_buffers` names every buffer those transfers touch: the scratchpad's they move into or out of,
    DRAM's, and their gather indices. What the wait reads and writes of them is the transfers in flight there
    (InFlight), not one element of their data; it is where their lives must still reach. The wait touches no
    other memory, so an op on a buffer it does not name is free of it.
  }];
  let arguments = (ins Index:$semaphore, Index:$amount,
                       Arg<Variadic<AnyRankedOrUnrankedMemRef>, "",
                           [MemRead<PyTorchSim_InFlight>, MemWrite<PyTorchSim_InFlight>]>:$in_flight_buffers);
  let hasVerifier = 1;
}

#endif
