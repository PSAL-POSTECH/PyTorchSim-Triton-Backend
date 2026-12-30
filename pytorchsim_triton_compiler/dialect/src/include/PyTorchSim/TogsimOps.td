#ifndef TOGSIM_OPS
#define TOGSIM_OPS

include "PyTorchSim/PyTorchSimDialect.td"
include "PyTorchSim/PyTorchSimTransferOps.td"

// Two kinds of ops: the records the compiler's target-specific step leaves for the TOG -- a transfer holding the DMA
// the target wrote for it, a wait, and an access the target lowered (transfer, wait, access) -- and each value the program reads from data
// (runtime_attribute.scalar, array, element, index) -- and the TOGSim API calls (togsim.hpp) the TOG passes make from them
// (dma, compute, attribute_read, memory_barrier) and lower_to_emitc writes as C++. data_value is neither: the TOG passes
// alone see it.
def Togsim_Dialect : Dialect {
  let name = "togsim";
  let summary = "The TOG's input and output: the transfer, wait, access and runtime attribute records of the target-specific step, and the TOGSim API calls built from them.";
  let cppNamespace = "::togsim";
}

class Togsim_Op<string mnemonic, list<Trait> traits = []>
    : Op<Togsim_Dialect, mnemonic, traits>;

def Togsim_DmaOp : Togsim_Op<"dma", [Togsim_CallEffects]> {
  let summary = "A DMA of the tile-operation-graph (TOG): one togsim::load or togsim::store call, signaling `semaphore` when it is an async load.";
  let description = [{
    `extents` size the dims its `dyn_dims` attribute names at run time: what a mask leaves live.
  }];
  let arguments = (ins Index:$dram_offset, Index:$semaphore, Variadic<Index>:$extents);
}

def Togsim_ComputeOp : Togsim_Op<"compute", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "The TOG's compute: one togsim::compute call.";
}

def Togsim_AttributeReadOp : Togsim_Op<"attribute_read",
    [MemoryEffects<[MemRead<PyTorchSim_RuntimeAttribute>]>]> {
  let summary = "The TOG's read of runtime attribute `id`: one togsim::scalar, or togsim::element at `indices`.";
  let arguments = (ins Variadic<Index>:$indices, I32Attr:$id, I32Attr:$rank);
  let results = (outs AnySignlessIntegerOrIndex:$value);
}

def Togsim_MemoryBarrierOp : Togsim_Op<"memory_barrier", [Togsim_CallEffects]> {
  let summary = "The TOG's barrier: one togsim::wait call, waiting every load that signaled `semaphore` since its last wait.";
  let arguments = (ins Index:$semaphore);
}

def Togsim_DataValueOp : Togsim_Op<"data_value", [Pure]> {
  let summary = "What the erased op `maker` gave, where something still reads it: a value that rests on the run's data, which the TOG has not.";
  let description = [{
    togsim-erase-data-ops makes them, and togsim-eliminate-dead-code leaves none: it refuses a TOG that needs one.
    MLIR would fold a ub.poison in its place away, with the reason for the refusal.
  }];
  let arguments = (ins StrAttr:$maker);
  let results = (outs AnyType:$value);
}

def Togsim_TransferOp : PyTorchSim_TransferBase<Togsim_Dialect, "transfer",
    (ins I64ArrayAttr:$dims, I64ArrayAttr:$strides, I64Attr:$lead, I64Attr:$lane_dim),
    (region SizedRegion<1>:$code), [NoTerminator], [{
    The record holds, besides what the transfer it replaces states, the code the target wrote for it in
    the one block of `code` (it uses values defined outside) and what its descriptor walks: `dims` and
    `strides`, the extents and DRAM strides of the dims it walks (a uniform load's lane copies
    included), `lead`, how many of them stand ahead of the tile's axis 0, and `lane_dim`, the one whose elements
    lie one on each lane. The TOG reads these four and never `code`; the codegen moves `code` out in place of the
    record, or erases it with the record.
  }]>;

def Togsim_WaitOp : PyTorchSim_WaitBase<Togsim_Dialect, "wait">;

def Togsim_AccessOp : Togsim_Op<"access", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "The record of a memory access the target lowered, for the TOG's dependency analysis.";
  let description = [{
    `direction` is load (the access reads `buffer`) or store (it writes it). The record has no code of
    its own: the code the target wrote for the access stands beside it.
  }];
  let arguments = (ins AnyMemRef:$buffer, PyTorchSim_DirectionAttr:$direction);
}

class Togsim_RuntimeAttributeOp<string mnemonic, list<Trait> traits = []>
    : Togsim_Op<"runtime_attribute." # mnemonic, traits> {
  let hasVerifier = 1;
}

def Togsim_RuntimeAttributeScalarOp : Togsim_RuntimeAttributeOp<"scalar",
    [MemoryEffects<[MemWrite<PyTorchSim_RuntimeAttribute>]>, AllTypesMatch<["value", "result"]>]> {
  let summary = "A value the program reads from data and its TOG must know, recorded outside every loop.";
  let description = [{
    Records `value` as record `id` (of rank 0), read outside every loop, and yields it.
  }];
  let arguments = (ins AnySignlessIntegerOrIndex:$value, I32Attr:$id, I32Attr:$rank);
  let results = (outs AnySignlessIntegerOrIndex:$result);
}

def Togsim_RuntimeAttributeArrayOp : Togsim_RuntimeAttributeOp<"array",
    [MemoryEffects<[MemWrite<PyTorchSim_RuntimeAttribute>]>]> {
  let summary = "An array of values the program reads from data, recorded before the loop nest that reads them.";
  let description = [{
    Records, as record `id` (of `rank` dims), the elements `source[base + sum(t_d * strides_d)]`
    for every trip `t` below `extents`, each dim of the record bounded by `capacity`.
  }];
  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$source, Index:$base, Variadic<Index>:$extents,
                       I32Attr:$id, I32Attr:$rank, DenseI64ArrayAttr:$strides, DenseI64ArrayAttr:$capacity);
}

def Togsim_RuntimeAttributeElementOp : Togsim_RuntimeAttributeOp<"element",
    [MemoryEffects<[MemRead<PyTorchSim_RuntimeAttribute>]>, AllTypesMatch<["value", "result"]>]> {
  let summary = "An element of an array record, where the loop reads it.";
  let description = [{
    Yields `value`, element `indices` (trips) of record `id`, an array record.
  }];
  let arguments = (ins AnySignlessIntegerOrIndex:$value, Variadic<Index>:$indices, I32Attr:$id, I32Attr:$rank);
  let results = (outs AnySignlessIntegerOrIndex:$result);
}

def Togsim_RuntimeAttributeIndexOp : Togsim_RuntimeAttributeOp<"index",
    [MemoryEffects<[MemWrite<PyTorchSim_RuntimeAttribute>]>, AttrSizedOperandSegments]> {
  let summary = "An index tile the program reads from data, recorded at each trip before the indirect transfer it addresses.";
  let description = [{
    Records the index tile `source` as record `id` (of `rank` dims) at trip `indices` of the
    `extents` leading trips, just before the indirect transfer it addresses, the one whose
    `runtime_attribute` is `id`; each dim of the record is bounded by `capacity`. `bounds` are that
    transfer's, a [low, high] per bounded dim: an entry they mask is recorded as 0.
  }];
  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$source, Variadic<Index>:$indices, Variadic<Index>:$extents,
                       Variadic<Index>:$bounds, I32Attr:$id, I32Attr:$rank, DenseI64ArrayAttr:$capacity);
}

#endif
