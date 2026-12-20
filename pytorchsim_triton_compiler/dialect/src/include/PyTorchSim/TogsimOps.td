#ifndef TOGSIM_OPS
#define TOGSIM_OPS

include "PyTorchSim/PyTorchSimDialect.td"
include "PyTorchSim/PyTorchSimTransferOps.td"

// Two kinds of ops: the records the compiler's target-specific step leaves where it writes a transfer's
// DMA and drops a wait (transfer, wait), and the TOGSim API calls (togsim.hpp) the TOG passes make from them
// (dma, compute, attribute_read, memory_barrier) and lower_to_emitc writes as C++.
def Togsim_Dialect : Dialect {
  let name = "togsim";
  let summary = "The TOG's input and output: the transfer and wait records of the target-specific step, and the TOGSim API calls built from them.";
  let cppNamespace = "::togsim";
}

class Togsim_Op<string mnemonic, list<Trait> traits = []>
    : Op<Togsim_Dialect, mnemonic, traits>;

def Togsim_DmaOp : Togsim_Op<"dma", [PyTorchSim_WaitEffects]> {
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

def Togsim_MemoryBarrierOp : Togsim_Op<"memory_barrier", [PyTorchSim_WaitEffects]> {
  let summary = "The TOG's barrier: one togsim::wait call, waiting every load that signaled `semaphore` since its last wait.";
  let arguments = (ins Index:$semaphore);
}

def Togsim_TransferOp : PyTorchSim_TransferBase<Togsim_Dialect, "transfer">;

def Togsim_WaitOp : PyTorchSim_WaitBase<Togsim_Dialect, "wait">;

#endif
