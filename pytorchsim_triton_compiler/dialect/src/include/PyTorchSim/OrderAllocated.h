#ifndef PYTORCHSIM_ORDERALLOCATED_H
#define PYTORCHSIM_ORDERALLOCATED_H

#include "PyTorchSim/OrderRun.h"

#include <functional>
#include <string>
#include <unordered_map>

namespace pytorchsim {

// The MIR text `mir` (pipeline/codegen/riscv/order_allocated.py) with every function's instructions in the order the
// core is through with them soonest, their addresses made at their readers and its spilled vectors laid out, stored and
// loaded no more than `together` registers at a time. `classes`: the cycles of each latency class; `units`: the facts
// of each unit instruction of a function's blocks.
std::string orderAllocated(const std::string &mir, int vlen, const CoreIssue &core, int together,
                           const std::unordered_map<std::string, int> &classes,
                           const std::function<std::vector<UnitFacts>(const std::vector<UnitBlock> &)> &units);

// The MIR text `mir`, its scalars in registers too, with each scalar llc spilled loaded back as long before its first
// reader as the load takes, where a register is free for it (ScalarReloads.cpp).
std::string advanceReloads(const std::string &mir, int vlen, const CoreIssue &core);

// The slots of the spilled vectors of `f` of more than `registers` registers cut into slots of so many, each stored and
// loaded by itself (SpillSlots.cpp). Returns `before`, the text before the function's body, which lists its stack
// objects, changed.
std::string splitSlots(std::string_view before, MirFunction &f, MirText &text, int registers);

// The slots of the spilled vectors of `f`, in the order its instructions stand in, laid out again so that those not
// held together share their bytes (SpillSlots.cpp): what loads or stores one holds its address
// (MirInstruction::addresses). Returns `before`, the text before the function's body, which lists its stack objects,
// changed.
std::string shareSlots(std::string_view before, MirFunction &f, MirText &text);

} // namespace pytorchsim

#endif
