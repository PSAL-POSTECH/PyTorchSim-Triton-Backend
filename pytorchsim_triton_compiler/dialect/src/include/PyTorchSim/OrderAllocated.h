#ifndef PYTORCHSIM_ORDERALLOCATED_H
#define PYTORCHSIM_ORDERALLOCATED_H

#include "PyTorchSim/AllocatedMir.h"

#include <map>
#include <set>

namespace pytorchsim {

struct MirBlock {
  int number;
  std::vector<int> liveIns, successors;
  std::vector<MirInstruction> instructions;
};

// The values made again at their readers (Rematerialize.cpp): {block: its instructions with what need not be kept made
// again}, of the blocks of `function` this changes. `made`: the registers it made up, which are none of the core's. The
// instructions given are as they were, and either form of a block may stand beside either form of another.
std::map<int, std::vector<MirInstruction>> rematerialize(MirText &text, const std::vector<MirBlock> &blocks,
                                                         const std::string &function, std::set<int> &made);

// What the machine description says of the issue.
struct CoreIssue {
  RunIssue slots;
  int vset, load; // cycles from a vsetvli to the next vector instruction, from a load to a use of what it reads
  std::unordered_map<std::string, int> classes; // the cycles of each latency class
};

// The MIR text `mir` with every function's instructions ordered (pipeline/codegen/riscv/order_allocated.py).
std::string orderAllocated(const std::string &mir, int vlen, const CoreIssue &core);

} // namespace pytorchsim

#endif
