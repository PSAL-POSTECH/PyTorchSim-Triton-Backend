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
// instructions given are as they were, and either form of a block may stand beside either form of another. `asGiven`: the
// (block, instruction) that keep reading what they do; `readers`: a register made up -> the instruction it is made for.
std::map<int, std::vector<MirInstruction>> rematerialize(MirText &text, const std::vector<MirBlock> &blocks,
                                                         const std::string &function, std::set<int> &made,
                                                         const std::set<std::pair<int, int>> &asGiven,
                                                         std::map<int, std::pair<int, int>> &readers);

// Each value of `run` in a vector register group moved, whole, to a group free from its first instruction to its last,
// where that puts more of the run between it and the values before and after it in its registers: llc gives a register again
// as soon as it is free, and an instruction cannot pass the last reader of what its result overwrites. Never to a register
// another value holds at the same instruction, so what an operation asks of its groups' overlap holds. A value from before
// the run, one read after it, and one named $v0 (a mask is read there) stay. `liveAfter[r]`: r is
// read after the run; `reach`: the distance beyond which more is no better.
void giveGroupsAgain(std::vector<MirInstruction> &run, const std::vector<char> &liveAfter, MirText &text, int reach);

// The units whose instructions name which one of a kind they drive; none of a machine whose instructions do not.
struct UnitCounts {
  int matrix = 0, crossLane = 0;
  int crossLaneRegister = 0; // cycles a register takes to leave a cross-lane unit
};

// What the machine description says of the issue.
struct CoreIssue {
  RunIssue slots;
  UnitCounts units;
  int vset; // cycles from a vsetvli to the next vector instruction
  std::unordered_map<std::string, int> classes; // the cycles of each latency class
};

// The MIR text `mir` with every function's instructions ordered (pipeline/codegen/riscv/order_allocated.py).
std::string orderAllocated(const std::string &mir, int vlen, const CoreIssue &core);

} // namespace pytorchsim

#endif
