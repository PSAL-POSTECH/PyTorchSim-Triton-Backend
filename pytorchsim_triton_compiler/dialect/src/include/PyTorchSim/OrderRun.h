#ifndef PYTORCHSIM_ORDERRUN_H
#define PYTORCHSIM_ORDERRUN_H

#include <cstdint>
#include <utility>
#include <vector>

// The inner loops of pipeline/codegen/riscv/order_allocated.py, on a run of instructions that may move. Registers and
// memory objects are numbers here; what they mean, and which instructions a run holds, is order_allocated's.
namespace pytorchsim {

struct RunAccess {
  bool writes;
  int object;    // -1: not known
  int64_t first; // its first byte
  int64_t bytes; // -1: not known
};

enum RunSlot { kValu, kLoad, kStore, kOther, kRunSlots };

struct RunInstruction {
  std::vector<int> defs, uses;
  std::vector<RunAccess> memory;
  RunSlot slot;
  int microOps;
  int latency; // cycles from it to a use of what it defines
  int cycles;  // cycles its micro-ops take to issue
  bool pops;   // its result comes from a unit
  bool works;  // vector work of the program's
};

struct RunIssue {
  int width, valu, loads, stores, accesses; // micro-ops a cycle: in all, and of each kind
};

// The run in the order an in-order issue takes it soonest: of the instructions ready, the one the longest path leaves
// from first. Fills `order` with positions; returns the cycles it takes to issue.
int64_t scheduleRun(const std::vector<RunInstruction> &run, int registers, const RunIssue &issue,
                    std::vector<int> &order);

struct RunNames {
  std::vector<std::vector<std::pair<int, int>>> defs, uses; // an instruction's (register, the one it becomes)
};

// Each value of the run in a register of `pool` (in the order a tie is broken in) put in the one of them free for all of
// its range that has been free the longest. `made[r]`: r is a register rematerialize made up, which is in no pool;
// `liveAfter[r]`: r is live behind the run. False when a value finds none.
bool giveRegistersAgain(const std::vector<RunInstruction> &run, const std::vector<int> &pool,
                        const std::vector<char> &made, const std::vector<char> &liveAfter, RunNames &names);

} // namespace pytorchsim

#endif
