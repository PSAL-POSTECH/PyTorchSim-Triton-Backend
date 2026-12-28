#ifndef PYTORCHSIM_ORDERRUN_H
#define PYTORCHSIM_ORDERRUN_H

#include <cstdint>
#include <set>
#include <utility>
#include <vector>

// The inner loops of OrderAllocated.cpp, on a run of instructions that may move. Registers and memory objects are
// numbers here; what they mean, and which instructions a run holds, is OrderAllocated's.
namespace pytorchsim {

struct RunAccess {
  bool writes;
  int object;    // -1: not known
  int64_t first; // its first byte
  int64_t bytes; // -1: not known
};

// kUnit: an instruction of a coprocessor's unit, of which the core hands over one a cycle.
enum RunSlot { kValu, kLoad, kStore, kOther, kUnit, kVset, kRunSlots };

struct RunInstruction {
  std::vector<int> defs, uses;
  std::vector<RunAccess> memory;
  RunSlot slot;
  int microOps;
  int latency; // cycles from it to a use of what it defines
  int cycles;  // cycles its micro-ops take to issue
  bool pops;   // its result comes from a unit
  bool works;  // vector work of the program's
  int unit = -1;       // the register that stands for the state of its unit
  int hold = 1;        // cycles from it to the next instruction that takes a result of its unit
  bool serial = false; // its micro-ops each read what the one before it made (a reduction)
};

// What the core issues a cycle, in all and of each kind, by the function units it has for them.
struct RunIssue {
  int width, valu, loads, stores, accesses;
  int scalars, vsets; // units of scalar integer work, and of vsetvlis
  int load, loadUse;  // cycles from a load's issue to its commit, and to a use of its value
  int valuStages;     // cycles a vector operation is in its unit, which takes another each
  int vset;           // cycles from a vsetvli to the next vector instruction; 0: the same cycle
};

// What tells which of the ready instructions goes first: how far each is from the end of the run, told three ways.
struct RunUrgency {
  enum Way { kPath, kBackward, kBackwardFromStarts } way = kPath;
  std::vector<int64_t> starts; // the cycle each instruction issued in, in the schedule made last with this
};

// The run in the order an in-order issue takes it soonest: of the instructions ready, the one farthest from the end first.
// Fills `order` with positions; returns the cycles it takes to issue.
int64_t scheduleRun(const std::vector<RunInstruction> &run, int registers, const RunIssue &issue, RunUrgency &urgency,
                    std::vector<int> &order);

// A vector configuration, or what of one an instruction needs. `vtype` as the ISA encodes it.
struct VectorConfig {
  enum Needs { kNothing, kLength, kRatio, kAll } needs = kNothing;
  int length = -1, vtype = -1; // -1: not known

  bool known() const { return length >= 0; }
  // Element width over group size, the same for two types of which a vsetvli keeps the length (times 8).
  static int ratio(int vtype) { return (8 << (vtype >> 3 & 7)) * 8 / ((vtype & 7) < 4 ? 8 << (vtype & 7) : 8 >> (8 - (vtype & 7))); }
  // Whether an instruction that needs this runs right under `now`. One that leaves masked-off elements open takes them kept.
  bool under(const VectorConfig &now) const {
    if (needs == kNothing)
      return true;
    if (!now.known() || now.length != length)
      return false;
    if (needs == kLength)
      return true;
    if (needs == kRatio)
      return ratio(now.vtype) == ratio(vtype);
    return (now.vtype & 0x7f) == (vtype & 0x7f) && ((vtype & 0x80) || !(now.vtype & 0x80));
  }
};

// scheduleRun of a run without its vsetvlis, `needs[k]` what run[k] needs: the configurations are those of `regions` in their
// order, and run[k], which stood in region `of[k]`, may go into an earlier or a later one it runs right under. A region left with
// nothing of its own is passed over. `order` also holds -1 - c where configuration c of `set` is to be set. `sink`: a region whose
// own are all farther than this many cycles from ready hands them to later ones (-1: never); `ownFirst`: a region's own before
// what comes from another.
int64_t scheduleRegions(const std::vector<RunInstruction> &run, const std::vector<VectorConfig> &needs, const std::vector<int> &of,
                        const std::vector<VectorConfig> &regions, int registers, const RunIssue &issue, RunUrgency &urgency,
                        int sink, bool ownFirst, const VectorConfig &then, std::vector<int> &order, std::vector<VectorConfig> &set);

struct RunNames {
  std::vector<std::vector<std::pair<int, int>>> defs, uses; // an instruction's (register, the one it becomes)
};

// Each value of the run in a register of `pool` (in the order a tie is broken in) put in the one of them free for all of
// its range that has been free the longest. `made[r]`: r is a register rematerialize made up, which is in no pool;
// `liveAfter[r]`: r is live behind the run. False when a value finds none; `without`, when given, then has the values made that
// find none, or keep one of the run's from finding one.
bool giveRegistersAgain(const std::vector<RunInstruction> &run, const std::vector<int> &pool,
                        const std::vector<char> &made, const std::vector<char> &liveAfter, RunNames &names,
                        std::set<int> *without = nullptr);

} // namespace pytorchsim

#endif
