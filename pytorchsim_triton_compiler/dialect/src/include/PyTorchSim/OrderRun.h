#ifndef PYTORCHSIM_ORDERRUN_H
#define PYTORCHSIM_ORDERRUN_H

#include "PyTorchSim/AllocatedMir.h"

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace pytorchsim {

// How the core issues (scheduler.core_model, issue_model).
struct CoreIssue {
  int width;         // micro-ops a cycle
  int arithmetic;    // of them to the vector ALUs
  int loads, stores; // of them to the scratchpad, which serves no more
  int loadToUse;     // cycles until a load's value is there
  int loadEnds;      // cycles until a load has ended
  int vsetCycles;    // cycles from a vsetvli to the next vector instruction
  int stages;        // of a vector ALU: what it does ends behind them
  int integers;      // integer units, of one stage
  int scalars;         // scalar instructions a cycle, of every kind; 0: no slots of their own
  int scalarMemory;    // of them loads and stores
  int scalarLoadToUse; // cycles until a scalar load's value is there

  int slots(MirKind kind) const { // for micro-ops of `kind` alone
    return kind == MirKind::valu ? arithmetic : kind == MirKind::load ? loads : kind == MirKind::store ? stores : width;
  }
};

// The slot of a cycle a micro-op takes.
struct CoreSlot {
  CoreSlot(MirKind kind, bool scalar = false) : kind(kind), scalar(scalar) {}

  bool ofScalarMemory() const { return scalar && (kind == MirKind::load || kind == MirKind::store); }

  MirKind kind;
  bool scalar; // whether it is one of CoreIssue::scalars
};

// What an instruction takes of a part of a unit, which takes nothing else meanwhile.
struct UnitHold {
  int part;      // of all units' numbered together
  double cycles;
  int ahead;     // cycles the instruction may issue before the part is free
};

// What its unit's declaration says of an instruction (generic_sched/allocated_units.py).
struct UnitFacts {
  uint32_t chains; // a bit for each it is one of: those of one keep their order. 0: its result is its operands' alone
  std::vector<int> behind; // those it stays behind too (MirInstruction::unitInstruction): the pushes of the result it
                           // takes of, or the pops that make room for what it gives
  std::vector<int> takes;  // of those, the pushes whose data it waits for
  int slots; // it takes of the vector ALUs, before its unit gets it
  std::vector<UnitHold> holds;
  int delay;  // cycles from when it holds them until its result is there, or what it gives its unit for others
  bool timed; // whether its result waits for nothing else than what those in `takes` give
};

// An instruction as the clock and the order see it.
struct RunInstruction {
  RunInstruction(const MirInstruction &of, const UnitFacts *unit, const CoreIssue &core);

  CoreSlot slot() const;
  const MirVector *result() const { return !vectors.empty() && vectors[0].defines ? &vectors[0] : nullptr; }

  const MirInstruction *of;
  std::vector<MirVector> vectors; // under the names they have in this order
  const UnitFacts *unit;          // null: none's
  int latency;
};

// A function unit of the core: a pipe of stages that stands still from when a micro-op is through until the core has
// ended it.
struct CorePipe {
  int pushed = -1;                          // the cycle of its last micro-op
  std::vector<std::pair<int, int>> through; // of each not ended: (through it, ended)

  int free(int from); // the first cycle from `from` on, none before the last one asked, that it takes a micro-op
  void take(int cycle, int stages, int &ended);
};

// The core's clock over the instructions of a block, issued in the order they are given: each micro-op in the first
// cycle that has a slot for it and what it reads. It ends them in that order, and a vector ALU stands still until what
// it did has ended: behind an instruction that waits for its unit, no more arithmetic goes than the ALUs have stages.
class RunClock {
public:
  RunClock(const CoreIssue &core, int parts);

  int soonest() const { return cycle + issued / core->width; } // the first cycle with a slot
  // The cycle of its first micro-op, or, if that is later, the one its unit does it in, were it next.
  int start(const RunInstruction &i) const;
  void issue(const RunInstruction &i);
  int end() const { return ended; } // the cycle all those issued have ended in

private:
  enum Pipes { kAlus, kIntegers };
  bool full(CoreSlot slot) const;                        // whether this cycle has no slot for a micro-op more
  void go(CoreSlot slot, int from);                      // on to the first cycle from `from` on with a slot
  void take(CoreSlot slot, int from);                    // a micro-op there
  void take(Pipes of, CoreSlot slot, int from, int stages); // and with one of these units, which it ends in; 0: only its
                                                           // slot
  int freeFrom(Pipes of, int from);                      // the first cycle from `from` on one of them takes a micro-op
  bool configured(const MirConfiguration &asks) const;   // whether it needs no vsetvli
  void configure(const MirInstruction &i);               // what it needs before its first micro-op
  int ready(const RunInstruction &i, int microOp) const; // the first cycle with all this one reads
  int waits(const RunInstruction &i) const; // the first cycle from which it goes without a gap, but for slots taken
  int does(const RunInstruction &i) const;  // the first cycle its unit does it in
  void tell(const RunInstruction &i); // its unit, in this cycle

  const CoreIssue *core;
  int cycle = 0, issued = 0, ended = 0; // this cycle, the micro-ops in it
  std::array<int, 4> taken = {};        // of them of each kind
  int scalar = 0, scalarMemory = 0;     // of them in scalar slots, and in those that access memory
  std::array<std::vector<CorePipe>, 2> pipes;
  std::array<int, 2> free = {};         // the first cycle, none before this one, that one of each takes a micro-op
  MirConfiguration configuration;
  std::array<int, kVectors> vectors = {};   // the cycle each register is ready
  // (a register, or who gave its unit data; the cycle it is ready), of those not ready long since
  std::vector<std::pair<int, int>> scalars, data;
  std::vector<double> parts;  // of the units: the time each is free
};

// Puts `run`, instructions that nothing between them keeps in place, in the order the core is through with them
// soonest, `clock` before the first of them: returns their positions, their new names in `run`, `clock` behind the
// last. `readBehind`: a bit for each vector register read behind them before it is written.
std::vector<int> orderRun(std::vector<RunInstruction> &run, uint32_t readBehind, const CoreIssue &core,
                          RunClock &clock);

} // namespace pytorchsim

#endif
