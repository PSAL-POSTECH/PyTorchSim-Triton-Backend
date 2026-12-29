#ifndef PYTORCHSIM_ORDERBLOCK_H
#define PYTORCHSIM_ORDERBLOCK_H

#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// The ordering policy `generic-critical` (pipeline/target_specific/tpu/generic_sched/critical.py, whose text says what
// it does and why; the marks [N x.y], [P x.y], [A n] and [Q n] are cited as there) on a block's model handed over once
// as numbers: units, rates, resources and vector configurations are numbered by what the caller compares equal.
namespace pytorchsim {

// critical.Unorderable: the block cannot be ordered by this policy; the caller keeps program order and reports why.
struct Unorderable : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// A number of the units' declarations, whole when the declaration's was: said again as it was stated.
struct Amount {
  double value = 0;
  bool whole = true;

  Amount operator+(Amount o) const { return {value + o.value, whole && o.whole}; }
  Amount operator-(Amount o) const { return {value - o.value, whole && o.whole}; }
  std::string str() const;
};

enum class OpClass { None, Op, Valu, Load, Store, Unit };
enum class OpKind { Value, Unit, Access, Unknown };
enum class UnitRole { None, Push, Pop, Sync };
enum class Life { None, First, Last };

struct Hold {
  int rate;
  double capacity, amount; // capacity a cycle
};

struct Room {
  int rate;
  double capacity;
};

struct Change {
  int resource;
  Amount by;
};

struct BlockOp { // critical.FIELDS
  OpKind kind;
  OpClass cls;
  UnitRole role;
  Life life;
  bool boundary, settles, noinst, constant, async, escapes, load, store, mask, vector, result;
  bool onDemand;                          // its unit's ops are no seeds of the critical order
  int unit;                               // -1: no op of a unit with state
  int spanCycles, microOps, latency, asyncLatency, pushDelay, ahead;
  int producer;                           // -1: none
  int registers, registersAsOperand;
  int configuration;                      // of BlockModel::configurations; -1: none
  int accumulates;                        // -1: of no class
  std::vector<int> preds, reads, completes, stands, cells; // preds, reads, completes: ascending
  std::vector<Hold> holds;                // those of an amount above 0
  std::vector<Room> room;
  std::vector<Change> amounts;
};

struct Lifetime {
  int kind; // of BlockModel::kinds
  std::vector<int> ops;
};

struct BlockModel {
  std::vector<BlockOp> ops;
  std::vector<std::array<double, 3>> configurations; // element bits, registers, elements
  std::vector<std::string> units;                    // as messages name them
  struct Resource {
    int unit;
    std::string name;
    Amount held, budget; // at the block's entry; the most
  };
  std::vector<Resource> resources;
  int rates = 0;
  int width, valu, memory, memoryIssue, storeBuffer; // 0: not stated
  int vsetCycles; // from a vsetvli to the next vector instruction; 0: the same cycle
  std::optional<std::array<int, 3>> ports;                       // load, store, both
  int registers, widestGroup;
  int loadToUse;          // of a value read back from memory
  int64_t stackRegisters; // the most registers the block's order may keep in the lane's scratchpad
  struct Pool {
    std::string name;
    int64_t size;
  };
  std::vector<Pool> pools;
  struct Kind {
    int pool;
    int64_t amount; // what one place takes of the pool
  };
  std::vector<Kind> kinds;
  std::vector<Lifetime> lives;
};

struct BlockSettings { // critical.SETTINGS
  int hoistRangeForRegisterProducers, longLiveRangeThreshold, maxMaskLiveRange, maxLoadLiveRange,
      roomForRegisterDependency, denseRatio, anchorDistanceCap, orderEdgeLatency, anchorMinEdgeLatency,
      hoistRangeDivisor;
  bool flowdownSideEffecting, regionIsCustomCall, noInstructionNodes, denseOutgoingStoreLoadFree,
      membersExcludeStoreCritical, longRangeNeedsBoth, findBeforeKeepsOwn, asyncOpsLead, oneTimeLine,
      accumulationWeight, onDemandPopsFlow, unitPopsFlow, microOpsTakeEarlierSlots, memoryIssueAndService,
      loadsIssueAtTheirReader, withinRegisters, oneVectorConfigurationACycle, reserveVsetSlot, configurationsAdjacent,
      stage2;
};

struct SegmentFacts { // stage 1's, and the cycles stage 2 placed it in
  int ops, critical;
  int64_t length;
  bool dense, storesCritical;
  int anchored;
  int firstCycle, lastCycle;
};

struct PlacementCounts {
  int heldToFrontier = 0, issuedAhead = 0, aheadCycles = 0, waitsBeside = 0, fixed = 0, movable = 0, moved = 0,
      movedCycles = 0;
};

struct BlockOrder {
  std::vector<int> order, stage1, cycle; // cycle: an op's virtual one, -1: none
  std::vector<int> forced, fixed;
  std::vector<SegmentFacts> segments;
  PlacementCounts counts;
  int capacityEdges = 0, extraEdges = 0, nodes = 0, virtualCycles = 0;
};

// The order of the block. `extra`: (pred, succ) pairs in program order that the walk of the declarations asked for.
BlockOrder orderBlock(const BlockModel &m, const BlockSettings &st, const std::vector<std::pair<int, int>> &extra);

struct OrderCheck {
  std::vector<std::string> problems;
  std::vector<std::pair<int, Amount>> peak; // the most each resource held, of those that held any
};

// Whether `order` is a valid order of the block: a permutation; every op behind each op it depends on and a pop behind
// its producer; the ops of each cell of a unit in program order among themselves; no resource above its budget at any
// point (the amounts of program order's Steps).
OrderCheck checkOrder(const BlockModel &m, const std::vector<int> &order);

struct LiveRegisters {
  int peak = 0, at = 0, median = 0, p90 = 0;
  int over = 0;                          // ops issued with more than the core's registers live
  std::vector<std::pair<int, int>> held; // the values live at the peak, in the order they were made: (op, registers)
};

// The live registers over `order`, counted as the scheduler's report does: a value holds its register group from its op
// to its last reader, or to the end when it escapes.
LiveRegisters liveRegisters(const BlockModel &m, const std::vector<int> &order);

// Per pool (the most `order` holds of it, the most it may): the places of every kind -- as many as things of the kind
// are held at once -- against the pool's size, or program order's when that is more.
std::vector<std::pair<int64_t, int64_t>> poolsHeld(const BlockModel &m, const std::vector<int> &order);

} // namespace pytorchsim

#endif
