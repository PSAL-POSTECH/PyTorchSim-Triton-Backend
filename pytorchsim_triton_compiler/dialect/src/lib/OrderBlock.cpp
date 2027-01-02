#include "PyTorchSim/OrderBlock.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace pytorchsim {

std::string Amount::str() const {
  char out[40];
  if (whole) {
    std::snprintf(out, sizeof out, "%.0f", value);
    return out;
  }
  for (int digits = 1; digits <= 17; ++digits) {
    std::snprintf(out, sizeof out, "%.*g", digits, value);
    if (std::strtod(out, nullptr) == value)
      break;
  }
  std::string text = out;
  return text.find_first_of(".en") == std::string::npos ? text + ".0" : text;
}

namespace {

constexpr double kEps = 1e-9;
using Ops = std::vector<int>;

int ceilDiv(int a, int b) { return (a + b - 1) / b; }

const char *className(OpClass cls) {
  switch (cls) {
  case OpClass::Op:
    return "'op'";
  case OpClass::Valu:
    return "'valu'";
  case OpClass::Load:
    return "'load'";
  case OpClass::Store:
    return "'store'";
  case OpClass::Unit:
    return "'unit'";
  case OpClass::Scalar:
    return "'scalar'";
  case OpClass::ScalarMemory:
    return "'scalar_memory'";
  case OpClass::None:
    break;
  }
  return "None";
}

// A set of ops emptied at once.
class Marks {
  std::vector<int> at;
  int now = 0;

public:
  explicit Marks(int n) : at(n, -1) {}
  void clear() { ++now; }
  void add(int x) { at[x] = now; }
  bool has(int x) const { return at[x] == now; }
};

// A set of numbers from 0 on that finds the next one in it, or the next or last one in none of several sets, a word of
// 64 a step.
class Bits {
  std::vector<uint64_t> words;

public:
  uint64_t word(size_t w) const { return w < words.size() ? words[w] : 0; }
  bool has(int x) const { return word(x / 64) >> (x % 64) & 1; }
  void clear() { words.clear(); }
  void set(int x, bool in) {
    if ((size_t)x / 64 >= words.size()) {
      if (!in)
        return;
      words.resize(std::max<size_t>(x / 64 + 1, words.size() * 2), 0);
    }
    uint64_t bit = uint64_t(1) << (x % 64);
    words[x / 64] = in ? words[x / 64] | bit : words[x / 64] & ~bit;
  }
  // The first one >= x, or `end`.
  int next(int x, int end) const {
    for (; x < end; x = (x / 64 + 1) * 64)
      if (uint64_t left = word(x / 64) >> (x % 64))
        return std::min(end, x + __builtin_ctzll(left));
    return end;
  }
};

// Sets a number has to be in none of.
struct NoneOf {
  const Bits *of[8];
  int n = 0;
  void add(const Bits &b) { of[n++] = &b; }
  uint64_t in(size_t w) const {
    uint64_t any = 0;
    for (int k = 0; k < n; ++k)
      any |= of[k]->word(w);
    return any;
  }
  int next(int x) const {
    for (;; x = (x / 64 + 1) * 64)
      if (uint64_t left = ~in(x / 64) >> (x % 64))
        return x + __builtin_ctzll(left);
  }
  // The last one <= x and >= 0, or -1.
  int last(int x) const {
    for (; x >= 0; x = x / 64 * 64 - 1)
      if (uint64_t left = ~in(x / 64) << (63 - x % 64))
        return x - __builtin_clzll(left);
    return -1;
  }
};

// ---- the calendar (the reference's SlotTracker [P 2.4]) ------------------------------------------------------------

// What one op needs, placed at its first cycle b (Calendar::need):
//   micro-ops   k of them, of the op's class, issued front first over cycles b .. b + span - 1 (span = ceil(k / the
//               class's limit a cycle)); each takes one slot of the width, a vector ALU one also one of the VALU slots,
//               a vector load or store one also a scratchpad port of its kind and one of both. It fits when those cycles
//               have k slots of every pool left, the first cycle at least one.
//   holds       of its unit's rates (capacity.py): the amount is taken from cycle b on, `capacity` a cycle, the rest in
//               the last -- ceil(amount / capacity) cycles; an interval is the rate of capacity one of its port, held
//               that many cycles. It fits when each of those cycles has that much left.
//   room        rates that must have capacity left in cycle b (the unit's own port: an op that holds the whole unit
//               keeps every other op of the unit out).
//   waits       the cycles behind b in which the core issues nothing: a unit's instruction with a result register whose
//               result takes more than a cycle (model lat; a pop whose slots leave its unit's output at the unit's rate)
//               -- lat - 1 cycles. The core commits in order and an instruction of a unit commits when its result is
//               there; the instructions in flight behind it are few, so the issue stops with the commit. It fits when no
//               micro-op is placed in those cycles, and no micro-op is placed in them after; another such op of the same
//               cycle b waits with it (two units' pops side by side). The reference's bundles hold no instruction that
//               waits: no counterpart there.
struct Need {
  bool any = false; // none: no instruction
  OpClass cls = OpClass::None;
  int microOps = 0, span = 1, waits = 0;
  bool memory = false;
  const std::vector<Hold> *holds = nullptr;
  const std::vector<Room> *room = nullptr;
};

// What a need placed took: Calendar::remove takes it back.
struct Taken {
  struct Slots {
    int cycle, microOps;
    bool served; // the scratchpad's part, no issue
  };
  struct Part {
    int cycle, key;
    double amount;
  };
  std::vector<Slots> slots;
  std::vector<Part> parts;
  bool any = false;
};

// What the core issues in each cycle: one resource model for stage 2 and for `within`. A need is asked for the first cycle
// from t where it fits (findAfter), the last one up to t (findBefore), and is added to or removed from a cycle.
//
// The scratchpad's ports. The clock of the list placement (scheduler.Sched.take_port) issues a load or store micro-op on a
// slot of the width alone and lets the scratchpad serve it at the first later cycle with a port left; a load's value counts
// from the cycle it is served in. Here a port is counted in the cycle the micro-op is ISSUED: a need fits a cycle only with
// a port left in it. Why: stage 2 places an op once, at one cycle, against edge latencies that are fixed numbers (the
// graph's edge words; the reference calls no latency table in stage 2 [N 4.2]). Were issue not bounded by the ports, the
// cycle a load is served in -- and so the latency of its edge -- would depend on what else was placed around it. Counting
// the port at issue makes `span - 1 + load-to-use` exact for the placement: a micro-op issued in a cycle with a port left
// is served in that cycle. It is the reference's own form too (loads 3 / stores 2 / 4 together a bundle [P 2.2]).
//
// An async op takes a slot of the width and none of its unit's rates: the core issues it and goes on, a later one queues
// behind it in the unit, not in the core (its dependents wait its latency, an edge).
class Calendar {
  enum Pool { kWidth, kMemoryIssue, kValuSlots, kLoads, kStores, kMemory, kScalar, kScalarMemory, kWaits, kPools }; // then the rates
  struct Limit {
    int pool, most;
  };
  struct Limits {
    Limit of[3];
    int n = 0;
  };

  const BlockModel &m;
  int keys, memoryIssue;
  bool earlier, apart;
  int top = -1;            // the latest cycle anything was ever added to (findAfter's end)
  std::vector<double> use; // cycle x key
  std::vector<double> most; // key -> what a cycle has of it; 0: its users say different amounts
  std::vector<Bits> full;   // key -> the cycles that have none of it left (kWaits: those the core waits in)
  Taken scratch;

  double used(int c, int key) const {
    size_t at = (size_t)c * keys + key;
    return c >= 0 && at < use.size() ? use[at] : 0.0;
  }
  void count(int c, int key, double by) {
    if ((size_t)(c + 1) * keys > use.size())
      use.resize(std::max<size_t>((size_t)(c + 1) * keys, use.size() * 2), 0.0);
    double now = use[(size_t)c * keys + key] += by;
    if (key == kWaits)
      full[key].set(c, now);
    else if (most[key])
      full[key].set(c, key < kPools ? most[key] - now + kEps < 1 : now >= most[key] - kEps);
  }

  Limits limits(OpClass cls) const {
    Limits out;
    auto add = [&](int pool, int most) { out.of[out.n++] = {pool, most}; };
    add(kWidth, m.width);
    bool memory = cls == OpClass::Load || cls == OpClass::Store;
    if (memory && apart) {
      add(kMemoryIssue, memoryIssue);
    } else if (cls == OpClass::Valu && m.valu) {
      add(kValuSlots, m.valu);
    } else if (memory && m.ports) {
      add(cls == OpClass::Load ? kLoads : kStores, (*m.ports)[cls == OpClass::Load ? 0 : 1]);
      add(kMemory, (*m.ports)[2]);
    } else if (memory && m.memory) {
      add(kMemory, m.memory);
    } else if (cls == OpClass::Scalar || cls == OpClass::ScalarMemory) {
      add(kScalar, m.scalarSlots);
      if (cls == OpClass::ScalarMemory)
        add(kScalarMemory, m.scalarMemory);
    }
    return out;
  }

  // Micro-op slots cycle c has left.
  int freeSlots(const Limits &of, int c) const {
    if (used(c, kWaits))
      return 0;
    double left = m.width;
    for (int k = 0; k < of.n; ++k)
      left = std::min(left, of.of[k].most - used(c, of.of[k].pool));
    return std::max(0, (int)(left + kEps));
  }

  // The holds taken from cycle b on, added to `parts`; false: a cycle has not that much left.
  bool rates(const Need &r, int b, std::vector<Taken::Part> &parts) const {
    for (const Hold &h : *r.holds) {
      int c = b;
      for (double rest = h.amount; rest > kEps; ++c) {
        double a = std::min(rest, h.capacity);
        if (used(c, kPools + h.rate) + a > h.capacity + kEps)
          return false;
        parts.push_back({c, kPools + h.rate, a});
        rest -= a;
      }
    }
    return true;
  }

  // Need r placed at b: what it takes, or false: no fit. `floor` (with micro_ops_take_earlier_slots; -1: none): the first
  // cycle a micro-op of it may be issued in -- what cycles b .. b + span - 1 do not take is taken in b - 1 down to floor,
  // the last cycle taking one at least. `alone`: without its holds, and without the room on what it holds -- what its
  // issue asks of a cycle when its unit queues it (model "ahead").
  bool takes(const Need &r, int b, int floor, bool alone, Taken &out) const {
    out.slots.clear();
    out.parts.clear();
    out.any = true;
    if (apart && r.memory)
      return takesApart(r, b, out);
    Limits of = limits(r.cls);
    bool before = earlier && floor >= 0;
    int left = r.microOps;
    for (int j = 0; j < r.span; ++j) {
      int c = b + j;
      int f = std::min(left, freeSlots(of, c));
      if (j == 0 && f <= 0 && !(before && r.span > 1))
        return false;
      if (f) {
        out.slots.push_back({c, f, false});
        left -= f;
      }
    }
    if (left) {
      if (!before || out.slots.empty() || out.slots.back().cycle != b + r.span - 1)
        return false;
      for (int c = b - 1; left && c >= floor; --c) {
        int f = std::min(left, freeSlots(of, c));
        if (f) {
          out.slots.push_back({c, f, false});
          left -= f;
        }
      }
      if (left)
        return false;
    }
    for (const Room &room : *r.room) {
      if (alone && std::any_of(r.holds->begin(), r.holds->end(), [&](const Hold &h) { return h.rate == room.rate; }))
        continue;
      if (used(b, kPools + room.rate) >= room.capacity - kEps)
        return false;
    }
    if (!alone && !rates(r, b, out.parts))
      return false;
    for (int c = b + 1; c < b + 1 + r.waits; ++c) {
      if (used(c, kWidth))
        return false;
      out.parts.push_back({c, kWaits, 1});
    }
    return true;
  }

  // takes() of a vector load or store with memory_issue_and_service. Issued from b, mem_issue a cycle of loads and stores
  // together, in ceil(k / mem_issue) cycles. A load's micro-ops are served by the load ports (and the ports of both) in
  // b .. b + span - 1, all of them -- its value counts from the last, the edge the graph has. A store's are served by the
  // store ports (and those of both) at the first cycles from b that have one; the buffer holds what is not yet served, so
  // the last is served no later than ceil(store_buffer / store ports) cycles after the last is issued.
  bool takesApart(const Need &r, int b, Taken &out) const {
    auto [loads, stores, both] = *m.ports;
    int left = r.microOps, issue = ceilDiv(r.microOps, std::min(memoryIssue, m.width));
    for (int j = 0; j < issue; ++j) {
      int c = b + j;
      double some = std::min(m.width - used(c, kWidth), memoryIssue - used(c, kMemoryIssue));
      int f = std::min(left, std::max(0, (int)(some + kEps)));
      if (j == 0 && f <= 0)
        return false;
      if (f) {
        out.slots.push_back({c, f, false});
        left -= f;
      }
    }
    if (left)
      return false;
    left = r.microOps;
    bool load = r.cls == OpClass::Load;
    int own = load ? kLoads : kStores, most = load ? loads : stores;
    int end = load ? b + r.span - 1 : b + issue - 1 + ceilDiv(m.storeBuffer, stores);
    for (int c = b; left && c <= end; ++c) {
      int f = std::min(left, std::max(0, (int)(std::min(most - used(c, own), both - used(c, kMemory)) + kEps)));
      if (f) {
        out.slots.push_back({c, f, true});
        left -= f;
      }
    }
    return !left;
  }

  void apply(const Need &r, const Taken &got, int sign) {
    Limits of = limits(r.cls);
    for (const Taken::Slots &s : got.slots) {
      if (s.served) {
        count(s.cycle, r.cls == OpClass::Load ? kLoads : kStores, sign * s.microOps);
        count(s.cycle, kMemory, sign * s.microOps);
      } else {
        for (int k = 0; k < of.n; ++k)
          count(s.cycle, of.of[k].pool, sign * s.microOps);
      }
      top = std::max(top, s.cycle);
    }
    for (const Taken::Part &p : got.parts) {
      count(p.cycle, p.key, sign * p.amount);
      top = std::max(top, p.cycle);
    }
  }

  // The keys a cycle must have some of for takes() to place r there first (`floor`: takes()'s).
  NoneOf asks(const Need &r, int floor) const {
    NoneOf out;
    bool memory = apart && r.memory;
    if (memory || r.span == 1 || !(earlier && floor >= 0)) {
      Limits of = limits(r.cls);
      for (int k = 0; k < of.n; ++k)
        out.add(full[of.of[k].pool]);
      if (!memory)
        out.add(full[kWaits]);
    }
    if (!memory)
      for (const Room &room : *r.room)
        if (most[kPools + room.rate] && out.n < 8)
          out.add(full[kPools + room.rate]);
    return out;
  }

  [[noreturn]] void fitsNowhere(const Need &r) const {
    throw Unorderable("calendar: a requirement of " + std::to_string(r.microOps) + " micro-op(s) of class " +
                      className(r.cls) + " fits no empty cycle");
  }

public:
  Calendar(const BlockModel &m, const BlockSettings &st)
      : m(m), keys(kPools + m.rates), memoryIssue(st.memoryIssueAndService ? m.memoryIssue : 0),
        earlier(st.microOpsTakeEarlierSlots), apart(memoryIssue && m.storeBuffer && m.ports), most(keys, 0),
        full(keys) {
    for (OpClass cls : {OpClass::Op, OpClass::Valu, OpClass::Load, OpClass::Store, OpClass::Unit}) {
      Limits of = limits(cls);
      for (int k = 0; k < of.n; ++k)
        most[of.of[k].pool] = of.of[k].most;
    }
    std::vector<char> differ(keys, false);
    for (const BlockOp &o : m.ops)
      for (const Room &room : o.room) {
        double &now = most[kPools + room.rate];
        differ[kPools + room.rate] |= now && now != room.capacity;
        now = room.capacity;
      }
    for (int k = 0; k < keys; ++k)
      if (differ[k])
        most[k] = 0;
  }

  void clear() {
    use.clear();
    for (Bits &b : full)
      b.clear();
    top = -1;
  }

  // Cycles the `k` micro-ops of class `cls` take at the least.
  int span(OpClass cls, int k) const {
    if (cls == OpClass::None || k <= 0)
      return 1;
    if (cls == OpClass::Load && apart) // the cycles the load ports serve it in: its value's edge
      return std::max(1, ceilDiv(k, (*m.ports)[0]));
    Limits of = limits(cls);
    int per = INT_MAX;
    for (int j = 0; j < of.n; ++j)
      per = std::min(per, of.of[j].most);
    if (per <= 0)
      throw Unorderable(std::string("calendar: no cycle takes a micro-op of class ") + className(cls) + " (the width " +
                        std::to_string(m.width) + ")");
    return std::max(1, ceilDiv(k, per));
  }

  Need need(int i) const {
    static const std::vector<Hold> noHolds;
    static const std::vector<Room> noRoom;
    const BlockOp &o = m.ops[i];
    Need r;
    if (o.cls == OpClass::None)
      return r;
    r.any = true;
    r.cls = o.cls;
    r.microOps = o.microOps;
    r.span = span(o.cls, o.microOps);
    r.waits = o.cls == OpClass::Unit && o.result && !o.async ? std::max(0, o.latency - 1) : 0;
    r.memory = o.cls == OpClass::Load || o.cls == OpClass::Store;
    r.holds = o.async ? &noHolds : &o.holds;
    r.room = o.async ? &noRoom : &o.room;
    return r;
  }

  bool fits(const Need &r, int b) { return !r.any || takes(r, b, -1, false, scratch); }

  // The first cycle >= t where r fits. The calendar has no end: past everything placed every cycle is the empty one, and a
  // need that does not fit there fits nowhere.
  int findAfter(const Need &r, int t, int floor) {
    if (!r.any)
      return t;
    NoneOf asked = asks(r, floor);
    for (t = asked.next(t); !takes(r, t, floor, false, scratch); t = asked.next(t + 1))
      if (t > top + 1)
        fitsNowhere(r);
    return t;
  }

  // The last cycle in [lo, t] where r fits, or -1.
  int findBefore(const Need &r, int t, int lo, int floor) {
    if (!r.any)
      return t >= lo ? t : -1;
    NoneOf asked = asks(r, floor);
    for (t = asked.last(t); t >= lo; t = asked.last(t - 1))
      if (takes(r, t, floor, false, scratch))
        return t;
    return -1;
  }

  // For a need whose unit queues it up to `ahead` cycles (model "ahead"), (b, e): e, the first cycle >= te from which its
  // holds fit; b, the first cycle of [max(t, e - ahead), e] that takes its micro-ops (t: the first cycle it may be issued
  // in). When no cycle of that range takes them, the next e.
  std::pair<int, int> findAhead(const Need &r, int t, int te, int ahead) {
    for (int e = std::max(t, te);; ++e) {
      scratch.parts.clear();
      if (rates(r, e, scratch.parts))
        for (int b = std::max(t, e - ahead); b <= e; ++b)
          if (takes(r, b, -1, true, scratch))
            return {b, e};
      if (e > top + 1)
        fitsNowhere(r);
    }
  }

  // For a need that waits and whose result's time starts at t: the issue cycle c, lo <= c < t, of an op placed before
  // whose wait still runs in t - 1 -- the core issues nothing from c + 1 to t either way, so r issued in c, behind that op,
  // waits beside it instead of after it: r then has the cycles of that op's wait as its own. -1 (and r as it is) when there
  // is none or r does not fit there. The t - c cycles r waits past that op's wait are not kept free: what was placed behind
  // the first wait before r stays, and slips by them in the core (not modelled; under the first op's wait, so less than it).
  int findWaiting(Need &r, int lo, int t) {
    int c = t - 1;
    while (c >= lo && used(c, kWaits))
      --c;
    if (c < lo || c == t - 1)
      return -1;
    int end = t;
    while (used(end, kWaits))
      ++end;
    Need beside = r;
    beside.waits = end - 1 - c;
    if (!takes(beside, c, -1, false, scratch))
      return -1;
    r = beside;
    return c;
  }

  // r placed at b (it must fit); `got`: what remove() takes back.
  void add(const Need &r, int b, int floor, Taken &got) {
    got.any = false;
    if (!r.any)
      return;
    if (!takes(r, b, floor, false, got))
      throw Unorderable("calendar: a requirement added where it does not fit (cycle " + std::to_string(b) + ")");
    apply(r, got, 1);
  }

  // r issued at b with its holds taken from e on (findAhead's).
  void addAhead(const Need &r, int b, int e, Taken &got) {
    if (!takes(r, b, -1, true, got) || !rates(r, e, got.parts))
      throw Unorderable("calendar: a requirement added where it does not fit (cycle " + std::to_string(b) +
                        ", holds from " + std::to_string(e) + ")");
    // the cycles it waits have to be empty; the calendar does not keep them so
    got.parts.erase(std::remove_if(got.parts.begin(), got.parts.end(),
                                   [](const Taken::Part &p) { return p.key == kWaits; }),
                    got.parts.end());
    apply(r, got, 1);
  }

  void remove(const Need &r, const Taken &got) {
    if (r.any && got.any)
      apply(r, got, -1);
  }
};

// ---- the graph [N 2] ------------------------------------------------------------------------------------------------

struct Edge {
  int op;
  int latency;
  int unported; // the latency without the wait for a rate it holds (the unit's order alone); -1: it holds none the other
                // waits for room on
  bool reads;   // the op reads its result (through ops that are no instruction)
  bool memory;  // it is (also) a memory dependence: the reference's flag bit of an edge [N 2 Edge; edge 5]
};

struct To {
  int op, latency;
  bool reads;
};

// The dependency graph of the block: its nodes, per node the edges into it (`in`: in the order they were found) and out of
// it (`out`: in program order), the ops it reads and its readers, ascending.
//
// Edge latencies (cycles, whole; one edge a pair, the largest of what applies [N 2 UpdateEdge]):
//   an async op -> an op it completes at          its latency (model async_lat, completes)
//   an async op -> an op a later one of its       what the unit takes for each from the first to the later one, then the
//   unit completes at                             later one's delay: the unit serves them in turn, in program order
//   p's result read by i                          span(p) - 1 + lat(p): the cycles its micro-ops take beyond the first,
//                                                 then its result's latency [N 2 edge 2, adapted]
//   a pop's producers -> the pop                  the push's delay (push_delay) [N 2 edge 3]
//   two ops of a unit (its cells)                 the first one's whole cycles on a rate the second waits for
//                                                 (floor(amount / capacity): ops that share a cycle's capacity may issue
//                                                 together)
//   any other (a shared resource, an op of        setting order_edge_latency: 1, the reference's memory, barrier and event
//   unknown effects)                              edges [N 2 edges 1, 5, 6, 7]. (With 0 an op every load depends on is at
//                                                 distance 0 of all of them, and the dense anchoring of stage 1 spreads
//                                                 through it.)
// An op that is no instruction is no node: it hands the edges into it to its dependents, latencies added, and the ops it
// reads to its readers.
//
// An edge is a memory dependence when it is one between two ops that access memory (kind 'access') and no order of one
// unit's ops; one that is also a data edge is that only when the op reads nothing of the other.
struct Graph {
  std::vector<char> node, escapes;
  std::vector<std::vector<Edge>> in;
  std::vector<std::vector<To>> out;
  std::vector<Ops> reads, readers;
  int capacityEdges = 0, extraEdges = 0;

  const Edge *edge(int p, int i) const {
    for (const Edge &e : in[i])
      if (e.op == p)
        return &e;
    return nullptr;
  }
};

// op -> the op whose mask it is under, -1: none.
std::vector<int> masksRead(const Graph &g, const std::vector<BlockOp> &ops) {
  std::vector<int> under(ops.size(), -1);
  for (size_t x = 0; x < ops.size(); ++x)
    if (g.node[x] && !ops[x].mask && !ops[x].settles && ops[x].cls != OpClass::None)
      for (int p : g.reads[x])
        if (ops[p].mask && ops[p].registers)
          under[x] = p;
  return under;
}

// The room of the units as edges; returns how many are new. For each resource (unit, r), with H what the unit holds of it at
// the block's entry, the ops that add to it k = 1.. (amounts a_k) and those that take of it j = 1.. (amounts b_j), each in
// program order: need_k = H + a_1 + .. + a_k - budget; when need_k > 0, the edge (taker j -> adder k), j the first with
// b_1 + .. + b_j >= need_k, latency 0.
//
// The reference's FIFO-room hazard: 'a push that would overflow goes after the pop that frees the entry' [N 2 edge 3: that
// it is made while the graph is built is I; question A3]. It is exact when a unit's adders keep their order and its takers
// theirs (the chains) AND the amounts do not depend on how the two interleave. A unit whose amounts do is
// held to its budget by the caller's walk of the produced order, not by these edges.
int addCapacityEdges(const BlockModel &m, Graph &g) {
  struct Of {
    std::vector<std::pair<int, Amount>> adds, takes;
  };
  std::vector<Of> of(m.resources.size());
  Ops met; // resources in the order something first adds to them
  for (int i = 0; i < (int)m.ops.size(); ++i)
    for (const Change &c : m.ops[i].amounts) {
      if (c.by.value > 0) {
        if (of[c.resource].adds.empty())
          met.push_back(c.resource);
        of[c.resource].adds.push_back({i, c.by});
      } else if (c.by.value < 0) {
        of[c.resource].takes.push_back({i, {-c.by.value, c.by.whole}});
      }
    }
  int added = 0;
  for (int r : met) {
    const BlockModel::Resource &resource = m.resources[r];
    const std::string &unit = m.units[resource.unit];
    const auto &takes = of[r].takes;
    Amount sum = resource.held, freed;
    int j = -1;
    for (auto [i, a] : of[r].adds) {
      sum = sum + a;
      double need = (sum - resource.budget).value;
      if (need <= kEps)
        continue;
      while (freed.value < need - kEps) {
        if (++j >= (int)takes.size())
          throw Unorderable("unit " + unit + " holds " + (sum - freed).str() + " of " + resource.name + " at op " +
                            std::to_string(i) + " and no op of the block frees it (budget " + resource.budget.str() +
                            ")");
        freed = freed + takes[j].second;
      }
      if (takes[j].first > i)
        throw Unorderable("program order overfills unit " + unit + " (" + resource.name + ") at op " +
                          std::to_string(i));
      if (!g.edge(takes[j].first, i)) {
        ++added;
        g.in[i].push_back({takes[j].first, 0, -1, false, false});
      }
    }
  }
  return added;
}

Graph buildGraph(const BlockModel &m, const BlockSettings &st, const std::vector<std::pair<int, int>> &extra) {
  int n = m.ops.size();
  Graph g;
  g.node.resize(n);
  g.escapes.resize(n);
  g.in.resize(n);
  g.out.resize(n);
  g.reads.resize(n);
  g.readers.resize(n);
  Calendar calendar(m, st);
  std::vector<int> toResult(n);
  for (int i = 0; i < n; ++i) {
    const BlockOp &o = m.ops[i];
    g.node[i] = !o.noinst;
    g.escapes[i] = o.escapes;
    toResult[i] = calendar.span(o.cls, o.microOps) - 1 + o.latency;
  }
  std::vector<int> slot(n);
  Marks met(n), read(n), completed(n);
  // of an op that is no node: the nodes behind it, with latencies, and which of them its result carries
  std::vector<std::vector<Edge>> through(n);
  for (int i = 0; i < n; ++i) {
    const BlockOp &o = m.ops[i];
    std::vector<Edge> &in = g.node[i] ? g.in[i] : through[i];
    met.clear();
    read.clear();
    completed.clear();
    for (int p : o.reads)
      read.add(p);
    for (int p : o.completes)
      completed.add(p);
    auto add = [&](int p, int latency) -> Edge & {
      if (!met.has(p)) {
        met.add(p);
        slot[p] = in.size();
        in.push_back({p, latency, -1, false, false});
      }
      Edge &e = in[slot[p]];
      e.latency = std::max(e.latency, latency);
      return e;
    };
    auto behind = [&](int p) {
      if (g.node[i] && p >= i)
        throw Unorderable("a dependency of op " + std::to_string(i) + " on a later op (" + std::to_string(p) + ")");
      if (!g.node[p]) {
        for (const Edge &e : through[p])
          add(e.op, e.latency).reads |= read.has(p) && e.reads;
        return;
      }
      const BlockOp &from = m.ops[p];
      bool sameUnit = from.unit >= 0 && from.unit == o.unit;
      int latency, unported = -1;
      if (from.async && completed.has(p)) {
        latency = from.asyncLatency;
      } else {
        latency = read.has(p) ? toResult[p] : o.takesFrom(p) || sameUnit ? 0 : st.orderEdgeLatency;
        if (o.takesFrom(p))
          latency = std::max(latency, from.pushDelay);
        int alone = latency;
        for (const Hold &h : from.holds)
          if (std::any_of(o.room.begin(), o.room.end(), [&](const Room &r) { return r.rate == h.rate; })) {
            int wait = std::floor(h.amount / h.capacity + kEps);
            latency = std::max(latency, wait);
            if (h.rate != o.queue)
              alone = std::max(alone, wait);
            unported = alone;
          }
      }
      Edge &e = add(p, latency);
      if (!g.node[i]) {
        e.reads |= read.has(p);
        return;
      }
      e.unported = unported;
      if (read.has(p))
        e.reads = true;
      else if (from.kind == OpKind::Access && o.kind == OpKind::Access && !o.takesFrom(p) && !sameUnit)
        e.memory = true;
    };
    for (int p : o.preds)
      behind(p);
    for (int p : o.producers)
      if (g.node[i] && !std::binary_search(o.preds.begin(), o.preds.end(), p))
        behind(p);
    // a unit serves its async ops in turn, in program order: one is done no earlier than when each before it is issued and all
    // from that one on are served
    for (int p : o.completes) {
      const BlockOp &last = m.ops[p];
      if (last.server < 0 || !g.node[p])
        continue;
      double cycles = last.asyncLatency;
      for (int q = p - 1; q >= 0 && !m.ops[q].boundary; --q)
        if (g.node[q] && m.ops[q].server == last.server)
          add(q, std::ceil((cycles += m.ops[q].served) - kEps));
    }
  }
  g.capacityEdges = addCapacityEdges(m, g);
  for (auto [p, i] : extra) {
    if (!(0 <= p && p < i && i < n) || !g.node[p] || !g.node[i])
      throw Unorderable("an extra edge " + std::to_string(p) + " -> " + std::to_string(i) +
                        " that is not in program order");
    if (!g.edge(p, i)) {
      ++g.extraEdges;
      g.in[i].push_back({p, 0, -1, false, false});
    }
  }
  for (int i = 0; i < n; ++i) {
    for (const Edge &e : g.in[i]) {
      g.out[e.op].push_back({i, e.latency, e.reads});
      if (e.reads) {
        g.reads[i].push_back(e.op);
        g.readers[e.op].push_back(i);
      }
    }
    std::sort(g.reads[i].begin(), g.reads[i].end());
    if (!g.node[i] && m.ops[i].escapes)
      for (const Edge &e : through[i])
        if (e.reads)
          g.escapes[e.op] = true;
  }
  return g;
}

struct Segment {
  bool boundary;
  Ops ops;
};

// The block cut into the reference's basic blocks [N 1 Scope], in program order: a boundary op is a segment of its own and
// keeps its place; the nodes between two are a segment the stages order. Ops that are no nodes are in none. (The reference's
// wait for a transfer closes its block [N 1 barrier opcodes]; here it is a node like another, behind its transfer by the
// transfer's latency.)
std::vector<Segment> cutSegments(const BlockModel &m, const Graph &g) {
  std::vector<Segment> out;
  Ops now;
  auto close = [&] {
    if (!now.empty())
      out.push_back({false, std::move(now)});
    now.clear();
  };
  for (int i = 0; i < (int)m.ops.size(); ++i) {
    if (!g.node[i])
      continue;
    if (m.ops[i].boundary) {
      close();
      out.push_back({true, {i}});
    } else {
      now.push_back(i);
    }
  }
  close();
  return out;
}

// The reference's std::map topo -> node of [N 3.8]. Every op here has a program position, so its Drain is: the entries taken
// out, all of them, and emitted in program order (the map's own order, the topological index, only orders ops that have no
// program position). An entry added while they are emitted stays for the next drain.
class Waiting {
  std::vector<char> in;
  Ops put_;

public:
  explicit Waiting(int n) : in(n) {}
  void put(int x) {
    if (!in[x])
      put_.push_back(x);
    in[x] = true;
  }
  void drop(int x) { in[x] = false; }
  bool has(int x) const { return in[x]; }
  template <class Emit> void drain(Emit emit) {
    Ops those;
    for (int x : put_)
      if (in[x]) {
        in[x] = false;
        those.push_back(x);
      }
    put_.clear();
    std::sort(those.begin(), those.end());
    for (int x : those)
      emit(x);
  }
};

// Per kind of the model, the things of it held at each position of `order`: a thing is held from the first of its ops to
// the last.
std::vector<std::vector<int>> heldAt(const BlockModel &m, const Ops &order, const std::vector<int> &pos) {
  std::vector<std::vector<int>> out(m.kinds.size(), std::vector<int>(order.size() + 1, 0));
  for (const Lifetime &life : m.lives) {
    int first = INT_MAX, last = -1;
    for (int x : life.ops)
      first = std::min(first, pos[x]), last = std::max(last, pos[x]);
    ++out[life.kind][first];
    --out[life.kind][last + 1];
  }
  for (auto &d : out) {
    for (size_t k = 1; k < d.size(); ++k)
      d[k] += d[k - 1];
    d.pop_back();
  }
  return out;
}

std::vector<int> positions(const Ops &order, int n) {
  std::vector<int> pos(n, -1);
  for (size_t k = 0; k < order.size(); ++k)
    pos[order[k]] = k;
  return pos;
}

// The registers values hold in each cycle, by the size of their groups. Most values are held to the end, so the cycles are
// kept in blocks of 64: what is held in all of one is added to it at once, and one that has room at its most is passed at once.
class Held {
public:
  using Groups = std::array<int, 4>; // registers of values of 1, 2, 4 and 8 or more
  static constexpr int kForGood = INT_MAX;

  static int kind(int regs) { return regs >= 8 ? 3 : regs >= 4 ? 2 : regs >= 2 ? 1 : 0; }
  static Groups sum(Groups a, const Groups &b) {
    for (int k = 0; k < 4; ++k)
      a[k] += b[k];
    return a;
  }
  // The registers they take where a group of each size stands at a multiple of it.
  static int packed(const Groups &h) {
    int sum = h[0];
    for (int k = 1; k < 4; ++k)
      sum = ((sum + (1 << k) - 1) >> k << k) + h[k];
    return sum;
  }

  Groups in(int c) const { return c / 64 < (int)blocks.size() ? sum(blocks[c / 64].cell[c % 64], blocks[c / 64].all) : open; }

  // `by` more registers in groups of `regs` in the cycles [from, to), or from `from` on for good.
  void add(int from, int to, int regs, int by) {
    int k = kind(regs);
    while ((int)blocks.size() <= (to == kForGood ? from : to) / 64)
      blocks.push_back({{}, open, {}});
    if (to == kForGood) {
      open[k] += by;
      to = blocks.size() * 64;
    }
    for (int c = from; c < to;) {
      Block &b = blocks[c / 64];
      if (c % 64 == 0 && to - c >= 64) {
        b.all[k] += by;
        c += 64;
        continue;
      }
      int &cell = b.cell[c++ % 64][k];
      b.most[k] = std::max(b.most[k], cell += by);
    }
  }

  // The last cycle from `from` on in which `more` beside what is held takes more than `registers`, -1: none.
  int lastOver(int from, const Groups &more, int registers) {
    if (packed(sum(open, more)) > registers)
      return kForGood - 1;
    for (int k = blocks.size(); --k >= from / 64;) {
      Block &b = blocks[k];
      Groups all = sum(b.all, more), most{};
      if (packed(sum(all, b.most)) <= registers)
        continue;
      for (int c = 64; c--;) {
        if (k * 64 + c >= from && packed(sum(all, b.cell[c])) > registers)
          return k * 64 + c;
        for (int j = 0; j < 4; ++j)
          most[j] = std::max(most[j], b.cell[c][j]);
      }
      b.most = most;
    }
    return -1;
  }

private:
  struct Block {
    Groups cell[64], all, most; // a cycle holds its cell and `all`; no cell is above `most`
  };
  std::vector<Block> blocks;
  Groups open{}; // behind the last block
};

// ---- the block placed tree by tree ----------------------------------------------------------------------------------
//
// Stages 1 and 2 place one op at a time and count no registers. Where most values are read once, that begins many
// computations before it ends one. Here what is begun is ended too: a tree is an op and all
// that is computed for it alone, placed whole -- each op as late before its readers as it fits, a load just ahead of what
// reads it -- at the first cycle where every op of it finds its slots, its unit's rates and the registers of its value.
//   order      a tree goes once all it waits for is placed, of those the one with the longest path to the block's end first;
//              what is placed later fills what the earlier ones left free.
//   registers  a value read in its own tree alone is held from its op to its last reader; one that others read, until the
//              last of them is placed. What fits is what groups of each width can be packed into. A tree that asks more
//              than there is by itself is placed as if there were more: the allocator stores some of it.
//   window     an op stands at most as many cycles further ahead of its readers than it must as there are registers: values
//              made one a cycle and held that long fill them.
//   joining    a value is held for less when the trees that read it are placed as one: where they are no more than the core
//              issues vector ALU ops a cycle, so that all may read it at once; so are trees that wait for each other. Only
//              where what they ask of one rate lets them stand side by side, in a window; trees that wait for each other and
//              do not are taken apart into their ops.
//   masks      an op under a mask reads it in the mask register, which holds one. A mask made there and left until its last
//              reader costs nothing; one with another's between is made in another register and copied there ahead of what
//              reads it, one more vector ALU op. So a mask is placed right behind the last of what it is for.
class Trees {
  struct Cycle {
    int width = 0, valu = 0, memory = 0, loads = 0, stores = 0;
    int mask = -1; // the op whose mask the mask register holds
  };
  struct Tree {
    Ops ops; // readers first
    std::vector<int> in, out;
    int length = 0;
  };
  struct Slots {
    int cycle, Cycle::*of;
    int by;
  };
  struct Link { // an op of the tree that waits for this one
    int op, at, latency; // at: its place in Tree::ops
    bool value;          // it reads this one's registers
  };
  struct Span { // a value held in the cycles [from, to)
    int from, to, regs;
    int first; // the first cycle an op of the tree stood in when it was placed
  };
  // The tree tried with its last op at one cycle. Slots, rates and the mask register alone say where its ops go, the registers
  // only whether they may stand there. Slots are only ever taken: where an op found none it finds none later, and the more are
  // taken the later its micro-ops, their ports and its registers come. So while the slots the tree took are free beside what
  // others took since, its ops go where they went.
  struct Trial {
    int when = 0;             // the trees placed by then
    int low = 0, high = 0;    // the cycles looked at
    bool asked = false;       // for rates or the mask register: then none of these may have been taken in the cycles looked at
    bool loose = false;       // an op was refused that may pass once others have taken slots there: then no slot either
    bool fits = false;        // but for the registers
    bool kept = false;        // a mask no op reads in between was kept in the mask register for it
    int first = 0;            // the first cycle an op stands in, or finds no place from on
    std::vector<Cycle> taken; // what it took of the cycles from `low` on
    std::vector<Span> spans;  // its values, as they were placed
    int lacks = -1;           // a cycle that had too few registers for `own`, what it holds there; -1: none had
    Held::Groups own{};
  };

  const BlockModel &m;
  const std::vector<BlockOp> &ops;
  const Graph &g;
  const std::vector<int> &seg;
  int n, registers, valu;                // valu: the vector ALU ops issued a cycle
  std::vector<int> held, microOps, tree; // op -> the registers its value holds, its slots, its tree
  std::vector<char> inside;              // op -> whether its value is read in its own tree alone
  std::vector<int> under;                // op -> the op whose mask it is under, -1: none
  std::vector<char> direct;              // op -> whether its mask is made in the mask register itself
  std::vector<Tree> trees;
  std::vector<std::vector<Link>> links; // op ->
  std::vector<int> ahead, rest; // op -> the cycles it goes before its tree's last; tree -> the longest path from its last op on

  std::vector<Cycle> cycles;
  std::vector<std::vector<double>> rates; // rate -> cycle -> what is taken of it
  Held registersHeld;
  int horizon = 0, empty = 0;             // behind the last op placed; the first cycle nothing is taken of
  bool copyAgain = false;                 // see copied
  bool stuck = false;                     // the tree does not fit where nothing else is
  std::vector<int> living;                // the values trees not placed yet read, and some no tree reads any more
  std::vector<char> stored;               // op -> whether its value has left the registers: each reader still to come loads it

  std::vector<int> start, served, port, unread; // served: the later cycle its unit takes it in (-1: at once); port: the first it may
  std::vector<std::vector<int>> ready, issued;  // op -> the cycle each register of its result is there, each micro-op's

  // what the tree being placed has taken
  std::vector<Slots> slots;
  std::vector<std::tuple<int, int, double>> parts;
  std::vector<int> marks; // the cycles it has the mask register in
  Trial now;

  int placed = 0;                                     // trees
  std::vector<int> changed, turned;                   // cycle -> the trees placed when one last took slots; rates or the mask
  std::vector<std::unordered_map<int, Trial>> trials; // tree -> the cycle of its last op -> how it found no place with it there
  std::vector<std::unordered_map<int, int>> jumps;    // tree -> freeFrom that cycle, which holds for good: no slot is given back
  std::vector<Held::Groups> holding;                  // scratch of lacking
  std::array<Bits, 3> taken;                          // the cycles with none of these slots left (kSlots), or none of the width
  std::vector<int> lows, highs, behind;               // scratch of freeFrom

  std::vector<int> inOrder; // op -> its place in an order of the graph
  Marks seen;

public:
  Trees(const BlockModel &m, const Graph &g, const std::vector<int> &seg)
      : m(m), ops(m.ops), g(g), seg(seg), n(m.ops.size()), registers(m.registers), valu(m.valu ? m.valu : m.width), held(n, 0),
        microOps(n, 0), tree(n, -1), inside(n, false), under(masksRead(g, ops)), direct(n, false), rates(m.rates), start(n, -1), served(n, -1), port(n, 0), unread(n, 0),
        ready(n), issued(n), inOrder(n, 0), seen(n) {
    stored.assign(n, false);
    for (int x = 0; x < n; ++x) {
      const BlockOp &o = ops[x];
      if (!g.node[x])
        continue;
      unread[x] = g.readers[x].size();
      held[x] = unread[x] || g.escapes[x] ? o.registers : 0;
      if (!o.settles && o.cls != OpClass::None)
        microOps[x] = o.cls == OpClass::Unit || o.cls == OpClass::Op ? 1 : std::max(1, o.microOps);
    }
    if (std::any_of(under.begin(), under.end(), [](int p) { return p >= 0; }))
      registersHeld.add(0, Held::kForGood, 1, 1); // the mask register itself
  }

  // The nodes in their new order, `cycle`: op -> the cycle it is planned in. Empty: a tree finds no place.
  Ops place(std::vector<int> &cycle) {
    cut();
    link();
    trials.resize(trees.size());
    jumps.resize(trees.size());
    int segments = 0;
    for (int x = 0; x < n; ++x)
      segments = std::max(segments, seg[x] + 1);
    std::vector<int> wants(trees.size());
    std::vector<std::priority_queue<std::pair<int, int>>> go(segments);
    std::vector<int> left(segments, 0);
    auto opened = [&](int t) { go[seg[trees[t].ops[0]]].push({trees[t].length, t}); };
    for (int t = 0; t < (int)trees.size(); ++t) {
      if (trees[t].ops.empty())
        continue;
      ++left[seg[trees[t].ops[0]]];
      if (!(wants[t] = trees[t].in.size()))
        opened(t);
    }
    Ops order;
    for (int s = 0; s < segments; ++s) {
      int base = horizon;
      for (; left[s]; --left[s]) {
        if (go[s].empty())
          return {};
        int t = go[s].top().second;
        go[s].pop();
        if (!placeOrStore(trees[t], t, base) && !placeInstead(t, go[s], base) && !placeTree(trees[t], t, base))
          return {};
        settle(trees[t], t);
        order.insert(order.end(), trees[t].ops.begin(), trees[t].ops.end());
        for (int u : trees[t].out)
          if (!--wants[u])
            opened(u);
      }
    }
    cycle = start;
    return inText(order);
  }

private:
  // Cycle c, and with it every one before it: behind the last of `cycles` nothing is taken.
  Cycle &at(int c) {
    if (c >= (int)cycles.size())
      grow(c + 1);
    now.low = std::min(now.low, c);
    now.high = std::max(now.high, c);
    return cycles[c];
  }
  void grow(int size) {
    cycles.resize(size);
    changed.resize(size, 0);
    turned.resize(size, 0);
    for (auto &r : rates)
      r.resize(size, 0.0);
  }

  // ---- the trees ----

  using Asks = std::map<int, std::pair<double, double>>; // rate -> cycles of it: of all ops, the most of one

  Asks asksOf(int x) const {
    Asks out;
    if (!ops[x].async)
      for (const Hold &h : ops[x].holds)
        out[h.rate] = {h.amount / h.capacity, h.amount / h.capacity};
    return out;
  }
  bool sideBySide(const Asks &a, const Asks &b) const {
    for (auto &[rate, mine] : a)
      if (auto it = b.find(rate); it != b.end() && mine.first + it->second.first >
                                                       std::max({(double)m.registers, mine.second, it->second.second}))
        return false;
    return true;
  }
  static void unite(Asks &a, const Asks &b) {
    for (auto &[rate, more] : b) {
      auto &mine = a[rate];
      mine = {mine.first + more.first, std::max(mine.second, more.second)};
    }
  }

  void cut() {
    // an op belongs to the tree all its readers are of
    int count = 0;
    for (int x = n - 1; x >= 0; --x) {
      if (!g.node[x])
        continue;
      int t = g.escapes[x] || ops[x].boundary || g.readers[x].empty() ? -1 : tree[g.readers[x][0]];
      for (int u : g.readers[x])
        if (t >= 0 && (tree[u] != t || seg[u] != seg[x] || ops[u].boundary))
          t = -1;
      tree[x] = t >= 0 ? t : count++;
      inside[x] = t >= 0;
    }
    std::vector<int> alone = tree; // each op's before any are joined
    std::vector<Asks> asks;
    auto count1 = [&] {
      asks.assign(count, {});
      for (int x = 0; x < n; ++x)
        if (g.node[x])
          unite(asks[tree[x]], asksOf(x));
    };
    count1();
    std::vector<int> into(count);
    std::iota(into.begin(), into.end(), 0);
    auto top = [&](int t) {
      while (into[t] != t)
        t = into[t] = into[into[t]];
      return t;
    };
    std::vector<char> joined(n, false);
    for (int x = 0; x < n; ++x) {
      if (!g.node[x] || inside[x] || !held[x] || g.escapes[x])
        continue;
      Ops of{top(tree[x])};
      bool may = !ops[x].boundary;
      for (int u : g.readers[x]) {
        may &= seg[u] == seg[x] && !ops[u].boundary;
        if (int t = top(tree[u]); std::find(of.begin(), of.end(), t) == of.end())
          of.push_back(t);
      }
      if (!may || (int)of.size() > valu + 1)
        continue;
      Asks sum = asks[of[0]];
      for (size_t k = 1; may && k < of.size(); ++k)
        if ((may = sideBySide(sum, asks[of[k]])))
          unite(sum, asks[of[k]]);
      if (!may)
        continue;
      for (int t : of)
        into[t] = of[0];
      asks[of[0]] = std::move(sum);
      inside[x] = joined[x] = true;
    }
    for (int x = 0; x < n; ++x)
      if (g.node[x])
        tree[x] = top(tree[x]);
    Ops order;
    std::vector<int> wants(n, 0);
    for (int x = 0; x < n; ++x)
      if (g.node[x] && !(wants[x] = g.in[x].size()))
        order.push_back(x);
    for (size_t k = 0; k < order.size(); ++k) {
      inOrder[order[k]] = k;
      for (const To &e : g.out[order[k]])
        if (!--wants[e.op])
          order.push_back(e.op);
    }
    while (breakRings(count, alone, joined, asks))
      count1();

    trees.assign(count, {});
    for (int x = n - 1; x >= 0; --x) {
      if (!g.node[x])
        continue;
      Tree &t = trees[tree[x]];
      t.ops.push_back(x);
      for (const Edge &e : g.in[x])
        if (tree[e.op] != tree[x])
          t.in.push_back(tree[e.op]);
    }
    std::vector<char> met(n, false);
    for (Tree &t : trees) {
      Ops was;
      was.swap(t.ops);
      for (int x : was) {
        if (met[x])
          continue;
        met[x] = true;
        t.ops.push_back(x);
        int p = under[x];
        if (p >= 0 && !met[p] && inside[p] &&
            std::all_of(g.out[p].begin(), g.out[p].end(), [&](const To &e) { return tree[e.op] != tree[p] || met[e.op]; })) {
          met[p] = true;
          t.ops.push_back(p);
        }
      }
    }
    for (int t = 0; t < count; ++t) {
      auto &in = trees[t].in;
      std::sort(in.begin(), in.end());
      in.erase(std::unique(in.begin(), in.end()), in.end());
      for (int p : in)
        trees[p].out.push_back(t);
    }
    measure();
  }

  // The longest paths to the block's end. A tree is placed whole, each op as late before its last as it fits: what waits for one
  // op of it waits for all that the tree waits for.
  void measure() {
    ahead.assign(n, 0);
    rest.assign(trees.size(), 0);
    Ops go;
    std::vector<int> wants(trees.size());
    for (int t = 0; t < (int)trees.size(); ++t)
      if (!(wants[t] = trees[t].out.size()))
        go.push_back(t);
    for (; !go.empty();) {
      int t = go.back();
      go.pop_back();
      for (int x : trees[t].ops)
        for (const To &e : g.out[x])
          if (tree[e.op] == t)
            ahead[x] = std::max(ahead[x], ahead[e.op] + e.latency);
      for (int x : trees[t].ops)
        for (const To &e : g.out[x])
          if (int u = tree[e.op]; u != t)
            rest[t] = std::max(rest[t], e.latency - ahead[x] + ahead[e.op] + rest[u]);
      for (int x : trees[t].ops)
        trees[t].length = std::max(trees[t].length, ahead[x] + rest[t]);
      for (int p : trees[t].in)
        if (!--wants[p])
          go.push_back(p);
    }
  }

  // Whether what tree t, the ops `of`, makes comes back to it through other trees: then it cannot be placed whole.
  bool comesBack(int t, const Ops &of) {
    int last = 0;
    for (int x : of)
      last = std::max(last, inOrder[x]);
    Ops todo;
    seen.clear();
    auto next = [&](int x) {
      for (const To &e : g.out[x])
        if (tree[e.op] != t && inOrder[e.op] < last && !seen.has(e.op)) {
          seen.add(e.op);
          todo.push_back(e.op);
        }
    };
    for (int x : of)
      next(x);
    while (!todo.empty()) {
      int x = todo.back();
      todo.pop_back();
      if (std::any_of(g.out[x].begin(), g.out[x].end(), [&](const To &e) { return tree[e.op] == t; }))
        return true;
      next(x);
    }
    return false;
  }

  // Trees that wait for each other made one, or taken apart; whether there were any. Taken apart are the joined ones that wait for
  // themselves (comesBack), which make rings of what waits for them; where there are none, the largest.
  bool breakRings(int &count, const std::vector<int> &alone, std::vector<char> &joined, std::vector<Asks> &asks) {
    std::vector<Ops> out(count);
    for (int x = 0; x < n; ++x) {
      if (!g.node[x])
        continue;
      for (const Edge &e : g.in[x])
        if (tree[e.op] != tree[x])
          out[tree[e.op]].push_back(tree[x]);
    }
    for (auto &o : out) {
      std::sort(o.begin(), o.end());
      o.erase(std::unique(o.begin(), o.end()), o.end());
    }
    std::vector<int> into(count);
    std::iota(into.begin(), into.end(), 0);
    std::vector<char> apart(count, false), several(count, false); // several: a tree made of several
    std::vector<Ops> members(count);
    for (int x = 0; x < n; ++x)
      if (g.node[x]) {
        members[tree[x]].push_back(x);
        several[tree[x]] |= joined[x];
      }
    bool any = false, merged = false;
    // Tarjan's strongly connected components
    std::vector<int> number(count, -1), low(count, 0), next(count, 0), path, stack;
    std::vector<char> on(count, false);
    int met = 0;
    auto enter = [&](int t) {
      number[t] = low[t] = met++;
      path.push_back(t);
      stack.push_back(t);
      on[t] = true;
    };
    for (int r = 0; r < count; ++r) {
      if (number[r] >= 0)
        continue;
      enter(r);
      while (!path.empty()) {
        int t = path.back();
        if (next[t] < (int)out[t].size()) {
          int u = out[t][next[t]++];
          if (number[u] < 0)
            enter(u);
          else if (on[u])
            low[t] = std::min(low[t], number[u]);
          continue;
        }
        path.pop_back();
        if (!path.empty())
          low[path.back()] = std::min(low[path.back()], low[t]);
        if (low[t] != number[t])
          continue;
        Ops ring;
        do {
          ring.push_back(stack.back());
          on[stack.back()] = false;
          stack.pop_back();
        } while (ring.back() != t);
        if (ring.size() == 1)
          continue;
        any = true;
        int largest = ring[0];
        for (int u : ring)
          if (members[u].size() > members[largest].size())
            largest = u;
        Asks sum = asks[ring[0]];
        bool may = true;
        for (size_t k = 1; may && k < ring.size(); ++k)
          if ((may = sideBySide(sum, asks[ring[k]])))
            unite(sum, asks[ring[k]]);
        if (may) {
          for (int u : ring)
            into[u] = ring[0];
          merged = true;
        } else {
          bool found = false;
          for (int u : ring)
            if (several[u] && comesBack(u, members[u]))
              apart[u] = found = true;
          if (!found)
            apart[largest] = true;
        }
      }
    }
    if (!any)
      return false;
    for (int x = 0; x < n; ++x)
      if (g.node[x])
        tree[x] = into[tree[x]];
    if (merged) {
      readInside();
      return true;
    }
    // a tree made of several goes back to them; one that was never joined, to its ops
    std::vector<char> first(count, true);
    std::map<int, int> back;
    int before = count;
    for (int x = 0; x < n; ++x) {
      if (!g.node[x] || tree[x] >= before || !apart[tree[x]])
        continue;
      int t = tree[x];
      if (several[t]) {
        joined[x] = false;
        auto [it, fresh] = back.insert({alone[x], count});
        count += fresh;
        tree[x] = it->second;
        continue;
      }
      if (!first[t])
        tree[x] = count++;
      first[t] = false;
    }
    readInside();
    return true;
  }

  // Which values none but their own tree reads, by the trees as they are now.
  void readInside() {
    for (int x = 0; x < n; ++x)
      inside[x] = g.node[x] && !g.escapes[x] && !g.readers[x].empty() &&
                  std::all_of(g.readers[x].begin(), g.readers[x].end(), [&](int u) { return tree[u] == tree[x]; });
  }

  // Per op the ops of its tree that wait for it.
  void link() {
    links.assign(n, {});
    std::vector<int> at(n);
    for (int t = 0; t < (int)trees.size(); ++t)
      for (int k = 0; k < (int)trees[t].ops.size(); ++k) {
        int x = trees[t].ops[k];
        at[x] = k;
        for (const To &e : g.out[x]) {
          if (tree[e.op] != t)
            continue;
          bool value = e.reads && !ops[e.op].takesFrom(x) && held[x];
          const Edge *edge = g.edge(x, e.op);
          int latency = value ? (microOps[x] ? std::max(1, ops[x].latency) : 0)
                              : edge->unported >= 0 && ops[e.op].ahead ? edge->unported : e.latency;
          links[x].push_back({e.op, at[e.op], latency, value});
        }
      }
  }

  // ---- one tree ----

  bool issues(int c) { return at(c).width < m.width; }
  void take(int c, int Cycle::*of, int by) {
    at(c).*of += by;
    slots.push_back({c, of, by});
  }
  void undo(size_t slotsLeft, size_t partsLeft, size_t marksLeft) {
    for (; slots.size() > slotsLeft; slots.pop_back())
      cycles[slots.back().cycle].*slots.back().of -= slots.back().by;
    for (; parts.size() > partsLeft; parts.pop_back()) {
      auto [rate, c, by] = parts.back();
      rates[rate][c] -= by;
    }
    for (; marks.size() > marksLeft; marks.pop_back())
      cycles[marks.back()].mask = -1;
  }

  // The most cycles a micro-op of a load or a store waits for its port: a load's what the widest takes, a store's in the store
  // buffer (0: not stated, no limit).
  int waits(bool load) const {
    return load ? ceilDiv(m.widestGroup, (*m.ports)[0]) - 1 : m.storeBuffer ? m.storeBuffer : INT_MAX;
  }

  // The cycles others leave a slot for x in.
  NoneOf freeOf(int x) const { return {{&taken[sortOf(ops[x])]}, microOps[x] ? 1 : 0}; }

  // The slots an op takes beside those of the width, one a micro-op: the vector ALUs', memory's, or none (the width's again).
  static constexpr int Cycle::*kSlots[3] = {&Cycle::valu, &Cycle::memory, &Cycle::width};
  static int sortOf(const BlockOp &o) {
    return o.cls == OpClass::Load || o.cls == OpClass::Store ? 1 : o.cls == OpClass::Unit || o.cls == OpClass::Op ? 2 : 0;
  }
  int most(int sort) const { return sort == 0 ? valu : sort == 1 && m.memoryIssue ? m.memoryIssue : m.width; } // a cycle
  // Whether cycle c has no port for one more load, or store.
  bool busy(const Cycle &c, bool load) const {
    auto &[loads, stores, both] = *m.ports;
    return c.loads + c.stores >= both || (load ? c.loads >= loads : c.stores >= stores);
  }
  // Whether x cannot be issued at s whatever else is taken: no slot, another's mask in the mask register, or no port in time.
  bool full(int x, int s) {
    const BlockOp &o = ops[x];
    if (!microOps[x])
      return false;
    int sort = sortOf(o);
    const Cycle &c = at(s);
    if (c.width >= m.width || c.*kSlots[sort] >= most(sort) || (under[x] >= 0 && sort != 2 && c.mask >= 0 && c.mask != under[x]))
      return true;
    if (sort != 1 || !m.ports)
      return false;
    bool load = o.cls == OpClass::Load;
    int d = s;
    while (busy(at(d), load))
      if (++d - s > waits(load))
        return true;
    return false;
  }

  // The first cycle from which x's unit takes it when it is issued at s; -1: not while it may wait in the unit's queue.
  int serviced(int x, int s) {
    const BlockOp &o = ops[x];
    if (o.async)
      return s;
    now.asked = true;
    for (int e = std::max(s, port[x]); e <= s + o.ahead; ++e) {
      bool fits = true;
      for (const Room &r : o.room) {
        at(e);
        fits &= rates[r.rate][e] < r.capacity - kEps;
      }
      for (const Hold &h : o.holds) {
        int c = e;
        for (double rest = h.amount; fits && rest > kEps; ++c) {
          double a = std::min(rest, h.capacity);
          at(c);
          fits = rates[h.rate][c] + a <= h.capacity + kEps;
          rest -= a;
        }
      }
      if (fits)
        return e;
    }
    return -1;
  }

  // x issued at s, where it is not `full`: what it takes, and the cycles its micro-ops go and its registers are there in (issued,
  // ready); false: it does not fit, or a register is there later than `need` allows.
  bool fits(int x, int s, const std::vector<int> &need) {
    const BlockOp &o = ops[x];
    int k = microOps[x], r = std::max(1, o.registers);
    bool memory = o.cls == OpClass::Load || o.cls == OpClass::Store, load = o.cls == OpClass::Load;
    bool unit = o.cls == OpClass::Unit || o.cls == OpClass::Op;
    int a = most(sortOf(o));
    int Cycle::*of = kSlots[sortOf(o)];
    std::vector<int> &at1 = issued[x], &there = ready[x];
    at1.clear();
    there.assign(r, s);
    auto late = [&] {
      for (size_t i = 0; i < need.size(); ++i)
        if (there[std::min<int>(i, r - 1)] > need[i])
          return true;
      return false;
    };
    size_t slotsWere = slots.size(), partsWere = parts.size(), marksWere = marks.size();
    auto no = [&] {
      undo(slotsWere, partsWere, marksWere);
      return false;
    };
    if (!k)
      return !late();
    if (unit) {
      there.assign(r, s + o.latency);
      if (late())
        return false;
      int e = o.cls == OpClass::Unit ? serviced(x, s) : s;
      if (e < 0)
        return false;
      take(s, &Cycle::width, 1);
      if (!o.async)
        for (const Hold &h : o.holds) {
          int c = e;
          for (double rest = h.amount; rest > kEps; ++c) {
            double a = std::min(rest, h.capacity);
            rates[h.rate][c] += a;
            parts.push_back({h.rate, c, a});
            rest -= a;
          }
        }
      served[x] = e > s ? e : -1;
      at1.push_back(s);
      return true;
    }
    int c = s, last = s + ceilDiv(k, std::min(a, m.width)); // a cycle more than it needs at the least
    for (int j = 0; j < k; ++j) {
      while (c <= last && (!issues(c) || cycles[c].*of >= a))
        ++c;
      if (c > last || (!j && c > s))
        return no();
      take(c, of, 1);
      take(c, &Cycle::width, 1);
      at1.push_back(c);
      int d = c, i = std::min(r - 1, j * r / k);
      if (memory && m.ports) {
        while (busy(at(d), load))
          if (++d - c > waits(load))
            return now.loose = true, no(); // issued later it waits less
        take(d, load ? &Cycle::loads : &Cycle::stores, 1);
      }
      there[i] = std::max(there[i], d + o.latency);
    }
    if (!memory && o.mask && k > 1) { // a compare's masks are merged once all are there
      int merge = there[0];
      while (merge < there[0] + 2 && (!issues(merge) || cycles[merge].valu >= a))
        ++merge;
      if (!issues(merge) || at(merge).valu >= a)
        return now.loose = true, no(); // with its masks there later there are other cycles
      take(merge, &Cycle::valu, 1);
      take(merge, &Cycle::width, 1);
      at1.push_back(merge);
      there[0] = merge + 1;
    }
    return (!late() && masked(x, s)) || no();
  }

  // The mask register holds p's mask in the cycles (from, to]; false: another's in one of them.
  bool mask(int p, int from, int to) {
    for (int c = from + 1; c <= to; ++c)
      if (at(c).mask >= 0 && cycles[c].mask != p)
        return false;
    for (int c = from + 1; c <= to; ++c)
      if (cycles[c].mask < 0) {
        cycles[c].mask = p;
        marks.push_back(c);
      }
    return true;
  }

  // p's mask, in a register of its own from cycle `there` on, read in the mask register from cycle s on: it stands there still from
  // an earlier reader, or is copied there, as late as a slot is free. Where it stands there still it keeps every other mask out
  // until s: with `copyAgain` it is copied all the same, if it can be. False: there is no cycle for the copy.
  bool copied(int p, int s, int there) {
    int c = s - 1;
    while (c >= there && at(c).mask < 0)
      --c;
    bool stands = c >= there && cycles[c].mask == p;
    if (stands && (c == s - 1 || !copyAgain)) {
      now.kept |= c < s - 1;
      return mask(p, c, s - 1);
    }
    for (int k = s - 1; k >= std::max(c, there); --k)
      if (issues(k) && cycles[k].valu < valu) {
        take(k, &Cycle::valu, 1);
        take(k, &Cycle::width, 1);
        return mask(p, k, s - 1);
      }
    return stands && mask(p, c, s - 1);
  }

  // x, issued from s on, and the mask register: what it reads of it, or its own mask in it.
  bool masked(int x, int s) {
    now.asked |= under[x] >= 0 || ops[x].mask;
    if (int p = under[x]; p >= 0)
      return mask(p, s - 1, issued[x].back()) && (start[p] < 0 || copied(p, s, ready[p][0]));
    if (!ops[x].mask || !held[x] || !inside[x])
      return true;
    Ops of;
    int last = s;
    for (int u : g.readers[x]) {
      if (under[u] == x)
        of.push_back(u);
      last = std::max(last, issued[u].empty() ? start[u] : issued[u].back());
    }
    direct[x] = !of.empty() && mask(x, s, last);
    std::sort(of.begin(), of.end(), [&](int a, int b) { return start[a] > start[b]; });
    if (direct[x] || std::all_of(of.begin(), of.end(), [&](int u) { return copied(x, start[u], ready[x][0]); }))
      return true;
    now.loose |= of.size() > 1; // a copy that goes earlier serves more of them
    return false;
  }

  // The cycle that lacks the most registers for the first `count` of `spans` beside what stands, and in `own` what these hold
  // there; -1: none lacks any. Cycles they hold nothing in are not asked.
  int lacking(const std::vector<Span> &spans, size_t count, int end, Held::Groups &own) {
    int first = end;
    for (size_t k = 0; k < count; ++k)
      first = std::min(first, spans[k].from);
    holding.assign(end + 2 - first, {});
    for (size_t k = 0; k < count; ++k) {
      const Span &v = spans[k];
      int size = Held::kind(v.regs);
      holding[v.from - first][size] += v.regs;
      if (v.to <= end)
        holding[v.to - first][size] -= v.regs;
    }
    int most = registers, lacks = -1;
    for (int c = first; c <= end; ++c) {
      Held::Groups &h = holding[c - first];
      if (h != Held::Groups{})
        if (int p = Held::packed(Held::sum(registersHeld.in(c), h)); p > most) {
          most = p;
          lacks = c;
          own = h;
        }
      holding[c + 1 - first] = Held::sum(holding[c + 1 - first], h);
    }
    if (const Held::Groups &h = holding[end - first]; lacks < 0 && h != Held::Groups{}) { // held at `end`: held for good
      lacks = registersHeld.lastOver(end + 1, h, registers);
      own = h;
    }
    return lacks;
  }

  void giveUp(const Tree &t) {
    undo(0, 0, 0);
    for (int x : t.ops)
      start[x] = served[x] = -1;
  }

  // The first cycle each op of the tree may be issued in, and the first its port may take it (port).
  std::vector<int> earliest(const Tree &t, int id, int base) {
    std::vector<int> from(t.ops.size(), base);
    std::map<int, int> index;
    for (size_t k = 0; k < t.ops.size(); ++k)
      index[t.ops[k]] = k;
    for (size_t k = t.ops.size(); k--;) {
      int x = t.ops[k], &lo = from[k], queue = 0;
      const BlockOp &o = ops[x];
      for (const Edge &e : g.in[x]) {
        int p = e.op;
        bool value = e.reads && !o.takesFrom(p) && held[p];
        if (tree[p] == id) {
          int l = value ? (microOps[p] ? std::max(1, ops[p].latency) : 0) : e.unported >= 0 && o.ahead ? e.unported : e.latency;
          lo = std::max(lo, from[index[p]] + l);
          continue;
        }
        if (value) { // register by register: a late one is needed by a late micro-op
          int s = ready[p].size(), mine = std::max(1, microOps[x]);
          for (int i = 0; i < s; ++i)
            lo = std::max(lo, ready[p][i] - (mine > valu ? i * mine / s / valu : 0));
          continue;
        }
        int c = served[p] >= 0 && (e.unported >= 0 || o.takesFrom(p)) ? served[p] : start[p], l = e.latency;
        if (o.ahead && e.unported >= 0) {
          queue = std::max(queue, c + l);
          c = start[p];
          l = e.unported;
        }
        lo = std::max(lo, c + l);
      }
      if (o.ahead)
        lo = std::max(lo, queue - o.ahead);
      port[x] = queue;
    }
    return from;
  }

  // placeFrom; where a mask kept in the mask register for the tree is what may leave it no place, with that mask copied again.
  bool placeAt(const Tree &t, int lowest, int end, const std::vector<int> &from) {
    if (placeFrom(t, lowest, end, from) || !now.kept)
      return now.fits;
    Trial was = std::move(now);
    giveUp(t);
    copyAgain = true;
    placeFrom(t, lowest, end, from);
    copyAgain = false;
    now.low = std::min(now.low, was.low);
    now.high = std::max(now.high, was.high);
    now.asked |= was.asked;
    now.loose = true; // what the first try took is not in `taken`
    return now.fits;
  }

  // The tree with its last op at `end`, or as late before it as it fits but not before `lowest`; every other as late as it fits.
  // False: some op finds no place. The registers are not asked.
  bool placeFrom(const Tree &t, int lowest, int end, const std::vector<int> &from) {
    slots.clear();
    parts.clear();
    marks.clear();
    now = {};
    now.when = placed;
    now.low = now.high = now.first = end;
    at(end);
    std::vector<int> need;
    for (size_t k = 0; k < t.ops.size(); ++k) {
      int x = t.ops[k], to = links[x].empty() ? end : INT_MAX, r = std::max(1, ops[x].registers);
      need.clear();
      for (const Link &e : links[x]) {
        int u = e.op;
        to = std::min(to, start[u] - e.latency);
        if (!e.value)
          continue;
        if (need.empty()) // micro-op j reads the registers that are its part
          need.assign(r, INT_MAX);
        int parts = std::max<int>(1, (int)issued[u].size() - (ops[u].mask && issued[u].size() > 1)); // a compare's last merges its masks
        for (int j = 0; j < parts; ++j) {
          int a = parts == 1 ? 0 : std::min(r - 1, j * r / parts);
          int b = parts == 1 ? r - 1 : std::min(r - 1, std::max(a, (j + 1) * r / parts - 1));
          for (int i = a; i <= b; ++i)
            need[i] = std::min(need[i], issued[u].empty() ? start[u] : issued[u][j]);
        }
      }
      int s = to, least = std::max(k ? from[k] : lowest, to - m.registers);
      NoneOf left = freeOf(x);
      for (s = left.last(s); s >= least && (full(x, s) || !fits(x, s, need));)
        s = left.last(s - 1);
      if (s < least) {
        now.first = !k && lowest > empty ? lowest // the last op itself, behind a cycle nothing is taken of: no later one takes it
                    : least > to - m.registers ? -1 // with its last op later there are more cycles to stand in
                                               : std::min(now.first, least);
        return false;
      }
      start[x] = s;
      now.first = std::min(now.first, s);
      if (held[x] && inside[x] && !direct[x]) {
        int until = s;
        for (int u : g.readers[x])
          until = std::max(until, start[u]);
        now.spans.push_back({s, until, held[x], now.first});
      }
    }
    for (int x : t.ops)
      if (held[x] && !inside[x])
        now.spans.push_back({start[x], Held::kForGood, held[x], now.first});
    return now.fits = true;
  }

  // Whether the tree stands with its last op at `end`; else `stuck` is whether it came to an op with no place, or a value with no
  // registers, before one stood ahead of `empty`.
  bool stands(const Tree &t, int id, int lowest, int end, const std::vector<int> &from) {
    auto stuckIn = [&](const Trial &trial) {
      size_t count = 0;
      while (count < trial.spans.size() && trial.spans[count].first >= empty)
        ++count;
      Held::Groups own;
      return end >= empty && (trial.first >= empty || (count && lacking(trial.spans, count, end, own) >= 0));
    };
    if (auto it = trials[id].find(end); lowest == end && it != trials[id].end()) {
      Trial &was = it->second;
      if (same(was) && fails(was, end))
        return stuck = stuckIn(was), false;
      trials[id].erase(it);
    }
    placeAt(t, lowest, end, from);
    if (!fails(now, end))
      return true;
    stuck = stuckIn(now);
    if (lowest == end && !slots.empty()) { // its last op has a place: else `stuck` hangs on what `empty` was
      now.taken.resize(now.high + 1 - now.low);
      for (const Slots &s : slots)
        now.taken[s.cycle - now.low].*s.of += s.by;
      trials[id][end] = std::move(now);
    }
    giveUp(t);
    return false;
  }

  // Whether the tree's ops would find the places they did in that trial, or none again.
  bool same(Trial &was) {
    for (int c = was.low; was.when < placed && c <= was.high; ++c)
      if ((was.asked && turned[c] > was.when) ||
          (changed[c] > was.when && (was.loose || !fitsIn(cycles[c], was.taken[c - was.low]))))
        return false;
    was.when = placed;
    return true;
  }
  bool fitsIn(const Cycle &c, const Cycle &more) const {
    int loads = c.loads + more.loads, stores = c.stores + more.stores;
    return c.width + more.width <= m.width && c.valu + more.valu <= valu &&
           c.memory + more.memory <= most(1) &&
           (!m.ports || (loads <= (*m.ports)[0] && stores <= (*m.ports)[1] && loads + stores <= (*m.ports)[2]));
  }
  // Whether an op of it had no place, or its values too few registers now.
  bool fails(Trial &trial, int end) {
    if (!trial.fits || (trial.lacks >= 0 && Held::packed(Held::sum(registersHeld.in(trial.lacks), trial.own)) > registers))
      return true;
    trial.lacks = lacking(trial.spans, trial.spans.size(), end, trial.own);
    return trial.lacks >= 0;
  }

  // A cycle the tree has no place with its last op before: from the first an op of it may be issued in, too few slots are free.
  int roomFrom(const Tree &t, const std::vector<int> &from) {
    std::array<int, 4> asked{}; // slots of the width, of the vector ALUs and of memory, and loads
    int longest = 0;
    for (int x : t.ops) {
      const BlockOp &o = ops[x];
      bool load = o.cls == OpClass::Load, memory = load || o.cls == OpClass::Store;
      int k = microOps[x];
      asked[0] += k;
      asked[1] += memory || o.cls == OpClass::Unit || o.cls == OpClass::Op ? 0 : k;
      asked[2] += memory ? k : 0;
      asked[3] += load && m.ports ? k : 0;
      longest = std::max(longest, k + (load && m.ports ? waits(true) : 0));
    }
    int c = *std::min_element(from.begin(), from.end());
    for (; *std::max_element(asked.begin(), asked.end()) > 0; ++c) {
      const Cycle &taken = at(c);
      asked[0] -= m.width - taken.width;
      asked[1] -= valu - taken.valu;
      asked[2] -= (m.memoryIssue ? m.memoryIssue : m.width) - taken.memory;
      asked[3] -= m.ports ? (*m.ports)[0] - taken.loads : 0;
    }
    return c - longest; // the last op's own slots go on past the cycle it is issued in
  }

  // The first cycle after `end`, at most `empty`, from which on the registers hold, beside what stands, the values the tree leaves
  // to other trees. These are held from their ops on, and no op stands behind the tree's end: with an earlier one it has no place.
  int registersFrom(const Tree &t, int end) {
    Held::Groups more{};
    for (int x : t.ops)
      if (held[x] && !inside[x])
        more[Held::kind(held[x])] += held[x];
    return more == Held::Groups{} ? 0 : std::min(registersHeld.lastOver(end + 1, more, registers) + 1, empty);
  }

  // Whether the tree has no place with x issued at s: x has none there, or the mask it is under cannot come to it. A mask made in
  // the tree stands in the mask register from a vector ALU op on, its own or a copy; none has a slot behind the last other mask.
  bool barred(int x, int s) {
    if (full(x, s))
      return true;
    int p = under[x];
    if (p < 0 || !inside[p] || !microOps[p] || sortOf(ops[p]) != 0)
      return false;
    for (int c = s; --c >= 0 && taken[0].has(c);)
      if (cycles[c].mask >= 0)
        return true;
    return false;
  }

  // The first cycle from `end` on, at most `empty`, that the tree may have its last op in by what others have taken: before that
  // it has no place, and is not `stuck`. For each op [low, high] holds all cycles it may be issued in; where all of them are full
  // it has to go behind them, and the last op as far behind it as the ops between the two take.
  int freeFrom(const Tree &t, const std::vector<int> &from, int end) {
    int size = t.ops.size();
    lows.resize(size);
    highs.resize(size);
    behind.resize(size);
    for (int k = 0; k < size && end < empty; ++k) {
      int x = t.ops[k], low = INT_MAX, high = INT_MAX;
      behind[k] = 0;
      for (const Link &e : links[x]) {
        low = std::min(low, lows[e.at] - e.latency);
        high = std::min(high, highs[e.at] - e.latency);
        behind[k] = std::max(behind[k], behind[e.at] + e.latency);
      }
      if (links[x].empty())
        low = high = end;
      low = k ? std::max(from[k], low - m.registers) : end;
      NoneOf left = freeOf(x);
      int free = left.next(low);
      while (free < empty && barred(x, free))
        free = left.next(free + 1);
      if (free > high) {
        end = std::min(empty, std::max(end + 1, free + behind[k]));
        k = -1;
        continue;
      }
      for (high = left.last(high); barred(x, high);)
        high = left.last(high - 1);
      lows[k] = free;
      highs[k] = high;
    }
    return end;
  }

  // `strict`: not with more registers than there are.
  bool placeTree(const Tree &t, int id, int base, bool strict = false) {
    std::vector<int> from = earliest(t, id, base);
    int had = registers, end = from[0], lowest = end; // lowest: with its last op before it the tree was found not to fit
    int room = -1, holds = -1;                        // the same by its slots, by its registers; -1: not asked yet
    for (;;) {
      int next = end;
      if (lowest == end && !trials[id].count(end)) {
        auto [it, asked] = jumps[id].insert({end, 0});
        if (asked)
          it->second = freeFrom(t, from, end);
        next = it->second;
      }
      if (next == end) {
        if (stands(t, id, lowest, end, from))
          break;
        next = end + 1;
      } else {
        stuck = false;
      }
      if (room < 0)
        room = std::max(0, roomFrom(t, from));
      if (stuck && strict)
        return false;
      if (stuck) { // nothing takes it, or it asks more registers than there are
        if (registers > had + 8 * m.registers)
          return false;
        registers += registers < had + m.registers ? std::max(1, m.widestGroup) : 8 * m.registers;
        end = std::max(std::max(from[0], horizon) + 1, room);
        lowest = std::max(from[0], room);
        holds = -1;
        continue;
      }
      if (holds < 0)
        holds = registersFrom(t, end);
      end = lowest = std::max({next, room, holds});
    }
    registers = had;
    return true;
  }

  // ---- waiting for registers, or storing values to have them ----

  // The registers of the values the tree leaves to others, less those of the values it is the last to read.
  int opens(const Tree &t) const {
    int sum = 0;
    std::map<int, int> reads;
    for (int x : t.ops) {
      if (held[x] && !inside[x])
        sum += held[x];
      for (int p : g.reads[x])
        if (held[p] && !inside[p])
          ++reads[p];
    }
    for (auto [p, k] : reads)
      if (unread[p] == k && !g.escapes[p] && !stored[p])
        sum -= held[p];
    return sum;
  }

  // No register is left for tree t until other values end: of it and what is ready, what ends the most of them goes first. The
  // tree placed is `t` then, and the others are back in `ready`.
  bool placeInstead(int &t, std::priority_queue<std::pair<int, int>> &ready, int base) {
    std::vector<std::tuple<int, int, int>> by{{opens(trees[t]), -trees[t].length, t}};
    for (; !ready.empty(); ready.pop()) {
      int u = ready.top().second;
      by.push_back({opens(trees[u]), -trees[u].length, u});
    }
    std::sort(by.begin(), by.end());
    int chosen = std::get<2>(by[0]);
    bool stands = false;
    for (size_t k = 0; k < by.size() && k < 16 && !stands; ++k)
      if (int u = std::get<2>(by[k]); u != t && (stands = placeTree(trees[u], u, base, true)))
        chosen = u;
    for (auto &q : by)
      if (int u = std::get<2>(q); u != chosen)
        ready.push({trees[u].length, u});
    t = chosen;
    return stands;
  }

  int endOf(const Tree &t) const {
    int end = 0;
    for (int x : t.ops)
      end = std::max(end, start[x]);
    return end;
  }

  // Value p leaves the registers behind its last reader placed, or is held there again.
  void store(int p, bool leaves) {
    int last = start[p];
    for (int u : g.readers[p])
      last = std::max(last, start[u]);
    registersHeld.add(last + 1, Held::kForGood, held[p], leaves ? -held[p] : held[p]);
    stored[p] = leaves;
  }

  // The tree at its first place. Where it has to wait there for registers, values that stand are stored for it if that is the
  // cheaper: the cycles it comes earlier by against those the store and the loads take of their ports. The values whose next
  // reader has the shortest path to the block's end go first, for what they cost. False: nothing is placed.
  bool placeOrStore(const Tree &t, int id, int base) {
    int had = registers;
    registers = 1 << 20;
    bool fits = placeTree(t, id, base, true);
    registers = had;
    if (!fits)
      return false;
    int soonest = endOf(t);
    giveUp(t);
    fits = placeTree(t, id, base, true);
    int best = fits ? endOf(t) : std::max(horizon, soonest) + 1; // no place yet: behind all that stands
    if (fits && best <= soonest)
      return true;
    if (fits)
      giveUp(t);

    double load = m.ports ? 1.0 / (*m.ports)[0] : 1.0, write = m.ports ? 1.0 / (*m.ports)[1] : 1.0;
    std::set<int> reads;
    for (int x : t.ops)
      reads.insert(g.reads[x].begin(), g.reads[x].end());
    std::vector<std::tuple<double, double, int>> may;
    for (int p : living) {
      if (!unread[p] || stored[p] || g.escapes[p] || direct[p] || reads.count(p))
        continue;
      int next = 0;
      for (int u : g.readers[p])
        if (start[u] < 0)
          next = std::max(next, trees[tree[u]].length);
      double each = (ops[p].load ? 0 : write) + unread[p] * load; // of a register; what was loaded is still in memory
      may.push_back({-std::max(0, t.length - next) / each, each * held[p], p});
    }
    std::sort(may.begin(), may.end());
    double least = best, spent = 0;
    size_t take = 0, k = 0;
    for (size_t upTo = 1; k < may.size(); upTo *= 2) {
      for (; k < may.size() && k < upTo; ++k) {
        store(std::get<2>(may[k]), true);
        spent += std::get<1>(may[k]);
      }
      if (soonest + spent >= least)
        break;
      if (!placeTree(t, id, base, true))
        continue;
      int end = endOf(t);
      giveUp(t);
      if (end + spent < least) {
        least = end + spent;
        take = k;
      }
      if (end <= soonest)
        break;
    }
    while (k > take)
      store(std::get<2>(may[--k]), false);
    if (!fits && !take) // as found above
      return false;
    return placeTree(t, id, base, true);
  }

  // The tree stands: its values other trees read are open, those it read last end.
  void settle(const Tree &t, int id) {
    trials[id].clear();
    jumps[id].clear();
    ++placed;
    for (const Slots &s : slots) {
      empty = std::max(empty, s.cycle + 1);
      changed[s.cycle] = placed;
      const Cycle &c = cycles[s.cycle];
      for (int sort = 0; sort < 3; ++sort)
        taken[sort].set(s.cycle, c.width >= m.width || c.*kSlots[sort] >= most(sort));
    }
    for (auto [rate, c, by] : parts) {
      empty = std::max(empty, c + 1);
      turned[c] = placed;
    }
    for (int c : marks)
      turned[c] = placed;
    for (const Span &v : now.spans)
      registersHeld.add(v.from, v.to, v.regs, v.regs);
    for (int x : t.ops) {
      horizon = std::max(horizon, start[x] + 1);
      if (held[x] && !inside[x])
        living.push_back(x);
    }
    if (living.size() > 256)
      living.erase(std::remove_if(living.begin(), living.end(), [&](int p) { return !unread[p]; }), living.end());
    for (int x : t.ops)
      for (int p : g.reads[x]) {
        if (inside[p] || !held[p] || --unread[p] || g.escapes[p] || stored[p])
          continue;
        int last = start[p];
        for (int u : g.readers[p])
          last = std::max(last, start[u]);
        registersHeld.add(last, Held::kForGood, held[p], -held[p]);
      }
  }

  // `order` by cycle; of one cycle what an op of it waits for first, then what frees registers, and what goes on past it last.
  Ops inText(Ops order) {
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return start[a] < start[b]; });
    auto key = [&](int x) {
      int more = held[x];
      for (int p : g.reads[x])
        more -= held[p];
      return std::make_tuple(!issued[x].empty() && issued[x].back() > start[x], more, microOps[x], x);
    };
    Ops out;
    std::map<int, int> wants;
    for (size_t a = 0, b; a < order.size(); a = b) {
      wants.clear();
      for (b = a; b < order.size() && start[order[b]] == start[order[a]]; ++b)
        wants[order[b]] = 0;
      for (auto &[x, k] : wants)
        for (const Edge &e : g.in[x])
          k += wants.count(e.op);
      while (!wants.empty()) {
        int best = -1;
        for (auto &[x, k] : wants)
          if (!k && (best < 0 || key(x) < key(best)))
            best = x;
        out.push_back(best);
        wants.erase(best);
        for (const To &e : g.out[best])
          if (auto it = wants.find(e.op); it != wants.end())
            --it->second;
      }
    }
    return out;
  }
};

// ---- the block ------------------------------------------------------------------------------------------------------

class Ordering {
  const BlockModel &m;
  const std::vector<BlockOp> &ops;
  const BlockSettings &st;
  int n;
  Graph g;
  std::vector<int> seg; // op -> its segment; -1: no node
  std::vector<int> B;   // op -> its virtual cycle; -1: none
  std::vector<int> ln;  // op -> its latency-weighted longest path to the end of its segment
  BlockOrder out;

  // An async op; a push, pop or sync op of a unit that is not `on_demand`; a vector store when stores are critical. The
  // reference [N 3 IsCriticalNode]: pops from / pushes to a result FIFO, writers of architectural state, every DMA op -- and
  // NOT the pushes and result pops of one unit, by an opcode test (model on_demand: the unit's declaration).
  bool critical(int i, bool storesCritical) const {
    const BlockOp &o = ops[i];
    return (storesCritical && o.store) || o.async || (o.role != UnitRole::None && !o.onDemand);
  }

  // The reference's 'produces a register' (a predicate, scalar, vector mask or vector result), of a node.
  bool producesRegister(int i) const { return ops[i].result && !ops[i].store; }

  // The reference's LloInstructionIsSideEffecting: an op that pushes or pops a FIFO or writes machine state [Q 9: every
  // unit's result pop is; a vector load is not] -- a unit's op with state, or an async op.
  bool sideEffecting(int i) const { return ops[i].role != UnitRole::None || ops[i].async; }

  // The registers its result holds while something is still to read it (0: nothing does).
  int groupHeld(int x) const { return !g.readers[x].empty() || g.escapes[x] ? ops[x].registers : 0; }

  // [N 3.2] len(n) = max over successors s in the segment of (lat(n, s) + len(s)); edge latencies only. `nodes` in a
  // topological order; returns the largest.
  int lengthToEnd(const Ops &nodes, int sid) {
    int top = 0;
    for (size_t k = nodes.size(); k--;) {
      int lx = ln[nodes[k]];
      top = std::max(top, lx);
      for (const Edge &e : g.in[nodes[k]])
        if (seg[e.op] == sid)
          ln[e.op] = std::max(ln[e.op], e.latency + lx);
    }
    return top;
  }

  // The lengths of a segment, then [N 3.5] HoistTowardsCriticalOperands: an op that reads a critical op (or a vector load
  // behind a critical vector store) becomes as urgent as it; an async op as early as its operands allow; then the backward
  // pass again. Returns the largest.
  int lengths(const Ops &nodes, int sid, bool storesCritical) {
    for (int x : nodes)
      ln[x] = 0;
    int longest = lengthToEnd(nodes, sid);
    std::vector<int> &len0 = scratch[0], &est = scratch[1], &est2 = scratch[2], &crit = scratch[3];
    for (int x : nodes) {
      const BlockOp &o = ops[x];
      len0[x] = ln[x];
      bool cx = critical(x, storesCritical);
      int now = ln[x], e1 = 0, e2 = 0;
      for (const Edge &e : g.in[x]) {
        int p = e.op;
        if (seg[p] != sid)
          continue;
        e1 = std::max(e1, est[p] + e.latency);
        // [N 3.5; Q 15] the predecessor's latest start under the first lengths when it is of the vector domain, makes a
        // vector or mask result, or is a register producer behind a memory dependence (the reference's fourth case, a memory
        // barrier, is no op of a segment here: it is a boundary)
        bool late = ops[p].vector || ops[p].mask || (e.memory && producesRegister(p));
        e2 = std::max(e2, (late ? longest - len0[p] : est2[p]) + e.latency);
        // IsOperandOf [Q 15]: any operand, or a push and the pop of its result
        if (crit[p] && (e.reads || o.takesFrom(p) || (o.load && ops[p].store))) {
          now = std::max(now, ln[p] - e.latency);
          cx = true;
        }
      }
      e2 = std::max(e1, e2);
      if (o.async)
        now = std::max(now, longest - e2);
      est[x] = e1, est2[x] = e2, crit[x] = cx;
      ln[x] = std::min(longest - e1, now);
    }
    return lengthToEnd(nodes, sid);
  }

  // [N 3.1] stores_critical: no critical op but async ones, and no vector store with a vector load among its successors
  // (AllStoresAreSink). The reference asks it of a custom call only; a kernel given to this compiler is taken as one.
  bool storesAreCritical(const Ops &nodes, int sid) const {
    for (int x : nodes) {
      if (critical(x, false) && !ops[x].async)
        return false;
      if (ops[x].store)
        for (const To &s : g.out[x])
          if (seg[s.op] == sid && ops[s.op].load)
            return false;
    }
    return true;
  }

  std::vector<int64_t> accumulationWeights(const Ops &nodes, int sid) const;
  void anchorToClosest(const Ops &nodes, int sid, const Ops &seeds, const std::vector<int> &indegree,
                       std::vector<int> &anchor) const;
  Ops stage1(const Ops &nodes, int sid, SegmentFacts &facts);
  Ops stage2(const Ops &order, int sid, Calendar &calendar);
  std::vector<int> registersHeld(const Ops &order, std::vector<std::pair<bool, int>> *spilled, std::vector<int> *where = nullptr) const;
  int issueCycles(const Ops &order, size_t *moved = nullptr, bool *covered = nullptr) const;
  int configuration(int i) const;
  Ops configurationsAdjacent(const Ops &order) const;
  template <class Which> Ops atFirstNeed(const Ops &order, Which which, bool last) const;
  Ops madeAtTheirReaders(const Ops &order) const;
  Ops asyncOpsLead(const Ops &order) const;
  Ops loadsLeadReaders(const Ops &order) const;
  Ops withNonInstructions(const Ops &real) const;
  Ops settledTogether(const Ops &order) const;
  Ops treeByTree(std::vector<int> &cycle) const;

  std::vector<int> scratch[4];

public:
  Ordering(const BlockModel &m, const BlockSettings &st, const std::vector<std::pair<int, int>> &extra)
      : m(m), ops(m.ops), st(st), n(m.ops.size()), g(buildGraph(m, st, extra)), seg(n, -1), B(n, -1), ln(n, 0) {
    for (auto &s : scratch)
      s.resize(n);
  }
  BlockOrder run();
};

// [N 3.7a; Q 3] D.f70. An accumulation op: exactly two incoming edges, two different operands, of an associative class (model
// "assoc"). It shares its group with its sole user when it has one outgoing edge, one user, and that user is an accumulation
// op of the same class. Every op of a group gets the count of the ops that joined the group's last op.
std::vector<int64_t> Ordering::accumulationWeights(const Ops &nodes, int sid) const {
  std::vector<int64_t> weight(n, 0);
  if (!st.accumulationWeight)
    return weight;
  auto accumulates = [&](int x) {
    return ops[x].accumulates >= 0 && g.in[x].size() == 2 && g.reads[x].size() == 2;
  };
  std::vector<int> last(n, -1), joined(n, 0);
  for (size_t k = nodes.size(); k--;) {
    int x = nodes[k];
    if (!accumulates(x))
      continue;
    last[x] = x;
    if (g.out[x].size() != 1 || g.readers[x].size() != 1)
      continue;
    int s = g.out[x][0].op;
    if (g.readers[x][0] == s && seg[s] == sid && accumulates(s) && ops[s].accumulates == ops[x].accumulates) {
      last[x] = last[s];
      ++joined[last[x]];
    }
  }
  for (int x : nodes)
    if (last[x] >= 0)
      weight[x] = joined[last[x]];
  return weight;
}

// [N 3.7 b] CalculateClosestCriticalNode: Dijkstra from every critical op at distance 0, over incoming and outgoing edges,
// cost = the larger weight of the edge's two ops + latency x max(out-degree of the edge's source, in-degree of its target)^2,
// the latter 0 for a vector store -> vector load edge taken backwards [Q 4]; an op within the cap takes the anchor of the
// closest.
void Ordering::anchorToClosest(const Ops &nodes, int sid, const Ops &seeds, const std::vector<int> &indegree,
                               std::vector<int> &anchor) const {
  // The degrees of the cost are those of the reference's graph: its vector load or store holds its address (a base register
  // and an offset in the instruction), where here the address is scalar ops of its own that the access reads. A memory
  // access's in-degree counts no scalar op it reads: with them a store is that many squared farther from the op whose result
  // it stores than the reference's store is, and takes the anchor of a later load of what it wrote instead -- its value then
  // waits in registers from its op to that load.
  std::vector<int> outDegree(n, 0), inDegree(n, 0);
  for (int x : nodes) {
    for (const To &s : g.out[x])
      outDegree[x] += seg[s.op] == sid;
    inDegree[x] = indegree[x];
    if (ops[x].load || ops[x].store)
      for (const Edge &e : g.in[x])
        inDegree[x] -= seg[e.op] == sid && e.reads && !ops[e.op].vector;
  }
  std::vector<int64_t> weight = accumulationWeights(nodes, sid), distance(n, 0);
  using Item = std::tuple<int64_t, int64_t, int>; // (distance, how many were queued before, op)
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> queue;
  int64_t queued = 0;
  for (int c : seeds) {
    anchor[c] = c;
    queue.push({0, queued++, c});
  }
  while (!queue.empty()) {
    auto [d, _, x] = queue.top();
    queue.pop();
    if (d != distance[x])
      continue;
    auto reach = [&, d = d, x = x](int y, int from, int to, int latency, bool free) {
      if (seg[y] != sid)
        return;
      int64_t degree = std::max(outDegree[from], inDegree[to]);
      int64_t there = d + std::max(weight[from], weight[to]) +
                      (free ? 0 : std::max(latency, st.anchorMinEdgeLatency) * degree * degree);
      if (there < st.anchorDistanceCap && (anchor[y] < 0 || there < distance[y])) {
        anchor[y] = anchor[x];
        distance[y] = there;
        queue.push({there, queued++, y});
      }
    };
    for (const Edge &e : g.in[x])
      reach(e.op, e.op, x, e.latency, ops[e.op].store && ops[x].load);
    for (const To &s : g.out[x])
      reach(s.op, x, s.op, s.latency, false);
  }
}

// ---- stage 1 [N 3] --------------------------------------------------------------------------------------------------
// The critical order of one segment (`nodes`: its nodes in program order, which is a topological order and the reference's
// `seq`: every node here has a program position). Follows [N 3.1]: lengths to the end, hoisting, the critical ops sorted, the
// dense preparation, then one ScheduleCritical a critical op and the rest in program order.
//
// The sort [N 3.1, 3.6, both O asm]: by (-len, topological index) and then every run of equal -len whose ops all have a
// program position sorted again by that position. Every op here has one, so the order is (-len, program position) and the
// topological index decides nothing: it is not computed. (The reference's index is that of Kahn's algorithm with a stack
// [Q 1], not the program position; it would order only ops that a graph optimization added without a position. The same holds
// for the maps of [N 3.8], whose Drain emits runs of positioned ops by position: Waiting.)
Ops Ordering::stage1(const Ops &nodes, int sid, SegmentFacts &facts) {
  bool sc = storesAreCritical(nodes, sid);
  int longest = lengths(nodes, sid, sc);
  Ops C;
  std::vector<int> waits(n, 0); // the predecessors in the segment not emitted yet
  for (int x : nodes) {
    if (critical(x, sc))
      C.push_back(x);
    for (const Edge &e : g.in[x])
      waits[x] += seg[e.op] == sid;
  }
  Ops inProgram = C;
  std::vector<int> rank(n, -1); // a critical op's index in `inProgram`
  for (size_t k = 0; k < C.size(); ++k)
    rank[C[k]] = k;
  std::sort(C.begin(), C.end(), [&](int a, int b) { return ln[a] != ln[b] ? ln[a] > ln[b] : a < b; }); // [N 3.6] $_1, $_2
  std::vector<int> anchor(n, -1);
  std::vector<Ops> members(C.size()); // of each anchor (by `rank`), in program order
  bool dense = !((int64_t)C.size() * st.denseRatio < (int64_t)nodes.size() && !sc) && !C.empty(); // [N 3.1]
  int anchored = 0;
  if (dense) { // [N 3.7] PREP_DENSE; (c) GroupNodes: not for a custom call
    anchorToClosest(nodes, sid, C, waits, anchor);
    for (int x : nodes) // UNRESOLVED [N 9]: whether 'not critical' is asked with the segment's stores_critical, as here
      if (anchor[x] >= 0 && !critical(x, sc)) {
        members[rank[anchor[x]]].push_back(x);
        ++anchored;
      }
  }
  // [N 3.8] the emit machinery (the maps are sets here: Waiting).
  std::vector<char> done(n, false);
  Ops order;
  order.reserve(nodes.size());
  Waiting ready(n), notReady(n), M(n);
  Bits free; // the ops not yet emitted that have no anchor or one that is, for the window
  for (int x : nodes)
    free.set(x, anchor[x] < 0);
  auto emit = [&](int x, bool eraseReady) {
    if (done[x])
      return;
    if (waits[x]) {
      notReady.put(x);
      return;
    }
    done[x] = true;
    order.push_back(x);
    free.set(x, false);
    if (rank[x] >= 0)
      for (int y : members[rank[x]])
        free.set(y, !done[y]);
    for (const To &s : g.out[x]) {
      if (seg[s.op] != sid)
        continue;
      if (--waits[s.op] == 0 && (ops[s.op].store || notReady.has(s.op))) {
        notReady.drop(s.op);
        ready.put(s.op); // eager stores: flushed at the start of the next critical step
      }
    }
    if (eraseReady)
      ready.drop(x);
  };
  std::vector<int> before(C.size() + 1); // rank + 1 -> the last rank + 1 not yet taken at or before it (0: none)
  for (size_t k = 0; k < before.size(); ++k)
    before[k] = k;
  auto untaken = [&](int k) {
    while (before[k] != k)
      k = before[k] = before[before[k]];
    return k;
  };
  Marks blocked(n), visited(n);
  Ops reached;
  std::vector<std::pair<int, size_t>> stack;
  // The op and its ancestors not yet emitted join M, unless one of them is critical or blocked.
  auto addWithAncestors = [&](int start) {
    visited.clear();
    visited.add(start);
    reached.assign(1, start);
    stack.assign(1, {start, 0});
    while (!stack.empty()) {
      auto &[x, at] = stack.back();
      const std::vector<Edge> &in = g.in[x];
      int p = -1;
      while (at < in.size() && p < 0) {
        int q = in[at++].op;
        if (seg[q] != sid || done[q] || visited.has(q) || M.has(q))
          continue;
        if (blocked.has(q) || rank[q] >= 0) {
          for (auto &y : stack)
            blocked.add(y.first);
          return false;
        }
        p = q;
      }
      if (p < 0) {
        stack.pop_back();
        continue;
      }
      visited.add(p);
      reached.push_back(p);
      stack.push_back({p, 0});
    }
    for (int x : reached)
      M.put(x);
    return true;
  };
  for (int c : C) {
    ready.drain([&](int x) { emit(x, false); }); // 1
    blocked.clear();
    if (!addWithAncestors(c)) // 2 (the reference's RET_CHECK, line 0x5d7)
      throw Unorderable("stage 1: the critical op " + std::to_string(c) +
                        " has a critical ancestor that is not emitted");
    for (int x : members[rank[c]]) // 3
      if (!done[x] && !addWithAncestors(x))
        notReady.put(x);
    int k = untaken(rank[c]); // 4: the window since the critical op before
    before[rank[c] + 1] = k;
    for (int x = free.next(k ? inProgram[k - 1] + 1 : nodes.front(), c); x < c; x = free.next(x + 1, c))
      M.put(x);
    M.drain([&](int x) { emit(x, true); }); // 5
  }
  for (int x : nodes) // the rest, in program order
    if (!done[x])
      order.push_back(x);
  facts = {(int)nodes.size(), (int)C.size(), longest, dense, sc, anchored, 0};
  return order;
}

// ---- stage 2 [N 4] --------------------------------------------------------------------------------------------------
// [N 4.1, 4.2] One segment's stage-1 order placed on the calendar and sorted by (virtual cycle, position). Phases B (as soon as
// possible in the given order, a register producer no farther behind the frontier than the hoist range), C (which register
// producers may move toward their users), D (move them, latest first; a load or a mask that finds no cycle close enough is put
// there all the same and not counted: a forced placement) and E (the sort).
Ops Ordering::stage2(const Ops &order, int sid, Calendar &calendar) {
  int count = order.size();
  std::vector<int> idx = positions(order, n);
  lengths(order, sid, storesAreCritical(order, sid)); // [N 4.1 steps 1, 3]
  std::vector<Need> need(count);
  std::vector<Taken> got(count);
  std::vector<int> floor(count); // the first cycle a micro-op of the op may be issued in: its operands are there
  std::vector<char> reg(count), hasUsers(count);
  for (int k = 0; k < count; ++k) {
    int x = order[k];
    need[k] = calendar.need(x);
    reg[k] = producesRegister(x);
    hasUsers[k] = !g.readers[x].empty() || g.escapes[x];
  }
  int threshold = st.longLiveRangeThreshold;
  int latest = 0, end = 0;
  // An op its unit queues (model "ahead") is issued in B[x] and its holds are taken from F[x] >= B[x] on. What follows its
  // data -- the next op of the port it holds, the pop of its result -- is timed from F[x]; every other edge from its issue. An
  // op that may itself be queued waits for the port's op before it only with its holds (te): its issue follows that op's by the
  // unit's order alone.
  // An op that waits for its result, issued in the cycle of another that waits (Calendar::findWaiting): its result's time
  // starts at F[x] > B[x] for every edge out of it, and it stays where it is (phase C).
  std::vector<int> F(n, -1);
  std::vector<char> beside(n, false);
  auto cycleOf = [&](int p) { return std::max(B[p], 0); };
  for (int k = 0; k < count; ++k) { // ---- phase B
    int x = order[k], t = 0, te = 0, q = ops[x].ahead;
    for (const Edge &e : g.in[x]) {
      // a predecessor of this segment (placed: the order is topological). One of another segment is of another basic block:
      // the reference's graph has no such edge [N 1 Scope].
      int p = e.op, latency = e.latency;
      if (seg[p] != sid)
        continue;
      int at = cycleOf(p);
      if (F[p] >= 0 && (e.unported >= 0 || ops[x].takesFrom(p) || beside[p]))
        at = F[p];
      if (q && e.unported >= 0) {
        te = std::max(te, at + latency);
        latency = e.unported;
        at = cycleOf(p);
      }
      t = std::max(t, at + latency);
    }
    if (reg[k] && hasUsers[k]) {
      int lb = latest - (st.hoistRangeForRegisterProducers + std::max(0, ln[x] - (end - latest)));
      if (lb > t) {
        ++out.counts.heldToFrontier;
        t = lb;
      }
    }
    int b = -1;
    if (q && need[k].any && !need[k].holds->empty()) {
      auto [at, e] = calendar.findAhead(need[k], t, te, q);
      b = at;
      calendar.addAhead(need[k], b, e, got[k]);
      if (e > b) {
        F[x] = e;
        ++out.counts.issuedAhead;
        out.counts.aheadCycles += e - b;
      }
    } else {
      if (need[k].any && need[k].waits) {
        // the first cycle the unit's order alone lets it be issued in: what it takes from a push need not be there yet (it
        // waits for it in the unit, as for its own result)
        int lo = 0;
        for (const Edge &e : g.in[x])
          if (seg[e.op] == sid)
            lo = std::max(lo, cycleOf(e.op) + (ops[x].takesFrom(e.op) ? 0 : e.latency));
        b = calendar.findWaiting(need[k], lo, t);
      }
      if (b >= 0) {
        calendar.add(need[k], b, -1, got[k]);
        F[x] = t;
        beside[x] = true;
        ++out.counts.waitsBeside;
      } else {
        b = calendar.findAfter(need[k], t, t);
        calendar.add(need[k], b, t, got[k]);
      }
    }
    B[x] = b;
    floor[k] = t;
    latest = std::max(latest, b);
    end = std::max(end, b + ln[x]);
  }
  std::vector<char> fixed(count, false), isLong(count, false);
  std::vector<int> alap(count, 0), anchor(count, -1);
  for (int k = count - 1; k >= 0; --k) { // ---- phase C1
    int x = order[k];
    bool pop = ops[x].role == UnitRole::Pop;
    // A pop moves toward its users as any register producer does, within its edges; any other side effect but an on-demand
    // unit's push stays. The reference fixes a result pop where phase B put it [N 4.2 phase C], but an on-demand unit's push and
    // pop are one instruction to it [A 4], a register producer: its flash attention reads what vpow2 gives 9 bundles behind it.
    // Such a push, and a pop whose result nothing reads (a result the kernel drops), is bound by its successors alone -- its
    // pop, the unit's order, the room it frees: fixed where phase B put it, it would hold every pop before it there too.
    bool demanded = ops[x].onDemand && ops[x].role == UnitRole::Push;
    bool drain = demanded || (pop && reg[k] && !hasUsers[k]);
    if (((!reg[k] || !hasUsers[k] || (sideEffecting(x) && !pop)) && !drain) || beside[x]) {
      fixed[k] = true;
      alap[k] = B[x];
      continue;
    }
    // [Q 10] over every successor of the graph that is placed (those of this segment: a later one is not yet)
    int a = latest, most1 = B[x], least1 = latest, most2 = B[x], least2 = latest;
    bool any = false;
    for (const To &s : g.out[x]) {
      if (seg[s.op] != sid)
        continue;
      any = true;
      int late = alap[idx[s.op]], placed = B[s.op];
      a = std::min(a, late - s.latency);
      most1 = std::max(most1, placed), least1 = std::min(least1, placed);
      most2 = std::max(most2, late), least2 = std::min(least2, late);
    }
    alap[k] = a;
    if (any && !pop && !demanded) { // a pop is no long value: the reference's is fixed, and never asked
      bool l1 = threshold < most1 - least1, l2 = threshold < most2 - least2;
      isLong[k] = l1 && l2; // [Q 10]
    }
  }
  int anyFixed = 0;
  for (int k = 0; k < count; ++k) { // ---- phase C2
    if (!fixed[k]) {
      int anc = -1;
      bool conflict = false;
      for (int p : g.reads[order[k]]) {
        if (seg[p] != sid || !producesRegister(p))
          continue;
        int j = idx[p];
        if (isLong[j])
          continue;
        if (alap[j] < alap[k] - threshold) { // a far operand
          if (anc < 0)
            anc = j;
          else if (anc != j || conflict)
            fixed[k] = true;
        } else if (anchor[j] >= 0) { // a near operand: its anchor ([Q 11]: one with no anchor is not read)
          if (anc < 0)
            anc = anchor[j];
          else if (anchor[j] != anc)
            conflict = true;
        }
      }
      if (conflict)
        fixed[k] = true;
      anchor[k] = anc;
    }
    // a pop is an anchor though it moves: the reference's is fixed, so what adds it to a value from afar stays beside it
    if (fixed[k] || ops[order[k]].role == UnitRole::Pop)
      anchor[k] = k;
    anyFixed += fixed[k];
  }
  out.counts.fixed += anyFixed;
  out.counts.movable += count - anyFixed;
  std::vector<int> byCycle(count);
  for (int k = 0; k < count; ++k)
    byCycle[k] = k;
  auto byPlace = [&](int a, int b) {
    int ca = B[order[a]], cb = B[order[b]];
    return ca != cb ? ca < cb : a < b;
  };
  std::sort(byCycle.begin(), byCycle.end(), byPlace);
  for (int at = count - 1; at >= 0; --at) { // ---- phase D
    int k = byCycle[at], x = order[k];
    if (fixed[k])
      continue;
    int soonest = INT_MAX;
    for (int u : g.readers[x])
      if (B[u] >= 0)
        soonest = std::min(soonest, B[u]);
    if (soonest == INT_MAX && !hasUsers[k]) // a push, or a pop of a result nothing reads
      for (const To &s : g.out[x])
        if (B[s.op] >= 0)
          soonest = std::min(soonest, B[s.op]);
    if (soonest == INT_MAX || soonest <= B[x])
      continue;
    int t = soonest;
    for (const To &s : g.out[x]) {
      if (B[s.op] < 0)
        continue;
      // the room is a register dependency's only: an edge to an op that does not read x (the order of a unit's pops) carries
      // no register, and with the room on it every pop of a unit would be held two cycles ahead of the next one, all the way
      // back from the last
      int room = st.roomForRegisterDependency, slack = ln[x] - s.latency - (seg[s.op] == sid ? ln[s.op] : 0);
      t = std::min(t, B[s.op] - (s.latency + (s.reads && slack < room ? room : 0)));
    }
    if (t <= B[x])
      continue;
    // The reference searches [0, t] and then gives up a cycle that is no later than the op's own; searching down to the op's
    // own cycle + 1 (a load or a mask: no lower than its range allows) finds the same.
    bool close = ops[x].mask || ops[x].load;
    int near = ops[x].mask ? st.maxMaskLiveRange : st.maxLoadLiveRange;
    int lo = close ? std::max(B[x] + 1, t - near) : B[x] + 1;
    int b = calendar.findBefore(need[k], t, lo, floor[k]);
    bool ok = b >= 0;
    if (!ok && close)
      b = t - near; // forced: put there, not counted in the calendar
    if (b > B[x]) {
      calendar.remove(need[k], got[k]); // only now [A 5, Q 12]: the search counts its own requirement where it stands
      if (ok) {
        calendar.add(need[k], b, floor[k], got[k]);
      } else {
        got[k].any = false;
        out.forced.push_back(x);
      }
      ++out.counts.moved;
      out.counts.movedCycles += b - B[x];
      B[x] = b;
    }
  }
  for (int k = 0; k < count; ++k)
    if (fixed[k])
      out.fixed.push_back(order[k]);
  std::sort(byCycle.begin(), byCycle.end(), byPlace); // ---- phase E
  Ops placed(count);
  for (int k = 0; k < count; ++k)
    placed[k] = order[byCycle[k]];
  return placed;
}

// The vector configuration op i's instruction is issued under, or -1: it asks none here -- no instruction, a scalar, an op that
// names no vector, a load or store (a whole register group's states its own element width and length; one of fewer elements does
// ask a vector length, which this does not read: it is then ordered as if it asked none). A unit's op that names no result is of
// its vector operand's configuration (its instruction is encoded under one like any vector instruction: llc sets it); an op
// between two element widths at one element count (a widening, a narrowing) is of the narrower one's, as the instruction set has
// it.
int Ordering::configuration(int i) const {
  if (ops[i].cls == OpClass::None || ops[i].load || ops[i].store)
    return -1;
  int vt = ops[i].configuration;
  for (int p : ops[i].reads) {
    int v = ops[p].configuration;
    if (v < 0)
      continue;
    const auto &of = m.configurations;
    if (vt < 0 || (of[v][2] == of[vt][2] && of[v][0] < of[vt][0]))
      vt = v;
  }
  return vt;
}

// `order` (one segment's, sorted by virtual cycle) with the ops of each virtual cycle ordered so that those of one vector
// configuration stand together: first those of the configuration in force (that of the last op before), last those of the
// configuration the next cycle begins with. The calendar gave them one cycle and no order; the core issues in order, needs a
// vsetvli between two ops of different configurations, and a vsetvli ends the cycle's issue group. Within a cycle an op stays
// behind every op of the cycle it has an edge from; ops of one configuration, and ops that ask none, keep their order.
Ops Ordering::configurationsAdjacent(const Ops &order) const {
  int count = order.size();
  std::vector<int> of(count), starts, lead;
  for (int k = 0; k < count; ++k) {
    of[k] = configuration(order[k]);
    if (!k || B[order[k]] != B[order[k - 1]]) {
      starts.push_back(k);
      lead.push_back(-1);
    }
    if (lead.back() < 0)
      lead.back() = of[k];
  }
  int groups = starts.size();
  starts.push_back(count);
  for (int i = groups - 2; i >= 0; --i) // a cycle that asks none: the next one's
    if (lead[i] < 0)
      lead[i] = lead[i + 1];
  Ops result;
  result.reserve(count);
  std::vector<int> asked(m.configurations.size(), 0);
  std::vector<char> left(n, false);
  int now = -1;
  for (int i = 0; i < groups; ++i) {
    int kinds = 0; // the configurations the ops of the cycle not yet taken ask
    for (int k = starts[i]; k < starts[i + 1]; ++k)
      if (of[k] >= 0)
        kinds += !asked[of[k]]++;
    if (starts[i + 1] - starts[i] > 1 && kinds + (now >= 0 && !asked[now]) > 1) {
      std::vector<int> those;
      for (int k = starts[i]; k < starts[i + 1]; ++k) {
        those.push_back(k);
        left[order[k]] = true;
      }
      int next = i + 1 < groups ? lead[i + 1] : -1;
      while (!those.empty()) {
        int last = next >= 0 && asked[next] && kinds > 1 && next != now ? next : -1;
        int best = -1, bestRank = 3;
        for (int j = 0; j < (int)those.size() && bestRank; ++j) {
          int k = those[j], c = of[k], rank = c < 0 || c == now ? 0 : c == last ? 2 : 1;
          if (rank < bestRank && std::none_of(g.in[order[k]].begin(), g.in[order[k]].end(),
                                              [&](const Edge &e) { return left[e.op]; }))
            best = j, bestRank = rank;
        }
        int k = those[best];
        those.erase(those.begin() + best);
        left[order[k]] = false;
        result.push_back(order[k]);
        if (of[k] >= 0) {
          now = of[k];
          kinds -= !--asked[now];
        }
      }
    } else {
      for (int k = starts[i]; k < starts[i + 1]; ++k) {
        result.push_back(order[k]);
        if (of[k] >= 0) {
          now = of[k];
          --asked[now];
        }
      }
    }
  }
  return result;
}

// `order` with each op of `which` that something depends on moved to right before the first op that does: a load
// (loads_issue_at_their_reader), a wait -- the core stands at it until its transfers have landed, so it stands where their data,
// or their buffers, are needed. It only moves later, and no later than that op, so it stays behind everything it depends on;
// those moved before the same op keep their order. `last`: one nothing of the block depends on goes behind every op.
template <class Which> Ops Ordering::atFirstNeed(const Ops &order, Which which, bool last) const {
  int count = order.size();
  std::vector<int> pos = positions(order, n), lands(n, -1); // op that moves -> position of the op it lands before
  for (int k = count - 1; k >= 0; --k) {                    // its dependents have landed when it is read
    int i = order[k];
    if (last && lands[i] < 0 && which(ops[i]))
      lands[i] = count;
    int at = lands[i] >= 0 ? lands[i] : pos[i];
    for (int p : ops[i].preds)
      if (which(ops[p]))
        lands[p] = std::min(lands[p] >= 0 ? lands[p] : count, at);
  }
  std::vector<Ops> before(count + 1);
  for (int x : order)
    if (lands[x] >= 0)
      before[lands[x]].push_back(x);
  Ops result;
  result.reserve(count);
  for (int k = 0; k <= count; ++k) {
    result.insert(result.end(), before[k].begin(), before[k].end());
    if (k < count && lands[order[k]] < 0)
      result.push_back(order[k]);
  }
  return result;
}

// `order` with each value the core would store before it is read (registersHeld) made right before its first reader instead, when
// it takes no more registers than the operands it is the last to read: they stand, or are read back, in its place. The order stays
// where that moves no fewer values out of the registers and back.
Ops Ordering::madeAtTheirReaders(const Ops &order) const {
  std::vector<std::pair<bool, int>> spilled, spilledThen;
  registersHeld(order, &spilled);
  std::vector<int> pos = positions(order, n), last(n, -1);
  for (int i = 0; i < n; ++i)
    for (int p : ops[i].reads)
      last[p] = std::max(last[p], pos[i]);
  std::vector<char> moves(n, false);
  for (auto [back, x] : spilled) {
    const BlockOp &o = ops[x];
    if (back || o.kind != OpKind::Value || o.role != UnitRole::None || o.load || o.async || o.boundary || o.settles)
      continue;
    int freed = 0;
    for (size_t k = 0; k < o.reads.size(); ++k)
      if (int p = o.reads[k]; !ops[p].escapes && last[p] == pos[x] && (!k || o.reads[k - 1] != p))
        freed += ops[p].registers;
    moves[x] = o.registers <= freed;
  }
  Ops result = atFirstNeed(order, [&](const BlockOp &o) { return moves[&o - ops.data()]; }, false);
  registersHeld(result, &spilledThen);
  return spilledThen.size() < spilled.size() ? result : order;
}

// Per position of `order`, the registers the core holds while that op is issued (its operands and its result together), when a
// core of m.registers registers keeps what fits and, whenever a result does not fit, gives up the value that is read again the
// latest (it is stored, and read back at its next reader) -- what a register allocator does with a value live over more than the
// registers hold. A value holds its register group from its op (or its read-back) to its last reader, or to the end when it
// escapes. `spilled`: each value given up while it is still to be read, and each read back (true), is added to it; a value is
// stored once.
std::vector<int> Ordering::registersHeld(const Ops &order, std::vector<std::pair<bool, int>> *spilled,
                                         std::vector<int> *where) const {
  std::vector<int> pos = positions(order, n), next(n, 0), slot(n, -1), held;
  std::vector<std::vector<int>> users(n);
  for (int i = 0; i < n; ++i)
    for (int p : ops[i].reads)
      if (ops[p].registers)
        users[p].push_back(pos[i]);
  for (auto &u : users)
    std::sort(u.begin(), u.end());
  auto nextUse = [&](int v, int k) { // INT_MAX: past the block; -1: none
    const std::vector<int> &u = users[v];
    while (next[v] < (int)u.size() && u[next[v]] <= k)
      ++next[v];
    return next[v] < (int)u.size() ? u[next[v]] : ops[v].escapes ? INT_MAX : -1;
  };
  int total = 0;
  Ops here, pinned; // the values in registers (`slot`: where each stands in it); those of the op being issued
  auto hold = [&](int v) {
    slot[v] = here.size();
    here.push_back(v);
    total += ops[v].registers;
  };
  auto drop = [&](int v) {
    slot[here.back()] = slot[v];
    here[slot[v]] = here.back();
    here.pop_back();
    slot[v] = -1;
    total -= ops[v].registers;
  };
  Marks isPinned(n);
  std::vector<char> stored(n, false);
  held.reserve(order.size());
  for (int k = 0; k < (int)order.size(); ++k) {
    int i = order[k];
    pinned.clear();
    isPinned.clear();
    for (int p : ops[i].reads) {
      if (!ops[p].registers)
        continue;
      pinned.push_back(p);
      isPinned.add(p);
      if (slot[p] < 0) { // read back
        if (spilled)
          spilled->push_back({true, p});
        if (where)
          where->push_back(k);
        hold(p);
      }
    }
    if (ops[i].registers && (!users[i].empty() || ops[i].escapes)) {
      hold(i);
      pinned.push_back(i);
      isPinned.add(i);
    }
    while (total > m.registers) {
      std::pair<int, int> far{-2, -1};
      for (int v : here)
        if (!isPinned.has(v))
          far = std::max(far, {nextUse(v, k), v});
      if (far.second < 0)
        break;
      auto [end, v] = far;
      drop(v);
      if (spilled && end >= 0 && !stored[v]) {
        stored[v] = true;
        spilled->push_back({false, v});
        if (where)
          where->push_back(k);
      }
    }
    held.push_back(total);
    for (int p : pinned)
      if (slot[p] >= 0 && nextUse(p, k) == -1)
        drop(p);
  }
  return held;
}

// `order` with each async op moved up to just behind the last op before it that it must follow: the async op or boundary before
// it -- async ops keep their order -- or the last op it depends on that is a wait or work of the core (an instruction with a vector
// operand or result, a memory access, a unit's op). Of those it depends on, the scalar ops, those that are no instruction, the
// waits for transfers that all began before the block and the work that is there only for loads to begin (the addresses they
// read, put where they read them) do not count: where they stand behind that point they move with it, in their order (switch
// `async_ops_lead`). An op moves only over ops it has no edge from.
// One that begins something held of a finite pool (model lives: a load's buffer) holds it over every op it passes:
// it passes only as many as leave each pool within what it allows.
Ops Ordering::asyncOpsLead(const Ops &order) const {
  if (std::none_of(ops.begin(), ops.end(), [](const BlockOp &o) { return o.async; }))
    return order;
  // per kind the things held at each op, and the most held at once; per pool what is left (negative: over already)
  std::vector<int> pos = positions(order, n);
  std::vector<std::vector<int>> at(m.kinds.size(), std::vector<int>(n, 0));
  std::vector<int64_t> most(m.kinds.size(), 0), left;
  auto here = heldAt(m, order, pos);
  for (size_t kind = 0; kind < here.size(); ++kind)
    for (size_t k = 0; k < order.size(); ++k) {
      at[kind][order[k]] = here[kind][k];
      most[kind] = std::max<int64_t>(most[kind], here[kind][k]);
    }
  for (auto [held, may] : poolsHeld(m, order))
    left.push_back(may - held);
  std::vector<std::vector<std::pair<int, int>>> begins(n); // op -> (kind, the things of it the op begins)
  for (const Lifetime &life : m.lives) {
    int x = *std::min_element(life.ops.begin(), life.ops.end(), [&](int a, int b) { return pos[a] < pos[b]; });
    auto of = std::find_if(begins[x].begin(), begins[x].end(), [&](auto &b) { return b.first == life.kind; });
    if (of == begins[x].end())
      begins[x].push_back({life.kind, 1});
    else
      ++of->second;
  }
  Ops result;
  std::vector<int64_t> ask(m.pools.size());
  std::vector<char> asks(m.pools.size());
  // The first position from `from` op x may stand at, ahead of result[position:], within the pools; counted as placed there.
  auto lead = [&](int x, int from) {
    if (!begins[x].empty()) {
      int k = result.size();
      for (; k > from; --k) {
        int y = result[k - 1];
        std::fill(ask.begin(), ask.end(), 0);
        std::fill(asks.begin(), asks.end(), false);
        for (auto [kind, c] : begins[x])
          if (int64_t more = at[kind][y] + c - most[kind]; more > 0) {
            ask[m.kinds[kind].pool] += more * m.kinds[kind].amount;
            asks[m.kinds[kind].pool] = true;
          }
        bool over = false;
        for (size_t p = 0; p < ask.size(); ++p)
          over |= asks[p] && ask[p] > left[p];
        if (over)
          break;
        for (size_t p = 0; p < ask.size(); ++p)
          left[p] -= ask[p];
        for (auto [kind, c] : begins[x]) {
          at[kind][y] += c;
          most[kind] = std::max<int64_t>(most[kind], at[kind][y]);
        }
      }
      from = k;
    }
    if (from < (int)result.size())
      for (auto &d : at)
        d[x] = d[result[from]];
    return from;
  };
  // the work that is there only for async loads to begin: but for waits, nothing else depends on it
  std::vector<char> address(n, false);
  for (int x = n - 1; x >= 0; --x) {
    const BlockOp &o = ops[x];
    bool some = false, others = !g.node[x] || o.async || o.settles || o.boundary || o.escapes;
    for (const To &e : g.out[x])
      if (!ops[e.op].settles)
        (ops[e.op].asyncLoad || address[e.op] ? some : others) = true;
    address[x] = some && !others;
  }
  // whether it moves with what needs it: such work, no instruction, a wait for what began before the block, or a scalar value op
  // (it holds no register group)
  auto carried = [&](int x) {
    const BlockOp &o = ops[x];
    return address[x] || o.noinst || (o.settles && o.completes.empty()) ||
           (o.kind == OpKind::Value && !o.registers && o.role == UnitRole::None && !o.async);
  };
  std::vector<int> stands(n, -1); // op -> its position in `result`
  Marks seen(n), needed(n);
  Ops todo;
  int floor = 0; // the position behind the last async op or boundary of `result`
  for (int x : order) {
    if (!ops[x].async || ops[x].boundary) {
      stands[x] = result.size();
      result.push_back(x);
      if (ops[x].boundary)
        floor = result.size();
      continue;
    }
    seen.clear();
    needed.clear();
    auto addBefore = [&](int y) {
      auto add = [&](int p) {
        if (!seen.has(p)) {
          seen.add(p);
          todo.push_back(p);
        }
      };
      for (int p : ops[y].preds)
        add(p);
      for (const Edge &e : g.in[y])
        add(e.op);
    };
    int from = floor;
    addBefore(x);
    while (!todo.empty()) {
      int y = todo.back();
      todo.pop_back();
      if (stands[y] < floor)
        continue;
      if (carried(y)) {
        needed.add(y);
        addBefore(y);
      } else {
        from = std::max(from, stands[y] + 1);
      }
    }
    from = lead(x, from);
    Ops moved, others;
    for (size_t k = from; k < result.size(); ++k)
      (needed.has(result[k]) ? moved : others).push_back(result[k]);
    moved.push_back(x);
    floor = from + moved.size();
    moved.insert(moved.end(), others.begin(), others.end());
    result.resize(from);
    for (int y : moved) {
      stands[y] = result.size();
      result.push_back(y);
    }
  }
  return result;
}

// `order` (its loads right before their first readers: atFirstNeed) with each such load moved ahead of the ops before it, one op at
// a time, until the ops it passed take as long to issue as the load takes from its first micro-op to its value (its micro-ops on the
// load ports, then its latency): issued in order, the reader then finds the value there instead of holding the core for it. A load
// passes no op it depends on and no op that is a boundary of the order, and none while whose issue the core's registers
// (registersHeld, with the loads already led over it) have no room for the load's group: there it would be stored and read back,
// which load-at-the-reader exists to avoid. An op's time to issue is the least its class allows: its micro-ops over the slots of its
// class a cycle. Loads led before the same op keep their order; a load passes other loads freely (they are counted where they stood).
Ops Ordering::loadsLeadReaders(const Ops &order) const {
  int count = order.size();
  double width = m.width, valu = m.valu ? m.valu : width;
  double loads = m.ports ? (*m.ports)[0] : m.memory ? m.memory : width;
  double stores = m.ports ? (*m.ports)[1] : m.memory ? m.memory : width;
  auto cost = [&](int y) {
    OpClass cls = ops[y].cls;
    return cls == OpClass::None ? 0.0
                                : ops[y].microOps / (cls == OpClass::Valu    ? valu
                                                     : cls == OpClass::Load  ? loads
                                                     : cls == OpClass::Store ? stores
                                                     : cls == OpClass::Scalar ? m.scalarSlots
                                                     : cls == OpClass::ScalarMemory ? m.scalarMemory
                                                                                    : width);
  };
  std::vector<int> held = registersHeld(order, nullptr), more(count, 0); // registers of the loads led over a position
  std::vector<Ops> before(count);
  std::vector<char> moved(n, false);
  for (int k = 0; k < count; ++k) {
    int x = order[k];
    if (!ops[x].load || !ops[x].registers)
      continue;
    int r = k + 1;
    while (r < count && ops[order[r]].load)
      ++r;
    auto after = [&](int p, int y) { return std::binary_search(ops[y].preds.begin(), ops[y].preds.end(), p); };
    if (r == count || !after(x, order[r])) // not one that stands at its reader
      continue;
    double need = std::ceil(ops[x].microOps / loads) - 1 + ops[x].latency, took = 0;
    int at = -1;
    for (int j = k - 1; j >= 0 && took < need - kEps; --j) {
      int y = order[j];
      if (after(y, x) || ops[y].boundary || ops[y].async || held[j] + more[j] + ops[x].registers > m.registers)
        break;
      if (!ops[y].load)
        at = j;
      took += cost(y);
    }
    if (at < 0)
      continue;
    for (int j = at; j < k; ++j)
      more[j] += ops[x].registers;
    before[at].push_back(x);
    moved[x] = true;
  }
  Ops result;
  result.reserve(count);
  for (int k = 0; k < count; ++k) {
    if (moved[order[k]])
      continue;
    result.insert(result.end(), before[k].begin(), before[k].end());
    result.push_back(order[k]);
  }
  return result;
}

// `real` (the nodes in their order) with the ops that are no nodes put back: each right before the first op that depends on it (so
// behind everything it depends on: its predecessors' edges were handed to that op); one that no node depends on, right behind the
// last thing it depends on. One that only begins buffers' lives and needs nothing goes to the block's beginning, one that only ends
// them and that nothing follows to its end, each in program order.
Ops Ordering::withNonInstructions(const Ops &real) const {
  if ((int)real.size() == n)
    return real;
  using Slot = std::pair<int, int>; // (position of a node, before it 0 / the node 1 / behind it 2)
  const Slot none{INT_MAX, 0};
  std::vector<Slot> slot(n, none);
  for (size_t k = 0; k < real.size(); ++k)
    slot[real[k]] = {(int)k, 1};
  std::vector<int> firstAfter(n, INT_MAX); // the first position of what depends on it
  std::vector<char> followed(n, false);
  Ops dead;
  for (int x = n - 1; x >= 0; --x) {
    if (!g.node[x]) {
      if (firstAfter[x] != INT_MAX)
        slot[x] = {firstAfter[x], 0};
      else
        dead.push_back(x);
    }
    for (int p : ops[x].preds) {
      followed[p] = true;
      if (slot[x] != none)
        firstAfter[p] = std::min(firstAfter[p], slot[x].first);
    }
  }
  for (size_t k = dead.size(); k--;) {
    Slot at{-1, 2};
    for (int p : ops[dead[k]].preds)
      at = std::max(at, g.node[p] ? Slot{slot[p].first, 2} : slot[p]);
    slot[dead[k]] = at;
  }
  Ops result(n);
  for (int x = 0; x < n; ++x) {
    result[x] = x;
    if (ops[x].life == Life::First && ops[x].preds.empty())
      slot[x] = {-1, 0};
    else if (ops[x].life == Life::Last && !followed[x])
      slot[x] = {(int)real.size(), 0};
  }
  std::sort(result.begin(), result.end(),
            [&](int a, int b) { return slot[a] != slot[b] ? slot[a] < slot[b] : a < b; });
  return result;
}

// The cycles the core takes to issue `order` as it stands, in order, the values the file does not hold stored and read back where
// registersHeld gives them up and reads them again, each in the slots a store and a load take. The mask register holds one mask:
// one made with no other read before its first reader is made in it, any other is copied there, a vector ALU op. It stands at a
// wait until what its units were given before that is done.
// `moved`: how many times one is stored or read back. `covered`: whether every wait's transfers are the block's and have landed
// when the core gets to it.
int Ordering::issueCycles(const Ops &order, size_t *moved, bool *covered) const {
  Calendar calendar(m, st);
  std::vector<std::pair<bool, int>> spilled;
  std::vector<int> where, cycle(n, -1), taken(n, -1);
  registersHeld(order, &spilled, &where);
  if (moved)
    *moved = spilled.size();
  int now = 0, configNow = -1, wait = 0, done = 0; // done: when the results of what the units were given are there
  bool here = false;
  size_t next = 0;
  for (const BlockOp &o : ops)
    if (o.load)
      wait = std::max(wait, o.latency);
  static const std::vector<Hold> kHolds;
  static const std::vector<Room> kRoom;
  Taken took;
  auto move = [&](OpClass cls, int registers) { // a spill, a reload, or a mask's copy: whole registers, of no configuration
    Need r;
    r.any = true;
    r.cls = cls;
    r.microOps = 1;
    r.memory = cls != OpClass::Valu;
    r.holds = &kHolds;
    r.room = &kRoom;
    for (int i = 0; i < registers; ++i) {
      while (!calendar.fits(r, now))
        ++now;
      calendar.add(r, now, -1, took);
    }
    here = true;
    return now;
  };
  std::vector<int> under = masksRead(g, ops);
  std::vector<int> nextUnder(order.size() + 1, -1); // position -> the mask the next op under one is under
  for (int k = order.size(); k--;)
    nextUnder[k] = under[order[k]] >= 0 ? under[order[k]] : nextUnder[k + 1];
  int inMask = -1; // the mask the mask register holds
  for (int k = 0; k < (int)order.size(); ++k) {
    int x = order[k], t = now;
    for (; next < where.size() && where[next] == k; ++next) {
      int end = move(spilled[next].first ? OpClass::Load : OpClass::Store, ops[spilled[next].second].registers);
      if (spilled[next].first)
        t = std::max(t, end + wait);
    }
    if (!g.node[x])
      continue;
    if (int p = under[x]; p >= 0 && std::exchange(inMask, p) != p) { // the copy waits for the mask, and x for the copy
      if (cycle[p] >= 0)
        for (const Edge &e : g.in[x])
          if (e.op == p)
            now = std::max(now, cycle[p] + e.latency);
      t = std::max(t, move(OpClass::Valu, 1) + 1);
    }
    if (ops[x].mask && nextUnder[k + 1] == x)
      inMask = x;
    int port = 0;
    for (const Edge &e : g.in[x]) {
      int p = e.op, latency = e.latency;
      if (cycle[p] < 0)
        continue;
      int c = taken[p] >= 0 && (e.unported >= 0 || ops[x].takesFrom(p)) ? taken[p] : cycle[p];
      if (ops[x].ahead && e.unported >= 0) {
        port = std::max(port, c + latency);
        latency = e.unported;
        c = cycle[p];
      }
      t = std::max(t, c + latency);
    }
    if (covered && ops[x].settles)
      *covered &= t <= std::max(now, done) &&
                  std::any_of(g.in[x].begin(), g.in[x].end(), [&](const Edge &e) { return ops[e.op].async; });
    if (ops[x].settles)
      t = std::max(t, done);
    if (t > now) {
      now = t;
      here = false;
    }
    Need r = calendar.need(x);
    int config = configuration(x);
    if (config >= 0 && config != configNow) {
      if (here && m.vsetCycles)
        ++now;
      configNow = config;
    }
    if (r.any) {
      if (ops[x].ahead && !r.holds->empty()) {
        for (;; ++now) {
          auto [b, e] = calendar.findAhead(r, now, std::max(port, now), ops[x].ahead);
          if (b != now)
            continue;
          calendar.addAhead(r, now, e, took);
          if (e > now)
            taken[x] = e;
          break;
        }
      } else {
        while (!calendar.fits(r, now))
          ++now;
        calendar.add(r, now, -1, took);
      }
      here = true;
    }
    cycle[x] = now;
    for (const To &s : g.out[x])
      if (ops[s.op].takesFrom(x))
        done = std::max(done, (taken[x] >= 0 ? taken[x] : now) + s.latency);
    now += (r.any ? r.span : 1) - 1;
  }
  return now + 1;
}

// `order`, or it with its waits side by side behind every op that depends on none of them, and what depends on them behind those,
// when what stands before them covers their transfers -- else the transfers would have no work beside them -- and it takes the fewer
// cycles, the core standing at a wait until its units are done, and moves no more values out of the registers and back: what is stored
// takes room of the scratchpad, which no cycle tells. Only behind the last boundary: none is crossed.
Ops Ordering::settledTogether(const Ops &order) const {
  size_t from = 0;
  for (size_t k = 0; k < order.size(); ++k)
    if (ops[order[k]].boundary)
      from = k + 1;
  std::vector<char> behind(n, false);
  Ops joined(order.begin(), order.begin() + from), waits, rest;
  for (size_t k = from; k < order.size(); ++k) {
    int x = order[k];
    behind[x] = ops[x].settles || std::any_of(ops[x].preds.begin(), ops[x].preds.end(), [&](int p) { return behind[p]; }) ||
                std::any_of(g.in[x].begin(), g.in[x].end(), [&](const Edge &e) { return behind[e.op]; });
    (behind[x] ? rest : joined).push_back(x);
  }
  for (int x : rest)
    if (ops[x].settles && std::none_of(ops[x].preds.begin(), ops[x].preds.end(), [&](int p) { return behind[p]; }))
      waits.push_back(x);
  joined.insert(joined.end(), waits.begin(), waits.end());
  for (int x : rest)
    if (std::find(waits.begin(), waits.end(), x) == waits.end())
      joined.push_back(x);
  bool covered = true;
  size_t moved = 0, joinedMoved = 0;
  int cycles = issueCycles(order, &moved), joinedCycles = issueCycles(joined, &joinedMoved, &covered);
  return covered && joinedCycles < cycles && joinedMoved <= moved ? joined : order;
}

// The block placed tree by tree (class Trees), the no-instruction ops put back; empty when that cannot be done or holds more of a
// finite pool than may be. A load goes to its reader, so what reads it goes before what overwrites its memory.
Ops Ordering::treeByTree(std::vector<int> &cycle) const {
  Graph late = g;
  for (int i = 0; i < n; ++i) {
    if (!g.node[i] || ops[i].load || ops[i].boundary)
      continue;
    for (const Edge &e : g.in[i])
      if (!e.reads && ops[e.op].load && ops[e.op].registers)
        for (int u : g.readers[e.op])
          if (u < i && !late.edge(u, i)) {
            late.in[i].push_back({u, 0, -1, false, false});
            late.out[u].push_back({i, 0, false});
          }
  }
  Ops order = Trees(m, late, seg).place(cycle);
  if (order.empty())
    return {};
  order = withNonInstructions(order);
  for (auto [held, may] : poolsHeld(m, order))
    if (held > may)
      return {};
  return order;
}

BlockOrder Ordering::run() {
  std::vector<Segment> segments = cutSegments(m, g);
  for (size_t sid = 0; sid < segments.size(); ++sid)
    for (int x : segments[sid].ops)
      seg[x] = sid;
  Calendar calendar(m, st);
  Ops real;
  for (size_t sid = 0; sid < segments.size(); ++sid) {
    const Ops &xs = segments[sid].ops;
    if (segments[sid].boundary) {
      int x = xs[0]; // a boundary keeps its place and has no cycle [Q 16]
      out.stage1.push_back(x);
      real.push_back(x);
      continue;
    }
    bool placed = st.stage2 && xs.size() > 2; // [N 4.1 step 5]: runs of 1-2 nodes are untouched
    SegmentFacts facts;
    Ops order = stage1(xs, sid, facts);
    out.stage1.insert(out.stage1.end(), order.begin(), order.end());
    if (placed) {
      calendar.clear(); // a block's own tracker
      order = stage2(order, sid, calendar);
      if (st.configurationsAdjacent)
        order = configurationsAdjacent(order);
    }
    for (int x : order)
      facts.lastCycle = std::max(facts.lastCycle, B[x]);
    out.virtualCycles = std::max(out.virtualCycles, facts.lastCycle);
    out.segments.push_back(facts);
    real.insert(real.end(), order.begin(), order.end());
  }
  Ops order = madeAtTheirReaders(withNonInstructions(real));
  if (st.loadsIssueAtTheirReader)
    order = loadsLeadReaders(atFirstNeed(order, [](const BlockOp &o) { return o.load; }, false));
  std::vector<std::pair<bool, int>> spilled;
  registersHeld(order, &spilled);
  if (!spilled.empty()) {
    std::vector<int> cycle;
    if (Ops trees = treeByTree(cycle); !trees.empty() && issueCycles(trees) < issueCycles(order)) {
      order = std::move(trees);
      out.virtualCycles = 0;
      for (int x = 0; x < n; ++x)
        if (cycle[x] >= 0)
          out.virtualCycles = std::max(out.virtualCycles, B[x] = cycle[x]);
    }
  }
  order = atFirstNeed(order, [](const BlockOp &o) { return o.settles; }, true);
  order = settledTogether(order);
  if (st.asyncOpsLead)
    order = asyncOpsLead(order);
  Ops sorted = order;
  std::sort(sorted.begin(), sorted.end());
  for (int x = 0; x < n; ++x)
    if ((int)sorted.size() != n || sorted[x] != x)
      throw Unorderable("the order is no permutation of the block's ops");
  out.order = std::move(order);
  out.cycle = B;
  std::sort(out.forced.begin(), out.forced.end());
  std::sort(out.fixed.begin(), out.fixed.end());
  out.capacityEdges = g.capacityEdges;
  out.extraEdges = g.extraEdges;
  out.nodes = std::count(g.node.begin(), g.node.end(), true);
  return std::move(out);
}

} // namespace

BlockOrder orderBlock(const BlockModel &m, const BlockSettings &st, const std::vector<std::pair<int, int>> &extra) {
  return Ordering(m, st, extra).run();
}

OrderCheck checkOrder(const BlockModel &m, const std::vector<int> &order) {
  int n = m.ops.size();
  OrderCheck out;
  Ops sorted = order;
  std::sort(sorted.begin(), sorted.end());
  bool whole = (int)sorted.size() == n;
  for (int x = 0; whole && x < n; ++x)
    whole = sorted[x] == x;
  if (!whole) {
    out.problems.push_back("not a permutation of the block's " + std::to_string(n) + " ops");
    return out;
  }
  std::vector<int> pos = positions(order, n);
  int backwards = 0, ahead = 0, apart = 0, over = 0, cells = 0;
  for (int i = 0; i < n; ++i) {
    for (int p : m.ops[i].preds)
      backwards += pos[p] > pos[i];
    for (int p : m.ops[i].producers)
      ahead += pos[p] > pos[i];
    for (int cell : m.ops[i].cells)
      cells = std::max(cells, cell + 1);
  }
  std::vector<int> lastOf(cells, -1);
  std::vector<Amount> held;
  for (const BlockModel::Resource &r : m.resources)
    held.push_back(r.held);
  std::vector<int> peakOf(held.size(), -1); // its place in `peak`
  for (int x : order) {
    for (int cell : m.ops[x].cells) {
      apart += lastOf[cell] > x;
      lastOf[cell] = x;
    }
    for (const Change &c : m.ops[x].amounts) {
      Amount &now = held[c.resource];
      now = now + c.by;
      int &at = peakOf[c.resource];
      if (now.value > (at < 0 ? 0 : out.peak[at].second.value)) {
        if (at < 0) {
          at = out.peak.size();
          out.peak.push_back({c.resource, now});
        }
        out.peak[at].second = now;
      }
      over += c.by.value > 0 && now.value > m.resources[c.resource].budget.value + kEps;
    }
  }
  auto bad = [&](int count, const char *what) {
    if (count)
      out.problems.push_back(std::to_string(count) + what);
  };
  bad(backwards, " dependences point backwards");
  bad(ahead, " pops are ahead of the push they take from");
  bad(apart, " unit ops are out of their unit's order");
  bad(over, " pushes take a unit over its budget");
  return out;
}

LiveRegisters liveRegisters(const BlockModel &m, const std::vector<int> &order) {
  int n = m.ops.size(), live = 0;
  LiveRegisters out;
  std::vector<int> uses(n, 0), end(n, -1), hist; // end: the position that reads it last
  for (const BlockOp &o : m.ops)
    for (int p : o.reads)
      ++uses[p];
  std::vector<char> has(n);
  for (int i = 0; i < n; ++i)
    has[i] = uses[i] || m.ops[i].escapes;
  for (int k = 0; k < (int)order.size(); ++k) {
    int i = order[k];
    if (has[i])
      live += m.ops[i].registers;
    for (int p : m.ops[i].reads)
      if (!--uses[p] && !m.ops[p].escapes) {
        live -= m.ops[p].registers;
        end[p] = k;
      }
    hist.push_back(live);
    out.over += live > m.registers;
    if (live > out.peak)
      out.peak = live, out.at = k;
  }
  for (int k = 0; k < (int)order.size() && k <= out.at; ++k) {
    int i = order[k];
    if (has[i] && m.ops[i].registers && (end[i] < 0 || end[i] > out.at))
      out.held.push_back({i, m.ops[i].registers});
  }
  std::sort(hist.begin(), hist.end());
  if (!hist.empty()) {
    out.median = hist[hist.size() / 2];
    out.p90 = hist[(size_t)(hist.size() * 0.9)];
  }
  return out;
}

std::vector<std::pair<int64_t, int64_t>> poolsHeld(const BlockModel &m, const std::vector<int> &order) {
  int n = m.ops.size();
  auto total = [&](const Ops &o) {
    std::vector<int64_t> out(m.pools.size(), 0);
    auto held = heldAt(m, o, positions(o, n));
    for (size_t kind = 0; kind < held.size(); ++kind)
      if (!held[kind].empty())
        out[m.kinds[kind].pool] += *std::max_element(held[kind].begin(), held[kind].end()) * m.kinds[kind].amount;
    return out;
  };
  Ops program(n);
  for (int x = 0; x < n; ++x)
    program[x] = x;
  std::vector<int64_t> here = total(order), before = total(program);
  std::vector<std::pair<int64_t, int64_t>> out;
  for (size_t p = 0; p < m.pools.size(); ++p)
    out.push_back({here[p], std::max(m.pools[p].size, before[p])});
  return out;
}

} // namespace pytorchsim
