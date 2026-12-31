// The core issues in order. An instruction that waits, for a value or a slot, holds back all behind it, those too that
// could go. The scheduler before llc orders for that, but it does not know the registers: two values llc gives one
// register keep their instructions in order, whatever else they wait for.
//
// So the instructions are ordered once more, with the registers given. Of those that need nothing of one still to be
// placed, the one the core can start first is the next. It is looked for only as far ahead as the core issues while the
// slowest of them gets ready: more has no gap to fill. Where older instructions still need what stands in its result's
// registers, the result takes a group none of the others needs until it is read for the last time, or the instruction
// waits. With it go the results read together with it as one group, and what is made in its place. (llc places the
// vsetvli behind this: instructions of different vector configurations may pass each other.)
//
// Which of two that can start in one cycle goes first, and how far ahead to look, no rule says for every run. So a run
// is ordered with each of a few, and the clock says which the core is through with first; the order given stays where
// none is shorter.
//
// At any time the instructions placed, and behind them the others as they were given under the names they have by
// then, do the work of the run. So the oldest of the others can always go, no order runs out of registers, and none
// needs a copy or a spill.
#include "PyTorchSim/OrderRun.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <future>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace pytorchsim {

RunInstruction::RunInstruction(const MirInstruction &of, const UnitFacts *unit, const CoreIssue &core)
    : of(&of), vectors(of.vectors), unit(unit),
      latency(of.kind == MirKind::load ? (slot().scalar && core.scalars ? core.scalarLoadToUse : core.loadToUse)
              : unit && result()       ? unit->delay
                                       : of.op->classCycles) {}

// A scalar slot, where it names no vector and is no unit's; the core takes an offset as part of its access.
CoreSlot RunInstruction::slot() const {
  return {of->kind, vectors.empty() && !unit && !of->op->unit && !of->stays && !of->offset};
}

// ---- the clock ------------------------------------------------------------------------------------------------------

static bool has(const std::vector<int> &those, int one) {
  return std::find(those.begin(), those.end(), one) != those.end();
}

// Of `registers`, those micro-op `m` of `of` reads or writes: (the first, the one behind them).
static std::pair<int, int> partOf(int registers, int m, int of) {
  int first = m * registers / of;
  return {first, std::max(first + 1, (m + 1) * registers / of)};
}

int CorePipe::free(int from) {
  through.erase(std::remove_if(through.begin(), through.end(), [&](auto &t) { return t.second <= from; }),
                through.end());
  from = std::max(from, pushed + 1);
  for (auto [at, end] : through)
    if (at <= from)
      from = std::max(from, end);
  return from;
}

// `ended`: when all before it have ended, then when it has too.
void CorePipe::take(int cycle, int stages, int &ended) {
  int at = cycle + stages;
  if (!through.empty())
    at = std::max(at, through.back().second + 1);
  ended = std::max(ended, at);
  through.push_back({at, ended});
}

RunClock::RunClock(const CoreIssue &core, int parts) : core(&core), parts(parts) {
  pipes[kAlus].resize(core.arithmetic);
  pipes[kIntegers].resize(core.integers);
}

bool RunClock::full(CoreSlot slot) const {
  if (issued == core->width || taken[(int)slot.kind] == core->slots(slot.kind))
    return true;
  return core->scalars && slot.scalar &&
         (scalar == core->scalars || (slot.ofScalarMemory() && scalarMemory == core->scalarMemory));
}

void RunClock::go(CoreSlot slot, int from) {
  if (from > cycle || full(slot)) {
    cycle = std::max(from, cycle + 1);
    issued = scalar = scalarMemory = 0;
    taken = {};
  }
}

void RunClock::take(CoreSlot slot, int from) {
  go(slot, from);
  ++issued;
  ++taken[(int)slot.kind];
  scalar += slot.scalar;
  scalarMemory += slot.ofScalarMemory();
}

int RunClock::freeFrom(Pipes of, int from) {
  int soonest = INT_MAX;
  for (CorePipe &p : pipes[of])
    soonest = std::min(soonest, p.free(from));
  return soonest;
}

void RunClock::take(Pipes of, CoreSlot slot, int from, int stages) {
  do
    go(slot, freeFrom(of, std::max(from, cycle)));
  while (freeFrom(of, cycle) != cycle);
  take(slot, cycle);
  CorePipe &pipe =
      *std::find_if(pipes[of].begin(), pipes[of].end(), [&](CorePipe &p) { return p.free(cycle) == cycle; });
  pipe.pushed = cycle;
  if (stages)
    pipe.take(cycle, stages, ended);
}

bool RunClock::configured(const MirConfiguration &asks) const {
  auto same = [](int64_t a, int64_t b) { return !a || !b || a == b; };
  return same(asks.length, configuration.length) && same(asks.ratio, configuration.ratio) &&
         same(asks.width, configuration.width);
}

int RunClock::ready(const RunInstruction &i, int microOp) const {
  int at = cycle;
  for (const MirVector &v : i.vectors)
    if (v.reads)
      for (auto [r, end] = partOf(v.registers, microOp, i.of->op->microOps); r < end; ++r)
        at = std::max(at, vectors[v.first + r]);
  return at;
}

int RunClock::waits(const RunInstruction &i) const {
  int at = cycle;
  for (int m = 0; m < i.of->op->microOps; ++m)
    at = std::max(at, ready(i, m) - m / core->slots(i.of->kind));
  for (int u : i.of->uses)
    for (auto [scalar, when] : scalars)
      if (scalar == u)
        at = std::max(at, when - i.of->op->integer);
  return at;
}

int RunClock::does(const RunInstruction &i) const {
  int at = cycle;
  if (!i.unit)
    return at;
  for (auto [from, when] : data)
    if (has(i.unit->behind, from))
      at = std::max(at, when);
  for (const UnitHold &h : i.unit->holds)
    at = std::max(at, (int)parts[h.part] - h.ahead);
  return at;
}

int RunClock::start(const RunInstruction &i) const {
  bool changes = !configured(i.of->asks);
  // issued for it and before it: what makes its addresses, and a vsetvli
  int slot = issued + i.of->addresses.size() + changes;
  int at = cycle + slot / core->width;
  if (changes)
    at = std::max(at, cycle + (slot - 1) / core->width + core->vsetCycles);
  at = std::max({at, waits(i), does(i)});
  if (i.of->kind == MirKind::valu || (i.unit && i.unit->slots))
    at = std::max(at, free[kAlus]);
  if (i.of->op->integer || !i.of->addresses.empty())
    at = std::max(at, free[kIntegers]);
  return at == cycle && full(i.slot()) ? cycle + 1 : at;
}

void RunClock::configure(const MirInstruction &i) {
  const MirConfiguration &asks = i.asks;
  bool changes = !configured(asks);
  for (size_t k = 0; k < i.addresses.size(); ++k)
    take(kIntegers, {MirKind::other, i.vectors.empty()}, cycle, 1);
  if (changes) {
    take(MirKind::other, cycle);
    ended = std::max(ended, cycle + 1);
    go(MirKind::other, cycle + core->vsetCycles);
  }
  if (asks.ratio)
    configuration = {asks.length, asks.ratio, asks.width || changes ? asks.width : configuration.width};
  else if (asks.width)
    configuration.width = asks.width;
  if (i.op->calls)
    configuration = {};
}

void RunClock::tell(const RunInstruction &i) {
  double done = does(i), held = done; // from when it holds the last of its unit's parts
  for (const UnitHold &h : i.unit->holds) {
    double from = std::max(parts[h.part], done);
    parts[h.part] = from + h.cycles;
    held = std::max(held, from);
  }
  if (!i.result())
    data.push_back({i.of->unitInstruction, (int)std::ceil(held) + i.unit->delay});
}

void RunClock::issue(const RunInstruction &i) {
  const MirOperation &op = *i.of->op;
  const CoreSlot slot = i.slot();
  const MirKind kind = slot.kind;
  const MirVector *result = i.result();
  configure(*i.of);
  int from = waits(i), there = 0; // the cycle what it makes is there
  auto writes = [&](int first, int end) {
    for (int r = first; r < end; ++r)
      vectors[result->first + r] = there;
  };
  for (int m = 0; m < op.microOps; ++m) {
    if (m && (op.serial || (op.merges && m == op.microOps - 1)))
      from = std::max(from, cycle + op.classCycles);
    int at = std::max(from, ready(i, m));
    if (i.unit && i.unit->slots)
      for (int s = 0; s < i.unit->slots; ++s) // its unit gets it with the last
        take(kAlus, MirKind::valu, at, 0);
    else if (kind == MirKind::valu || op.integer)
      take(op.integer ? kIntegers : kAlus, slot, at, op.integer ? 1 : core->stages);
    else
      take(slot, at);
    there = does(i) + i.latency;
    if (kind == MirKind::load)
      ended = std::max(ended, cycle + core->loadEnds);
    else if (kind != MirKind::valu && !op.integer)
      ended = std::max(ended, result ? there : does(i) + 1);
    if (result && !op.late)
      std::apply(writes, partOf(result->registers, m, op.microOps));
  }
  if (result && (op.late || !op.microOps))
    writes(0, result->registers);
  for (auto *those : {&scalars, &data})
    those->erase(std::remove_if(those->begin(), those->end(), [&](auto &s) { return s.second <= cycle; }),
                 those->end());
  if (i.unit)
    tell(i);
  if (i.of->stays) // at a tile's mark or a wait the core stands still, and its units go on
    std::fill(parts.begin(), parts.end(), 0);
  for (int d : i.of->defs)
    scalars.push_back({d, cycle + i.latency});
  for (Pipes of : {kAlus, kIntegers})
    free[of] = freeFrom(of, cycle);
}

// ---- the order ------------------------------------------------------------------------------------------------------

namespace {

// Whether both touch a byte and one writes it.
bool meet(const MirAccess &a, const MirAccess &b) {
  if (!a.writes && !b.writes)
    return false;
  if (a.object != b.object)
    return a.object < 0 || b.object < 0;
  return a.object < 0 || a.bytes < 0 || b.bytes < 0 || (a.first < b.first + b.bytes && b.first < a.first + a.bytes);
}

bool share(const std::vector<int> &a, const std::vector<int> &b) {
  return std::any_of(a.begin(), a.end(), [&](int r) { return has(b, r); });
}

// Whether `later` stays behind `earlier` for more than what stands in a vector register.
bool staysBehind(const RunInstruction &later, const RunInstruction &earlier) {
  const MirInstruction &a = *earlier.of, &b = *later.of;
  if (share(a.defs, b.uses) || share(a.defs, b.defs) || share(a.uses, b.defs))
    return true;
  for (const MirAccess &x : a.memory)
    for (const MirAccess &y : b.memory)
      if (meet(x, y))
        return true;
  if (!later.unit || !later.unit->chains)
    return false;
  if (earlier.unit && ((earlier.unit->chains & later.unit->chains) || has(later.unit->behind, a.unitInstruction)))
    return true;
  // when its unit has the result is not known: what need not wait for it goes first
  return !later.unit->timed && later.result() && !(earlier.unit && earlier.unit->chains && earlier.result());
}

// The cycles `later`, which stays behind `earlier`, goes after it at the least.
int apart(const RunInstruction &later, const RunInstruction &earlier) {
  if (later.unit && earlier.unit && has(later.unit->behind, earlier.of->unitInstruction))
    return earlier.unit->delay;
  return share(earlier.of->defs, later.of->uses) ? earlier.latency : 0;
}

// Of each instruction, (one that stays behind it, the cycles between).
using Followers = std::vector<std::vector<std::pair<int, int>>>;

// The cycles its slowest instruction gets ready in, as micro-ops the core issues meanwhile.
int issuedMeanwhile(const std::vector<RunInstruction> &run, const CoreIssue &core) {
  int most = 0;
  for (const RunInstruction &i : run)
    if (!i.unit && i.of->kind != MirKind::store)
      most = std::max(most, core.width * ((i.of->op->microOps - 1) / core.slots(i.of->kind) + i.latency));
  return most;
}

// Those of the `ahead` next to each of `run` that stay behind it for more than what stands in a vector register.
Followers followersIn(const std::vector<RunInstruction> &run, int ahead) {
  Followers out(run.size());
  for (int j = 0, n = run.size(); j < n; ++j)
    for (int k = j + 1; k < n && k - j <= ahead; ++k)
      if (staysBehind(run[k], run[j]))
        out[j].push_back({k, apart(run[k], run[j])});
  return out;
}

// What stands in one place: the result of an instruction, with those another reads together with it as one group and
// those made by reading it in place.
struct Value {
  int first = 0, registers = 0;           // of that group
  int last = 0;                           // the last instruction that names it
  bool keeps = false;                     // it stands where it stands
  std::vector<std::pair<int, int>> named; // (an instruction, its vector operand), of all that name it
};

class Ordering {
public:
  // The names of `run` change as the order is made. It looks `window` instructions ahead, and of `followers` takes
  // those so near; of those that can start in one cycle the one with the longest way to the run's end behind it goes
  // first where `farthest`, else the oldest.
  Ordering(std::vector<RunInstruction> &run, uint32_t readBehind, const Followers &followers, int window,
           bool farthest);
  std::vector<int> order(RunClock &clock);

private:
  void follows(int later, int earlier, int cycles) {
    behind[earlier].push_back({later, cycles});
    ++open[later];
  }
  void findValues();
  int valueOf(int k) const { return joined[k] == k ? k : valueOf(joined[k]); } // which of `values` it makes
  // Makes those of both one, whose group and last instruction the operand says that reads them together.
  void join(int j, int k);
  // Instruction k is one of those not placed that name the registers it has now, or none any more.
  void note(int k);
  void forget(int k);
  // How many registers further on its value has to stand for it to be placed now; nothing: it has to wait.
  std::optional<int> moveFor(int k) const;
  void move(const Value &value, int by);

  std::vector<RunInstruction> &run;
  const uint32_t readBehind;
  const int n;
  const bool farthest;
  const int window;
  std::vector<int> open;     // of each, how many not placed it stays behind
  Followers behind;          // those so near, and those that read what it leaves in a vector register
  std::vector<int> way;      // of each, the cycles from it to the run's end at the least
  std::vector<Value> values; // by the first instruction that makes it
  std::vector<int> joined;   // of each, one before it that makes the same value, or itself
  // of each register, those not placed that name it: it only writes
  std::array<std::map<int, bool>, kVectors> naming;
};

Ordering::Ordering(std::vector<RunInstruction> &run, uint32_t readBehind, const Followers &followers, int window,
                   bool farthest)
    : run(run), readBehind(readBehind), n(run.size()), farthest(farthest), window(window), open(n), behind(n), way(n),
      values(n), joined(n) {
  findValues();
  for (int k = 0; k < n; ++k) {
    note(k);
    for (auto [later, cycles] : followers[k])
      if (later - k <= window)
        follows(later, k, cycles);
  }
  for (int k = n; k--;)
    for (auto [later, cycles] : behind[k])
      way[k] = std::max(way[k], way[later] + cycles);
}

void Ordering::findValues() {
  std::array<int, kVectors> maker; // of what stands in each register; -1: from before the run
  maker.fill(-1);
  for (int k = 0; k < n; ++k) {
    const std::vector<MirVector> &vectors = run[k].vectors;
    const MirVector *result = run[k].result();
    // llc's text does not say which operand is its result's register by definition. It can only be the first behind
    // it, and then names the same
    bool tied = result && run[k].of->op->ties && vectors.size() > 1 && vectors[1].first == result->first;
    for (int o = 0; o < (int)vectors.size(); ++o) {
      const MirVector &v = vectors[o];
      if (!v.reads)
        continue;
      auto from = maker.begin() + v.first, to = from + v.registers;
      int latest = *std::max_element(from, to);
      if (latest < 0)
        continue;
      bool whole = std::find(from, to, -1) == to;
      for (; from != to; from = std::find_if(from, to, [m = *from](int other) { return other != m; }))
        if (*from >= 0) {
          follows(k, *from, run[*from].latency);
          join(*from, latest);
        }
      Value &value = values[valueOf(latest)];
      if (v.registers > value.registers) {
        value.first = v.first;
        value.registers = v.registers;
      }
      value.last = k;
      value.keeps |= !whole || !v.renamable;
      value.named.push_back({k, o});
    }
    joined[k] = k;
    if (!result)
      continue;
    values[k] = {result->first, result->registers, k, !result->renamable || !result->first, {{k, 0}}};
    if (tied && !vectors[1].reads)
      values[k].named.push_back({k, 1});
    else if (tied && maker[result->first] < 0)
      values[k].keeps = true;
    else if (tied)
      join(maker[result->first], k);
    std::fill_n(maker.begin() + result->first, result->registers, k);
  }
  for (int r = 0; r < kVectors; ++r)
    if (maker[r] >= 0 && readBehind >> r & 1)
      values[valueOf(maker[r])].keeps = true;
}

void Ordering::join(int j, int k) {
  auto [older, younger] = std::minmax({valueOf(j), valueOf(k)});
  if (older == younger)
    return;
  joined[younger] = older;
  Value &to = values[older];
  const Value &from = values[younger];
  to.keeps |= from.keeps;
  to.named.insert(to.named.end(), from.named.begin(), from.named.end());
}

void Ordering::note(int k) {
  for (const MirVector &v : run[k].vectors) // its result first
    for (int r = v.first; r < v.first + v.registers; ++r) {
      bool &writes = naming[r][k];
      writes = v.defines || (writes && !v.reads);
    }
}

void Ordering::forget(int k) {
  for (const MirVector &v : run[k].vectors)
    for (int r = v.first; r < v.first + v.registers; ++r)
      naming[r].erase(k);
}

std::optional<int> Ordering::moveFor(int k) const {
  const MirVector *result = run[k].result();
  if (!result)
    return 0;
  auto own = naming.begin() + result->first;
  if (std::all_of(own, own + result->registers, [&](const auto &those) { return those.begin()->first == k; }))
    return 0;
  const Value &value = values[valueOf(k)];
  auto isBefore = [&](std::pair<int, int> of) { // in the same registers
    const MirVector &v = run[of.first].vectors[of.second];
    return of.first < k && v.first < result->first + result->registers && result->first < v.first + v.registers;
  };
  if (value.keeps || std::any_of(value.named.begin(), value.named.end(), isBefore))
    return std::nullopt;
  int best = 0, latest = -1; // v0, the mask register, is not given
  for (int first = value.registers; first < kVectors; first += value.registers) {
    int until = INT_MAX;
    for (int r = first; r < first + value.registers; ++r) {
      if (naming[r].empty()) {
        until = readBehind >> r & 1 ? -1 : until;
        continue;
      }
      auto [next, writes] = *naming[r].begin();
      until = std::min(until, writes && next > value.last ? next : -1);
    }
    if (until > latest) {
      best = first;
      latest = until;
    }
  }
  return best ? std::make_optional(best - value.first) : std::nullopt;
}

void Ordering::move(const Value &value, int by) {
  for (auto [i, o] : value.named)
    forget(i);
  for (auto [i, o] : value.named)
    run[i].vectors[o].first += by;
  for (auto [i, o] : value.named)
    note(i);
}

std::vector<int> Ordering::order(RunClock &clock) {
  std::vector<int> out;
  std::vector<char> placed(n);
  for (int oldest = 0; (int)out.size() < n;) {
    while (placed[oldest])
      ++oldest;
    int next = -1, by = 0, at = INT_MAX;
    for (int k = oldest; k < n && k <= oldest + window && (farthest || at > clock.soonest()); ++k) {
      if (placed[k] || open[k])
        continue;
      int start = clock.start(run[k]);
      if (start > at || (start == at && !(farthest && way[k] > way[next])))
        continue;
      if (std::optional<int> further = moveFor(k)) {
        next = k;
        by = *further;
        at = start;
      }
    }
    Value &value = values[valueOf(next)];
    if (by)
      move(value, by);
    value.keeps = true;
    clock.issue(run[next]);
    forget(next);
    placed[next] = true;
    for (auto [later, cycles] : behind[next])
      --open[later];
    out.push_back(next);
  }
  return out;
}

// Stops the compile unless `ours` in `order` does the work of `run`: every operand reads what it read, what is read
// behind stands where it stood, and what stays behind another is behind it.
void prove(const std::vector<RunInstruction> &run, const std::vector<RunInstruction> &ours,
           const std::vector<int> &given, const std::vector<int> &order, uint32_t readBehind) {
  using Content = std::pair<int, int>; // (the instruction that made it, or -1; its place in the result)
  auto readBy = [&](const std::vector<RunInstruction> &of, const std::vector<int> &order) {
    std::vector<std::vector<Content>> read(run.size() + 1);
    std::array<Content, kVectors> content;
    for (int r = 0; r < kVectors; ++r)
      content[r] = {-1, r};
    for (int k : order) {
      for (const MirVector &v : of[k].vectors)
        if (v.reads)
          read[k].insert(read[k].end(), content.begin() + v.first, content.begin() + v.first + v.registers);
      if (const MirVector *result = of[k].result())
        for (int r = 0; r < result->registers; ++r)
          content[result->first + r] = {k, r};
    }
    for (int r = 0; r < kVectors; ++r)
      if (readBehind >> r & 1)
        read.back().push_back(content[r]);
    return read;
  };
  std::vector<char> placed(run.size());
  bool right = order.size() == run.size() && readBy(run, given) == readBy(ours, order);
  size_t oldest = 0;
  for (int k : order) {
    while (oldest < run.size() && placed[oldest])
      ++oldest;
    for (int j = oldest; j < k; ++j)
      right &= placed[j] || !staysBehind(run[k], run[j]);
    right &= !placed[k];
    placed[k] = true;
  }
  if (!right)
    throw std::logic_error("the machine instructions from '" + run[0].of->text + "' on, in an order that does not do "
                           "their work");
}

} // namespace

std::vector<int> orderRun(std::vector<RunInstruction> &run, uint32_t readBehind, const CoreIssue &core,
                          RunClock &clock) {
  std::vector<int> given(run.size());
  std::iota(given.begin(), given.end(), 0);
  std::vector<int> best = given;
  std::vector<RunInstruction> names = run;
  RunClock behind = clock;
  for (const RunInstruction &i : run)
    behind.issue(i);
  const int window = issuedMeanwhile(run, core);
  const Followers followers = followersIn(run, 4 * window);
  struct Tried {
    std::vector<RunInstruction> run;
    RunClock clock;
    std::vector<int> order;
  };
  auto order = [&](int times, bool farthest) {
    Tried out{run, clock, {}};
    out.order = Ordering(out.run, readBehind, followers, times * window, farthest).order(out.clock);
    return out;
  };
  // in parallel, for none reads what another makes; a short run is through before a thread starts
  const std::launch how = run.size() < 1000 ? std::launch::deferred : std::launch::async;
  std::vector<std::future<Tried>> tried;
  for (int times : {1, 2, 4})
    for (bool farthest : {false, true})
      tried.push_back(std::async(how, order, times, farthest));
  for (std::future<Tried> &t : tried) {
    Tried got = t.get();
    if (got.clock.end() >= behind.end())
      continue;
    best = std::move(got.order);
    names = std::move(got.run);
    behind = std::move(got.clock);
  }
  if (best != given)
    prove(run, names, given, best, readBehind);
  clock = std::move(behind);
  run = std::move(names);
  return best;
}

} // namespace pytorchsim
