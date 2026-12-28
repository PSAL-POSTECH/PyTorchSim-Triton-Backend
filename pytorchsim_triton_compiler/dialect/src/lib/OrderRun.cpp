// The core issues in order. An instruction that waits, for a value or a slot, holds back all behind it, those too that
// could go. The scheduler before llc orders for that, but it does not know the registers: two values llc gives one
// register keep their instructions in order, whatever else they wait for.
//
// So the instructions are ordered once more, with the registers given. Of those that need nothing of one still to be
// placed, the one the core can start first is the next. It is looked for only as far ahead as the core issues while the
// slowest of them gets ready: more has no gap to fill. (llc places the vsetvli behind this: instructions of different
// vector configurations may pass each other.)
//
// The order given stays where the clock says that the new one is no shorter.
#include "PyTorchSim/OrderRun.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace pytorchsim {

RunInstruction::RunInstruction(const MirInstruction &of, const UnitFacts *unit, const CoreIssue &core)
    : of(&of), unit(unit),
      latency(of.kind == MirKind::load ? core.loadToUse : unit && result() ? unit->delay : of.op->classCycles) {}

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

bool RunClock::full(MirKind kind) const {
  return issued == core->width || taken[(int)kind] == core->slots(kind);
}

void RunClock::go(MirKind kind, int from) {
  if (from > cycle || full(kind)) {
    cycle = std::max(from, cycle + 1);
    issued = 0;
    taken = {};
  }
}

void RunClock::take(MirKind kind, int from) {
  go(kind, from);
  ++issued;
  ++taken[(int)kind];
}

int RunClock::freeFrom(Pipes of, int from) {
  int soonest = INT_MAX;
  for (CorePipe &p : pipes[of])
    soonest = std::min(soonest, p.free(from));
  return soonest;
}

void RunClock::take(Pipes of, MirKind kind, int from, int stages) {
  do
    go(kind, freeFrom(of, std::max(from, cycle)));
  while (freeFrom(of, cycle) != cycle);
  ++issued;
  ++taken[(int)kind];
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
  for (const MirVector &v : i.of->vectors)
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
  return at == cycle && full(i.of->kind) ? cycle + 1 : at;
}

void RunClock::configure(const MirInstruction &i) {
  const MirConfiguration &asks = i.asks;
  bool changes = !configured(asks);
  for (size_t k = 0; k < i.addresses.size(); ++k)
    take(kIntegers, MirKind::other, cycle, 1);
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
  const MirKind kind = i.of->kind;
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
      take(op.integer ? kIntegers : kAlus, kind, at, op.integer ? 1 : core->stages);
    else
      take(kind, at);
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

// Whether `later` stays behind `earlier`.
bool staysBehind(const RunInstruction &later, const RunInstruction &earlier) {
  const MirInstruction &a = *earlier.of, &b = *later.of;
  if (share(a.defs, b.uses) || share(a.defs, b.defs) || share(a.uses, b.defs))
    return true;
  for (const MirVector &x : a.vectors)
    for (const MirVector &y : b.vectors)
      if (((x.defines && (y.defines || y.reads)) || (x.reads && y.defines)) && x.first < y.first + y.registers &&
          y.first < x.first + x.registers)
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

class Ordering {
public:
  Ordering(const std::vector<RunInstruction> &run, const CoreIssue &core);
  std::vector<int> order(RunClock &clock);

private:
  const std::vector<RunInstruction> &run;
  const int n;
  int window = 0;
  std::vector<int> open;                // of each, how many not placed it stays behind
  std::vector<std::vector<int>> behind; // of each, those that stay behind it
};

Ordering::Ordering(const std::vector<RunInstruction> &run, const CoreIssue &core)
    : run(run), n(run.size()), open(n), behind(n) {
  for (const RunInstruction &i : run)
    if (!i.unit && i.of->kind != MirKind::store)
      window = std::max(window, core.width * ((i.of->op->microOps - 1) / core.slots(i.of->kind) + i.latency));
  for (int k = 0; k < n; ++k)
    for (int j = std::max(0, k - window); j < k; ++j)
      if (staysBehind(run[k], run[j])) {
        behind[j].push_back(k);
        ++open[k];
      }
}

std::vector<int> Ordering::order(RunClock &clock) {
  std::vector<int> out;
  std::vector<char> placed(n);
  for (int oldest = 0; (int)out.size() < n;) {
    while (placed[oldest])
      ++oldest;
    int next = -1, at = INT_MAX;
    for (int k = oldest; k < n && k <= oldest + window && at > clock.soonest(); ++k) {
      if (placed[k] || open[k])
        continue;
      if (int start = clock.start(run[k]); start < at) {
        next = k;
        at = start;
      }
    }
    clock.issue(run[next]);
    placed[next] = true;
    for (int later : behind[next])
      --open[later];
    out.push_back(next);
  }
  return out;
}

// Stops the compile unless `run` in `order` does its work: every operand reads what it read, what is left in each
// register is what was, and what stays behind another is behind it.
void prove(const std::vector<RunInstruction> &run, const std::vector<int> &given, const std::vector<int> &order) {
  auto readBy = [&](const std::vector<int> &order) {
    std::vector<std::vector<int>> read(run.size() + 1);
    std::vector<int> maker(kVectors, -1);
    for (int k : order) {
      for (const MirVector &v : run[k].of->vectors)
        if (v.reads)
          read[k].insert(read[k].end(), maker.begin() + v.first, maker.begin() + v.first + v.registers);
      if (const MirVector *result = run[k].result())
        std::fill_n(maker.begin() + result->first, result->registers, k);
    }
    read.back() = maker;
    return read;
  };
  std::vector<char> placed(run.size());
  bool right = order.size() == run.size() && readBy(given) == readBy(order);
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

std::vector<int> orderRun(const std::vector<RunInstruction> &run, const CoreIssue &core, RunClock &clock) {
  std::vector<int> given(run.size());
  std::iota(given.begin(), given.end(), 0);
  RunClock behind = clock, then = clock;
  for (const RunInstruction &i : run)
    behind.issue(i);
  std::vector<int> order = Ordering(run, core).order(then);
  if (then.end() >= behind.end()) {
    clock = std::move(behind);
    return given;
  }
  prove(run, given, order);
  clock = std::move(then);
  return order;
}

} // namespace pytorchsim
