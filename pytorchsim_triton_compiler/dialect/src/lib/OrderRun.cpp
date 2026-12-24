#include "PyTorchSim/OrderRun.h"

#include <algorithm>
#include <functional>
#include <queue>
#include <tuple>
#include <unordered_map>

namespace pytorchsim {
namespace {

struct Edge {
  int to;
  int cycles;
};

// For each instruction, the later ones that may not pass it and the cycles they issue after its first; `waits`: how many
// each waits for. When a unit has a pop's result ready is known to the unit scheduler, not here: a pop stays behind the
// vector work that one put before it, for an earlier place would only hold the core up.
std::vector<std::vector<Edge>> dependences(const std::vector<RunInstruction> &run, int registers,
                                           std::vector<int> &waits) {
  int n = run.size();
  std::vector<std::vector<Edge>> behind(n);
  std::vector<int> cycles(n, -1), met; // of the instruction read: an earlier one -> cycles, the most of what applies
  std::vector<int> work, writer(registers, -1);
  std::vector<std::vector<int>> readers(registers);
  struct Earlier {
    int at;
    int64_t first, bytes;
  };
  std::unordered_map<int, std::vector<Earlier>> stores, loads;
  for (int k = 0; k < n; ++k) {
    const RunInstruction &i = run[k];
    auto after = [&](int j, int c) {
      if (j == k || cycles[j] >= c)
        return;
      if (cycles[j] < 0)
        met.push_back(j);
      cycles[j] = c;
    };
    if (i.pops) { // behind the work since the last pop, which is behind the rest
      for (int j : work)
        after(j, 0);
      work.clear();
    } else if (i.works) {
      work.push_back(k);
    }
    for (int r : i.uses) {
      if (writer[r] >= 0)
        after(writer[r], run[writer[r]].latency);
      readers[r].push_back(k);
    }
    for (int r : i.defs) {
      if (writer[r] >= 0)
        after(writer[r], 1);
      for (int j : readers[r])
        after(j, 0);
      writer[r] = k;
      readers[r].clear();
      if (std::find(i.uses.begin(), i.uses.end(), r) != i.uses.end())
        readers[r].push_back(k);
    }
    for (const RunAccess &a : i.memory) {
      auto behindThose = [&](int object, const std::vector<Earlier> &those) {
        for (const Earlier &e : those)
          if (a.object < 0 || object < 0 || e.bytes < 0 || a.bytes < 0 ||
              (a.first < e.first + e.bytes && e.first < a.first + a.bytes))
            after(e.at, 1);
      };
      for (auto *earlier : {&stores, &loads}) {
        if (earlier == &loads && !a.writes)
          continue;
        if (a.object < 0) {
          for (auto &those : *earlier)
            behindThose(those.first, those.second);
          continue;
        }
        for (int object : {a.object, -1}) {
          auto those = earlier->find(object);
          if (those != earlier->end())
            behindThose(object, those->second);
        }
      }
    }
    for (const RunAccess &a : i.memory)
      (a.writes ? stores : loads)[a.object].push_back({k, a.first, a.bytes});
    waits[k] = met.size();
    for (int j : met) {
      behind[j].push_back({k, cycles[j]});
      cycles[j] = -1;
    }
    met.clear();
  }
  return behind;
}

struct Cycle {
  int all = 0;
  int of[kRunSlots] = {0, 0, 0, 0};

  // The micro-ops of `slot` it still takes.
  int room(int slot, const RunIssue &issue) const {
    int left = issue.width - all;
    if (slot == kValu)
      return std::min(left, issue.valu - of[kValu]);
    if (slot == kLoad || slot == kStore)
      return std::min({left, issue.accesses - of[kLoad] - of[kStore],
                       (slot == kLoad ? issue.loads : issue.stores) - of[slot]});
    return left;
  }
};

template <class T> using Soonest = std::priority_queue<T, std::vector<T>, std::greater<T>>;

} // namespace

int64_t scheduleRun(const std::vector<RunInstruction> &run, int registers, const RunIssue &issue,
                    std::vector<int> &order) {
  int n = run.size();
  std::vector<int> waits(n);
  std::vector<std::vector<Edge>> behind = dependences(run, registers, waits);
  std::vector<int64_t> path(n), readyAt(n, 0);
  for (int j = n - 1; j >= 0; --j) {
    path[j] = run[j].cycles;
    for (const Edge &e : behind[j])
      path[j] = std::max(path[j], path[e.to] + e.cycles);
  }
  Soonest<std::pair<int64_t, int>> pending;
  for (int k = 0; k < n; ++k)
    if (!waits[k])
      pending.push({0, k});
  Soonest<std::pair<int64_t, int>> ready[kRunSlots]; // (-path, position)
  int64_t cycle = 0;
  Cycle used;
  order.clear();
  while ((int)order.size() < n) {
    for (; !pending.empty() && pending.top().first <= cycle; pending.pop()) {
      int k = pending.top().second;
      ready[run[k].slot].push({-path[k], k});
    }
    // one that a cycle takes whole before one it does not
    std::tuple<bool, int64_t, int> best;
    int slot = -1;
    bool any = false;
    for (int s = 0; s < kRunSlots; ++s) {
      if (ready[s].empty())
        continue;
      any = true;
      int left = used.room(s, issue);
      if (left <= 0)
        continue;
      auto [length, k] = ready[s].top();
      std::tuple<bool, int64_t, int> here{run[k].microOps > left, length, k};
      if (slot < 0 || here < best)
        best = here, slot = s;
    }
    if (slot < 0) {
      cycle = any ? cycle + 1 : std::max(cycle + 1, pending.top().first);
      used = Cycle();
      continue;
    }
    int k = std::get<2>(best);
    ready[slot].pop();
    order.push_back(k);
    int64_t first = cycle;
    for (int left = run[k].microOps;;) {
      int taken = std::min(left, used.room(slot, issue));
      used.of[slot] += taken;
      used.all += taken;
      left -= taken;
      if (!left)
        break;
      ++cycle;
      used = Cycle();
    }
    for (const Edge &e : behind[k]) {
      readyAt[e.to] = std::max(readyAt[e.to], e.cycles ? first + e.cycles : cycle);
      if (!--waits[e.to])
        pending.push({readyAt[e.to], e.to});
    }
  }
  return cycle + 1;
}

bool giveRegistersAgain(const std::vector<RunInstruction> &run, const std::vector<int> &pool,
                        const std::vector<char> &made, const std::vector<char> &liveAfter, RunNames &names) {
  // A value in a register, from the instruction that defines it to its last use; `bound` to that register when it comes
  // from before the run or goes on after it.
  struct Range {
    int reg, first, last;
    bool bound;
  };
  int n = run.size(), registers = made.size();
  std::vector<Range> ranges;
  std::vector<int> now(registers, -1), place(registers, -1); // register -> its range so far; its place in the pool
  for (size_t p = 0; p < pool.size(); ++p)
    place[pool[p]] = p;
  auto given = [&](int r) { return place[r] >= 0 || made[r]; };
  auto begin = [&](int r, int first, int last, bool bound) {
    now[r] = ranges.size();
    ranges.push_back({r, first, last, bound});
  };
  std::vector<std::vector<std::pair<int, int>>> defines(n), reads(n); // (register, range)
  for (int k = 0; k < n; ++k) {
    for (int r : run[k].uses) {
      if (!given(r))
        continue;
      if (now[r] < 0)
        begin(r, -1, k, true);
      ranges[now[r]].last = k;
      reads[k].push_back({r, now[r]});
    }
    for (size_t d = 0; d < run[k].defs.size(); ++d) {
      int r = run[k].defs[d];
      if (!given(r) || std::find(run[k].defs.begin(), run[k].defs.begin() + d, r) != run[k].defs.begin() + d)
        continue;
      begin(r, k, k, false);
      defines[k].push_back({r, now[r]});
    }
  }
  for (int r : pool) {
    if (!liveAfter[r])
      continue;
    if (now[r] < 0)
      begin(r, -1, n, true);
    ranges[now[r]].last = n;
    ranges[now[r]].bound = true;
  }
  std::vector<std::vector<std::pair<int, int>>> bound(pool.size());
  for (const Range &g : ranges)
    if (g.bound && place[g.reg] >= 0)
      bound[place[g.reg]].push_back({g.first, g.last});
  for (auto &those : bound)
    std::sort(those.begin(), those.end());
  std::vector<int> held(pool.size(), -2); // where the last range given it ends, in half instructions
  for (Range &g : ranges) {
    if (g.bound)
      continue;
    int best = -1, bestFree = 0;
    for (size_t p = 0; p < pool.size(); ++p) {
      if (held[p] > 2 * g.first || (best >= 0 && held[p] >= bestFree))
        continue; // taken still, or free for less long than the best
      auto next = std::upper_bound(bound[p].begin(), bound[p].end(), std::make_pair(g.first, n + 1));
      int free = held[p];
      if (next != bound[p].begin()) {
        auto before = std::prev(next);
        if (before->first == g.first)
          continue;
        free = std::max(free, 2 * before->second);
      }
      if (free > 2 * g.first || (next != bound[p].end() && next->first < g.last))
        continue;
      if (best < 0 || free < bestFree)
        best = p, bestFree = free;
    }
    if (best < 0)
      return false;
    g.reg = pool[best];
    held[best] = std::max(2 * g.last, 2 * g.first + 1); // a value nothing reads still takes it where it is defined
  }
  names.defs.assign(n, {});
  names.uses.assign(n, {});
  for (int k = 0; k < n; ++k) {
    for (auto [r, g] : defines[k])
      names.defs[k].push_back({r, ranges[g].reg});
    for (auto [r, g] : reads[k])
      names.uses[k].push_back({r, ranges[g].reg});
  }
  return true;
}

} // namespace pytorchsim
