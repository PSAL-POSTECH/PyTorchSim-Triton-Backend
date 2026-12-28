#include "PyTorchSim/OrderRun.h"

#include <algorithm>
#include <functional>
#include <queue>
#include <set>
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
// vector work that one put before it, and behind what gives a unit work, for an earlier place would only hold the core up.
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
      if (int w = writer[r]; w >= 0) { // a unit reads the whole group at once: it waits for the last micro-op's register
        bool whole = i.slot == kUnit && run[w].slot != kVset && run[w].latency;
        after(w, run[w].latency + (whole ? run[w].cycles - 1 : 0));
      }
      readers[r].push_back(k);
    }
    for (int r : i.defs) {
      if (writer[r] >= 0)
        after(writer[r], run[writer[r]].slot == kVset ? std::min(run[writer[r]].latency, 1) : 1);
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

// The core at one cycle of the order. It commits in order: what is done before an earlier instruction is keeps the function
// unit it is in until that one commits, so a vector operation right behind a load holds its slot for as long as the load takes,
// but for the cycles the unit has stages for.
struct Core {
  const RunIssue &issue;
  int64_t cycle = 0, committed = 0, setAt = -1; // the cycle of the last vsetvli: no vector instruction issues behind it there
  int all = 0, of[kRunSlots] = {};
  std::vector<int64_t> until[kRunSlots]; // when each function unit is given back

  explicit Core(const RunIssue &issue) : issue(issue) {
    until[kValu].assign(issue.valu, 0);
    until[kUnit].assign(1, 0);
    until[kOther].assign(issue.scalars, 0);
    until[kVset].assign(issue.vsets, 0);
  }

  // The micro-ops of `slot` the cycle still takes.
  int room(int slot) const {
    int left = issue.vset && setAt == cycle && slot != kOther ? 0 : issue.width - all;
    if (slot == kLoad || slot == kStore)
      return std::min({left, issue.accesses - of[kLoad] - of[kStore], (slot == kLoad ? issue.loads : issue.stores) - of[slot]});
    return std::min<int>(left, std::count_if(until[slot].begin(), until[slot].end(), [&](int64_t t) { return t <= cycle; }));
  }

  void to(int64_t next) {
    cycle = next;
    all = 0;
    std::fill(std::begin(of), std::end(of), 0);
  }

  // Issues the micro-ops of one instruction from this cycle on.
  void take(int slot, int microOps, bool serial, int hold) {
    for (int left = microOps; left > 0;) {
      int now = std::min(left, room(slot));
      if (now <= 0) {
        to(cycle + 1);
        continue;
      }
      if (serial)
        now = 1;
      int stages = slot == kValu ? issue.valuStages : 1;
      committed = std::max(committed, cycle + (slot == kLoad ? issue.load : std::max(hold, stages)));
      int64_t free = slot == kVset && !issue.vset ? cycle + 1 : std::max(cycle + 1, committed - stages + 1);
      if (slot != kLoad && slot != kStore)
        for (int64_t &t : until[slot])
          if (now && t <= cycle)
            t = free, --now, --left, ++all, ++of[slot];
      if (slot == kLoad || slot == kStore)
        of[slot] += now, all += now, left -= now;
      if (slot == kVset)
        setAt = cycle;
      if (serial && left)
        to(cycle + 1);
    }
  }
};

template <class T> using Soonest = std::priority_queue<T, std::vector<T>, std::greater<T>>;

// How far each instruction's issue is from the end of the run: the longest path of cycles behind it (kPath), or its place in a
// list schedule of the run from its end backwards, within the core's slots, which is no shorter: where more is ready than a cycle
// takes, the path alone does not tell which has to go first. That one takes the instruction farthest from the start of the run
// first, by the paths, or by the schedule made last (kBackwardFromStarts).
std::vector<int64_t> distances(const std::vector<RunInstruction> &run, const std::vector<std::vector<Edge>> &behind,
                               const RunIssue &issue, const RunUrgency &urgency) {
  int n = run.size();
  std::vector<int64_t> path(n);
  for (int j = n - 1; j >= 0; --j) {
    path[j] = run[j].cycles;
    for (const Edge &e : behind[j])
      path[j] = std::max(path[j], path[e.to] + e.cycles);
  }
  if (urgency.way == RunUrgency::kPath)
    return path;
  std::vector<std::vector<Edge>> before(n);
  std::vector<int64_t> head(n, 0), far(n, 0), readyAt(n, 0);
  std::vector<int> waits(n);
  for (int j = 0; j < n; ++j) {
    waits[j] = behind[j].size();
    for (const Edge &e : behind[j]) {
      before[e.to].push_back({j, e.cycles});
      head[e.to] = std::max(head[e.to], head[j] + e.cycles);
    }
  }
  if (urgency.way == RunUrgency::kBackwardFromStarts && (int)urgency.starts.size() == n)
    head = urgency.starts;
  std::priority_queue<std::pair<int64_t, int>> ready[kRunSlots]; // (head, position)
  Soonest<std::pair<int64_t, int>> pending;
  for (int j = 0; j < n; ++j)
    if (!waits[j])
      pending.push({0, j});
  int of[kRunSlots] = {}, all = 0, most[kRunSlots];
  most[kValu] = issue.valu, most[kLoad] = issue.loads, most[kStore] = issue.stores, most[kOther] = issue.scalars;
  most[kUnit] = 1;
  // where a vsetvli ends its cycle, nothing of the vector unit issues behind it there
  most[kVset] = issue.vset ? 1 : issue.vsets;
  int64_t cycle = 0;
  for (int done = 0; done < n;) {
    for (; !pending.empty() && pending.top().first <= cycle; pending.pop())
      ready[run[pending.top().second].slot].push({head[pending.top().second], pending.top().second});
    int slot = -1;
    std::pair<int64_t, int> best;
    bool any = false;
    for (int s = 0; s < kRunSlots; ++s) {
      if (ready[s].empty())
        continue;
      any = true;
      int left = std::min(issue.width - all, most[s] - of[s]);
      if (s == kLoad || s == kStore)
        left = std::min(left, issue.accesses - of[kLoad] - of[kStore]);
      if (left > 0 && (slot < 0 || ready[s].top() > best))
        best = ready[s].top(), slot = s;
    }
    if (slot < 0) {
      cycle = any ? cycle + 1 : std::max(cycle + 1, pending.top().first);
      all = 0;
      std::fill(std::begin(of), std::end(of), 0);
      continue;
    }
    int k = best.second;
    ready[slot].pop();
    ++done;
    for (int left = run[k].microOps;;) {
      int room = std::min(issue.width - all, most[slot] - of[slot]);
      if (slot == kLoad || slot == kStore)
        room = std::min(room, issue.accesses - of[kLoad] - of[kStore]);
      int now = std::min(left, std::max(room, 0));
      if (run[k].serial)
        now = std::min(now, 1);
      all += now, of[slot] += now, left -= now;
      if (left <= 0)
        break;
      ++cycle, all = 0;
      std::fill(std::begin(of), std::end(of), 0);
    }
    far[k] = std::max(cycle + 1, path[k]);
    for (const Edge &e : before[k]) {
      readyAt[e.to] = std::max(readyAt[e.to], cycle + e.cycles);
      if (!--waits[e.to])
        pending.push({readyAt[e.to], e.to});
    }
  }
  return far;
}

} // namespace

int64_t scheduleRun(const std::vector<RunInstruction> &run, int registers, const RunIssue &issue, RunUrgency &urgency,
                    std::vector<int> &order) {
  int n = run.size();
  std::vector<int> waits(n);
  std::vector<std::vector<Edge>> behind = dependences(run, registers, waits);
  std::vector<int64_t> path = distances(run, behind, issue, urgency), readyAt(n, 0), starts(n);
  Soonest<std::pair<int64_t, int>> pending;
  for (int k = 0; k < n; ++k)
    if (!waits[k])
      pending.push({0, k});
  Soonest<std::pair<int64_t, int>> ready[kRunSlots]; // (-path, position)
  int64_t cycle = 0;
  Core used(issue);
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
      int left = used.room(s);
      if (left <= 0)
        continue;
      auto [length, k] = ready[s].top();
      std::tuple<bool, int64_t, int> here{run[k].microOps > left, length, k};
      if (slot < 0 || here < best)
        best = here, slot = s;
    }
    if (slot < 0) {
      cycle = any ? cycle + 1 : std::max(cycle + 1, pending.top().first);
      used.to(cycle);
      continue;
    }
    int k = std::get<2>(best);
    ready[slot].pop();
    order.push_back(k);
    int64_t first = starts[k] = cycle;
    used.take(slot, run[k].microOps, run[k].serial, run[k].hold);
    cycle = used.cycle;
    for (const Edge &e : behind[k]) {
      readyAt[e.to] = std::max(readyAt[e.to], e.cycles ? first + e.cycles : cycle);
      if (!--waits[e.to])
        pending.push({readyAt[e.to], e.to});
    }
  }
  urgency.starts = std::move(starts);
  return cycle + 1;
}

int64_t scheduleRegions(const std::vector<RunInstruction> &run, const std::vector<VectorConfig> &needs, const std::vector<int> &region,
                        const std::vector<VectorConfig> &regions, int registers, const RunIssue &issue, RunUrgency &urgency,
                        int sink, bool ownFirst, const VectorConfig &then, std::vector<int> &order, std::vector<VectorConfig> &set) {
  int n = run.size(), R = regions.size();
  std::vector<int> waits(n), of = region;
  std::vector<std::vector<Edge>> behind = dependences(run, registers, waits);
  std::vector<int64_t> path = distances(run, behind, issue, urgency), readyAt(n, 0), starts(n);
  std::vector<VectorConfig> kinds;
  std::vector<int> kind(n);
  for (int k = 0; k < n; ++k) {
    size_t c = 0;
    for (; c < kinds.size(); ++c)
      if (kinds[c].needs == needs[k].needs && (needs[k].needs == VectorConfig::kNothing ||
          (kinds[c].length == needs[k].length && kinds[c].vtype == needs[k].vtype)))
        break;
    if (c == kinds.size())
      kinds.push_back(needs[k]);
    kind[k] = c;
  }
  const int K = kinds.size();
  std::vector<std::vector<char>> fits(R, std::vector<char>(K));
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < K; ++c)
      fits[r][c] = kinds[c].under(regions[r]);
  std::vector<std::set<int>> own(R); // what of each region's is not issued, but for what needs no configuration
  for (int k = 0; k < n; ++k)
    if (needs[k].needs != VectorConfig::kNothing)
      own[of[k]].insert(k);
  std::vector<std::set<std::pair<int64_t, int>>> ready(K * kRunSlots);
  std::set<std::pair<int64_t, int>> pending;
  for (int k = 0; k < n; ++k)
    if (!waits[k])
      pending.insert({0, k});
  std::vector<char> open(K); // runs under what is set now
  VectorConfig now = regions[0];
  int at = 0;
  auto look = [&] {
    for (int c = 0; c < K; ++c)
      open[c] = kinds[c].under(now);
  };
  look();
  order.clear(), set.clear();
  int64_t cycle = 0;
  Core used(issue);
  auto configure = [&](VectorConfig to) {
    to.needs = VectorConfig::kAll;
    set.push_back(now = to);
    order.push_back(-(int)set.size());
    if (issue.vset) {
      cycle += issue.vset + (used.all >= issue.width);
      used.to(cycle);
    } else {
      used.take(kVset, 1, false, 1);
      cycle = used.cycle;
    }
    look();
  };
  for (int done = 0; done < n;) {
    for (; !pending.empty() && pending.begin()->first <= cycle; pending.erase(pending.begin())) {
      int k = pending.begin()->second;
      ready[kind[k] * kRunSlots + run[k].slot].insert({-path[k], k});
    }
    // on to the next region with something of its own, once this one has nothing left
    while (at + 1 < R && own[at].empty()) {
      ++at;
      if (own[at].empty())
        continue;
      bool runs = std::all_of(own[at].begin(), own[at].end(), [&](int k) { return open[kind[k]]; });
      if (!runs)
        configure(regions[at]);
    }
    for (; !pending.empty() && pending.begin()->first <= cycle; pending.erase(pending.begin())) {
      int k = pending.begin()->second;
      ready[kind[k] * kRunSlots + run[k].slot].insert({-path[k], k});
    }
    std::tuple<bool, bool, int64_t, int> best;
    int bucket = -1;
    bool any = false;
    for (int c = 0; c < K; ++c)
      for (int s = 0; s < kRunSlots && open[c]; ++s) {
        auto &those = ready[c * kRunSlots + s];
        if (those.empty())
          continue;
        any = true;
        int left = used.room(s), looked = 0;
        if (left <= 0)
          continue;
        for (auto [length, k] : those) {
          bool mine = !ownFirst || needs[k].needs == VectorConfig::kNothing || of[k] <= at;
          std::tuple<bool, bool, int64_t, int> here{run[k].microOps > left, !mine, length, k};
          if (bucket < 0 || here < best)
            best = here, bucket = c * kRunSlots + s;
          if (mine || ++looked > 24)
            break;
        }
      }
    if (bucket < 0) {
      // the region's own that are far from ready go to a later region that runs them
      if (sink >= 0 && !own[at].empty() && !any) {
        int64_t soonest = INT64_MAX;
        for (int k : own[at])
          if (!waits[k])
            soonest = std::min(soonest, readyAt[k]);
        if (soonest > cycle + sink) {
          std::vector<std::pair<int, int>> to;
          for (int k : own[at]) {
            int r = at + 1;
            while (r < R && r < at + 12 && (own[r].empty() || !fits[r][kind[k]]))
              ++r;
            if (r == R || r == at + 12)
              break;
            to.push_back({k, r});
          }
          if (to.size() == own[at].size()) {
            for (auto [k, r] : to)
              own[at].erase(k), own[r].insert(k), of[k] = r;
            continue;
          }
        }
      }
      if (!any && pending.empty()) { // only what another configuration runs
        int other = -1;
        for (int c = 0; c < K; ++c)
          for (int s = 0; s < kRunSlots; ++s)
            if (auto &those = ready[c * kRunSlots + s]; !those.empty() && (other < 0 || those.begin()->first < -path[other]))
              other = those.begin()->second;
        if (other < 0)
          return INT64_MAX;
        VectorConfig to = needs[other];
        if (to.vtype & 0x40)
          to.vtype &= ~0x80;
        configure(to);
        continue;
      }
      cycle = any || pending.empty() ? cycle + 1 : std::max(cycle + 1, pending.begin()->first);
      used.to(cycle);
      continue;
    }
    int k = std::get<3>(best), slot = run[k].slot;
    ready[bucket].erase({-path[k], k});
    if (needs[k].needs != VectorConfig::kNothing)
      own[of[k]].erase(k);
    order.push_back(k);
    ++done;
    int64_t first = starts[k] = cycle;
    used.take(slot, run[k].microOps, run[k].serial, run[k].hold);
    cycle = used.cycle;
    for (const Edge &e : behind[k]) {
      readyAt[e.to] = std::max(readyAt[e.to], e.cycles ? first + e.cycles : cycle);
      if (!--waits[e.to])
        pending.insert({readyAt[e.to], e.to});
    }
  }
  if (!then.under(now))
    configure(then);
  urgency.starts = std::move(starts);
  return cycle + 1;
}

bool giveRegistersAgain(const std::vector<RunInstruction> &run, const std::vector<int> &pool,
                        const std::vector<char> &made, const std::vector<char> &liveAfter, RunNames &names,
                        std::set<int> *without) {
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
  bool found = true;
  std::vector<std::pair<int, int>> standing; // values made that were given a register: (last use, name)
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
    if (best < 0) {
      if (!without)
        return false;
      found = false;
      // the value made here, or those made that stand where this one would: their readers take what the run had
      if (made[g.reg])
        without->insert(g.reg);
      else {
        size_t had = without->size();
        for (const auto &[last, r] : standing)
          if (last >= g.first)
            without->insert(r);
        for (const bool near : {true, false}) // those made while it is live, or else any
          if (without->size() == had)
            for (const Range &m : ranges)
              if (!m.bound && m.reg < registers && made[m.reg] && (!near || (m.first <= g.last && g.first <= m.last)))
                without->insert(m.reg);
      }
      continue;
    }
    int was = g.reg;
    if (without && made[was]) {
      standing.erase(std::remove_if(standing.begin(), standing.end(), [&](auto &s) { return s.first < g.first; }),
                     standing.end());
      standing.push_back({g.last, was});
    }
    g.reg = pool[best];
    held[best] = std::max(2 * g.last, 2 * g.first + 1); // a value nothing reads still takes it where it is defined
  }
  if (!found)
    return false;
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
