// giveGroupsAgain (OrderAllocated.h).
#include "PyTorchSim/OrderAllocated.h"

#include <algorithm>
#include <set>
#include <tuple>

namespace pytorchsim {
namespace {

struct GroupMover {
  MirText &text;
  int reach;
  struct Span {
    int reg, first, last;
  };
  struct Value {
    std::vector<Span> spans;
    int size = 1; // registers of the widest group that names it
    bool bound = false;
    int shift = 0;
  };
  std::vector<int> parent;
  std::vector<Value> values;

  int root(int v) {
    while (parent[v] != v)
      v = parent[v] = parent[parent[v]];
    return v;
  }
  int fresh() {
    parent.push_back(parent.size());
    values.emplace_back();
    return parent.size() - 1;
  }
  int join(int a, int b) {
    a = root(a), b = root(b);
    if (a == b)
      return a;
    parent[b] = a;
    values[a].spans.insert(values[a].spans.end(), values[b].spans.begin(), values[b].spans.end());
    values[a].size = std::max(values[a].size, values[b].size);
    values[a].bound |= values[b].bound;
    values[b].spans.clear();
    return a;
  }

  struct Mention {
    size_t at, length; // of the name in the text
    int first, size, value;
  };

  static bool vectorName(std::string_view n, int &first, int &size) {
    if (n.size() < 2 || n[0] != 'v' || !isDigit(n[1]))
      return false;
    size_t k = 1;
    first = 0;
    while (k < n.size() && isDigit(n[k]))
      first = first * 10 + (n[k++] - '0');
    size = 1;
    if (k == n.size())
      return true;
    if (n[k] != 'm' || k + 2 != n.size())
      return false;
    size = n[k + 1] - '0';
    return true;
  }

  void operator()(std::vector<MirInstruction> &run, const std::vector<char> &after) {
    int n = run.size();
    std::vector<std::vector<Mention>> mentions(n);
    struct Held {
      int value = -1, span = -1; // the value a register holds, and its first and last instruction so far
      int first = 0, last = 0;
    } now[32];
    auto close = [&](int r) {
      if (now[r].value >= 0)
        values[root(now[r].value)].spans.push_back({r, now[r].first, now[r].last});
      now[r].value = -1;
    };
    for (int k = 0; k < n; ++k) {
      std::string_view body = partition(run[k].text, " :: ").first;
      size_t left = body.find(" = ");
      std::vector<Mention> defs, undefs;
      MirRegister r;
      bool tied = false;
      int operand = 0;
      for (size_t from = 0; nextRegister(body, from, r); from = r.dollar + 1 + r.name.size()) {
        Mention m{r.dollar + 1, r.name.size(), 0, 1, -1};
        if (!vectorName(r.name, m.first, m.size))
          continue;
        if ((left != std::string_view::npos && r.start < left) || holds(r.flags, "implicit-def")) {
          defs.push_back(m);
          continue;
        }
        bool isFirst = !operand++;
        if (holds(r.flags, "undef")) {
          undefs.push_back(m);
          continue;
        }
        int v = -1;
        for (int q = m.first; q < m.first + m.size; ++q) {
          if (now[q].value < 0) { // from before the run
            now[q] = {fresh(), -1, -1, k};
            values[now[q].value].bound = true;
          }
          now[q].last = k;
          v = v < 0 ? root(now[q].value) : join(v, now[q].value);
        }
        values[v].size = std::max(values[v].size, m.size);
        values[v].bound |= m.first == 0 && m.size == 1;
        m.value = v;
        mentions[k].push_back(m);
        tied |= isFirst && !defs.empty() && defs[0].first == m.first && defs[0].size == m.size;
      }
      for (Mention &m : defs) {
        int v = tied && &m == &defs[0] ? root(now[m.first].value) : fresh();
        for (int q = m.first; q < m.first + m.size; ++q) {
          if (tied && &m == &defs[0])
            continue;
          close(q);
          now[q] = {v, -1, k, k};
        }
        v = root(v);
        values[v].size = std::max(values[v].size, m.size);
        values[v].bound |= m.first == 0 && m.size == 1;
        m.value = v;
        mentions[k].push_back(m);
      }
      for (Mention &m : undefs) // tied to the result, or nothing's
        for (const Mention &d : defs)
          if (d.first == m.first && d.size == m.size) {
            m.value = d.value;
            mentions[k].push_back(m);
            break;
          }
    }
    for (int r = 0; r < 32; ++r) {
      int reg = text.registers.find("v" + std::to_string(r));
      if (now[r].value >= 0 && reg >= 0 && after[reg]) {
        values[root(now[r].value)].bound = true;
        now[r].last = n;
      }
      close(r);
      if (reg >= 0 && after[reg]) { // held behind the run, whether or not the run names it
        int v = fresh();
        values[v].bound = true;
        values[v].spans.push_back({r, n, n});
      }
    }
    std::set<std::tuple<int, int, int>> held[32]; // (first, last, value)
    for (size_t v = 0; v < values.size(); ++v)
      for (const Span &s : values[v].spans)
        held[s.reg].insert({s.first, s.last, (int)v});
    for (std::set<std::tuple<int, int, int>> &h : held) // one the run does not name is not known to be free
      if (std::none_of(h.begin(), h.end(), [&](const auto &v) { return std::get<0>(v) < n; }))
        h.insert({-1, n, -1});
    std::vector<int> order;
    for (size_t v = 0; v < values.size(); ++v)
      if (!values[v].bound && !values[v].spans.empty())
        order.push_back(v);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      auto first = [&](int v) {
        int f = INT32_MAX;
        for (const Span &s : values[v].spans)
          f = std::min(f, s.first);
        return f;
      };
      return std::make_pair(first(a), a) < std::make_pair(first(b), b);
    });
    // the distances to the values before and after, or -1 where another holds a register at the same time
    auto room = [&](const Value &v, int shift) -> int64_t {
      int before = reach, behind = reach;
      for (const Span &s : v.spans) {
        const auto &h = held[s.reg + shift];
        auto next = h.lower_bound({s.first, INT32_MIN, INT32_MIN});
        if (next != h.end()) {
          if (std::get<0>(*next) <= s.last)
            return -1;
          behind = std::min(behind, std::get<0>(*next) - s.last);
        }
        if (next != h.begin()) {
          auto prev = std::prev(next);
          if (std::get<1>(*prev) >= s.first)
            return -1;
          before = std::min(before, s.first - std::get<1>(*prev));
        }
      }
      return (int64_t)std::min(before, behind) * 4 + before + behind;
    };
    for (int sweep = 0; sweep < 3; ++sweep)
      for (int id : order) {
        Value &v = values[id];
        for (const Span &s : v.spans)
          held[s.reg + v.shift].erase({s.first, s.last, id});
        int base = 32, best = v.shift;
        for (const Span &s : v.spans)
          base = std::min(base, s.reg);
        base -= base % v.size;
        int64_t most = room(v, v.shift);
        for (int to = 0; to + v.size <= 32; to += v.size) {
          int64_t here = room(v, to - base);
          if (here > most)
            most = here, best = to - base;
        }
        v.shift = best;
        for (const Span &s : v.spans)
          held[s.reg + v.shift].insert({s.first, s.last, id});
      }
    for (int k = 0; k < n; ++k) {
      std::sort(mentions[k].begin(), mentions[k].end(), [](const Mention &a, const Mention &b) { return a.at < b.at; });
      std::string out;
      size_t done = 0;
      const std::string &in = run[k].text;
      for (const Mention &m : mentions[k]) {
        int shift = values[root(m.value)].shift;
        if (!shift)
          continue;
        out.append(in, done, m.at - done).append("v" + std::to_string(m.first + shift));
        if (m.size > 1)
          out.append("m" + std::to_string(m.size));
        done = m.at + m.length;
      }
      if (!done)
        continue;
      out.append(in, done, std::string::npos);
      run[k] = text.read(out);
    }
  }
};

} // namespace

void giveGroupsAgain(std::vector<MirInstruction> &run, const std::vector<char> &liveAfter, MirText &text, int reach) {
  GroupMover{text, reach, {}, {}}(run, liveAfter);
}

} // namespace pytorchsim
