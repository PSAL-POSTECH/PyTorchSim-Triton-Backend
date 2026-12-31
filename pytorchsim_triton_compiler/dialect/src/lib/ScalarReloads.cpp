// The scalars llc spilled, loaded back as long before their first reader as the load takes, and the constants and
// addresses it makes again, each instruction of one as long before the next as its result takes.
#include "PyTorchSim/OrderAllocated.h"

#include <algorithm>
#include <map>
#include <set>

namespace pytorchsim {

namespace {

bool isBarrier(const MirInstruction &i) {
  return i.op->calls || i.op->name == "INLINEASM" || holds(i.text, "%bb.") || holds(i.text, "frame-setup") ||
         holds(i.text, "frame-destroy");
}

bool touches(const MirInstruction &i, int r) {
  return std::find(i.defs.begin(), i.defs.end(), r) != i.defs.end() ||
         std::find(i.uses.begin(), i.uses.end(), r) != i.uses.end();
}

class Block {
public:
  Block(MirText &text, std::vector<MirInstruction> &block, const std::set<int> &behind, const std::vector<int> &all,
        const std::set<int> &slots, const CoreIssue &core)
      : text(text), block(block), behind(behind), all(all), slots(slots), core(core) {}

  void advance() {
    waits();
    for (size_t at = 0; at < block.size(); ++at)
      if (early[at] > 0)
        advance(at);
  }

private:
  bool isReload(const MirInstruction &i) const {
    return i.op->name == "LD" && i.defs.size() == 1 && i.memory.size() == 1 && i.memory[0].plain &&
           slots.count(i.memory[0].object) && !isBarrier(i);
  }

  bool makesScalar(const MirInstruction &i) const {
    return i.op->makesScalar && i.defs.size() == 1 && i.memory.empty() && i.vectors.empty() && !isBarrier(i);
  }

  // What the core issues in a cycle, counted.
  struct Issued {
    int microOps = 0, scalars = 0, memory = 0;
    void add(const MirInstruction &i) {
      microOps += i.op->microOps;
      scalars += i.vectors.empty() && !i.offset;
      memory += i.vectors.empty() && !i.memory.empty();
    }
    int cycles(const CoreIssue &core) const {
      return std::max({microOps / core.width, core.scalars ? scalars / core.scalars : 0,
                       core.scalarMemory ? memory / core.scalarMemory : 0});
    }
  };

  // Sets `early`: the cycles each instruction that may move is to be issued sooner, for its first reader not to wait.
  void waits() {
    early.assign(block.size(), 0);
    std::map<int, size_t> reader;
    for (size_t at = block.size(); at--;) {
      const MirInstruction &i = block[at];
      int latency = isReload(i) ? core.scalarLoadToUse : makesScalar(i) ? 1 : 0;
      auto next = latency ? reader.find(i.defs[0]) : reader.end();
      if (next != reader.end()) {
        Issued between;
        int wait = latency + early[next->second];
        for (size_t k = at + 1; k < next->second && between.cycles(core) < wait; ++k)
          between.add(block[k]);
        early[at] = std::max(0, wait - between.cycles(core));
      }
      for (int d : i.defs)
        reader.erase(d);
      for (int u : i.uses)
        reader[u] = at;
    }
  }

  void advance(size_t at) {
    const MirInstruction &reload = block[at];
    int own = reload.defs[0], slot = reload.memory.empty() ? -1 : reload.memory[0].object;
    size_t first = at;
    std::map<int, size_t> free;
    Issued passed;
    for (; first && passed.cycles(core) < early[at]; --first) {
      const MirInstruction &i = block[first - 1];
      auto makesAddress = [&](int d) { return std::count(reload.uses.begin(), reload.uses.end(), d) > 0; };
      if (isBarrier(i) || std::any_of(i.defs.begin(), i.defs.end(), makesAddress) ||
          std::any_of(i.memory.begin(), i.memory.end(),
                      [&](const MirAccess &a) { return slot >= 0 && a.writes && a.object == slot; }))
        break;
      for (const std::vector<int> *some : {&i.defs, &i.uses})
        for (int r : *some)
          free.emplace(r, first);
      passed.add(i);
    }
    auto from = [&](int r) {
      auto got = free.find(r);
      return got == free.end() ? first : got->second;
    };
    int best = own;
    size_t last = at;
    if (from(own) > first && (last = lastReader(at, own)) > at)
      for (int r : all)
        if (from(r) < from(best) && isFree(r, at, last))
          best = r;
    size_t to = from(best);
    if (best != own) {
      MirRegister r;
      nextRegister(block[at].text, 0, r);
      block[at].text.replace(r.at, r.name.size(), text.registers[best]);
      block[at].defs[0] = best;
      for (size_t k = at + 1; k <= last; ++k)
        text.rename(block[k], {{own, best}});
    }
    if (to == at)
      return;
    for (size_t k; (k = block[at].text.find("killed ")) != std::string::npos;)
      block[at].text.erase(k, 7);
    std::rotate(block.begin() + to, block.begin() + at, block.begin() + at + 1);
    std::rotate(early.begin() + to, early.begin() + at, early.begin() + at + 1);
  }

  // The last reader of what `at` puts in `r`; `at` when it is not known, or is one no register can be changed in.
  size_t lastReader(size_t at, int r) const {
    size_t last = at;
    for (size_t k = at + 1; k < block.size(); ++k) {
      const MirInstruction &i = block[k];
      if (std::find(i.uses.begin(), i.uses.end(), r) != i.uses.end()) {
        if (isBarrier(i) || holds(i.text, "implicit $" + text.registers[r]) || holds(i.text, "tied-def"))
          return at;
        last = k;
      }
      if (i.op->calls)
        return at;
      if (std::find(i.defs.begin(), i.defs.end(), r) != i.defs.end())
        return last;
    }
    return behind.count(r) ? at : last;
  }

  // Whether nothing from `at` to `last` touches `r`, and nothing behind them reads what it holds there.
  bool isFree(int r, size_t at, size_t last) const {
    for (size_t k = at; k < block.size(); ++k) {
      const MirInstruction &i = block[k];
      if (!touches(i, r) && !(k > last && i.op->calls))
        continue;
      return k > last && !i.op->calls && std::find(i.uses.begin(), i.uses.end(), r) == i.uses.end();
    }
    return !behind.count(r);
  }

  MirText &text;
  std::vector<MirInstruction> &block;
  const std::set<int> &behind;
  const std::vector<int> &all;
  const std::set<int> &slots;
  const CoreIssue &core;
  std::vector<int> early;
};

// The stack objects the text `before` a function's body lists as spill slots.
std::set<int> spillSlots(std::string_view before, MirText &text) {
  static const std::string_view kEntry = "- { id: ";
  std::set<int> out;
  std::string_view listed = partition(before, "\nstack:").second;
  for (size_t at = listed.find(kEntry); at != std::string_view::npos; at = listed.find(kEntry, at + 1)) {
    std::string_view entry = partition(listed.substr(at + kEntry.size()), "}").first;
    if (holds(entry, "type: spill-slot"))
      out.insert(text.objects("%stack." + std::string(partition(entry, ",").first)));
  }
  return out;
}

}

std::string advanceReloads(const std::string &mir, int vlen, const CoreIssue &core) {
  static const std::string_view kReserved[] = {"x2", "x3", "x4"};
  MirText text(vlen, {});
  return withFunctions(mir, [&](std::string_view before, std::string_view body, const std::string &) {
    MirFunction f = readFunction(before, body, text);
    std::set<int> slots = spillSlots(before, text), all;
    std::vector<std::set<int>> behind =
        readBehind(f.blocks, [](const MirInstruction &i, std::vector<int> &writes, std::vector<int> &reads) {
          writes = i.defs;
          reads = i.uses;
        });
    for (const MirBlock &b : f.blocks)
      for (const MirInstruction &i : b.instructions)
        for (int d : i.defs) {
          std::string_view name = text.registers[d];
          if (name[0] == 'x' && std::find(std::begin(kReserved), std::end(kReserved), name) == std::end(kReserved))
            all.insert(d);
        }
    std::vector<int> any(all.begin(), all.end());
    for (size_t b = 0; b < f.blocks.size(); ++b)
      Block(text, f.blocks[b].instructions, behind[b], any, slots, core).advance();
    return std::make_pair(std::string(before), writeFunction(f));
  });
}

}
