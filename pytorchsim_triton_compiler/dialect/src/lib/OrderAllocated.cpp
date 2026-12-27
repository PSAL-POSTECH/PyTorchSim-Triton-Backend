// What pipeline/codegen/riscv/order_allocated.py says of llc's allocated MIR, done: a function read, its blocks each
// ordered between the instructions that stay, and written.
#include "PyTorchSim/OrderAllocated.h"

#include <algorithm>
#include <optional>

namespace pytorchsim {
namespace {

using Live = std::vector<char>; // by register

// A core register's number, or -1 for another name.
int coreRegister(const std::string &name) {
  int64_t n;
  return name.size() > 1 && name[0] == 'x' && name[1] != '-' && readInteger(std::string_view(name).substr(1), n) ? n : -1;
}

void put(Live &live, const std::vector<int> &regs, char is = 1) {
  for (int r : regs) {
    if (r >= (int)live.size())
      live.resize(r + 1);
    live[r] = is;
  }
}

// For each block, the registers live at its end: its successors' live-ins and, of the registers `saved` a prologue
// saves, those the rest of the function reads. A caller reads them all, so each is live to a return from where it is
// read back -- or throughout, on a path the prologue is not on (llc saves only where it must).
std::vector<Live> liveOut(const std::vector<MirBlock> &blocks, const std::set<int> &saved, int registers) {
  std::unordered_map<int, const MirBlock *> at;
  for (const MirBlock &b : blocks)
    at[b.number] = &b;
  std::vector<Live> out;
  for (const std::set<int> &live : readBehind(blocks, saved, saved)) {
    const MirBlock &b = blocks[out.size()];
    out.emplace_back(registers);
    put(out.back(), {live.begin(), live.end()});
    for (int s : b.successors)
      put(out.back(), at.at(s)->liveIns);
  }
  return out;
}

// The orderer of one function's blocks.
struct Orderer {
  MirText &text;
  const CoreIssue &core;
  std::vector<int> pool; // the scalar registers a value may be put in, by name

  // The cycles the micro-ops of `i` take to issue.
  int cycles(const MirInstruction &i) const {
    int rate = i.kind == MirKind::valu    ? core.slots.valu
               : i.kind == MirKind::load  ? core.slots.loads
               : i.kind == MirKind::store ? core.slots.stores
                                          : core.slots.width;
    return (i.op->microOps + rate - 1) / rate;
  }

  int latency(const MirInstruction &i) const {
    switch (i.kind) {
    case MirKind::valu:
      return i.op->classCycles + (i.op->late ? cycles(i) - 1 : 0);
    case MirKind::other:
      return i.op->microOps ? i.op->classCycles : 0;
    case MirKind::load:
      return core.load;
    case MirKind::vset:
      return core.vset;
    case MirKind::store:
      break;
    }
    return 1;
  }

  // Whether it is vector work of the program's: not a spill, a reload or an address llc added.
  bool works(const MirInstruction &i) const {
    if (i.kind == MirKind::vset || i.kind == MirKind::other)
      return false;
    return std::none_of(i.memory.begin(), i.memory.end(), [&](const MirAccess &a) {
      return a.object >= 0 &&
             (startsWith(text.objects[a.object], "%stack.") || endsWith(text.objects[a.object], ".vspill"));
    });
  }

  std::vector<RunInstruction> asRun(const std::vector<MirInstruction> &run) const {
    std::vector<RunInstruction> out;
    out.reserve(run.size());
    for (const MirInstruction &i : run) {
      RunInstruction r;
      r.defs = i.defs;
      r.uses = i.uses;
      for (const MirAccess &a : i.memory)
        r.memory.push_back({a.writes, a.object, a.first, a.bytes});
      r.slot = i.kind == MirKind::valu ? kValu : i.kind == MirKind::load ? kLoad : i.kind == MirKind::store ? kStore : kOther;
      r.microOps = i.op->microOps;
      r.latency = latency(i);
      r.cycles = cycles(i);
      r.pops = i.op->pops;
      r.works = works(i);
      out.push_back(std::move(r));
    }
    return out;
  }

  // Each value of `run` in a scalar register of the pool put in the one of them free for all of its range that has been
  // free the longest (giveRegistersAgain). False when a value made again finds none; when another does, `run` is as it
  // was.
  bool giveAgain(std::vector<MirInstruction> &run, const Live &after, const std::set<int> &made) {
    std::vector<char> mine(text.registers.size());
    bool any = false;
    for (const MirInstruction &i : run)
      for (int d : i.defs)
        if (made.count(d))
          mine[d] = any = true;
    RunNames names;
    if (!giveRegistersAgain(asRun(run), pool, mine, after, names))
      return !any;
    for (size_t k = 0; k < run.size(); ++k)
      text.rename(run[k], names.defs[k], names.uses[k]);
    return true;
  }

  // The lines of a block's instructions, ordered between those that stay, `live` the registers live after them, and the
  // cycles the runs between them take; none when a value of rematerialize finds no register.
  std::optional<std::pair<std::vector<std::string>, int64_t>> order(std::vector<MirInstruction> &ins, Live live,
                                                                    const std::set<int> &made) {
    live.resize(text.registers.size());
    std::vector<Live> after; // each run, the last first
    for (size_t k = ins.size(); k--;) {
      if (!ins[k].stays && (k + 1 == ins.size() || ins[k + 1].stays))
        after.push_back(live);
      put(live, ins[k].defs, 0);
      put(live, ins[k].uses);
    }
    std::vector<std::string> out;
    int64_t cycles = 0;
    for (size_t k = 0; k < ins.size();) {
      if (ins[k].stays) {
        out.push_back(std::move(ins[k++].text));
        continue;
      }
      std::vector<MirInstruction> run;
      for (; k < ins.size() && !ins[k].stays; ++k)
        run.push_back(std::move(ins[k]));
      if (!giveAgain(run, after.back(), made))
        return std::nullopt;
      after.pop_back();
      std::vector<int> placed;
      cycles += scheduleRun(asRun(run), text.registers.size(), core.slots, placed);
      for (int j : placed)
        out.push_back(std::move(run[j].text));
    }
    return std::make_pair(std::move(out), cycles);
  }
};

// Whether a prologue saves a register of the caller's here.
bool saves(const MirInstruction &i) {
  return startsWith(strip(i.text), "frame-setup SD ");
}

// The lines of one function's body, each block ordered. A block rematerialize changes is ordered both ways, and is as llc
// allocated it unless that takes longer.
std::string orderFunction(std::string_view body, const std::string &name, MirText &text, const CoreIssue &core) {
  MirFunction f = readFunction(body, text);
  std::set<int> saved, pointers, made;
  int stack = text.registers("x2");
  for (const MirBlock &b : f.blocks)
    for (const MirInstruction &i : b.instructions) {
      if (saves(i))
        saved.insert(i.uses.begin(), i.uses.end());
      // a frame or base pointer: made of the stack pointer, and in no register llc may choose again
      if (i.memory.empty() && std::find(i.uses.begin(), i.uses.end(), stack) != i.uses.end() &&
          !holds(partition(i.text, " = ").first, "renamable"))
        pointers.insert(i.defs.begin(), i.defs.end());
    }
  saved.erase(stack);
  std::set<std::string> pool; // what the caller keeps no value in, and what is saved
  for (int r : {5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31})
    pool.insert("x" + std::to_string(r));
  for (int r : saved)
    if (!pointers.count(r) && coreRegister(text.registers[r]) >= 0)
      pool.insert(text.registers[r]);
  pool.erase("x1");
  Orderer orderer{text, core, {}};
  for (const std::string &r : pool)
    orderer.pool.push_back(text.registers(r));
  std::map<int, std::vector<MirInstruction>> remade = rematerialize(text, f.blocks, name, made);
  std::vector<Live> live = liveOut(f.blocks, saved, text.registers.size());
  return writeFunction(f, [&](int at) {
    MirBlock &b = f.blocks[at];
    auto other = remade.find(b.number);
    auto again = other == remade.end() ? std::nullopt : orderer.order(other->second, live[at], made);
    auto given = orderer.order(b.instructions, live[at], {});
    return (again && again->second < given->second ? again : given)->first;
  });
}

} // namespace

std::string orderAllocated(const std::string &mir, int vlen, const CoreIssue &core) {
  MirText text(vlen, core.classes);
  return withBodies(mir, [&](std::string_view body, const std::string &name) {
    return orderFunction(body, name, text, core);
  });
}

} // namespace pytorchsim
