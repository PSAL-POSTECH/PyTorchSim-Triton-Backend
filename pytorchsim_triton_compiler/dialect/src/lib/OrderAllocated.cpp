// What pipeline/codegen/riscv/order_allocated.py says of llc's allocated MIR, done: a function read, its blocks each
// ordered between the instructions that stay, and written.
#include "PyTorchSim/OrderAllocated.h"

#include <algorithm>
#include <optional>
#include <stdexcept>

namespace pytorchsim {
namespace {

using Live = std::vector<char>; // by register

struct Function {
  std::vector<MirBlock> blocks;
  std::vector<std::pair<int, std::vector<std::string_view>>> layout; // (a block's place or -1, the lines before it)
};

// A core register's number, or -1 for another name.
int coreRegister(const std::string &name) {
  int64_t n;
  return name.size() > 1 && name[0] == 'x' && name[1] != '-' && readInteger(std::string_view(name).substr(1), n) ? n : -1;
}

Function readFunction(std::string_view body, MirText &text) {
  Function out;
  for (size_t at = 0; at <= body.size();) {
    std::string_view line = body.substr(at, body.find('\n', at) - at);
    at += line.size() + 1;
    if (startsWith(line, "  bb.") && line.size() > 5 && isDigit(line[5])) {
      size_t end = 5;
      while (end < line.size() && isDigit(line[end]))
        ++end;
      out.layout.push_back({(int)out.blocks.size(), {line}});
      out.blocks.push_back({std::stoi(std::string(line.substr(5, end - 5))), {}, {}, {}});
    } else if (out.blocks.empty()) {
      out.layout.push_back({-1, {line}});
    } else if (startsWith(line, "    liveins:") || startsWith(line, "    successors:")) {
      MirBlock &b = out.blocks.back();
      out.layout.back().second.push_back(line);
      for (size_t k = line.find('$'); k != std::string_view::npos; k = line.find('$', k + 1)) {
        size_t end = k + 1;
        while (end < line.size() && isWord(line[end]))
          ++end;
        if (end == k + 1)
          continue;
        const std::vector<int> &regs = text.covered(line.substr(k + 1, end - k - 1));
        b.liveIns.insert(b.liveIns.end(), regs.begin(), regs.end());
      }
      for (size_t k = line.find("%bb."); k != std::string_view::npos; k = line.find("%bb.", k + 1)) {
        size_t end = k + 4;
        while (end < line.size() && isDigit(line[end]))
          ++end;
        if (end > k + 4)
          b.successors.push_back(std::stoi(std::string(line.substr(k + 4, end - k - 4))));
      }
    } else if (startsWith(line, "    ")) {
      out.blocks.back().instructions.push_back(text.read(line));
    }
  }
  return out;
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
  size_t n = blocks.size();
  std::unordered_map<int, int> at;
  for (size_t b = 0; b < n; ++b)
    at[blocks[b].number] = b;
  std::vector<std::set<int>> reads(n), defs(n);
  for (size_t b = 0; b < n; ++b)
    for (size_t k = blocks[b].instructions.size(); k--;) {
      const MirInstruction &i = blocks[b].instructions[k];
      for (int d : i.defs) {
        reads[b].erase(d);
        defs[b].insert(d);
      }
      for (int u : i.uses)
        if (saved.count(u))
          reads[b].insert(u);
    }
  std::vector<std::set<int>> entering = reads;
  auto behind = [&](size_t b) {
    std::set<int> out;
    for (int s : blocks[b].successors)
      out.insert(entering[at.at(s)].begin(), entering[at.at(s)].end());
    return blocks[b].successors.empty() ? saved : out;
  };
  for (bool changes = true; changes;) {
    changes = false;
    for (size_t b = n; b--;)
      for (int r : behind(b))
        if (!defs[b].count(r))
          changes |= entering[b].insert(r).second;
  }
  std::vector<Live> out(n, Live(registers));
  for (size_t b = 0; b < n; ++b) {
    std::set<int> live = behind(b);
    put(out[b], {live.begin(), live.end()});
    for (int s : blocks[b].successors)
      put(out[b], blocks[at.at(s)].liveIns);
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
  Function f = readFunction(body, text);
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
  std::string out;
  auto line = [&](std::string_view s) { out.append(s).append("\n"); };
  for (auto &[at, head] : f.layout) {
    for (std::string_view s : head)
      line(s);
    if (at < 0)
      continue;
    MirBlock &b = f.blocks[at];
    auto other = remade.find(b.number);
    auto again = other == remade.end() ? std::nullopt : orderer.order(other->second, live[at], made);
    auto given = orderer.order(b.instructions, live[at], {});
    for (const std::string &s : (again && again->second < given->second ? again : given)->first)
      line(s);
    line("");
  }
  if (!out.empty())
    out.pop_back();
  return out;
}

// The name of the last function `s` begins.
std::string lastName(std::string_view s) {
  static const std::string_view kName = "name:";
  for (size_t at = s.rfind(kName); at != std::string_view::npos; at = at ? s.rfind(kName, at - 1) : std::string_view::npos) {
    if (at && s[at - 1] != '\n')
      continue;
    std::string_view line = partition(s.substr(at + kName.size()), "\n").first, name = strip(line);
    if (startsWith(line, " ") && !name.empty())
      return std::string(name.substr(0, name.find_first_of(" \t")));
  }
  throw std::invalid_argument("a function's body with no name before it");
}

} // namespace

std::string orderAllocated(const std::string &mir, int vlen, const CoreIssue &core) {
  static const std::string_view kBody = "body:", kEnd = "\n...";
  std::string out;
  out.reserve(mir.size() + mir.size() / 8);
  std::string_view rest = mir;
  size_t from = 0; // where the next body may start in `rest`
  MirText text(vlen, core.classes);
  for (;;) {
    size_t at = rest.find(kBody, from);
    if (at == std::string_view::npos)
      break;
    size_t end = rest.find_first_not_of(' ', at + kBody.size());
    if ((at && rest[at - 1] != '\n') || end == at + kBody.size() || rest.substr(end, 2) != "|\n") {
      from = at + 1;
      continue;
    }
    std::string name = lastName(rest.substr(0, at));
    out.append(rest.substr(0, at)).append("body:             |\n");
    rest.remove_prefix(end + 2);
    size_t stop = std::min(rest.find(kEnd), rest.size());
    out.append(orderFunction(rest.substr(0, stop), name, text, core));
    rest.remove_prefix(stop);
    from = 0;
  }
  return out.append(rest);
}

} // namespace pytorchsim
