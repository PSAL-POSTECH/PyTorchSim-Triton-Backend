// What pipeline/codegen/riscv/order_allocated.py says of llc's allocated MIR, done: a function read, its blocks each
// ordered between the instructions that stay, and written.
#include "PyTorchSim/OrderAllocated.h"

#include <algorithm>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <stdexcept>
#include <tuple>

namespace pytorchsim {
namespace {

using Live = std::vector<char>; // by register

const std::string kUnitCommand = "PseudoSF_VC_";
const int kPopAdds = 8; // a matrix unit's pop that adds the next unit's rows (to_vcix.py, ADD)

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
  bool anew;             // whether the vsetvlis are placed anew, with the run, and not kept where llc has them
  std::vector<int> pool; // the scalar registers a value may be put in, by name
  int spare = -1;        // the return address's register, of a function whose prologue saves it: free but where it is named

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
      return core.slots.loadUse;
    case MirKind::vset:
      return core.slots.vset;
    case MirKind::store:
      break;
    }
    return 1;
  }

  // Whether it is vector work of the program's, or gives a unit some: not a spill, a reload or an address llc added.
  bool works(const MirInstruction &i) const {
    if (commandsUnit(i))
      return !i.op->pops;
    if (i.kind == MirKind::vset || i.kind == MirKind::other)
      return false;
    return std::none_of(i.memory.begin(), i.memory.end(), [&](const MirAccess &a) {
      return a.object >= 0 &&
             (startsWith(text.objects[a.object], "%stack.") || endsWith(text.objects[a.object], ".vspill"));
    });
  }

  // The unit an instruction of theirs drives, by its form, opcode and the field that numbers the units of a kind (the encodings
  // of generic_sched/units): a matrix unit, the unit of transcendentals, a cross-lane unit, in this order. Each keeps the order of
  // its own instructions alone. -1: it may be of any.
  int unitOf(const std::string &text) const {
    size_t k = text.find(kUnitCommand);
    if (k == std::string::npos)
      return -1;
    k += kUnitCommand.size();
    bool pops = text.compare(k, 2, "V_") == 0;
    if (pops)
      k += 2;
    std::string form = text.substr(k, text.find('_', k) - k);
    size_t at = text.find(' ', k);
    size_t second = text.find(',', at), third = text.find(',', second + 1);
    int opcode = atoi(text.c_str() + at + 1), field = atoi(text.c_str() + second + 2);
    bool pushes = form == "IV" && !pops, takes = form == "I" && pops;
    if (takes && opcode == 2 && (atoi(text.c_str() + third + 2) & kPopAdds)) // of its matrix unit and the next
      return -1;
    if ((pushes && opcode < 3) || (takes && opcode == 2))
      return field < core.units.matrix ? field : -1;
    if (opcode == 3 && ((form == "VV" && !pops) || (form == "X" && pops)))
      return core.units.matrix;
    if ((pushes && opcode == 3) || (takes && opcode == 1)) // a push's field also says whether it closes its tile
      return (field & 15) < core.units.crossLane ? core.units.matrix + 1 + (field & 15) : -1;
    return -1;
  }

  static bool commandsUnit(const MirInstruction &i) { return startsWith(i.op->name, kUnitCommand); }

  static RunSlot slotOf(const MirInstruction &i) {
    switch (i.kind) {
    case MirKind::valu:
      return kValu;
    case MirKind::load:
      return kLoad;
    case MirKind::store:
      return kStore;
    case MirKind::vset:
      return kVset;
    default:
      return commandsUnit(i) ? kUnit : kOther;
    }
  }

  std::vector<RunInstruction> asRun(const std::vector<MirInstruction> &run) const {
    const int state = text.registers("sf_vcix_state");
    std::vector<int> each; // the state of each unit, where the machine numbers them
    if (core.units.matrix)
      for (int u = 0; u < core.units.matrix + 1 + core.units.crossLane; ++u)
        each.push_back(text.registers("unit." + std::to_string(u)));
    std::vector<RunInstruction> out;
    out.reserve(run.size());
    for (const MirInstruction &i : run) {
      RunInstruction r;
      r.defs = i.defs;
      r.uses = i.uses;
      for (const MirAccess &a : i.memory)
        r.memory.push_back({a.writes, a.object, a.first, a.bytes});
      r.slot = slotOf(i);
      r.microOps = i.op->microOps;
      r.latency = latency(i);
      r.cycles = cycles(i);
      r.pops = i.op->pops;
      if (i.op->pops && unitOf(i.text) > core.units.matrix) // done when the unit's last byte is out
        r.hold = r.latency = core.units.crossLaneRegister * std::max(1, atoi(i.text.c_str() + i.text.rfind("_M", i.text.find(' ')) + 2));
      r.works = works(i);
      r.serial = i.op->name.find("RED") != std::string::npos && i.kind == MirKind::valu;
      if (r.serial)
        r.cycles = r.latency = i.op->microOps;
      if (!each.empty())
        for (std::vector<int> *regs : {&r.defs, &r.uses})
          if (auto of = std::find(regs->begin(), regs->end(), state); of != regs->end()) {
            regs->erase(of);
            if (int u = unitOf(i.text); u >= 0)
              regs->push_back(each[u]);
            else
              regs->insert(regs->end(), each.begin(), each.end());
          }
      out.push_back(std::move(r));
    }
    return out;
  }

  // Each value of `run` in a scalar register of the pool put in the one of them free for all of its range that has been
  // free the longest (giveRegistersAgain). False when a value made again finds none; when another does, `run` is as it
  // was.
  bool giveAgain(std::vector<MirInstruction> &run, const Live &after, const std::set<int> &made,
                 std::set<int> *without = nullptr) {
    std::vector<char> mine(text.registers.size());
    bool any = false;
    for (const MirInstruction &i : run)
      for (int d : i.defs)
        if (made.count(d))
          mine[d] = any = true;
    RunNames names;
    if (!giveRegistersAgain(asRun(run), pool, mine, after, names, without))
      return !any;
    for (size_t k = 0; k < run.size(); ++k)
      text.rename(run[k], names.defs[k], names.uses[k]);
    return true;
  }

  // The values made again that find no register in `ins`, or keep one that llc allocated from finding one.
  void findRegisters(const std::vector<MirInstruction> &ins, Live live, const std::set<int> &made, std::set<int> &without) {
    live.resize(text.registers.size());
    for (size_t end = ins.size(); end;) {
      if (ins[end - 1].stays) {
        put(live, ins[end - 1].defs, 0);
        put(live, ins[end - 1].uses);
        --end;
        continue;
      }
      size_t from = end;
      while (from && !ins[from - 1].stays)
        --from;
      std::vector<MirInstruction> run(ins.begin() + from, ins.begin() + end);
      giveAgain(run, live, made, &without);
      while (end > from) {
        --end;
        put(live, ins[end].defs, 0);
        put(live, ins[end].uses);
      }
    }
  }

  // What each of `ins` needs of the vector configuration, and the one each leaves; false in `free` where that is not known.
  void configurations(const std::vector<MirInstruction> &ins, VectorConfig now, std::vector<VectorConfig> &needs,
                      std::vector<VectorConfig> &leaves, std::vector<char> &free) {
    static const std::regex kLength("^PseudoV([LS]M_V|M[A-Z]+_MM)_"), kRatio("^PseudoV[LS]S?E\\d+_V_");
    int vl = text.registers("vl"), vtype = text.registers("vtype");
    auto in = [](const std::vector<int> &regs, int r) { return std::find(regs.begin(), regs.end(), r) != regs.end(); };
    for (const MirInstruction &i : ins) {
      VectorConfig need;
      bool ok = true;
      if (i.kind == MirKind::vset) {
        now = read(i, now);
        ok = now.known();
      } else {
        if (in(i.uses, vl)) {
          need = now;
          need.needs = std::regex_search(i.op->name, kLength)  ? VectorConfig::kLength
                       : std::regex_search(i.op->name, kRatio) ? VectorConfig::kRatio
                                                               : VectorConfig::kAll;
          ok = now.known();
        }
        if (in(i.defs, vl) || in(i.defs, vtype)) {
          now = VectorConfig();
          ok = false;
        }
      }
      needs.push_back(need);
      leaves.push_back(now);
      free.push_back(ok);
    }
  }

  // The configuration a vsetvli behind `now` sets; not known for one whose length is, or that keeps it for a reader.
  VectorConfig read(const MirInstruction &i, const VectorConfig &now) const {
    VectorConfig out;
    std::string_view body = strip(partition(i.text, " :: ").first);
    auto [left, right] = partition(body, " = ");
    if (!holds(left, "dead "))
      return out;
    std::vector<std::string_view> of = splitOperands(right.substr(right.find(i.op->name) + i.op->name.size()));
    int64_t length, vtype;
    if (of.size() < 2 || !readInteger(partition(of[1], " ").first, vtype))
      return out;
    int most = text.vlen * 8 / VectorConfig::ratio(vtype);
    if (i.op->name == "PseudoVSETIVLI") {
      if (!readInteger(of[0], length) || length > most)
        return out;
    } else if (i.op->name == "PseudoVSETVLIX0") {
      length = most;
    } else if (i.op->name == "PseudoVSETVLIX0X0" && now.known()) {
      length = now.length;
    } else if (i.op->name == "PseudoVSETVLI" && of[0] == "$x2") {
      length = most;
    } else {
      return out;
    }
    out.needs = VectorConfig::kAll;
    out.length = length;
    out.vtype = vtype;
    return out;
  }

  // The vsetvli that sets `to` behind `now`; empty when it takes a scalar register and `scratch` is none.
  std::string vsetvli(const VectorConfig &to, const VectorConfig &now, int scratch) const {
    std::string end = std::to_string(to.vtype) + ", implicit-def $vl, implicit-def $vtype";
    if (!to.known() || to.vtype < 0)
      return "";
    int ratio = VectorConfig::ratio(to.vtype);
    if (now.known() && now.length == to.length && VectorConfig::ratio(now.vtype) == ratio)
      return "    dead $x0 = PseudoVSETVLIX0X0 $x0, " + end + ", implicit $vl";
    if (to.length < 32)
      return "    dead $x0 = PseudoVSETIVLI " + std::to_string(to.length) + ", " + end;
    if (to.length != text.vlen * 8 / ratio)
      return "";
    if (scratch < 0) // the stack pointer is above any length
      return "    dead $x0 = PseudoVSETVLI $x2, " + end;
    return "    dead $" + text.registers[scratch] + " = PseudoVSETVLIX0 $x0, " + end;
  }

  static constexpr RunUrgency::Way kWays[] = {RunUrgency::kPath, RunUrgency::kBackward, RunUrgency::kBackwardFromStarts};

  // scheduleRun by each way of telling what has to go first; the shortest.
  int64_t shortest(const std::vector<MirInstruction> &run, std::vector<int> &order) const {
    std::vector<RunInstruction> as = asRun(run);
    int64_t least = INT64_MAX;
    RunUrgency urgency;
    for (RunUrgency::Way way : kWays) {
      std::vector<int> placed;
      urgency.way = way;
      int64_t took = scheduleRun(as, text.registers.size(), core.slots, urgency, placed);
      if (took < least)
        least = took, order = std::move(placed);
    }
    return least;
  }

  // scheduleRegions by each of those and each way of moving from one region to another; the shortest.
  int64_t shortest(const std::vector<MirInstruction> &run, const std::vector<VectorConfig> &needs, const std::vector<int> &region,
                   const std::vector<VectorConfig> &regions, const VectorConfig &then, std::vector<int> &order,
                   std::vector<VectorConfig> &set) const {
    std::vector<RunInstruction> as = asRun(run);
    int vl = text.registers("vl"), vtype = text.registers("vtype");
    for (RunInstruction &i : as)
      i.uses.erase(std::remove_if(i.uses.begin(), i.uses.end(), [&](int r) { return r == vl || r == vtype; }), i.uses.end());
    int64_t least = INT64_MAX;
    RunUrgency urgency;
    for (RunUrgency::Way way : kWays)
      for (int sink : {-1, 0, 1, 3})
        for (bool ownFirst : {true, false}) {
          std::vector<int> placed;
          std::vector<VectorConfig> those;
          urgency.way = way;
          int64_t took = scheduleRegions(as, needs, region, regions, text.registers.size(), core.slots, urgency, sink, ownFirst,
                                         then, placed, those);
          if (took < least)
            least = took, order = std::move(placed), set = std::move(those);
        }
    return least;
  }

  // The lines of a run given without its vsetvlis, those placed anew, and the cycles it takes; none when no vsetvli says what one of
  // the places needs. `region[k]`: the one of `regions`, the configurations the run set in turn, run[k] stood under.
  std::optional<std::pair<std::vector<std::string>, int64_t>> orderAnew(std::vector<MirInstruction> run, std::vector<VectorConfig> needs,
                                                                        std::vector<int> region, std::vector<VectorConfig> regions, const VectorConfig &start,
                                                                        const VectorConfig &then, const Live &after, const std::set<int> &made) {
    std::vector<MirInstruction> from = run;
    // one scalar register no value enters or leaves the run in is kept for the vsetvlis
    const std::vector<int> all = pool;
    struct Restore { std::vector<int> &to; const std::vector<int> &from; ~Restore() { to = from; } } restore{pool, all};
    std::vector<char> written(text.registers.size()), enters(text.registers.size());
    for (const MirInstruction &i : run) {
      for (int u : i.uses)
        enters[u] |= !written[u];
      for (int d : i.defs)
        written[d] = 1;
    }
    bool given = spare >= 0 && !after[spare] && !enters[spare] && !written[spare] && giveAgain(run, after, made);
    for (int r : all) {
      if (given)
        break;
      if (after[r] || enters[r])
        continue;
      pool = all;
      pool.erase(std::find(pool.begin(), pool.end(), r));
      run = from;
      given = giveAgain(run, after, made) && std::none_of(run.begin(), run.end(), [&](const MirInstruction &i) {
        return std::count(i.defs.begin(), i.defs.end(), r) > 0;
      });
      if (given)
        break;
    }
    if (!given) {
      pool = all, run = from;
      if (!giveAgain(run, after, made))
        return std::nullopt;
    }
    std::vector<int> placed;
    std::vector<VectorConfig> set;
    int64_t took = shortest(run, needs, region, regions, then, placed, set);
    // a scalar register written before it is read, at each place of the order
    std::vector<int> scratch(placed.size(), -1);
    std::vector<int> any = all;
    if (spare >= 0)
      any.push_back(spare);
    auto find = [&] {
      std::vector<int> next(text.registers.size(), INT32_MAX);
      for (int r : any)
        next[r] = after[r] ? -1 : INT32_MAX;
      for (size_t at = placed.size(); at--;) {
        scratch[at] = -1;
        for (int r : any)
          if (next[r] >= 0 && (scratch[at] < 0 || next[r] > next[scratch[at]]))
            scratch[at] = r;
        if (int j = placed[at]; j >= 0) {
          for (int d : run[j].defs)
            next[d] = at;
          for (int u : run[j].uses)
            next[u] = -1;
        }
      }
    };
    find();
    // a vsetvli where none is free goes over what needs no configuration to the nearest place with one
    for (size_t at = 0; at < placed.size(); ++at) {
      if (placed[at] >= 0 || scratch[at] >= 0 || set[-1 - placed[at]].length < 32)
        continue;
      const VectorConfig &to = set[-1 - placed[at]], &was = placed[at] == -1 ? start : set[-2 - placed[at]];
      if (was.known() && was.length == to.length && VectorConfig::ratio(was.vtype) == VectorConfig::ratio(to.vtype))
        continue; // keeps the length: takes none
      auto plain = [&](size_t k) { return placed[k] >= 0 && needs[placed[k]].needs == VectorConfig::kNothing; };
      size_t up = at, down = at;
      bool found = false;
      while (!found && (up || down + 1 < placed.size())) {
        bool can = false;
        if (up && plain(up - 1)) {
          --up, can = true;
          if (up && scratch[up - 1] >= 0) {
            std::rotate(placed.begin() + up, placed.begin() + at, placed.begin() + at + 1);
            found = true;
            break;
          }
        }
        if (down + 1 < placed.size() && plain(down + 1)) {
          ++down, can = true;
          if (scratch[down] >= 0) {
            std::rotate(placed.begin() + at, placed.begin() + at + 1, placed.begin() + down + 1);
            found = true;
            break;
          }
        }
        if (!can)
          break;
      }
      if (found)
        find();
    }
    std::vector<std::string> out;
    VectorConfig now = start;
    for (size_t at = 0; at < placed.size(); ++at) {
      int j = placed[at];
      if (j >= 0) {
        out.push_back(std::move(run[j].text));
        continue;
      }
      const VectorConfig &to = set[-1 - j];
      out.push_back(vsetvli(to, now, scratch[at]));
      if (out.back().empty())
        return std::nullopt;
      now = to;
    }
    return std::make_pair(std::move(out), took);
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
    std::vector<VectorConfig> needs, leaves;
    std::vector<char> known;
    if (anew)
      configurations(ins, VectorConfig(), needs, leaves, known);
    for (size_t k = 0; k < ins.size();) {
      if (ins[k].stays) {
        out.push_back(std::move(ins[k++].text));
        continue;
      }
      std::vector<MirInstruction> run;
      size_t begin = k;
      for (; k < ins.size() && !ins[k].stays; ++k)
        run.push_back(std::move(ins[k]));
      if (anew && run.size() > 64 && std::all_of(known.begin() + begin, known.begin() + k, [](char f) { return f; })) {
        std::vector<MirInstruction> bare;
        std::vector<VectorConfig> want, regions{begin ? leaves[begin - 1] : VectorConfig()};
        std::vector<int> region;
        for (size_t j = 0; j < run.size(); ++j)
          if (run[j].kind != MirKind::vset)
            bare.push_back(run[j]), want.push_back(needs[begin + j]), region.push_back(regions.size() - 1);
          else
            regions.push_back(leaves[begin + j]);
        VectorConfig then = leaves[k - 1];
        then.needs = VectorConfig::kAll;
        const VectorConfig start = regions[0];
        if (auto placed = orderAnew(std::move(bare), std::move(want), std::move(region), std::move(regions), start, then, after.back(), made)) {
          cycles += placed->second;
          std::move(placed->first.begin(), placed->first.end(), std::back_inserter(out));
          after.pop_back();
          continue;
        }
      }
      std::vector<MirInstruction> from = run;
      if (!giveAgain(run, after.back(), made))
        return std::nullopt;
      std::vector<int> placed;
      int64_t took = shortest(run, placed);
      // its vector registers given again and it ordered again while that makes the run shorter: the next reads the order the last gave
      for (int round = 0; !anew && round < 8 && run.size() > 1; ++round) {
        int64_t before = took;
        for (int reach : {16, 64, 256, 1024, 4096}) {
          std::vector<MirInstruction> other = from;
          giveGroupsAgain(other, after.back(), text, reach);
          if (!giveAgain(other, after.back(), made))
            continue;
          std::vector<int> order;
          int64_t cycles = shortest(other, order);
          if (cycles < took)
            took = cycles, placed = std::move(order), run = std::move(other);
        }
        if (took == before)
          break;
        std::vector<MirInstruction> next;
        for (int j : placed)
          next.push_back(std::move(run[j]));
        run = std::move(next);
        for (size_t j = 0; j < placed.size(); ++j)
          placed[j] = j;
        from = run;
      }
      after.pop_back();
      cycles += took;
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
std::string orderFunction(std::string_view body, const std::string &name, MirText &text, const CoreIssue &core, bool anew) {
  text.registers("sf_vcix_state");
  for (int u = 0; u < core.units.matrix + 1 + core.units.crossLane; ++u)
    text.registers("unit." + std::to_string(u));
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
  Orderer orderer{text, core, anew, {}};
  for (const std::string &r : pool)
    orderer.pool.push_back(text.registers(r));
  if (int ra = text.registers("x1"); saved.count(ra))
    orderer.spare = ra;
  std::set<std::pair<int, int>> asGiven;           // (block, instruction) that reads what llc put in its registers
  std::map<int, std::pair<int, int>> readers;      // a register made -> the instruction it is made for
  std::map<int, std::vector<MirInstruction>> remade = rematerialize(text, f.blocks, name, made, asGiven, readers);
  std::vector<Live> live = liveOut(f.blocks, saved, text.registers.size());
  // what finds no register stays as llc had it, the rest is made again
  for (int round = 0; round < 40; ++round) {
    std::set<int> without;
    for (size_t b = 0; b < f.blocks.size(); ++b)
      if (auto of = remade.find(f.blocks[b].number); of != remade.end())
        orderer.findRegisters(of->second, live[b], made, without);
    if (without.empty())
      break;
    for (int r : without)
      asGiven.insert(readers.at(r));
    made.clear(), readers.clear();
    remade = rematerialize(text, f.blocks, name, made, asGiven, readers);
  }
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

// Every function of `mir` ordered once.
std::string orderOnce(const std::string &mir, int vlen, const CoreIssue &core, bool anew) {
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
    out.append(orderFunction(rest.substr(0, stop), name, text, core, anew));
    rest.remove_prefix(stop);
    from = 0;
  }
  return out.append(rest);
}

} // namespace

// Ordered with the vsetvlis placed anew, a run mixes the work of different configurations as its values need it; ordered again with
// those vsetvlis kept, it gets its registers for that mix.
std::string orderAllocated(const std::string &mir, int vlen, const CoreIssue &core) {
  std::string out = mir;
  int pass = 0;
  for (bool anew : {false, true, false, true, false}) {
    const std::string kMade = "_remade", kEarlier = "_pass" + std::to_string(++pass) + "_"; // each names its labels anew
    for (size_t at = 0; (at = out.find(kMade, at)) != std::string::npos; at += kEarlier.size())
      out.replace(at, kMade.size(), kEarlier);
    out = orderOnce(out, vlen, core, anew);
  }
  return out;
}

} // namespace pytorchsim
