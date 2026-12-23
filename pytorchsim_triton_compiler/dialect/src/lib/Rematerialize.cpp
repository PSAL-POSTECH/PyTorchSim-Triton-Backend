// Values made again at their readers instead of kept or spilled, as the reference compiler does before it stores one.
// In llc's MIR after its registers are given, whether llc spilled them or not:
//
//   a scalar known to be a constant, or the address of a global plus a constant, is made at its readers by one or two
//   instructions that read nothing. An unrolled block has an address an access, more than there are registers;
//   a vector register group read back from its spill slot, whose value a buffer still holds (it was loaded from there or
//   stored there, and nothing wrote those bytes since), is loaded from the buffer.
//
// A store to a slot nothing reads any more goes, and so does an instruction whose result nothing reads any more. What the
// registers and the slots hold is followed through one block from its start, where nothing is known. A value made again
// costs instructions of its own: OrderAllocated.cpp takes a block so changed only where its order is then the shorter.
#include "PyTorchSim/OrderAllocated.h"

#include <algorithm>
#include <optional>

namespace pytorchsim {
namespace {

int64_t signedBits(__int128 x, int bits) {
  __int128 half = (__int128)1 << (bits - 1), all = (__int128)1 << bits, m = (x + half) % all;
  return (int64_t)((m < 0 ? m + all : m) - half);
}

std::vector<int> once(const std::vector<int> &of) {
  std::vector<int> out;
  for (int r : of)
    if (std::find(out.begin(), out.end(), r) == out.end())
      out.push_back(r);
  return out;
}

struct Place {
  int object;
  int64_t first, bytes; // bytes: -1: all from anywhere in the object

  bool operator==(const Place &o) const { return object == o.object && first == o.first && bytes == o.bytes; }
  bool operator<(const Place &o) const {
    return std::tie(object, first, bytes) < std::tie(o.object, o.first, o.bytes);
  }
  // Whether the two have a byte in common.
  bool meets(const Place &o) const {
    return object == o.object && (bytes < 0 || o.bytes < 0 || (first < o.first + o.bytes && o.first < first + bytes));
  }
};

struct Scalar { // the address of a global, or a constant (symbol -1), and a byte from there
  int symbol;
  int64_t byte;
};

// An instruction and what it does to what is known.
struct Reading {
  MirInstruction i;
  std::vector<MirInstruction> before; // the instructions that make what it reads
  std::vector<std::string> operands;
  std::optional<Place> place;         // the bytes it accesses, when they are all it accesses and known
  bool slot = false;                  // it loads or stores a scalar of the frame, at `place`
  bool drops = false;                 // it only makes a scalar, and goes when nothing reads that
  bool loads = false, stores = false; // a whole register group, at `place`
  bool readsSpill = false;            // it takes an address in the spill area, and which bytes it reads is not known

  Reading(MirInstruction given, const MirText &text) : i(std::move(given)) {
    const MirOperation &op = *i.op;
    if (i.memory.size() == 1 && i.memory[0].plain && i.memory[0].object >= 0 && i.memory[0].bytes >= 0)
      place = Place{i.memory[0].object, i.memory[0].first, i.memory[0].bytes};
    slot = place && !i.stays && (op.name == "LD" || op.name == "SD") && startsWith(text.objects[place->object], "%stack.");
    drops = !i.stays && (op.makesScalar || (op.name == "LD" && slot));
    int wide = op.loads + op.stores;
    bool whole = place && !i.stays && wide && place->bytes == wide * text.vlen / 8;
    if (drops || slot || whole || op.moves) {
      std::string_view body = partition(i.text, " :: ").first;
      size_t eq = body.find(" = ");
      for (std::string_view o :
           splitOperands(body.substr(body.find(op.name, eq == std::string_view::npos ? 0 : eq + 1) + op.name.size())))
        operands.emplace_back(o);
    }
    loads = whole && op.loads;
    stores = whole && op.stores;
  }

  // Its memory operand, as a load's.
  std::string memoryOperand() const {
    std::string out(memoryOperands(partition(i.text, " :: ").second).at(0));
    for (auto [from, to] : {std::pair<std::string, std::string>{"store ", "load "}, {" into ", " from "}}) {
      size_t at = out.find(from);
      if (at != std::string::npos)
        out.replace(at, from.size(), to);
    }
    return out;
  }
};

std::string_view label(std::string_view s) {
  size_t at = s.find("<mcsymbol ");
  return at == std::string_view::npos ? std::string_view() : partition(s.substr(at + 10), ">").first;
}

// The objects of the frame `text` names.
template <class Each> void frameObjects(std::string_view text, Names &objects, Each each) {
  static const std::string_view kStack = "%stack.";
  for (size_t at = text.find(kStack); at != std::string_view::npos; at = text.find(kStack, at + 1)) {
    size_t end = at + kStack.size();
    while (end < text.size() && isDigit(text[end]))
      ++end;
    if (end > at + kStack.size())
      each(objects(text.substr(at, end - at)));
  }
}

// What is held at a point of a block.
class Known {
public:
  Known(MirText &text, int spill) : text(text), spill(spill) {}

  std::optional<Scalar> inRegister(int r) const {
    auto got = scalar.find(r);
    return got == scalar.end() ? std::nullopt : std::make_optional(got->second);
  }

  // The scalar the instruction makes.
  std::optional<Scalar> made(const Reading &r) {
    if (!r.drops)
      return std::nullopt;
    const std::string &op = r.i.op->name;
    if (op == "LD") {
      auto got = slots.find(*r.place);
      return got == slots.end() ? std::nullopt : std::make_optional(got->second);
    }
    int64_t n;
    if (op == "LUI")
      return readInteger(r.operands[0], n) && n >= 0 ? std::make_optional(Scalar{-1, signedBits((__int128)n << 12, 32)})
                                                     : std::nullopt;
    if (op == "AUIPC") {
      static const std::string_view kHigh = "target-flags(riscv-pcrel-hi) ";
      std::string_view of = r.operands[0];
      if (!startsWith(of, kHigh) || of.size() <= kHigh.size() + 1 || of[kHigh.size()] != '@')
        return std::nullopt;
      auto [symbol, at] = partition(of.substr(kHigh.size()), " ");
      n = 0;
      if (!std::all_of(symbol.begin() + 1, symbol.end(), [](char c) { return isWord(c) || c == '.' || c == '$'; }) ||
          (!at.empty() && ((at[0] != '+' && at[0] != '-') || at.substr(1, 1) != " " || !readInteger(at.substr(2), n))))
        return std::nullopt;
      high[std::string(label(r.i.text))] = {text.objects(symbol), startsWith(at, "-") ? -n : n};
      return std::nullopt;
    }
    if (r.operands.size() < 2)
      return std::nullopt;
    if (holds(r.operands[1], "riscv-pcrel-lo")) {
      auto got = high.find(std::string(label(r.operands[1])));
      return got == high.end() ? std::nullopt : std::make_optional(got->second);
    }
    std::optional<Scalar> a = of(r.operands[0]), b = of(r.operands[1]);
    if (!a || !b || (a->symbol >= 0 && (b->symbol >= 0 || op == "ADDIW" || op == "SLLI")) ||
        (b->symbol >= 0 && op != "ADD") || (op == "SLLI" && (b->byte < 0 || b->byte > 63)))
      return std::nullopt;
    __int128 byte = op == "SLLI" ? (__int128)a->byte << b->byte : (__int128)a->byte + b->byte;
    if (op == "ADDIW")
      byte = signedBits(byte, 32);
    if (signedBits(byte, 32) != byte)
      return std::nullopt;
    return Scalar{a->symbol >= 0 ? a->symbol : b->symbol, (int64_t)byte};
  }

  // The bytes of a buffer that hold what `r` reads back from the spill area: those known to the longest.
  std::optional<Place> elsewhere(const Reading &r) const {
    if (!r.loads || r.place->object != spill)
      return std::nullopt;
    const Held *own = nullptr, *best = nullptr;
    int object = -1;
    auto those = memory.find(spill);
    if (those != memory.end())
      for (const Held &h : those->second)
        if (h.place == *r.place)
          own = &h;
    if (!own)
      return std::nullopt;
    for (const auto &[o, held] : memory)
      if (o != spill)
        for (const Held &h : held)
          if (h.value == own->value && (!best || h.since < best->since))
            best = &h, object = o;
    return object < 0 ? std::nullopt : std::make_optional(best->place);
  }

  // What is held once the instruction read as `r`, whose scalar result is `made`, is done.
  void after(const Reading &r, const std::optional<Scalar> &made) {
    const MirInstruction &i = r.i;
    const std::string &op = i.op->name;
    int group = 0; // the value its register group gets, or its bytes
    std::vector<int> to;
    if (r.loads) { // the group the instruction names, whatever wider one it also states it touches
      to = named(i.text);
      group = valueOf(*r.place);
    } else if (r.stores) {
      int &held = groups[named(r.operands[0])];
      group = held = held ? held : ++values;
    } else if (i.op->moves) {
      to = named(i.text);
      auto got = groups.find(named(r.operands[0]));
      group = got == groups.end() ? 0 : got->second;
    }
    std::optional<Scalar> stored = op == "SD" && r.slot ? of(r.operands[0]) : std::nullopt;
    for (int d : i.defs)
      scalar.erase(d);
    std::vector<int> given = vectors(i.defs);
    for (auto g = groups.begin(); g != groups.end() && !given.empty();)
      g = std::any_of(g->first.begin(), g->first.end(),
                      [&](int v) { return std::find(given.begin(), given.end(), v) != given.end(); })
              ? groups.erase(g)
              : std::next(g);
    if (i.stays && i.op->calls) {
      scalar.clear();
      groups.clear();
    }
    for (const MirAccess &a : i.memory)
      if (!a.plain || a.writes)
        written(a.plain ? a.object : -1, a.first, a.bytes);
    if (i.stays)
      written(-1, 0, -1);
    if (r.stores)
      put(*r.place, group);
    else if (group)
      groups[to] = group;
    if (op != "LD" && holds(i.text, "%stack.")) {
      frameObjects(i.text, text.objects, [&](int o) {
        for (auto s = slots.lower_bound(Place{o, INT64_MIN, INT64_MIN}); s != slots.end() && s->first.object == o;)
          s = r.slot && !s->first.meets(*r.place) ? std::next(s) : slots.erase(s);
      });
      if (stored)
        slots[*r.place] = *stored;
    }
    if (made)
      scalar[i.defs[0]] = *made;
  }

private:
  struct Held {
    Place place;
    int value;
    int since; // the order in which the bytes became known
  };

  // The vector registers of `regs`.
  std::vector<int> vectors(const std::vector<int> &regs) const {
    std::vector<int> out;
    for (int r : once(regs)) {
      const std::string &name = text.registers[r];
      if (name.size() > 1 && name[0] == 'v' && std::all_of(name.begin() + 1, name.end(), isDigit))
        out.push_back(r);
    }
    return out;
  }

  // The register group `s` names first.
  std::vector<int> named(std::string_view s) const {
    MirRegister r;
    return nextRegister(s, 0, r) ? vectors(text.covered(r.name)) : std::vector<int>();
  }

  std::optional<Scalar> of(std::string_view operand) const {
    int64_t n;
    if (readInteger(operand, n))
      return Scalar{-1, n};
    MirRegister r;
    if (!nextRegister(operand, 0, r))
      return std::nullopt;
    if (r.name == "x0")
      return Scalar{-1, 0};
    int reg = text.registers.find(r.name);
    return reg < 0 ? std::nullopt : inRegister(reg);
  }

  int valueOf(const Place &p) {
    for (const Held &h : memory[p.object])
      if (h.place == p)
        return h.value;
    put(p, ++values);
    return values;
  }

  void put(const Place &p, int value) {
    std::vector<Held> &held = memory[p.object];
    for (Held &h : held)
      if (h.place == p) {
        h.value = value;
        return;
      }
    held.push_back({p, value, ++puts});
  }

  // Bytes of `object` written, or of one not known (-1): of any but the spill area, which llc alone accesses.
  void written(int object, int64_t at, int64_t size) {
    if (object < 0) {
      for (auto m = memory.begin(); m != memory.end();)
        m = m->first == spill ? std::next(m) : memory.erase(m);
      return;
    }
    auto those = memory.find(object);
    if (those == memory.end())
      return;
    std::vector<Held> &held = those->second;
    held.erase(std::remove_if(held.begin(), held.end(),
                              [&](const Held &h) {
                                return size < 0 || (h.place.first < at + size && at < h.place.first + h.place.bytes);
                              }),
               held.end());
  }

  MirText &text;
  int spill;
  std::unordered_map<int, Scalar> scalar;       // by its register
  std::map<Place, Scalar> slots;                // by its bytes of the frame
  std::unordered_map<std::string, Scalar> high; // by the label of the instruction that makes its high part
  std::map<std::vector<int>, int> groups;       // a register group -> the number of the value it holds
  std::unordered_map<int, std::vector<Held>> memory;
  int values = 0, puts = 0;
};

// New instructions of a function, each value in a new register.
class Maker {
public:
  Maker(MirText &text, const std::string &function, std::set<int> &made) : text(text), function(function), made(made) {}

  // The register `value` is made in, by the instructions this appends to `code`.
  int scalar(const Scalar &value, std::vector<MirInstruction> &code) {
    std::string name = "x" + std::to_string(next++), left = "    $" + name + " = ";
    int reg = text.registers(name);
    made.insert(reg);
    int64_t byte = value.byte, low = signedBits(byte, 12);
    auto add = [&](std::string_view op, const std::string &of, std::vector<int> uses) {
      code.push_back(text.scalar(left + std::string(op) + " " + of, op, reg, std::move(uses)));
    };
    if (value.symbol >= 0) {
      std::string label = "<mcsymbol .L" + function + "_remade" + std::to_string(++labels) + ">",
                  at = byte ? (byte > 0 ? " + " : " - ") + std::to_string(std::abs(byte)) : "";
      add("AUIPC", "target-flags(riscv-pcrel-hi) " + text.objects[value.symbol] + at + ", pre-instr-symbol " + label, {});
      add("ADDI", "$" + name + ", target-flags(riscv-pcrel-lo) " + label, {reg});
    } else if (low == byte) {
      add("ADDI", "$x0, " + std::to_string(byte), {});
    } else {
      add("LUI", std::to_string(((byte - low) >> 12) & 0xfffff), {});
      if (low)
        add("ADDIW", "$" + name + ", " + std::to_string(low), {reg});
    }
    return reg;
  }

  // The register group `r` loads, loaded from `place` instead.
  Reading load(const Reading &r, const Place &place, const std::string &operand) {
    std::vector<MirInstruction> code;
    int reg = scalar({place.object, place.first}, code);
    Reading out(text.read(std::string(partition(r.i.text, " = ").first) + " = VL" + std::to_string(r.i.op->loads) +
                          "RE8_V $" + text.registers[reg] + " :: " + operand),
                text);
    out.before = std::move(code);
    return out;
  }

private:
  // Registers numbered from here on are none of the core's: values made here, still to be given a register.
  int next = 32, labels = 0;
  MirText &text;
  const std::string &function;
  std::set<int> &made;
};

// The instructions of a block as they are, and they again, what is known made before each that reads it: but for a
// scalar in its register since before the last instruction that stays, which is there to read at once.
void madeAtReaders(const MirBlock &block, Maker &maker, MirText &text, int spill, std::vector<Reading> &given,
                   std::vector<Reading> &out) {
  Known now(text, spill);
  std::map<Place, std::string> operand;
  std::set<int> recent;
  given.reserve(block.instructions.size());
  out.reserve(block.instructions.size());
  for (const MirInstruction &i : block.instructions) {
    Reading r(i, text);
    std::optional<Scalar> made = now.made(r);
    std::optional<Place> place = now.elsewhere(r);
    std::vector<std::pair<int, Scalar>> reads;
    if (!i.stays && !made)
      for (int u : once(i.uses))
        if (auto value = now.inRegister(u); value && recent.count(u))
          reads.push_back({u, *value});
    r.readsSpill = !r.place && !r.drops && std::any_of(i.uses.begin(), i.uses.end(), [&](int u) {
      auto value = now.inRegister(u);
      return value && value->symbol == spill;
    });
    now.after(r, made);
    if (i.stays)
      recent.clear();
    else
      recent.insert(i.defs.begin(), i.defs.end());
    if ((r.loads || r.stores) && r.place->object != spill)
      operand[*r.place] = r.memoryOperand();
    given.push_back(r);
    if (place) {
      out.push_back(maker.load(r, *place, operand.at(*place)));
      continue;
    }
    if (!reads.empty()) {
      MirRenames to;
      for (const auto &[u, value] : reads)
        to.push_back({u, maker.scalar(value, r.before)});
      text.rename(r.i, {}, to);
    }
    out.push_back(std::move(r));
  }
}

// `readings` less the instructions that only make a scalar nothing reads; `live`: the registers read after them.
void keepRead(std::vector<Reading> &readings, std::set<int> live) {
  std::vector<Reading> out;
  for (size_t k = readings.size(); k--;) {
    Reading &r = readings[k];
    if (r.drops && std::none_of(r.i.defs.begin(), r.i.defs.end(), [&](int d) { return live.count(d); }))
      continue;
    for (int d : r.i.defs)
      live.erase(d);
    live.insert(r.i.uses.begin(), r.i.uses.end());
    out.push_back(std::move(r));
  }
  std::reverse(out.begin(), out.end());
  readings = std::move(out);
}

// `readings` less the stores to a slot or to the spill area that nothing reads before they are written over (with
// `keep`, as they are); returns the bytes read from there that the block has not written. `live`: the bytes read once the
// block is done.
std::set<Place> keepStoresRead(std::vector<Reading> &readings, MirText &text, int spill, std::set<Place> live,
                               bool keep) {
  std::vector<Reading> out;
  const std::string &area = text.objects[spill];
  for (size_t k = readings.size(); k--;) {
    Reading &r = readings[k];
    const std::string &op = r.i.op->name;
    if ((op == "SD" && r.slot) || (r.stores && r.place->object == spill)) {
      const Place &to = *r.place;
      bool read = false;
      std::vector<Place> covered;
      for (auto p = live.lower_bound(Place{to.object, INT64_MIN, INT64_MIN}); p != live.end() && p->object == to.object;
           ++p) {
        read |= p->meets(to);
        if (p->bytes >= 0 && to.first <= p->first && p->first + p->bytes <= to.first + to.bytes)
          covered.push_back(*p);
      }
      if (!read)
        continue;
      for (const Place &p : covered)
        live.erase(p);
    } else if (r.slot) {
      live.insert(*r.place);
    } else {
      frameObjects(r.i.text, text.objects, [&](int o) { live.insert(Place{o, 0, -1}); });
      if (r.readsSpill || (op != "AUIPC" && holds(r.i.text, area)))
        live.insert(r.place ? *r.place : Place{spill, 0, -1});
    }
    if (!keep)
      out.push_back(std::move(r));
  }
  if (!keep) {
    std::reverse(out.begin(), out.end());
    readings = std::move(out);
  }
  return live;
}

} // namespace

std::map<int, std::vector<MirInstruction>> rematerialize(MirText &text, const std::vector<MirBlock> &blocks,
                                                         const std::string &function, std::set<int> &made) {
  int spill = text.objects("@" + function + ".vspill"); // llc's spill area of vector registers
  Maker maker(text, function, made);
  std::map<int, std::vector<Reading>> again;
  // behind a block that has a successor, whatever any block as given reads that it has not written may be read
  std::set<Place> entering;
  for (const MirBlock &b : blocks) {
    std::vector<Reading> given;
    madeAtReaders(b, maker, text, spill, given, again[b.number]);
    entering.merge(keepStoresRead(given, text, spill, {}, true));
  }
  std::map<int, const MirBlock *> at;
  for (const MirBlock &b : blocks)
    at[b.number] = &b;
  std::map<int, std::vector<MirInstruction>> out;
  for (const MirBlock &b : blocks) {
    std::vector<Reading> &readings = again[b.number];
    std::set<int> live;
    for (int s : b.successors)
      live.insert(at.at(s)->liveIns.begin(), at.at(s)->liveIns.end());
    keepRead(readings, std::move(live));
    keepStoresRead(readings, text, spill, b.successors.empty() ? std::set<Place>() : entering, false);
    if (readings.size() == b.instructions.size() &&
        std::all_of(readings.begin(), readings.end(), [](const Reading &r) { return r.before.empty(); }))
      continue;
    std::vector<MirInstruction> &instructions = out[b.number];
    for (Reading &r : readings) {
      std::move(r.before.begin(), r.before.end(), std::back_inserter(instructions));
      instructions.push_back(std::move(r.i));
    }
  }
  return out;
}

} // namespace pytorchsim
