// llc makes an address once a block and keeps its register from the first instruction that reads it to the last. The
// body of an unrolled loop has an address an access, hundreds of them: those the core has no register for are stored
// in the frame, and the core, which issues in order, waits for each it reads back.
//
// An address is a byte from a global, a stack object, registers whose content is not known (a tile's offset, the
// pointer of a buffer a loop carries), each shifted left or not, or a sum of these (`madeOfRegisters`), as a slot's row
// at such an offset is. One ADDI adds -2048 to 2047, so it makes any address within 2 KB of a base, the address of a
// multiple of 4 KB from the object. Each instruction that reads an address gets such an ADDI of its own, or the
// register an earlier one of its block left it in: a block holds the bases and the addresses it reads again soonest, as
// many as it has registers for. The ADDI stands as many micro-ops before its reader as the core issues while its result
// gets ready: the reader does not wait for it. A register written twice, as one a loop carries is, holds a known
// address from where a block writes it to the block's end, and an address made of one is made again in its block alone,
// up to that register's next write. An address a branch reads stays. One made of registers is made again for vector
// loads and stores alone, and not where it is their length: anything else computes with it.
#include "PyTorchSim/AddressRematerialization.h"

#include <algorithm>
#include <map>
#include <set>

namespace pytorchsim {
namespace {

// Whether `i` only makes a scalar, in a virtual register that may become any of the core's, or any but x0.
bool onlyMakesScalar(const MirInstruction &i) {
  MirRegister to;
  if (!i.op->makesScalar || i.stays || i.defs.size() != 1 || !nextRegister(i.text, 0, to))
    return false;
  std::string_view behind = std::string_view(i.text).substr(to.end());
  return startsWith(behind, ":gpr ") || startsWith(behind, ":gprnox0 ");
}

// What the bytes of an address are counted from: a symbol as a static address has, a register's name, with `kShift` and
// an amount behind it where it is shifted left, or up to `kTerms` of these with `kSum` between them, in one order.
constexpr std::string_view kSum = " + ", kShift = " << ";
constexpr size_t kTerms = 3;

bool isStatic(std::string_view term) { return term[0] == '@' || startsWith(term, "%stack."); }

std::vector<std::string> termsOf(std::string_view symbol) {
  std::vector<std::string> out;
  while (!symbol.empty()) {
    auto [first, rest] = partition(symbol, kSum);
    out.emplace_back(first);
    symbol = rest;
  }
  return out;
}

std::string sumOf(std::vector<std::string> terms) {
  std::sort(terms.begin(), terms.end(), [](const std::string &a, const std::string &b) {
    return isStatic(a) != isStatic(b) ? isStatic(a) : a < b;
  });
  std::string out;
  for (const std::string &term : terms)
    out += (out.empty() ? "" : std::string(kSum)) + term;
  return out;
}

std::vector<int> registersOf(std::string_view symbol, const MirText &text) {
  std::vector<int> out;
  for (const std::string &term : termsOf(symbol))
    if (!isStatic(term))
      out.push_back(text.registers.find(partition(term, kShift).first));
  return out;
}

// Whether `i` is a vector load or store.
bool accessesVector(const MirInstruction &i) {
  return !i.vectors.empty() && (i.kind == MirKind::load || i.kind == MirKind::store);
}

// The address `i`, an ADD, an ADDI or an SLLI, makes of registers `isKept` holds for and of what `scalars` holds.
template <typename Kept>
std::optional<MirScalar> madeOfRegisters(const MirInstruction &i, const MirScalars &scalars, Kept isKept,
                                         MirText &text) {
  if (i.op->name != "ADD" && i.op->name != "ADDI" && i.op->name != "SLLI")
    return std::nullopt;
  auto part = [&](std::string_view operand) -> std::optional<MirScalar> {
    MirRegister r;
    if (auto known = scalars.of(operand))
      return known;
    if (!nextRegister(operand, 0, r) || r.name[0] != '%' || !isKept(text.registers.find(r.name)))
      return std::nullopt;
    return MirScalar{text.objects(r.name), 0};
  };
  std::vector<std::string_view> operands = operandsOf(i);
  std::optional<MirScalar> a = part(operands.at(0)), b = part(operands.at(1));
  if (!a || !b)
    return std::nullopt;
  auto of = [&](const MirScalar &v) {
    return v.symbol < 0 ? std::vector<std::string>() : termsOf(text.objects[v.symbol]);
  };
  std::vector<std::string> terms = of(*a), others = of(*b);
  __int128 byte = (__int128)a->byte + b->byte;
  if (i.op->name == "SLLI") {
    if (!others.empty() || b->byte < 0 || b->byte > 31 || (!terms.empty() && isStatic(terms[0])))
      return std::nullopt;
    for (std::string &term : terms) {
      auto [name, by] = partition(term, kShift);
      int64_t shifted = 0;
      if (!by.empty())
        readInteger(by, shifted);
      term = std::string(name) + std::string(kShift) + std::to_string(shifted + b->byte);
    }
    byte = (__int128)a->byte << b->byte;
  } else if (!terms.empty() && !others.empty() && isStatic(terms[0]) && isStatic(others[0])) {
    return std::nullopt;
  }
  terms.insert(terms.end(), others.begin(), others.end());
  if (terms.size() > kTerms || signedBits(byte, 32) != byte || signedBits(byte + 2048, 32) != byte + 2048)
    return std::nullopt; // no LUI makes the base of one further away
  return MirScalar{terms.empty() ? -1 : text.objects(sumOf(std::move(terms))), (int64_t)byte};
}

// How often `f` writes each register.
std::vector<int> writesOf(const MirFunction &f, const MirText &text) {
  std::vector<int> writes(text.registers.size());
  for (const MirBlock &b : f.blocks)
    for (const MirInstruction &i : b.instructions)
      for (int d : i.defs)
        ++writes[d];
  return writes;
}

// `scalars` with the addresses the instructions of `f` make of registers written once. A register written twice holds
// two values: what reads it behind the address of a global or a stack object in the same block reads one of its own.
void holdAddresses(MirFunction &f, const std::vector<int> &writes, MirScalars &scalars, MirText &text) {
  auto isWrittenOnce = [&](int r) { return writes[r] == 1; };
  for (MirBlock &b : f.blocks) {
    std::vector<MirInstruction> given = std::move(b.instructions);
    b.instructions.clear();
    MirRenames own; // of the registers written twice, those known here
    for (MirInstruction &i : given) {
      text.rename(i, own);
      own.erase(std::remove_if(own.begin(), own.end(), [&](const std::pair<int, int> &o) {
        return std::find(i.defs.begin(), i.defs.end(), o.first) != i.defs.end(); }), own.end());
      b.instructions.push_back(std::move(i));
      const MirInstruction &made = b.instructions.back();
      if (!onlyMakesScalar(made))
        continue;
      int reg = made.defs[0];
      std::optional<MirScalar> value = scalars.made(made);
      if (isWrittenOnce(reg)) {
        if (value || (value = madeOfRegisters(made, scalars, isWrittenOnce, text)))
          scalars.held[reg] = *value;
      } else if (value && value->symbol >= 0) {
        int copy = text.newRegister();
        scalars.held[copy] = *value;
        own.push_back({reg, copy});
        std::string line = "    " + text.registers[copy] + ":gpr = ADDI " + text.registers[reg] + ", 0";
        b.instructions.push_back(text.scalar(line, "ADDI", copy, {reg}));
      }
    }
  }
}

// `f` less the instructions that only make a scalar nothing reads.
void dropUnread(MirFunction &f, const MirText &text) {
  std::vector<int> reads(text.registers.size());
  for (const MirBlock &b : f.blocks)
    for (const MirInstruction &i : b.instructions)
      for (int u : i.uses)
        ++reads[u];
  for (size_t b = f.blocks.size(); b--;) {
    std::vector<MirInstruction> &given = f.blocks[b].instructions;
    std::vector<MirInstruction> kept;
    for (size_t k = given.size(); k--;) {
      if (onlyMakesScalar(given[k]) && !reads[given[k].defs[0]])
        for (int u : given[k].uses)
          --reads[u];
      else
        kept.push_back(std::move(given[k]));
    }
    std::reverse(kept.begin(), kept.end());
    given = std::move(kept);
  }
}

// The blocks of a function written again, one after the other, the addresses their instructions hold made.
class Writer {
public:
  Writer(MirText &text, const std::string &function, int ahead) : text(text), function(function), ahead(ahead) {}

  // `room`: the registers the block has for bases and addresses.
  std::vector<MirInstruction> write(std::vector<MirInstruction> &block, size_t room) {
    out.clear();
    held.clear();
    readers.clear();
    this->room = room;
    for (at = 0; at < block.size(); ++at)
      for (const auto &[reg, address] : block[at].addresses) {
        readers[{address.symbol, address.byte}].push_back(at);
        readBase(address.symbol, baseOf(address.byte));
      }
    at = 0;
    for (MirInstruction &i : block) {
      MirRenames own;
      for (const auto &[reg, address] : i.addresses) {
        int64_t near = baseOf(address.byte);
        auto again = held.find({address.symbol, address.byte});
        if (again != held.end() || near == address.byte) {
          own.push_back({reg, again != held.end() ? again->second.reg : baseAt(address.symbol, near)});
          continue;
        }
        make(reg, "ADDI", {baseAt(address.symbol, near)}, std::to_string(address.byte - near));
        hold({address.symbol, address.byte}, {reg, false});
      }
      text.rename(i, own);
      i.addresses.clear();
      for (int d : i.defs)
        forget(d);
      if (i.op->calls || i.op->name == "INLINEASM")
        dropIf([](const Key &, const Held &of) { return !of.isBase; });
      out.push_back(std::move(i));
      ++at;
    }
    return std::move(out);
  }

private:
  using Key = std::pair<int, int64_t>; // an object and a byte from there
  struct Held {
    int reg;
    bool isBase;
  };

  static int64_t baseOf(int64_t byte) { return (byte + 2048) & ~(int64_t)4095; }

  template <typename Of> void dropIf(Of of) {
    for (auto i = held.begin(); i != held.end();)
      i = of(i->first, i->second) ? held.erase(i) : std::next(i);
  }

  // Drops what is made of the register `written`, which holds something else from here on.
  void forget(int written) {
    if (parts.count(written))
      dropIf([&](const Key &key, const Held &) {
        std::vector<int> of = registersOf(text.objects[key.first], text);
        return std::find(of.begin(), of.end(), written) != of.end();
      });
  }

  // Notes that the instruction `at` reads the base `near` of `symbol`, and what baseAt makes that of.
  void readBase(int symbol, int64_t near) {
    std::vector<size_t> &by = readers[{symbol, near}];
    if (!by.empty() && by.back() == at)
      return;
    by.push_back(at);
    const std::string object = text.objects[symbol];
    std::vector<std::string> terms = termsOf(object);
    if (near && !registersOf(object, text).empty())
      return readBase(symbol, 0);
    if (terms.size() < 2)
      return;
    std::string last = terms.back();
    terms.pop_back();
    readBase(text.objects(sumOf(std::move(terms))), 0);
    readBase(text.objects(last), 0);
  }

  // The next instruction behind this one that reads `key`; past the last: none.
  size_t nextReader(const Key &key) const {
    auto of = readers.find(key);
    if (of == readers.end())
      return SIZE_MAX;
    auto next = std::upper_bound(of->second.begin(), of->second.end(), at);
    return next == of->second.end() ? SIZE_MAX : *next;
  }

  // Keeps `made` in its register for the readers of `key` behind this one; of more than there is room for, the one read
  // again last goes.
  int hold(const Key &key, const Held &made) {
    held[key] = made;
    if (held.size() > room)
      held.erase(std::max_element(held.begin(), held.end(), [&](const auto &a, const auto &b) {
        return nextReader(a.first) < nextReader(b.first);
      }));
    return made.reg;
  }

  // The register the byte `near` of `symbol` is in.
  int baseAt(int symbol, int64_t near) {
    if (auto base = held.find({symbol, near}); base != held.end())
      return base->second.reg;
    const std::string object = text.objects[symbol];
    std::vector<std::string> terms = termsOf(object);
    std::vector<int> of = registersOf(object, text);
    bool shifted = holds(object, kShift);
    parts.insert(of.begin(), of.end());
    if (terms.size() == 1 && of.size() == 1 && !shifted && !near)
      return of[0];
    int reg = text.newRegister();
    if (!of.empty() && near) {
      int from = baseAt(symbol, 0), far = text.newRegister();
      make(far, "LUI", {}, std::to_string(near >> 12 & 0xfffff));
      make(reg, "ADD", {from, far});
    } else if (terms.size() > 1) {
      std::string last = terms.back();
      terms.pop_back();
      int one = baseAt(text.objects(sumOf(std::move(terms))), 0), other = baseAt(text.objects(last), 0);
      make(reg, "ADD", {one, other});
    } else if (shifted) {
      make(reg, "SLLI", of, partition(object, kShift).second);
    } else if (startsWith(object, "%stack.")) {
      make(reg, "ADDI", {}, object + ", " + std::to_string(near));
    } else {
      auto [high, low] = text.addressOperands({symbol, near}, ".L" + function + "_address" + std::to_string(labels++));
      int upper = text.newRegister();
      make(upper, "AUIPC", {}, high);
      make(reg, "ADDI", {upper}, low);
    }
    return hold({symbol, near}, {reg, true});
  }

  // `op` makes the register `reg` of those `of` and of `more`. It stands `ahead` micro-ops before the instruction next
  // in `out`, but behind the ones that make `of`; behind a call, over which few registers last; and behind a transfer,
  // a wait or a tile's mark (INLINEASM), so that it is of the tile that reads it.
  void make(int reg, std::string_view op, const std::vector<int> &of, std::string_view more = "") {
    std::string line = "    " + text.registers[reg] + ":gprnox0 = " + std::string(op) + " ";
    for (int r : of)
      line += text.registers[r] + (r != of.back() || !more.empty() ? ", " : "");
    auto makesOne = [&](const MirInstruction &i) {
      return std::any_of(i.defs.begin(), i.defs.end(),
                         [&](int d) { return std::find(of.begin(), of.end(), d) != of.end(); });
    };
    size_t at = out.size();
    for (int between = 0; at && between < ahead; between += out[--at].op->microOps)
      if (out[at - 1].op->calls || out[at - 1].op->name == "INLINEASM" || makesOne(out[at - 1]))
        break;
    out.insert(out.begin() + at, text.scalar(line.append(more), op, reg, of));
  }

  MirText &text;
  const std::string &function;
  int ahead, labels = 0;
  size_t at = 0, room = 0;                    // the instruction written, by its place in the block
  std::vector<MirInstruction> out;            // the block's, so far
  std::map<Key, Held> held;                   // the bases and the addresses in registers
  std::map<Key, std::vector<size_t>> readers; // the instructions of the block that read each
  std::set<int> parts;                        // the registers a base was made of
};

// The scalar registers a function's instructions may have: all but x0, the stack's, the globals', the thread's and the
// return address's.
constexpr int kScalars = 27;

// The most registers the scalars of `block` take at once beside its addresses, `behind` read behind it.
size_t mostHeld(const std::vector<MirInstruction> &block, const std::set<int> &readBehind, const MirText &text) {
  std::set<int> behind;
  for (int r : readBehind)
    if (text.registers[r][0] == '%')
      behind.insert(r);
  size_t most = behind.size();
  for (size_t k = block.size(); k--;) {
    for (int d : block[k].defs)
      behind.erase(d);
    for (int u : block[k].uses)
      if (text.registers[u][0] == '%' && std::none_of(block[k].addresses.begin(), block[k].addresses.end(),
                                                      [&](const auto &own) { return own.first == u; }))
        behind.insert(u);
    most = std::max(most, behind.size());
  }
  return most;
}

} // namespace

void foldAddresses(MirFunction &f, MirText &text) {
  MirScalars scalars(text);
  holdAddresses(f, writesOf(f, text), scalars, text);
  const std::vector<int> writes = writesOf(f, text);
  auto isAddress = [&](int reg) {
    auto held = scalars.held.find(reg);
    return held != scalars.held.end() && held->second.symbol >= 0;
  };
  for (MirBlock &b : f.blocks) {
    std::vector<int> passing; // the registers whose addresses are made of one written twice
    auto forget = [&](auto isStale) {
      auto stale = std::partition(passing.begin(), passing.end(), [&](int reg) { return !isStale(reg); });
      std::for_each(stale, passing.end(), [&](int reg) { scalars.held.erase(reg); });
      passing.erase(stale, passing.end());
    };
    for (MirInstruction &i : b.instructions) {
      if (onlyMakesScalar(i) && writes[i.defs[0]] == 1 && !scalars.held.count(i.defs[0]))
        if (auto value = madeOfRegisters(i, scalars, [](int) { return true; }, text); value && value->symbol >= 0) {
          scalars.held[i.defs[0]] = *value;
          passing.push_back(i.defs[0]);
        }
      for (int d : i.defs)
        if (writes[d] != 1)
          forget([&](int reg) {
            std::vector<int> of = registersOf(text.objects[scalars.held.at(reg).symbol], text);
            return std::find(of.begin(), of.end(), d) != of.end();
          });
      // not a reader: what makes an address, and a branch, as nothing may come between two
      if ((i.defs.size() == 1 && isAddress(i.defs[0])) || holds(i.text, "%bb."))
        continue;
      std::map<int, int> own;  // an address's register -> the reader's
      std::vector<int> behind; // the registers its addresses are made of: it stays behind what makes those
      for (int u : i.uses)
        if (isAddress(u) && !own.count(u)) {
          const MirScalar address = scalars.held.at(u);
          std::vector<int> of = registersOf(text.objects[address.symbol], text);
          if (!of.empty() && (!accessesVector(i) || i.asks.length == -(int64_t)u))
            continue;
          own[u] = text.newRegister();
          i.addresses.push_back({own[u], address});
          behind.insert(behind.end(), of.begin(), of.end());
        }
      text.rename(i, {own.begin(), own.end()});
      i.uses.insert(i.uses.end(), behind.begin(), behind.end());
    }
    forget([](int) { return true; });
  }
  dropUnread(f, text);
}

void materializeAddresses(MirFunction &f, MirText &text, const std::string &function, int ahead) {
  Writer writer(text, function, ahead);
  std::vector<std::set<int>> behind =
      readBehind(f.blocks, [](const MirInstruction &i, std::vector<int> &writes, std::vector<int> &reads) {
        writes = i.defs;
        for (int u : i.uses)
          if (std::none_of(i.addresses.begin(), i.addresses.end(), [&](const auto &own) { return own.first == u; }))
            reads.push_back(u);
      });
  for (size_t b = 0; b < f.blocks.size(); ++b) {
    std::vector<MirInstruction> &block = f.blocks[b].instructions;
    int room = kScalars - ahead - (int)mostHeld(block, behind[b], text);
    block = writer.write(block, std::max(room, ahead));
  }
}

} // namespace pytorchsim
