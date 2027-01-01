// llc makes an address once a block and keeps its register from the first instruction that reads it to the last. The
// body of an unrolled loop has an address an access, hundreds of them: those the core has no register for are stored
// in the frame, and the core, which issues in order, waits for each it reads back.
//
// An address is a global's or a stack object's and a byte from there. One ADDI adds -2048 to 2047, so it makes any
// address within 2 KB of a base, the address of a multiple of 4 KB from the object. Each instruction that reads an
// address gets such an ADDI of its own, and a block one base for each 4 KB it reads. The ADDI stands as many micro-ops
// before its reader as the core issues while its result gets ready: the reader does not wait for it, and it holds its
// register no longer than that. An address whose register is written twice stays, and so does one a branch reads.
//
// A load or a store may also start a byte from what a register holds: a loop that loads ahead passes its buffers round
// and computes on another one each trip. Such an address is made again from that register, in the block that made it
// and as long as the block does not write the register.
#include "PyTorchSim/AddressRematerialization.h"

#include <algorithm>
#include <map>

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

// Whether the object `symbol` is what a virtual register holds.
bool isRegister(int symbol, const MirText &text) {
  const std::string &name = text.objects[symbol];
  return name[0] == '%' && isDigit(name[1]);
}

// The scalars the instructions of `f` make, by their registers. One written twice holds two values: it is not told.
MirScalars scalarsOf(const MirFunction &f, MirText &text, const std::vector<int> &writes) {
  MirScalars scalars(text);
  for (const MirBlock &b : f.blocks)
    for (const MirInstruction &i : b.instructions)
      if (onlyMakesScalar(i) && writes[i.defs[0]] == 1)
        if (auto value = scalars.made(i))
          scalars.held[i.defs[0]] = *value;
  return scalars;
}

// The addresses a block has made of a register and a constant, by the registers they are in, for as long as it holds
// what they were made of: their object is that register, by its name.
class FromRegisters {
public:
  FromRegisters(const MirScalars &scalars, const std::vector<int> &writes, MirText &text)
      : scalars(scalars), writes(writes), text(text) {}

  // The address in `reg`, if `i` is a load or a store and that is no length of its vectors.
  const MirScalar *accessed(const MirInstruction &i, int reg) const {
    auto address = made.find(reg);
    bool accesses = (i.kind == MirKind::load || i.kind == MirKind::store) && i.asks.length != -(int64_t)reg;
    return accesses && address != made.end() ? &address->second : nullptr;
  }

  // The block goes on behind `i`.
  void pass(const MirInstruction &i) {
    std::optional<MirScalar> address = sum(i);
    for (int d : i.defs)
      if (int symbol = text.objects.find(text.registers[d]); symbol >= 0)
        for (auto a = made.begin(); a != made.end();)
          a = a->second.symbol == symbol ? made.erase(a) : std::next(a);
    if (address)
      made.emplace(i.defs[0], *address);
  }

private:
  // What `i` makes, if that is the sum of a virtual register and a constant and nothing else writes the sum's register.
  std::optional<MirScalar> sum(const MirInstruction &i) const {
    if ((i.op->name != "ADDI" && i.op->name != "ADD") || !onlyMakesScalar(i) || writes[i.defs[0]] != 1)
      return std::nullopt;
    std::vector<std::string_view> operands = operandsOf(i);
    std::optional<MirScalar> a = scalars.of(operands[0]), b = scalars.of(operands[1]);
    MirRegister r;
    if (!a == !b || (a ? a : b)->symbol >= 0 || !nextRegister(operands[a ? 1 : 0], 0, r) || r.name[0] != '%')
      return std::nullopt;
    auto start = made.find(text.registers.find(r.name));
    MirScalar out = start == made.end() ? MirScalar{text.objects(r.name), 0} : start->second;
    out.byte += (a ? a : b)->byte;
    // of one further away no LUI makes the base
    return signedBits(out.byte + 2048, 32) == out.byte + 2048 ? std::make_optional(out) : std::nullopt;
  }

  const MirScalars &scalars;
  const std::vector<int> &writes;
  MirText &text;
  std::map<int, MirScalar> made;
};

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

  std::vector<MirInstruction> write(std::vector<MirInstruction> &block) {
    out.clear();
    bases.clear();
    for (MirInstruction &i : block) {
      MirRenames own;
      for (const auto &[reg, address] : i.addresses) {
        int64_t near = (address.byte + 2048) & ~(int64_t)4095;
        int base = baseAt(address.symbol, near);
        if (near == address.byte)
          own.push_back({reg, base});
        else
          make(reg, "ADDI", {base}, std::to_string(address.byte - near));
      }
      text.rename(i, own);
      i.addresses.clear();
      for (int d : i.defs) // the bases made of it are of what it held
        for (auto b = bases.begin(); b != bases.end();)
          b = text.objects[b->first.first] == text.registers[d] ? bases.erase(b) : std::next(b);
      out.push_back(std::move(i));
    }
    return std::move(out);
  }

private:
  // The register the byte `near` of `symbol` is in for the rest of the block.
  int baseAt(int symbol, int64_t near) {
    int from = isRegister(symbol, text) ? text.registers.find(text.objects[symbol]) : -1;
    if (from >= 0 && !near)
      return from;
    auto [base, isNew] = bases.try_emplace({symbol, near}, -1);
    if (!isNew)
      return base->second;
    base->second = text.newRegister();
    if (from >= 0) {
      int by = text.newRegister();
      make(by, "LUI", {}, std::to_string(near >> 12 & 0xfffff));
      make(base->second, "ADD", {from, by}, "");
    } else if (startsWith(text.objects[symbol], "%stack.")) {
      make(base->second, "ADDI", {}, text.objects[symbol] + ", " + std::to_string(near));
    } else {
      auto [high, low] = text.addressOperands({symbol, near}, ".L" + function + "_address" + std::to_string(labels++));
      int of = text.newRegister();
      make(of, "AUIPC", {}, high);
      make(base->second, "ADDI", {of}, low);
    }
    return base->second;
  }

  // `op` makes the register `reg` of those `of` and of `more`. It stands `ahead` micro-ops before the instruction next in
  // `out`, but behind the ones that make `of`; behind a call, over which few registers last; and behind a transfer, a
  // wait or a tile's mark (INLINEASM), so that it is of the tile that reads it.
  void make(int reg, std::string_view op, const std::vector<int> &of, const std::string &more) {
    std::string line = "    " + text.registers[reg] + ":gprnox0 = " + std::string(op) + " ";
    for (int x : of)
      line += text.registers[x] + (x == of.back() && more.empty() ? "" : ", ");
    auto isRead = [&](int d) { return std::find(of.begin(), of.end(), d) != of.end(); };
    size_t at = out.size();
    for (int between = 0; at && between < ahead; between += out[--at].op->microOps)
      if (out[at - 1].op->calls || out[at - 1].op->name == "INLINEASM" ||
          std::any_of(out[at - 1].defs.begin(), out[at - 1].defs.end(), isRead))
        break;
    out.insert(out.begin() + at, text.scalar(line + more, op, reg, of));
  }

  MirText &text;
  const std::string &function;
  int ahead, labels = 0;
  std::vector<MirInstruction> out;              // the block's, so far
  std::map<std::pair<int, int64_t>, int> bases; // the block's, by the object and the byte
};

} // namespace

void foldAddresses(MirFunction &f, MirText &text) {
  std::vector<int> writes(text.registers.size());
  for (const MirBlock &b : f.blocks)
    for (const MirInstruction &i : b.instructions)
      for (int d : i.defs)
        ++writes[d];
  const MirScalars scalars = scalarsOf(f, text, writes);
  auto addressIn = [&](int reg) {
    auto got = scalars.held.find(reg);
    return got != scalars.held.end() && got->second.symbol >= 0 ? &got->second : nullptr;
  };
  for (MirBlock &b : f.blocks) {
    FromRegisters fromRegisters(scalars, writes, text);
    for (MirInstruction &i : b.instructions) {
      fromRegisters.pass(i);
      // not a reader: what makes an address, and a branch, as nothing may come between two
      if ((i.defs.size() == 1 && addressIn(i.defs[0])) || holds(i.text, "%bb."))
        continue;
      std::map<int, int> own; // an address's register -> the reader's
      std::vector<int> from;  // the registers they are made from: the reader stays behind what makes those
      for (int u : i.uses) {
        const MirScalar *address = addressIn(u), *accessed = fromRegisters.accessed(i, u);
        if (own.count(u) || !(address || accessed))
          continue;
        own[u] = text.newRegister();
        i.addresses.push_back({own[u], address ? *address : *accessed});
        if (!address)
          from.push_back(text.registers.find(text.objects[accessed->symbol]));
      }
      text.rename(i, {own.begin(), own.end()});
      i.uses.insert(i.uses.end(), from.begin(), from.end());
    }
  }
  dropUnread(f, text);
}

void materializeAddresses(MirFunction &f, MirText &text, const std::string &function, int ahead) {
  Writer writer(text, function, ahead);
  for (MirBlock &b : f.blocks)
    b.instructions = writer.write(b.instructions);
}

} // namespace pytorchsim
