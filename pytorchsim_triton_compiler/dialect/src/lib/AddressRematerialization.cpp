// llc makes an address once a block and keeps its register from the first instruction that reads it to the last. The
// body of an unrolled loop has an address an access, hundreds of them: those the core has no register for are stored
// in the frame, and the core, which issues in order, waits for each it reads back.
//
// An address is a byte from a global, a stack object, or a register written once whose content is not known (a tile's
// offset), shifted or not; or from the sum of two of them, as a slot's row at such an offset is. One ADDI adds -2048 to
// 2047, so it makes any address within 2 KB of a base, the address of a multiple of 4 KB from the object. Each
// instruction that reads an address gets such an ADDI of its own, and a block one base for each 4 KB it reads. The ADDI
// stands as many micro-ops before its reader as the core issues while its result gets ready: the reader does not wait
// for it, and it holds its register no longer than that. A register written twice, as one a loop carries is, holds a
// known address from where a block writes it to the block's end. An address a branch reads stays. One made of registers
// is made again for vector loads and stores alone: anything else computes with it.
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

// What the bytes of an address are counted from: a symbol as a static address has, the name of a register, one with
// `kShift` and a count behind it, or two of these with `kSum` between them.
constexpr std::string_view kSum = " + ", kShift = " << ";

bool isStatic(std::string_view symbol) { return symbol[0] == '@' || startsWith(symbol, "%stack."); }

std::vector<int> registersOf(std::string_view symbol, const MirText &text) {
  std::vector<int> out;
  auto [one, other] = partition(symbol, kSum);
  for (std::string_view part : {one, other})
    if (!part.empty() && !isStatic(part))
      out.push_back(text.registers.find(partition(part, kShift).first));
  return out;
}

// Whether `i` is a vector load or store.
bool accessesVector(const MirInstruction &i) {
  return !i.vectors.empty() && (i.kind == MirKind::load || i.kind == MirKind::store);
}

// The address `i`, an ADD, an ADDI or an SLLI, makes of registers written once (`writes`) and of what `scalars` holds.
std::optional<MirScalar> madeOfRegisters(const MirInstruction &i, const MirScalars &scalars,
                                         const std::vector<int> &writes, MirText &text) {
  bool shifts = i.op->name == "SLLI";
  if (i.op->name != "ADD" && i.op->name != "ADDI" && !shifts)
    return std::nullopt;
  auto part = [&](std::string_view operand) -> std::optional<MirScalar> {
    MirRegister r;
    if (auto known = scalars.of(operand))
      return known;
    if (!nextRegister(operand, 0, r) || r.name[0] != '%' || writes[text.registers.find(r.name)] != 1)
      return std::nullopt;
    return MirScalar{text.objects(r.name), 0};
  };
  std::vector<std::string_view> operands = operandsOf(i);
  std::optional<MirScalar> a = part(operands.at(0)), b = part(operands.at(1));
  if (shifts) {
    if (!a || !b || a->symbol < 0 || b->symbol >= 0 || b->byte < 0 || b->byte > 31)
      return std::nullopt;
    std::string of = text.objects[a->symbol];
    __int128 byte = (__int128)a->byte << b->byte;
    if (isStatic(of) || holds(of, kSum) || holds(of, kShift) || signedBits(byte, 32) != byte)
      return std::nullopt;
    return MirScalar{text.objects(of + std::string(kShift) + std::to_string(b->byte)), (int64_t)byte};
  }
  if (!a || !b || signedBits((__int128)a->byte + b->byte, 32) != a->byte + b->byte)
    return std::nullopt;
  if (a->symbol >= 0 && b->symbol >= 0) {
    std::string one = text.objects[a->symbol], other = text.objects[b->symbol];
    if ((isStatic(one) && isStatic(other)) || holds(one, kSum) || holds(other, kSum))
      return std::nullopt;
    std::string sum = std::min(one, other) + std::string(kSum) + std::max(one, other);
    return MirScalar{text.objects(sum), a->byte + b->byte};
  }
  return MirScalar{std::max(a->symbol, b->symbol), a->byte + b->byte};
}

// The addresses the instructions of `f` make, by their registers. One written twice holds two values: what reads it
// behind the address of a global or a stack object in the same block reads a register of its own.
std::unordered_map<int, MirScalar> addressesOf(MirFunction &f, MirText &text) {
  std::vector<int> writes(text.registers.size());
  for (const MirBlock &b : f.blocks)
    for (const MirInstruction &i : b.instructions)
      for (int d : i.defs)
        ++writes[d];
  MirScalars scalars(text);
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
      if (writes[reg] == 1) {
        if (value || (value = madeOfRegisters(made, scalars, writes, text)))
          scalars.held[reg] = *value;
      } else if (value && value->symbol >= 0) {
        int copy = text.newRegister();
        scalars.held[copy] = *value;
        own.push_back({reg, copy});
        b.instructions.push_back(text.scalar(text.registers[copy] + ":gpr = ADDI " + text.registers[reg] + ", 0", "ADDI",
                                             copy, {reg}));
      }
    }
  }
  std::unordered_map<int, MirScalar> out;
  for (const auto &[reg, value] : scalars.held)
    if (value.symbol >= 0)
      out.emplace(reg, value);
  return out;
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
      out.push_back(std::move(i));
    }
    return std::move(out);
  }

private:
  // The register the byte `near` of `symbol` is in for the rest of the block.
  int baseAt(int symbol, int64_t near) {
    auto [base, isNew] = bases.try_emplace({symbol, near}, -1);
    if (!isNew)
      return base->second;
    const std::string object = text.objects[symbol]; // a copy: more are named below
    std::vector<int> of = registersOf(object, text);
    auto [one, other] = partition(object, kSum);
    std::string_view shift = partition(object, kShift).second;
    if (!of.empty() && !near && other.empty() && shift.empty())
      return base->second = of[0];
    int reg = text.newRegister();
    base->second = reg;
    if (!of.empty() && near) {
      int from = baseAt(symbol, 0), far = text.newRegister();
      make(far, "LUI", {}, std::to_string(near >> 12 & 0xfffff));
      make(reg, "ADD", {from, far});
    } else if (!other.empty()) {
      int first = baseAt(text.objects(std::string(one)), 0), second = baseAt(text.objects(std::string(other)), 0);
      make(reg, "ADD", {first, second});
    } else if (!of.empty()) {
      make(reg, "SLLI", of, shift);
    } else if (startsWith(object, "%stack.")) {
      make(reg, "ADDI", {}, object + ", " + std::to_string(near));
    } else {
      auto [high, low] = text.addressOperands({symbol, near}, ".L" + function + "_address" + std::to_string(labels++));
      int upper = text.newRegister();
      make(upper, "AUIPC", {}, high);
      make(reg, "ADDI", {upper}, low);
    }
    return reg;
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
  std::vector<MirInstruction> out;              // the block's, so far
  std::map<std::pair<int, int64_t>, int> bases; // the block's, by the object and the byte
};

} // namespace

void foldAddresses(MirFunction &f, MirText &text) {
  std::unordered_map<int, MirScalar> addresses = addressesOf(f, text);
  for (MirBlock &b : f.blocks)
    for (MirInstruction &i : b.instructions) {
      // not a reader: what makes an address, and a branch, as nothing may come between two
      if ((i.defs.size() == 1 && addresses.count(i.defs[0])) || holds(i.text, "%bb."))
        continue;
      std::map<int, int> own;  // an address's register -> the reader's
      std::vector<int> behind; // the registers its addresses are made of: it stays behind what makes those
      for (int u : i.uses)
        if (auto address = addresses.find(u); address != addresses.end() && !own.count(u)) {
          std::vector<int> of = registersOf(text.objects[address->second.symbol], text);
          if (!of.empty() && !accessesVector(i))
            continue;
          own[u] = text.newRegister();
          i.addresses.push_back({own[u], address->second});
          behind.insert(behind.end(), of.begin(), of.end());
        }
      text.rename(i, {own.begin(), own.end()});
      i.uses.insert(i.uses.end(), behind.begin(), behind.end());
    }
  dropUnread(f, text);
}

void materializeAddresses(MirFunction &f, MirText &text, const std::string &function, int ahead) {
  Writer writer(text, function, ahead);
  for (MirBlock &b : f.blocks)
    b.instructions = writer.write(b.instructions);
}

} // namespace pytorchsim
