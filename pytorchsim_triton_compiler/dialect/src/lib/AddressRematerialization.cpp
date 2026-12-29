// llc makes an address once a block and keeps its register from the first instruction that reads it to the last. The
// body of an unrolled loop has an address an access, hundreds of them: those the core has no register for are stored
// in the frame, and the core, which issues in order, waits for each it reads back.
//
// An address is a global's or a stack object's and a byte from there. One ADDI adds -2048 to 2047, so it makes any
// address within 2 KB of a base, the address of a multiple of 4 KB from the object. Each instruction that reads an
// address gets such an ADDI of its own, and a block one base for each 4 KB it reads. The ADDI stands as many micro-ops
// before its reader as the core issues while its result gets ready: the reader does not wait for it, and it holds its
// register no longer than that. An address whose register is written twice stays, and so does one a branch reads.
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

// The addresses the instructions of `f` make, by their registers. One written twice holds two values: it is not told.
std::unordered_map<int, MirScalar> addressesOf(const MirFunction &f, MirText &text) {
  std::vector<int> writes(text.registers.size());
  for (const MirBlock &b : f.blocks)
    for (const MirInstruction &i : b.instructions)
      for (int d : i.defs)
        ++writes[d];
  MirScalars scalars(text);
  for (const MirBlock &b : f.blocks)
    for (const MirInstruction &i : b.instructions)
      if (onlyMakesScalar(i) && writes[i.defs[0]] == 1)
        if (auto value = scalars.made(i))
          scalars.held[i.defs[0]] = *value;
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
          make(reg, "ADDI", base, std::to_string(address.byte - near));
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
    base->second = text.newRegister();
    if (startsWith(text.objects[symbol], "%stack.")) {
      make(base->second, "ADDI", -1, text.objects[symbol] + ", " + std::to_string(near));
    } else {
      auto [high, low] = text.addressOperands({symbol, near}, ".L" + function + "_address" + std::to_string(labels++));
      int of = text.newRegister();
      make(of, "AUIPC", -1, high);
      make(base->second, "ADDI", of, low);
    }
    return base->second;
  }

  // `op` makes the register `reg` of the one `of` (none: -1) and of `more`. It stands `ahead` micro-ops before the
  // instruction next in `out`, but behind the one that makes `of`; behind a call, over which few registers last; and
  // behind a transfer, a wait or a tile's mark (INLINEASM), so that it is of the tile that reads it.
  void make(int reg, std::string_view op, int of, const std::string &more) {
    std::string line = "    " + text.registers[reg] + ":gprnox0 = " + std::string(op) + " ";
    std::vector<int> uses;
    if (of >= 0) {
      uses = {of};
      line += text.registers[of] + ", ";
    }
    size_t at = out.size();
    for (int between = 0; at && between < ahead; between += out[--at].op->microOps)
      if (out[at - 1].op->calls || out[at - 1].op->name == "INLINEASM" || (of >= 0 && out[at - 1].defs == uses))
        break;
    out.insert(out.begin() + at, text.scalar(line + more, op, reg, uses));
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
      std::map<int, int> own; // an address's register -> the reader's
      for (int u : i.uses)
        if (auto address = addresses.find(u); address != addresses.end() && !own.count(u)) {
          own[u] = text.newRegister();
          i.addresses.push_back({own[u], address->second});
        }
      text.rename(i, {own.begin(), own.end()});
    }
  dropUnread(f, text);
}

void materializeAddresses(MirFunction &f, MirText &text, const std::string &function, int ahead) {
  Writer writer(text, function, ahead);
  for (MirBlock &b : f.blocks)
    b.instructions = writer.write(b.instructions);
}

} // namespace pytorchsim
