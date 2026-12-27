// What pipeline/codegen/riscv/addresses_at_readers.py says of llc's MIR before its registers are given, done.
//
// An address is a global's and a byte from there. One ADDI adds -2048 to 2047, so it makes any address within 2 KB of a
// base, the address of a multiple of 4 KB from the global. In a block short of registers each instruction that reads an
// address gets such an ADDI of its own, and the block one base for each 4 KB it reads, by AUIPC and ADDI where it first
// does. What nothing reads any more goes.
#include "PyTorchSim/AddressesAtReaders.h"
#include "PyTorchSim/AllocatedMir.h"

#include <algorithm>
#include <map>

namespace pytorchsim {
namespace {

// The scalars llc has registers for at once: the core's 32, less x0 and the stack, the global and the thread pointer.
constexpr size_t kScalars = 28;

// The class the text `s` gives its register `r`, as where a virtual one is written; empty when it gives none.
std::string_view classOf(std::string_view s, const MirRegister &r) {
  std::string_view behind = s.substr(r.end());
  if (!startsWith(behind, ":"))
    return {};
  size_t end = 1;
  while (end < behind.size() && isWord(behind[end]))
    ++end;
  return behind.substr(1, end - 1);
}

// The blocks of `f` that hold more scalars at once than there are registers for, of those their own instructions read or make: one that
// only lasts over a block llc puts by for it, once however often the block runs.
std::vector<MirBlock *> shortOfRegisters(MirFunction &f, const MirText &text) {
  std::set<int> scalars;
  for (const MirBlock &b : f.blocks)
    for (const MirInstruction &i : b.instructions) {
      std::string_view body = partition(i.text, " :: ").first;
      MirRegister r;
      for (size_t from = 0; nextRegister(body, from, r); from = r.end())
        if (startsWith(classOf(body, r), "gpr"))
          scalars.insert(text.registers.find(r.name));
    }
  std::vector<std::set<int>> behind = readBehind(f.blocks, scalars, {});
  std::vector<MirBlock *> out;
  for (size_t b = 0; b < f.blocks.size(); ++b) {
    const std::vector<MirInstruction> &instructions = f.blocks[b].instructions;
    std::set<int> held;
    for (const MirInstruction &i : instructions)
      for (const std::vector<int> *registers : {&i.defs, &i.uses})
        for (int r : *registers)
          if (behind[b].count(r))
            held.insert(r);
    size_t most = held.size();
    for (size_t k = instructions.size(); k--; most = std::max(most, held.size())) {
      for (int d : instructions[k].defs)
        held.erase(d);
      for (int u : instructions[k].uses)
        if (scalars.count(u))
          held.insert(u);
    }
    if (most > kScalars)
      out.push_back(&f.blocks[b]);
  }
  return out;
}

// Whether `i` only makes a scalar, in a virtual register that may become any of the core's, or any but x0.
bool onlyMakesScalar(const MirInstruction &i) {
  MirRegister to;
  if (!i.op->makesScalar || i.stays || i.defs.size() != 1 || !nextRegister(i.text, 0, to))
    return false;
  std::string_view in = classOf(i.text, to);
  return in == "gpr" || in == "gprnox0";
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

// Blocks of one function written again, one after the other, their addresses in registers of their own.
class Writer {
public:
  Writer(MirText &text, const std::string &function, int ahead) : text(text), function(function), ahead(ahead) {}

  std::vector<MirInstruction> out; // the block's, so far

  std::vector<MirInstruction> endBlock() {
    bases.clear();
    return std::move(out);
  }

  // The register `address` is in for the instruction next in `out`.
  int makeAddress(const MirScalar &address) {
    int64_t near = (address.byte + 2048) & ~(int64_t)4095;
    auto [base, isNew] = bases.try_emplace({address.symbol, near}, -1);
    if (isNew) {
      std::string label = ".L" + function + "_address" + std::to_string(made);
      auto [high, low] = text.addressOperands({address.symbol, near}, label);
      base->second = make("ADDI", make("AUIPC", -1, high), low);
    }
    return near == address.byte ? base->second : make("ADDI", base->second, std::to_string(address.byte - near));
  }

private:
  // The register `op` makes of the one `of` (none: -1) and of `more`. It stands `ahead` micro-ops before the
  // instruction next in `out`, but behind the one that makes `of`; behind a call, over which few registers last; and
  // behind a transfer, a wait or a tile's mark (INLINEASM), so that it is of the tile that reads it.
  int make(std::string_view op, int of, const std::string &more) {
    std::string name = "%address" + std::to_string(made++);
    std::string line = "    " + name + ":gprnox0 = " + std::string(op) + " ";
    std::vector<int> uses;
    if (of >= 0) {
      uses = {of};
      line += text.registers[of] + ", ";
    }
    size_t at = out.size();
    for (int between = 0; at && between < ahead; between += out[--at].op->microOps)
      if (out[at - 1].op->calls || out[at - 1].op->name == "INLINEASM" || (of >= 0 && out[at - 1].defs == uses))
        break;
    int reg = text.registers(name);
    out.insert(out.begin() + at, text.scalar(line + more, op, reg, uses));
    return reg;
  }

  MirText &text;
  const std::string &function;
  int ahead, made = 0;
  std::map<std::pair<int, int64_t>, int> bases; // the block's, by the global and the byte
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

std::string rewriteFunction(std::string_view body, const std::string &name, MirText &text, int ahead) {
  MirFunction f = readFunction(body, text);
  std::vector<MirBlock *> blocks = shortOfRegisters(f, text);
  if (blocks.empty())
    return std::string(body);
  std::unordered_map<int, MirScalar> addresses = addressesOf(f, text);
  Writer writer(text, name, ahead);
  for (MirBlock *b : blocks) {
    for (MirInstruction &i : b->instructions) {
      std::map<int, int> own; // an address's register -> the reader's
      // not a reader: what makes an address, and a branch, as nothing may come between two
      if (!(i.defs.size() == 1 && addresses.count(i.defs[0])) && !holds(i.text, "%bb."))
        for (int u : i.uses)
          if (auto address = addresses.find(u); address != addresses.end() && !own.count(u))
            own[u] = writer.makeAddress(address->second);
      text.rename(i, {}, {own.begin(), own.end()});
      writer.out.push_back(std::move(i));
    }
    b->instructions = writer.endBlock();
  }
  dropUnread(f, text);
  return writeFunction(f, [&](int at) {
    std::vector<std::string> lines;
    for (MirInstruction &i : f.blocks[at].instructions)
      lines.push_back(std::move(i.text));
    return lines;
  });
}

} // namespace

std::string addressesAtReaders(const std::string &mir, int vlen, int width,
                               const std::unordered_map<std::string, int> &classes) {
  MirText text(vlen, classes);
  int ahead = width * classes.at("scalar_int"); // what the core issues while an ADDI's result gets ready
  return withBodies(mir, [&](std::string_view body, const std::string &name) {
    return rewriteFunction(body, name, text, ahead);
  });
}

} // namespace pytorchsim
