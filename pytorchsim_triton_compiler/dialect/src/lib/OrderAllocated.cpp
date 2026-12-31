// What pipeline/codegen/riscv/order_allocated.py says of llc's MIR behind its vectors' registers, done.
#include "PyTorchSim/OrderAllocated.h"
#include "PyTorchSim/AddressRematerialization.h"

#include <algorithm>

namespace pytorchsim {

// Puts the instructions of `f` in the order the core is through with them soonest, between those that stay.
static void orderInstructions(MirFunction &f, MirText &text, const CoreIssue &core,
                              const std::vector<UnitFacts> &units) {
  int parts = 0;
  for (const UnitFacts &u : units)
    for (const UnitHold &h : u.holds)
      parts = std::max(parts, h.part + 1);
  auto given = [&](const MirInstruction &i) {
    return RunInstruction(i, i.unitInstruction < 0 ? nullptr : &units.at(i.unitInstruction), core);
  };
  std::vector<std::set<int>> behind =
      readBehind(f.blocks, [](const MirInstruction &i, std::vector<int> &writes, std::vector<int> &reads) {
        for (const MirVector &v : i.vectors)
          for (int r = v.first; r < v.first + v.registers; ++r)
            if (v.defines || v.reads)
              (v.defines ? writes : reads).push_back(r);
      });
  for (size_t b = 0; b < f.blocks.size(); ++b) {
    std::vector<MirInstruction> &block = f.blocks[b].instructions, out;
    std::vector<MirVectors> read(block.size() + 1); // from each instruction on, before it is written
    for (int r : behind[b])
      read.back().set(r);
    for (size_t k = block.size(); k--;) {
      MirVectors writes, reads;
      for (const MirVector &v : block[k].vectors)
        (v.defines ? writes : reads) |= v.defines || v.reads ? bitsOf(v) : MirVectors();
      read[k] = (read[k + 1] & ~writes) | reads;
    }
    RunClock clock(core, parts);
    out.reserve(block.size());
    for (size_t at = 0; at < block.size(); ++at) {
      std::vector<RunInstruction> run;
      size_t first = at;
      for (; at < block.size() && !block[at].stays; ++at)
        run.push_back(given(block[at]));
      for (int k : orderRun(run, read[at], core, clock)) {
        MirInstruction &i = block[first + k];
        text.renameVectors(i, run[k].vectors);
        out.push_back(std::move(i));
      }
      if (at < block.size()) {
        clock.issue(given(block[at]));
        out.push_back(std::move(block[at]));
      }
    }
    block = std::move(out);
  }
}

std::string orderAllocated(const std::string &mir, int vlen, const CoreIssue &core, int together,
                           const std::unordered_map<std::string, int> &classes,
                           const std::function<std::vector<UnitFacts>(const std::vector<UnitBlock> &)> &units) {
  MirText text(vlen, classes);
  int ahead = core.width * classes.at("scalar_int"); // what the core issues while an ADDI's result gets ready
  return withFunctions(mir, [&](std::string_view before, std::string_view body, const std::string &name) {
    MirFunction f = readFunction(before, body, text);
    std::string changed = splitSlots(before, f, text, together);
    foldAddresses(f, text);
    orderInstructions(f, text, core, units(unitBlocks(f)));
    changed = shareSlots(changed, f, text);
    materializeAddresses(f, text, name, ahead);
    return std::make_pair(changed, writeFunction(f));
  });
}

} // namespace pytorchsim
