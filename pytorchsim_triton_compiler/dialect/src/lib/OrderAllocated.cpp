// What pipeline/codegen/riscv/order_allocated.py says of llc's MIR behind its vectors' registers, done.
#include "PyTorchSim/OrderAllocated.h"
#include "PyTorchSim/AddressesAtReaders.h"

#include <algorithm>

namespace pytorchsim {

// Puts the instructions of `f` in the order the core is through with them soonest, between those that stay.
static void orderInstructions(MirFunction &f, const CoreIssue &core, const std::vector<UnitFacts> &units) {
  int parts = 0;
  for (const UnitFacts &u : units)
    for (const UnitHold &h : u.holds)
      parts = std::max(parts, h.part + 1);
  auto given = [&](const MirInstruction &i) {
    return RunInstruction(i, i.unitInstruction < 0 ? nullptr : &units.at(i.unitInstruction), core);
  };
  for (MirBlock &b : f.blocks) {
    std::vector<MirInstruction> &block = b.instructions, out;
    RunClock clock(core, parts);
    out.reserve(block.size());
    for (size_t at = 0; at < block.size(); ++at) {
      std::vector<RunInstruction> run;
      size_t first = at;
      for (; at < block.size() && !block[at].stays; ++at)
        run.push_back(given(block[at]));
      for (int k : orderRun(run, core, clock))
        out.push_back(std::move(block[first + k]));
      if (at < block.size()) {
        clock.issue(given(block[at]));
        out.push_back(std::move(block[at]));
      }
    }
    block = std::move(out);
  }
}

std::string orderAllocated(const std::string &mir, int vlen, const CoreIssue &core,
                           const std::unordered_map<std::string, int> &classes,
                           const std::function<std::vector<UnitFacts>(const std::vector<UnitBlock> &)> &units) {
  MirText text(vlen, classes);
  int ahead = core.width * classes.at("scalar_int"); // what the core issues while an ADDI's result gets ready
  return withFunctions(mir, [&](std::string_view before, std::string_view body, const std::string &name) {
    MirFunction f = readFunction(before, body, text);
    nameAddresses(f, text);
    orderInstructions(f, core, units(unitBlocks(f)));
    std::string changed = shareSlots(before, f, text);
    makeAddresses(f, text, name, ahead);
    return std::make_pair(changed, writeFunction(f));
  });
}

} // namespace pytorchsim
