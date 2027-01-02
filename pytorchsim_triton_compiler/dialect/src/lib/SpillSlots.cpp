// llc lets spilled vectors that are not held at the same time share their bytes of the frame, by what it noted while
// it gave the registers. The text a second run of llc starts from has none of that, and there each would keep bytes
// of its own. So they are laid out here, in the order the instructions are left in: two slots share bytes unless one
// is written while the other is to be read.
//
// The scratchpad stores only so many registers a cycle. A slot of more is cut into slots of so many, so that other work
// can go between them.
//
// The bytes are cut into objects one ADDI reaches all of from their start, so a block has one base for each it reads
// (AddressRematerialization.cpp). Where a slot is longer than that, each keeps the object llc gave it.
#include "PyTorchSim/OrderAllocated.h"

#include <algorithm>
#include <map>
#include <tuple>

namespace pytorchsim {
namespace {

constexpr int kReach = 2048; // an ADDI's: 0 to 2047 bytes
constexpr std::string_view kObject = "%stack.";

struct Slot {
  int registers;
  std::vector<std::pair<int, int>> held; // where it is: (the instruction behind which, the one from which on not)
  int at = -1;                           // its first register of those laid out
  std::vector<int> windows; // which of the runs of `each` accesses of all slots access it, in order
};

int64_t numberBehind(std::string_view s, std::string_view name) {
  int64_t n = -1;
  readInteger(partition(partition(s, name).second, ",").first, n);
  return n;
}

// The slot of `slots` that `i` loads or stores all of and names nowhere else; -1: none.
int accessed(const MirInstruction &i, const std::map<int, Slot> &slots, const MirText &text) {
  int registers = i.op->loads + i.op->stores;
  if (!registers || i.memory.size() != 1 || i.memory[0].object < 0)
    return -1;
  std::string_view address = operandsOf(i)[i.op->stores ? 1 : 0];
  int64_t number;
  if (address != text.objects[i.memory[0].object] || !startsWith(address, kObject) ||
      !readInteger(address.substr(kObject.size()), number))
    return -1;
  auto slot = slots.find(number);
  return slot != slots.end() && slot->second.registers == registers ? number : -1;
}

// Fills `held` and `windows` of each of `slots`, the instructions numbered through the blocks. A slot is held nowhere in a
// block without instructions, whose number is the next one's.
void findHeldTogether(const MirFunction &f, std::map<int, Slot> &slots, int each, const MirText &text) {
  std::vector<std::set<int>> held =
      readBehind(f.blocks, [&](const MirInstruction &i, std::vector<int> &writes, std::vector<int> &reads) {
        if (int n = accessed(i, slots, text); n >= 0)
          (i.op->stores ? writes : reads).push_back(n);
      });
  int accesses = 0;
  for (const MirBlock &b : f.blocks)
    for (const MirInstruction &i : b.instructions)
      if (int n = accessed(i, slots, text); n >= 0) {
        std::vector<int> &windows = slots.at(n).windows;
        if (int window = accesses++ / each; windows.empty() || windows.back() != window)
          windows.push_back(window);
      }
  int begin = 0;
  for (size_t b = 0; b < f.blocks.size(); ++b) {
    const std::vector<MirInstruction> &block = f.blocks[b].instructions;
    if (block.empty())
      continue;
    int end = begin + block.size();
    std::map<int, int> until; // of each slot still to be read, by when
    for (int n : held[b])
      until[n] = end;
    for (int k = end; k-- > begin;) {
      const MirInstruction &i = block[k - begin];
      int n = accessed(i, slots, text);
      if (n < 0)
        continue;
      auto of = until.emplace(n, i.op->loads ? k : k + 1).first; // one stored and not read takes its bytes too
      if (i.op->loads)
        continue;
      slots.at(n).held.push_back({k, of->second});
      until.erase(of);
    }
    for (auto [n, last] : until)
      slots.at(n).held.push_back({begin, std::max(last, begin + 1)});
    begin = end;
  }
}

// Whether a register that is taken over `taken`, none of which meet, is free all over `held`.
bool isFree(const std::map<int, int> &taken, const std::vector<std::pair<int, int>> &held) {
  return std::none_of(held.begin(), held.end(), [&](const auto &h) {
    auto next = taken.lower_bound(h.second);
    return next != taken.begin() && std::prev(next)->second > h.first;
  });
}

// Gives each of `slots` its registers, the largest first and those of a size in the order they are first accessed, at a
// multiple of its size. An object of `each` registers has one base, made again where it was not used for long: a slot
// goes to the object most of whose slots are accessed when it is, of those with room beside all it is held with.
// Returns how many are laid out.
int layOut(std::map<int, Slot> &slots, int each) {
  std::vector<std::tuple<int, int, int>> inOrder;
  for (const auto &[n, slot] : slots)
    inOrder.push_back({-slot.registers, slot.windows.empty() ? 0 : slot.windows[0], n});
  std::sort(inOrder.begin(), inOrder.end());
  int most = 0;
  std::vector<std::set<int>> windows;    // of each object, those of its slots
  std::vector<std::map<int, int>> taken; // of each register, where the slots given it are held: from, until
  for (auto [size, window, n] : inOrder) {
    Slot &slot = slots.at(n);
    int shared = -1;
    for (size_t object = 0; object < windows.size(); ++object) {
      int together = std::count_if(slot.windows.begin(), slot.windows.end(),
                                   [&](int w) { return windows[object].count(w); });
      if (together <= shared)
        continue;
      for (int at = object * each, end = at + each; at + slot.registers <= end; at += slot.registers)
        if (std::all_of(taken.begin() + at, taken.begin() + at + slot.registers,
                        [&](const auto &of) { return isFree(of, slot.held); })) {
          slot.at = at, shared = together;
          break;
        }
    }
    if (slot.at < 0) {
      slot.at = windows.size() * each;
      windows.emplace_back();
      taken.resize(windows.size() * each);
    }
    for (int k = slot.at; k < slot.at + slot.registers; ++k)
      taken[k].insert(slot.held.begin(), slot.held.end());
    windows[slot.at / each].insert(slot.windows.begin(), slot.windows.end());
    most = std::max(most, slot.at + slot.registers);
  }
  return most;
}

// The stack objects a function lists before its body, and those of them that are `slots`: the spilled vectors it only
// loads and stores whole.
struct StackObjects {
  StackObjects(std::string_view before, const MirFunction &f, const MirText &text) : head(before) {
    size_t list = before.rfind("\nstack:");
    if (list == std::string_view::npos)
      return;
    list = before.find('\n', list + 1) + 1;
    head = before.substr(0, list);
    tail = before.substr(list);
    while (startsWith(tail, "  - { id: ")) {
      std::string_view entry = entries.emplace_back(tail.substr(0, tail.find(" }\n") + 3));
      tail.remove_prefix(entry.size());
      int number = numberBehind(entry, "{ id: ");
      next = std::max(next, number + 1);
      // the size of a scalable object is that of registers of 64 bits
      if (holds(entry, "type: spill-slot") && holds(entry, "stack-id: scalable-vector"))
        slots[number] = {(int)numberBehind(entry, " size: ") / 8, {}};
    }
    for (const MirBlock &b : f.blocks)
      for (const MirInstruction &i : b.instructions)
        for (size_t at = i.text.find(kObject); at != std::string::npos; at = i.text.find(kObject, at + 1)) {
          int n = std::stoi(i.text.substr(at + kObject.size()));
          if (accessed(i, slots, text) != n)
            slots.erase(n);
        }
  }

  // The text they were read from, with slots of `sizes` registers, numbered from `next` on, in place of `slots`.
  std::string with(const std::vector<int> &sizes) const {
    std::string out(head);
    for (std::string_view entry : entries)
      if (!slots.count(numberBehind(entry, "{ id: ")))
        out.append(entry);
    for (size_t k = 0; k < sizes.size(); ++k)
      out.append("  - { id: " + std::to_string(next + k) + ", type: spill-slot, size: " + std::to_string(8 * sizes[k]) +
                 ", alignment: 8, stack-id: scalable-vector }\n");
    return out.append(tail);
  }

  std::string_view head, tail;
  std::vector<std::string_view> entries;
  std::map<int, Slot> slots;
  int next = 0; // above every object's number
};

// The line that stores `v` to slot `number`, or loads it from there.
std::string spill(bool stores, const MirVector &v, int number) {
  std::string many = std::to_string(v.registers), slot = std::string(kObject) + std::to_string(number),
              name = std::string(v.renamable ? "renamable " : "") + "$v" + std::to_string(v.first) +
                     (v.registers > 1 ? "m" + many : ""),
              bytes = " (<vscale x 1 x s" + std::to_string(64 * v.registers) + ">) ", end = slot + ", align 8)";
  return stores ? "    VS" + many + "R_V " + name + ", " + slot + " :: (store" + bytes + "into " + end
                : "    " + name + " = VL" + many + "RE8_V " + slot + " :: (load" + bytes + "from " + end;
}

} // namespace

std::string splitSlots(std::string_view before, MirFunction &f, MirText &text, int registers) {
  StackObjects stack(before, f, text);
  std::map<int, int> parts; // of each slot to be cut, the number of its first part's
  std::vector<int> sizes;
  for (auto s = stack.slots.begin(); s != stack.slots.end();) {
    int many = s->second.registers / registers;
    if (many <= 1) {
      s = stack.slots.erase(s);
      continue;
    }
    parts[s++->first] = stack.next + sizes.size();
    sizes.insert(sizes.end(), many, registers);
  }
  for (MirBlock &b : f.blocks) {
    std::vector<MirInstruction> out;
    uint32_t written = b.entering; // the registers that hold something
    for (MirInstruction &i : b.instructions) {
      uint32_t makes = 0, loses = 0; // llc counts registers with a result nothing reads as holding nothing
      for (const MirVector &v : i.vectors)
        (v.dead ? loses : makes) |= v.defines ? bitsOf(v) : 0;
      if (i.op->calls)
        written = 0;
      if (int n = accessed(i, stack.slots, text); n < 0) {
        out.push_back(std::move(i));
      } else {
        MirVector part = i.vectors[0];
        part.registers = registers;
        for (int k = parts[n]; part.first < i.vectors[0].first + i.vectors[0].registers; ++k, part.first += registers)
          if (i.op->loads || (written & bitsOf(part))) // llc takes no store of what nothing was written to
            out.push_back(text.read(spill(i.op->stores, part, k)));
      }
      written = (written & ~loses) | makes;
    }
    b.instructions = std::move(out);
  }
  return stack.with(sizes);
}

std::string shareSlots(std::string_view before, MirFunction &f, MirText &text) {
  StackObjects stack(before, f, text);
  std::map<int, Slot> &slots = stack.slots;
  int each = kReach * 8 / text.vlen; // registers of an object
  if (slots.empty() || std::any_of(slots.begin(), slots.end(), [&](auto &s) { return s.second.registers > each; }))
    return std::string(before);
  findHeldTogether(f, slots, each, text);
  std::vector<int> sizes;
  for (int registers = layOut(slots, each); registers > 0; registers -= each)
    sizes.push_back(std::min(registers, each));
  for (MirBlock &b : f.blocks)
    for (MirInstruction &i : b.instructions) {
      int n = accessed(i, slots, text);
      if (n < 0)
        continue;
      std::string line = i.text, name = std::string(kObject) + std::to_string(n),
                  object = std::string(kObject) + std::to_string(stack.next + slots[n].at / each);
      int64_t byte = slots[n].at % each * text.vlen / 8;
      int address = text.newRegister();
      line.replace(line.rfind(name), name.size(), object + (byte ? " + " + std::to_string(byte) : ""));
      line.replace(line.find(name), name.size(), text.registers[address]);
      i = text.read(line);
      i.addresses = {{address, {text.objects(object), byte}}};
    }
  return stack.with(sizes);
}

} // namespace pytorchsim
