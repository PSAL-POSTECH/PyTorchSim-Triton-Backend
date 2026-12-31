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

namespace pytorchsim {
namespace {

constexpr int kReach = 2048; // an ADDI's: 0 to 2047 bytes
constexpr std::string_view kObject = "%stack.";

// A set of slots' numbers, a bit each: thousands may be held at once, and then each of them together with all others.
class SlotSet {
public:
  void insert(int n) {
    if (n / 64 >= (int)words.size())
      words.resize(n / 64 + 1);
    words[n / 64] |= uint64_t(1) << n % 64;
  }
  void erase(int n) {
    if (n / 64 < (int)words.size())
      words[n / 64] &= ~(uint64_t(1) << n % 64);
  }
  template <typename F> void each(F f) const {
    for (size_t w = 0; w < words.size(); ++w)
      for (uint64_t left = words[w]; left; left &= left - 1)
        f((int)w * 64 + __builtin_ctzll(left));
  }

private:
  std::vector<uint64_t> words;
};

struct Slot {
  int registers;
  SlotSet heldWith; // the slots held somewhere together with it
  int at = -1;      // its first register of those laid out
};

// `slots` by their numbers.
std::vector<Slot *> byNumber(std::map<int, Slot> &slots) {
  std::vector<Slot *> out(slots.empty() ? 0 : slots.rbegin()->first + 1);
  for (auto &[n, slot] : slots)
    out[n] = &slot;
  return out;
}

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

// Fills `heldWith` of each of `slots`.
void findHeldTogether(const MirFunction &f, std::map<int, Slot> &slots, const MirText &text) {
  std::vector<Slot *> numbered = byNumber(slots);
  std::vector<std::set<int>> behind =
      readBehind(f.blocks, [&](const MirInstruction &i, std::vector<int> &writes, std::vector<int> &reads) {
        if (int n = accessed(i, slots, text); n >= 0)
          (i.op->stores ? writes : reads).push_back(n);
      });
  for (size_t b = 0; b < f.blocks.size(); ++b) {
    SlotSet held;
    for (int n : behind[b])
      held.insert(n);
    for (size_t k = f.blocks[b].instructions.size(); k--;) {
      const MirInstruction &i = f.blocks[b].instructions[k];
      int n = accessed(i, slots, text);
      if (n < 0)
        continue;
      if (i.op->loads) {
        held.insert(n);
        continue;
      }
      held.erase(n);
      held.each([&](int o) {
        numbered[n]->heldWith.insert(o);
        numbered[o]->heldWith.insert(n);
      });
    }
  }
}

// Gives each of `slots` its registers, the largest first, each the first free of all it is held with, at a multiple of
// its size. Returns how many are laid out.
int layOut(std::map<int, Slot> &slots) {
  std::vector<Slot *> numbered = byNumber(slots);
  std::vector<std::pair<int, int>> largestFirst;
  for (const auto &[n, slot] : slots)
    largestFirst.push_back({-slot.registers, n});
  std::sort(largestFirst.begin(), largestFirst.end());
  int most = 0;
  for (auto [size, n] : largestFirst) {
    Slot &slot = *numbered[n];
    std::vector<char> taken(most + slot.registers); // the registers of those it is held with
    slot.heldWith.each([&](int o) {
      if (const Slot &other = *numbered[o]; other.at >= 0)
        std::fill_n(taken.begin() + other.at, other.registers, true);
    });
    int at = 0;
    while (at < most && std::any_of(taken.begin() + at, taken.begin() + std::min(at + slot.registers, most),
                                    [](char is) { return is; }))
      at += slot.registers;
    slot.at = at;
    most = std::max(most, at + slot.registers);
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
    MirVectors written = b.entering; // the registers that hold something
    for (MirInstruction &i : b.instructions) {
      MirVectors makes, loses; // llc counts registers with a result nothing reads as holding nothing
      for (const MirVector &v : i.vectors)
        (v.dead ? loses : makes) |= v.defines ? bitsOf(v) : MirVectors();
      if (i.op->calls)
        written.reset();
      if (int n = accessed(i, stack.slots, text); n < 0) {
        out.push_back(std::move(i));
      } else {
        MirVector part = i.vectors[0];
        part.registers = registers;
        for (int k = parts[n]; part.first < i.vectors[0].first + i.vectors[0].registers; ++k, part.first += registers)
          if (i.op->loads || (written & bitsOf(part)).any()) // llc takes no store of what nothing was written to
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
  findHeldTogether(f, slots, text);
  std::vector<int> sizes;
  for (int registers = layOut(slots); registers > 0; registers -= each)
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
