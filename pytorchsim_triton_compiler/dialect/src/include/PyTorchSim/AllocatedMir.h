#ifndef PYTORCHSIM_ALLOCATEDMIR_H
#define PYTORCHSIM_ALLOCATEDMIR_H

#include "PyTorchSim/OrderRun.h"

#include <deque>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// An instruction of llc's machine IR (MIR, its text after the registers are given) and what it touches: registers, bytes
// of memory, the slot it issues on. Rematerialize.cpp and OrderAllocated.cpp read and write a function through these.
namespace pytorchsim {

// Names as numbers, in the order they are met.
class Names {
public:
  int operator()(std::string_view name);
  int find(std::string_view name) const; // -1: not met
  const std::string &operator[](int n) const { return names[n]; }
  int size() const { return names.size(); }

private:
  std::deque<std::string> names; // `of` points into them
  std::unordered_map<std::string_view, int> of;
};

enum class MirKind { valu, load, store, vset, other };

// What a machine operation is, by its name. The micro-ops are gem5's: one a register of its group; twice that between two
// widths, one more for a compare, one a pair of registers for a gather. The scheduler before llc counts one a register for
// each (Sched.micro_ops): it sees ops, not yet the instructions they become.
struct MirOperation {
  std::string name;
  MirKind kind = MirKind::other;
  int microOps = 0;
  bool late = false;         // its result is its last micro-op's
  int classCycles = 0;       // of its latency class (scheduler.LATENCY_KEYS)
  bool known = false;        // it touches nothing its operands do not name
  bool pops = false;         // its result comes from a unit
  int loads = 0, stores = 0; // the registers a load, a store of whole registers moves
  bool moves = false;        // it copies such a group
  bool makesScalar = false;  // of constants, a constant
  bool calls = false;
};

struct MirAccess {
  bool plain;    // false: no plain access, and nothing below is said
  bool writes;
  int object;    // -1: not said
  int64_t first; // its first byte
  int64_t bytes; // -1: not said
};

struct MirInstruction {
  std::string text;
  const MirOperation *op = nullptr;
  std::vector<int> defs, uses; // registers
  std::vector<MirAccess> memory;
  MirKind kind = MirKind::other; // a load's or a store's by what it accesses
  bool stays = false;            // it may not move
};

using MirRenames = std::vector<std::pair<int, int>>; // (register, the one it becomes)

// The names and the operations of one MIR text, and the reading of its lines.
class MirText {
public:
  // `classes`: the cycles of each latency class.
  MirText(int vlen, std::unordered_map<std::string, int> classes) : vlen(vlen), classes(std::move(classes)) {}

  MirInstruction read(std::string_view line);
  // A known scalar operation that accesses no memory, of what it defines and uses.
  MirInstruction scalar(std::string text, std::string_view op, int def, std::vector<int> uses);
  // Its scalar registers by other names, of what it defines and of what it uses.
  void rename(MirInstruction &i, const MirRenames &defs, const MirRenames &uses);
  // The registers a MIR register covers; x0 holds nothing.
  const std::vector<int> &covered(std::string_view name);
  const MirOperation &operation(std::string_view name);

  const int vlen;
  Names registers, objects;

private:
  const MirAccess &access(std::string_view operand);

  std::unordered_map<std::string, int> classes;
  std::unordered_map<std::string, MirOperation> operations;
  std::unordered_map<std::string, std::vector<int>> covers;
  std::unordered_map<std::string, MirAccess> accesses;
};

// A register as it stands in a text: where its flags start, where its `$` is, its name.
struct MirRegister {
  size_t start, dollar;
  std::string_view flags, name;
};

// The first register of `text` from `from` on; false when there is none.
bool nextRegister(std::string_view text, size_t from, MirRegister &got);
// (what stands before the first `by`, what stands behind it).
std::pair<std::string_view, std::string_view> partition(std::string_view s, std::string_view by);
std::string_view strip(std::string_view s);
// `s` cut at its commas outside every bracket.
std::vector<std::string_view> splitOperands(std::string_view s);
// The memory operands of the text behind an instruction's ` :: `, their brackets with them.
std::vector<std::string_view> memoryOperands(std::string_view s);
bool readInteger(std::string_view s, int64_t &value); // all of `s`, a minus before it or not

inline bool startsWith(std::string_view s, std::string_view with) { return s.substr(0, with.size()) == with; }
inline bool endsWith(std::string_view s, std::string_view with) {
  return s.size() >= with.size() && s.substr(s.size() - with.size()) == with;
}
inline bool holds(std::string_view s, std::string_view what) { return s.find(what) != std::string_view::npos; }
inline bool isWord(char c) { return isalnum((unsigned char)c) || c == '_'; }
inline bool isDigit(char c) { return c >= '0' && c <= '9'; }

} // namespace pytorchsim

#endif
