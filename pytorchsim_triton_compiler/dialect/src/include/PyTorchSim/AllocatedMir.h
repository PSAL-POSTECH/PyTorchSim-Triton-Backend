#ifndef PYTORCHSIM_ALLOCATEDMIR_H
#define PYTORCHSIM_ALLOCATEDMIR_H

#include "PyTorchSim/OrderRun.h"

#include <deque>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// An instruction of llc's machine IR (MIR, its text) and what it touches: registers, bytes of memory, the slot it issues
// on. AddressesAtReaders.cpp reads and writes a function through these before its registers are given, Rematerialize.cpp
// and OrderAllocated.cpp after.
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

struct MirScalar { // the address of a global, or a constant (symbol -1), and a byte from there
  int symbol;
  int64_t byte;
};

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
  // What the AUIPC and the ADDI that make the address `of` stand on, the first one's label `label`: all of the first's
  // operands, and those of the second behind the register the first makes.
  std::pair<std::string, std::string> addressOperands(const MirScalar &of, const std::string &label) const;
  // The registers a MIR register covers; x0 holds nothing, a virtual one covers itself.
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

// The scalars known, by the registers they are in.
class MirScalars {
public:
  explicit MirScalars(MirText &text) : text(text) {}

  std::optional<MirScalar> in(int reg) const;
  std::optional<MirScalar> of(std::string_view operand) const; // of a register, or an integer
  // What an instruction that makesScalar makes. An address is the ADDI's that adds its low part, not the AUIPC's.
  std::optional<MirScalar> made(const MirInstruction &i);

  std::unordered_map<int, MirScalar> held;

private:
  MirText &text;
  std::unordered_map<std::string, MirScalar> high; // by the label of the instruction that makes its high part
};

struct MirBlock {
  int number;
  std::vector<int> liveIns, successors;
  std::vector<MirInstruction> instructions;
};

struct MirFunction {
  std::vector<MirBlock> blocks;
  std::vector<std::pair<int, std::vector<std::string_view>>> layout; // (a block's place or -1, the lines before it)
};

MirFunction readFunction(std::string_view body, MirText &text);
// The body of `f`, `lines` those of a block's instructions, by its place.
std::string writeFunction(const MirFunction &f, const std::function<std::vector<std::string>(int)> &lines);
// For each block, by its place, the registers of `which` that are read behind it before they are written again; behind a
// return, `atReturn` are.
std::vector<std::set<int>> readBehind(const std::vector<MirBlock> &blocks, const std::set<int> &which,
                                      const std::set<int> &atReturn);
// The MIR text `mir`, the body of each function as `of` gives it, from the body and the function's name.
std::string withBodies(const std::string &mir,
                       const std::function<std::string(std::string_view, const std::string &)> &of);

// A register as it stands in a text: where its flags start, where its name does, which for a virtual one is its `%`.
struct MirRegister {
  size_t start, at;
  std::string_view flags, name;

  size_t end() const { return at + name.size(); }
};

// The first register of `text` from `from` on; false when there is none.
bool nextRegister(std::string_view text, size_t from, MirRegister &got);
// (what stands before the first `by`, what stands behind it).
std::pair<std::string_view, std::string_view> partition(std::string_view s, std::string_view by);
std::string_view strip(std::string_view s);
// `s` cut at its commas outside every bracket.
std::vector<std::string_view> splitOperands(std::string_view s);
std::vector<std::string_view> operandsOf(const MirInstruction &i); // the text behind its operation, so cut
// The memory operands of the text behind an instruction's ` :: `, their brackets with them.
std::vector<std::string_view> memoryOperands(std::string_view s);
bool readInteger(std::string_view s, int64_t &value); // all of `s`, a minus before it or not
int64_t signedBits(__int128 x, int bits);             // the signed number the low `bits` of `x` are

inline bool startsWith(std::string_view s, std::string_view with) { return s.substr(0, with.size()) == with; }
inline bool endsWith(std::string_view s, std::string_view with) {
  return s.size() >= with.size() && s.substr(s.size() - with.size()) == with;
}
inline bool holds(std::string_view s, std::string_view what) { return s.find(what) != std::string_view::npos; }
inline bool isWord(char c) { return isalnum((unsigned char)c) || c == '_'; }
inline bool isDigit(char c) { return c >= '0' && c <= '9'; }

} // namespace pytorchsim

#endif
