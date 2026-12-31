#ifndef PYTORCHSIM_ALLOCATEDMIR_H
#define PYTORCHSIM_ALLOCATEDMIR_H

#include <bitset>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

// An instruction of llc's machine IR (MIR, its text) and what it touches: registers, bytes of memory, the slot it
// issues on. OrderAllocated.cpp, OrderRun.cpp, AddressRematerialization.cpp and SpillSlots.cpp read and write a
// function through these.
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

enum class MirKind { valu, load, store, other };

// What a machine operation is, by its name. The micro-ops are gem5's (tests/runtime/micro_op_cases.py counts them
// there): one a register of its group, but more for a compare, a reduction, a gather, two widths and a stride. The
// scheduler before llc counts one a register for each (Sched.micro_ops): it sees ops, not yet the instructions they
// become.
struct MirOperation {
  std::string name;
  MirKind kind = MirKind::other;
  int microOps = 0;
  bool late = false;         // its result is its last micro-op's
  bool merges = false;       // which reads what the others made
  bool serial = false;       // each micro-op reads what the one before it made
  int classCycles = 0;       // of its latency class (scheduler.LATENCY_KEYS)
  bool known = false;        // it touches nothing its operands do not name
  bool unit = false;         // an instruction of the accelerator's
  int group = 0, over = 1;   // its register group, `group` registers or a part of one; 0: its name states none
  int ratio = 0;             // of an element's bits to its group, where its name states that alone
  bool anyWidth = false;     // an element's bits are its access's own, not the vector configuration's
  bool unitStride = false;   // its access starts at its address and reaches no further than its group
  bool ties = false;         // its result may be its first vector operand's register by definition
  int loads = 0, stores = 0; // the registers a load, a store of whole registers moves
  bool makesScalar = false;  // of constants, a constant
  bool integer = false;      // the integer units': it can use what one issued in its cycle makes
  bool calls = false;
  bool masked = false;       // it reads a mask, its last vector operand
};

constexpr int kVectors = 256; // vector registers at the most: the first of all registers' numbers
constexpr int kMasks = 16;    // of those, the first an instruction can read its mask from

using MirVectors = std::bitset<kVectors>; // a bit for each vector register

struct MirVector { // a vector operand: v`first` and those behind it
  int first, registers;
  bool defines, reads; // the result; an operand whose content counts (none that is `undef`)
  bool renamable;      // any other of its class would do as well, llc says
  bool dead;           // a result nothing reads
  bool mask = false;   // what it reads its mask from
};

// What an instruction asks of the vector configuration (vl, vtype); 0: nothing.
struct MirConfiguration {
  int64_t length = 0; // elements, or minus the register that holds them
  int ratio = 0;      // of an element's bits to the registers of a group
  int width = 0;      // an element's bits
};

struct MirAccess {
  bool plain;    // false: no plain access, and nothing below is said
  bool writes;
  int object;    // -1: not said
  int64_t first; // its first byte
  int64_t bytes; // -1: not said
};

// The address of a global or a stack object, or what a virtual register holds, and a byte from there; a constant: the
// byte, its symbol -1.
struct MirScalar {
  int symbol; // of MirText::objects, a register by its name
  int64_t byte;
};

struct MirInstruction {
  std::string text;
  const MirOperation *op = nullptr;
  std::vector<int> defs, uses;    // registers, but for the vector ones
  std::vector<MirVector> vectors; // its vector operands, in the text's order
  MirConfiguration asks;
  std::vector<MirAccess> memory;
  std::vector<std::pair<int, MirScalar>> addresses; // (a register it uses that nothing makes yet, its address)
  MirKind kind = MirKind::other;                    // a load's or a store's by what it accesses
  int unitInstruction = -1;                         // which of its function's instructions of units it is; -1: none
  bool stays = false;                               // nothing may pass it
};

using MirRenames = std::vector<std::pair<int, int>>; // (register, the one it becomes)

// The names and the operations of one MIR text, and the reading of its lines.
class MirText {
public:
  // `classes`: the cycles of each latency class; one not in it is ready at once.
  MirText(int vlen, std::unordered_map<std::string, int> classes);

  MirInstruction read(std::string_view line);
  // A known scalar operation that accesses no memory, of what it defines and uses.
  MirInstruction scalar(std::string text, std::string_view op, int def, std::vector<int> uses);
  // Scalar registers it uses by other names.
  void rename(MirInstruction &i, const MirRenames &uses);
  // Its vector operands as `vectors` has them, each of as many registers as before.
  void renameVectors(MirInstruction &i, const std::vector<MirVector> &vectors);
  // A virtual register none of the functions read has.
  int newRegister() { return covered("%" + std::to_string(virtuals))[0]; }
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
  MirConfiguration configuration(std::string_view of, const MirOperation &op);

  int64_t virtuals = 0; // above the number of every virtual register met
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
  std::vector<int> successors; // their places
  MirVectors entering;         // a bit for each vector register that holds something in front of it
  std::vector<MirInstruction> instructions;
};

struct MirFunction {
  std::vector<MirBlock> blocks;
  std::vector<std::pair<int, std::vector<std::string_view>>> layout; // (a block's place or -1, the lines before it)
};

// The function of the text `body`; `before`, what stands before that, lists its registers.
MirFunction readFunction(std::string_view before, std::string_view body, MirText &text);
std::string writeFunction(const MirFunction &f); // its body
// The bits of the vector registers an operand names.
inline MirVectors bitsOf(const MirVector &v) { return MirVectors((1ull << v.registers) - 1) << v.first; }
// What an instruction writes and reads, added to the two lists.
using MirTouched = std::function<void(const MirInstruction &, std::vector<int> &writes, std::vector<int> &reads)>;
// For each block, by its place, what is read behind it before it is written again.
std::vector<std::set<int>> readBehind(const std::vector<MirBlock> &blocks, const MirTouched &touched);
// The MIR text `mir`, what stands before each function's body and the body as `of` gives them, from both and its name.
std::string withFunctions(const std::string &mir,
                          const std::function<std::pair<std::string, std::string>(
                              std::string_view before, std::string_view body, const std::string &name)> &of);

// What an instruction tells its unit: its form as VCIX names it (`v.iv`), the integers it gives in the text's order,
// the registers of each vector it makes and reads, how many elements of each (0: not known), and an element's bits.
struct UnitInstruction {
  std::string form;
  std::vector<int64_t> fields;
  std::vector<int> made, read;
  int64_t length;
  int width;
};
struct UnitBlock { // those of a block, in its order, and the places of its successors
  std::vector<UnitInstruction> instructions;
  std::vector<int> successors;
};
std::vector<UnitBlock> unitBlocks(const MirFunction &f);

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
