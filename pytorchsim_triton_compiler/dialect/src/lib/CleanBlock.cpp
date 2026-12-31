// The two walks that clean an unrolled block of the unit scheduler (schedule_unit_instructions.py): its repeats merged,
// its stores forwarded. What an op reads and writes the caller says, once a form.
#include "PyTorchSim/CleanBlock.h"
#include "PyTorchSim-c/Dialects.h"
#include "PyTorchSim/Sums.h"

#include "mlir/CAPI/IR.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"

#include <map>
#include <unordered_map>

using namespace mlir;

namespace pytorchsim {
namespace {

using Key = std::vector<const void *>;
struct KeyHash {
  size_t operator()(const Key &key) const { return llvm::hash_combine_range(key.begin(), key.end()); }
};

/// The ops of a block with the caller's answers, each kept.
class Asked {
public:
  Asked(Block &block, const CleanQuery &query) : query(query) {
    std::vector<MlirOperation> wrapped;
    for (Operation &op : block) {
      ops.push_back(&op);
      wrapped.push_back(wrap(&op));
    }
    forms.resize(ops.size());
    pytorchsimOpForms(wrapped.data(), wrapped.size(), forms.data());
  }

  const OpFacts &facts(size_t i) {
    auto [it, fresh] = said.try_emplace(forms[i]);
    if (fresh)
      it->second = query.facts(ops[i]);
    return it->second;
  }

  const Buffers &buffers(Value v) {
    auto it = named.find(v);
    if (it == named.end())
      it = named.try_emplace(v, query.buffers(v)).first;
    return it->second;
  }

  Value at(Operation *op, int position) {
    int operands = op->getNumOperands();
    return position < operands ? op->getOperand(position) : op->getResult(position - operands);
  }

  /// Calls `write` with each buffer op `i` may write; false: it may write any.
  template <typename Write>
  bool written(size_t i, Write write) {
    if (ops[i]->getNumRegions()) {
      std::optional<std::vector<int>> under = query.writtenUnder(ops[i]);
      if (!under)
        return false;
      llvm::for_each(*under, write);
      return true;
    }
    const OpFacts &f = facts(i);
    if (!f.writes)
      return false;
    if (f.writesArguments)
      write(0);
    for (int position : *f.writes)
      llvm::for_each(buffers(at(ops[i], position)).numbers, write);
    return true;
  }

  std::vector<Operation *> ops;
  std::vector<int> forms;

private:
  const CleanQuery &query;
  std::unordered_map<int, OpFacts> said;
  llvm::DenseMap<Value, Buffers> named;
};

/// The elements an access takes: `length` from `start` on along the line of one variable address and element type.
struct Run {
  int buffer;
  std::pair<decltype(Sum::terms), Type> line;
  int64_t start, length;
  VectorType type;
};

/// The run a read or write of consecutive elements of one buffer takes, if it is one whose address is known.
std::optional<Run> runOf(Operation *op, const OpFacts &f, Asked &asked, Sums &sums) {
  if (f.view < 0)
    return std::nullopt;
  Value view = op->getOperand(f.view);
  const std::vector<int> &buffers = asked.buffers(view).numbers;
  if (buffers.size() != 1 || buffers[0] == 0)
    return std::nullopt;
  SmallVector<int64_t> strides;
  int64_t offset;
  auto memref = dyn_cast<MemRefType>(view.getType());
  if (!memref || failed(memref.getStridesAndOffset(strides, offset)) || strides.empty() || strides.back() != 1 ||
      ShapedType::isDynamic(offset) || llvm::any_of(strides, ShapedType::isDynamic))
    return std::nullopt;
  Sum address;
  address.constant = offset;
  for (int d = 0; d < f.rank; ++d)
    address.add(sums.of(op->getOperand(f.view + 1 + d)), strides[d]);
  auto type = cast<VectorType>(op->getNumResults() ? op->getResult(0).getType() : op->getOperand(0).getType());
  return Run{buffers[0], {address.terms, type.getElementType()}, address.constant, type.getDimSize(0), type};
}

/// The registers that the values of `ops`, a block's, take at each of them, but for constants, made where read.
class LiveRegisters {
public:
  LiveRegisters(Block &block, const std::vector<Operation *> &ops, const RegisterFile &file)
      : file(file), live(ops.size()) {
    for (auto [i, op] : llvm::enumerate(ops))
      at[op] = i;
    for (auto [i, op] : llvm::enumerate(ops))
      for (Value v : op->getResults())
        if (int size = op->hasTrait<OpTrait::ConstantLike>() ? 0 : sizeOf(v)) {
          size_t end = i;
          for (Operation *user : v.getUsers())
            end = std::max(end, at.lookup(block.findAncestorOpInBlock(*user)));
          until[v] = end;
          hold(size, i, end);
        }
  }

  /// Whether the registers also hold `value` until `read`, which then need not load it: if so, they do.
  bool extend(Value value, Operation *read) {
    auto it = until.find(value);
    if (it == until.end())
      return true;
    size_t start = it->second, end = std::max(start, at.lookup(read));
    int size = sizeOf(value), most = 0;
    for (size_t k = start; k < end; ++k)
      most = std::max(most, live[k]);
    if (start < end && most + size > file.count)
      return false;
    hold(size, start, end);
    it->second = std::max(start, until.lookup(read->getResult(0)));
    return true;
  }

private:
  /// The registers `v` takes; 0 of one that is no vector.
  int sizeOf(Value v) const {
    auto type = dyn_cast<VectorType>(v.getType());
    if (!type)
      return 0;
    int64_t width = type.getElementType().isIntOrFloat() ? type.getElementTypeBitWidth() : 64;
    return llvm::divideCeil(type.getNumElements() * width, file.bits);
  }

  void hold(int size, size_t start, size_t end) {
    for (size_t k = start; k < end; ++k)
      live[k] += size;
  }

  RegisterFile file;
  std::vector<int> live;
  llvm::DenseMap<Operation *, size_t> at;
  llvm::DenseMap<Value, size_t> until; ///< the place of the last op that reads it
};

} // namespace

std::vector<Operation *> mergeRepeats(Block &block, const CleanQuery &query) {
  Asked asked(block, query);
  std::unordered_map<Key, Operation *, KeyHash> held;
  std::unordered_map<int, std::vector<Key>> reading; // the keys of the reads held, by buffer
  llvm::DenseSet<Value> splats;
  std::vector<Operation *> unused;
  auto isVector = [](Value v) { return isa<VectorType>(v.getType()); };
  for (auto [i, op] : llvm::enumerate(asked.ops)) {
    const OpFacts &f = asked.facts(i);
    std::vector<int> read;
    bool global = false;
    if (f.merges && !f.value) {
      for (int position : f.reads) {
        const Buffers &from = asked.buffers(asked.at(op, position));
        read.insert(read.end(), from.numbers.begin(), from.numbers.end());
        global |= from.global;
      }
      if (llvm::is_contained(read, 0))
        read.clear();
      else if (global)
        read.push_back(0);
    }
    if (read.empty() && !(f.value && f.merges)) {
      auto drop = [&](int buffer) {
        auto it = reading.find(buffer);
        if (it == reading.end())
          return;
        for (const Key &key : it->second)
          held.erase(key);
        reading.erase(it);
      };
      if (!asked.written(i, drop))
        while (!reading.empty())
          drop(reading.begin()->first);
      continue;
    }
    if (read.empty() && llvm::all_of(op->getOperands(), [&](Value v) { return !isVector(v) || splats.contains(v); })) {
      bool made = false;
      for (Value v : op->getResults())
        if (isVector(v)) {
          splats.insert(v);
          made = true;
        }
      if (made && op->getNumOperands())
        continue;
    }
    Key key{reinterpret_cast<const void *>(static_cast<intptr_t>(asked.forms[i]))};
    for (Value v : op->getOperands())
      key.push_back(v.getAsOpaquePointer());
    auto [it, fresh] = held.try_emplace(key, op);
    if (!fresh) {
      op->replaceAllUsesWith(it->second->getResults());
      unused.push_back(op);
      continue;
    }
    for (int buffer : read)
      reading[buffer].push_back(key);
  }
  return unused;
}

Forwarded forwardStores(Block &block, const CleanQuery &query, const RegisterFile &registers) {
  /// The stores held of one buffer, all of one line, no two of which meet, by start.
  struct Held {
    decltype(Run::line) line;
    std::map<int64_t, std::pair<VectorType, Value>> stores;
    size_t since;
  };
  Asked asked(block, query);
  LiveRegisters live(block, asked.ops, registers);
  Sums sums;
  std::unordered_map<int, Held> held;
  Forwarded out;
  for (auto [i, op] : llvm::enumerate(asked.ops)) {
    const OpFacts &f = asked.facts(i);
    if (f.value)
      continue;
    std::optional<Run> run = runOf(op, f, asked, sums);
    if (!run) {
      if (!asked.written(i, [&](int buffer) { held.erase(buffer); }))
        held.clear();
      continue;
    }
    Held &of = held.try_emplace(run->buffer, Held{run->line, {}, i}).first->second;
    if (op->getNumResults()) {
      auto it = of.line == run->line ? of.stores.find(run->start) : of.stores.end();
      if (it != of.stores.end() && it->second.first == run->type && live.extend(it->second.second, op)) {
        op->getResult(0).replaceAllUsesWith(it->second.second);
        out.unused.push_back(op);
      }
      continue;
    }
    if (of.line != run->line) {
      of.line = run->line;
      of.stores.clear();
    }
    auto first = of.stores.lower_bound(run->start);
    if (first != of.stores.begin()) {
      auto before = std::prev(first);
      if (before->first + before->second.first.getDimSize(0) > run->start)
        first = before;
    }
    of.stores.erase(first, of.stores.lower_bound(run->start + run->length));
    if (f.whole)
      of.stores.try_emplace(run->start, run->type, op->getOperand(0));
  }
  std::vector<std::pair<size_t, int>> order;
  for (auto &[buffer, of] : held)
    order.emplace_back(of.since, buffer);
  llvm::sort(order);
  for (auto [since, buffer] : order)
    out.buffers.push_back(buffer);
  return out;
}

} // namespace pytorchsim
