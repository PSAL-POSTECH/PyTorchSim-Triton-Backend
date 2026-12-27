#ifndef PYTORCHSIM_ADDRESSESATREADERS_H
#define PYTORCHSIM_ADDRESSESATREADERS_H

#include <string>
#include <unordered_map>

namespace pytorchsim {

// The MIR text `mir`, before its registers are given, with every function's addresses made at their readers
// (pipeline/codegen/riscv/addresses_at_readers.py). `width`: the micro-ops the core issues a cycle; `classes`: the
// cycles of each latency class.
std::string addressesAtReaders(const std::string &mir, int vlen, int width,
                               const std::unordered_map<std::string, int> &classes);

} // namespace pytorchsim

#endif
