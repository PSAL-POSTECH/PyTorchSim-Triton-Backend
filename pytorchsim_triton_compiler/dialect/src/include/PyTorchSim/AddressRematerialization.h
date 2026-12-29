#ifndef PYTORCHSIM_ADDRESSREMATERIALIZATION_H
#define PYTORCHSIM_ADDRESSREMATERIALIZATION_H

#include "PyTorchSim/AllocatedMir.h"

#include <string>

namespace pytorchsim {

// An address rematerialized for each instruction that reads it (AddressRematerialization.cpp), in two halves: what
// orders the instructions between them meets neither what makes such an address nor a register that holds it.

// Folds each address into the instructions of `f` that read it: each reads a register of its own for it, which nothing
// makes yet (MirInstruction::addresses). What then nothing reads goes.
void foldAddresses(MirFunction &f, MirText &text);

// Materializes every address folded into the instructions of `f`, `ahead` micro-ops before the one that holds it.
void materializeAddresses(MirFunction &f, MirText &text, const std::string &function, int ahead);

} // namespace pytorchsim

#endif
