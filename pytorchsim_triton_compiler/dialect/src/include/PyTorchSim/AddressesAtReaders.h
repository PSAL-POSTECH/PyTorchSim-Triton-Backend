#ifndef PYTORCHSIM_ADDRESSESATREADERS_H
#define PYTORCHSIM_ADDRESSESATREADERS_H

#include "PyTorchSim/AllocatedMir.h"

#include <string>

namespace pytorchsim {

// An address made just before each instruction that reads it (AddressesAtReaders.cpp), in two halves: what orders the
// instructions between them meets neither what makes such an address nor a register that holds it.

// Each instruction of `f` that reads an address reads a register of its own for it, which nothing makes yet
// (MirInstruction::addresses). What then nothing reads goes.
void nameAddresses(MirFunction &f, MirText &text);

// Every address the instructions of `f` still hold, made `ahead` micro-ops before the one that holds it.
void makeAddresses(MirFunction &f, MirText &text, const std::string &function, int ahead);

} // namespace pytorchsim

#endif
