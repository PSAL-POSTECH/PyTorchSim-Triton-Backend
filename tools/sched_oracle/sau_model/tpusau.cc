// libtpusau.so (an example machine): the TPU v6e's special-function, misc and matrix units, and a systolic attention
// unit (sau.hpp) in the XLU's place -- the same encodings the example reduce unit takes in libtpurdu.so.
#include "vcix_cp_base.hpp"

#include "tpu/machine.hpp"
#include "tpu/misc.hpp"
#include "tpu/mxu.hpp"
#include "tpu/sfu.hpp"
#include "sau.hpp"

namespace {

// The v6e's MXU shape, as examples/tpuv6e's Shape states it.
struct Shape {
  static constexpr uint32_t REGISTERS = 2;
  static constexpr uint64_t SLOTS = 2;
  static constexpr bool WORD_A_CYCLE = true;
  static constexpr uint32_t INT8_MACS = 2;
};

class Tpusau final : public tpu::Coprocessor {
 public:
  const char *name() const override { return "tpusau"; }

 private:
  sau::Sau sau_{*this, "SAU"};
  tpu::Sfu sfu_{*this, "TPUV6E_SFU"};
  tpu::Misc misc_{*this, "TPUV6E_MISC"};
  tpu::Mxu<Shape> mxu_{*this, "TPUV6E_MXU"};
};

}  // namespace

VCIX_CP_REGISTER(Tpusau)
