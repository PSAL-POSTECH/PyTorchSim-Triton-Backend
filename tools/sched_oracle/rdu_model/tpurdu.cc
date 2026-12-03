// libtpurdu.so (an example machine): the TPU v6e's special-function, misc and matrix units, and a reduce unit in the XLU's place.
#include "vcix_cp_base.hpp"

#include "tpu/machine.hpp"
#include "tpu/misc.hpp"
#include "tpu/mxu.hpp"
#include "tpu/sfu.hpp"
#include "rdu.hpp"

namespace {

// The v6e's MXU shape, as examples/tpuv6e's Shape states it.
struct Shape {
  static constexpr uint32_t REGISTERS = 2;
  static constexpr uint64_t SLOTS = 2;
  static constexpr bool WORD_A_CYCLE = true;
  static constexpr uint32_t INT8_MACS = 2;
};

class Tpurdu final : public tpu::Coprocessor {
 public:
  const char *name() const override { return "tpurdu"; }

 private:
  rdu::Rdu rdu_{*this, "RDU"};
  tpu::Sfu sfu_{*this, "TPUV6E_SFU"};
  tpu::Misc misc_{*this, "TPUV6E_MISC"};
  tpu::Mxu<Shape> mxu_{*this, "TPUV6E_MXU"};
};

}  // namespace

VCIX_CP_REGISTER(Tpurdu)
