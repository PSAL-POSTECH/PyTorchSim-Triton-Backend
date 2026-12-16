// libtpusau.so (an example machine): the TPU v6e's special-function, misc and matrix units, and a systolic attention
// unit (sau.hpp) in the XLU's place -- the same encodings the example reduce unit takes in libtpurdu.so.
#include "cp.hpp"

#include "tpu/machine.hpp"
#include "tpu/misc.hpp"
#include "tpu/mxu.hpp"
#include "tpu/sfu.hpp"
#include "sau.hpp"

namespace {

// The MXU's shape is the machine description's (tpu_mxu_registers, tpu_mxu_issue_slots, ...), as for libtpuv6e.so.
class Tpusau final : public cp::Model {
 public:
  Tpusau() : cp::Model("tpusau") {}

 private:
  sau::Sau sau_{*this, "SAU"};
  tpu::Sfu sfu_{*this, "TPUV6E_SFU"};
  tpu::Misc misc_{*this, "TPUV6E_MISC"};
  tpu::Mxu mxu_{*this, "TPUV6E_MXU"};
};

}  // namespace

CP_REGISTER_MODEL(Tpusau)
