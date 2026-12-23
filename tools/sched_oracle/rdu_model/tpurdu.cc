// libtpurdu.so (an example machine): the TPU v6e's special-function, misc and matrix units, and a reduce unit in the XLU's place.
#include "cp.hpp"

#include "tpu/machine.hpp"
#include "tpu/misc.hpp"
#include "tpu/mxu.hpp"
#include "tpu/sfu.hpp"
#include "rdu.hpp"

namespace {

// The MXU's shape is the machine description's (tpu_mxu_registers, tpu_mxu_issue_slots, ...), as for libtpuv6e.so.
class Tpurdu final : public cp::Model {
 public:
  Tpurdu() : cp::Model("tpurdu") {}

 private:
  rdu::Rdu rdu_{*this, "RDU"};
  tpu::Sfu sfu_{*this, "TPUV6E_SFU"};
  tpu::Misc misc_{*this, "TPUV6E_MISC"};
  tpu::Mxu mxu_{*this, "TPUV6E_MXU"};
};

}  // namespace

CP_REGISTER_MODEL(Tpurdu)
