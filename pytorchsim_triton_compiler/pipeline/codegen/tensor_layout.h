/* Where every codegen's C driver lays the tensors out, relative to the start of its memory: the placement file's
   addresses, else back to back from 0, each span its bytes rounded up to PYTORCHSIM_PAD and each start to
   PYTORCHSIM_FROM_ZERO_ALIGNMENT, which the includer defines. */
#include <stdint.h>

#define PYTORCHSIM_PAGE 4096ULL
#define PYTORCHSIM_PAD 512ULL

static uint64_t pytorchsim_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

/* addr[i] (kept when `given`, else back to back) and span[i] of each argument; returns top, the page-rounded end of
   the last tensor that has bytes. */
static uint64_t pytorchsim_lay_out(int n, const uint64_t *nbytes, int given, uint64_t *addr, uint64_t *span) {
  uint64_t from_zero = 0, top = 0;
  for (int i = 0; i < n; ++i) {
    span[i] = pytorchsim_up(nbytes[i], PYTORCHSIM_PAD);
    if (!given) addr[i] = from_zero;
    from_zero = pytorchsim_up(from_zero + span[i], PYTORCHSIM_FROM_ZERO_ALIGNMENT);
    if (!span[i]) continue;
    uint64_t end = pytorchsim_up(addr[i] + span[i], PYTORCHSIM_PAGE);
    if (end > top) top = end;
  }
  return top;
}
