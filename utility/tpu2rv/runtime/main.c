/* main <in> <out>: put the inputs in the scratchpad as the TPU's DMA leaves them, run the kernel, write its output.
   TIMED: no data; the kernel twice, each between the markers gem5 writes a tile's cycles at. */
#include <stdint.h>
#include <stdio.h>
#include "kernel.S.h"
#define SPAD 0x40000000ul
#define LANES 128ul
#define LANE_BYTES (1024ul * 1024)
void kernel(void);
/* lane 0's, mapped as part of the program: gem5 runs one lane */
char spad_image[SPAD_BYTES] __attribute__((section(".spad,\"aw\",@nobits#"), used));
extern char __start_pytorchsim_compute_kernel[], __stop_pytorchsim_compute_kernel[];
char *const pytorchsim_compute_kernel_range[2] __attribute__((used)) = {__start_pytorchsim_compute_kernel, __stop_pytorchsim_compute_kernel};
int main(int argc, char **argv) {
#ifdef TIMED
  for (long call = 0; call < 2; call++) {
    __asm__ volatile("li a0, 0\n\tmv a1, %0\n\t.insn r CUSTOM_3, 0, 0x40, x0, x0, x0" :: "r"(call) : "a0", "a1", "memory");
    kernel();
    __asm__ volatile(".insn r CUSTOM_3, 0, 0x41, x0, x0, x0" ::: "memory");
  }
#else
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  if (argc < 3 || !in || !out) return 2;
  uint32_t row[LANES];
  for (unsigned i = 0; i < INPUTS; i++)
    for (unsigned w = 0; w < inputs[i].bytes / 4; w++) {
      if (fread(row, 4, LANES, in) != LANES) return 3;
      for (unsigned l = 0; l < LANES; l++) *(volatile uint32_t *)(SPAD + l * LANE_BYTES + inputs[i].at + 4 * w) = row[l];
    }
  kernel();
  for (unsigned i = 0; i < OUTPUTS; i++)
    for (unsigned w = 0; w < outputs[i].bytes / 4; w++) {
      for (unsigned l = 0; l < LANES; l++) row[l] = *(volatile uint32_t *)(SPAD + l * LANE_BYTES + outputs[i].at + 4 * w);
      if (fwrite(row, 4, LANES, out) != LANES) return 4;
    }
  return fclose(out) != 0;
#endif
  return 0;
}
