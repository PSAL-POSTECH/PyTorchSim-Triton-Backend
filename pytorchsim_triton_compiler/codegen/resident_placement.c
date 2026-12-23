/* The kernel's resident tensors, one region of every lane's bank each, at the addresses the launch gives
   (PYTORCHSIM_RESIDENT_FILE): before the grid each region is zeroed and a read one filled from its image, after
   it a written one is gathered into its argument's DRAM buffer, which main() dumps. Untimed: the timed binary
   only maps its regions. Failures exit 3, named. */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "resident_placement.h"

static void pytorchsim_resident_refuse(const char *what, const char *name) {
  fprintf(stderr, "torchsim wrapper: resident %s: %s\n", name, what);
  exit(3);
}

/* Whether a and b are the same string, as tensor_placement.c asks it: gcc's inlined strcmp has a vfirst.m. */
static int pytorchsim_resident_same(const char *a, const char *b) {
  const volatile char *x = a, *y = b;
  for (; *x && *x == *y; ++x, ++y) {
  }
  return *x == *y;
}

/* The launch's line for each resident, in order: `name lane_offset lane_bytes image`, image "-" when the kernel
   reads none. */
void pytorchsim_read_residents(int n, pytorchsim_resident *r) {
  FILE *f = fopen(PYTORCHSIM_RESIDENT_FILE, "r");
  if (!f) pytorchsim_resident_refuse("the launch has no " PYTORCHSIM_RESIDENT_FILE, r[0].name);
  for (int i = 0; i < n; ++i) {
    char name[256];
    unsigned long long at, bytes;
    if (fscanf(f, "%255s %llu %llu %1023s", name, &at, &bytes, r[i].image) != 4)
      pytorchsim_resident_refuse("no line `name lane_offset lane_bytes image` for it", r[i].name);
    if (!pytorchsim_resident_same(name, r[i].name)) pytorchsim_resident_refuse("another argument's line in its place", r[i].name);
    if (bytes != r[i].lane_bytes) pytorchsim_resident_refuse("a line of another size", r[i].name);
    if (at + bytes > PYTORCHSIM_SPAD_LANE_BYTES) pytorchsim_resident_refuse("past its bank's end", r[i].name);
    if (r[i].read == pytorchsim_resident_same(r[i].image, "-"))
      pytorchsim_resident_refuse(r[i].read ? "it is read and has no image" : "an image nothing reads", r[i].name);
    *r[i].at = PYTORCHSIM_SPAD_BASE + at;
  }
  char more[2];
  if (fscanf(f, "%1s", more) == 1) pytorchsim_resident_refuse("a line more than the kernel has residents", r[n - 1].name);
  fclose(f);
}

/* Each run of `r` that is contiguous both in its storage and in a bank, copied from `flat` to the banks or back:
   placement's lane_of and lane_offset. */
static void pytorchsim_resident_move(const pytorchsim_resident *r, char *flat, int fill) {
  int64_t numel = 1;
  for (int k = 0; k < r->rank; ++k) numel *= r->extent[k];
  int64_t run = r->rank > 1 && r->stride[r->rank - 1] == 1 ? r->extent[r->rank - 1] : 1;
  for (int64_t i = 0; i < numel; i += run) {
    int64_t lane = 0, depth = 0, index = 0, left = i;
    for (int k = r->rank - 1; k >= 0; --k) {
      index += left % r->extent[k] * r->stride[k];
      left /= r->extent[k];
    }
    for (int k = 0; k < r->rank; ++k) {
      int64_t c = index / r->stride[k] % r->extent[k];
      if (k == 0) lane = c % PYTORCHSIM_LANES, depth = c / PYTORCHSIM_LANES;
      else depth = depth * r->extent[k] + c;
    }
    char *bank = (char *)(uintptr_t)(*r->at + lane * PYTORCHSIM_SPAD_LANE_BYTES + depth * r->elem_bytes);
    char *mem = flat + index * r->elem_bytes;
    memcpy(fill ? bank : mem, fill ? mem : bank, run * r->elem_bytes);
  }
}

/* Every region zeroed, then one the kernel reads filled from its image, one of an argument the kernel reads from
   DRAM and leaves resident from that argument's DRAM buffer. */
void pytorchsim_fill_residents(int n, pytorchsim_resident *r) {
  for (int i = 0; i < n; ++i) {
    for (int64_t lane = 0; lane < PYTORCHSIM_LANES; ++lane)
      memset((void *)(uintptr_t)(*r[i].at + lane * PYTORCHSIM_SPAD_LANE_BYTES), 0, r[i].lane_bytes);
    if (r[i].dram_first) pytorchsim_resident_move(&r[i], r[i].dram, 1);
    if (!r[i].read) continue;
    int fd = open(r[i].image, O_RDONLY);
    if (fd == -1) pytorchsim_resident_refuse("cannot open its image", r[i].name);
    if (lseek(fd, 0, SEEK_END) != (off_t)r[i].nbytes) pytorchsim_resident_refuse("its image is not its size", r[i].name);
    lseek(fd, 0, SEEK_SET);
    char *image = malloc(r[i].nbytes);
    if (!image) pytorchsim_resident_refuse("no memory for its image", r[i].name);
    for (uint64_t got = 0; got < r[i].nbytes;) {
      ssize_t k = read(fd, image + got, r[i].nbytes - got);
      if (k <= 0) pytorchsim_resident_refuse("cannot read its image", r[i].name);
      got += k;
    }
    close(fd);
    pytorchsim_resident_move(&r[i], image, 1);
    free(image);
  }
}

/* Each resident the kernel writes, gathered into its argument's DRAM buffer. */
void pytorchsim_gather_residents(int n, pytorchsim_resident *r) {
  for (int i = 0; i < n; ++i)
    if (r[i].written) pytorchsim_resident_move(&r[i], r[i].dram, 0);
}

/* Under gem5, which maps the ELF's sections alone: each region of lane 0's bank mapped where the build puts it. */
void pytorchsim_map_residents(int n, pytorchsim_resident *r, const uint64_t *offset) {
  for (int i = 0; i < n; ++i) {
    uint64_t at = PYTORCHSIM_SPAD_BASE + offset[i], lo = at / 4096 * 4096, hi = (at + r[i].lane_bytes + 4095) / 4096 * 4096;
    register long a0 asm("a0") = (long)lo, a1 asm("a1") = (long)(hi - lo), a2 asm("a2") = 3, a3 asm("a3") = 0x32;
    register long a4 asm("a4") = -1, a5 asm("a5") = 0, a7 asm("a7") = 222;
    asm volatile("ecall" : "+r"(a0) : "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a7) : "memory");
    if (a0 != (long)lo) pytorchsim_resident_refuse("cannot map its region", r[i].name);
    *r[i].at = at;
  }
}
