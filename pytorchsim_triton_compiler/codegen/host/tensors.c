/* The tensors of a host run: one buffer holding every argument at the placement file's offsets (arguments that share
   a storage share bytes, as in QEMU's DRAM), else each in its own memory, a margin of zeros around it as QEMU's mapped
   DRAM has. An argument's .raw is read in when the kernel reads it, else zero. Failures exit 3, named. */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define PYTORCHSIM_MARGIN 65536ULL

static void pytorchsim_refuse(const char *what, const char *name) {
  fprintf(stderr, "torchsim host wrapper: %s %s\n", what, name);
  exit(3);
}

#include "../placement_file.h"

void pytorchsim_place_tensors(int n, const char *const *names, const uint64_t *nbytes,
                              const unsigned char *is_read, char *const *paths, void **at) {
  uint64_t addr[n], lo = UINT64_MAX, hi = 0;
  int given = pytorchsim_read_placement(n, names, nbytes, addr);
  char *shared = NULL;
  if (given) {
    for (int i = 0; i < n; ++i) {
      if (!nbytes[i]) continue;
      if (addr[i] < lo) lo = addr[i];
      if (addr[i] + nbytes[i] > hi) hi = addr[i] + nbytes[i];
    }
    if (hi < lo) lo = hi = 0;
    shared = calloc(1, hi - lo + 2 * PYTORCHSIM_MARGIN);
    if (!shared) pytorchsim_refuse("has no memory for", "the placed tensors");
  }
  for (int i = 0; i < n; ++i) {
    if (given) {
      at[i] = shared + PYTORCHSIM_MARGIN + (nbytes[i] ? addr[i] - lo : 0);
    } else {
      char *buffer = calloc(1, nbytes[i] + 2 * PYTORCHSIM_MARGIN);
      if (!buffer) pytorchsim_refuse("has no memory for", names[i]);
      at[i] = buffer + PYTORCHSIM_MARGIN;
    }
    if (!paths || !is_read[i] || !nbytes[i]) continue;
    int fd = open(paths[i], O_RDONLY);
    if (fd == -1) pytorchsim_refuse("cannot open", paths[i]);
    if (lseek(fd, 0, SEEK_END) != (off_t)nbytes[i]) pytorchsim_refuse("is not as long as its argument:", paths[i]);
    lseek(fd, 0, SEEK_SET);
    for (uint64_t got = 0; got < nbytes[i];) {
      ssize_t r = read(fd, (char *)at[i] + got, nbytes[i] - got);
      if (r <= 0) pytorchsim_refuse("cannot read", paths[i]);
      got += (uint64_t)r;
    }
    close(fd);
  }
}
