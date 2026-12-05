/* The tensors of a host run: each argument in memory of its own, its .raw read in when the kernel reads it and
   zero otherwise, with a margin of zeros around it so that a descriptor's reach past an edge reads what QEMU's
   mapped DRAM gives (zeros), not an unmapped page. Failures exit 3, named. */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#define PYTORCHSIM_MARGIN 65536ULL

static void pytorchsim_refuse(const char *what, const char *name) {
  fprintf(stderr, "torchsim host wrapper: %s %s\n", what, name);
  exit(3);
}

void pytorchsim_place_tensors(int n, const char *const *names, const uint64_t *nbytes,
                              const unsigned char *is_read, char *const *paths, void **at) {
  for (int i = 0; i < n; ++i) {
    char *buffer = calloc(1, nbytes[i] + 2 * PYTORCHSIM_MARGIN);
    if (!buffer) pytorchsim_refuse("has no memory for", names[i]);
    at[i] = buffer + PYTORCHSIM_MARGIN;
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
