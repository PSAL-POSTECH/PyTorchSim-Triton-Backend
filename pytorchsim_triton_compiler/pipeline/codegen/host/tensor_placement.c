/* The tensors of a host run laid out as the RISC-V driver lays them out in DRAM (tensor_layout.h), in one zeroed
   page-aligned buffer of the same size in place of DRAM from PYTORCHSIM_DRAM_BASE: arguments that share a storage
   share bytes, the buffer's start in PYTORCHSIM_DRAM_BUFFER. An argument's .raw is read in when the kernel reads
   it, else zero. Failures exit 3, named. */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void pytorchsim_refuse(const char *what, const char *name) {
  fprintf(stderr, "torchsim host wrapper: %s %s\n", what, name);
  exit(3);
}

#include "../placement_file.h"
#include "../tensor_layout.h"

uint64_t PYTORCHSIM_DRAM_BUFFER;

void pytorchsim_place_tensors(int n, const char *const *names, const uint64_t *nbytes,
                              const unsigned char *is_read, char *const *paths, void **at) {
  uint64_t addr[n], span[n];
  int given = pytorchsim_read_placement(n, names, nbytes, addr);
  uint64_t top = pytorchsim_lay_out(n, nbytes, given, addr, span);
  void *buffer = NULL;
  if (posix_memalign(&buffer, PYTORCHSIM_PAGE, top ? top : PYTORCHSIM_PAGE))
    pytorchsim_refuse("has no memory for", "the tensors");
  memset(buffer, 0, top);
  PYTORCHSIM_DRAM_BUFFER = (uint64_t)(uintptr_t)buffer;
  for (int i = 0; i < n; ++i) {
    at[i] = (char *)buffer + addr[i];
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
