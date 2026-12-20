/* The launch's placement file, one line per argument (`name addr bytes align role`): shared by the tensor placement
   of every codegen's C driver, which defines pytorchsim_refuse and PYTORCHSIM_PLACEMENT_FILE before including it. */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

/* Whether a and b are the same string, read through volatile so gcc neither inlines strcmp nor vectorizes the
   loop: either brings in vfirst.m, which the functional model does not take. */
static int pytorchsim_same(const char *a, const char *b) {
  const volatile char *x = a, *y = b;
  for (; *x && *x == *y; ++x, ++y) {
  }
  return *x == *y;
}

/* The placement file's addresses into addr, one line per argument in order, refused unless each line names its
   argument with its size and no line is left over (TOGSim refuses the same); 0 when there is no file. */
static int pytorchsim_read_placement(int n, const char *const *names, const uint64_t *nbytes,
                                     uint64_t *addr) {
  int fd = open(PYTORCHSIM_PLACEMENT_FILE, O_RDONLY);
  if (fd == -1) return 0;
  off_t len = lseek(fd, 0, SEEK_END);
  char *text = malloc(len + 1);
  if (!text) pytorchsim_refuse("has no memory to read", PYTORCHSIM_PLACEMENT_FILE);
  lseek(fd, 0, SEEK_SET);
  for (off_t got = 0, r; got < len; got += r)
    if ((r = read(fd, text + got, len - got)) <= 0)
      pytorchsim_refuse("cannot read", PYTORCHSIM_PLACEMENT_FILE);
  close(fd);
  text[len] = 0;
  char *s = text;
  for (int i = 0; i < n; ++i) {
    char name[256];
    unsigned long long a, b, align;
    char role[16];
    int used = 0;
    if (sscanf(s, " %255s %llu %llu %llu %15s%n", name, &a, &b, &align, role, &used) != 5)
      pytorchsim_refuse("has no line `name addr bytes align role` for", names[i]);
    if (!pytorchsim_same(name, names[i])) pytorchsim_refuse("names another argument in the line of", names[i]);
    if (b != nbytes[i]) pytorchsim_refuse("gives another size in the line of", names[i]);
    addr[i] = a;
    s += used;
  }
  for (; *s; ++s)
    if (*s != ' ' && *s != '\t' && *s != '\r' && *s != '\n')
      pytorchsim_refuse("lists more arguments than the kernel has:", PYTORCHSIM_PLACEMENT_FILE);
  free(text);
  return 1;
}
