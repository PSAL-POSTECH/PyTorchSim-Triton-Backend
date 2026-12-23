/* One resident tensor of the kernel (kernel_object.resident_regions), as the generated wrapper states it. */
#include <stdint.h>

typedef struct {
  const char *name;
  uint64_t *at;           /* the kernel's symbol for its address in lane 0's bank */
  char *dram;             /* its argument's DRAM buffer */
  uint64_t nbytes;        /* of that buffer */
  uint64_t lane_bytes;    /* of its region in each bank */
  int elem_bytes;
  int read, written;      /* the kernel reads, writes the region */
  int dram_first;         /* the kernel reads the argument from DRAM and writes the region */
  int rank;
  int64_t extent[8], stride[8];   /* its placement, lane axis first */
  char image[1024];
} pytorchsim_resident;

void pytorchsim_read_residents(int n, pytorchsim_resident *r);
void pytorchsim_fill_residents(int n, pytorchsim_resident *r);
void pytorchsim_gather_residents(int n, pytorchsim_resident *r);
void pytorchsim_map_residents(int n, pytorchsim_resident *r, const uint64_t *offset);
