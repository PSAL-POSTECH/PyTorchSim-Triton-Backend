// diffh: drives ANY Coprocessor model through its C boundary (coprocessor.h, the table gem5 and Spike load), with a
// timed in-order sequence of instructions, and prints what the model did with each: the cycle it became eligible, the
// cycle can_accept first said yes (issue), the cycle ready() first said yes, the cycle it committed; a fault (the
// model's exit at commit, caught in a forked child); a hang (no instruction issued or became ready for `window`
// cycles while some are outstanding).
//
// Nothing here names a unit: the library, the machine keys and the instruction words come from the command line.
// The core is the gem5 contract (adapters/gem5/README.md): every cycle tick, then ready of every issued-unknown
// instruction, then commit of the in-order head while ready, then can_accept/issue of the next instruction (at most
// `issue_width` a cycle). In flight is unbounded (gem5's default bound is 8192).
//
// usage: diffh <lib.so> <keys file: "key value" lines> <sequence file> [window=20000] [issue_width=1] [maxcyc=2000000]
// sequence line: "<earliest cycle> <bits hex> <vl> <sew> <lmul_log2> [dep]" -- dep: index of an earlier instruction
// whose ready this one waits for (a register it reads; -1 none).
// output (stdout, flushed): "E i elig issue ready commit" per instruction as it commits, "STALL i cycles" (cycles an
// eligible instruction was refused), "DONE cycles", "HANG cycle next_unissued oldest_unready issued", "FAULT i code"
// (stderr then holds the model's why), "CREATE_ERROR why".
#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "coprocessor.h"

namespace {
std::map<std::string, std::string> keys;
const char *get_key(void *, const char *k) {
  auto it = keys.find(k);
  return it == keys.end() ? nullptr : it->second.c_str();
}
struct Item {
  uint64_t t;
  vcix_insn in;
  long dep;
  uint64_t elig = 0, issue = 0, ready = 0, commit = 0, stall = 0;
  bool issued = false, isready = false;
};
}  // namespace

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: diffh lib keys seq [window] [issue_width] [maxcyc]\n");
    return 2;
  }
  const uint64_t window = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 20000;
  const unsigned width = argc > 5 ? std::atoi(argv[5]) : 1;
  const uint64_t maxcyc = argc > 6 ? std::strtoull(argv[6], nullptr, 10) : 2000000;
  void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    std::fprintf(stderr, "dlopen: %s\n", dlerror());
    return 2;
  }
  auto fn = reinterpret_cast<const vcix_model *(*)()>(dlsym(h, "coprocessor_model"));
  const vcix_model *m = fn ? fn() : nullptr;
  if (!m || m->abi_version != COPROCESSOR_ABI_VERSION) {
    std::fprintf(stderr, "no model or ABI mismatch\n");
    return 2;
  }
  {
    FILE *f = std::fopen(argv[2], "r");
    char k[256], v[256];
    while (f && std::fscanf(f, "%255s %255s", k, v) == 2) keys[k] = v;
    if (f) std::fclose(f);
  }
  std::vector<Item> seq;
  {
    FILE *f = std::fopen(argv[3], "r");
    unsigned long long t;
    unsigned bits, vl, sew;
    int lmul;
    long dep;
    char line[512];
    while (f && std::fgets(line, sizeof line, f)) {
      dep = -1;
      if (std::sscanf(line, "%llu %x %u %u %d %ld", &t, &bits, &vl, &sew, &lmul, &dep) < 5) continue;
      Item it;
      it.t = t;
      it.in = vcix_insn{bits, vl, sew, lmul};
      it.dep = dep;
      seq.push_back(it);
    }
    if (f) std::fclose(f);
  }
  vcix_config cfg{nullptr, get_key};
  char err[512] = {0};
  void *s = m->create(&cfg, err, sizeof err);
  if (!s) {
    std::printf("CREATE_ERROR %s\n", err);
    return 0;
  }
  for (size_t i = 0; i < seq.size(); i++)
    if (!vcix_owner(m, seq[i].in.bits)) {
      std::printf("NOOWNER %zu %08x\n", i, seq[i].in.bits);
      return 0;
    }
  std::fflush(stdout);
  // A fault ends the process at commit (cp::Coprocessor::failed -> exit(code)); run the loop in a child.
  pid_t pid = fork();
  if (pid == 0) {
    size_t next = 0, head = 0;
    uint64_t last = 0;
    for (uint64_t now = 1; now < maxcyc; now++) {
      if (m->tick) m->tick(s, now);
      for (size_t i = head; i < next; i++)
        if (!seq[i].isready && (!m->ready || m->ready(s, i + 1, now))) {
          seq[i].isready = true, seq[i].ready = now, last = now;
        }
      while (head < next && seq[head].isready) {
        std::printf("C %zu\n", head);
        std::fflush(stdout);
        m->commit(s, &seq[head].in, head + 1, now);
        seq[head].commit = now;
        const Item &x = seq[head];
        std::printf("E %zu %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n", head, x.elig, x.issue, x.ready,
                    x.commit, x.stall);
        head++;
      }
      for (unsigned w = 0; w < width && next < seq.size(); w++) {
        Item &x = seq[next];
        const uint64_t prev = next ? seq[next - 1].issue : 0;
        if (now < x.t || (next && now <= prev && w == 0 && false)) break;
        if (x.dep >= 0 && !(seq[x.dep].isready && seq[x.dep].ready < now)) break;
        if (!x.elig) x.elig = now;
        if (!m->can_accept(s, &x.in, now)) {
          x.stall++;
          break;
        }
        const vcix_cycle_t lat = m->issue(s, &x.in, next + 1, now);
        x.issue = now, x.issued = true, last = now;
        if (lat != VCIX_LATENCY_UNKNOWN) x.isready = true, x.ready = now + lat;
        next++;
      }
      if (head == seq.size()) {
        std::printf("DONE %" PRIu64 "\n", now);
        std::fflush(stdout);
        _exit(0);
      }
      if (now - last > window) {
        std::printf("HANG %" PRIu64 " next_unissued %zu oldest_unready %zu\n", now, next, head);
        std::fflush(stdout);
        _exit(3);
      }
    }
    std::printf("MAXCYC\n");
    std::fflush(stdout);
    _exit(4);
  }
  int st = 0;
  waitpid(pid, &st, 0);
  if (WIFEXITED(st) && WEXITSTATUS(st) != 0 && WEXITSTATUS(st) != 3 && WEXITSTATUS(st) != 4)
    std::printf("FAULTEXIT %d\n", WEXITSTATUS(st));
  if (WIFSIGNALED(st)) std::printf("SIGNAL %d\n", WTERMSIG(st));
  m->destroy(s);
  return 0;
}
