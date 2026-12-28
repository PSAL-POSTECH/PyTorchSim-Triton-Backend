"""The listing's transfers, waits and tiles as a TOG: one work-item, in the order they run."""
import os

from .trace import Untranslated

KINDS = {"tile": 0, "load": 1, "store": 2, "wait": 3}
SOURCE = """// Made by tpu2rv from {name}: the listing's tiles, transfers and waits in the order they run.
#include "togsim.hpp"
using namespace togsim;
// tile: its code | load, store: operand, byte offset, (count, stride) x 3, bytes of a chunk, semaphore | wait: semaphore
static const int64_t ROWS[][10] = {{
{rows}
}};
struct Listing : Tog<Listing> {{
  void entry(Kernel& k) const {{ dispatch<&Listing::body>(k, {{.spad = 0}}); }}
  void body(Item& w) const {{
    std::vector<Semaphore> sem;
    for (int i = 0; i < {semaphores}; ++i) sem.push_back(semaphore(w));
    for (const auto& r : ROWS) {{
      const Desc d{{.ptr = (int32_t)r[1], .type = u8, .offset = r[2], .dims = Dims(r[3], r[5], r[7], r[9] >> 8), .strides = Dims(r[4], r[6], r[8], 1)}};
      if (r[0] == {tile}) compute(w, {{.node = {{.id = (uint64_t)r[1], .count = {codes}}}}});
      if (r[0] == {load}) load(w, {{.src = d, .sem = sem[r[9] & 255]}});
      if (r[0] == {store}) store(w, {{.dst = d}});
      if (r[0] == {wait}) wait(w, {{.sem = sem[r[1]]}});
    }}
  }}
}};
"""


def write(folder, name, steps, codes, operand_bytes):
    """tog.cpp and tog_tensor_bytes.txt in `folder`; the counts of what is in it."""
    sem, rows, count = {}, [], dict.fromkeys(("tiles", "loads", "stores", "waits", "waits_for_a_store", "load_bytes", "store_bytes"), 0)
    pending = set()
    for s in steps:
        if s[0] == "tile":
            rows.append((KINDS["tile"], s[1]))
            count["tiles"] += 1
        elif s[0] == "dma" and not s[1].info["bytes"]:
            count["empty"] = count.get("empty", 0) + 1                   # the listing starts it with a size of zero
        elif s[0] == "dma":
            i = s[1].info
            kind = "load" if i["load"] else "store"
            if i["load"]:
                sem.setdefault(i["flag"], len(sem))
                pending.add(i["flag"])
            rows.append((KINDS[kind], i["operand"], i["offset"], *(x for n, h, _ in i["levels"] for x in (n, h)), i["chunk"] << 8 | (sem[i["flag"]] if i["load"] else 0)))
            count[kind + "s"] += 1
            count[kind + "_bytes"] += i["bytes"]
        elif s[1].info["flag"] in pending:
            pending.discard(s[1].info["flag"])
            rows.append((KINDS["wait"], sem[s[1].info["flag"]]))
            count["waits"] += 1
        else:                               # the API has none: a store holds nothing up
            count["waits_for_a_store"] += 1
    if len(sem) > 64:
        raise Untranslated("more than 64 flags of loads")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "tog.cpp"), "w") as fh:
        fh.write(SOURCE.format(name=name, rows=",\n".join("  {" + ", ".join(map(str, r)) + "}" for r in rows), semaphores=len(sem), codes=codes, **KINDS))
    with open(os.path.join(folder, "tog_tensor_bytes.txt"), "w") as fh:
        fh.writelines(f"{n}\n" for n in operand_bytes)
    return count
