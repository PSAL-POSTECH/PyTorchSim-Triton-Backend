// The Python face of BlockGraph.h, for generic_sched/order.py.
#include "PyTorchSim/BlockGraph.h"
#include "PyTorchSim/OpLists.h"
#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include "mlir/CAPI/IR.h"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace pytorchsim;

using SpanTuple = std::tuple<int, int64_t, int64_t>;

static SpanTuple tupleOf(const Span &s) { return {s.line, s.start, s.length}; }

void bindBlockGraph(nb::module_ &m) {
  nb::class_<Spans>(m, "Spans", "The bytes a block's accesses take, each as (line, first byte, bytes) (BlockGraph.h).")
      .def(nb::init<>())
      .def(
          "of",
          [](Spans &spans, MlirOperation op, int base, int64_t count) -> std::optional<SpanTuple> {
            std::optional<Span> got = spans.of(unwrap(op), base, count);
            return got ? std::optional(tupleOf(*got)) : std::nullopt;
          },
          nb::arg("op"), nb::arg("base"), nb::arg("count"),
          "The span of `count` elements from the indices behind the memref operand `base` of `op`, or None.")
      .def(
          "at",
          [](Spans &spans, MlirValue view, MlirValue offset, int64_t first, int64_t count, int64_t width) {
            return tupleOf(spans.at(unwrap(view), unwrap(offset), first, count, width));
          },
          nb::arg("view"), nb::arg("offset"), nb::arg("first"), nb::arg("count"), nb::arg("width"),
          "The span of `count` elements of `width` bytes, the first `first` past `offset`, in the buffer of `view`.");
  nb::class_<BlockGraph>(m, "BlockGraph", "Which ops of a block stay behind which (BlockGraph.h).")
      .def(nb::init<std::vector<std::vector<int>>>(), nb::arg("reads"))
      .def("root", &BlockGraph::root, nb::arg("root"), nb::arg("others"))
      .def("behind", &BlockGraph::behind, nb::arg("i"), nb::arg("others"))
      .def("unknown", &BlockGraph::unknown, nb::arg("i"))
      .def(
          "touch",
          [](BlockGraph &graph, int i, const std::vector<std::tuple<int, int, int>> &uses,
             const std::vector<std::tuple<int, std::optional<SpanTuple>, bool, std::optional<BlockGraph::Lanes>>>
                 &accesses,
             bool began) {
            std::vector<BlockGraph::Use> used;
            for (auto [family, key, mode] : uses)
              used.push_back({family, key, BlockGraph::Mode(mode)});
            std::vector<BlockGraph::Access> accessed;
            for (const auto &[root, span, writes, lanes] : accesses) {
              accessed.push_back({root, std::nullopt, writes, lanes});
              if (span)
                accessed.back().span = Span{std::get<0>(*span), std::get<1>(*span), std::get<2>(*span)};
            }
            graph.touch(i, used, accessed, began);
          },
          nb::arg("i"), nb::arg("uses"), nb::arg("accesses"), nb::arg("began"))
      .def("take", &BlockGraph::take, "Per op the ops it stays behind, ascending; the graph is empty then.");
}
