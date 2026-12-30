#include "PyTorchSim-c/Dialects.h"
#include "PyTorchSim/AllocatedMir.h"
#include "PyTorchSim/CleanBlock.h"
#include "PyTorchSim/Intervals.h"
#include "PyTorchSim/LinearLayouts.h"
#include "PyTorchSim/OpLists.h"
#include "PyTorchSim/OpsUnder.h"
#include "PyTorchSim/OrderAllocated.h"
#include "PyTorchSim/PyTorchSimOps.h"
#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include "mlir/CAPI/IR.h"

#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

extern "C" void pytorchsimAttachInterfaces(MlirDialectRegistry registry);
void bindBlockGraph(nb::module_ &m); // BlockGraph.cpp
void bindOrderBlock(nb::module_ &m); // OrderBlock.cpp

static nb::object pythonInt(pytorchsim::Integer n) {
  if (n >= INT64_MIN && n <= INT64_MAX)
    return nb::int_((int64_t)n);
  return nb::int_((int64_t)(n >> 64)) * nb::int_(uint64_t(1) << 63) * nb::int_(2) + nb::int_((uint64_t)n);
}

static nb::list listed(const std::vector<mlir::Operation *> &ops) {
  nb::list out;
  for (mlir::Operation *op : ops)
    out.append(nb::cast(wrap(op)));
  return out;
}

/// The questions of CleanBlock.h put to `asked`, an object with a method for each.
static pytorchsim::CleanQuery cleanQuery(nb::object asked) {
  pytorchsim::CleanQuery query;
  query.facts = [=](mlir::Operation *op) {
    pytorchsim::OpFacts f;
    std::tie(f.value, f.merges, f.reads, f.writes, f.writesArguments, f.view, f.rank, f.whole, f.popped) =
        nb::cast<std::tuple<bool, bool, std::vector<int>, std::optional<std::vector<int>>, bool, int, int, bool, int>>(
            asked.attr("facts")(wrap(op)));
    return f;
  };
  query.buffers = [=](mlir::Value v) {
    auto [numbers, global] = nb::cast<std::pair<std::vector<int>, bool>>(asked.attr("buffers")(wrap(v)));
    return pytorchsim::Buffers{std::move(numbers), global};
  };
  query.writtenUnder = [=](mlir::Operation *op) {
    return nb::cast<std::optional<std::vector<int>>>(asked.attr("written_under")(wrap(op)));
  };
  query.queues = [=](mlir::Operation *op) { return nb::cast<std::vector<int>>(asked.attr("queues")(wrap(op))); };
  return query;
}

NB_MODULE(_pytorchsim_ext, m) {
  m.doc() = "the pytorchsim, pytorchsim_extern and togsim dialects and every target's, "
            "registered into the bindings that import this";
  m.attr("DRAM_ARG_POINTER_TILE") = pytorchsim::kDramArgPointerTile;
  m.def(
      "insert_into_registry",
      [](MlirDialectRegistry registry) {
        mlirDialectHandleInsertDialect(mlirGetDialectHandle__pytorchsim__(),
                                       registry);
        mlirDialectHandleInsertDialect(mlirGetDialectHandle__togsim__(), registry);
        pytorchsimInsertTargetDialects(registry);
        mlirDialectHandleInsertDialect(mlirGetDialectHandle__pytorchsim_extern__(), registry);
        pytorchsimAttachInterfaces(registry);
      },
      nb::arg("registry"),
      "Insert `pytorchsim`, `pytorchsim_extern`, `togsim` and every target's dialect into this "
      "registry -- every Context built from it then knows their ops.");
  m.def(
      "effects_on",
      [](MlirOperation op, MlirValue value) { return pytorchsimEffectsOn(op, value); },
      nb::arg("op"), nb::arg("value"),
      "PYTORCHSIM_EFFECT_* bits of what `op` states it does to `value`; -1 when it states nothing.");
  m.def(
      "effects_of", [](MlirOperation op) { return pytorchsimEffectsOf(op); }, nb::arg("op"),
      "PYTORCHSIM_EFFECT_* bits of every effect `op` states, its regions' included; -1 when it or an "
      "op in it states nothing.");
  m.def(
      "effects_list",
      [](MlirOperation op) -> nb::object {
        int n = pytorchsimEffectsList(op, nullptr, nullptr, nullptr, 0);
        if (n < 0)
          return nb::none();
        std::vector<int> modes(n);
        std::vector<MlirStringRef> resources(n);
        std::vector<MlirValue> values(n);
        pytorchsimEffectsList(op, modes.data(), resources.data(), values.data(), n);
        nb::list out;
        for (int k = 0; k < n; ++k)
          out.append(nb::make_tuple(modes[k], std::string(resources[k].data, resources[k].length),
                                    mlirValueIsNull(values[k]) ? nb::none() : nb::cast(values[k])));
        return out;
      },
      nb::arg("op"),
      "(PYTORCHSIM_EFFECT_* bit, resource name, value or None) of each effect `op` itself states, or None.");
  m.def(
      "is_view_like", [](MlirOperation op) { return pytorchsimIsViewLike(op); }, nb::arg("op"),
      "Whether `op` is a ViewLikeOpInterface op: its result is a view of its source.");
  m.def(
      "is_bank_view", [](MlirOperation op) { return pytorchsimIsBankView(op); }, nb::arg("op"),
      "Whether `op` declares BankView: its source as one lane's bank.");
  m.def(
      "is_retyped_view", [](MlirOperation op) { return pytorchsimIsRetypedView(op); }, nb::arg("op"),
      "Whether `op` declares RetypedView: a bank view read as another element type.");
  m.def(
      "is_memory_effect_free", [](MlirOperation op) { return pytorchsimIsMemoryEffectFree(op); },
      nb::arg("op"), "Whether `op` states no memory effect on any value or resource.");
  m.def(
      "loop_ivs",
      [](MlirOperation op) -> nb::object {
        MlirValue v[8];
        int n = pytorchsimLoopIvs(op, v, 8);
        if (n < 0 || n > 8)
          return nb::none();
        nb::list out;
        for (int i = 0; i < n; ++i)
          out.append(nb::cast(v[i]));
        return out;
      },
      nb::arg("op"), "The ivs LoopLikeOpInterface states of `op`, or None when it is no such loop.");
  m.def(
      "loop_bounds",
      [](MlirOperation op, int which) -> nb::object {
        nb::list out;
        for (int k = 0;; ++k) {
          MlirValue v{nullptr};
          int64_t c = 0;
          int got = pytorchsimLoopBound(op, which, k, &v, &c);
          if (got < 0)
            break;
          if (got == 0)
            out.append(nb::cast(v));
          else
            out.append(nb::int_(c));
        }
        return out;
      },
      nb::arg("op"), nb::arg("which"),
      "Lower (0), upper (1) bounds or steps (2) of a loop: a Value or an int each.");
  m.def(
      "loop_iter_args",
      [](MlirOperation op) -> nb::object {
        MlirValue a[64], i[64], y[64];
        int n = pytorchsimLoopIterArgs(op, a, i, y, 64);
        if (n < 0 || n > 64)
          return nb::none();
        nb::list out;
        for (int k = 0; k < n; ++k)
          out.append(nb::make_tuple(nb::cast(a[k]), nb::cast(i[k]),
                                    mlirValueIsNull(y[k]) ? nb::none() : nb::cast(y[k])));
        return out;
      },
      nb::arg("op"), "(iter_arg, init, yielded or None) of each iter_arg of a loop, or None.");
  m.def(
      "branch_controls",
      [](MlirOperation op) -> nb::object {
        if (!pytorchsimIsBranch(op))
          return nb::none();
        MlirValue v[16];
        int n = pytorchsimBranchControls(op, v, 16);
        if (n < 0 || n > 16)
          return nb::none();
        nb::list out;
        for (int k = 0; k < n; ++k)
          out.append(nb::cast(v[k]));
        return out;
      },
      nb::arg("op"), "The operands of a branch that pick its region, or None when it is no branch.");
  m.def(
      "is_target_op", [](MlirOperation op) { return pytorchsimIsTargetOp(op); }, nb::arg("op"),
      "Whether `op` is an op of a target's dialect.");
  m.def(
      "cross_lane_folds",
      [](const std::string &dialect) {
        MlirStringRef names[16], folds[16];
        bool drops[16];
        int n = pytorchsimCrossLaneFolds(mlirStringRefCreate(dialect.data(), dialect.size()), names, folds,
                                         drops, 16);
        if (n < 0 || n > 16)
          throw nb::value_error("no target has that dialect");
        nb::list out;
        for (int k = 0; k < n; ++k)
          out.append(nb::make_tuple(std::string(names[k].data, names[k].length),
                                    std::string(folds[k].data, folds[k].length), drops[k]));
        return out;
      },
      nb::arg("dialect"), "(combiner op name, fold, drops a NaN) of each fold of its cross-lane unit.");
  m.def(
      "cross_lane_fold_type",
      [](const std::string &dialect, MlirContext ctx) -> nb::object {
        MlirType t = pytorchsimCrossLaneFoldType(ctx, mlirStringRefCreate(dialect.data(), dialect.size()));
        return mlirTypeIsNull(t) ? nb::none() : nb::cast(t);
      },
      nb::arg("dialect"), nb::arg("context"),
      "The element type that target's cross-lane unit folds, or None.");
  m.def(
      "direction_value", [](MlirAttribute attr) { return pytorchsimDirectionValue(attr); },
      nb::arg("attr"), "The pytorchsim::Direction case of a pytorchsim.direction attribute; -1 for another.");
  m.def(
      "direction_attr",
      [](int value, MlirContext ctx) -> nb::object {
        MlirAttribute a = pytorchsimDirectionAttrGet(ctx, value);
        if (mlirAttributeIsNull(a))
          throw nb::value_error("no pytorchsim::Direction case has that value");
        return nb::cast(a);
      },
      nb::arg("value"), nb::arg("context"), "The pytorchsim.direction attribute of case `value`.");
  m.def(
      "is_loop", [](MlirOperation op) { return pytorchsimIsLoop(op); }, nb::arg("op"),
      "Whether `op` is a LoopLikeOpInterface loop, ivs or not.");
  m.def(
      "region_inputs",
      [](MlirValue value) -> nb::object {
        MlirValue v[64];
        int n = pytorchsimRegionInputs(value, v, 64);
        if (n < 0 || n > 64)
          return nb::none();
        nb::list out;
        for (int k = 0; k < n; ++k)
          out.append(nb::cast(v[k]));
        return out;
      },
      nb::arg("value"), "What flows into a region op's block argument or result, or None.");
  m.def(
      "terminator_controls",
      [](MlirOperation op) -> nb::object {
        MlirValue v[16];
        int n = pytorchsimTerminatorControls(op, v, 16);
        if (n < 0 || n > 16)
          return nb::none();
        nb::list out;
        for (int k = 0; k < n; ++k)
          out.append(nb::cast(v[k]));
        return out;
      },
      nb::arg("op"), "The operands of a region terminator forwarded nowhere, or None when it is none.");
  m.def(
      "reshape_layout",
      [](const pytorchsim::NamedBases &bases, const std::vector<int64_t> &src,
         const std::vector<int64_t> &dst) {
        std::string why;
        pytorchsim::NamedBases got = pytorchsim::reshapeBases(bases, src, dst, why);
        if (!why.empty())
          throw nb::value_error(("reshape_layout refuses " + why).c_str());
        return got;
      },
      nb::arg("bases"), nb::arg("src_shape"), nb::arg("dst_shape"),
      "[(in-dim, bases)] of a layout over `src_shape` after a row-major reshape to `dst_shape`: Triton's "
      "reshapeLayout. Refuses shapes not of powers of two.");
  m.def(
      "view_root", [](MlirValue value) { return pytorchsimViewRoot(value); }, nb::arg("value"),
      "The value `value` is a view of, through every view op in its own memory space.");
  m.def(
      "op_forms",
      [](const std::vector<MlirOperation> &ops) {
        std::vector<int> forms(ops.size());
        pytorchsimOpForms(ops.data(), ops.size(), forms.data());
        return forms;
      },
      nb::arg("ops"),
      "Per op a number, the same for ops alike: name, attributes, operand and result types, the names of the ops that "
      "make the operands, and which operands are one value. An op with regions is like no other.");
  m.def(
      "positions",
      [](const std::vector<MlirOperation> &ops) {
        std::vector<int> positions(ops.size());
        pytorchsimPositions(ops.data(), ops.size(), positions.data());
        return positions;
      },
      nb::arg("ops"), "Where each of `ops`, all of one block, stands in it.");
  m.def("reads_within", &pytorchsim::readsWithin, nb::arg("ops"),
        "Per op the others of `ops` (by position, ascending) whose results it, or an op in its regions, reads.");
  m.def(
      "merge_repeats",
      [](MlirBlock block, nb::object asked) {
        return listed(pytorchsim::mergeRepeats(*unwrap(block), cleanQuery(asked)));
      },
      nb::arg("block"), nb::arg("asked"),
      "The ops of `block` that repeat an earlier one, each replaced by it, for the caller to erase (CleanBlock.h).");
  m.def(
      "forward_stores",
      [](MlirBlock block, nb::object asked, int registers) {
        pytorchsim::Forwarded got = pytorchsim::forwardStores(*unwrap(block), cleanQuery(asked), registers);
        return nb::make_tuple(listed(got.unused), got.buffers);
      },
      nb::arg("block"), nb::arg("asked"), nb::arg("registers"),
      "(the reads of `block` replaced by the value a store before them wrote, where `registers` hold it until then, "
      "for the caller to erase; the numbers of the buffers with runs read or written) (CleanBlock.h).");
  bindBlockGraph(m);
  bindOrderBlock(m);
  m.def(
      "ops_named",
      [](MlirOperation op, const std::vector<std::string> &patterns) {
        return listed(pytorchsim::opsNamed(unwrap(op), patterns));
      },
      nb::arg("op"), nb::arg("patterns"),
      "The ops under `op` in pre-order that a pattern matches: a name, `<dialect>.*` or `*`, with `[attribute]` or not.");
  m.def(
      "op_names", [](MlirOperation op) { return pytorchsim::opNames(unwrap(op)); }, nb::arg("op"),
      "The name of every op under `op`, each once.");
  nb::class_<pytorchsim::Known>(m, "Known", "The interval of each value something is known of (Intervals.h).")
      .def(nb::init<>())
      .def("copy", [](const pytorchsim::Known &known) { return known; })
      .def("__setitem__", [](pytorchsim::Known &known, MlirValue v, nb::object bounds) {
        std::pair<int64_t, int64_t> got;
        if (nb::try_cast(bounds, got))        // one past 64 bits is not known
          known.values[unwrap(v)] = got;
      });
  m.def(
      "interval",
      [](MlirValue v, const pytorchsim::Known &known) -> nb::object {
        std::optional<pytorchsim::Interval> got = pytorchsim::intervalOf(unwrap(v), known);
        return got ? nb::object(nb::make_tuple(pythonInt(got->first), pythonInt(got->second))) : nb::none();
      },
      nb::arg("value"), nb::arg("known"), "(low, high), inclusive, of the integer `value`, or None.");
  nb::enum_<pytorchsim::OpKind>(m, "OpKind", "What ops_that asks of an op (OpsUnder.h).")
      .value("VIEW_LIKE", pytorchsim::OpKind::ViewLike)
      .value("BANK_VIEW", pytorchsim::OpKind::BankView)
      .value("RETYPED_VIEW", pytorchsim::OpKind::RetypedView)
      .value("TAKES_SCRATCHPAD", pytorchsim::OpKind::TakesScratchpad)
      .value("BOUNDS_SCRATCHPAD", pytorchsim::OpKind::BoundsScratchpad)
      .value("TOUCHES", pytorchsim::OpKind::Touches);
  m.def(
      "ops_that",
      [](MlirOperation op, pytorchsim::OpKind kind) { return listed(pytorchsim::opsThat(unwrap(op), kind)); },
      nb::arg("op"), nb::arg("kind"), "The ops under `op` in pre-order that are of `kind`.");
  m.def(
      "bounds_lives_only", [](MlirOperation op) { return pytorchsim::boundsLivesOnly(unwrap(op)); }, nb::arg("op"),
      "Whether `op` only begins or ends buffers' lives.");
  m.def(
      "uses_memref", [](MlirOperation op) { return pytorchsim::usesMemRef(unwrap(op)); }, nb::arg("op"),
      "Whether an operand of `op` is a ranked memref and no result is.");
  m.def(
      "micro_ops",
      [](const std::string &name, int vlen) { return pytorchsim::MirText(vlen, {}).operation(name).microOps; },
      nb::arg("name"), nb::arg("vlen"),
      "The micro-ops a machine operation of llc's is counted as (AllocatedMir.h).");
  m.def(
      "order_allocated",
      [](const std::string &mir, int vlen, int width, int arithmetic, int loads, int stores, int loadToUse,
         int loadEnds, int vsetCycles, int stages, int integers, int together,
         const std::unordered_map<std::string, int> &classes, const nb::callable &units) {
        auto facts = [&](const std::vector<pytorchsim::UnitBlock> &blocks) {
          nb::gil_scoped_acquire held;
          auto whole = [](const auto &of) { return nb::tuple(nb::cast(of)); };
          nb::list asked;
          for (const pytorchsim::UnitBlock &b : blocks) {
            nb::list instructions;
            for (const pytorchsim::UnitInstruction &i : b.instructions)
              instructions.append(
                  nb::make_tuple(i.form, whole(i.fields), whole(i.made), whole(i.read), i.length, i.width));
            asked.append(nb::make_tuple(instructions, b.successors));
          }
          std::vector<pytorchsim::UnitFacts> out;
          using Holds = std::vector<std::tuple<int, double, int>>;
          using Facts = std::tuple<uint32_t, std::vector<int>, std::vector<int>, int, Holds, int, bool>;
          for (const auto &[chains, behind, takes, slots, holds, delay, timed] :
               nb::cast<std::vector<Facts>>(units(asked))) {
            out.push_back({chains, behind, takes, slots, {}, delay, timed});
            for (auto [part, cycles, ahead] : holds)
              out.back().holds.push_back({part, cycles, ahead});
          }
          return out;
        };
        return pytorchsim::orderAllocated(mir, vlen,
                                          {width, arithmetic, loads, stores, loadToUse, loadEnds, vsetCycles, stages,
                                           integers},
                                          together, classes, facts);
      },
      nb::arg("mir"), nb::arg("vlen"), nb::kw_only(), nb::arg("width"), nb::arg("arithmetic"), nb::arg("loads"),
      nb::arg("stores"), nb::arg("load_to_use"), nb::arg("load_ends"), nb::arg("vset_cycles"), nb::arg("stages"),
      nb::arg("integers"), nb::arg("together"), nb::arg("classes"), nb::arg("units"),
      nb::call_guard<nb::gil_scoped_release>(),
      "The MIR text `mir` with every function's instructions ordered, their addresses made and its spilled vectors "
      "laid out, `together` registers a store or a load at the most (OrderAllocated.h), for a core that issues as the "
      "numbers say (OrderRun.h, CoreIssue). `units` is asked for each function, of its blocks as (its unit "
      "instructions, its successors), an instruction as (form, integers, registers of each vector made, of each read, "
      "length, bits of an element): the UnitFacts of each (OrderRun.h) as (chains, behind, slots, [(part, cycles, "
      "ahead)], delay, timed).");
}
