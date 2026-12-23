#include "PyTorchSim-c/Dialects.h"
#include "PyTorchSim/LinearLayouts.h"
#include "PyTorchSim/OpLists.h"
#include "PyTorchSim/OrderRun.h"
#include "PyTorchSim/PyTorchSimOps.h"
#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

extern "C" void pytorchsimAttachInterfaces(MlirDialectRegistry registry);
void bindOrderBlock(nb::module_ &m); // OrderBlock.cpp

namespace {

// The names of a run's registers, or of the objects it accesses, as numbers.
struct Numbers {
  std::unordered_map<std::string, int> of;
  std::vector<std::string> names;

  int operator()(nb::handle name) {
    auto got = of.try_emplace(nb::cast<std::string>(name), (int)names.size());
    if (got.second)
      names.push_back(got.first->first);
    return got.first->second;
  }
};

// The allocated_mir.Instructions of `run`. `latency`, `cycles`: order_allocated's of each.
std::vector<pytorchsim::RunInstruction> readRun(nb::list run, const std::vector<int> &latency,
                                                const std::vector<int> &cycles, Numbers &registers) {
  Numbers objects;
  std::vector<pytorchsim::RunInstruction> out;
  out.reserve(nb::len(run));
  for (nb::handle i : run) {
    pytorchsim::RunInstruction got;
    for (nb::handle r : i.attr("defs"))
      got.defs.push_back(registers(r));
    for (nb::handle r : i.attr("uses"))
      got.uses.push_back(registers(r));
    for (nb::handle access : i.attr("memory")) {
      nb::handle object = access[1], bytes = access[3];
      got.memory.push_back({nb::cast<bool>(access[0]), object.is_none() ? -1 : objects(object),
                            nb::cast<int64_t>(access[2]), bytes.is_none() ? -1 : nb::cast<int64_t>(bytes)});
    }
    std::string kind = nb::cast<std::string>(i.attr("kind"));
    got.slot = kind == "valu"    ? pytorchsim::kValu
               : kind == "load"  ? pytorchsim::kLoad
               : kind == "store" ? pytorchsim::kStore
                                 : pytorchsim::kOther;
    got.microOps = nb::cast<int>(i.attr("micro_ops"));
    got.pops = nb::cast<bool>(i.attr("pops"));
    got.works = nb::cast<bool>(i.attr("works")());
    got.latency = latency.at(out.size());
    got.cycles = cycles.at(out.size());
    out.push_back(std::move(got));
  }
  return out;
}

} // namespace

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
      [](MlirValue arg) -> nb::object {
        MlirValue v[64];
        int n = pytorchsimRegionInputs(arg, v, 64);
        if (n < 0 || n > 64)
          return nb::none();
        nb::list out;
        for (int k = 0; k < n; ++k)
          out.append(nb::cast(v[k]));
        return out;
      },
      nb::arg("arg"), "What flows into a region's block argument from its op and terminators, or None.");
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
      "Per op a number, the same for ops alike: name, attributes, operand and result types, and the names of the ops that "
      "make the operands. An op with regions is like no other.");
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
  bindOrderBlock(m);
  m.def(
      "schedule_run",
      [](nb::list run, const std::vector<int> &latency, const std::vector<int> &cycles, int width, int valu,
         int loads, int stores, int accesses) {
        Numbers registers;
        std::vector<pytorchsim::RunInstruction> read = readRun(run, latency, cycles, registers);
        std::vector<int> order;
        int64_t took = pytorchsim::scheduleRun(read, registers.names.size(), {width, valu, loads, stores, accesses},
                                               order);
        nb::list out;
        for (int k : order)
          out.append(run[k]);
        return nb::make_tuple(out, took);
      },
      nb::arg("run"), nb::arg("latency"), nb::arg("cycles"), nb::arg("width"), nb::arg("valu"), nb::arg("loads"),
      nb::arg("stores"), nb::arg("accesses"),
      "(the instructions of `run` in the order an in-order issue takes them soonest, the cycles that takes).");
  m.def(
      "give_registers_again",
      [](nb::list run, const std::vector<std::string> &pool, nb::handle live_after, int first_made) -> nb::object {
        Numbers registers;
        std::vector<int> none(nb::len(run), 0), those;
        for (const std::string &r : pool)
          those.push_back(registers(nb::cast(r)));
        std::vector<pytorchsim::RunInstruction> read = readRun(run, none, none, registers);
        std::vector<char> made(registers.names.size()), live(registers.names.size());
        for (nb::handle r : live_after) {
          auto got = registers.of.find(nb::cast<std::string>(r));
          if (got != registers.of.end())
            live[got->second] = true;
        }
        bool any = false;
        for (const pytorchsim::RunInstruction &i : read)
          for (int r : i.defs) {
            const std::string &name = registers.names[r];
            made[r] = name[0] == 'x' && std::stoi(name.substr(1)) >= first_made;
            any |= made[r];
          }
        pytorchsim::RunNames names;
        if (!pytorchsim::giveRegistersAgain(read, those, made, live, names))
          return any ? nb::none() : nb::object(nb::list());
        nb::list out;
        auto changed = [&](const std::vector<std::pair<int, int>> &from) {
          nb::dict to;
          for (auto [r, other] : from)
            if (r != other)
              to[registers.names[r].c_str()] = registers.names[other];
          return to;
        };
        for (size_t k = 0; k < read.size(); ++k) {
          nb::dict defs = changed(names.defs[k]), uses = changed(names.uses[k]);
          if (nb::len(defs) || nb::len(uses))
            out.append(nb::make_tuple(run[k], defs, uses));
        }
        return out;
      },
      nb::arg("run"), nb::arg("pool"), nb::arg("live_after"), nb::arg("first_made"),
      "[(instruction, {a register it defines: its new name}, {one it uses: its new name})] of those that change; None "
      "when a value of a register from `first_made` on finds no other.");
}
