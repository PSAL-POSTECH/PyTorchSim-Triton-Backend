// The block model of generic_sched/critical.py (its FIELDS) read once into numbers, and what is asked of it.
#include "PyTorchSim/OrderBlock.h"
#include "mlir/Bindings/Python/Nanobind.h"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace pytorchsim;

namespace {

// Things numbered by what Python compares equal, in the order they are met.
struct Numbers {
  nb::dict of;

  int operator()(nb::handle key) {
    if (PyObject *got = PyDict_GetItemWithError(of.ptr(), key.ptr()))
      return (int)PyLong_AsLong(got);
    if (PyErr_Occurred())
      throw nb::python_error();
    int number = (int)nb::len(of);
    of[key] = number;
    return number;
  }
};

int whole(nb::handle h) {
  int64_t v = PyLong_Check(h.ptr()) ? nb::cast<int64_t>(h) : nb::cast<int64_t>(nb::int_(h));
  if (v != (int)v)
    throw nb::value_error("OrderBlock: a number of the model is out of range");
  return (int)v;
}
int wholeOr0(nb::handle h) { return h.is_none() ? 0 : whole(h); }
double real(nb::handle h) { return nb::cast<double>(nb::float_(h)); }
Amount amount(nb::handle h) { return {real(h), (bool)PyLong_Check(h.ptr())}; }
bool truth(nb::handle h) { return nb::cast<bool>(nb::bool_(h)); }

template <class Value> Value named(nb::handle name, std::initializer_list<std::pair<const char *, Value>> of) {
  if (nb::isinstance<nb::str>(name)) {
    std::string_view got = nb::cast<const char *>(name);
    for (auto &[text, value] : of)
      if (got == text)
        return value;
  }
  throw nb::value_error(("OrderBlock: the model says " + nb::cast<std::string>(nb::repr(name))).c_str());
}

nb::object number(Amount a) {
  return a.whole ? nb::object(nb::int_((int64_t)a.value)) : nb::object(nb::float_(a.value));
}

struct Block {
  BlockModel m;
  std::vector<nb::object> resources, pools; // their Python names

  explicit Block(nb::dict model) {
    Numbers units, rates, cells, resourceOf, kindOf, poolOf, configurations, classes;
    auto field = [&](const char *name) { return nb::cast<nb::list>(model[name]); };
    nb::dict held = nb::cast<nb::dict>(model["held0"]), budget = nb::cast<nb::dict>(model["budget"]);
    nb::object onDemand = nb::cast<nb::object>(model["on_demand"]);
    auto unit = [&](nb::handle name) {
      int u = units(name);
      if (u == (int)m.units.size())
        m.units.push_back(nb::cast<std::string>(nb::str(name)));
      return u;
    };
    auto ints = [](nb::handle those) {
      std::vector<int> out;
      out.reserve(nb::len(those));
      for (nb::handle v : those)
        out.push_back(whole(v));
      return out;
    };
    nb::list kind = field("kind"), boundary = field("boundary"), spanCycles = field("span_cycles"),
             preds = field("preds"), reads = field("reads"), completes = field("completes"), noinst = field("noinst"),
             settles = field("settles"), life = field("life"), constant = field("const"), cls = field("cls"),
             mops = field("mops"), lat = field("lat"), role = field("role"), cell = field("cells"),
             async = field("asyn"), asyncLat = field("async_lat"), pushDelay = field("push_delay"),
             holds = field("holds"), room = field("room"), ahead = field("ahead"), producer = field("producer"),
             amt = field("amt"), regs = field("regs"), asOperand = field("regs_as_operand"), stands = field("stands"),
             escapes = field("escapes"), vt = field("vt"), load = field("load"), store = field("store"),
             mask = field("mask"), vector = field("vector"), result = field("result"), assoc = field("assoc");
    int n = whole(model["n"]);
    m.ops.resize(n);
    for (int i = 0; i < n; ++i) {
      BlockOp &o = m.ops[i];
      o.kind = named<OpKind>(kind[i], {{"value", OpKind::Value},
                                       {"access", OpKind::Access},
                                       {"unit", OpKind::Unit},
                                       {"unknown", OpKind::Unknown}});
      nb::handle c = cls[i], r = role[i], l = life[i], p = producer[i], v = vt[i], a = assoc[i];
      o.cls = c.is_none() ? OpClass::None
                          : named<OpClass>(c, {{"valu", OpClass::Valu},
                                               {"op", OpClass::Op},
                                               {"load", OpClass::Load},
                                               {"store", OpClass::Store},
                                               {"unit", OpClass::Unit}});
      o.life = l.is_none() ? Life::None : named<Life>(l, {{"first", Life::First}, {"last", Life::Last}});
      o.role = UnitRole::None;
      o.unit = -1;
      o.onDemand = false;
      if (!r.is_none()) {
        o.role = named<UnitRole>(r[1], {{"push", UnitRole::Push}, {"pop", UnitRole::Pop}, {"sync", UnitRole::Sync}});
        o.unit = unit(r[0]);
        o.onDemand = PySequence_Contains(onDemand.ptr(), nb::object(r[0]).ptr()) == 1;
      }
      o.boundary = truth(boundary[i]);
      o.settles = truth(settles[i]);
      o.noinst = truth(noinst[i]);
      o.constant = truth(constant[i]);
      o.async = truth(async[i]);
      o.escapes = truth(escapes[i]);
      o.load = truth(load[i]);
      o.store = truth(store[i]);
      o.mask = truth(mask[i]);
      o.vector = truth(vector[i]);
      o.result = truth(result[i]);
      o.spanCycles = wholeOr0(spanCycles[i]);
      o.microOps = whole(mops[i]);
      o.latency = whole(lat[i]);
      o.asyncLatency = whole(asyncLat[i]);
      o.pushDelay = whole(pushDelay[i]);
      o.ahead = whole(ahead[i]);
      o.producer = p.is_none() ? -1 : whole(p);
      o.registers = whole(regs[i]);
      o.registersAsOperand = whole(asOperand[i]);
      o.accumulates = a.is_none() ? -1 : classes(a);
      o.configuration = -1;
      if (!v.is_none()) {
        o.configuration = configurations(nb::tuple(v));
        if (o.configuration == (int)m.configurations.size())
          m.configurations.push_back({real(v[0]), real(v[1]), real(v[2])});
      }
      o.preds = ints(preds[i]);
      o.reads = ints(reads[i]);
      o.completes = ints(completes[i]);
      o.stands = ints(stands[i]);
      for (nb::handle key : nb::object(cell[i]))
        o.cells.push_back(cells(nb::tuple(key)));
      for (nb::handle h : nb::object(holds[i]))
        if (double most = real(h[2]); most > 0)
          o.holds.push_back({rates(h[0]), real(h[1]), most});
      for (nb::handle h : nb::object(room[i]))
        o.room.push_back({rates(h[0]), real(h[1])});
      for (nb::handle change : nb::object(amt[i])) {
        nb::tuple key = nb::make_tuple(change[0], change[1]);
        int at = resourceOf(key);
        if (at == (int)m.resources.size()) {
          m.resources.push_back({unit(change[0]), nb::cast<std::string>(nb::str(change[1])),
                                 held.contains(key) ? amount(held[key]) : Amount(), amount(budget[key])});
          resources.push_back(key);
        }
        o.amounts.push_back({at, amount(change[2])});
      }
    }
    m.rates = (int)nb::len(rates.of);
    m.width = whole(model["width"]);
    m.valu = wholeOr0(model["valu"]);
    m.memory = wholeOr0(model["mem"]);
    m.memoryIssue = wholeOr0(model["mem_issue"]);
    m.storeBuffer = wholeOr0(model["store_buffer"]);
    m.vsetCycles = model["vset_cycles"].is_none() ? 1 : whole(model["vset_cycles"]);
    m.registers = whole(model["registers"]);
    m.widestGroup = whole(model["widest_group"]);
    m.loadToUse = whole(model["load_to_use"]);
    m.stackRegisters = nb::cast<int64_t>(model["stack_registers"]);
    if (nb::object ports = model["ports"]; !ports.is_none())
      m.ports = {whole(ports[0]), whole(ports[1]), whole(ports[2])};
    for (auto [name, size] : nb::cast<nb::dict>(model["pools"])) {
      poolOf(name);
      pools.push_back(nb::borrow(name));
      m.pools.push_back({nb::cast<std::string>(nb::str(name)), nb::cast<int64_t>(size)});
    }
    nb::dict amounts = nb::cast<nb::dict>(model["amounts"]);
    for (nb::handle life : nb::object(model["lives"])) {
      nb::tuple key = nb::make_tuple(life[0], life[1]);
      int at = kindOf(key);
      if (at == (int)m.kinds.size())
        m.kinds.push_back({poolOf(life[0]), nb::cast<int64_t>(amounts[key])});
      m.lives.push_back({at, ints(life[2])});
    }
    if (nb::len(poolOf.of) != m.pools.size())
      throw nb::value_error("OrderBlock: something is held of a pool the model does not state");
  }

  void check(const std::vector<int> &order) const {
    for (int x : order)
      if (x < 0 || x >= (int)m.ops.size() || order.size() != m.ops.size())
        throw nb::value_error("OrderBlock: not an order of the block's ops");
  }
};

BlockSettings readSettings(nb::dict st) {
  auto number = [&](const char *name) { return whole(st[name]); };
  auto flag = [&](const char *name) { return truth(st[name]); };
  BlockSettings out;
  out.hoistRangeForRegisterProducers = number("hoist_range_for_register_producers");
  out.longLiveRangeThreshold = number("long_live_range_threshold");
  out.maxMaskLiveRange = number("max_mask_live_range");
  out.maxLoadLiveRange = number("max_load_live_range");
  out.roomForRegisterDependency = number("room_for_register_dependency");
  out.denseRatio = number("dense_ratio");
  out.anchorDistanceCap = number("anchor_distance_cap");
  out.orderEdgeLatency = number("order_edge_latency");
  out.anchorMinEdgeLatency = number("anchor_min_edge_latency");
  out.hoistRangeDivisor = number("hoist_range_divisor");
  out.flowdownSideEffecting = flag("flowdown_side_effecting");
  out.regionIsCustomCall = flag("region_is_custom_call");
  out.noInstructionNodes = flag("no_instruction_nodes");
  out.denseOutgoingStoreLoadFree = flag("dense_outgoing_store_load_free");
  out.membersExcludeStoreCritical = flag("members_exclude_store_critical");
  out.longRangeNeedsBoth = flag("long_range_needs_both");
  out.findBeforeKeepsOwn = flag("find_before_keeps_own");
  out.asyncOpsLead = flag("async_ops_lead");
  out.oneTimeLine = flag("one_time_line");
  out.accumulationWeight = flag("accumulation_weight");
  out.onDemandPopsFlow = flag("on_demand_pops_flow");
  out.unitPopsFlow = flag("unit_pops_flow");
  out.microOpsTakeEarlierSlots = flag("micro_ops_take_earlier_slots");
  out.memoryIssueAndService = flag("memory_issue_and_service");
  out.loadsIssueAtTheirReader = flag("loads_issue_at_their_reader");
  out.withinRegisters = flag("within_registers");
  out.oneVectorConfigurationACycle = flag("one_vector_configuration_a_cycle");
  out.reserveVsetSlot = flag("reserve_vset_slot");
  out.configurationsAdjacent = flag("configurations_adjacent");
  out.stage2 = flag("stage2");
  return out;
}

nb::dict orderOf(const Block &b, nb::dict settings, const std::vector<std::pair<int, int>> &extra) {
  BlockOrder got = orderBlock(b.m, readSettings(settings), extra);
  nb::dict out, stats, graph;
  nb::list cycles, segments;
  for (int c : got.cycle)
    cycles.append(c < 0 ? nb::none() : nb::object(nb::int_(c)));
  for (const SegmentFacts &s : got.segments) {
    nb::dict facts;
    facts["ops"] = s.ops;
    facts["critical"] = s.critical;
    facts["L"] = s.length;
    facts["dense"] = s.dense;
    facts["stores_critical"] = s.storesCritical;
    facts["anchored"] = s.anchored;
    facts["first_cycle"] = s.firstCycle;
    facts["last_cycle"] = s.lastCycle;
    segments.append(facts);
  }
  const PlacementCounts &c = got.counts;
  stats["held_to_frontier"] = c.heldToFrontier;
  stats["issued_ahead"] = c.issuedAhead;
  stats["ahead_cycles"] = c.aheadCycles;
  stats["waits_beside"] = c.waitsBeside;
  stats["fixed"] = c.fixed;
  stats["movable"] = c.movable;
  stats["moved"] = c.moved;
  stats["moved_cycles"] = c.movedCycles;
  graph["capacity_edges"] = got.capacityEdges;
  graph["extra_edges"] = got.extraEdges;
  graph["nodes"] = got.nodes;
  graph["virtual_cycles"] = got.virtualCycles;
  out["order"] = got.order;
  out["stage1"] = got.stage1;
  out["B"] = cycles;
  out["forced"] = got.forced;
  out["fixed"] = got.fixed;
  out["segments"] = segments;
  out["stats"] = stats;
  out["graph"] = graph;
  return out;
}

} // namespace

void bindOrderBlock(nb::module_ &m) {
  nb::exception<Unorderable>(m, "Unorderable", PyExc_RuntimeError);
  nb::class_<Block>(m, "OrderBlock", "A block's model (generic_sched/critical.py FIELDS), as numbers.")
      .def(nb::init<nb::dict>(), nb::arg("model"))
      .def("order", orderOf, nb::arg("settings"), nb::arg("extra"),
           "The order of the block: {\"order\": every op of the model, \"stage1\": the nodes in stage 1's order (segments in "
           "program order), \"B\": per op its virtual cycle (None: no node), \"forced\": the ops phase D placed without "
           "counting them, \"fixed\": the ops phase C fixed, \"segments\": stage 1's facts a segment, \"stats\", \"graph\"}. "
           "`extra`: (pred, succ) pairs in program order, latency 0: what the caller's walk of the declarations asked. "
           "Raises Unorderable.")
      .def(
          "check",
          [](const Block &b, const std::vector<int> &order) {
            OrderCheck got = checkOrder(b.m, order);
            nb::dict peak;
            for (auto &[r, a] : got.peak)
              peak[b.resources[r]] = number(a);
            return nb::make_tuple(got.problems, peak);
          },
          nb::arg("order"),
          "(what makes `order` no valid order of the block, {(unit, resource): the most it held}).")
      .def(
          "live_registers",
          [](const Block &b, const std::vector<int> &order) {
            b.check(order);
            LiveRegisters got = liveRegisters(b.m, order);
            nb::dict out, held;
            for (auto [op, registers] : got.held)
              held[nb::int_(op)] = registers;
            out["peak"] = got.peak;
            out["at"] = got.at;
            out["median"] = got.median;
            out["p90"] = got.p90;
            out["over"] = got.over;
            out["held"] = held;
            return out;
          },
          nb::arg("order"),
          "The live registers over `order`: {\"peak\", \"at\" (position), \"median\", \"p90\", \"over\" (ops issued with more "
          "than the core's registers live), \"held\" (the live values at the peak: op -> registers)}.")
      .def(
          "pools",
          [](const Block &b, const std::vector<int> &order) {
            b.check(order);
            auto got = poolsHeld(b.m, order);
            nb::dict out;
            for (size_t p = 0; p < got.size(); ++p)
              out[b.pools[p]] = got[p];
            return out;
          },
          nb::arg("order"), "{pool: (the most `order` holds of it, the most it may)}.");
}
