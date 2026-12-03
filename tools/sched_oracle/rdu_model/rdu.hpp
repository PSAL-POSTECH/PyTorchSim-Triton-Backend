// A reduce unit (an example unit): sums and maxes, per lane, the elements pushed to it. rdu_push queues its registers; its imm
// is log2 of the registers a group has, so however the compiler splits a tile into instructions the unit closes a
// group every 2^imm registers. One register a cycle enters a tree of rdu_latency_cycles; when a group's last
// register leaves the tree the group's (sum, max) joins the result queue. rdu_pop takes the oldest result:
// vd[0] = sum, vd[1] = max. Many pushes, one pop.
#ifndef RDU_HPP
#define RDU_HPP

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "tpu/machine.hpp"
#include "tpu/values.hpp"

namespace rdu {

class Rdu : public tpu::Component {
  using Host = cp::Host;
  using Insn = cp::Insn;
  struct Row {
    std::vector<std::vector<float>> v;  // per lane, this register's elements (Spike only)
    bool last = false;
  };
  struct Result {
    std::vector<float> sum, max;
  };

 public:
  static constexpr uint32_t FORM = 0xFE00707F;
  static constexpr cp::Encoding PUSH{0x2E00305B, FORM, "rdu_push"};  // sf.vc.iv 3
  static constexpr cp::Encoding POP{0x0400305B, FORM, "rdu_pop"};    // sf.vc.v.i 1

  Rdu(cp::Coprocessor &cp, const char *name) : Component(cp, name) {
    register_insn(PUSH);
    register_insn(POP);
  }
  void configure(const cp::Config &config) override {
    const uint64_t latency = config.uint("rdu_latency_cycles", 24);
    if (latency == 0) throw cp::ConfigError("rdu_latency_cycles", "0", "is not a pipeline depth: at least 1");
    tree_.configure(latency, 1);
    input_.configure(config.uint("rdu_queue_registers", 16));
    output_.configure(config.uint("rdu_result_entries", 4));
  }
  void reset() override {
    moved_ = 0;
    counted_ = 0;
    acc_ = Result{};
  }
  void cycle() override {
    if (tree_.length()) {
      if (!tree_.front().last) {
        accumulate(tree_.pop());
      } else if (!output_.full()) {
        accumulate(tree_.pop());
        (void)output_.push(std::move(acc_));
        acc_ = Result{};
        groups_.add(1);
      }
    }
    if (input_.length() && tree_.push(std::move(input_.front()))) {
      input_.pop();
      registers_.add(1);
    }
    if (insns().length() && head(insns().front())) {
      insns().pop();
      instructions_.add(1);
      moved_ = 0;
    }
  }
  void trace_queues(const vcix_insn &) const override {
    std::printf(", input queue %u, results %u", static_cast<uint32_t>(input_.size()),
                static_cast<uint32_t>(output_.size()));
  }

 private:
  bool head(const Insn &in) {
    if ((in.bits & FORM) == PUSH.match) {
      if (in.sew_bits != 32) {
        fault(in, tpu::message("rdu_push: an element of %u bits is not supported", in.sew_bits));
        return true;
      }
      const uint32_t registers = cp::group_size(in);
      for (; moved_ < registers; moved_++) {
        Row row;
        if (input_.full()) break;
        row.last = ++counted_ == (1u << cp::rs1(in));
        if (row.last) counted_ = 0;
        values([&](const Host &host) { row.v = pushed(host, in, moved_); });
        (void)input_.push(std::move(row));
      }
      if (moved_ == registers) complete(in);
      return moved_ == registers;
    }
    if (output_.length()) {
      const Result r = output_.pop();
      values([&](const Host &host) {
        for (uint32_t lane = 0; lane < host.lanes() && lane < r.sum.size(); lane++) {
          if (in.vl > 0) tpu::put<float>(host, lane, cp::rd(in), 0, r.sum[lane]);
          if (in.vl > 1) tpu::put<float>(host, lane, cp::rd(in), 1, r.max[lane]);
        }
      });
      complete(in);
      return true;
    }
    if (!input_.size() && tree_.idle() && !output_.size()) {
      fault(in, tpu::message("rdu_pop: no group was ended for it"));
      return true;
    }
    return false;
  }
  static std::vector<std::vector<float>> pushed(const Host &host, const Insn &in, uint32_t j) {
    const uint32_t per = host.vlen_bits() / 32, from = j * per, to = std::min(in.vl, from + per);
    std::vector<std::vector<float>> out(host.lanes());
    for (uint32_t lane = 0; lane < host.lanes(); lane++)
      for (uint32_t i = from; i < to; i++) out[lane].push_back(tpu::get<float>(host, lane, cp::rs2(in), i));
    return out;
  }
  void accumulate(const Row &row) {
    if (acc_.sum.size() < row.v.size()) {
      acc_.sum.resize(row.v.size(), 0.0f);
      acc_.max.resize(row.v.size(), -std::numeric_limits<float>::infinity());
    }
    for (size_t lane = 0; lane < row.v.size(); lane++)
      for (float x : row.v[lane]) {
        acc_.sum[lane] += x;
        acc_.max[lane] = std::max(acc_.max[lane], x);
      }
  }

  cp::Counter instructions_{*this, "instructions", 1};
  cp::Counter registers_{*this, "registers", 1};
  cp::Counter groups_{*this, "groups", 1};
  cp::Queue<Row> input_{*this, "input"};
  cp::Pipeline<Row> tree_{*this, "tree"};
  cp::Queue<Result> output_{*this, "output"};
  Result acc_;
  uint32_t moved_ = 0, counted_ = 0;
};

}  // namespace rdu

#endif
