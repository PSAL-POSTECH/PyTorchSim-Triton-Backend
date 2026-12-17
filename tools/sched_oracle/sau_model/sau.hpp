// SAU, an example systolic attention unit: FlashAttention's inner loop in one unit, after SystolicAttention / FSA
// (Lin, Li, Chen, Bourgeat, "SystolicAttention: Fusing FlashAttention within a Single Systolic Array", MICRO 2026,
// arXiv 2507.11331): Q is held stationary in the array, K blocks and V blocks stream through it, the row max, exp2,
// row sum and the rescale of the running output happen inside the unit, and only the normalized output leaves.
//
// Layout: the head dimension is the machine's lanes (d = lanes); a block of R rows is R elements a lane, R/8 registers
// at VLEN 256. The compiler writes a kernel's generic call once per register (convert-pytorchsim-extern-to-vcix), so
// the unit counts registers, not instructions, as the example reduce unit does: imm says the block's size.
//   sau_push  sf.vc.iv 3, imm (5 bits) = kind | log2(block registers) << 2 | last << 4
//             (kind 0 Q, 1 K, 2 V; last only on a V: its block closes the tile)
//   sau_pop   sf.vc.v.i 1: the next registers of the oldest closed tile's O / l (Br/8 registers a tile, in row order)
// Values: S = Q K^T (summed over the lanes), m' = max(m, rowmax S), P = exp2(S - m'), l = 2^(m-m') l + rowsum P,
// O = 2^(m-m') O + P V; the kernel scales Q by log2(e)/sqrt(d) itself (FSA scales inside; here outside). exp2 is exact
// (exp2f), not FSA's 8-piece PWL.
//
// Timing (cycles; every key a machine key, defaults below). A push moves its registers into the input queue
// (sau_queue_registers), as room allows; the queue feeds one register a cycle into a staging block; a complete block
// enters the array when the array is free and takes, with R its rows and Br the tile's Q rows:
//   Q: sau_load_cycles_per_row * R
//   K: sau_qk_cycles_per_row * R + sau_exp_cycles     (needs a free score slot, sau_score_entries; it waits for one)
//   V: sau_pv_cycles_per_row * R  (+ sau_final_cycles_per_row * Br + sau_final_cycles when last)
// A last V's tile then waits for room in the result queue (sau_result_entries), and the array waits with it.
// Defaults: a K and a V of R rows take 5R + 10 together, FSA's 5N+10 cycles for an N x N tile (its Sec. 3.5) with N
// taken as R -- an ASSUMPTION, as is the 3:2 split between K and V; the final rescale 2Br + 20 is FSA's 2N+20 with
// N taken as Br (ASSUMPTION); one Q row a cycle is an ASSUMPTION (FSA preloads Q, it gives no separate count here).
//
// Program-order checks at the instruction head (faults): a Q while a tile is open; a K or V with no open tile; a V
// with no K before it in the tile, or with other rows than that K; a last V with Ks still unmatched; a last flag on
// a Q or K; kind 3 or imm bits above bit 2; an element other than 32 bits; a pop when nothing is in the unit.
// A K beyond the score slots is not a fault: it waits in the array for a V that is behind it -- it never ends.
#ifndef SAU_HPP
#define SAU_HPP

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <limits>
#include <vector>

#include "cp.hpp"
#include "tpu/machine.hpp"

namespace sau {

// A count-down that is motion while it runs (a unit's wait lives in a block).
class Timer : public cp::Block {
 public:
  Timer(cp::Unit &u, const char *name) : Block(u, name) {}
  void start(uint64_t n) { left_ = n; }
  bool running() const { return left_ > 0; }

 private:
  void cycle() override {
    if (left_) {
      left_--;
      moved();
    }
  }
  void clear() override { left_ = 0; }
  uint64_t left_ = 0;
};

class Sau : public cp::Unit {
  using Insn = cp::Insn;
  using Rows = std::vector<std::vector<float>>;  // [row][lane]
  enum Kind : uint32_t { Q = 0, K = 1, V = 2 };
  struct Reg {  // one register of a block
    uint32_t kind = 0, rows = 0, regs = 1;   // rows: this register's rows; regs: the block's registers
    bool last = false;
    Rows v;     // this register's rows [r][lane] (the functional host only)
  };
  struct Block {
    uint32_t kind = 0, rows = 0;
    bool last = false;
    Rows v;     // [row][lane]
  };
  struct Result {
    Rows o;     // [row][lane], normalized (the functional host only)
    uint32_t registers = 0, taken = 0;
  };

 public:
  static constexpr uint32_t FORM = 0xFE00707F;
  static constexpr cp::Encoding PUSH{0x2E00305B, FORM, "sau_push"};  // sf.vc.iv 3
  static constexpr cp::Encoding POP{0x0400305B, FORM, "sau_pop"};    // sf.vc.v.i 1

  Sau(cp::Model &model, const char *name) : cp::Unit(model, name) {
    register_insn(PUSH);
    register_insn(POP);
  }
  void configure(const cp::Params &config) override {
    input_.configure(config.uint("sau_queue_registers", 16));
    output_.configure(config.uint("sau_result_entries", 2));
    scores_max_ = config.uint("sau_score_entries", 1);
    if (!scores_max_) throw cp::ParamError("sau_score_entries", "0", "is not a buffer size: at least 1");
    load_ = config.uint("sau_load_cycles_per_row", 1);
    qk_ = config.uint("sau_qk_cycles_per_row", 3);
    exp_ = config.uint("sau_exp_cycles", 10);
    pv_ = config.uint("sau_pv_cycles_per_row", 2);
    fin_row_ = config.uint("sau_final_cycles_per_row", 2);
    fin_ = config.uint("sau_final_cycles", 20);
  }
  void reset() override {
    moved_ = 0;
    checked_ = false;
    open_ = false;
    head_k_.clear();
    counted_ = 0;
    staging_ = Block{};
    staged_ = 0;
    staging_full_ = false;
    busy_ = false;
    step_ = Block{};
    scores_n_ = 0;
    br_ = 0;
    qm_.clear();
    s_.clear();
    m_.clear();
    l_.clear();
    o_.clear();
  }
  void cycle() override {
    // 1. the array's step ends; a last V's tile waits for the result queue
    if (busy_ && !timer_.running()) {
      if (step_.kind == V && step_.last) {
        if (!output_.full()) {
          Result r;
          r.o = o_;
          r.registers = (br_ + 7) / 8;
          for (size_t i = 0; i < r.o.size(); i++)
            for (float &x : r.o[i]) x /= l_[i];
          (void)output_.push(std::move(r));
          tiles_.add(1);
          busy_ = false;
        }
      } else {
        busy_ = false;
      }
    }
    // 2. a staged block enters the free array (a K waits for a score slot)
    if (!busy_ && staging_full_ && !(staging_.kind == K && scores_n_ >= scores_max_)) {
      step_ = std::move(staging_);
      staging_ = Block{};
      staging_full_ = false;
      staged_ = 0;
      busy_ = true;
      timer_.start(begin(step_));
      blocks_.add(1);
    }
    // 3. one register a cycle from the input queue to the staging block
    if (!staging_full_ && input_.length()) {
      Reg r = input_.pop();
      if (!staged_) {
        staging_.kind = r.kind;
        staging_.rows = 0;
        staging_.last = r.last;
        staging_.v.clear();
      }
      staging_.rows += r.rows;
      for (auto &row : r.v) staging_.v.push_back(std::move(row));
      registers_.add(1);
      if (++staged_ == r.regs) staging_full_ = true;
    }
    // 4. the head instruction
    if (insns().length() && head(insns().front())) {
      insns().pop();
      instructions_.add(1);
      moved_ = 0;
      checked_ = false;
    }
  }
  void trace_queues(const Insn &) const override {
    std::printf(", input queue %u, results %u, scores %u", static_cast<uint32_t>(input_.size()),
                static_cast<uint32_t>(output_.size()), scores_n_);
  }

 private:
  // The block's cycles in the array, and its values (the functional host: in program order, so the running state is
  // the tile's).
  uint64_t begin(const Block &b) {
    if (b.kind == Q) {
      br_ = b.rows;
      if (functional()) {
        qm_ = b.v;
        m_.assign(b.rows, -std::numeric_limits<float>::infinity());
        l_.assign(b.rows, 0.0f);
        o_.assign(b.rows, std::vector<float>(ctx().num_lanes(), 0.0f));
      } else {
        m_.assign(b.rows, 0.0f);
        l_.assign(b.rows, 1.0f);
        o_.assign(b.rows, std::vector<float>());
      }
      return load_ * b.rows;
    }
    if (b.kind == K) {
      scores_n_++;
      if (functional()) {
        Rows s(br_, std::vector<float>(b.rows, 0.0f));
        for (uint32_t i = 0; i < br_; i++)
          for (uint32_t j = 0; j < b.rows; j++) {
            float acc = 0.0f;
            for (size_t lane = 0; lane < b.v[j].size(); lane++) acc += qm_[i][lane] * b.v[j][lane];
            s[i][j] = acc;
          }
        s_.push_back(std::move(s));
      }
      return qk_ * b.rows + exp_;
    }
    scores_n_--;
    if (functional()) {
      Rows s = std::move(s_.front());
      s_.pop_front();
      for (uint32_t i = 0; i < br_; i++) {
        float mx = m_[i];
        for (float x : s[i]) mx = std::max(mx, x);
        const float alpha = std::exp2(m_[i] - mx);
        float sum = 0.0f;
        std::vector<float> p(b.rows);
        for (uint32_t j = 0; j < b.rows; j++) sum += p[j] = std::exp2(s[i][j] - mx);
        l_[i] = alpha * l_[i] + sum;
        for (size_t lane = 0; lane < o_[i].size(); lane++) {
          float acc = 0.0f;
          for (uint32_t j = 0; j < b.rows; j++) acc += p[j] * b.v[j][lane];
          o_[i][lane] = alpha * o_[i][lane] + acc;
        }
        m_[i] = mx;
      }
    }
    return pv_ * b.rows + (b.last ? fin_row_ * br_ + fin_ : 0);
  }
  bool head(const Insn &in) {
    if ((in.bits & FORM) == PUSH.match) {
      const uint32_t imm = cp::rs1(in), kind = imm & 3, size = 1u << ((imm >> 2) & 3), regs = cp::group_size(in);
      const bool last = (imm >> 4) & 1;
      if (!checked_) {  // the program-order checks, once per instruction; block checks at a block's first register
        checked_ = true;
        const char *why = nullptr;
        const bool first = !counted_;
        if (in.sew_bits != 32) why = "an element other than 32 bits";
        else if (kind == 3) why = "imm is no kind (0 Q, 1 K, 2 V)";
        else if (last && kind != V) why = "the last flag on a Q or K";
        else if (!first && (kind != blk_kind_ || size != blk_size_ || last != blk_last_))
          why = "a push of another block before the open block's registers are all pushed";
        else if (counted_ + regs > size) why = "a push past its block's registers";
        else if (first && kind == Q && open_) why = "a Q while a tile is open (its last V not pushed)";
        else if (first && kind != Q && !open_) why = "a K or V with no open tile (no Q)";
        else if (first && kind == V && head_k_.empty()) why = "a V with no K before it";
        else if (first && kind == V && head_k_.front() != size) why = "a V of other registers than its K";
        else if (first && kind == V && last && head_k_.size() > 1) why = "a last V with Ks still unmatched";
        if (why) {
          fail(in, tpu::message("sau_push: %s", why));
          return true;
        }
        if (first) {
          blk_kind_ = kind, blk_size_ = size, blk_last_ = last;
          if (kind == Q) open_ = true;
          if (kind == K) head_k_.push_back(size);
          if (kind == V) {
            head_k_.pop_front();
            if (last) open_ = false;
          }
        }
        counted_ = (counted_ + regs) % size;
      }
      for (; moved_ < regs; moved_++) {
        if (input_.full()) break;
        Reg r;
        r.kind = kind, r.regs = size, r.last = last;
        const uint32_t per = 8, from = moved_ * per;   // rows of this register (VLEN 256 / 32 bits; vl caps it)
        r.rows = in.vl > from ? std::min(per, static_cast<uint32_t>(in.vl) - from) : 0;
        if (functional()) {
          r.v = pushed(ctx(), in, moved_);
          r.rows = static_cast<uint32_t>(r.v.size());
        }
        (void)input_.push(std::move(r));
      }
      if (moved_ == regs) complete(in);
      return moved_ == regs;
    }
    const uint32_t regs = cp::group_size(in);
    for (; moved_ < regs && output_.length(); moved_++) {
      Result &r = output_.front();
      const uint32_t j = r.taken++;
      if (functional()) {
        const cp::ExecContext &host = ctx();
        const uint32_t per = host.vlen_bits() / 32;
        for (uint32_t lane = 0; lane < host.num_lanes(); lane++)
          for (uint32_t k = 0; k < per && j * per + k < r.o.size() && moved_ * per + k < in.vl; k++)
            if (lane < r.o[j * per + k].size())
              host.vreg_mut<float>(lane, cp::rd(in))[moved_ * per + k] = r.o[j * per + k][lane];
      }
      if (r.taken == r.registers) (void)output_.pop();
    }
    if (moved_ == regs) {
      complete(in);
      return true;
    }
    if (!input_.size() && !staged_ && !staging_full_ && !busy_ && !output_.size()) {
      fail(in, tpu::message("sau_pop: no tile was closed for it"));
      return true;
    }
    return false;
  }
  // Rows j*per .. of the block (register j of vs2's group), [row][lane].
  static Rows pushed(const cp::ExecContext &host, const Insn &in, uint32_t j) {
    const uint32_t per = host.vlen_bits() / 32, from = j * per, to = std::min(in.vl, from + per);
    Rows out;
    for (uint32_t i = from; i < to; i++) {
      std::vector<float> row(host.num_lanes());
      for (uint32_t lane = 0; lane < host.num_lanes(); lane++) row[lane] = host.vreg<float>(lane, cp::rs2(in))[i];
      out.push_back(std::move(row));
    }
    return out;
  }

  cp::Counter instructions_{*this, "instructions", 1};
  cp::Counter registers_{*this, "registers", 1};
  cp::Counter blocks_{*this, "blocks", 1};
  cp::Counter tiles_{*this, "tiles", 1};
  cp::Queue<Reg> input_{*this, "input"};
  cp::Queue<Result> output_{*this, "output"};
  Timer timer_{*this, "array"};
  // head (program order)
  uint32_t moved_ = 0;
  bool checked_ = false;
  bool open_ = false;
  std::deque<uint32_t> head_k_;
  uint32_t counted_ = 0, blk_kind_ = 0, blk_size_ = 1;
  bool blk_last_ = false;
  // staging and array
  Block staging_;
  uint32_t staged_ = 0;
  bool staging_full_ = false;
  bool busy_ = false;
  Block step_;
  uint32_t scores_n_ = 0;
  uint64_t scores_max_ = 1, load_ = 1, qk_ = 3, exp_ = 10, pv_ = 2, fin_row_ = 2, fin_ = 20;
  // the tile's running values (the functional host only, except the row counts)
  uint32_t br_ = 0;
  Rows qm_;
  std::deque<Rows> s_;
  std::vector<float> m_, l_;
  Rows o_;
};

}  // namespace sau

#endif
