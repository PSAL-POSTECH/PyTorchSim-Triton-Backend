#include "PyTorchSim/AllocatedMir.h"

#include <algorithm>
#include <regex>
#include <stdexcept>

namespace pytorchsim {

int Names::operator()(std::string_view name) {
  auto got = of.find(name);
  if (got != of.end())
    return got->second;
  names.emplace_back(name);
  of.emplace(names.back(), (int)names.size() - 1);
  return names.size() - 1;
}

int Names::find(std::string_view name) const {
  auto got = of.find(name);
  return got == of.end() ? -1 : got->second;
}

std::pair<std::string_view, std::string_view> partition(std::string_view s, std::string_view by) {
  size_t at = s.find(by);
  if (at == std::string_view::npos)
    return {s, {}};
  return {s.substr(0, at), s.substr(at + by.size())};
}

std::string_view strip(std::string_view s) {
  while (!s.empty() && isspace((unsigned char)s.front()))
    s.remove_prefix(1);
  while (!s.empty() && isspace((unsigned char)s.back()))
    s.remove_suffix(1);
  return s;
}

bool readInteger(std::string_view s, int64_t &value) {
  bool minus = !s.empty() && s[0] == '-';
  if (minus)
    s.remove_prefix(1);
  if (s.empty() || s.size() > 18 || !std::all_of(s.begin(), s.end(), isDigit))
    return false;
  value = 0;
  for (char c : s)
    value = value * 10 + (c - '0');
  if (minus)
    value = -value;
  return true;
}

int64_t signedBits(__int128 x, int bits) {
  __int128 half = (__int128)1 << (bits - 1), all = (__int128)1 << bits, m = (x + half) % all;
  return (int64_t)((m < 0 ? m + all : m) - half);
}

std::vector<std::string_view> splitOperands(std::string_view s) {
  std::vector<std::string_view> out;
  int depth = 0;
  size_t start = 0;
  for (size_t k = 0; k < s.size(); ++k) {
    char c = s[k];
    if (c == '(' || c == '[' || c == '{' || c == '<')
      ++depth;
    else if (c == ')' || c == ']' || c == '}' || c == '>')
      --depth;
    else if (c == ',' && !depth) {
      out.push_back(strip(s.substr(start, k - start)));
      start = k + 1;
    }
  }
  out.push_back(strip(s.substr(start)));
  return out;
}

std::vector<std::string_view> operandsOf(const MirInstruction &i) {
  std::string_view body = partition(i.text, " :: ").first;
  size_t eq = body.find(" = ");
  return splitOperands(
      body.substr(body.find(i.op->name, eq == std::string_view::npos ? 0 : eq + 1) + i.op->name.size()));
}

// Where the memory operand that starts at the bracket `at` ends, or npos: brackets one deep, and names in backquotes.
static size_t operandEnd(std::string_view s, size_t at) {
  for (size_t k = at + 1; k < s.size(); ++k) {
    if (s[k] == ')')
      return k + 1;
    if (s[k] != '`' && s[k] != '(')
      continue;
    size_t close = s[k] == '`' ? s.find('`', k + 1) : s.find_first_of("()", k + 1);
    if (close == std::string_view::npos || s[close] == '(')
      return std::string_view::npos;
    k = close;
  }
  return std::string_view::npos;
}

std::vector<std::string_view> memoryOperands(std::string_view s) {
  std::vector<std::string_view> out;
  for (size_t at = s.find('('); at != std::string_view::npos;) {
    size_t end = operandEnd(s, at);
    if (end != std::string_view::npos)
      out.push_back(s.substr(at, end - at));
    at = s.find('(', end == std::string_view::npos ? at + 1 : end);
  }
  return out;
}

bool nextRegister(std::string_view text, size_t from, MirRegister &got) {
  static const std::string_view kFlags[] = {"implicit-def", "implicit", "dead",          "killed",  "undef",
                                            "renamable",    "def",      "early-clobber", "internal"};
  size_t start = from; // a physical register's `$`, or the `%` of a virtual one
  for (;; ++start) {
    start = text.find_first_of("$%", start);
    if (start == std::string_view::npos)
      return false;
    if (start + 1 < text.size() && (text[start] == '$' ? isWord(text[start + 1]) : isDigit(text[start + 1])))
      break;
  }
  size_t end = start + 1, at = text[start] == '$' ? end : start;
  while (end < text.size() && isWord(text[end]))
    ++end;
  for (bool more = true; more;) {
    more = false;
    size_t word = start;
    while (word > from && isspace((unsigned char)text[word - 1]))
      --word;
    if (word == start)
      break;
    std::string_view before = text.substr(from, word - from);
    for (std::string_view flag : kFlags)
      if (endsWith(before, flag)) {
        start = word - flag.size();
        more = true;
        break;
      }
  }
  got = {start, at, text.substr(start, at - start), text.substr(at, end - at)};
  return true;
}

// Whether `left` is a list of registers and nothing else.
static bool onlyRegisters(std::string_view left) {
  for (size_t at = 0;;) {
    MirRegister r;
    if (!nextRegister(left, at, r) || r.start != at)
      return false;
    at = std::min(left.find(',', r.end()), left.size()); // behind a virtual one its part and its class
    if (at == left.size())
      return true;
    if (left.substr(at, 2) != ", ")
      return false;
    at += 2;
  }
}

const std::vector<int> &MirText::covered(std::string_view name) {
  auto got = covers.try_emplace(std::string(name));
  std::vector<int> &out = got.first->second;
  if (!got.second)
    return out;
  auto digits = [](std::string_view s) { return !s.empty() && std::all_of(s.begin(), s.end(), isDigit); };
  for (size_t at = 0; at <= name.size();) {
    std::string_view part = name.substr(at, name.find('_', at) - at);
    at += part.size() + 1;
    std::string_view number = part.substr(std::min<size_t>(1, part.size()));
    int many = 1;
    if (startsWith(part, "v") && number.size() > 2 && number[number.size() - 2] == 'm' && isDigit(number.back())) {
      many = number.back() - '0';
      number.remove_suffix(2);
    }
    if (startsWith(part, "v") && digits(number)) {
      for (int k = 0, first = std::stoi(std::string(number)); k < many; ++k)
        out.push_back(registers("v" + std::to_string(first + k)));
    } else if ((startsWith(part, "x") || startsWith(part, "f")) && digits(number)) {
      if (part != "x0")
        out.push_back(registers(part));
    } else if (part != "w" && part != "h" && part != "f" && part != "d") {
      out.assign(1, registers(name));
      return out;
    }
  }
  return out;
}

const MirOperation &MirText::operation(std::string_view name) {
  auto got = operations.try_emplace(std::string(name));
  MirOperation &out = got.first->second;
  if (!got.second)
    return out;
  static const std::regex kLmul("_M(\\d)(?:_|$)"), kWhole("^V[LS](\\d)R"), kWholeMove("^VMV(\\d)R"),
      kVset("^PseudoVSET(IVLI|VLIX0X0|VLIX0|VLI)$"), kUnit("^PseudoSF_VC_(V_)?[A-Z]+(_SE)?_MF?\\d$"),
      kLoadStore("^(V[LS][1248]R(E\\d+)?_V|PseudoV[LS]S?E\\d+_V_\\w+|L[BHWD]U?|S[BHWD]|F[LS][HWD])$"),
      kVector("^(VMV[1248]R_V|PseudoV(?!SET|[LS]S?E\\d|[LS](SEG|SSEG|[UO]X)|[LS]M_V|LE\\d+FF)\\w+)$"),
      kScalar("^(ADDI?W?|SUBW?|MUL(H|HU|HSU|W)?|(DIV|REM)U?W?|ANDI?|ORI?|XORI?|S(LL|RL|RA)I?W?|SLTI?U?|LUI|AUIPC|"
              "F(ADD|SUB|MUL|DIV|MIN|MAX|SGNJN?X?|MADD|MSUB|NMADD|NMSUB|SQRT|CVT|EQ|LT|LE|MV|CLASS)_\\w+|"
              "INIT_UNDEF)$"),
      // one side is a group twice as wide as the other
      kTwoWidths("^PseudoV(W|FW|NSR[AL]|NCLIP|FNCVT)"), kCompare("^PseudoVMF?(S|EQ|NE|LT|LE|GT|GE)"),
      kLoadGroup("^VL([1248])RE\\d+_V$"), kStoreGroup("^VS([1248])R_V$"), kMoveGroup("^VMV[1248]R_V$"),
      kCall("CALL|TAIL");
  static const std::pair<const char *, std::regex> kVectorClass[] = {
      {"vector_div", std::regex("^PseudoV(F?R?DIV|REM)")},
      {"vector_mul", std::regex("^PseudoV(F?W?N?M(UL|ACC|ADD|SAC|SUB)|SMUL|FSQRT)")},
      {"vector_reduce", std::regex("^PseudoVF?W?RED")},
      {"vector_misc", std::regex("^(VMV\\d|PseudoV(F?[WN]?CVT|[SZ]EXT|F?MV_|F?SLIDE|RGATHER|COMPRESS|ID_))")}};
  static const std::pair<const char *, std::regex> kScalarClass[] = {
      {"scalar_fp", std::regex("^F")}, {"scalar_div", std::regex("^(DIV|REM)")}, {"scalar_mul", std::regex("^MUL")}};
  static const std::string_view kMakesScalar[] = {"LUI", "AUIPC", "ADDI", "ADDIW", "ADD", "SLLI"};
  const std::string op(name);
  std::smatch m;
  auto is = [&](const std::regex &what) { return std::regex_search(op, m, what); };
  auto one = [&](const std::regex &what) { return is(what) ? m[1].str()[0] - '0' : 0; };
  out.name = op;
  out.pops = startsWith(op, "PseudoSF_VC_V_");
  out.loads = one(kLoadGroup);
  out.stores = one(kStoreGroup);
  out.moves = is(kMoveGroup);
  out.makesScalar = std::find(std::begin(kMakesScalar), std::end(kMakesScalar), op) != std::end(kMakesScalar);
  out.calls = is(kCall);
  out.known = true;
  int lmul = is(kLmul) ? m[1].str()[0] - '0' : 1;
  if (is(kLoadStore)) {
    int whole = one(kWhole);
    out.kind = MirKind::load;
    out.microOps = whole ? whole : lmul;
    return out;
  }
  if (is(kVset)) {
    out.kind = MirKind::vset;
    out.microOps = 1;
    return out;
  }
  bool unit = is(kUnit);
  if (!unit && is(kVector)) {
    int whole = one(kWholeMove);
    bool compare = is(kCompare), gather = holds(op, "VRGATHER");
    out.kind = MirKind::valu;
    out.microOps = whole            ? whole
                   : gather         ? lmul * lmul
                   : is(kTwoWidths) ? 2 * lmul
                   : compare        ? lmul + 1
                                    : lmul;
    std::string cls = "vector_add";
    for (const auto &[named, what] : kVectorClass)
      if (is(what)) {
        cls = named;
        break;
      }
    out.late = compare || gather || cls == "vector_reduce";
    out.classCycles = classes.at(cls);
    return out;
  }
  bool scalar = is(kScalar);
  std::string cls = "scalar_int";
  for (const auto &[named, what] : kScalarClass)
    if (scalar && is(what)) {
      cls = named;
      break;
    }
  out.microOps = op == "INIT_UNDEF" ? 0 : 1;
  out.classCycles = classes.at(cls);
  out.known = scalar || unit;
  return out;
}

static std::optional<int64_t> typeBytes(std::string_view t) {
  int64_t n;
  if (startsWith(t, "[") && endsWith(t, "]")) {
    auto [many, of] = partition(t.substr(1, t.size() - 2), " x ");
    std::optional<int64_t> bytes = typeBytes(of);
    if (!readInteger(many, n) || !bytes)
      return std::nullopt;
    return n * *bytes;
  }
  if (t == "half" || t == "bfloat")
    return 2;
  if (t == "float")
    return 4;
  if (t == "double" || t == "ptr")
    return 8;
  if (t.empty() || !readInteger(t.substr(1), n))
    return std::nullopt;
  return n / 8;
}

// `s` without the pointer type before it.
static std::string_view behindPointerType(std::string_view s) {
  if (!startsWith(s, "ptr "))
    return s;
  std::string_view rest = s.substr(4);
  if (!startsWith(rest, "addrspace("))
    return rest;
  size_t close = rest.find(") ");
  return close == std::string_view::npos ? s : rest.substr(close + 2);
}

// (object, byte) of a global, or of a getelementptr of constants by one index or to a packed struct's field.
static std::optional<std::pair<std::string, int64_t>> constantAddress(std::string_view e) {
  if (e.size() > 1 && e[0] == '@' &&
      std::all_of(e.begin() + 1, e.end(), [](char c) { return isWord(c) || c == '.' || c == '$'; }))
    return std::make_pair(std::string(e), (int64_t)0);
  std::string_view s = behindPointerType(e);
  if (!startsWith(s, "getelementptr") || !endsWith(s, ")"))
    return std::nullopt;
  size_t open = 13;
  while (open < s.size() && ((s[open] >= 'a' && s[open] <= 'z') || s[open] == ' '))
    ++open;
  if (open >= s.size() || s[open] != '(' || s[open - 1] != ' ')
    return std::nullopt;
  std::vector<std::string_view> parts = splitOperands(s.substr(open + 1, s.size() - open - 2));
  if (parts.size() < 3 || parts.size() > 4)
    return std::nullopt;
  auto at = constantAddress(behindPointerType(parts[1]));
  int64_t index[2] = {0, 0};
  for (size_t k = 2; k < parts.size(); ++k)
    if (!readInteger(strip(partition(parts[k], " ").second), index[k - 2]))
      return std::nullopt;
  if (!at)
    return std::nullopt;
  std::string_view ty = parts[0];
  if (parts.size() == 3) {
    std::optional<int64_t> bytes = typeBytes(ty);
    if (!bytes)
      return std::nullopt;
    at->second += index[0] * *bytes;
    return at;
  }
  if (index[0] || index[1] < 0 || !startsWith(ty, "<{") || ty.size() < 4)
    return std::nullopt;
  std::vector<std::string_view> fields = splitOperands(ty.substr(2, ty.size() - 4));
  for (size_t k = 0; k < std::min<size_t>(index[1], fields.size()); ++k) {
    std::optional<int64_t> bytes = typeBytes(fields[k]);
    if (!bytes)
      return std::nullopt;
    at->second += *bytes;
  }
  return at;
}

const MirAccess &MirText::access(std::string_view operand) {
  auto got = accesses.try_emplace(std::string(operand), MirAccess{false, true, -1, 0, -1});
  MirAccess &out = got.first->second;
  if (!got.second)
    return out;
  static const std::regex kAccess("^(?:dereferenceable |invariant |non-temporal )*(load|store) "
                                  "(?:\\((<[^>]*>|\\w+)\\)|unknown-size)"),
      kType("^(?:<(vscale x )?(\\d+) x )?s(\\d+)>?$");
  const std::string said(operand);
  std::smatch m;
  if (!std::regex_search(said, m, kAccess))
    return out;
  std::string_view at = operand.substr(m.length(0));
  if (!at.empty() && !startsWith(at, " from ") && !startsWith(at, " into "))
    return out;
  at.remove_prefix(std::min<size_t>(6, at.size()));
  out.plain = true;
  out.writes = m[1] == "store";
  int64_t bytes = -1;
  const std::string type = m[2];
  if (std::regex_search(type, m, kType)) {
    int64_t many = m[2].matched ? std::stoll(m[2]) : 1;
    bytes = ((m[1].matched ? vlen / 64 : 1) * many * std::stoll(m[3]) + 7) / 8;
  }
  for (size_t k = at.find(", "); k != std::string_view::npos; k = at.find(", ", k + 1)) {
    std::string_view word = partition(at.substr(k + 2), " ").first;
    if (k + 2 + word.size() < at.size() &&
        (word == "align" || word == "basealign" || word == "addrspace" ||
         (word.size() > 1 && word[0] == '!' && std::all_of(word.begin() + 1, word.end(), isWord)))) {
      at = at.substr(0, k);
      break;
    }
  }
  int64_t offset = 0;
  size_t plus = at.rfind(" + ");
  if (plus != std::string_view::npos && !startsWith(at.substr(plus + 3), "-") && readInteger(at.substr(plus + 3), offset))
    at = at.substr(0, plus);
  if (startsWith(at, "`")) {
    auto address = at.size() > 1 ? constantAddress(at.substr(1, at.size() - 2)) : std::nullopt;
    if (address) {
      out.object = objects(address->first);
      out.first = offset + address->second;
      out.bytes = bytes;
    }
  } else if (startsWith(at, "%stack.") || startsWith(at, "%fixed-stack.") || startsWith(at, "@")) {
    out.object = objects(at);
    out.first = offset;
    out.bytes = bytes;
  }
  return out;
}

static std::string withoutKills(std::string_view line) {
  static const std::string_view kKilled = "killed ";
  std::string out;
  out.reserve(line.size());
  for (size_t at = 0;;) {
    size_t k = line.find(kKilled, at);
    if (k == std::string_view::npos)
      return out.append(line.substr(at));
    out.append(line.substr(at, k - at));
    if (k && isWord(line[k - 1]))
      out.append(kKilled);
    at = k + kKilled.size();
  }
}

// Whether `def` stands in a register's flags as a word of its own, or behind a hyphen.
static bool defines(std::string_view flags) {
  for (size_t k = flags.find("def"); k != std::string_view::npos; k = flags.find("def", k + 1))
    if ((!k || !isWord(flags[k - 1])) && (k + 3 == flags.size() || !isWord(flags[k + 3])))
      return true;
  return false;
}

MirInstruction MirText::read(std::string_view line) {
  MirInstruction out;
  out.text = withoutKills(line);
  auto [body, memory] = partition(strip(out.text), " :: ");
  auto [left, right] = partition(body, " = ");
  if (left.size() == body.size() || !onlyRegisters(left)) {
    left = {};
    right = body;
  }
  size_t at = 0; // the words before the operation
  for (;;) {
    size_t end = at;
    while (end < right.size() && ((right[end] >= 'a' && right[end] <= 'z') || (end > at && right[end] == '-')))
      ++end;
    if (end == at || end >= right.size() || right[end] != ' ')
      break;
    at = end + 1;
  }
  size_t end = at;
  if (at < right.size() && right[at] >= 'A' && right[at] <= 'Z')
    while (end < right.size() && isWord(right[end]))
      ++end;
  out.op = &operation(right.substr(at, end - at));
  bool frame = end > at && holds(right.substr(0, at), "frame-"), wide = false;
  for (std::string_view side : {left, right}) {
    MirRegister r;
    for (size_t from = 0; nextRegister(side, from, r); from = r.end()) {
      const std::vector<int> &regs = covered(r.name);
      wide |= regs.size() > 1 && registers[regs[0]][0] == 'x';
      if (side.data() == left.data() || defines(r.flags))
        out.defs.insert(out.defs.end(), regs.begin(), regs.end());
      else if (!holds(r.flags, "undef") && r.name != "noreg")
        out.uses.insert(out.uses.end(), regs.begin(), regs.end());
    }
  }
  bool unsaid = false;
  for (std::string_view operand : memoryOperands(memory)) {
    out.memory.push_back(access(operand.substr(1, operand.size() - 2)));
    unsaid |= !out.memory.back().plain;
  }
  out.kind = out.op->kind;
  bool accesses = out.kind == MirKind::load;
  if (accesses && !out.memory.empty() && out.memory[0].plain && out.memory[0].writes)
    out.kind = MirKind::store;
  int stack = registers("x2");
  out.stays = !out.op->known || wide || unsaid || memory.empty() != out.memory.empty() ||
              out.memory.empty() == accesses || frame ||
              std::find(out.defs.begin(), out.defs.end(), stack) != out.defs.end();
  return out;
}

MirInstruction MirText::scalar(std::string text, std::string_view op, int def, std::vector<int> uses) {
  MirInstruction out;
  out.text = std::move(text);
  out.op = &operation(op);
  out.kind = out.op->kind;
  out.defs = {def};
  out.uses = std::move(uses);
  return out;
}

void MirText::rename(MirInstruction &i, const MirRenames &defs, const MirRenames &uses) {
  auto other = [](const MirRenames &to, int r) {
    for (auto [from, name] : to)
      if (from == r)
        return name;
    return r;
  };
  auto same = [](const MirRenames &to) {
    return std::all_of(to.begin(), to.end(), [](auto &one) { return one.first == one.second; });
  };
  if (same(defs) && same(uses))
    return;
  std::string_view text = i.text, body = partition(text, " :: ").first;
  size_t left = body.find(" = "), done = 0;
  std::string out;
  out.reserve(text.size() + 8);
  MirRegister r;
  for (size_t from = 0; nextRegister(body, from, r); from = r.end()) {
    const std::vector<int> &regs = covered(r.name);
    if (regs.size() != 1)
      continue;
    bool defined = (left != std::string_view::npos && r.start < left) || holds(r.flags, "implicit-def");
    int to = other(defined ? defs : uses, regs[0]);
    if (to == regs[0])
      continue;
    out.append(text.substr(done, r.at - done)).append(registers[to]);
    done = r.at + registers[regs[0]].size();
  }
  out.append(text.substr(done));
  i.text = std::move(out);
  for (int &d : i.defs)
    d = other(defs, d);
  for (int &u : i.uses)
    u = other(uses, u);
}

std::pair<std::string, std::string> MirText::addressOperands(const MirScalar &of, const std::string &label) const {
  std::string at = of.byte ? (of.byte > 0 ? " + " : " - ") + std::to_string(std::abs(of.byte)) : "",
              name = "<mcsymbol " + label + ">";
  return {"target-flags(riscv-pcrel-hi) " + objects[of.symbol] + at + ", pre-instr-symbol " + name,
          "target-flags(riscv-pcrel-lo) " + name};
}

static std::string_view label(std::string_view s) {
  size_t at = s.find("<mcsymbol ");
  return at == std::string_view::npos ? std::string_view() : partition(s.substr(at + 10), ">").first;
}

std::optional<MirScalar> MirScalars::in(int reg) const {
  auto got = held.find(reg);
  return got == held.end() ? std::nullopt : std::make_optional(got->second);
}

std::optional<MirScalar> MirScalars::of(std::string_view operand) const {
  int64_t n;
  if (readInteger(operand, n))
    return MirScalar{-1, n};
  MirRegister r;
  if (!nextRegister(operand, 0, r))
    return std::nullopt;
  if (r.name == "x0")
    return MirScalar{-1, 0};
  int reg = text.registers.find(r.name);
  return reg < 0 ? std::nullopt : in(reg);
}

std::optional<MirScalar> MirScalars::made(const MirInstruction &i) {
  const std::string &op = i.op->name;
  std::vector<std::string_view> operands = operandsOf(i);
  int64_t n;
  if (op == "LUI")
    return readInteger(operands[0], n) && n >= 0 ? std::make_optional(MirScalar{-1, signedBits((__int128)n << 12, 32)})
                                                   : std::nullopt;
  if (op == "AUIPC") {
    static const std::string_view kHigh = "target-flags(riscv-pcrel-hi) ";
    std::string_view of = operands[0];
    if (!startsWith(of, kHigh) || of.size() <= kHigh.size() + 1 || of[kHigh.size()] != '@')
      return std::nullopt;
    auto [symbol, at] = partition(of.substr(kHigh.size()), " ");
    n = 0;
    if (!std::all_of(symbol.begin() + 1, symbol.end(), [](char c) { return isWord(c) || c == '.' || c == '$'; }) ||
        (!at.empty() && ((at[0] != '+' && at[0] != '-') || at.substr(1, 1) != " " || !readInteger(at.substr(2), n))))
      return std::nullopt;
    high[std::string(label(i.text))] = {text.objects(symbol), startsWith(at, "-") ? -n : n};
    return std::nullopt;
  }
  if (operands.size() < 2)
    return std::nullopt;
  if (holds(operands[1], "riscv-pcrel-lo")) {
    auto got = high.find(std::string(label(operands[1])));
    return got == high.end() ? std::nullopt : std::make_optional(got->second);
  }
  std::optional<MirScalar> a = of(operands[0]), b = of(operands[1]);
  if (!a || !b || (a->symbol >= 0 && (b->symbol >= 0 || op == "ADDIW" || op == "SLLI")) ||
      (b->symbol >= 0 && op != "ADD") || (op == "SLLI" && (b->byte < 0 || b->byte > 63)))
    return std::nullopt;
  __int128 byte = op == "SLLI" ? (__int128)a->byte << b->byte : (__int128)a->byte + b->byte;
  if (op == "ADDIW")
    byte = signedBits(byte, 32);
  if (signedBits(byte, 32) != byte)
    return std::nullopt;
  return MirScalar{a->symbol >= 0 ? a->symbol : b->symbol, (int64_t)byte};
}

MirFunction readFunction(std::string_view body, MirText &text) {
  MirFunction out;
  for (size_t at = 0; at <= body.size();) {
    std::string_view line = body.substr(at, body.find('\n', at) - at);
    at += line.size() + 1;
    if (startsWith(line, "  bb.") && line.size() > 5 && isDigit(line[5])) {
      size_t end = 5;
      while (end < line.size() && isDigit(line[end]))
        ++end;
      out.layout.push_back({(int)out.blocks.size(), {line}});
      out.blocks.push_back({std::stoi(std::string(line.substr(5, end - 5))), {}, {}, {}});
    } else if (out.blocks.empty()) {
      out.layout.push_back({-1, {line}});
    } else if (startsWith(line, "    liveins:") || startsWith(line, "    successors:")) {
      MirBlock &b = out.blocks.back();
      out.layout.back().second.push_back(line);
      for (size_t k = line.find('$'); k != std::string_view::npos; k = line.find('$', k + 1)) {
        size_t end = k + 1;
        while (end < line.size() && isWord(line[end]))
          ++end;
        if (end == k + 1)
          continue;
        const std::vector<int> &regs = text.covered(line.substr(k + 1, end - k - 1));
        b.liveIns.insert(b.liveIns.end(), regs.begin(), regs.end());
      }
      for (size_t k = line.find("%bb."); k != std::string_view::npos; k = line.find("%bb.", k + 1)) {
        size_t end = k + 4;
        while (end < line.size() && isDigit(line[end]))
          ++end;
        if (end > k + 4)
          b.successors.push_back(std::stoi(std::string(line.substr(k + 4, end - k - 4))));
      }
    } else if (startsWith(line, "    ")) {
      out.blocks.back().instructions.push_back(text.read(line));
    }
  }
  return out;
}

std::string writeFunction(const MirFunction &f, const std::function<std::vector<std::string>(int)> &lines) {
  std::string out;
  auto line = [&](std::string_view s) { out.append(s).append("\n"); };
  for (const auto &[at, head] : f.layout) {
    for (std::string_view s : head)
      line(s);
    if (at < 0)
      continue;
    for (const std::string &s : lines(at))
      line(s);
    line("");
  }
  if (!out.empty())
    out.pop_back();
  return out;
}

std::vector<std::set<int>> readBehind(const std::vector<MirBlock> &blocks, const std::set<int> &which,
                                      const std::set<int> &atReturn) {
  size_t n = blocks.size();
  std::unordered_map<int, int> at;
  for (size_t b = 0; b < n; ++b)
    at[blocks[b].number] = b;
  std::vector<std::set<int>> entering(n), defs(n), out(n);
  for (size_t b = 0; b < n; ++b)
    for (size_t k = blocks[b].instructions.size(); k--;) {
      const MirInstruction &i = blocks[b].instructions[k];
      for (int d : i.defs) {
        entering[b].erase(d);
        defs[b].insert(d);
      }
      for (int u : i.uses)
        if (which.count(u))
          entering[b].insert(u);
    }
  for (bool changes = true; changes;) {
    changes = false;
    for (size_t b = n; b--;) {
      if (blocks[b].successors.empty())
        out[b] = atReturn;
      for (int s : blocks[b].successors)
        out[b].insert(entering[at.at(s)].begin(), entering[at.at(s)].end());
      for (int r : out[b])
        if (!defs[b].count(r))
          changes |= entering[b].insert(r).second;
    }
  }
  return out;
}

// The name of the last function `s` begins.
static std::string lastName(std::string_view s) {
  static const std::string_view kName = "name:";
  for (size_t at = s.rfind(kName); at != std::string_view::npos; at = at ? s.rfind(kName, at - 1) : std::string_view::npos) {
    if (at && s[at - 1] != '\n')
      continue;
    std::string_view line = partition(s.substr(at + kName.size()), "\n").first, name = strip(line);
    if (startsWith(line, " ") && !name.empty())
      return std::string(name.substr(0, name.find_first_of(" \t")));
  }
  throw std::invalid_argument("a function's body with no name before it");
}

std::string withBodies(const std::string &mir,
                       const std::function<std::string(std::string_view, const std::string &)> &of) {
  static const std::string_view kBody = "body:", kEnd = "\n...";
  std::string out;
  out.reserve(mir.size() + mir.size() / 8);
  std::string_view rest = mir;
  size_t from = 0; // where the next body may start in `rest`
  for (;;) {
    size_t at = rest.find(kBody, from);
    if (at == std::string_view::npos)
      break;
    size_t end = rest.find_first_not_of(' ', at + kBody.size());
    if ((at && rest[at - 1] != '\n') || end == at + kBody.size() || rest.substr(end, 2) != "|\n") {
      from = at + 1;
      continue;
    }
    std::string name = lastName(rest.substr(0, at));
    out.append(rest.substr(0, at)).append("body:             |\n");
    rest.remove_prefix(end + 2);
    size_t stop = std::min(rest.find(kEnd), rest.size());
    out.append(of(rest.substr(0, stop), name));
    rest.remove_prefix(stop);
    from = 0;
  }
  return out.append(rest);
}

} // namespace pytorchsim
