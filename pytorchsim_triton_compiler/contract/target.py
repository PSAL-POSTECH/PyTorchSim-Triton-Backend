"""The machine this backend compiles for: one TOGSim machine file, $TOGSIM_DIR/configs/<name>.yml,
read for the keys the compiler needs (TOGSim's own names, and isa, cp, address_map)."""
import copy
import json
import os

import yaml

# The address_map keys, every one required.
ADDRESS_MAP = ("spad_vaddr", "dram_base", "dram_size")


# Each `isa` extension as (llc -mattr, gcc -march, the machine file's isa names) spell it; None: that tool takes none.
# spad-vector-memory is the LLVM fork's: llc refuses a vector memory access outside the scratchpad's
# address space, so one through a plain pointer fails to compile instead of reading another lane's bank.
EXTENSIONS = {
    "m": ("+m", "m", "m"),
    "a": ("+a", "a", "a"),
    "f": ("+f", "f", "f"),
    "d": ("+d", "d", "d"),
    "c": ("+c", "c", "c"),
    "v": ("+v", "v", "v"),
    "zvfh": ("+zvfh", "zfh", "zfh,zvfh"),
    "zvfbfmin": ("+zvfbfmin", None, "zvfbfmin"),
    # QEMU's fp8 at SEW=8 (format from vtype.altfmt); llc only assembles it, through Zvfofp8min's
    # vfncvt.f.f.q and e8alt, so the C wrapper's gcc takes none.
    "zvfofp8min": ("+experimental-zvfofp8min", None, "zvfofp8min"),
    "spad-vector-memory": ("+spad-vector-memory", None, None),
}

# pytorchsim_<name>: the accelerator, Coprocessor's model <name>; every one is LLVM's xsfvcp, and QEMU's
# custom instructions need no isa name.
ACCEL_PREFIX = "pytorchsim_"
ACCEL_SPELLING = ("+xsfvcp", None, None)

XLEN = 64

_CANONICAL = "imafdgqlcbkjtpvh"

# The machine file's mapping of the keys the compiler reads and TOGSim does not.
COMPILER_KEY = "compiler"

# compiler.unit_scheduler: unsaid (None), the target's own schedules of its units; "generic", every unit lowered
# mechanically (each pop right behind its push) and placed by one scheduler from the units' declarations
# (targets/tpu/generic_sched: a cycle-driven list placement), a yardstick for the target's own schedules;
# "generic-goal", the same scheduler with its earlier goal-driven placement (generic_sched.GOAL_SCHEDULER), for
# comparison.
# "generic-critical", the same scheduler with the two-stage ordering after the reference compiler's
# (generic_sched.CRITICAL_SCHEDULER, generic_sched/critical.py); compiler.critical_scheduler: a mapping of that
# ordering's named settings (critical.SETTINGS; unsaid: the reference's values).
UNIT_SCHEDULERS = (None, "generic", "generic-goal", "generic-critical")

# The gem5 block's keys of the core's issue, which the generic unit scheduler's in-order issue clock reads too
# (Subtarget.issue_width, Subtarget.lsq_request_entries; the block is the only source): instructions issued a cycle
# (gem5's executeIssueLimit) and the LSQ's request queue (executeLSQRequestsQueueSize; a third vector load or store
# of a cycle waits at 2). Unsaid: gem5's CPU class's own, and the scheduler's clock counts each op a fixed cost.
GEM5_ISSUE_WIDTH_KEY = "vpu_issue_width"
GEM5_LSQ_REQUESTS_KEY = "vpu_lsq_request_entries"
# The isa extension of the 8-bit float converts (fp8_to_zvfp8 emits its instructions).
FP8_EXTENSION = "zvfofp8min"

# The cp key of the registers a matrix-unit operand spans (lower_matmul builds its stream for it).
MXU_REGISTERS_KEY = "tpu_mxu_registers"


def zvl_bits(ext):
    """N of an extension spelled zvl<N>b, else None."""
    if ext.startswith("zvl") and ext.endswith("b") and ext[3:-1].isdigit():
        return int(ext[3:-1])
    return None


def is_accel(ext):
    """Whether `ext` names an accelerator, pytorchsim_<name>."""
    return ext.startswith(ACCEL_PREFIX) and len(ext) > len(ACCEL_PREFIX)


def spelling(ext):
    """(llc, gcc, machine file isa) spellings of one isa extension, or None when it is no known one."""
    if ext in EXTENSIONS:
        return EXTENSIONS[ext]
    if zvl_bits(ext) is not None:
        return (f"+{ext}", None, None)
    if is_accel(ext):
        return ACCEL_SPELLING
    return None


class TargetError(RuntimeError):
    pass


def _real(value, field, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TargetError(f"{where}: `{field}` is not a real number: {value!r}")
    return float(value)


def _number(value, field, where):
    if isinstance(value, bool):
        raise TargetError(f"{where}: `{field}` is a boolean, not a number")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value, 0)
        except ValueError:
            pass
    raise TargetError(f"{where}: `{field}` is not a number: {value!r}")


class Subtarget:
    """One machine, fully stated."""

    def __init__(self, fields, name, origin):
        self.__dict__.update(fields)
        self.name = name
        self.origin = origin
        self.file = None

    @property
    def vlen_bits(self):
        """The vector length, as the isa's zvl<N>b states it."""
        return next(zvl_bits(e) for e in self.isa if zvl_bits(e) is not None)

    @property
    def spad_budget(self):
        """The bytes of a lane's scratchpad one kernel may claim: the scratchpad over the copies of
        each buffer the compiler keeps (vpu_spad_buffers, 2 when unsaid: one loading while the
        other is read). The compiler refuses a kernel over it; the front end sizes blocks to it."""
        return self.spad_size // self.spad_buffers

    @property
    def resident_lane_bytes(self):
        """The bytes of a lane's scratchpad a graph may hold an operand resident in across its kernels:
        the scratchpad but the share it keeps for its kernels' own buffers (compiler.spad_scoped_kb_per_lane,
        0 when unsaid; v6e XLA keeps 32 of its 128 MiB, its default scoped VMEM limit)."""
        return self.spad_size - self.spad_scoped

    @property
    def matmul_width(self):
        """The columns one push of the matrix unit covers, MXU_REGISTERS_KEY registers of vector_lanes: a dot
        tile narrower than that costs it as much. Refused when the coprocessor block does not state the key."""
        if MXU_REGISTERS_KEY not in self.cp:
            raise TargetError(f"{self.name}: the coprocessor block does not state {MXU_REGISTERS_KEY}")
        return int(self.cp[MXU_REGISTERS_KEY]) * self.vector_lanes

    @property
    def issue_width(self):
        """gem5.vpu_issue_width: instructions the core issues a cycle, or None unsaid."""
        return self.gem5.get(GEM5_ISSUE_WIDTH_KEY) if isinstance(self.gem5, dict) else None

    @property
    def lsq_request_entries(self):
        """gem5.vpu_lsq_request_entries: the LSQ's request queue (load/store requests of one cycle it holds), or
        None unsaid."""
        return self.gem5.get(GEM5_LSQ_REQUESTS_KEY) if isinstance(self.gem5, dict) else None

    @property
    def accel(self):
        """The accelerator extension, pytorchsim_<name>."""
        return next(e for e in self.isa if is_accel(e))

    @property
    def target(self):
        """The target (targets/<target>/): the machine file's `target`, else the one whose SUBTARGETS holds
        its accelerator (targets.subtargets()); none for an isa without an accelerator."""
        if self.target_said is not None:
            return self.target_said
        from .. import targets
        return targets.subtargets().get(next((e for e in self.isa if is_accel(e)), None))

    def check(self):
        """Problems with this description, as a list."""
        from .. import targets
        bad = []
        n = self.vector_lanes
        if n <= 0 or n & (n - 1):
            bad.append(f"vpu_num_lanes={n} is not a positive power of two. What enforces "
                       f"that is bank_layout.lane_split, which refuses a tile dim "
                       f"neither <= lanes nor a multiple of them -- and Triton tile dims "
                       f"are powers of two, so a non-power-of-two lane count refuses "
                       f"nearly every kernel")
        if self.spad_size <= 0:
            bad.append(f"vpu_spad_size_kb_per_lane={self.spad_size // 1024} is not positive")
        if self.spad_buffers <= 0:
            bad.append(f"vpu_spad_buffers={self.spad_buffers} is not positive")
        if not 0 <= self.spad_scoped < self.spad_size:
            bad.append(f"compiler.spad_scoped_kb_per_lane={self.spad_scoped // 1024} is not at least 0 and "
                       f"under the lane's scratchpad")
        if self.resident_operands < 0:
            bad.append(f"compiler.resident_operands={self.resident_operands} is negative")
        msa = (self.msa_min_overlap_to_copy_ratio, self.msa_preferred_overlap_to_copy_ratio,
               self.msa_max_overlap_to_mem_size_copy_ratio)
        if any(v is not None for v in msa) and (None in msa or not 0 < msa[0] <= msa[1] <= msa[2]):
            bad.append(f"compiler.msa_min/preferred_overlap_to_copy_ratio and msa_max_overlap_to_mem_size_copy_ratio="
                       f"{msa} are not all stated with 0 < min <= preferred <= max")
        if self.unit_scheduler not in UNIT_SCHEDULERS:
            bad.append(f"compiler.unit_scheduler={self.unit_scheduler!r} is none of "
                       f"{', '.join(repr(k) for k in UNIT_SCHEDULERS if k)} (unsaid: the target's own passes)")
        stated = getattr(self, "critical_scheduler", None)
        if stated is not None:
            if not isinstance(stated, dict):
                bad.append(f"compiler.critical_scheduler={stated!r} is not a mapping of settings")
            else:
                from ..targets.tpu.generic_sched import critical
                try:
                    critical.settings(stated)
                except ValueError as e:
                    bad.append(f"compiler.critical_scheduler: {e}")
        if self.max_lmul not in (1, 2, 4, 8):
            bad.append(f"vpu_max_lmul={self.max_lmul} is none of RVV's register groupings 1, 2, 4, 8")
        if self.vector_registers <= 0:
            bad.append(f"vpu_vector_registers={self.vector_registers} is not positive")
        if not isinstance(self.cp, dict) or not all(
                isinstance(k, str) and (_scalar(v) or isinstance(v, dict) and all(
                    isinstance(name, str) and _scalar(member) for name, member in v.items()))
                for k, v in self.cp.items()):
            bad.append(f"coprocessor={self.cp!r} is not a mapping of the model's keys to numbers or "
                       f"strings, or to a mapping of them one level deep")
        if not isinstance(self.gem5, dict) or not all(
                isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool)
                for k, v in self.gem5.items()):
            bad.append(f"gem5={self.gem5!r} is not a mapping of the gem5 machine's keys to numbers")
        else:
            for key in (GEM5_ISSUE_WIDTH_KEY, GEM5_LSQ_REQUESTS_KEY):
                v = self.gem5.get(key)
                if v is not None and (not isinstance(v, int) or v <= 0):
                    bad.append(f"gem5.{key}={v!r} is not a positive count")
        if not isinstance(self.isa, list) or not all(isinstance(e, str) for e in self.isa):
            return bad + [f"isa={self.isa!r} is not a list of extension names"]
        isa_bad = _isa_problems(self.isa)
        if isa_bad:
            return bad + isa_bad
        if self.target_said is not None and not isinstance(self.target_said, str):
            bad.append(f"target={self.target_said!r} is not a target's name")
        elif self.target not in targets.names():
            bad.append(f"the accelerator {self.accel} is of no target the compiler lowers: target is "
                       f"{self.target_said!r}, and {', '.join(targets.subtargets())} have theirs in "
                       f"SUBTARGETS; targets: {', '.join(targets.names())}")
        return bad

    def _spelled(self, tool):
        """The extension names `tool` (0 llc, 1 gcc, 2 the machine file's isa) takes for `isa`, in its order, once."""
        got = []
        for e in self.isa:
            name = spelling(e)[tool]
            if name is not None and name not in got:
                got.append(name)
        return got

    def _march(self, tool):
        """`rv64`, the single letters in canonical order (mafd as g), then `_`-joined long names."""
        names = self._spelled(tool)
        letters = sorted((n for n in names if len(n) == 1), key=_CANONICAL.index)
        if {"m", "a", "f", "d"} <= set(letters):
            letters = ["g"] + [n for n in letters if n not in "mafd"]
        return "_".join([f"rv{XLEN}" + "".join(letters)] + [n for n in names if len(n) > 1])

    def llc_march(self):
        """llc's -march."""
        return f"riscv{XLEN}"

    def llc_mattr(self):
        """llc's -mattr: every extension, in the isa's order."""
        return ",".join(self._spelled(0))

    def gcc_march(self):
        """gcc's -march for the scalar C wrapper the kernel links with."""
        return self._march(1)

    def gcc_mabi(self):
        """gcc's -mabi: doubles in registers when the machine has d, floats with f alone."""
        return f"lp{XLEN}" + ("d" if "d" in self.isa else "f" if "f" in self.isa else "")

    def isa_string(self):
        """The machine file's `isa`: Spike's spelling of the extensions without the vector length and the
        accelerator, the single letters in canonical order (mafd as g), then the `_`-joined long names."""
        names = [n for names in self._spelled(2) for n in names.split(",")]
        names = list(dict.fromkeys(names))
        letters = sorted((n for n in names if len(n) == 1), key=_CANONICAL.index)
        if {"m", "a", "f", "d"} <= set(letters):
            letters = ["g"] + [n for n in letters if n not in "mafd"]
        return "_".join([f"rv{XLEN}" + "".join(letters)] + [n for n in names if len(n) > 1])

    def banked_bytes(self):
        """The whole scratchpad window, not one lane's share -- sim.h:74."""
        return self.spad_size * self.vector_lanes

    def as_dict(self):
        """The keys of the machine file the compiler reads (KEYS), as parse() took them: a key
        unsaid is its default, one whose default is None is left out."""
        said = {}
        for key in KEYS:
            value = getattr(self, key.field)
            if value is None:
                continue
            value = value // key.scale if key.scale != 1 else value
            *outer, last = key.path
            scope = said
            for part in outer:
                scope = scope.setdefault(part, {})
            scope[last] = copy.deepcopy(value)
        return said

    def _model_description(self):
        """This same machine as a machine description states it to QEMU and gem5, {key: text, or {member: text}
        for a key of the coprocessor block whose value is a mapping}: the isa and the core's keys, the core clock
        and the gem5 block's keys (gem5's machine reads them), then the coprocessor block as it is."""
        said = {"isa": self.isa_string(),
                "vpu_num_lanes": str(self.vector_lanes),
                "vpu_spad_size_kb_per_lane": str(self.spad_size // 1024),
                "vpu_spad_base_vaddr": f"0x{self.spad_vaddr:x}",
                "vpu_vector_length_bits": str(self.vlen_bits)}
        if self.core_freq_mhz is not None:
            said["core_freq_mhz"] = str(self.core_freq_mhz)
        for key, value in list(self.gem5.items()) + list(self.cp.items()):
            if key in said:
                raise TargetError(f"{self.name}: {key} is stated twice in the model's machine description")
            said[key] = {name: _text(member) for name, member in value.items()} if isinstance(value, dict) \
                else _text(value)
        return said

    def model_settings(self):
        """This same machine as the accelerator model reads it: the flat {key: text} QEMU and gem5 hand the model
        of a machine description (each scalar's text, and a mapping's as one entry `key.member` a member:
        Coprocessor examples/machine_description.py). cp_model.units creates the model with it."""
        said = {}
        for key, value in self._model_description().items():
            for name, text in ({f"{key}.{m}": t for m, t in value.items()} if isinstance(value, dict)
                               else {key: value}).items():
                if name in said:
                    raise TargetError(f"{self.name}: {name} is stated twice in the model's machine description")
                said[name] = text
        return said

    def write_model_yaml(self, path):
        """The machine description as a YAML file, for QEMU's and gem5's --machine-config, which hand the model
        model_settings() of it: each text plain where YAML reads it back as itself, else quoted; a mapping as a
        block of its members."""
        def written(text):
            return text if _plain(text) else json.dumps(text)
        with open(path, "w") as f:
            for key, value in self._model_description().items():
                if isinstance(value, dict):
                    f.write(f"{key}:\n" + "".join(f"  {name}: {written(text)}\n" for name, text in value.items()))
                else:
                    f.write(f"{key}: {written(value)}\n")
        return path


def _scalar(value):
    """Whether `value` is one the model is handed as text: a number or a string."""
    return isinstance(value, (int, float, str)) and not isinstance(value, bool)


def _text(value):
    """The text the model is handed of a machine file's scalar: a string as it is, a number as it is written."""
    return value if isinstance(value, str) else json.dumps(value)


def _plain(text):
    """Whether `text` written unquoted as a YAML value is read back as the scalar `text`."""
    try:
        node = yaml.compose(f"k: {text}")
    except yaml.YAMLError:
        return False
    value = node.value[0][1]
    return isinstance(value, yaml.ScalarNode) and value.value == text and value.tag != "tag:yaml.org,2002:null"


def _isa_problems(isa):
    """What is wrong with an isa list: an unknown name, or not exactly one zvl<N>b and one pytorchsim_*."""
    bad = []
    unknown = [e for e in isa if spelling(e) is None]
    if unknown:
        bad.append(f"isa names {', '.join(unknown)}, which no tool spelling is known for; "
                   f"known: {', '.join(EXTENSIONS)}, zvl<N>b, {ACCEL_PREFIX}<model>"
                   + ("; xsfvcp is not stated, every pytorchsim_* is it" if "xsfvcp" in unknown else ""))
    zvl = [e for e in isa if zvl_bits(e) is not None]
    if len(zvl) != 1:
        bad.append(f"isa states the vector length {len(zvl)} times ({', '.join(zvl) or 'no zvl<N>b'}); "
                   f"it is stated once")
    elif zvl_bits(zvl[0]) < 32 or zvl_bits(zvl[0]) & (zvl_bits(zvl[0]) - 1):
        bad.append(f"{zvl[0]}: the vector length is not a power of two of at least 32 bits")
    accel = [e for e in isa if is_accel(e)]
    if len(accel) != 1:
        bad.append(f"isa names {len(accel)} accelerators ({', '.join(accel) or f'no {ACCEL_PREFIX}*'}); "
                   f"the VCIX opcodes are one model's, so a machine has exactly one")
    return bad


class Key:
    """One key of the machine file the compiler reads: its path in the file, the Subtarget field it
    fills, its default (REQUIRED: none), and whether it is a number, kept times `scale`."""

    def __init__(self, path, field, default=None, number=True, scale=1):
        self.path, self.field, self.default, self.number, self.scale = path, field, default, number, scale

    @property
    def spelled(self):
        return ".".join(self.path)


REQUIRED = object()

# Every key parse() reads and as_dict() records, so a kernel object's subtarget names all that decides
# its build. Unsaid, max_lmul and vector_registers are RVV's widest register group and register file,
# and a graph holds one argument resident (resident_operands, a copy node each).
KEYS = (
    Key(("vpu_num_lanes",), "vector_lanes", REQUIRED),
    Key(("vpu_spad_size_kb_per_lane",), "spad_size", REQUIRED, scale=1024),
    Key(("vpu_spad_buffers",), "spad_buffers", 2),
    Key((COMPILER_KEY, "spad_scoped_kb_per_lane"), "spad_scoped", 0, scale=1024),
    Key((COMPILER_KEY, "resident_operands"), "resident_operands", 1),
    Key((COMPILER_KEY, "unit_scheduler"), "unit_scheduler", None, number=False),
    Key((COMPILER_KEY, "critical_scheduler"), "critical_scheduler", None, number=False),
    # The memory-space-assignment prefetch window, as XLA's options of the same names (memory_space_assignment
    # options.h): a copy overlaps at least min, preferably pref, at most max times its own time (max: of the
    # time a copy of the whole resident budget takes). Unsaid: no copy is planned.
    Key((COMPILER_KEY, "msa_min_overlap_to_copy_ratio"), "msa_min_overlap_to_copy_ratio", None, number="real"),
    Key((COMPILER_KEY, "msa_preferred_overlap_to_copy_ratio"), "msa_preferred_overlap_to_copy_ratio", None, number="real"),
    Key((COMPILER_KEY, "msa_max_overlap_to_mem_size_copy_ratio"), "msa_max_overlap_to_mem_size_copy_ratio", None, number="real"),
    Key(("vpu_max_lmul",), "max_lmul", 8),
    Key(("vpu_vector_registers",), "vector_registers", 32),
    Key(("isa",), "isa", REQUIRED, number=False),
    Key(("coprocessor",), "cp", {}, number=False),
    Key(("gem5",), "gem5", {}, number=False),
    Key(("core_freq_mhz",), "core_freq_mhz", None),
    Key(("systolic_array_unit",), "togsim_unit", None, number=False),
    Key(("target",), "target_said", None, number=False),
    Key(("dma_load_latency_cycles",), "dma_load_latency_cycles", None),
    Key(("dma_load_ready_cycles",), "dma_load_ready_cycles", None),
    Key(("dma_store_latency_cycles",), "dma_store_latency_cycles", None),
) + tuple(Key(("address_map", k), k, REQUIRED) for k in ADDRESS_MAP)


def _stated(raw, path):
    """The value at `path` in `raw`, or REQUIRED when a mapping on the way does not state it."""
    for part in path:
        if not isinstance(raw, dict) or part not in raw:
            return REQUIRED
        raw = raw[part]
    return raw


def parse(raw, origin):
    """A Subtarget out of an already-decoded machine file, every key of KEYS read, or raise TargetError."""
    if not isinstance(raw, dict):
        raise TargetError(f"{origin}: a machine file must be a mapping")
    for scope in (COMPILER_KEY, "address_map"):
        if scope in raw and not isinstance(raw[scope], dict):
            raise TargetError(f"{origin}: {scope}={raw[scope]!r} is not a mapping of its keys")
    missing = [k.spelled for k in KEYS if k.default is REQUIRED and _stated(raw, k.path) is REQUIRED]
    if missing:
        raise TargetError(
            f"{origin}: the machine file does not state {', '.join(missing)}. The compiler reads "
            f"the lanes and their scratchpad, the isa it compiles for and the address map; a "
            f"partly stated machine is refused, not completed")
    fields = {}
    for key in KEYS:
        value = _stated(raw, key.path)
        if value is REQUIRED:
            value = copy.copy(key.default)
        elif key.number == "real":
            value = _real(value, key.spelled, origin)
        elif key.number:
            value = _number(value, key.spelled, origin) * key.scale
        fields[key.field] = value
    name = os.path.splitext(os.path.basename(origin))[0]
    t = Subtarget(fields, name, origin)
    bad = t.check()
    if bad:
        raise TargetError(f"{origin}: " + "; ".join(bad))
    return t


def configs_dir():
    """Where a bare name is looked up: the TOGSim checkout's configs/."""
    from .. import toolchain
    return os.path.join(toolchain.TOGSIM_DIR, "configs")


def _decode(path):
    try:
        with open(path) as fh:
            return yaml.safe_load(fh)
    except OSError as e:
        raise TargetError(f"{path}: {e.strerror}")
    except yaml.YAMLError as e:
        raise TargetError(f"{path}: not valid YAML ({e})")


def machines():
    """The bare names under configs_dir() whose files load as a subtarget, the machines the compiler takes."""
    d = configs_dir()
    names = sorted(f[:-len(".yml")] for f in os.listdir(d) if f.endswith(".yml")) \
        if os.path.isdir(d) else []
    return [n for n in names if _loads(os.path.join(d, n + ".yml"))]


def _loads(path):
    try:
        load(path)
        return True
    except TargetError:
        return False


def models():
    """The Coprocessor model each of machines() names in its isa (pytorchsim_<model>), each once."""
    return sorted({load(n).accel[len(ACCEL_PREFIX):] for n in machines()})


def resolve(said):
    """The file a subtarget is named by: a path as given, a bare name as $TOGSIM_DIR/configs/<name>.yml."""
    if os.sep in said or said.endswith((".yml", ".yaml")):
        return said
    path = os.path.join(configs_dir(), said + ".yml")
    if not os.path.isfile(path):
        raise TargetError(f"no machine named {said!r} under {configs_dir()}; have: "
                          f"{', '.join(machines()) or 'none'}. A path to a machine file works too.")
    return path


def load(path):
    """The machine in the file at `path`, or in the TOGSim config a bare name names."""
    path = resolve(path)
    t = parse(_decode(path), path)
    t.file = os.path.abspath(path)
    return t


def as_compiled(said, origin):
    """The machine a kernel object was compiled for: the file its `said` names, loaded, refused
    when that file no longer states what `said` recorded of it at compile time."""
    if not isinstance(said, dict) or not said.get("file"):
        raise TargetError(f"{origin}: names no machine file")
    t = load(said["file"])
    now, then = t.as_dict(), {k: v for k, v in said.items() if k not in ("name", "file")}
    moved = sorted(k for k in set(now) | set(then) if now.get(k) != then.get(k))
    if moved:
        raise TargetError(f"{origin}: {t.file} now states {', '.join(moved)} otherwise than when "
                          f"the object was compiled for it; compile it again")
    return t
