"""What every pass shares: its MLIR name (pass_name), its dump name and what it FORBIDS. The passes are one module
each, in pipeline/<stage>/ (the ones two stages list in pipeline/common/); the order each stage runs them in is its
Stage's PASSES."""
def _under(full, owner):
    """The components of `full` after `owner` (a stage's package name), or None when `full` is not under it."""
    marker = f".{owner}."
    return full.split(marker, 1)[1].split(".") if marker in f".{full}" else None


def pass_name(mod):
    """A pass's MLIR name: a module of tog/ is `togsim-<name>`, one of codegen/ (or converting `<a>_to_<b>`,
    outside a target) `convert-<name>` (`tts_to_pytorchsim` is `convert-tts-to-pytorchsim`), any other
    `pytorchsim-<name>` (`vectorize` is `pytorchsim-vectorize`)."""
    full = getattr(mod, "__name__", mod)
    last = full.rsplit(".", 1)[-1]
    name = last.replace("_", "-")
    if _under(full, "tog") is not None:
        return "togsim-" + name
    if _under(full, "codegen") is not None or (_under(full, "target_specific") is None and "_to_" in last):
        return "convert-" + name
    return "pytorchsim-" + name


def dump_name(mod):
    """What follows NN- in a pass's dump file: the module's name with dashes, a leading `pytorchsim-` dropped,
    and `<target>-` before it for a pass under target_specific/<target>/, `<codegen>-` for one under
    codegen/<codegen>/."""
    full = getattr(mod, "__name__", mod)
    name = full.rsplit(".", 1)[-1].replace("_", "-")
    name = name[len("pytorchsim-"):] if name.startswith("pytorchsim-") else name
    for owner in ("target_specific", "codegen"):
        under = _under(full, owner)
        if under is not None and len(under) >= 2:
            return f"{under[0]}-{name}"
    return name


def forbids(mod):
    """(patterns, source file) declared by pass `mod`: a pass declaring nothing forbids nothing, which is the
    resting state."""
    return tuple(getattr(mod, "FORBIDS", ())), getattr(mod, "__file__", None)


def forbidden(mod, module):
    """[(op name, count, the first one, IN FULL)] pass `mod` promised would not survive; empty when it
    did its job."""
    patterns, _ = forbids(mod)
    return forbidden_ops(patterns, module) if patterns else []


def forbidden_ops(patterns, module):
    """[(op name, count, the first one, IN FULL)] of the ops under `module` that `patterns` (ops_named's) match."""
    from ..dialect.pytorchsim import ops_named
    found = {}
    for op in ops_named(module, *patterns):
        n = op.name
        if n not in found:
            head = " ".join(str(op).strip().splitlines()[0].split())
            found[n] = [0, f"{head[:180]} at {op.location}"]
        found[n][0] += 1
    return sorted(((n, c, where) for n, (c, where) in found.items()),
                  key=lambda f: -f[1])


def names(passes):
    """The MLIR names of `passes`."""
    return [pass_name(p) for p in passes]
