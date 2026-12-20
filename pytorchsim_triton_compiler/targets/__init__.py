"""Every target the compiler lowers for, one directory each, laid out as Triton's third_party/<backend>/:
targets/<target>/ its Python (SUBTARGETS in __init__.py, its Stage subclass in compiler.py),
include/ and lib/ its dialect, CMakeLists.txt its build. This package names no target; it finds them."""
import importlib
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_TARGETS = {}


def names():
    """Every target: each directory here that is a package and states its build (CMakeLists.txt)."""
    return tuple(sorted(n for n in os.listdir(_HERE)
                        if os.path.isfile(os.path.join(_HERE, n, "__init__.py"))
                        and os.path.isfile(os.path.join(_HERE, n, "CMakeLists.txt"))))


def subtargets():
    """{accelerator: target}: the accelerators each target's __init__.py states in SUBTARGETS."""
    return {accel: name for name in names()
            for accel in importlib.import_module(f"{__name__}.{name}").SUBTARGETS}


def target_name(subtarget):
    """The target that lowers for `subtarget` (Subtarget.target: the machine file's `target`, else the one
    whose SUBTARGETS holds its accelerator), refused when there is none."""
    from ..contract.target import is_accel
    from ..contract.target import PassGateError
    accel = next((e for e in subtarget.isa if is_accel(e)), None)
    if accel is None:
        raise PassGateError(f"{subtarget.name}'s isa ({', '.join(subtarget.isa)}) names no accelerator "
                            f"(pytorchsim_<name>), so no target lowers for it")
    if subtarget.target is None:
        raise PassGateError(f"{subtarget.name}'s accelerator {accel} states no target and no target lists it "
                            f"in SUBTARGETS: they list {', '.join(subtargets())}")
    if subtarget.target not in names():
        raise PassGateError(f"{subtarget.name}'s target {subtarget.target!r} is none the compiler lowers: "
                            f"targets {', '.join(names())}")
    return subtarget.target


def target(subtarget=None):
    """`subtarget`'s target (the machine's, unsaid): its compiler.py's Stage subclass, made once."""
    if subtarget is None:
        from ..contract import machine
        subtarget = machine.subtarget()
    return target_of(target_name(subtarget))


def target_of(name):
    """The target called `name`, made once."""
    if name not in _TARGETS:
        from ..driver.stage import concrete_stage
        _TARGETS[name] = concrete_stage(importlib.import_module(f"{__name__}.{name}.compiler"))()
    return _TARGETS[name]


def accelerator_target_name(subtarget=None):
    """The name of the target of the machine's accelerator (whose SUBTARGETS holds it), which the target-independent
    layers read the dialect of -- the lane reduces they assume -- whichever target a run lowers with."""
    if subtarget is None:
        from ..contract import machine
        subtarget = machine.subtarget()
    from ..contract.target import is_accel
    return subtargets().get(next((e for e in subtarget.isa if is_accel(e)), None)) or target_name(subtarget)


def accelerator_target(subtarget=None):
    """The target of the machine's accelerator (accelerator_target_name)."""
    return target_of(accelerator_target_name(subtarget))


def accelerator_dialect(subtarget=None):
    """The dialect the machine's accelerator target registers: its pytorchsim_<target> module's DIALECT."""
    name = accelerator_target_name(subtarget)
    return importlib.import_module(f"{__name__}.{name}.pytorchsim_{name}").DIALECT
