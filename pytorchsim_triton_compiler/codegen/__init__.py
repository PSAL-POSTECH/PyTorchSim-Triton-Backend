"""Step codegen: 4-codegen.mlir -> codegen/<kernel>.elf (or the host's executable) and kernel.json. What depends on the
ISA, the memory model and the runtime is one directory each, as targets/ does for the accelerator (codegen/<name>/,
its Codegen subclass in compiler.py); a run's codegen is its target's (Target.CODEGEN). This package names none."""
import importlib
import inspect
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODEGENS = {}


def names():
    """Every codegen: each directory here that is a package."""
    return tuple(sorted(n for n in os.listdir(_HERE) if os.path.isfile(os.path.join(_HERE, n, "__init__.py"))))


def _concrete(module, base):
    """The one concrete subclass of `base` `module` defines."""
    from ..targets.compiler import PassGateError
    found = [c for c in vars(module).values()
             if inspect.isclass(c) and issubclass(c, base) and not inspect.isabstract(c)]
    if len(found) != 1:
        raise PassGateError(f"{module.__name__} defines {len(found)} concrete {base.__name__} subclasses, "
                            f"not one: {found}")
    return found[0]


def codegen(subtarget=None):
    """The codegen of `subtarget`'s target (the machine's, unsaid): its compiler.py's Codegen subclass, made once."""
    from ..targets import target
    name = target(subtarget).CODEGEN
    if name not in names():
        from ..targets.compiler import PassGateError
        raise PassGateError(f"target {name!r}'s codegen is none the compiler builds: codegens {', '.join(names())}")
    if name not in _CODEGENS:
        from .base import Codegen
        _CODEGENS[name] = _concrete(importlib.import_module(f"{__name__}.{name}.compiler"), Codegen)()
    return _CODEGENS[name]


def recipe():
    """The build's recipe; without a machine, the line says so, as the recipe is the codegen of the machine's target."""
    from ..contract.target import TargetError
    try:
        return list(codegen().RECIPE)
    except TargetError:
        return ["<the codegen's build>   (no machine named)"]


def run(ctx):
    return codegen().build(ctx)
