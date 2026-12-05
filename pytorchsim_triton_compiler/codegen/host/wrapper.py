"""The C driver of a host run: the shared driver (codegen/wrapper.py) over tensors.c, which holds each tensor in
memory of its own; no program marker, no poison, no repeated call."""
import os

from .. import wrapper as shared
from ..wrapper import RUNTIME_SOURCE, find_override, runtime_flags  # noqa: F401

CTYPES = dict(shared.C_TYPE, float16="uint16_t", bfloat16="uint16_t")
"""A half is its bits: the C of a host that has no _Float16 only holds the tensor."""

PLACEMENT_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tensors.c")
"""The C every generated wrapper places its tensor buffers with, pytorchsim_place_tensors."""


def generate(spec, runtime_attributes=None):
    """The C source of the host driver."""
    flavor = shared.Flavor("pytorchsim_triton_compiler/codegen/host/wrapper.py",
                           lambda single, poison: [], lambda single, poison: [], CTYPES)
    return shared.generate(spec, flavor, False, False, runtime_attributes)
