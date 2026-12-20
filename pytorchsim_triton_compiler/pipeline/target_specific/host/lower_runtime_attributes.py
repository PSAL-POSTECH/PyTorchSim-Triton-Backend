"""host-lower-runtime-attributes: each runtime attribute record a call of the wrapper's write
(pipeline/common/runtime_attribute_lowering.py), a gather's index tile read from the flat global that holds every
lane's bank (scratchpad.root_global, which materialize-scratchpad-buffers made before it)."""
from ....support.passes import pass_name
from ...target_independent.mark_runtime_attributes import RECORDS
from ...common.runtime_attribute_lowering import lower
from . import scratchpad

NAME = pass_name(__name__)
MARKERS = RECORDS


def run(module, *, timing=False, subtarget=None, vectorlane=None, **_):
    """Lower every record of `module`; the timed binary (`timing`) has none, as if never marked."""
    lower(module, NAME, read_bank, timing=timing, subtarget=subtarget, vectorlane=vectorlane)


def read_bank(module, source, lane, offset, subtarget):
    return scratchpad.read_bank(module, source, lane, offset, subtarget.vector_lanes)
