"""togsim-lower-program-ids: the program ids and numbers of programs as the TOG's work-item hands them."""
from ..passes.utils import liveness


def run(module, state):
    liveness.lower_program_ids(module)
