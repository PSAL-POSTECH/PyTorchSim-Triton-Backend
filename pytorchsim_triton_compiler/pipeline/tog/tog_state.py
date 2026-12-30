"""What the T layer's passes (pipeline.py) share beyond the module: the TogBuilder togsim-build-compute-nodes
builds, the buffer ids in the order the passes ask them (what togsim-verify-reads judges the reads by), the gathers'
records and the originals the dead code elimination erases."""
from ...support.ir_utils import producer


def _said(value):
    """What `value` is, for a refusal: its op's name and its type. str() of an op numbers its whole function."""
    op = producer(value)
    return f"{op.name} of {value.type}" if op else str(value)


class BufferIds:

    def __init__(self):
        self._ids, self._labels = {}, []

    def of(self, name):
        """The id of buffer_of's key `name` (a global's symbol, an allocated value), given in the order
        asked, its label taken then (the op allocating it may be erased later); -1 for None."""
        if name is None:
            return -1
        if name not in self._ids:
            self._ids[name] = len(self._ids)
            self._labels.append(name if isinstance(name, str) else _said(name))
        return self._ids[name]

    def labels(self):
        """Each name as text for a message, in id order: a global's symbol, or the op allocating the value."""
        return list(self._labels)


class TogState:
    """One run of the T layer: `subtarget` it encodes the units for, `stamped` the file the IR is written to once its
    tiles have ids (None: not written), `when_stamped` what is called then."""

    def __init__(self, subtarget=None, stamped=None, when_stamped=None):
        self.subtarget, self.stamped, self.when_stamped = subtarget, stamped, when_stamped
        self.builder = self.block = None
        self.bufs = BufferIds()
        self.gathers = {}
        self.unsignalled = set()
        self.originals = []
