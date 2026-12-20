"""What the T layer's passes (pipeline.py) share beyond the module: the TogBuilder togsim-build-compute-nodes
builds, the buffer ids in the order the passes ask them, the gathers' records and the originals the dead code elimination erases."""


class BufferIds:

    def __init__(self):
        self._ids = {}

    def of(self, name):
        """The id of buffer_of's key `name` (a global's symbol, an allocated value, CORE), given in
        the order asked; -1 for None."""
        if name is None:
            return -1
        return self._ids.setdefault(name, len(self._ids))

    def names(self):
        """Every name given an id, in id order."""
        return list(self._ids)


class TogState:
    """One run of the T layer: `subtarget` it encodes the units for, `on_chip` the arguments it moves no
    transfer of, `stamped` the file the IR is written to once its tiles have ids (None: not written)."""

    def __init__(self, subtarget=None, on_chip=(), stamped=None):
        self.subtarget, self.on_chip, self.stamped = subtarget, on_chip, stamped
        self.builder = self.block = None
        self.bufs = BufferIds()
        self.gathers = {}
        self.unsignalled = set()
        self.originals = []
