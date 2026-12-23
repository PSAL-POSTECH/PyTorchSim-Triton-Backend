"""What the T layer's passes (pipeline.py) share beyond the module: the TogBuilder togsim-build-compute-nodes
builds, the buffer ids in the order the passes ask them (what togsim-verify-reads judges the reads by), the gathers'
records and the originals the dead code elimination erases."""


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
            self._labels.append(name if isinstance(name, str) else str(name.owner).splitlines()[0][:120])
        return self._ids[name]

    def labels(self):
        """Each name as text for a message, in id order: a global's symbol, or the op allocating the value."""
        return list(self._labels)


class TogState:
    """One run of the T layer: `subtarget` it encodes the units for, `on_chip` the arguments it moves no
    transfer of, `stamped` the file the IR is written to once its tiles have ids (None: not written), `when_stamped`
    what is called then."""

    def __init__(self, subtarget=None, on_chip=(), stamped=None, when_stamped=None):
        self.subtarget, self.on_chip, self.stamped, self.when_stamped = subtarget, on_chip, stamped, when_stamped
        self.builder = self.block = None
        self.bufs = BufferIds()
        self.gathers = {}
        self.unsignalled = set()
        self.on_chip_buffers = []
        self.originals = []
