"""What the launchers share: how many programs a grid holds, and the runtime attribute record files a run leaves
-- started empty before it, read and written as the files a TOG reads after it."""
import math
import os
import shutil

from ..contract import kernel_object as ko


class LaunchError(RuntimeError):
    """A launch failed: the device's own errors are this."""


def programs(manifest, grid=None):
    """How many programs the launch grid holds."""
    total = 1
    for g in ko.grid3(manifest["grid"] if grid is None else grid):
        total *= g
    return total


def start_records(runtime):
    """An empty runtime/runtime_attribute/, which the run fills: the driver creates each record file."""
    out = os.path.join(runtime, ko.RUNTIME_ATTRIBUTE_DIR)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)


def record_attributes(manifest, runtime, workers, log, error=LaunchError, tag="qemu"):
    """The run's record files as the files a TOG reads, under runtime/runtime_attribute/, or nothing
    for a kernel that declares no runtime attributes."""
    if not manifest.get("runtime_attributes"):
        return
    try:
        keys, nbytes = write_runtime_attributes(manifest, runtime, workers)
    except ko.ObjectError as e:
        raise error(str(e)) from None
    log(f"[{tag}] runtime attributes of {len(keys)} program(s), {nbytes} record bytes, in "
        f"{os.path.join(runtime, ko.RUNTIME_ATTRIBUTE_DIR)}")


def read_records(manifest, path):
    """The records of the record file at `path`, as (key, id, bytes) in file order; ObjectError when
    it is missing or its header is not this kernel's."""
    import struct
    got = manifest["runtime_attributes"]
    if not os.path.isfile(path):
        raise ko.ObjectError(f"{path}: no record file; its worker never ran")
    data = open(path, "rb").read()
    if len(data) < 16:
        raise ko.ObjectError(f"{path}: {len(data)} bytes, no record file header; its worker never opened it")
    magic, version, digest = data[:4], *struct.unpack_from("<IQ", data, 4)
    if magic != ko.RECORD_FILE_MAGIC:
        raise ko.ObjectError(f"{path}: magic {magic!r}, not {ko.RECORD_FILE_MAGIC!r}")
    if version != ko.TOGSIM_VERSION_NUMBER:
        raise ko.ObjectError(f"{path}: version 0x{version:x}, this compiler writes 0x{ko.TOGSIM_VERSION_NUMBER:x}")
    if digest != got["table_hash"]:
        raise ko.ObjectError(f"{path}: table hash 0x{digest:x}, the manifest's is 0x{got['table_hash']:x}: "
                             f"another compile's ELF wrote it")
    out, at = [], 16
    while at < len(data):
        if at + 16 > len(data):
            raise ko.ObjectError(f"{path}: a record header cut at byte {at}")
        key, i, n = struct.unpack_from("<QII", data, at)
        if at + 16 + n > len(data):
            raise ko.ObjectError(f"{path}: record {len(out)} (key {key}, id {i}) of {n} bytes cut at byte {at}")
        out.append((key, i, data[at + 16:at + 16 + n]))
        at += 16 + n + (-n & 7)
    return out


def _values(a, key, body):
    """(extents, values as int64) of one record of attribute `a` for `key`: its extents, then as many
    values of `elem_bits` as they hold -- for a G record, one trip's row."""
    import numpy as np
    rank, bits = a["rank"], a.get("elem_bits", 64)
    if len(body) < 8 * rank:
        raise ko.ObjectError(f"key {key} attribute {a['id']}: {len(body)} bytes cannot hold its {rank} extents")
    extents = [int(e) for e in np.frombuffer(body[:8 * rank], dtype=np.int64)]
    if any(e < 0 for e in extents) or any(e > c for e, c in zip(extents, a["capacity"])):
        raise ko.ObjectError(f"key {key} attribute {a['id']} extents {extents} exceed its static capacity "
                             f"{a['capacity']}")
    count = math.prod(extents[a["fill"]:] if a.get("fill") is not None else extents)
    if len(body) != 8 * rank + count * bits // 8:
        raise ko.ObjectError(f"key {key} attribute {a['id']}: {len(body)} bytes, its extents {extents} of "
                             f"{bits}-bit values need {8 * rank + count * bits // 8}")
    dtype = {8: np.int8, 16: np.int16, 32: np.int32, 64: np.int64}[bits]
    return extents, np.frombuffer(body[8 * rank:], dtype=dtype).astype(np.int64)


def write_runtime_attributes(manifest, runtime, workers):
    """The record files of `workers` under runtime/runtime_attribute/ replaced by what a TOG reads:
    PROGRAMS_FILE (the keys the program markers name) and one attr_<key>_<id>.bin per attribute a
    program recorded, a G attribute's records stacked on its trip dims; ObjectError on any mismatch.
    The keys and the record files' bytes."""
    import numpy as np
    got = manifest["runtime_attributes"]
    by_id = {a["id"]: a for a in got["attributes"]}
    out = os.path.join(runtime, ko.RUNTIME_ATTRIBUTE_DIR)
    keys, grouped, nbytes = set(), {}, 0
    for w in workers:
        path = os.path.join(runtime, ko.record_file(w))
        nbytes += os.path.getsize(path) if os.path.isfile(path) else 0
        program = None
        for key, i, body in read_records(manifest, path):
            if i == ko.RUNTIME_ATTRIBUTE_PROGRAM_ID:
                if body:
                    raise ko.ObjectError(f"{path}: the program marker of key {key} carries {len(body)} bytes")
                if key in keys:
                    raise ko.ObjectError(f"{path}: a second program marker of key {key}")
                keys.add(key)
                program = key
                continue
            if i not in by_id:
                raise ko.ObjectError(f"{path}: key {key} records attribute {i}, which the manifest does not declare")
            if key != program:
                raise ko.ObjectError(f"{path}: key {key} records attribute {i} with no program marker of its "
                                     f"key before it")
            grouped.setdefault((key, i), []).append(body)
    if not keys:
        raise ko.ObjectError("no program ran")
    for w in workers:
        os.remove(os.path.join(runtime, ko.record_file(w)))
    for (key, i), bodies in sorted(grouped.items()):
        a = by_id[i]
        parsed = [_values(a, key, b) for b in bodies]
        extents = parsed[0][0]
        if a.get("fill") is None:
            if len(parsed) != 1:
                raise ko.ObjectError(f"key {key} recorded attribute {i} {len(parsed)} times")
        else:
            if any(e != extents for e, _ in parsed):
                raise ko.ObjectError(f"key {key} attribute {i}: its records' extents differ, "
                                     f"{sorted({tuple(e) for e, _ in parsed})}")
            if len(parsed) != math.prod(extents[:a["fill"]]):
                raise ko.ObjectError(f"key {key} attribute {i} filled {len(parsed)} of "
                                     f"{math.prod(extents[:a['fill']])} trip rows")
        with open(os.path.join(out, f"attr_{key}_{i}.bin"), "wb") as fh:
            np.array([ko.ATTRIBUTE_FILE_MAGIC, ko.TOGSIM_VERSION_NUMBER, i, a["rank"]], dtype=np.uint32).tofile(fh)
            np.array([key], dtype=np.uint64).tofile(fh)
            np.array(extents, dtype=np.int64).tofile(fh)
            np.concatenate([v for _, v in parsed]).astype(np.int64).tofile(fh)
    with open(os.path.join(out, ko.PROGRAMS_FILE), "wb") as fh:
        np.array([ko.PROGRAMS_MAGIC, ko.TOGSIM_VERSION_NUMBER], dtype=np.uint32).tofile(fh)
        np.array([len(keys)] + sorted(keys), dtype=np.uint64).tofile(fh)
    return sorted(keys), nbytes


