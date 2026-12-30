"""What TOGSim reads of a run, made from the raw runtime-attribute records the kernel wrote (runtime/runtime_attribute/
<worker>.rec, the same from QEMU or the host): collect_records groups them per program, expand_gather_positions turns a
gather's index record into per-element positions with the manifest that states them (the TPU compile's), and
write_togsim_files writes attr_<key>_<id>.bin and programs.bin."""
import dataclasses
import math
import os
import struct

import numpy as np

from ..contract import kernel_object as ko


@dataclasses.dataclass
class Records:
    """`attributes` {(key, id): (sizes, values as int64)}, `keys` the program keys, `nbytes` of the record files."""
    attributes: dict
    keys: set
    nbytes: int


def _read_records(manifest, path):
    """The records of the record file at `path`, as (key, id, bytes) in file order; ObjectError when
    it is missing or its header is not this kernel's."""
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
    """(sizes, values as int64) of one record of index attribute `a` for `key`: its sizes, then one trip's row of
    `elem_bits` entries."""
    rank, bits = a["rank"], a["elem_bits"]
    if len(body) < 8 * rank:
        raise ko.ObjectError(f"key {key} attribute {a['id']}: {len(body)} bytes cannot hold its {rank} extents")
    extents = [int(e) for e in np.frombuffer(body[:8 * rank], dtype=np.int64)]
    if any(e < 0 for e in extents) or any(e > c for e, c in zip(extents, a["capacity"])):
        raise ko.ObjectError(f"key {key} attribute {a['id']} extents {extents} exceed its static capacity "
                             f"{a['capacity']}")
    count = math.prod(extents[a["fill"]:])
    if len(body) != 8 * rank + count * bits // 8:
        raise ko.ObjectError(f"key {key} attribute {a['id']}: {len(body)} bytes, its extents {extents} of "
                             f"{bits}-bit values need {8 * rank + count * bits // 8}")
    dtype = {8: np.int8, 16: np.int16, 32: np.int32, 64: np.int64}[bits]
    return extents, np.frombuffer(body[8 * rank:], dtype=dtype).astype(np.int64)


def _place_values(a, key, bodies):
    """(sizes, values) of value attribute `a` for `key`, whose records are each the trips a value was read at, then the
    value: the array that holds each at its trips, as large as they reach, 0 where the run read none."""
    rank = a["rank"]
    if any(len(b) != 8 * (rank + 1) for b in bodies):
        raise ko.ObjectError(f"key {key} attribute {a['id']}: a record of {sorted({len(b) for b in bodies})} bytes, "
                             f"not {rank} trips and a value")
    rows = np.frombuffer(b"".join(bodies), dtype=np.int64).reshape(-1, rank + 1)
    trips = rows[:, :rank]
    if (trips < 0).any():
        raise ko.ObjectError(f"key {key} attribute {a['id']}: a trip below 0")
    extents = [int(e) + 1 for e in trips.max(axis=0)]
    at = np.zeros(len(rows), dtype=np.int64)
    for k, e in enumerate(extents):
        at = at * e + trips[:, k]
    if len(np.unique(at)) != len(at):
        raise ko.ObjectError(f"key {key} recorded attribute {a['id']} twice at one trip")
    values = np.zeros(math.prod(extents), dtype=np.int64)
    values[at] = rows[:, rank]
    return extents, values


def collect_records(manifest, runtime, workers):
    """The record files of `workers` under `runtime`, read and checked against manifest["runtime_attributes"]
    (magic, version, table hash, each record's sizes and size, the program markers), grouped per program key
    and attribute, a value put at its trips and an index attribute's trip rows stacked; ObjectError on any mismatch.
    The files stay where they are."""
    got = manifest["runtime_attributes"]
    by_id = {a["id"]: a for a in got["attributes"]}
    keys, grouped, nbytes = set(), {}, 0
    for w in workers:
        path = os.path.join(runtime, ko.record_file(w))
        nbytes += os.path.getsize(path) if os.path.isfile(path) else 0
        program = None
        for key, i, body in _read_records(manifest, path):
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
    files = {}
    for (key, i), bodies in sorted(grouped.items()):
        a = by_id[i]
        if a["fill"] is None:
            files[key, i] = _place_values(a, key, bodies)
            continue
        parsed = [_values(a, key, b) for b in bodies]
        extents = parsed[0][0]
        if any(e != extents for e, _ in parsed):
            raise ko.ObjectError(f"key {key} attribute {i}: its records' extents differ, "
                                 f"{sorted({tuple(e) for e, _ in parsed})}")
        if len(parsed) != math.prod(extents[:a["fill"]]):
            raise ko.ObjectError(f"key {key} attribute {i} filled {len(parsed)} of "
                                 f"{math.prod(extents[:a['fill']])} trip rows")
        files[key, i] = (extents, np.concatenate([v for _, v in parsed]).astype(np.int64))
    return Records(files, keys, nbytes)


def expand_gather_positions(records, manifest, scalar_values=None):
    """`records` with each attribute `manifest` states in ko.GATHER_POSITIONS replaced by the positions its
    index record makes (ko.gather_positions), an offset stride of a scalar argument by its value in
    `scalar_values` (else the manifest's default); the others pass through. ObjectError on any mismatch."""
    positions = {p["id"]: p for p in manifest.get(ko.GATHER_POSITIONS) or ()}
    files = {}
    for (key, i), (extents, values) in sorted(records.attributes.items()):
        if i in positions:
            p = positions[i]
            stride = _offset_stride(p["offset_stride"], records.attributes, key, manifest, scalar_values)
            extents, values = ko.gather_positions(p, extents, values, stride)
        files[key, i] = (extents, values)
    return dataclasses.replace(records, attributes=files)


def _offset_stride(stride, files, key, manifest, scalar_values=None):
    """A gather's offset stride for `key` (ko.GATHER_POSITIONS): the int, or through its casts the value of the
    scalar argument it names for this launch, or the value its rank-0 attribute recorded for `key`."""
    if isinstance(stride, int):
        return stride
    if "scalar" in stride:
        s = next((s for s in manifest.get("scalars", []) if s["name"] == stride["scalar"]), None)
        if s is None:
            raise ko.ObjectError(f"a gather's offset stride reads scalar {stride['scalar']!r}, which the kernel "
                                 f"does not take")
        return ko.apply_casts(int(ko.scalar_value(manifest, s, scalar_values)), stride["casts"])
    got = files.get((key, stride["attribute"]))
    if got is None or got[0] != [] or len(got[1]) != 1:
        raise ko.ObjectError(f"key {key}: a gather's offset stride reads attribute {stride['attribute']}, which "
                             f"the run did not record as one value")
    return ko.apply_casts(int(got[1][0]), stride["casts"])


def write_togsim_files(records, out_dir):
    """PROGRAMS_FILE (the keys the program markers name) and one attr_<key>_<id>.bin per attribute of `records`
    under `out_dir`; the sorted keys and the record files' bytes."""
    for (key, i), (extents, values) in sorted(records.attributes.items()):
        with open(os.path.join(out_dir, f"attr_{key}_{i}.bin"), "wb") as fh:
            np.array([ko.ATTRIBUTE_FILE_MAGIC, ko.TOGSIM_VERSION_NUMBER, i, len(extents)],
                     dtype=np.uint32).tofile(fh)
            np.array([key], dtype=np.uint64).tofile(fh)
            np.array(extents, dtype=np.int64).tofile(fh)
            np.asarray(values, dtype=np.int64).tofile(fh)
    with open(os.path.join(out_dir, ko.PROGRAMS_FILE), "wb") as fh:
        np.array([ko.PROGRAMS_MAGIC, ko.TOGSIM_VERSION_NUMBER], dtype=np.uint32).tofile(fh)
        np.array([len(records.keys)] + sorted(records.keys), dtype=np.uint64).tofile(fh)
    return sorted(records.keys), records.nbytes
