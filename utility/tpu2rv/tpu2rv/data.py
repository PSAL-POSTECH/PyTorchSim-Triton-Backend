"""bf16, and how XLA lays a matrix of it out in HBM."""
import numpy as np


def bf16(x):
    """float32 to bfloat16's bits, to nearest even."""
    b = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def f32(b):
    return (b.astype(np.uint32) << 16).view(np.float32)


def to_hbm(m):
    """bf16 bits [rows, cols] in XLA's T(8,128)(2,1): tiles of 8 x 128 row by row, and in one, pairs of rows side by side."""
    r, c = m.shape
    return m.reshape(r // 8, 4, 2, c // 128, 128).transpose(0, 3, 1, 4, 2).ravel()


def from_hbm(v, r, c):
    return v.reshape(r // 8, c // 128, 4, 128, 2).transpose(0, 2, 4, 1, 3).reshape(r, c)
