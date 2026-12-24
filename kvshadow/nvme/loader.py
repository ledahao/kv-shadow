"""Native O_DIRECT reads run outside the Python GIL. CPU slots stay pinned by vLLM."""
import ctypes as ct
from pathlib import Path


class Row(ct.Structure):
    _fields_ = [("slot", ct.c_uint64), ("target", ct.c_uint64), ("digest", ct.c_ubyte * 32)]


lib = ct.CDLL(str(Path(__file__).with_name("reader.so")))
read = lib.read_kv
read.argtypes = [
    ct.c_int, ct.c_void_p, ct.c_size_t, ct.POINTER(Row),
    ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_size_t,
]
read.restype = ct.c_int


def read_batch(arena, items, view):
    rows = []
    targets = set()
    for key, target in items:
        target = int(target)
        rec = arena.index.get(key)
        if rec is None:
            raise OSError("evicted")
        if target in targets or not 0 <= target < len(view) // arena.size:
            raise OSError("invalid destination")
        targets.add(target)
        rows.append((rec[0], target, key, rec[1]))
    rows.sort()
    buf = (Row * len(rows))()
    for i, (slot, dest, _, digest) in enumerate(rows):
        buf[i].slot = slot
        buf[i].target = dest
        buf[i].digest[:] = digest
    ptr = ct.addressof(ct.c_char.from_buffer(view))
    status = read(arena.fd, ptr, len(view), buf, len(rows), arena.stride,
                  arena.capacity, arena.size, arena.threads)
    if status < 0:
        raise OSError("native I/O failed")
    if status > 0:
        key = rows[status - 1][2]
        arena.index.pop(key, None)
        with arena.db:
            arena.db.execute("delete from blocks where k=?", (key,))
        raise OSError("damaged block")
