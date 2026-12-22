"""Local immutable metadata snapshot. Rebuild after rank directory changes."""

import ctypes as c
import json
import math
import time
from array import array
from pathlib import Path

from .blocks import chain, longest


def epoch(roots):
    return tuple(
        (s.st_dev, s.st_ino, s.st_mtime_ns, s.st_ctime_ns) for s in (r.stat() for r in roots)
    )


class Matcher:
    def __init__(self, roots, ttl):
        if (
            not roots
            or len(set(r.resolve() for r in roots)) != len(roots)
            or not math.isfinite(ttl)
            or ttl <= 0
        ):
            raise ValueError("invalid rank roots")
        self.roots = tuple(roots)
        self.ttl = ttl
        self.table = None
        self.stamp = None
        self.lib = None
        lib = Path(__file__).with_name("prefix.so")
        if lib.is_file():
            self.lib = c.CDLL(str(lib))
            self.lib.build.argtypes = [c.c_char_p, c.c_void_p, c.c_size_t]
            self.lib.build.restype = c.c_void_p
            self.lib.release.argtypes = [c.c_void_p]
            self.lib.release.restype = None
            self.lib.lookup.argtypes = [
                c.c_void_p,
                c.c_char_p,
                c.c_size_t,
                c.c_void_p,
                c.c_int,
                c.c_int,
                c.c_int,
                c.c_double,
            ]
            self.refresh()

    def close(self):
        if self.table:
            self.lib.release(self.table)
            self.table = None
            self.stamp = None

    def refresh(self):
        if not self.lib:
            return
        stamp = epoch(self.roots)
        if stamp == self.stamp:
            return
        hashes = bytearray()
        expiry = array("d")
        now = time.time()
        for f in self.roots[0].glob("*.kv"):
            if len(f.stem) != 64:
                continue
            try:
                key = bytes.fromhex(f.stem)
                stats = [(r / f.name).stat() for r in self.roots]
            except (FileNotFoundError, ValueError):
                continue
            if len(key) != 32 or any(not s.st_size or s.st_mtime > now for s in stats):
                continue
            hashes.extend(key)
            expiry.append(min(s.st_mtime for s in stats) + self.ttl)
            if len(expiry) > 65536:
                self.close()
                return
        if epoch(self.roots) != stamp:
            return
        new = self.lib.build(bytes(hashes), expiry.buffer_info()[0], len(expiry))
        if not new:
            raise MemoryError()
        self.close()
        self.table, self.stamp = new, stamp

    def match(self, scope, ids, size, skip=0):
        if len(scope) != 3 or not all(scope) or size <= 0 or skip < 0 or skip % size:
            raise ValueError("invalid prefix")
        end = (len(ids) - 1) // size * size
        if end <= skip:
            return 0
        if self.lib and size <= 256 and end <= 1048576:
            self.refresh()
            if self.table and self.stamp == epoch(self.roots):
                raw = array("I", ids)
                if raw.itemsize != 4 or len(raw) < end:
                    raise ValueError("invalid token width")
                seed = json.dumps(["v2", *scope, size], separators=(",", ":")).encode()
                n = self.lib.lookup(
                    self.table, seed, len(seed), raw.buffer_info()[0], end, size, skip, time.time()
                )
                if n >= 0 and epoch(self.roots) == self.stamp:
                    return n
        return size * longest(
            self.roots, list(chain(*scope, ids[:end], size))[skip // size :], self.ttl
        )
