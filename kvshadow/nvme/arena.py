"""KV-Shadow fixed-slot NVMe tier. One writer per model generation."""

import fcntl
import hashlib
import mmap
import os
import sqlite3
import threading
import time
from pathlib import Path

from ..hardware import require_tier
from .shadow_resources import reserve, workers

try:
    from .loader import read_batch
except (ImportError, OSError):
    read_batch = None


class Arena:
    def __init__(self, root, size, generation):
        require_tier()
        self.root = Path(root)
        if not generation or not 0 < size <= (1 << 30):
            raise ValueError("invalid cache layout")
        self.floor = reserve(root)
        self.threads = workers()
        self.size = size
        self.stride = (size + 4095) // 4096 * 4096
        self.fd = os.open(self.root / "arena", os.O_RDWR | os.O_DIRECT | os.O_NOFOLLOW)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._open_index(generation)
        except BaseException:
            if getattr(self, "db", None) is not None:
                self.db.close()
            os.close(self.fd)
            raise

    def _open_index(self, generation):
        self.capacity = os.fstat(self.fd).st_size // self.stride
        if not 0 < self.capacity <= 2147483647:
            raise ValueError("arena slot count out of range")
        self.lock = threading.Lock()
        self.db = sqlite3.connect(self.root / "index.sqlite", check_same_thread=False)
        self.db.execute("pragma journal_mode=WAL")
        self.db.execute("pragma synchronous=NORMAL")
        self.db.execute(
            "create table if not exists config (generation text,size integer)"
        )
        self.db.execute(
            "create table if not exists blocks (slot integer primary key,k blob unique,digest blob)"
        )
        existing = self.db.execute("select * from config").fetchall()
        if (existing and existing != [(generation, self.size)]) or self.db.execute(
            "select 1 from blocks where slot<0 or slot>=? or length(digest)!=32 limit 1",
            (self.capacity,),
        ).fetchone() or (not existing and self.db.execute("select 1 from blocks limit 1").fetchone()):
            raise ValueError("cache identity/layout mismatch; use a separate arena")
        if not existing:
            self.db.execute("insert into config values (?,?)", (generation, self.size))
        self.db.commit()
        self.index = {
            k: (slot, h) for slot, k, h in self.db.execute("select * from blocks")
        }
        self.pos = (
            max((x[0] for x in self.index.values()), default=-1) + 1
        ) % self.capacity
        if len(self.index) == self.capacity:
            self.pos = (
                self.db.execute("pragma user_version").fetchone()[0] % self.capacity
            )
        self.stats = open(self.root / "io.jsonl", "a", buffering=1, encoding="utf-8")
        self.log("open", len(self.index), 0)

    def log(self, op, count, dt):
        import json

        try:
            self.stats.write(
                json.dumps(
                    dict(at=time.time(), op=op, count=count, size=self.size, seconds=dt)
                )
                + "\n"
            )
        except OSError:
            pass

    def transfer(self, keys, ids, view, store):
        start = time.monotonic()
        count = 0
        view = view.cast("B")
        items = list(zip(keys, ids, strict=True))
        try:
            # Keep lock hold times bounded. One vector per contiguous disk extent.
            native = not store and read_batch is not None and len(items) >= 32
            width = max(1, min(4096, (64 << 20) * self.threads // self.stride)
                        if native else min(64, (2 << 20) // self.stride))
            if not store and len(set(ids for _, ids in items)) != len(items):
                raise ValueError("duplicate destination")
            for start_at in range(0, len(items), width):
                batch = items[start_at : start_at + width]
                with self.lock:
                    if store:
                        count += self._write(batch, view)
                    else:
                        if native:
                            read_batch(self, batch, view)
                        else:
                            self._read(batch, view)
                        count += len(batch)
        except Exception:
            self.log("error", count, time.monotonic() - start)
            raise
        self.log("store" if store else "load", count, time.monotonic() - start)
        return count

    def _buf(self, view, i):
        off = int(i) * self.size
        if off < 0 or off + self.size > len(view):
            raise OSError("bad slice")
        return view[off : off + self.size]

    def _write(self, batch, view):
        rows = {k: i for k, i in batch if k not in self.index}
        if not rows:
            return 0
        if (
            os.statvfs(self.root).f_bavail * os.statvfs(self.root).f_frsize < self.floor
        ):
            return 0
        total = len(rows)
        while rows:
            n = min(len(rows), self.capacity - self.pos)
            pos = self.pos
            entries = []
            with mmap.mmap(-1, self.stride * n) as tmp:
                for j, k in enumerate(list(rows)[:n]):
                    buf = self._buf(view, rows.pop(k))
                    tmp[j * self.stride : j * self.stride + self.size] = buf
                    entries.append((pos + j, k, hashlib.sha256(buf).digest()))
                for (old,) in self.db.execute(
                    "select k from blocks where slot>=? and slot<?", (pos, pos + n)
                ):
                    self.index.pop(old, None)
                if os.pwrite(self.fd, tmp, pos * self.stride) != self.stride * n:
                    raise OSError("short write")
            self.pos = (pos + n) % self.capacity
            with self.db:
                self.db.executemany(
                    "insert or replace into blocks values (?,?,?)", entries
                )
                self.db.execute("pragma user_version=%d" % self.pos)
            for slot, k, h in entries:
                self.index[k] = (slot, h)
        return total

    def _read(self, batch, view):
        rows = []
        for k, i in batch:
            if k not in self.index:
                raise OSError("evicted")
            pos, h = self.index[k]
            rows.append((pos, k, i, h))
        rows.sort(key=lambda r: r[0])
        while rows:
            pos = rows[0][0]
            n = 1
            while n < len(rows) and rows[n][0] == pos + n:
                n += 1
            with mmap.mmap(-1, self.stride * n) as tmp:
                if os.preadv(self.fd, [tmp], pos * self.stride) != self.stride * n:
                    raise OSError("short read")
                for j, (_, k, i, h) in enumerate(rows[:n]):
                    start = j * self.stride
                    data = tmp[start : start + self.size]
                    if hashlib.sha256(data).digest() != h:
                        self.index.pop(k, None)
                        with self.db:
                            self.db.execute("delete from blocks where k=?", (k,))
                        raise OSError("damaged slot")
                    self._buf(view, i)[:] = data
            del rows[:n]

    def close(self):
        self.db.close()
        self.stats.close()
        os.close(self.fd)
