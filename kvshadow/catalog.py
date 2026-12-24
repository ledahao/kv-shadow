"""Local metadata only. One namespace per replica; events never authorize a KV load."""

import atexit
import hashlib
import json
import os
import socket
import sqlite3
import struct
import time
from collections import OrderedDict
from pathlib import Path


class Index:
    def __init__(self, path, limit=50000, ttl=3600):
        if limit < 1:
            raise ValueError()
        self.limit = limit
        self.ttl = ttl
        self.db = sqlite3.connect(path)
        self.db.execute(
            "create table if not exists logical(ns blob,h text,parent text,mask blob,stamps blob, primary key(ns,h))"
        )
        self.reload()

    def reload(self):
        self.rows = OrderedDict()
        self.recent = OrderedDict()
        self.payload = 0
        self.version = self.db.execute("pragma data_version").fetchone()[0]
        for ns, h, p, b, t in self.db.execute("select * from logical order by rowid"):
            self.payload += len(t)
            mask = int.from_bytes(b, "little")
            self.rows[ns, h] = (p, mask, t, min(v for (v,) in struct.iter_unpack("<I", t)))

    def apply(self, x, *, validated_lookup=False):
        keys = [
            "engine",
            "tenant",
            "model_digest",
            "tokenizer",
            "layout",
            "dtype",
            "adapter",
            "replica",
            "epoch",
            "group",
            "block_size",
            "ranks",
        ]
        ids = [x[k] for k in keys]
        if not all(isinstance(i, str) and 0 < len(i) <= 256 for i in ids[:-2]):
            raise ValueError()
        ranks = x["ranks"]
        n = x["block_size"]
        k = x["rank"]
        op = x["op"]
        if not all(type(i) is int for i in (ranks, k, n)) or not (
            1 <= ranks <= 4096 and 0 <= k < ranks and 0 < n <= 1048576
        ):
            raise ValueError()
        ns = hashlib.sha256(json.dumps(ids).encode()).digest()
        db = self.db
        if self.version != db.execute("pragma data_version").fetchone()[0]:
            self.reload()
        rows = self.rows
        now = int(time.time())
        parent = x.get("parent", "")
        if not isinstance(parent, str) or len(parent) > 256:
            raise ValueError()
        if op == "clear":
            hashes = [h for scope, h in rows if scope == ns]
        else:
            hashes = x["hashes"]
            if (
                op not in ("store", "drop", "lookup")
                or not isinstance(hashes, list)
                or len(hashes) > 65536
            ):
                raise ValueError()
            if not (op == "lookup" and validated_lookup) and any(
                    not isinstance(h, str) or not 0 < len(h) <= 256 for h in hashes):
                raise ValueError()
        full = (1 << ranks) - 1
        if op == "lookup":
            hit = 0
            # A handful of verified runs accelerate repeated tool turns.
            # Invalidate affected runs on writes and cross-namespace eviction.
            # Reuse requires an exact prefix, not just a tail key.
            prior = self.recent.get(ns) if validated_lookup and not parent else None
            if prior is not None:
                run, oldest, newest = prior
                if newest <= now < oldest + self.ttl and hashes[:len(run)] == run:
                    hit = len(run)*n
                    parent = run[-1]
                    if len(hashes) == len(run):
                        return hit
            if not hit:
                oldest, newest = now, 0
            for h in (hashes[hit // n:] if hit else hashes):
                row = rows.get((ns, h))
                if not row or row[0] != parent or row[1] != full or not 0 <= now - row[3] < self.ttl:
                    break
                hit += n
                parent = h
                if validated_lookup:
                    if row[3] < oldest:
                        oldest = row[3]
                    if row[3] > newest:
                        newest = row[3]
            if validated_lookup and not x.get("parent") and hit and len(hashes) <= 8192:
                self.recent[ns] = (hashes[:hit // n], oldest, newest)
                self.recent.move_to_end(ns)
                if len(self.recent) > 4:
                    self.recent.popitem(last=False)
            return hit

        self.recent.pop(ns, None)
        bit = 1 << k
        dirty = {}
        try:
            with db:
                for h in hashes:
                    key = (ns, h)
                    prev, mask, stamps, _ = rows.get(key, ("", 0, b"", 0))
                    if op == "store":
                        if prev != parent:
                            mask, stamps = 0, b""
                        times = bytearray(stamps.ljust(4 * ranks, b"\0"))
                        struct.pack_into("<I", times, 4 * k, now)
                        mask |= bit
                        prev = parent
                        parent = h
                    elif mask & bit:
                        times = bytearray(stamps)
                        struct.pack_into("<I", times, 4 * k, 0)
                        mask ^= bit
                    else:
                        continue
                    old = rows.pop(key, None)
                    if old:
                        self.payload -= len(old[2])
                    if mask:
                        oldest = (
                            min(t for (t,) in struct.iter_unpack("<I", times))
                            if mask == full
                            else 0
                        )
                        self.payload += len(times)
                        rows[key] = (prev, mask, bytes(times), oldest)
                    dirty[key] = None
                    while len(rows) > self.limit or self.payload > 16 * 1024**2:
                        expired, item = rows.popitem(last=False)
                        self.recent.pop(expired[0], None)
                        self.payload -= len(item[2])
                        dirty[expired] = None
                db.executemany(
                    "delete from logical where ns=? and h=?",
                    (key for key in dirty if key not in rows),
                )
                db.executemany(
                    "insert or replace into logical values(?,?,?,?,?)",
                    (
                        (*key, p, m.to_bytes((ranks + 7) // 8, "little"), ts)
                        for key in dirty
                        if key in rows
                        for p, m, ts, _ in [rows[key]]
                    ),
                )
        except Exception:
            self.reload()
            raise
        return 0


def serve(root=Path("run")):
    os.umask(0o077)
    root.mkdir(exist_ok=True)
    db = Index(root / "catalog.db")
    path = root / "metadata.sock"
    if path.exists():
        raise SystemExit("Socket exists. Check the running process before removing a stale socket.")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.bind(str(path))
        atexit.register(path.unlink, missing_ok=True)
        s.listen(16)
        while True:
            c, _ = s.accept()
            with c:
                c.settimeout(2)
                try:
                    line = c.makefile("rb").readline(4 * 1024 * 1024 + 1)
                    if len(line) > 4 * 1024 * 1024 or not line.endswith(b"\n"):
                        raise ValueError()
                    x = json.loads(line)
                    c.sendall(json.dumps({"shadow_tokens": db.apply(x)}).encode() + b"\n")
                except Exception:
                    try:
                        c.sendall(b'{"error":"invalid"}\n')
                    except OSError:
                        pass


if __name__ == "__main__":
    serve()
