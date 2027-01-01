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
from contextlib import nullcontext
from pathlib import Path


class Index:
    def __init__(self, path, limit=50000, ttl=3600):
        if limit < 1:
            raise ValueError()
        self.limit = limit
        self.ttl = ttl
        self.db = sqlite3.connect(path) if path is not None else None
        if self.db is None:
            self.reload()
            return
        self.db.execute(
            "create table if not exists logical(ns blob,h text,parent text,mask blob,stamps blob, primary key(ns,h))"
        )
        self.reload()

    def reload(self):
        self.reparents = self.evictions = 0
        self.rows = OrderedDict()
        self.recent = OrderedDict()
        self.runs = {}
        self.run_ids = {}
        self.renewals = {}
        self.canonical = {}
        self.counts = {}
        self.payload = 0
        if self.db is None:
            return
        self.version = self.db.execute("pragma data_version").fetchone()[0]
        for ns, h, p, b, t in self.db.execute("select * from logical order by rowid"):
            self.payload += len(t)
            mask = int.from_bytes(b, "little")
            times = struct.unpack(f"<{len(t)//4}I", t)
            self.rows[ns, h] = (p, mask, t, min(times), max(times))
            self.counts[ns] = self.counts.get(ns, 0) + 1

    @staticmethod
    def identity(x):
        ids = (x["engine"], x["tenant"], x["model_digest"], x["tokenizer"],
               x["layout"], x["dtype"], x["adapter"], x["replica"], x["epoch"],
               x["group"], x["block_size"], x["ranks"])
        if not all(isinstance(i, str) and 0 < len(i) <= 256 for i in ids[:-2]):
            raise ValueError()
        return ids

    @staticmethod
    def namespace(x):
        # Keep the persistent namespace byte-for-byte compatible with v1.
        return hashlib.sha256(json.dumps(Index.identity(x)).encode()).digest()

    def window_hit(self, ns, hashes, step, stop, window, full, now):
        """Return the last complete window in a validated dense vector.

        Positions count group blocks. Look up just the requested tail at
        its native stride, without copying the entire preceding context.
        """
        rows = self.rows
        while stop:
            first = max(0, stop - window)
            for idx in range(stop - 1, first - 1, -1):
                row = rows.get((ns, hashes[(idx + 1)*step - 1]))
                if (not row or row[1] != full or not row[4] <= now < row[3] + self.ttl
                        or (not idx and row[0])
                        or (idx > first and row[0] != hashes[idx*step - 1])):
                    stop = idx
                    break
            else:
                return stop
        return 0

    def forget_run(self, ns):
        self.runs.pop(ns, None)
        self.run_ids.pop(ns, None)
        self.renewals.pop(ns, None)

    def refresh_run(self, ns, hashes, parent, oldest, newest):
        """Renew only a full replay, allowing consecutive ranks of one batch.

        Retain bounds before and after the last batch. A repeat can replace
        only that exact slice, using the actual times of *all* its ranks.
        """
        run = self.runs[ns][0]
        last = self.renewals.pop(ns, None)
        if not parent:
            pos, low, high = 0, oldest, newest
        elif last:
            start, stop, before_low, before_high, low, high = last
            if run[stop-1] == parent:
                pos = stop
            elif start and stop-start == len(hashes) and run[start-1] == parent:
                pos, low, high = start, before_low, before_high
            else:
                return
        else:
            return
        end = pos + len(hashes)
        if end > len(run) or run[pos:end] != hashes:
            return
        new_low, new_high = min(low, oldest), max(high, newest)
        if end == len(run):
            self.runs[ns] = run, new_low, new_high
            if not pos:
                return
        self.renewals[ns] = pos, end, low, high, new_low, new_high

    def truncate_run(self, ns, removed):
        """Keep the complete prefix before the first explicitly removed key."""
        run = self.runs[ns][0]
        # No second persistent hash index. Scan at most once per drop batch.
        if len(removed) == 1:
            try:
                cut = run.index(removed[0])
            except ValueError:
                return
        else:
            lost = set(removed)
            cut = next((i for i, h in enumerate(run) if h in lost), len(run))
            if cut == len(run):
                return
        if cut:
            del run[cut:]
            self.renewals.pop(ns, None)
            # Older time bounds may make the proof expire early, never late.
            # A new identity invalidates all previously attested lengths.
            self.run_ids[ns] = object()
        else:
            self.forget_run(ns)

    def extend_run(self, ns, hashes, step, *, stop=None):
        """Rejoin an existing suffix once the missing shard has been stored.

        The caller has matched the complete run against this dense sequence.
        Check every following row independently. Never infer a hit from the
        presence of the final hash, or retain a second copy of the suffix.
        """
        run, oldest, newest = self.runs[ns]
        parent = run[-1]
        full = self.rows[ns, parent][1]
        now = int(time.time())
        get = self.rows.get
        expired = now - self.ttl
        limit = len(hashes) if stop is None else min(stop, len(hashes))
        for i in range((len(run)+1)*step - 1, limit, step):
            h = hashes[i]
            row = get((ns, h))
            if (not row or row[0] != parent or row[1] != full
                    or row[4] > now or row[3] <= expired):
                break
            run.append(h)
            parent = h
            if row[3] < oldest:
                oldest = row[3]
            if row[4] > newest:
                newest = row[4]
        self.runs[ns] = run, oldest, newest
        return len(run)

    def apply(self, x, *, validated_lookup=False):
        ranks = x["ranks"]
        n = x["block_size"]
        k = x["rank"]
        op = x["op"]
        if not all(type(i) is int for i in (ranks, k, n)) or not (
            1 <= ranks <= 4096 and 0 <= k < ranks and 0 < n <= 1048576
        ):
            raise ValueError()
        ns = self.namespace(x)
        db = self.db
        if db is not None and self.version != db.execute("pragma data_version").fetchone()[0]:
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
            if ns not in self.counts:
                return 0
            if window := x.get("window"):
                if not validated_lookup or type(window) is not int or window < 1:
                    raise ValueError()
                # A window needs consecutive live chunks at the candidate
                # endpoint, never an unbroken history back to the first token.
                return self.window_hit(ns, hashes, 1, len(hashes), window, full, now) * n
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
            # A run spans consecutive *complete* rows, built on the last
            # rank's writes. Match all hashes even for an unseen request.
            run_info = self.runs.get(ns) if validated_lookup and not parent else None
            if run_info:
                run, low, high = run_info
                if high <= now < low+self.ttl:
                    limit = min(len(hashes), len(run))
                    if hashes == run or (len(hashes) < len(run) and hashes == run[:limit]):
                        return len(hashes)*n
                    pos = 0
                    for stop in range(256, limit+1, 256):
                        if hashes[pos:stop] != run[pos:stop]:
                            break
                        pos = stop
                    if pos:
                        hit = pos*n
                        oldest, newest = low, high
                        parent = run[pos-1]
            for h in (hashes[hit // n:] if hit else hashes):
                row = rows.get((ns, h))
                if (not row or row[0] != parent or row[1] != full
                        or not row[4] <= now < row[3] + self.ttl):
                    break
                hit += n
                parent = h
                if validated_lookup:
                    if row[3] < oldest:
                        oldest = row[3]
                    if row[4] > newest:
                        newest = row[4]
            if validated_lookup and not x.get("parent") and hit and len(hashes) <= 8192:
                self.recent[ns] = (hashes[:hit // n], oldest, newest)
                self.recent.move_to_end(ns)
                if len(self.recent) > 4:
                    self.recent.popitem(last=False)
            return hit

        self.recent.pop(ns, None)
        bit = 1 << k
        dirty = {}
        replay = self.run_ids.get(ns) if op == "store" and hashes else None
        first, last = now, now
        try:
            if op == "drop" and ns in self.runs:
                self.truncate_run(ns, hashes)
            elif op == "clear":
                # Every complete row in this namespace loses one rank.
                self.forget_run(ns)
            with db if db is not None else nullcontext():
                for h in hashes:
                    key = (ns, h)
                    prev, mask, stamps, _, _ = rows.get(key, ("", 0, b"", 0, 0))
                    # Repeated storage acknowledgements can update a rank's
                    # timestamp without changing chain membership. A new
                    # parent, however, invalidates the entire existing proof.
                    refresh = op == "store" and mask == full and prev == parent
                    if db is None and op == "store" and mask == full and not refresh:
                        self.reparents += 1
                        self.forget_run(ns)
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
                        self.counts[ns] -= 1
                    if mask:
                        oldest = newest = 0
                        if mask == full:
                            observed = struct.unpack(f"<{ranks}I", times)
                            oldest, newest = min(observed), max(observed)
                            if newest == now:
                                newest = now  # share one timestamp per batch
                            if db is None:
                                # Store the same immutable keys in rows and
                                # runs. Groups still own independent masks,
                                # lifetimes and parent edges.
                                if len(self.canonical) >= 32768:
                                    self.canonical.clear()
                                prev = self.canonical.get(prev, prev)
                                h = self.canonical.setdefault(h, h)
                                key = (ns, h)
                        self.payload += len(times)
                        rows[key] = (prev, mask, bytes(times), oldest, newest)
                        self.counts[ns] = self.counts.get(ns, 0) + 1
                        if db is None and mask == full:
                            info = self.runs.get(ns)
                            # A complete replay can revive an expired chain.
                            # Never inherit its old bounds, or grant one
                            # refreshed rank the right to renew its peers.
                            if info and not info[2] <= now < info[1] + self.ttl:
                                self.forget_run(ns)
                                info = None
                            if not newest <= now < oldest + self.ttl:
                                # An expired peer cannot be in a live run:
                                # adding the current timestamp never makes a
                                # live row stale. Keep the validated prefix.
                                replay = None
                                self.renewals.pop(ns, None)
                            elif info and info[0][-1] == prev:
                                run, low, high = info
                                run.append(h)
                                self.runs[ns] = run, min(low, oldest), max(high, newest)
                                replay = None
                            elif refresh and info:
                                run, low, high = info
                                first, last = min(first, oldest), max(last, newest)
                                self.runs[ns] = run, min(low, oldest), max(high, newest)
                            elif not prev and (not info or len(hashes) >= len(info[0])):
                                # Only one run per namespace. An unrelated
                                # short root is still indexed, but must not
                                # replace a longer, live proof. Reparenting
                                # and expiry already discarded invalid runs.
                                self.runs[ns] = [h], oldest, newest
                                self.run_ids[ns] = object()
                    elif not self.counts[ns]:
                        del self.counts[ns]
                    if db is not None:
                        dirty[key] = None
                    while len(rows) > self.limit or self.payload > 16 * 1024**2:
                        expired, item = rows.popitem(last=False)
                        self.evictions += 1
                        self.recent.pop(expired[0], None)
                        self.forget_run(expired[0])
                        self.counts[expired[0]] -= 1
                        if not self.counts[expired[0]]:
                            del self.counts[expired[0]]
                        self.payload -= len(item[2])
                        if db is not None:
                            dirty[expired] = None
                if db is None:
                    if replay is not None and replay is self.run_ids.get(ns):
                        self.refresh_run(ns, hashes, x.get("parent", ""), first, last)
                    elif op == "store" and hashes:
                        self.renewals.pop(ns, None)
                    return 0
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
                        for p, m, ts, _, _ in [rows[key]]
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
