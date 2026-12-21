"""CPU-only counterfactual on de-identified, serialized completion order."""

import json
import re
import sys
import time
from collections import deque
from pathlib import Path

from .cold import END, FORK, START
from .nexus import publish


def trace(lines):
    bases = {}
    for s in lines:
        if m := START.match(s):
            f = FORK.match(m[2])
            bases[m[1]] = f[1] if f else None
        if m := END.match(s):
            base = bases.pop(m[1], None) or m[2]
            size = re.search(r"; session (\d+) positions, ([\d.]+) MiB", s)
            if size and m[7] != "cancelled" and float(size[2]) > 0:
                yield base, m[2], int(m[4]), int(size[1]), float(size[2])


def replay(rows, limit, policy):
    cache = {}
    hits = tokens = 0
    used = 0.0
    for t, (src, dst, q, n, size) in enumerate(rows):
        if q and src in cache:
            hits += 1
            tokens += min(q, cache[src][2])
        touches = 0
        if dst in cache:
            _, touches, _, old = cache.pop(dst)
            used -= old
        if size > limit:
            continue
        cache[dst] = (t, min(16, touches + 1), n, size)
        used += size

        def score(key):
            last, count, length, mib = cache[key]
            if policy == "lru":
                return last
            return (
                (1 + count) * max(0, 0.05 * length - (1 + mib) / 4) / ((1 + mib) * (1 + t - last))
            )

        while used > limit + 1e-6:
            victim = min((k for k in cache if k != dst), key=score)
            used -= cache.pop(victim)[3]
    return dict(hot_requests=hits, hot_reused_tokens=tokens)


def run(path):
    with path.open("rb") as f:
        size = f.seek(0, 2)
        f.seek(0)
        if size > 16 * 1024**2:
            f.seek(-16 * 1024**2, 2)
            f.readline(65536)
        rows = deque(trace(line.decode(errors="replace") for line in f), maxlen=12000)
    return dict(
        at=time.time(),
        rows=len(rows),
        profiles={
            limit: {k: replay(rows, limit, k) for k in ("lru", "value")} for limit in (768, 11520)
        },
    )


if __name__ == "__main__":
    result = run(Path(sys.argv[1]))
    if len(sys.argv) == 3:
        publish(Path(sys.argv[2]), result)
    print(json.dumps(result))
