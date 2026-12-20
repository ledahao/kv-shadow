"""Estimate session budgets on four ranks using one startup and a historical trace."""

import argparse
import collections
import json
import re
from pathlib import Path

G = 1 << 30


def trace(old):
    rows = []
    base = {}
    for s in old.open(errors="replace"):
        m = re.search(r"req (\d+) restart: a fork of (\w+)", s)
        if m:
            base[m[1]] = m[2]
        m = re.search(
            r"req (\d+) session (\w+): prompt (\d+), reused (\d+) \((\w+)\).*?; session \d+ positions, ([\d.]+) MiB",
            s,
        )
        if m:
            rows.append((base.pop(m[1], m[2]), m[2], int(m[3]), int(m[4]), m[5], float(m[6])))
    return rows


def replay(rows, b):
    lru = collections.OrderedDict()
    used = 0
    hit = tok = 0
    for src, dst, n, q, kind, sz in rows:
        if kind == "snapshot" and src in lru:
            hit += 1
            tok += q
            lru.move_to_end(src)
        used -= lru.pop(dst, 0)
        if sz > 0 and sz <= b:
            lru[dst] = sz
            used += sz
        while used > b and lru:
            used -= lru.popitem(last=False)[1]
    return [hit, tok]


def estimate(log, table, rows):
    with log.open() as f:
        line = next((row for row in f if row.startswith("session store:")), "")
    vals = list(map(float, re.findall(r"\d+\.\d+", line)))
    actual, limit, *tail = vals
    if len(tail) != 10:
        raise ValueError("Expected four rank memory pairs with decimal GiB values")
    dev, host = tail[:-2:2], tail[1:-2:2]
    margin, cache = tail[-2:]
    result = []
    sizes = [
        tuple(map(int, line.split())) for line in table.read_text().splitlines()[1:] if line.strip()
    ]
    baseline = next(r[-1] for r in sizes if r[4] == 8192)
    for b, used, b2, used2, chunk, orig in sizes:
        if (b, b2) != (16, 32):
            raise ValueError("unexpected index batch size")
        gain = (baseline - used) / G

        def pool(stress):
            return max(
                0,
                min(limit, min(dev) + gain - margin - stress, min(host) - margin - cache - stress),
            )

        cap = pool(0)
        budget = max(0, cap - max(0.25, cap / 16))
        result.append(
            dict(
                big_slots=4,
                chunk=chunk,
                index_rows=16,
                saved_MiB=round(gain * 1024, 1),
                pool=round(cap, 3),
                budget=round(budget, 3),
                pool_with_512MiB_pressure=round(pool(0.5), 3),
                snapshot_resident_proxy=replay(rows, budget * 1024),
            )
        )
    return dict(
        observed_pool_GiB=actual,
        trace_size=len(rows),
        observed_snapshots=sum(r[4] == "snapshot" for r in rows),
        estimates=result,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--table", type=Path, default=Path("examples/workspace.txt"))
    a = p.parse_args()
    print(json.dumps(estimate(a.log, a.table, trace(a.history)), indent=2))


if __name__ == "__main__":
    main()
