"""Estimate session budgets on four ranks using one startup and a historical trace."""

import argparse
import collections
import json
import re
from pathlib import Path

from .pool import budget, capacities, parse_header


def trace(old):
    with old.open(errors="replace") as f:
        return _read_trace(f)


def _read_trace(lines):
    rows = []
    base = {}
    for s in lines:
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


def estimate(log, table, rows, *, shared_static=False, local_engram=False):
    with log.open() as f:
        slots = baseline = False
        for line in f:
            if line.startswith("model: ") and "session slots" in line:
                slots = line.startswith(
                    "model: 16 session slots, 4 of 1048576 positions and 12 of 131072 ("
                )
                baseline = False
            if "prefill buffers and gathered weights for " in line:
                baseline = "for 8192-row chunks:" in line
            if line.startswith("session store:"):
                break
        else:
            raise ValueError("Missing session store header")
    if shared_static and not (slots and baseline):
        raise ValueError("Patch 04 requires a four-long-slot 8192-row reference startup")
    header = parse_header(line)
    result = []
    for candidate, cap, low in capacities(
        header, table, shared_static=shared_static, local_engram=local_engram
    ):
        candidate["snapshot_resident_proxy"] = replay(rows, budget(cap) * 1024)
        candidate["snapshot_resident_under_pressure"] = replay(rows, budget(low) * 1024)
        result.append(candidate)
    actual = header["actual"]
    return dict(
        observed_pool_GiB=actual,
        shared_static=shared_static,
        local_engram=local_engram,
        stress_safe_rows=max(
            (e["chunk"] for e in result if e["pool_with_512MiB_pressure"] > 1), default=None
        ),
        trace_size=len(rows),
        observed_snapshots=sum(r[4] == "snapshot" for r in rows),
        estimates=result,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--table", type=Path, default=Path("examples/workspace.txt"))
    p.add_argument(
        "--shared-static", action="store_true", help="Model patch 04 on 1M DSpark, four long slots"
    )
    p.add_argument("--local-engram", action="store_true", help="Apply patch 05 on top of 04")
    a = p.parse_args()
    print(
        json.dumps(
            estimate(
                a.log,
                a.table,
                trace(a.history),
                shared_static=a.shared_static,
                local_engram=a.local_engram,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
