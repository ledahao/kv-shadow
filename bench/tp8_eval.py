"""Offline check of a guarded block-stream-v4 result. No CUDA dependencies."""
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from bench.tier_stream import report


def evaluate(data):
    if data["protocol"] != "block-stream-v4" or data["tp"] != 8:
        raise ValueError("requires TP8 guarded result")
    rows = data["rows"]
    summary = report(rows)
    if Counter(r["target"] for r in rows) != {288: 4, 496: 4, 512: 4}:
        raise ValueError("unexpected prefix mix")
    for row in rows:
        for arm in ("cold", "demand", "warm"):
            m = row[arm]
            if m["input_tokens"] != row["target"] + 4 or m["cached"] != (
                0 if arm == "cold" else row["target"]
            ):
                raise ValueError("unpaired cache consumption")
    by_wait = {}
    for wait in (500, 1500):
        group = [r for r in rows if r["wait"] == wait]
        by_wait[wait] = {
            key: median(r["demand"][key] - r["warm"][key] for r in group)
            for key in ("ttft_ms", "prefill_ms", "two_turn_active_ms")
        }
    return dict(workload=data.get("workload","random"), prefetch=summary["demand_to_warm"], reuse=summary["cold_to_demand"],
                prefetch_paired_ms=by_wait, incremental_prefetch_tokens_saved=0,
                net_cost_saved=None)


if __name__ == "__main__":
    print(json.dumps(evaluate(json.loads(Path(sys.argv[1]).read_text())), allow_nan=False))
