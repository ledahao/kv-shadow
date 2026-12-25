"""Offline check of a guarded block-stream-v4 result. No CUDA dependencies."""
import json
import sys
from pathlib import Path
from statistics import median

from bench.tier_stream import validate_stream
from kvshadow.wire import parse


def evaluate(data):
    if data["tp"] != 8:
        raise ValueError("requires TP8 guarded result")
    summary = validate_stream(data)
    rows = data["rows"]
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
    print(json.dumps(evaluate(parse(Path(sys.argv[1]).read_bytes())), allow_nan=False))
