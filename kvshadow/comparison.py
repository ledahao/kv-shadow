"""Validate the existing benchmark files. Never publish generated token IDs."""

import json
import math
import re
import statistics as stats
import time
from pathlib import Path

from .metrics import paired, summarize


def metric(x):
    if type(x) not in (float, int) or not math.isfinite(x) or x < 0:
        raise ValueError("invalid metric")
    return x


def delta(a, b):
    return round(100 * (b - a) / a, 2) if a else None


def fleet_ab(trials, rate=None, currency=None):
    protocols = {trials[k].get("protocol") for k in ("control", "compact2048", "compact512")}
    if protocols not in ({None}, {"fork-10864-seed623-v2"}):
        raise ValueError("Mixed or unsupported protocols")
    return compare_arms(
        trials, ("control", "compact2048", "compact512"), 10864, protocols != {None}, rate, currency
    )


def compare_arms(trials, names, length, measured, rate=None, currency=None):
    result = {}
    for name in names:
        arm = trials[name]
        req = arm["requests"]
        if len(req) != 9:
            raise ValueError("incomplete arm")
        for r in req:
            if (
                not r["ids"]
                or not isinstance(r["ids"], list)
                or len(r["ids"]) > 8
                or not all(type(x) is int and x >= 0 for x in r["ids"])
            ):
                raise ValueError("invalid generation")
            if type(r["cached"]) is not int or not 0 <= r["cached"] <= length:
                raise ValueError("invalid cached")
            for k in ("t_first", "decode_us", "prefill_us"):
                metric(r[k])
            if measured:
                if (
                    type(r["wall_ns"]) is not int
                    or r["wall_ns"] <= 0
                    or r["reason"] not in ("stop", "length")
                    or r["t_first"] <= 0
                    or r["prefill_us"] <= 0
                    or r["t_first"] * 1e9 > r["wall_ns"] + 1000000
                    or r["wall_ns"] + 5000
                    < 1000 * (metric(r["queue_us"]) + r["prefill_us"] + r["decode_us"])
                    or r["wall_ns"] <= 1000 * r["decode_us"]
                ):
                    raise ValueError("Inconsistent client timing or incomplete request")
        if measured and [r["reason"] for r in req] != [
            r["reason"] for r in trials["control"]["requests"]
        ]:
            raise ValueError("Finish reason mismatch")
        if [r["ids"] for r in req] != [r["ids"] for r in trials["control"]["requests"]]:
            raise ValueError("output mismatch")
        if any(a["ids"] != b["ids"] for a, b in zip(req[1::3], req[2::3])):
            raise ValueError("cold/fork mismatch")
        if any(r["cached"] for r in req[::3] + req[2::3]):
            raise ValueError("cold requests unexpectedly matched")
        arms = {}
        for i, label in enumerate(("base", "fork", "cold")):
            group = req[i::3]
            arms[label] = dict(
                ttft_ms=summarize([1000 * r["t_first"] for r in group]),
                prefill_ms=summarize([r["prefill_us"] / 1000 for r in group]),
                tpot_ms=summarize(
                    [
                        r["decode_us"] / 1000 / (len(r["ids"]) - 1)
                        for r in group
                        if len(r["ids"]) > 1
                    ]
                ),
                cached_tokens=sum(r["cached"] for r in group),
            )
        result[name] = dict(
            pool_GiB=metric(arm["pool"]),
            groups=arms,
            metrics=paired(
                req, trials["control"]["requests"], rate, currency, measured, length=length
            ),
            observed_fork_reuse=bool(arms["fork"]["cached_tokens"]),
        )
        for label in arms:
            arms[label]["ttft_delta_pct"] = delta(
                result["control"]["groups"][label]["ttft_ms"]["median"],
                arms[label]["ttft_ms"]["median"],
            )
    return result


def index_ab(text):
    results = {}
    rows = text.strip().splitlines()
    if len(rows) != 12:
        raise ValueError("incomplete run")
    for ctx in [32768, 131072, 1048576]:
        times = []
        for batch in [128, 16, 32, 128]:
            m = re.fullmatch(rf"ctx={ctx} batch={batch} ms=([0-9.]+) equal=1", rows.pop(0))
            if not m or not metric(float(m[1])):
                raise ValueError("invalid order, time or equality")
            times.append(float(m[1]))
        ref = stats.mean([times[0], times[3]])
        results[str(ctx)] = dict(
            baseline_ms=round(ref, 5),
            baseline_drift_pct=delta(times[0], times[3]),
            ms16=times[1],
            ms32=times[2],
            delta16_pct=delta(ref, times[1]),
            delta32_pct=delta(ref, times[2]),
        )
    return results


def compare(path, kind, rate=None, currency=None):
    root = Path(path)
    status, raw = ("gate.json", "trials.json") if kind == "fleet" else ("state.json", "result.txt")
    try:
        gate = json.loads((root / status).read_text())
        state = gate["state"]
        if state not in (
            "complete",
            "failed",
            "stopped",
            "waiting",
            "testing",
            "observing",
            "blocked",
            "building",
            "blocked_by_workload",
        ):
            raise ValueError("unknown state")
        stamp = metric(gate["at"])
        if state != "complete":
            if state not in ("failed", "stopped") and time.time() - stamp > 360:
                state = "stale"
            return dict(state=state, at=stamp)
        data = root / raw
        if data.stat().st_size > 1024 * 1024 or abs(data.stat().st_mtime - stamp) > 120:
            raise ValueError("result mismatch")
        source = data.read_text()
        values = (
            fleet_ab(json.loads(source), rate, currency) if kind == "fleet" else index_ab(source)
        )
        return dict(state="complete", at=stamp, values=values)
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError):
        return dict(state="incomplete_or_invalid")
