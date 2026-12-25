"""Private 32K replay. Decisions are fixed before each held-out pair starts."""
from collections import Counter
from statistics import median

from kvshadow.decision import choose
from kvshadow.metrics import ratio
from kvshadow.wire import parse


def select(rows, target, wait):
    if len(rows) < 4:
        return "calibration"
    base, demand = (median(r[arm]["ttft_ms"] for r in rows[:4])
                          for arm in ("cold", "demand"))
    warm = median(r["warm"]["ttft_ms"] for r in rows[:4] if r["wait"] == 1500)
    slope = base/(target+4)
    result = choose(target+4, target, 0, slope, wait_ms=wait,
                    read_ms=max(0,demand-warm), install_ms=max(0,warm-4*slope),
                    probability=1, overhead_ms=0, miss_penalty_ms=0)
    return result["action"]


def verify(folder, keys, start, warm):
    # One scan per rank. A late or unissued hint stays in the denominator.
    keys = tuple(keys)
    events = {k: [] for k in keys}
    if not keys or len(events) != len(keys):
        raise RuntimeError("missing or duplicate rank keys")
    with (folder/"events").open() as log:
        for line in log:
            t, event, key = line.split()
            if key in events:
                events[key].append((int(t), event))
    counts = Counter()
    for trace in events.values():
        labels = [e for _,e in trace]
        if (not trace or not 0 <= trace[0][0] < start <= trace[-1][0]
                or any(a[0] > b[0] for a, b in zip(trace, trace[1:]))):
            raise RuntimeError("invalid restore timing")
        if labels == ["store","demand"]:
            counts["demand"] += 1
        elif warm and labels in (["store","early","hit"],["store","late","hit"]):
            counts["early" if labels[1]=="early" and trace[1][0]<start else "late"] += 1
        else:
            raise RuntimeError("invalid rank consumption")
    return dict(counts)


def summary(rows, tp):
    if len(rows)!=12 or type(tp) is not int or tp not in (1,8):
        raise ValueError("incomplete replay")
    for i,r in enumerate(rows):
        if (type(r["target"]) is not int or type(r["wait"]) is not int
                or r["target"] != 32768 or r["wait"] != (500,1500)[(i+1)//2%2]
                or r["decision"] != select(rows[:i],32768,r["wait"])):
            raise ValueError("incorrect prediction or context")
        for arm in ("cold","demand","warm"):
            m=r[arm]
            if (type(m["cached"]) is not int or type(m["input_tokens"]) is not int
                    or m["cached"] != (0 if arm=="cold" else 32768) or m["input_tokens"]!=32772):
                raise ValueError("incorrect reuse")
            if arm!="cold":
                ranks=m["ranks"]
                if not isinstance(ranks, list) or len(ranks) != tp:
                    raise ValueError("partial rank coverage")
                allowed = {"demand"} if arm == "demand" else {"demand", "early", "late"}
                for rank in ranks:
                    if (not isinstance(rank, dict) or set(rank) - allowed
                            or any(type(n) is not int or n < 0 for n in rank.values())
                            or sum(rank.values()) != 2048):
                        raise ValueError("invalid rank coverage")
    test=rows[4:]
    arm=lambda r: "warm" if r["decision"]=="prefetch" else "cold"
    result=dict(holdout=len(test),prefetch=sum(arm(r)=="warm" for r in test),
                net_cost_saved=None)
    for key in ("ttft_ms","prefill_ms","two_turn_active_ms"):
        result[key]={a:median(r[a][key]-r[arm(r)][key] for r in test)
                     for a in ("cold","warm","demand")}
    return result


def paired_gains(group, base, mode):
    """Subtract arms per pair, accounting for each arm's own drain time."""
    ttft, serial, prefill, total = [], [], [], []
    for r in group:
        arm = mode if mode != "policy" else ("warm" if r["decision"] == "prefetch" else "cold")
        left, right = r[base], r[arm]
        drain = (0 if base == "cold" else r[base + "_drain_ms"]) - (
            0 if arm == "cold" else r[arm + "_drain_ms"])
        delta = left["ttft_ms"] - right["ttft_ms"]
        ttft.append(delta)
        serial.append(delta + drain)
        # active_ms omits the interval before send(), unlike adjusted TTFT.
        total.append((left["two_turn_active_ms"] + left["overrun_ms"])
                     - (right["two_turn_active_ms"] + right["overrun_ms"]) + drain)
        prefill.append(left["two_turn_prefill_ms"] - right["two_turn_prefill_ms"])
    return dict(ttft_ms=median(ttft), ttft_wins=sum(x > 0 for x in ttft),
                serial_drain_ttft_ms=median(serial), serial_wins=sum(x > 0 for x in serial),
                two_turn_prefill_ms=median(prefill), two_turn_serial_ms=median(total),
                two_turn_serial_wins=sum(x > 0 for x in total))


def by_wait(data):
    """Re-evaluate completed v1 artifacts without changing the running workers."""
    import math

    if (data.get("protocol") != "block-long-v1" or type(data.get("tp")) is not int or data["tp"] != 8
            or data.get("workload") != "repeat16"):
        raise ValueError("requires TP8 long replay")
    rows = data["rows"]
    if summary(rows, 8) != data["holdout"]:
        raise ValueError("inconsistent holdout")
    for r in rows:
        for a in ("cold", "warm", "demand"):
            m = r[a]
            for key in ("ttft_ms", "prefill_ms", "two_turn_active_ms", "two_turn_prefill_ms"):
                v = m[key]
                if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
                    raise ValueError("invalid timing")
            overrun = m["overrun_ms"]
            if (type(overrun) not in (int, float) or not math.isfinite(overrun)
                    or not 0 <= overrun < m["ttft_ms"]):
                raise ValueError("invalid launch delay")
            active = m.get("active_ms", m["ttft_ms"] - overrun)
            if (type(active) not in (int, float) or not math.isfinite(active)
                    or active + overrun + .001 < m["ttft_ms"] or not 0 < active <= m["two_turn_active_ms"]
                    or m["two_turn_prefill_ms"] < m["prefill_ms"]):
                raise ValueError("inconsistent two-turn timing")
            if a == "cold":
                continue
            drain = r[a + "_drain_ms"]
            if type(drain) not in (int, float) or not math.isfinite(drain) or drain < 0:
                raise ValueError("invalid write delay")

    result = {}
    for wait in (500, 1500):
        group = [r for r in rows[4:] if r["wait"] == wait]
        gains = {mode: paired_gains(group, "cold", mode) for mode in ("warm", "demand", "policy")}
        counts = Counter()
        full = 0
        for r in group:
            for rank in r["warm"]["ranks"]:
                counts.update(rank)
            full += all(rank.get("early") == 2048 for rank in r["warm"]["ranks"])
        incremental = paired_gains(group, "demand", "warm")
        result[str(wait)] = dict(pairs=len(group), warm_blocks=dict(counts),
                                 early_coverage_pct=ratio(counts["early"], sum(counts.values())),
                                 fully_early_pairs=full, net_cost_saved=None,
                                 policy_prefetch_pairs=sum(r["decision"] == "prefetch" for r in group),
                                 prefetch_vs_demand_ms=incremental["ttft_ms"],
                                 prefetch_vs_demand_wins=incremental["ttft_wins"],
                                 verified_early_vs_demand_ms=incremental["ttft_ms"]
                                 if full == len(group) else None,
                                 gains_vs_demand=incremental,
                                 gains_vs_recompute=gains)
    return result


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    print(json.dumps(by_wait(parse(Path(sys.argv[1]).read_bytes())), allow_nan=False))
