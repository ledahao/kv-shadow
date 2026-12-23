"""Private 32K replay. Decisions are fixed before each held-out pair starts."""
from collections import Counter
from statistics import median

from kvshadow.decision import choose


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
    events = {k: [] for k in keys}
    with (folder/"events").open() as log:
        for line in log:
            t, event, key = line.split()
            if key in events:
                events[key].append((int(t), event))
    counts = Counter()
    for trace in events.values():
        labels = [e for _,e in trace]
        if not trace or trace[0][0]>=start or trace[-1][0]<start:
            raise RuntimeError("invalid restore timing")
        if labels == ["store","demand"]:
            counts["demand"] += 1
        elif warm and labels in (["store","early","hit"],["store","late","hit"]):
            counts["early" if labels[1]=="early" and trace[1][0]<start else "late"] += 1
        else:
            raise RuntimeError("invalid rank consumption")
    return dict(counts)


def summary(rows, tp):
    if len(rows)!=12 or tp not in (1,8):
        raise ValueError("incomplete replay")
    for i,r in enumerate(rows):
        if (r["target"] != 32768 or r["wait"] != (500,1500)[(i+1)//2%2]
                or r["decision"] != select(rows[:i],32768,r["wait"])):
            raise ValueError("incorrect prediction or context")
        for arm in ("cold","demand","warm"):
            m=r[arm]
            if m["cached"] != (0 if arm=="cold" else 32768) or m["input_tokens"]!=32772:
                raise ValueError("incorrect reuse")
            if arm!="cold":
                ranks=m["ranks"]
                if len(ranks)!=tp or any(sum(d.values())!=2048 for d in ranks):
                    raise ValueError("partial rank coverage")
    test=rows[4:]
    arm=lambda r: "warm" if r["decision"]=="prefetch" else "cold"
    result=dict(holdout=len(test),prefetch=sum(arm(r)=="warm" for r in test),
                net_cost_saved=None)
    for key in ("ttft_ms","prefill_ms","two_turn_active_ms"):
        result[key]={a:median(r[a][key]-r[arm(r)][key] for r in test)
                     for a in ("cold","warm","demand")}
    return result


def by_wait(data):
    """Re-evaluate completed v1 artifacts without changing the running workers."""
    import math

    if (data.get("protocol") != "block-long-v1" or data.get("tp") != 8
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
            if a == "cold":
                continue
            drain = r[a + "_drain_ms"]
            if type(drain) not in (int, float) or not math.isfinite(drain) or drain < 0:
                raise ValueError("invalid write delay")
            allowed = {"demand"} if a == "demand" else {"demand", "early", "late"}
            for rank in m["ranks"]:
                if set(rank) - allowed or any(type(n) is not int or n < 0 for n in rank.values()):
                    raise ValueError("invalid restore counts")

    result = {}
    for wait in (500, 1500):
        group = [r for r in rows[4:] if r["wait"] == wait]
        gains = {}
        for mode in ("warm", "demand", "policy"):
            ttft, serial, prefill, total = [], [], [], []
            for r in group:
                a = mode if mode != "policy" else (
                    "warm" if r["decision"] == "prefetch" else "cold")
                delta = r["cold"]["ttft_ms"] - r[a]["ttft_ms"]
                ttft.append(delta)
                drain = 0 if a == "cold" else r[a + "_drain_ms"]
                serial.append(delta - drain)
                # active_ms omits the interval before send(), unlike adjusted TTFT.
                baseline = r["cold"]["two_turn_active_ms"] + r["cold"]["overrun_ms"]
                actual = r[a]["two_turn_active_ms"] + r[a]["overrun_ms"] + drain
                total.append(baseline - actual)
                prefill.append(r["cold"]["two_turn_prefill_ms"] - r[a]["two_turn_prefill_ms"])
            gains[mode] = dict(ttft_ms=median(ttft), serial_drain_ttft_ms=median(serial),
                               two_turn_prefill_ms=median(prefill),
                               serial_wins=sum(x > 0 for x in serial),
                               two_turn_serial_ms=median(total),
                               two_turn_serial_wins=sum(x > 0 for x in total))
        counts = Counter()
        for r in group:
            for rank in r["warm"]["ranks"]:
                counts.update(rank)
        incremental = [r["demand"]["ttft_ms"] - r["warm"]["ttft_ms"] for r in group]
        result[str(wait)] = dict(pairs=len(group), warm_blocks=dict(counts),
                                 prefetch_vs_demand_ms=median(incremental),
                                 prefetch_vs_demand_wins=sum(x > 0 for x in incremental),
                                 gains_vs_recompute=gains)
    return result


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    print(json.dumps(by_wait(json.loads(Path(sys.argv[1]).read_text())), allow_nan=False))
