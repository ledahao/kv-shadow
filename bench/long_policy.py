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
