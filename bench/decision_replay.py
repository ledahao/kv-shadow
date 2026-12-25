"""Time-ordered holdout over guarded measurements. No GPU or inference traffic."""
import json
import sys
from pathlib import Path
from statistics import median

from bench.tier_stream import validate_stream
from kvshadow.decision import choose
from kvshadow.wire import parse


def replay(data):
    validate_stream(data)
    rows = data["rows"]
    history = {}
    test = []
    for i,row in enumerate(rows):
        n = row["target"]
        cold, demand, warm = (row[a] for a in ("cold","demand","warm"))
        if i < 6:
            history.setdefault(n,[]).append([arm["ttft_ms"] for arm in (cold,demand,warm)])
            continue
        if len(history.get(n,[])) != 2:
            raise ValueError("insufficient calibration")
        base, disk, restored = map(median,zip(*history[n]))
        slope = base/(n+4)
        choice = choose(n+4,n,0,slope, wait_ms=row["wait"],read_ms=max(0,disk-restored),
                        install_ms=max(0,restored-4*slope), probability=1,
                        overhead_ms=0,miss_penalty_ms=0)
        selected = warm if choice["action"]=="prefetch" else cold
        test.append((choice["action"],selected["ttft_ms"],cold["ttft_ms"],warm["ttft_ms"]))
    return dict(tp=data["tp"],holdout=len(test), prefetch=sum(a=="prefetch" for a,*_ in test),
                selected_ms=median(x for _,x,_,_ in test),
                vs_always_prefetch_ms=median(w-x for _,x,_,w in test),
                vs_recompute_ms=median(c-x for _,x,c,_ in test))


if __name__=="__main__":
    print(json.dumps(replay(parse(Path(sys.argv[1]).read_bytes())),allow_nan=False))
