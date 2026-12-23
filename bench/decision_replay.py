"""Time-ordered holdout over guarded measurements. No GPU or inference traffic."""
import json
import sys
from pathlib import Path
from statistics import median

from bench.tier_stream import report
from kvshadow.decision import choose


def replay(data):
    if data["protocol"] != "block-stream-v4" or data["tp"] not in (1,8):
        raise ValueError("incompatible trial")
    rows = data["rows"]
    report(rows)
    history = {}
    test = []
    for i,row in enumerate(rows):
        n = row["target"]
        cold, demand, warm = (row[a] for a in ("cold","demand","warm"))
        if n not in (288,496,512) or any(
            arm["input_tokens"] != n+4 or arm["cached"] != cached
            for arm,cached in ((cold,0),(demand,n),(warm,n))
        ):
            raise ValueError("unpaired")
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
    print(json.dumps(replay(json.loads(Path(sys.argv[1]).read_text())),allow_nan=False))
