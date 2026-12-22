"""Bounded, read-only Spark plan forecasts. Never persist session handles or request text."""
import math
import re
import sys
from pathlib import Path
from statistics import median

from .nexus import publish, read

PLAN = re.compile(r"req (\d+) plan: session (\w+)(.*)")
FRONT = re.compile(r"req (\d+) session (\w+): prompt (\d+) \(cached (\d+)\), completion (\d+), (stop|length|tool_calls); ttft ([\d.]+) s,")
RANK = re.compile(r"serve: req (\d+) session (\w+): prompt (\d+), reused (\d+) \((\w+)\), prefill ([\d.]+) ms .*?, (\d+) tokens in .*?, (stop|length);")


def sample(front, rank):
    plans, done, engine = {}, {}, {}
    for line in front:
        if m := PLAN.match(line):
            key = m[1], m[2]
            if key in plans or key in done:
                raise ValueError("repeated plan")
            common = re.search(r"(\d+) ids in common", m[3])
            if common:
                n = int(common[1])
                plans[key] = n if "in place" in m[3] else n // 1024 * 1024
            elif "new:" in m[3]:
                plans[key] = 0
        elif m := FRONT.match(line):
            key = m[1], m[2]
            if key in done:
                raise ValueError("duplicate front")
            done[key] = (int(m[3]), int(m[4]), int(m[5]), m[6], float(m[7])*1000, plans.get(key))
    for line in rank:
        if m := RANK.match(line):
            key = m[1], m[2]
            if key in engine:
                raise ValueError("duplicate rank")
            engine[key] = (int(m[3]), int(m[4]), int(m[7]), m[8], float(m[6]))
    hits, times, prefill, errors = [], [], [], []
    total = 0
    by_id = {i: (sid, row) for (i, sid), row in engine.items()}
    if len(by_id) != len(engine) or len({k[0] for k in done}) != len(done):
        raise ValueError("ambiguous request epoch")
    forward, reverse = {}, {}
    tools = 0
    for (i, sid), (n, q, generated, reason, ttft, predicted) in done.items():
        if i not in by_id:
            continue
        rsid, row = by_id[i]
        if forward.setdefault(sid, rsid) != rsid or reverse.setdefault(rsid, sid) != sid:
            raise ValueError("session mapping changed")
        if row[:3] != (n, q, generated) or not 0 <= q < n:
            continue
        if reason != row[3] and reason != "tool_calls":
            continue
        if not all(math.isfinite(t) and t >= 0 for t in (ttft, row[4])):
            continue
        if predicted is not None:
            errors.append(abs(min(predicted, n-1) - q))
        tools += int(reason == "tool_calls")
        hits.append(q)
        times.append(ttft)
        prefill.append(row[4])
        total += n
    if not hits:
        raise ValueError("no verified joins")
    return dict(mode="shadow", tool_calls=tools, requests=len(hits), front=len(done), rank=len(engine),
                predicted=len(errors), exact=errors.count(0),
                mae_tokens=sum(errors)/len(errors) if errors else None,
                input_tokens=total, cached=sum(hits), hit=100*sum(hits)/total,
                ttft_ms=median(times), p95_ms=sorted(times)[math.ceil(.95*len(times))-1],
                prefill_ms=median(prefill), prefill_total_ms=sum(prefill), paired_saving_pct=None)


def lines(p):
    with p.open("rb") as f:
        if f.seek(0, 2) > 8 << 20:
            raise ValueError("log exceeds snapshot budget")
        f.seek(0)
        for line in f:
            if line.endswith(b"\n"):
                yield line.decode(errors="replace")


def enrich(log, feed):
    src = read(feed)
    report = sample(lines(log.with_name("dsfront.log")), lines(log))
    report["stamp"] = src["generated"]
    publish(feed.with_name("forecast.json"), report)
    for row in src["rows"]:
        if (row["variant"] == "observed" and row["requests"] == report["requests"]
                == report["front"] == report["rank"] and row.get("hit") is not None
                and abs(row["hit"]-report["hit"]) < .00001
                and row.get("prefill") is not None and abs(row["prefill"]-report["prefill_ms"]) < .001):
            row["ttft"] = report["ttft_ms"]
            publish(feed, src)
            break


if __name__ == "__main__":
    enrich(Path(sys.argv[1]), Path(sys.argv[2]))
