"""Read-only, single-model vLLM Prometheus intervals. Never request inference."""
import argparse
import http.client
import json
import math
import os
import re
import time
from pathlib import Path

from .metrics import economics, ratio
from .nexus import publish

KEYS = {"prefix_cache_queries_total", "prefix_cache_hits_total",
        "request_prompt_tokens_sum", "request_generation_tokens_sum",
        "request_prompt_tokens_count", "request_generation_tokens_count",
        "request_prefill_time_seconds_sum", "request_prefill_time_seconds_count",
        "time_to_first_token_seconds_sum", "time_to_first_token_seconds_count"}


def parse(text):
    models = set()
    data = {}
    for line in text.splitlines():
        m = re.fullmatch(r'vllm:(\w+)\{(.*)\}\s+(\S+)', line)
        if not m:
            continue
        key, labels, value = m.groups()
        if key == "prompt_tokens_cached_by_source_total":
            source = re.search(r'source="(device|host|disk|p2p|external_unspecified)"', labels)
            if not source:
                continue
            key = source[1]
        elif key == "request_success_total":
            key = "ok" if re.search(r'finished_reason="(stop|length)"', labels) else "other"
        elif key not in KEYS:
            continue
        model = re.search(r'(?:^|,)\s*model_name="([^"]+)"', labels)
        if not model:
            raise ValueError("missing model label")
        models.add(model[1])
        n = float(value)
        if not math.isfinite(n) or n < 0:
            raise ValueError("counter")
        data[key] = data.get(key, 0) + n
    if len(models) != 1 or "prefix_cache_queries_total" not in data:
        raise ValueError("expected one model")
    return dict(model=models.pop(), at=time.time(), counters=data)


def interval(a, b, rate=None, currency=None):
    seconds = b["at"] - a["at"]
    x, y = a["counters"], b["counters"]
    if (not 10 <= seconds <= 360 or a["model"] != b["model"] or x.keys() != y.keys()
            or any(y[k] < x[k] for k in x)):
        return None
    d = {k: y[k] - x[k] for k in x}
    result = dict(seconds=seconds, counts=d, paired_saving_pct=None, prefetch_verified=None)
    for name in ("time_to_first_token", "request_prefill_time"):
        if name+"_seconds_count" in d and name+"_seconds_sum" in d:
            result[name+"_mean_ms"] = ratio(d[name+"_seconds_sum"], d[name+"_seconds_count"], 1000)
    if "prefix_cache_hits_total" in d:
        result["prefix_hit_pct"] = ratio(d["prefix_cache_hits_total"], d["prefix_cache_queries_total"])
    if (d.get("ok", 0) > 0 and d.get("other", 0) == 0
            and d.get("request_prompt_tokens_count") == d.get("request_generation_tokens_count") == d["ok"]
            and d.get("request_generation_tokens_sum", 0) >= d["ok"] and "request_prompt_tokens_sum" in d):
        result["cost"] = economics(seconds, d["request_prompt_tokens_sum"],
                                   d["request_generation_tokens_sum"], rate, currency)
    return result


def fetch(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        conn.request("GET", "/metrics")
        r = conn.getresponse()
        body = r.read(4194305)
        if r.status != 200 or len(body) > 4194304:
            raise ValueError("metrics unavailable")
        return parse(body.decode())
    finally:
        conn.close()


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("port", type=int)
    p.add_argument("--group-hour", type=float)
    p.add_argument("--currency")
    a = p.parse_args()
    if a.group_hour is not None and not (a.currency and 0 < a.group_hour < math.inf):
        p.error("positive rate and currency required")
    path = Path(f"live-{a.port}.json")
    prev = json.loads(path.read_text()) if path.exists() else {}
    try:
        current = fetch(a.port)
    except (OSError, ValueError, http.client.HTTPException):
        publish(path, dict(status="unavailable", at=time.time()))
        return
    delta = interval(prev["sample"], current, a.group_hour, a.currency) if "sample" in prev else None
    publish(path, dict(status="observed", sample=current, interval=delta,
                       recent=(prev.get("recent", []) + [dict(end=current["at"], **delta)])[-30:]
                       if delta else []))


if __name__ == "__main__":
    main()
