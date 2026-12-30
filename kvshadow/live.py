"""Read-only, single-model vLLM Prometheus intervals. Never request inference."""
import argparse
import hashlib
import http.client
import json
import math
import os
import re
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .metrics import economics, ratio
from .nexus import publish

KEYS = {"prefix_cache_queries_total", "prefix_cache_hits_total",
        "request_prompt_tokens_sum", "request_generation_tokens_sum",
        "request_prompt_tokens_count", "request_generation_tokens_count",
        "request_prefill_time_seconds_sum", "request_prefill_time_seconds_count",
        "time_to_first_token_seconds_sum", "time_to_first_token_seconds_count"}
TRACKED = KEYS | {"prompt_tokens_cached_by_source_total", "request_success_total"}
BILLING = {"ok", "other", "request_prompt_tokens_count", "request_generation_tokens_count",
           "request_prompt_tokens_sum", "request_generation_tokens_sum"}
TOKEN_COUNTS = BILLING - {"ok", "other"}
REASONS = {None: "a", "stop": "s", "length": "l"}
LABEL = re.compile(r'\s*([a-zA-Z_]\w*)\s*=\s*"((?:[^"\\]|\\["\\n])*)"\s*(?:,|$)')
MAX_SERIES = 2048


def parse_labels(text):
    labels = {}
    pos = 0
    while pos < len(text):
        match = LABEL.match(text, pos)
        if not match or match[1] in labels:
            raise ValueError("invalid metric labels")
        labels[match[1]] = json.loads('"' + match[2] + '"')
        pos = match.end()
    return labels


def fingerprint(values):
    encoded = json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def parse(text):
    models = set()
    data = {}
    series = {}
    for line in text.splitlines():
        metric = re.match(r'vllm:(\w+)', line)
        if not metric or metric[1] not in TRACKED:
            continue
        if len(line) > 16384:
            raise ValueError("oversize metric sample")
        m = re.fullmatch(r'vllm:(\w+)\{(.*)\}\s+(\S+)(?:\s+-?\d+)?\s*', line)
        if not m:
            raise ValueError("invalid metric sample")
        key, raw, value = m.groups()
        labels = parse_labels(raw.strip())
        if key == "prompt_tokens_cached_by_source_total":
            source = labels.get("source")
            if source not in ("device", "host", "disk", "p2p", "external_unspecified"):
                continue
            key = source
        elif key == "request_success_total":
            key = "ok" if labels.get("finished_reason") in ("stop", "length") else "other"
        model = labels.get("model_name")
        if not model:
            raise ValueError("missing model label")
        models.add(model)
        n = float(value)
        if not math.isfinite(n) or n < 0 or not math.isfinite(data.get(key, 0) + n):
            raise ValueError("counter")
        if not key.endswith("_seconds_sum"):
            # Prometheus can render an integer in scientific notation. A
            # round trip through binary64 would lose units above 2**53.
            try:
                exact = Decimal(value)
            except InvalidOperation as exc:
                raise ValueError("counter") from exc
            if exact != exact.to_integral_value():
                raise ValueError("fractional counter")
            n = int(exact)
        # Retain only an opaque fingerprint per series. A growing replica can
        # otherwise conceal another replica's counter reset or disappearance.
        identifier = fingerprint([metric[1], labels])
        if identifier in series or len(series) >= MAX_SERIES:
            raise ValueError("duplicate or excessive metric series")
        # Keep a bounded partition code alongside the opaque replica ID.
        # Never store a private or arbitrary finished_reason label.
        partition = ""
        if key in BILLING:
            partition = REASONS.get(labels.pop("finished_reason", None), "x")
        series[identifier] = [n, partition + fingerprint(labels), key]
        data[key] = data.get(key, 0) + n
    if len(models) != 1 or "prefix_cache_queries_total" not in data:
        raise ValueError("expected one model")
    return dict(model=models.pop(), at=time.time(), counters=data, series=series)


def accounted(d):
    ok = d.get("ok", 0)
    return (ok > 0 and d.get("other", 0) == 0
            and d.get("request_prompt_tokens_count") == d.get("request_generation_tokens_count") == ok
            and d.get("request_generation_tokens_sum", 0) >= ok
            and "request_prompt_tokens_sum" in d)


def reconciled(parts):
    # vLLM may report aggregate token histograms and partition successes
    # by reason. Otherwise reconcile each active reason independently.
    aggregate = parts.get("a", {})
    if TOKEN_COUNTS.intersection(aggregate):
        return not any(TOKEN_COUNTS.intersection(row) for reason, row in parts.items()
                       if reason != "a")
    return all(accounted(row) for row in parts.values() if any(row.values()))


def interval(a, b, rate=None, currency=None):
    seconds = b["at"] - a["at"]
    x, y = a["counters"], b["counters"]
    prior, current = a.get("series"), b.get("series")
    if (not 10 <= seconds <= 360 or a["model"] != b["model"] or x.keys() != y.keys()
            or not prior or not current or prior.keys() != current.keys()
            or any(y[k] < x[k] for k in x if not k.endswith("_seconds_sum"))):
        return None
    groups = {}
    billing = {}
    totals = {}
    for identifier, (value, replica, key) in current.items():
        previous, old_replica, old_key = prior[identifier]
        if value < previous or replica != old_replica or key != old_key or key not in x:
            return None
        if not key.endswith("_seconds_sum"):
            # A legacy floating point baseline may already have lost
            # precision. Require one new scrape before using that interval.
            if any(isinstance(v, float) and v >= 2**53 for v in (value, previous)):
                return None
            previous, value = int(previous), int(value)
            old, new = totals.get(key, (0, 0))
            totals[key] = old + previous, new + value
        delta = value - previous
        if key in BILLING:
            if len(replica) != 65 or replica[0] not in "aslx":
                return None  # Rewarm a baseline without reason partitions.
            reason, replica = replica[0], replica[1:]
            part = billing.setdefault(replica, {}).setdefault(reason, {})
            part[key] = part.get(key, 0) + delta
        group = groups.setdefault(replica, {})
        group[key] = group.get(key, 0) + delta
    # Difference per series first, including latency sums. Preserve exact
    # integers for token billing, hit ratios and source-attributed reads.
    d = {k: (math.fsum if k.endswith("_seconds_sum") else sum)(
        g.get(k, 0) for g in groups.values()) for k in x}
    consistent = all(totals.get(k) == (x[k], y[k]) for k in x if not k.endswith("_seconds_sum"))
    if any(g.get("prefix_cache_hits_total", 0) > g.get("prefix_cache_queries_total", 0)
           for g in groups.values()):
        return None
    result = dict(seconds=seconds, counts=d, paired_saving_pct=None, prefetch_verified=None)
    for name in ("time_to_first_token", "request_prefill_time"):
        count, total = name+"_seconds_count", name+"_seconds_sum"
        samples = [g for g in groups.values() if count in g or total in g]
        # A replica can omit the *entire* histogram. Do not present the
        # remaining subset as the mean for all active replicas.
        if (samples and all(count in g and total in g and (g[count] or not g[total])
                            for g in samples)
                and all(not g.get("ok") or g.get(count) for g in groups.values())):
            result[name+"_mean_ms"] = ratio(d[total], d[count], 1000)
    if "prefix_cache_hits_total" in d and all(
            "prefix_cache_hits_total" in g or not g.get("prefix_cache_queries_total")
            for g in groups.values()):
        result["prefix_hit_pct"] = ratio(d["prefix_cache_hits_total"], d["prefix_cache_queries_total"])
    if consistent and accounted(d) and all(
            accounted(groups[replica]) and reconciled(parts)
            for replica, parts in billing.items() if any(groups[replica].get(k) for k in BILLING)):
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
    p.add_argument("--previous", type=Path, help="read last snapshot separately from output")
    a = p.parse_args()
    if a.group_hour is not None and not (a.currency and 0 < a.group_hour < math.inf):
        p.error("positive rate and currency required")
    path = Path(f"live-{a.port}.json")
    prior = a.previous or path
    prev = json.loads(prior.read_text()) if prior.exists() else {}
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
