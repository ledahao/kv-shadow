"""Bound repeated work by matched prefixes and actual reused lengths."""

from collections import Counter


def prefill_cost(db, epoch, step=1024, rate=None):
    if step <= 0 or (rate is not None and rate < 0):
        raise ValueError("Invalid cost configuration")
    count = tokens = reused = cold_tokens = unknown = excess = 0
    cold_ms = total_ms = repeat_ms = affected_ms = 0.0
    reasons = Counter()
    sources = Counter()
    snapshots = 0
    cold_count = 0
    positions = Counter()
    sweep = {
        stride: dict(requests=0, tokens=0, estimated_ms=0.0, max_chunk=8 * stride)
        for stride in sorted({256, 512, 1024, 2048, step})
    }
    query = """select n,q,p,kind,ms,sn from events where epoch=? order by i desc limit 50000"""
    for n, q, p, kind, ms, sn in db.execute(query, (epoch,)):
        count += 1
        sources[kind] += 1
        snapshots += int(sn > 0)
        tokens += n
        reused += q
        total_ms += ms
        if not q:
            cold_count += 1
            cold_ms += ms
            cold_tokens += n
        if not p and kind in ("unknown", "absent", "no_base", "other"):
            unknown += 1
        repeated = max(0, min(p, n) - q)
        if not repeated or n <= q:
            continue
        excess += repeated
        affected_ms += ms
        repeat_ms += ms * repeated / (n - q)
        reasons[kind] += repeated
        for stride, row in sweep.items():
            point = max(0, min(n - 128, p) // stride * stride)
            additional = max(0, point - q)
            if additional:
                row["requests"] += 1
                row["tokens"] += additional
                row["estimated_ms"] += ms * additional / (n - q)
                if stride == step:
                    positions[point] += 1
    for row in sweep.values():
        row["estimated_ms"] = round(row["estimated_ms"], 2)
    chosen = sweep[step]
    eligible_ms = chosen["estimated_ms"]
    return dict(
        requests=count,
        prompt_tokens=tokens,
        reused_tokens=reused,
        computed_tokens=tokens - reused,
        cold_tokens=cold_tokens,
        cold_requests=cold_count,
        snapshots_nonzero=snapshots,
        sources=dict(sources),
        total_prefill_ms=round(total_ms, 2),
        cold_prefill_ms=round(cold_ms, 2),
        unknown_prefix_requests=unknown,
        matched_recomputed_tokens=excess,
        repeated_by_kind=dict(reasons),
        affected_request_prefill_ms=round(affected_ms, 2),
        estimated_repeat_ms=round(repeat_ms, 2),
        step=step,
        sweep=sweep,
        candidate_requests=chosen["requests"],
        candidate_tokens=chosen["tokens"],
        top_anchors=positions.most_common(4),
        estimated_candidate_ms=round(eligible_ms, 2),
        group_cost_per_hour=rate,
        estimated_candidate_cost=None if rate is None else round(rate * eligible_ms / 3600000, 6),
    )
