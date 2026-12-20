"""Bound repeated work by matched prefixes and actual reused lengths."""

from collections import Counter

from .metrics import ratio, summarize


def prefill_cost(db, epoch, step=1024, rate=None):
    if step <= 0 or (rate is not None and rate < 0):
        raise ValueError("Invalid cost configuration")
    count = tokens = reused = cold_tokens = unknown = excess = 0
    cold_ms = total_ms = repeat_ms = affected_ms = 0.0
    reasons = Counter()
    sources = Counter()
    snapshots = 0
    cold_count = 0
    first, per_token = [], []
    good_input = good_output = 0
    outcomes = Counter()
    positions = Counter()
    buckets = {}

    sweep = {
        stride: dict(requests=0, tokens=0, estimated_ms=0.0, max_chunk=8 * stride)
        for stride in sorted({256, 512, 1024, 2048, step})
    }
    query = """select n,q,p,kind,ms,sn,generated,decode_ms,outcome from events where epoch=? order by i desc limit 50000"""
    for n, q, p, kind, ms, sn, output, decode, outcome in db.execute(query, (epoch,)):
        count += 1
        band = (
            "lt8k"
            if n < 8192
            else "8k_32k"
            if n < 32768
            else "32k_128k"
            if n < 131072
            else "ge128k"
        )
        bucket = buckets.setdefault(
            band,
            dict(
                requests=0,
                prompt_tokens=0,
                reused_tokens=0,
                prefill_ms=0.0,
                candidate_tokens=0,
                estimated_ms=0.0,
            ),
        )
        bucket["requests"] += 1
        bucket["prompt_tokens"] += n
        bucket["reused_tokens"] += q
        bucket["prefill_ms"] += ms
        outcomes[outcome or "unknown"] += 1
        if outcome in ("stop", "length") and output:
            good_input += n
            good_output += output
            first.append(ms)
            if output > 1:
                per_token.append(decode / (output - 1))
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
                    bucket["candidate_tokens"] += additional
                    bucket["estimated_ms"] += ms * additional / (n - q)
    for row in sweep.values():
        row["estimated_ms"] = round(row["estimated_ms"], 2)
    chosen = sweep[step]
    eligible_ms = chosen["estimated_ms"]
    for bucket in buckets.values():
        bucket["prefill_ms"] = round(bucket["prefill_ms"], 2)
        bucket["estimated_ms"] = round(bucket["estimated_ms"], 2)
        bucket["estimated_share_pct"] = ratio(bucket["estimated_ms"], eligible_ms)
        bucket["token_hit_pct"] = ratio(bucket["reused_tokens"], bucket["prompt_tokens"])
    return dict(
        by_input_length=buckets,
        requests=count,
        engine=dict(
            outcomes=dict(outcomes),
            successful_input_tokens=good_input,
            successful_output_tokens=good_output,
            successful_requests=len(first),
            engine_prefill_ms=summarize(first),
            active_tpot_ms=summarize(per_token),
        ),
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
