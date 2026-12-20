"""Four layers of evidence. Keep a completed-log sample separate from paid wall time."""

import math
import statistics
import time


def ratio(n, d, scale=100):
    return round(scale * n / d, 6) if d > 0 else None


def summarize(values):
    if not values:
        return None
    values = sorted(values)
    return dict(
        n=len(values),
        median=round(statistics.median(values), 4),
        p95=round(values[math.ceil(0.95 * len(values)) - 1], 4) if len(values) >= 20 else None,
    )


def cache(n, hits, prompts, cached):
    return dict(
        requests=n,
        hit_requests=hits,
        input_tokens=prompts,
        reused_tokens=cached,
        token_hit_pct=ratio(cached, prompts),
        request_hit_pct=ratio(hits, n),
    )


def economics(seconds, prompts, generated, rate, currency):
    """One whole-group rate. Input tokens already include cache hits."""
    tokens = prompts + generated
    hours = seconds / 3600 if seconds is not None else None
    if hours is None:
        status = "missing_window"
    elif not tokens:
        status = "no_successful_tokens"
    elif rate is None:
        status = "missing_rate"
    else:
        status = "priced"
    cost = hours * rate if hours is not None and rate is not None else None
    return dict(
        status=status,
        currency=currency if rate is not None else None,
        elapsed_s=seconds,
        successful_input_tokens=prompts,
        successful_output_tokens=generated,
        effective_tokens=tokens,
        group_hours_per_million_tokens=ratio(hours, tokens, 1e6) if hours is not None else None,
        group_cost=round(cost, 9) if cost is not None else None,
        cost_per_million_tokens=ratio(cost, tokens, 1e6) if cost is not None else None,
        output_tokens_per_second=ratio(generated, seconds, 1) if seconds else None,
        effective_tokens_per_second=ratio(tokens, seconds, 1) if seconds else None,
    )


def window(db, epoch, ready, rate, currency, now=None):
    """Rolling hour of non-overlapping completion deltas. Skip initial backfill."""
    now = time.time() if now is None else now
    db.execute("""create table if not exists samples(epoch text, ts real primary key,
        mark integer, dt real, prompts integer, generated integer, good integer, total integer)""")
    db.execute("create table if not exists tariff(rate real,currency text)")
    previous = db.execute("select rate,currency from tariff").fetchone()
    if previous != (rate, currency):
        db.execute("delete from samples")
        db.execute("delete from tariff")
        db.execute("insert into tariff values(?,?)", (rate, currency))
    mark = db.execute("select coalesce(max(rowid),0) from events").fetchone()[0]
    last = db.execute("select epoch,ts,mark from samples order by ts desc limit 1").fetchone()
    if not ready or not last or last[0] != epoch or mark < last[2] or not 0 < now - last[1] <= 600:
        db.execute("delete from samples")
        if ready:
            db.execute("insert into samples values(?,?,?,0,0,0,0,0)", (epoch, now, mark))
        return dict(state="warming_up" if ready else "backlog")
    n, known, ok, prompts, generated = db.execute(
        """
        select count(*),count(outcome),sum(valid),sum(n*valid),sum(generated*valid)
        from (select *,case when outcome in ('stop','length') and generated>0 then 1
                else 0 end as valid from events where epoch=? and rowid>?)
        """,
        (epoch, last[2]),
    ).fetchone()
    if n != known or n != mark - last[2]:
        db.execute("delete from samples")
        return dict(state="incomplete")
    db.execute(
        "insert into samples values(?,?,?,?,?,?,?,?)",
        (epoch, now, mark, now - last[1], prompts or 0, generated or 0, ok or 0, n),
    )
    db.execute(
        "delete from samples where ts-dt < ? or ts not in (select ts from samples order by ts desc limit 1800)",
        (now - 3600,),
    )
    seconds, prompts, generated, ok, total = db.execute(
        "select sum(dt), sum(prompts),sum(generated),sum(good),sum(total) from samples"
    ).fetchone()
    return dict(
        state="observed",
        start_unix=round(now - seconds, 3),
        end_unix=round(now, 3),
        completed_requests=total,
        successful_requests=ok,
        **economics(round(seconds, 6), prompts, generated, rate, currency),
    )


def observed(c, usage):
    return dict(
        scope="engine_log",
        L1=cache(
            c["requests"],
            c["requests"] - c["cold_requests"],
            c["prompt_tokens"],
            c["reused_tokens"],
        ),
        L2=dict(
            effective_prefill_saving_pct=None,
            status="unpaired",
            observed_prefill_ms=c["total_prefill_ms"],
            matched_recomputed_tokens=c["matched_recomputed_tokens"],
            by_input_length=c["by_input_length"],
            estimated_opportunity_pct=ratio(c["estimated_candidate_ms"], c["total_prefill_ms"]),
            estimated_break_even_ms_per_request=ratio(
                c["estimated_candidate_ms"], c["requests"], 1
            ),
        ),
        L3=dict(
            **c["engine"],
            client_ttft_ms=None,
            output_tokens_per_second=usage.get("output_tokens_per_second"),
            effective_tokens_per_second=usage.get("effective_tokens_per_second"),
        ),
        L4=dict({"cost_per_million_tokens": None, "group_hours_per_million_tokens": None}, **usage),
    )


def paired(requests, baseline, rate, currency, measured, *, length=10864):
    """Serialized client time minus in-engine decode, never summed across concurrent work."""
    tokens = len(requests) * length
    generated = sum(len(r["ids"]) for r in requests)

    def prefill_ns(rows):
        return sum(r["wall_ns"] - 1000 * r["decode_us"] for r in rows)

    base = prefill_ns(baseline) if measured else None
    candidate = prefill_ns(requests) if measured else None
    seconds = sum(r["wall_ns"] for r in requests) / 1e9 if measured else None
    spend = economics(seconds, tokens, generated, rate, currency)
    ttft = summarize([1000 * r["t_first"] for r in requests])
    tpot = summarize(
        [r["decode_us"] / 1000 / (len(r["ids"]) - 1) for r in requests if len(r["ids"]) > 1]
    )
    return dict(
        scope="serial_fleet_ab",
        quality="matched_outputs_small_sample",
        L1=cache(
            len(requests),
            sum(r["cached"] > 0 for r in requests),
            tokens,
            sum(r["cached"] for r in requests),
        ),
        L2=dict(
            status="paired" if measured else "missing_wall_clock",
            effective_prefill_saving_pct=ratio(base - candidate, base) if measured else None,
            effective_prefill_ms=round(candidate / 1e6, 6) if measured else None,
            control_effective_prefill_ms=round(base / 1e6, 6) if measured else None,
            observed_prefill_ms=sum(r["prefill_us"] for r in requests) / 1000,
        ),
        L3=dict(
            client_ttft_ms=ttft,
            tpot_ms=tpot,
            output_tokens_per_second=spend["output_tokens_per_second"],
            effective_tokens_per_second=spend["effective_tokens_per_second"],
        ),
        L4=spend,
    )
