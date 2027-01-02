"""Measured serial comparisons. No hit-rate or model-based extrapolation."""
import math
import re

from .hints import MAX_WAIT_MS, digest
from .metrics import economics, ratio, summarize
from .vllm_events import prefill_counts


def validate(value):
    if not value:
        raise ValueError("incomplete or incompatible comparison")


def amount(n, positive=False):
    validate(type(n) in (int, float) and 0 <= n <= 1e15 and (not positive or n > 0))
    return n


def distribution(values):
    if not values:
        return None
    return dict(summarize(values), p99=round(sorted(values)[math.ceil(.99*len(values))-1], 4)
                if len(values) >= 100 else None)


def tool_budget(row, evidence):
    # Both the relative timeline and raw clock echoes are bound by the
    # same tool window, including legacy receipts with no deadline.
    if evidence is None:
        return MAX_WAIT_MS
    wait = amount(evidence.get("tool_remaining_ms", row.get("tool_remaining_ms", MAX_WAIT_MS)),
                  positive=True)
    validate(wait <= MAX_WAIT_MS)
    if "tool_remaining_ms" in row:
        validate(amount(row["tool_remaining_ms"]) == wait)
    return wait


def check_clock(row, evidence, request, origin, wait):
    """Optional monotonic echoes corroborate a window, never fill a missing timestamp."""
    observed = {}
    for record in (row, evidence):
        if record is None:
            continue
        for field in ("submit", "ready", "deadline", "request"):
            key = field + "_mono"
            if key not in record:
                continue
            seconds = record[key]
            relative = request if field == "request" else (evidence or {}).get(field + "_ms")
            if seconds is None:
                validate(relative is None)
                continue
            offset = amount(seconds) * 1000 - amount(relative)
            validate(observed.setdefault(field, seconds) == seconds)
            if origin is None:
                origin = offset
            validate(abs(offset - origin) <= .001)
    # Rounding tolerance for the window origin must not turn simultaneous
    # or late readiness into a completed prefetch before the request.
    if observed:
        submit, ready = observed.get("submit"), observed.get("ready")
        deadline, start = observed.get("deadline"), observed.get("request")
        if submit is not None:
            bound = submit + wait / 1000
            validate((ready is None or submit <= ready < bound) and (start is None or submit <= start)
                     and (deadline is None or submit < deadline <= bound))
        if ready is not None:
            validate(deadline is None or ready < deadline)
            if start is not None and evidence.get("consumed_ticket") is not None:
                validate(ready < start)
    return origin


def request_time(row, evidence, earliest, end):
    """All arms use the same serial timeline, including rows without prefetch."""
    start = row.get("request_ms")
    nested = evidence.get("request_ms") if evidence is not None else None
    for t in (start, nested):
        if t is not None:
            validate(amount(t) + .001 >= earliest and t + row["wall_ms"] <= end + .001)
    validate(start is None or nested is None or start == nested)
    return start if start is not None else nested


def verify_echoes(record, owner, fields):
    for field in fields:
        if field in record:
            value = owner.get(field)
            validate(type(record[field]) is type(value) and record[field] == value)


def verify_window(record, arm, data):
    # The request and its ticket may repeat window fields, never override
    # the run that is being priced. Receipt source denotes the engine.
    verify_echoes(record, data, ("currency", "concurrency"))
    verify_echoes(record, arm, ("mode", "elapsed_s", "group_hour", "extra_cost"))


def receipt(arm, row, evidence, success, cached, request, end, wait):
    """Return (consumed, resolved). Missing evidence is unknown."""
    verify_echoes(evidence, arm, ("generation", "group", "workload", "storage_generation", "epoch"))
    if "epoch" in evidence:
        validate("epoch" in arm)
    if "cache_source" in evidence:
        validate(evidence["cache_source"] == "engine" and cached is not None)
    if "storage_generation" in evidence:
        validate(digest(evidence["storage_generation"]))
    verify_echoes(evidence, row, ("pair", "input_tokens", "cached_tokens",
                                  "finish", "output_tokens", "output_digest", "scope",
                                  "ttft_ms", "decode_ms", "wall_ms"))
    if "scope" in evidence:
        validate(digest(evidence["scope"]))
    submit, ready = evidence.get("submit_ms"), evidence.get("ready_ms")
    for t in (submit, ready):
        if t is not None:
            validate(amount(t) <= end + .001)
    if submit is not None:
        # Even legacy receipts without an explicit deadline cannot have
        # been acknowledged at or after the transport's maximum lifetime.
        validate((ready is None or 0 <= ready - submit < wait)
                 and (request is None or submit <= request))
    if "deadline_ms" in evidence:
        # Same monotonic origin as submit_ms. The tool can return before
        # or after its estimate, but the engine never acknowledges at expiry.
        deadline = amount(evidence["deadline_ms"])
        validate(submit is not None and 0 < deadline - submit <= wait
                 and (ready is None or ready < deadline))
    if "ready" in evidence:
        validate(evidence["ready"] is (ready is not None))
    changed = evidence.get("prefix_changed", False)
    validate(type(changed) is bool)
    # A tool result can replace the original prefix with a shorter prompt.
    # Its predicted interval belongs to the earlier control request, never
    # to the engine's consumed slice. Keep the window and bill that work.
    limit = 131072 if changed else min(131072, row["input_tokens"] - 1)
    layout = evidence.get("layout_id")
    if "layout_id" in evidence:
        validate(digest(layout))
        if "layout_id" in arm:
            validate(layout == arm["layout_id"])
    identity = evidence.get("input_digest")
    validate(identity is None or identity == row["input_digest"])
    pending = evidence.get("pending_to_ready")
    validate(pending is None or type(pending) is bool)
    validate(pending is not True or ready is not None)
    tokens = evidence.get("tokens")
    validate(tokens is None or (type(tokens) is int and 0 <= tokens <= limit))
    if changed:
        validate(tokens in (None, 0))
    matched = evidence.get("matched_tokens")
    if "matched_tokens" in evidence:
        # Optional echo of the control decision. The engine still needs
        # the final token, and a warm slice fits inside the predicted hit.
        validate(type(matched) is int and 0 < matched <= limit
                 and (tokens is None or tokens <= matched))
    if "consumed_tokens" in evidence:
        validate(type(evidence["consumed_tokens"]) is type(tokens)
                 and evidence["consumed_tokens"] == tokens)
    if "warm_offset" in evidence or "warm_tokens" in evidence:
        offset, count = evidence.get("warm_offset"), evidence.get("warm_tokens")
        validate(type(offset) is int and type(count) is int
                 and offset >= 0 and count > 0 and offset + count <= limit
                 and (matched is None or offset + count <= matched))
        if evidence.get("consumed_ticket") is not None:
            validate(tokens == count and cached is not None and offset + count <= cached)
    trusted = (success and evidence.get("source") == "engine" and identity is not None
               and cached is not None and submit is not None and request is not None)
    consumed = evidence.get("consumed")
    validate(consumed is None or type(consumed) is bool)
    if evidence.get("consumed_ticket") is not None:
        validate(trusted and not changed and evidence.get("consumed", True) is True
                 and evidence["consumed_ticket"] == evidence["ticket"]
                 and evidence.get("pending_to_ready") is True and ready is not None
                 and ready < request and tokens is not None and 0 < tokens <= cached)
        # Mirror control.feedback for multi-group reads. A short warmed
        # slice does not prove reuse at the common end of all groups.
        if layout is not None or "layout_id" in arm:
            if matched is None:
                return 0, 0
            validate(matched <= cached)
        return 1, 1
    validate(consumed is not True and (consumed is not False or (tokens == 0 and not changed)))
    return 0, int(trusted and not changed and tokens == 0
                  and evidence.get("consumed", False) is False)


def placement(*records):
    # An omitted echo is unknown. Explicit claims for one request must agree.
    result = {}
    for record in records:
        for field in ("backend", "rank_count"):
            if field not in record:
                continue
            value = record[field]
            if field == "backend":
                validate(isinstance(value, str) and re.fullmatch(r"[\w.-]{1,96}", value))
            else:
                validate(type(value) is int and 0 < value <= 4096)
            validate(result.setdefault(field, value) == value)
    return result


def measure(arm, data, currency, slo, tickets):
    """Index one serial window. Tickets cannot be reused in any arm."""
    verify_echoes(arm, data, ("currency", "source", "concurrency"))
    validate(arm["mode"] in ("recompute", "demand", "prefetch", "adaptive")
             and arm["workload"] == data["workload"] and arm["generation"] == data["generation"]
             and digest(arm["group"]))
    if "layout_id" in arm:
        validate(digest(arm["layout_id"]))
    if "storage_generation" in arm:
        validate(digest(arm["storage_generation"]))
    if "epoch" in arm:
        validate(isinstance(arm["epoch"], str) and 0 < len(arm["epoch"]) <= 96)
    rate = arm.get("group_hour")
    if rate is not None:
        amount(rate, True)
        validate(currency)
    seconds = amount(arm["elapsed_s"], True)
    window_cost = arm.get("extra_cost")
    if window_cost is not None:
        amount(window_cost)
        validate(currency)
    series = arm["requests"]
    validate(isinstance(series, list) and 0 < len(series) <= 4096)
    indexed = {}
    placements = {}
    ttft, prefill, tpot, external = [], [], [], []
    tool_counts = {}
    compliant = 0
    prompts = outputs = consumed = dispatched = resolved = 0
    earliest_start = 0
    last_submit = 0
    origin = None
    known = reused = covered = 0
    receipt_layout = arm.get("layout_id")
    for row in series:
        verify_window(row, arm, data)
        # Row source can identify the window or the engine supplying it.
        # Synthetic measurements cannot be relabelled as business traffic.
        validate(row.get("source", data["source"]) in ("engine", data["source"]))
        verify_echoes(row, arm, ("generation", "group", "workload", "layout_id", "storage_generation",
                                 "epoch"))
        if "epoch" in row:
            validate("epoch" in arm)
        if "layout_id" in row:
            validate(digest(row["layout_id"]))
        if "storage_generation" in row:
            validate(digest(row["storage_generation"]))
        if "scope" in row:
            validate(digest(row["scope"]))
        key = row["pair"]
        validate(digest(key) and key not in indexed and digest(row["input_digest"]))
        indexed[key] = row
        n, out = row["input_tokens"], row["output_tokens"]
        validate(type(n) is int and 0 < n <= 10**7 and type(out) is int and 0 <= out <= 10**7)
        wall = amount(row["wall_ms"], True)
        cached = None
        success = row["finish"] in ("stop", "length") and out > 0
        if success:
            validate(digest(row["output_digest"]))
            first = amount(row["ttft_ms"], True)
            decode = amount(row["decode_ms"])
            validate(first + decode <= wall + .001 and wall > decode)
            ttft.append(first)
            prefill.append(wall - decode)
            # A single token has no interval from first to last. Charging
            # decode here would manufacture synchronous Prefill savings.
            validate(decode == 0 if out == 1 else decode > 0)
            if out > 1:
                tpot.append(decode / (out - 1))
                if slo and first <= slo["ttft_ms"] and tpot[-1] <= slo["tpot_ms"]:
                    compliant += 1
            prompts += n
            outputs += out
            cached = row.get("cached_tokens")
            if cached is not None:
                validate(row.get("cache_source", "engine") == "engine")
                validate(type(cached) is int and 0 <= cached <= n)
                validate(arm["mode"] != "recompute" or cached == 0)
                known += 1
                covered += n
                reused += cached
        evidence = row.get("prefetch")
        if evidence is not None:
            validate(isinstance(evidence, dict))
            verify_window(evidence, arm, data)
        else:
            # Demand, recompute and adaptive skips must not conceal a
            # dispatch. Explicit neutral values are valid, never evidence.
            for field in ("submitted", "ready", "pending_to_ready", "consumed"):
                validate(row.get(field) is None or row[field] is False)
            for field in ("consumed_tokens", "warm_offset", "warm_tokens"):
                validate(row.get(field) is None or (type(row[field]) is int and row[field] == 0))
            for field in ("submit_ms", "ready_ms", "deadline_ms", "consumed_ticket"):
                validate(row.get(field) is None)
        placements[key] = placement(arm, row, evidence or {})
        if "ticket" in row:
            validate(evidence is not None and digest(row["ticket"])
                     and row["ticket"] == evidence["ticket"])
        request = request_time(row, evidence, earliest_start, seconds * 1000)
        wait = tool_budget(row, evidence)
        origin = check_clock(row, evidence, request, origin, wait)
        if request is not None:
            earliest_start = max(earliest_start, request)
        if evidence is not None:
            validate(arm["mode"] in ("prefetch", "adaptive") and digest(evidence["ticket"])
                     and evidence["ticket"] not in tickets and evidence["submitted"] is True)
            tickets.add(evidence["ticket"])
            dispatched += 1
            used, known_result = receipt(arm, row, evidence, success, cached, request, seconds * 1000, wait)
            # Compare engine echoes against the independently resolved
            # result. A request field cannot fill in absent ticket data.
            verify_echoes(row, evidence, ("submitted", "consumed_ticket", "pending_to_ready",
                                          "submit_ms", "ready_ms", "deadline_ms",
                                          "warm_offset", "warm_tokens", "matched_tokens"))
            observed = dict(consumed_tokens=evidence.get("tokens"),
                            consumed=bool(used) if known_result else None,
                            prefix_changed=evidence.get("prefix_changed", False),
                            ready=evidence.get("ready_ms") is not None)
            verify_echoes(row, observed, observed)
            submit = evidence.get("submit_ms")
            if submit is not None:
                validate(submit >= last_submit)
                last_submit = submit
            # A missing request timestamp cannot establish consumption, but
            # the foreground request still cannot precede its own dispatch.
            if request is None and submit is not None:
                earliest_start = max(earliest_start, submit)
            if "layout_id" in evidence:
                validate(receipt_layout is None or evidence["layout_id"] == receipt_layout)
                receipt_layout = evidence["layout_id"]
            consumed += used
            resolved += known_result
        if success:
            proof = evidence or {}
            claimed = proof.get("consumed_ticket") is not None
            hits, tools = prefill_counts(n, cached, row, proof, output=out,
                                         consumed=proof.get("tokens") if claimed else None,
                                         offset=proof.get("warm_offset") if claimed else None)
            external.append(hits)
            if tools is not None:
                tool_counts[key] = tools
        # A serial arm must accommodate uninstrumented requests before,
        # between and after every timestamped request in the given order.
        earliest_start += wall
    validate(earliest_start <= seconds * 1000 + .001 * len(series))
    cost = economics(seconds, prompts, outputs, rate, currency)
    if rate is not None and window_cost is not None and prompts + outputs:
        cost["all_in_per_million"] = ratio(seconds * rate / 3600 + window_cost,
                                           prompts + outputs, 1e6)
    else:
        cost["all_in_per_million"] = None
    metrics = dict(mode=arm["mode"], requests=len(series), successful=len(ttft),
                   success_pct=ratio(len(ttft), len(series)),
                   slo_rps=ratio(compliant, seconds, 1) if slo and len(tpot) == len(ttft) else None,
                   ttft_ms=distribution(ttft), tpot_ms=distribution(tpot),
                   synchronous_prefill_ms=sum(prefill),
                   cache_coverage_pct=ratio(known, len(ttft)), token_hit_pct=ratio(reused, covered),
                   submitted=dispatched, consumed=consumed, resolved=resolved,
                   unresolved=dispatched - resolved, resolution_pct=ratio(resolved, dispatched),
                   consumption_pct=ratio(consumed, resolved), cost=cost)
    return metrics, indexed, external, tool_counts, placements


def report(data):
    # Each window is a whole replica group, including idle and failed work.
    # Timed per-request pairs are a separate measure of foreground service.
    source = data["source"]
    validate(source in ("synthetic", "isolated", "business")
             and type(data["concurrency"]) is int and data["concurrency"] == 1
             and digest(data["workload"]) and digest(data["generation"]))
    currency = data.get("currency")
    validate(currency is None or re.fullmatch("[A-Z]{3}", currency))
    slo = data.get("slo")
    if slo is not None:
        validate(isinstance(slo, dict) and slo.keys() == {"ttft_ms", "tpot_ms"})
        amount(slo["ttft_ms"], True)
        amount(slo["tpot_ms"], True)
    triple = "recompute" in data
    if triple:
        validate(data["recompute"]["mode"] == "recompute" and data["baseline"]["mode"] == "demand"
                 and data["candidate"]["mode"] in ("prefetch", "adaptive"))
    arms, rows, external, tools, tickets = {}, {}, {}, {}, set()
    placements = {}
    names = ("recompute", "baseline", "candidate") if triple else ("baseline", "candidate")
    for name in names:
        arm = data[name]
        (arms[name], rows[name], external[name], tools[name],
         placements[name]) = measure(arm, data, currency, slo, tickets)
    # Validate all arms together. A third arm with different outputs or missing
    # cache evidence must never leave a favorable comparison in the report.
    left = rows["baseline"]
    others = [v for k, v in rows.items() if k != "baseline"]
    reason = None
    if any(data[k]["group"] != data["baseline"]["group"] for k in arms):
        reason = "different_replica_group"
    elif any(data[k].get("storage_generation") != data["baseline"].get("storage_generation")
             for k in arms):
        reason = "different_storage_generation"
    elif any(data[k].get("epoch") != data["baseline"].get("epoch") for k in arms):
        reason = "different_engine_epoch"
    elif any(data[k].get("layout_id") != data["baseline"].get("layout_id") for k in arms):
        reason = "different_cache_layout"
    elif any(list(left) != list(right) or any(
            left[k]["input_digest"] != right[k]["input_digest"]
            or left[k]["input_tokens"] != right[k]["input_tokens"] for k in left)
            for right in others):
        reason = "unpaired_workload"
    elif any(len({p[k][field] for p in placements.values() if field in p[k]}) > 1
             for k in left for field in ("backend", "rank_count")):
        reason = "different_engine_placement"
    elif any(left[k].get("scope") != right[k].get("scope") for right in others for k in left):
        reason = "different_request_scope"
    elif any(v["successful"] != v["requests"] for v in arms.values()):
        reason = "failed_requests"
    elif any(len({counts[k] for counts in tools.values() if k in counts}) > 1 for k in left):
        # Optional counters can originate in the ticket or the request.
        # Even when the baseline omits them, the other two must agree.
        reason = "different_tool_output_tokens"
    elif any(any(left[k][f] != right[k][f] for f in ("output_digest", "output_tokens", "finish"))
             for right in others for k in left):
        reason = "output_mismatch"
    elif arms["baseline"]["mode"] == arms["candidate"]["mode"]:
        reason = "same_mode"
    elif any(v["cache_coverage_pct"] != 100 for v in arms.values()
             if triple or v["mode"] == "recompute"):
        reason = "missing_cache_evidence"
    paired = reason is None
    result = dict(schema="kv-shadow.benefit.v2" if triple else "kv-shadow.benefit.v1",
                  source=source, arms=arms, generation=data["generation"], workload=data["workload"],
                  slo=slo, paired=paired, excluded_reason=reason)

    def compare(x, y):
        # A device hit and a connector hit can have identical cached_tokens
        # yet very different costs. Never attribute a shift in that mix to
        # prefetch alone. Keep historical pairs without any split usable.
        same_split = None
        if paired and any(v is not None for name in (x, y) for v in external[name]):
            same_split = (None not in external[x] and external[x] == external[y]
                          and all(rows[x][k].get("cached_tokens") == rows[y][k].get("cached_tokens")
                                  for k in rows[x]))
        return comparison(data[x], data[y], arms[x], arms[y], rows[x], rows[y], paired, source,
                          same_split)

    incremental = compare("baseline", "candidate")
    if not triple:
        return dict(result, **incremental)
    overall = compare("recompute", "candidate")
    result["comparisons"] = dict(recompute_to_demand=compare("recompute", "baseline"),
                                 demand_to_candidate=incremental, recompute_to_candidate=overall)

    def beats_both(key):
        values = [c[key] for c in (incremental, overall)]
        return None if None in values else min(values) > 0

    result["candidate_beats_both"] = dict(
        median_ttft=all(c["paired_ttft_delta_ms"]["median"] > 0
                        for c in (incremental, overall)) if paired else None,
        effective_prefill=beats_both("effective_prefill_saving_pct"),
        cost=beats_both("cost_saving_pct") if incremental["same_rate"] and overall["same_rate"] else None)
    return result


def comparison(control, variant, a, b, left, right, paired, source, same_split):
    # Paired arms have equal successful token counts. Compare unrounded
    # window costs to preserve very small differences.
    def total(arm):
        if arm.get("group_hour") is not None and arm.get("extra_cost") is not None:
            return arm["elapsed_s"] * arm["group_hour"] / 3600 + arm["extra_cost"]

    base, alt = total(control), total(variant)
    rates = control.get("group_hour"), variant.get("group_hour")
    same_rate = None if None in rates else rates[0] == rates[1]
    priced = paired and base is not None and alt is not None
    saved = None
    if paired and (same_rate or rates == (None, None)):
        saved = ratio(a["synchronous_prefill_ms"] - b["synchronous_prefill_ms"],
                      a["synchronous_prefill_ms"])
    return dict(same_rate=same_rate, same_cache_split=same_split,
                paired_ttft_delta_ms=summarize(
                    [left[k]["ttft_ms"] - right[k]["ttft_ms"] for k in left]) if paired else None,
                effective_prefill_saving_pct=saved,
                cost_saving_pct=ratio(base - alt, base) if priced else None,
                cost_saved_per_million=ratio(base - alt, a["cost"]["effective_tokens"], 1e6)
                if priced else None,
                prefetch_attributable=paired and a["mode"] == "demand" and b["mode"] == "prefetch"
                and same_split is not False
                and b["consumed"] == b["requests"] and source != "synthetic"
                and ("layout_id" in variant or all("layout_id" not in r["prefetch"]
                                                    for r in right.values()))
                and all(left[k].get("cached_tokens") == right[k]["cached_tokens"] for k in left))
