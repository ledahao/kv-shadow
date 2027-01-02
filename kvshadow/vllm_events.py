"""vLLM 208c583 sidecar adapter. Pass only trusted KV events. No token ids forwarded."""


def key(h):
    return "b:" + h.hex() if isinstance(h, bytes) else "i:" + str(h)


def events(e, scope, groups):
    kind = type(e).__name__
    if kind == "AllBlocksCleared":
        for group, size in groups.items():
            yield dict(scope, op="clear", group=str(group), block_size=size)
        return
    if kind not in ("BlockStored", "BlockRemoved"):
        raise ValueError(kind)
    g = getattr(e, "group_idx", None)
    if g is None and len(groups) == 1:
        g = next(iter(groups))
    if g not in groups or getattr(e, "block_size", groups[g]) != groups[g]:
        raise ValueError("cache group")
    p = getattr(e, "parent_block_hash", None)
    yield dict(
        scope,
        op="store" if kind == "BlockStored" else "drop",
        hashes=list(map(key, e.block_hashes)),
        parent="" if p is None else key(p),
        group=str(g),
        block_size=groups[g],
    )


def send(event, path="run/metadata.sock"):
    import json
    import socket

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
        c.settimeout(2)
        c.connect(path)
        c.sendall(json.dumps(event).encode() + b"\n")
        return json.loads(c.makefile("rb").readline())["shadow_tokens"]


def native_hash(value):
    if not isinstance(value, bytes) or len(value) != 32:
        raise ValueError("full 32-byte native hashes required")
    return value.hex()


def check_usage(usage, count, cached, output, *, corroboration=None):
    """Reconcile an optional single-turn API echo, never derive a hit from it."""
    if not isinstance(usage, dict):
        raise ValueError("invalid usage")
    chat = any(k in usage for k in ("prompt_tokens", "completion_tokens", "prompt_tokens_details",
                                    "completion_tokens_details"))
    responses = any(k in usage for k in ("input_tokens", "output_tokens", "input_tokens_details",
                                         "output_tokens_details"))
    if chat == responses:
        raise ValueError("ambiguous usage fields")
    prompt, completion = ("prompt_tokens", "completion_tokens") if chat else ("input_tokens", "output_tokens")
    if type(usage.get(prompt)) is not int or usage[prompt] != count:
        raise ValueError("inconsistent usage prompt")
    generated = usage.get(completion)
    if generated is not None and (type(generated) is not int or generated < 0
                                  or output is not None and generated != output):
        raise ValueError("inconsistent usage output")
    n = output if generated is None else generated
    bound = n
    if "total_tokens" in usage:
        total = usage["total_tokens"]
        if type(total) is not int or total < count or n is not None and total != count + n:
            raise ValueError("inconsistent usage total")
        if bound is None:
            bound = total - count
    generated_details = usage.get(completion + "_details")
    if generated_details is not None:
        if not isinstance(generated_details, dict):
            raise ValueError("invalid output token details")
        reasoning = generated_details.get("reasoning_tokens")
        if reasoning is not None and (type(reasoning) is not int or reasoning < 0
                                      or bound is not None and reasoning > bound):
            raise ValueError("inconsistent reasoning token count")
        if (reasoning is not None and corroboration is not None
                and corroboration.setdefault("reasoning_tokens", reasoning) != reasoning):
            raise ValueError("conflicting reasoning token receipts")
    details = usage.get(prompt + "_details")
    if details is not None:
        if not isinstance(details, dict):
            raise ValueError("invalid prompt token details")
        hits = details.get("cached_tokens")
        if hits is not None and (type(hits) is not int or hits != cached):
            raise ValueError("inconsistent usage cached tokens")
    tool_total = None
    if responses:
        # Agent responses can aggregate several separate inference turns.
        # A single ticket cannot explain aggregate TTFT or cache use.
        for name, counters in (("input_tokens_details", (("input_tokens_per_turn", count),
                                                         ("cached_tokens_per_turn", cached))),
                               ("output_tokens_details", (("output_tokens_per_turn", n),))):
            detail = usage.get(name)
            if detail is None:
                continue
            if not isinstance(detail, dict):
                raise ValueError("invalid usage details")
            if name == "output_tokens_details":
                # Tools have their own output count, independent of the
                # model's generated tokens. An aggregate is not one ticket.
                tools = detail.get("tool_output_tokens")
                turns = detail.get("tool_output_tokens_per_turn", [])
                if (tools is not None and (type(tools) is not int or tools < 0)
                        or not isinstance(turns, list) or len(turns) > 1
                        or turns and (type(turns[0]) is not int or turns[0] < 0
                                      or tools is not None and turns[0] != tools)):
                    raise ValueError("inconsistent tool output usage")
                tool_total = turns[0] if turns else tools
            for key, expected in counters:
                turns = detail.get(key, [])
                if (not isinstance(turns, list) or len(turns) > 1
                        or turns and (type(turns[0]) is not int or turns[0] != expected)):
                    raise ValueError("expected single-turn usage")
    return tool_total


def check_prefill(count, cached, *records, consumed=None, offset=None, output=None):
    """Validate one engine request and return the external hit count when known."""
    return prefill_counts(count, cached, *records, consumed=consumed, offset=offset, output=output)[0]


def prefill_counts(count, cached, *records, consumed=None, offset=None, output=None):
    """Return external cache and tool output counts, independently optional.

    Check API usage, RequestOutput and flat/nested PrefillStats.
    Usage is optional corroboration. It cannot authorize consumption.
    """
    fields = ("num_prompt_tokens", "num_cached_tokens", "num_computed_tokens",
              "num_local_cached_tokens", "num_external_cached_tokens")
    values = {}
    corroboration = {} if len(records) > 1 else None
    tool_total = None
    for record in records:
        if record.get("usage") is not None:
            observed = check_usage(record["usage"], count, cached, output,
                                   corroboration=corroboration)
            if observed is not None:
                if tool_total is not None and observed != tool_total:
                    raise ValueError("conflicting tool output receipts")
                tool_total = observed
        if "prefill_stats" in record:
            stats = record["prefill_stats"]
            if not isinstance(stats, dict) or not all(k in stats for k in fields):
                raise ValueError("incomplete prefill statistics")
            sources = record, stats
        else:
            sources = (record,)
        for source in sources:
            for key in fields:
                if key not in source:
                    continue
                value = source[key]
                if (type(value) is not int or not 0 <= value <= count
                        or values.setdefault(key, value) != value):
                    raise ValueError("invalid prefill counter")
    if not values:
        return None, tool_total
    if values.get("num_prompt_tokens", count) != count:
        raise ValueError("inconsistent prompt length")
    if values.keys() == {"num_prompt_tokens"}:
        return None, tool_total
    if (type(cached) is not int or values.get("num_cached_tokens", cached) != cached
            or values.get("num_computed_tokens", count - cached) != count - cached):
        raise ValueError("inconsistent cached tokens")
    local, external = values.get("num_local_cached_tokens"), values.get("num_external_cached_tokens")
    if local is None and external is None:
        return None, tool_total
    if local is None or external is None or local + external != cached:
        raise ValueError("inconsistent cache split")
    if consumed is not None and (consumed > external or offset is not None and offset < local):
        raise ValueError("consumption outside external cache")
    return external, tool_total


def validate_request(request, block_tokens, cache_salt):
    if (type(block_tokens) is not int or not 8 <= block_tokens <= 4096
            or not isinstance(cache_salt, str) or not cache_salt
            or request.cache_salt != cache_salt
            or getattr(request, "lora_request", None) is not None
            or getattr(request, "mm_features", None)
            or getattr(request, "prompt_embeds", None) is not None):
        raise ValueError("unsupported request or cache salt")
    n = request.num_tokens
    if type(n) is not int or not 1 <= n <= 131073:
        raise ValueError("unsupported request length")
    return n


def native_prefix(request, block_tokens, *, cache_salt, compact=False):
    """Called inside a trusted engine integration after its own hash pass."""
    n = validate_request(request, block_tokens, cache_salt)
    keys = request.block_hashes[:(n - 1) // block_tokens]
    if compact:
        return dict(input_tokens=n, hashes_hex="".join(map(native_hash, keys)))
    return dict(input_tokens=n, hashes=[native_hash(h) for h in keys])


def rank_count(*records):
    """Resolve optional TP width echoes. Missing counts never prove a complete group."""
    count = None
    for record in records:
        for field in ("rank_count", "workers", "ranks"):
            if field in record:
                n = record[field]
                if type(n) is not int or not 1 <= n <= 4096 or count is not None and count != n:
                    raise ValueError("inconsistent replica width")
                count = n
    return count


def bind_ranks(result, binding):
    count = rank_count(binding)
    if binding.get("complete_group") is True and "rank" not in binding:
        result.update(complete_group=True, workers=binding["workers"])
    elif "complete_group" not in binding:
        rank = binding["rank"]
        if type(rank) is not int or not 0 <= rank < (count or 4096):
            raise ValueError("invalid rank")
        result.update(rank=rank)
    else:
        raise ValueError("ambiguous evidence")
    if count is not None:
        result["rank_count"] = count


def native_event(event, binding, block_tokens, *, layout=None):
    """Accept only complete, aligned chunks for a verified group."""
    kind = type(event).__name__
    result = {k: binding[k] for k in ("model", "generation", "backend", "epoch", "stamp_ms")}
    if "storage_generation" in binding:
        result.update(storage_generation=binding["storage_generation"])
    if kind == "AllBlocksCleared":
        return dict(result, op="reset")
    gid = getattr(event, "group_idx", None)
    if layout is not None:
        if (block_tokens != layout.unit or type(gid) is not int or gid not in layout.ids
                or binding.get("layout_id") != layout.signature):
            raise ValueError("unbound native group")
        group = layout.ids[gid]
        result.update(layout_id=layout.signature, group=gid)
        span = group.tokens
        if getattr(event, "kv_cache_spec_sliding_window", None) is not None and not group.window:
            raise ValueError("unexpected window")
    else:
        if gid not in (None, 0) or getattr(event, "kv_cache_spec_sliding_window", None) is not None:
            raise ValueError("unexpected native group")
        span = block_tokens
    if (kind not in ("BlockStored", "BlockRemoved") or event.medium not in ("GPU", "CPU", "STORAGE")
            or getattr(event, "locality", None) not in (None, "LOCAL")
            or getattr(event, "lora_name", None) or getattr(event, "lora_id", None) is not None
            or getattr(event, "lookahead_token_ids", None)):
        raise ValueError("unsupported event layout")
    hashes = [native_hash(h) for h in event.block_hashes]
    size = getattr(event, "block_size", span)
    if type(size) is not int or size <= 0 or span % size or size % block_tokens:
        raise ValueError("unverified block stride")
    if size != span:
        if (kind != "BlockStored" or len(hashes) % (span // size)
                or type(binding.get("start_token")) is not int or binding["start_token"] < 0
                or binding["start_token"] % span):
            raise ValueError("unaligned chunk event")
        hashes = hashes[span//size-1::span//size]
    parent = getattr(event, "parent_block_hash", None)
    bind_ranks(result, binding)
    return dict(result, scope=binding["scope"], medium=event.medium,
                op="store" if kind == "BlockStored" else "drop",
                hashes=hashes,
                parent="" if parent is None else native_hash(parent))


def offload_events(event, binding, layout, request=None, *, cache_salt=None, codec=None):
    """Translate a trusted copy of a native manager event. Never drain its queue.

    For stores verify every chunk endpoint against the original request. A
    removal needs only its key and an independently authenticated scope.
    """
    if codec is None:
        from vllm.v1.kv_offload import base as codec
    medium = getattr(event.medium, "value", event.medium)
    loc = getattr(event, "locality", None)
    if (type(event).__name__ != "OffloadingEvent" or medium not in ("CPU", "STORAGE")
            or getattr(loc, "value", loc) not in (None, "LOCAL")
            or binding.get("layout_id") != layout.signature
            or type(event.removed) is not bool or getattr(event, "metadata_only", False)
            or not 1 <= len(event.keys) <= 16384):
        raise ValueError("unsupported offload evidence")
    common = {k: binding[k] for k in ("model", "generation", "backend", "epoch", "stamp_ms",
                                      "scope", "layout_id")}
    if "storage_generation" in binding:
        common["storage_generation"] = binding["storage_generation"]
    bind_ranks(common, binding)
    common.update(medium=medium, op="drop" if event.removed else "store")
    if not event.removed:
        if (not getattr(event, "req_id", None) or event.req_id != getattr(request, "request_id", None)
                or not event.positions or len(event.positions) != len(event.keys)):
            raise ValueError("unbound offload positions")
        validate_request(request, layout.unit, cache_salt)
    by_group = {}
    for i, key in enumerate(event.keys):
        gid = codec.get_offload_group_idx(key)
        raw = codec.get_offload_block_hash(key)
        if (type(gid) is not int or gid not in layout.ids
                or codec.make_offload_key(raw, gid) != key):
            raise ValueError("unknown native chunk")
        h = native_hash(raw)
        if event.removed:
            by_group.setdefault(gid, []).append((i, h))
            continue
        pos = event.positions[i]
        if (type(pos) is not int or not 0 < pos <= request.num_tokens
                or pos % layout.ids[gid].tokens or pos > len(request.block_hashes)*layout.unit
                or raw != request.block_hashes[pos//layout.unit-1]):
            raise ValueError("offload endpoint mismatch")
        by_group.setdefault(gid, []).append((pos, h))
    result = []
    for gid, chunks in by_group.items():
        if event.removed:
            result.append(dict(common, group=gid, hashes=[h for _, h in chunks]))
            continue
        prev = None
        span = layout.ids[gid].tokens
        for pos, h in sorted(chunks):
            if prev == pos:
                raise ValueError("duplicate endpoint")
            if prev != pos - span:
                parent = "" if pos == span else native_hash(request.block_hashes[(pos-span)//layout.unit-1])
                result.append(dict(common, group=gid, hashes=[], parent=parent))
            result[-1]["hashes"].append(h)
            prev = pos
    return result
