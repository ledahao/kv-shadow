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


def check_prefill(count, cached, *records, consumed=None, offset=None):
    """Validate optional per-request vLLM counters and return external hits or None.

    Accept num_cached_tokens from RequestOutput or the flat/nested counters
    of PrefillStats. A connector transfer cannot consume device-only hits.
    """
    fields = ("num_prompt_tokens", "num_cached_tokens", "num_computed_tokens",
              "num_local_cached_tokens", "num_external_cached_tokens")
    values = {}
    for record in records:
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
        return
    if values.get("num_prompt_tokens", count) != count:
        raise ValueError("inconsistent prompt length")
    if values.keys() == {"num_prompt_tokens"}:
        return
    if (type(cached) is not int or values.get("num_cached_tokens", cached) != cached
            or values.get("num_computed_tokens", count - cached) != count - cached):
        raise ValueError("inconsistent cached tokens")
    local, external = values.get("num_local_cached_tokens"), values.get("num_external_cached_tokens")
    if local is None and external is None:
        return
    if local is None or external is None or local + external != cached:
        raise ValueError("inconsistent cache split")
    if consumed is not None and (consumed > external or offset is not None and offset < local):
        raise ValueError("consumption outside external cache")
    return external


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
    if binding.get("complete_group") is True and "rank" not in binding:
        result.update(complete_group=True, workers=binding["workers"])
    elif "complete_group" not in binding:
        result.update(rank=binding["rank"])
    else:
        raise ValueError("ambiguous evidence")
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
    if binding.get("complete_group") is True and "rank" not in binding:
        common.update(complete_group=True, workers=binding["workers"])
    elif "complete_group" not in binding:
        common.update(rank=binding["rank"])
    else:
        raise ValueError("ambiguous evidence")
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
