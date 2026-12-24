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


def native_prefix(request, block_tokens, *, cache_salt):
    """Called inside a trusted engine integration after its own hash pass."""
    if (type(block_tokens) is not int or not 16 <= block_tokens <= 4096
            or not isinstance(cache_salt, str) or not cache_salt
            or request.cache_salt != cache_salt
            or getattr(request, "lora_request", None) is not None
            or getattr(request, "mm_features", None)
            or getattr(request, "prompt_embeds", None) is not None):
        raise ValueError("unsupported request or cache salt")
    n = request.num_tokens
    if type(n) is not int or not 1 <= n <= 131073:
        raise ValueError("unsupported request length")
    keys = request.block_hashes[:(n - 1) // block_tokens]
    return dict(input_tokens=n, hashes=[native_hash(h) for h in keys])


def native_event(event, binding, block_tokens):
    """Trusted single-group binding. Reject remote, truncated and mixed events."""
    kind = type(event).__name__
    result = {k: binding[k] for k in ("model", "generation", "backend", "epoch", "stamp_ms")}
    if "storage_generation" in binding:
        result.update(storage_generation=binding["storage_generation"])
    if kind == "AllBlocksCleared":
        return dict(result, op="reset")
    if (kind not in ("BlockStored", "BlockRemoved") or event.medium not in ("GPU", "CPU", "STORAGE")
            or getattr(event, "group_idx", None) not in (None, 0)
            or getattr(event, "block_size", block_tokens) != block_tokens
            or getattr(event, "kv_cache_spec_sliding_window", None) is not None
            or getattr(event, "locality", None) not in (None, "LOCAL")
            or getattr(event, "lora_name", None) or getattr(event, "lora_id", None) is not None
            or getattr(event, "lookahead_token_ids", None)):
        raise ValueError("unsupported event layout")
    parent = getattr(event, "parent_block_hash", None)
    return dict(result, rank=binding["rank"], scope=binding["scope"], medium=event.medium,
                op="store" if kind == "BlockStored" else "drop",
                hashes=[native_hash(h) for h in event.block_hashes],
                parent="" if parent is None else native_hash(parent))
