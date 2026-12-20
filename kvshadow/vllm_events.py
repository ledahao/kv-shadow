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
