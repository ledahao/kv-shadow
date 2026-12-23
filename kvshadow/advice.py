"""Read-only deployment-side probe. Roots must come from trusted local configuration."""

import time

from .decision import choose
from .blocks import chain, estimate, longest


def probe(
    roots,
    *,
    ranks,
    domain,
    revision,
    salt,
    ids,
    size,
    queue_ms,
    restore_ms,
    ms_per_token,
    policy=None,
    ttl=72 * 3600,
    now=None,
):
    if ranks < 1 or ranks != len(roots) or len({r.resolve() for r in roots}) != ranks:
        raise ValueError("rank inventory mismatch")
    now = time.time() if now is None else now
    keys = chain(domain, revision, salt, ids[:-1], size)
    n = longest(roots, keys, ttl, now) * size
    cost = estimate(len(ids), n, queue_ms, restore_ms if n else 0, ms_per_token)
    if policy is not None:
        cost["decision"] = choose(len(ids), n, queue_ms, ms_per_token, **policy)
    return dict(
        schema="kv-shadow.advice.v2", mode="shadow", rank_count=ranks, observed_unix=now, **cost
    )
