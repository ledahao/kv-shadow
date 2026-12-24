"""Linux resource and layout policy. No inference engine dependencies."""
import hashlib
import json
import os
from pathlib import Path


def namespace(*, tenant, weights, layout, engine, parallel, dtype, **extra):
    inputs = dict(tenant=tenant, weights=weights, layout=layout, engine=engine,
                  parallel=parallel, dtype=dtype, extra=extra)
    if not all(v for k, v in inputs.items() if k != "extra"):
        raise ValueError("incomplete cache identity")
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def workers():
    n = len(os.sched_getaffinity(0))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            n = min(n, int(quota) // int(period))
    except (OSError, ValueError):
        pass
    return max(1, min(4, n // 2))


def reserve(path):
    fs = os.statvfs(path)
    return min(256 << 30, fs.f_blocks * fs.f_frsize // 32)
