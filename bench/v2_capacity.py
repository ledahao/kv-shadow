"""Metadata-only resource probe. No CUDA initialization or production requests."""

import json
import resource
import tempfile
import time
from pathlib import Path
from statistics import median

from kvshadow.blocks import chain, longest


def main():
    rows = []
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        root = Path(tmp)
        for n in [512, 8192, 32768, 131072]:
            ids = list(range(n))
            hashes = []
            lookup = []
            for i in range(6):
                start = time.perf_counter()
                keys = list(chain("lab", "fixture", "trial", ids, 16))
                hashes.append((time.perf_counter() - start) * 1000)
                if not i:
                    for k in keys:
                        p = root / (k + ".kv")
                        if not p.exists():
                            with p.open("wb") as f:
                                f.truncate(1)
                start = time.perf_counter()
                count = longest([root], keys, 259200)
                lookup.append((time.perf_counter() - start) * 1000)
                if count != len(keys):
                    raise ValueError("incomplete chain")
            rows.append(
                dict(
                    tokens=n,
                    hash_ms=median(hashes[1:]),
                    lookup_ms=median(lookup[1:]),
                    peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
            )
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
