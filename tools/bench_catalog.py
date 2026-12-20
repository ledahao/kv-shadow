"""Synthetic metadata only. Timings exclude serialization and RPC."""

import statistics
import tempfile
import time
from pathlib import Path

from kvshadow.catalog import Index


def request(ranks):
    return dict(
        engine="vllm",
        tenant="test",
        model_digest="m",
        tokenizer="t",
        layout="tp",
        dtype="fp8",
        adapter="none",
        replica="0",
        epoch="0",
        group="0",
        block_size=16,
        ranks=ranks,
        rank=0,
        op="lookup",
        hashes=[f"b:{i:064x}" for i in range(8192)],
    )


def run(n):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "test.db"
        idx = Index(path)
        x = request(n)
        for i in range(n):
            idx.apply(dict(x, rank=i, op="store"))
        idx.db.close()
        idx = Index(path)
        samples = []
        for _ in range(100):
            t = time.perf_counter()
            hit = idx.apply(x)
            samples.append((time.perf_counter() - t) * 1000)
            if hit != 131072:
                raise RuntimeError(hit)
        print(
            n,
            hit,
            len(idx.rows),
            path.stat().st_size,
            round(statistics.median(samples), 3),
            round(sorted(samples)[94], 3),
            flush=True,
        )
        idx.db.close()


if __name__ == "__main__":
    print("ranks tokens rows bytes median_ms p95_ms")
    for n in (4, 8, 16, 32):
        run(n)
