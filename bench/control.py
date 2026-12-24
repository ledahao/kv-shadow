"""Measure metadata-only decisions for 128K with fresh JSON objects. No hardware."""
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

from examples.demo import events
from kvshadow.control import Control
from kvshadow.metrics import summarize


def main():
    config = json.loads(Path("examples/control.json.in").read_text())
    control = Control(config)
    east, west, *batch, q, _, _ = events()
    keys = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(8191)]
    try:
        for record in batch:
            control.handle(dict(record, stamp_ms=int(time.time()*1000), hashes=keys))
        metrics = {}
        for phase in ("fresh", "repeated"):
            compute, parsed = [], []
            for i in range(105):
                now = int(time.time()*1000)
                for record in (east, west):
                    control.handle(dict(record, stamp_ms=now))
                if phase == "fresh":
                    control.index.recent.clear()
                raw = json.dumps(dict(q, stamp_ms=now, hashes=keys, input_tokens=131072,
                                      key=f"{len(metrics)*200+i:064x}"))
                start = time.perf_counter()
                request = json.loads(raw)
                ready = time.perf_counter()
                reply = control.handle(request)
                end = time.perf_counter()
                assert reply["matched_tokens"] == 131056 and reply["backend"] == "west"
                if i >= 5:
                    compute.append((end-ready)*1000)
                    parsed.append((end-start)*1000)
            metrics[phase] = dict(decision_ms=summarize(compute), with_json_ms=summarize(parsed))
        print(json.dumps(dict(source="synthetic", metadata_rows=len(control.index.rows),
                              **metrics,
                              peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                                 / (1024 if sys.platform == "linux" else 2**20), 1))))
    finally:
        control.close()


if __name__ == "__main__":
    main()
