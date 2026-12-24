"""Measure metadata-only decisions for 128K with fresh JSON objects. No hardware."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

from examples.demo import events
from kvshadow.control import Control
from kvshadow.layout import Layout
from kvshadow.metrics import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=16384, help="store event size in chunks")
    parser.add_argument("--compact", action="store_true", help="concatenated predict hashes")
    parser.add_argument("--fork", action="store_true", help="replace a 4K suffix each time")
    parser.add_argument("--profile", choices=("classic", "mixed10", "hybrid5"), default="classic")
    args = parser.parse_args()
    if not 1 <= args.batch <= 16384:
        parser.error("batch must be 1..16384")
    profile = args.profile
    config = json.loads(Path("examples/control.json.in").read_text())
    layout = None
    if profile != "classic":
        # Synthetic stress shapes, not copies of either engine's offload spec.
        spans = [32]*8+[64, 8] if profile == "mixed10" else [256]*5
        unit = config["block_tokens"] = min(spans)
        groups = [dict(id=i, tokens=span, window=4 if i == 0 else None)
                  for i, span in enumerate(spans)]
        layout = Layout(unit, groups)
        for src in config["sources"].values():
            src.update(groups=groups, protocol=2, layout_id=layout.signature)
    control = Control(config)
    east, west, *batch, q, _, _ = events()
    del q["hashes"]
    unit = config["block_tokens"]
    keys = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(131071 // unit)]
    alignment = layout.alignment if layout else unit
    expected = 131071 // alignment * alignment
    if args.fork:
        split = (131072 - 4096) // unit
        expected = split * unit
    else:
        split = len(keys)

    def store(record, hashes, **fields):
        for i in range(0, len(hashes), args.batch):
            event = dict(record, stamp_ms=int(time.time()*1000), **fields,
                         parent=hashes[i-1] if i else "", hashes=hashes[i:i+args.batch])
            control.handle(json.loads(json.dumps(event)))
    try:
        for record in batch:
            if layout:
                for group in layout.groups:
                    stride = group.tokens // unit
                    store(record, keys[stride-1::stride], layout_id=layout.signature, group=group.id)
            else:
                store(record, keys)
        metrics = {}
        for phase in ("fresh", "repeated"):
            compute, parsed = [], []
            for i in range(105):
                now = int(time.time()*1000)
                for record in (east, west):
                    control.handle(dict(record, stamp_ms=now))
                if phase == "fresh":
                    control.index.recent.clear()
                query = keys[:split] + [hashlib.sha256(f"{i}-{j}".encode()).hexdigest()
                                        for j in range(split, len(keys))]
                wire = dict(hashes_hex="".join(query)) if args.compact else dict(hashes=query)
                raw = json.dumps(dict(q, stamp_ms=now, **wire, input_tokens=131072,
                                      key=f"{len(metrics)*200+i:064x}"))
                start = time.perf_counter()
                request = json.loads(raw)
                ready = time.perf_counter()
                reply = control.handle(request)
                end = time.perf_counter()
                assert reply["matched_tokens"] == expected and reply["backend"] == "west"
                if i >= 5:
                    compute.append((end-ready)*1000)
                    parsed.append((end-start)*1000)
            metrics[phase] = dict(decision_ms=summarize(compute), with_json_ms=summarize(parsed))
        print(json.dumps(dict(source="synthetic", profile=profile, fork=args.fork, compact=args.compact,
                              matched_tokens=expected, batch=args.batch,
                              metadata_rows=len(control.index.rows),
                              **metrics,
                              peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                                 / (1024 if sys.platform == "linux" else 2**20), 1))))
    finally:
        control.close()


if __name__ == "__main__":
    main()
