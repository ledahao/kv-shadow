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
from kvshadow.wire import LiteralTail, Prefix, decode, load_scanner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=16384, help="store event size in chunks")
    parser.add_argument("--compact", action="store_true", help="concatenated predict hashes")
    style = parser.add_mutually_exclusive_group()
    style.add_argument("--minify", action="store_true", help="no whitespace in JSON")
    style.add_argument("--json-style", choices=("tight-arrays", "tight-fields", "space-colon"),
                       help="vary object and array spacing independently")
    parser.add_argument("--scope-last", action="store_true", help="place scope after vector")
    parser.add_argument("--reference", action="store_true", help="standard JSON with ordinary lookup")
    parser.add_argument("--wire-scan", type=Path, help="trusted locally built wire_scan.so")
    parser.add_argument("--new-scope", action="store_true", help="unseen scope on every request")
    parser.add_argument("--other-scopes", type=int, default=0,
                        help="insert this many short sessions before querying the retained index")
    order = parser.add_mutually_exclusive_group()
    order.add_argument("--gpu-branch", action="store_true",
                       help="store an unrelated short GPU prefix under the same scope")
    order.add_argument("--storage-branch", action="store_true",
                       help="store an unrelated short prefix in the same storage namespace")
    order.add_argument("--reverse-batches", action="store_true",
                       help="deliver each group's store batches from tail to head")
    order.add_argument("--late-head", action="store_true",
                       help="deliver all ranks per batch, with the first batch delayed until last")
    order.add_argument("--late-range", type=int,
                       help="zero-based interior batch to deliver after all other ranges")
    parser.add_argument("--interleave-groups", action="store_true",
                        help="alternate groups over aligned ranges of --batch dense blocks")
    parser.add_argument("--repeat-ack", action="store_true",
                        help="with --interleave-groups, replay the final rank of every store batch")
    parser.add_argument("--odd-first", action="store_true",
                        help="with --interleave-groups, deliver odd ranges then even ranges then the head")
    parser.add_argument("--shuffle-seed", type=int,
                        help="shuffle non-head ranges with a fixed 32-bit seed before delivering the head")
    parser.add_argument("--partial-before-close", action="store_true",
                        help="with interleaved batches of 8, leave the 112K dense batch at 7/8 ranks")
    parser.add_argument("--partial-at", type=int, choices=(32768, 65536, 98304, 114688),
                        help="override the missing rank boundary in --partial-before-close")
    parser.add_argument("--repair-after", action="store_true",
                        help="after both query phases, restore the missing shard and measure fresh decisions again")
    parser.add_argument("--legacy-peer", action="store_true",
                        help="keep the base replica on the original single-group protocol")
    parser.add_argument("--expired", action="store_true",
                        help="retain metadata but age every store past its 90 second lifetime")
    parser.add_argument("--renew", choices=("all", "partial", "rolling", "batched", "live-batched",
                                            "missing-batch"),
                        help="refresh mixed10 stores before/after expiry in rank or block order")
    parser.add_argument("--gate-ms", type=float, help="fail unless fresh P95 including JSON is below this")
    branch = parser.add_mutually_exclusive_group()
    branch.add_argument("--fork", action="store_true", help="replace a 4K suffix each time")
    branch.add_argument("--suffix-tokens", type=int, help="change the final N tokens, including partial blocks")
    parser.add_argument("--drop", choices=("tail", "interior", "repair", "head-repair"),
                        help="remove or remove and restore one shard from mixed10 group 9")
    parser.add_argument("--refresh", choices=("dense", "strided", "all"),
                        help="repeat a native store batch at the 32K boundary of mixed10")
    parser.add_argument("--profile", choices=("classic", "mixed10", "hybrid5"), default="classic")
    args = parser.parse_args()
    if args.wire_scan and args.reference:
        parser.error("--wire-scan and --reference are mutually exclusive")
    scanner = load_scanner(args.wire_scan.resolve(strict=True)) if args.wire_scan else None
    separators = {None: None, "tight-arrays": (",", ": "), "tight-fields": (", ", ":"),
                  "space-colon": (", ", " : ")}[args.json_style]
    if args.minify:
        separators = (",", ":")
    if args.gate_ms is not None and not 0 < args.gate_ms <= 600000:
        parser.error("gate must be a positive finite number in milliseconds")
    if not 1 <= args.batch <= 16384:
        parser.error("batch must be 1..16384")
    profile = args.profile
    competing = args.gpu_branch or args.storage_branch
    delayed = args.late_head or args.late_range is not None
    if (competing or args.reverse_batches or delayed or args.legacy_peer) and profile != "mixed10":
        parser.error("branch, reordered batches and legacy peer require mixed10")
    if (competing or args.reverse_batches or delayed) and (
            args.other_scopes or args.expired or args.new_scope or args.renew):
        parser.error("branch and reordered batches require a live mixed10 fixture")
    if args.late_head and args.batch >= 2047:
        parser.error("--late-head requires at least two batches in every group")
    if args.late_range is not None and (not args.interleave_groups or args.late_range < 1
                                         or (args.late_range+1)*args.batch >= 16383):
        parser.error("--late-range needs --interleave-groups and an interior batch number")
    if args.interleave_groups and (not delayed or args.batch % 8):
        parser.error("--interleave-groups requires a delayed range and a multiple of 8 dense blocks")
    if args.repeat_ack and not args.interleave_groups:
        parser.error("--repeat-ack requires --interleave-groups")
    if args.partial_at is not None and not args.partial_before_close:
        parser.error("--partial-at requires --partial-before-close")
    if args.repair_after and (not args.partial_before_close or args.suffix_tokens is not None):
        parser.error("--repair-after needs --partial-before-close and no custom suffix")
    partial_at = (args.partial_at or 114688) if args.partial_before_close else None
    if args.partial_before_close and (not args.interleave_groups or args.batch != 8
                                      or (args.late_range or 0)*64 >= partial_at or args.repeat_ack
                                      or args.refresh or args.drop):
        parser.error("--partial-before-close needs interleaved batches of 8, a gap before the missing rank "
                     "and no repeated ACKs, refresh or drop")
    if args.odd_first and not args.interleave_groups:
        parser.error("--odd-first requires --interleave-groups")
    if args.shuffle_seed is not None and (not args.interleave_groups or args.odd_first
                                          or not 0 <= args.shuffle_seed < 2**32):
        parser.error("--shuffle-seed needs --interleave-groups, 0..4294967295 and no --odd-first")
    if args.other_scopes and (not 1 <= args.other_scopes <= 128 or profile != "mixed10"
                              or args.new_scope or args.refresh or args.renew or args.expired):
        parser.error("use 1..128 other scopes with a live mixed10 fixture")
    if args.new_scope and (args.drop or args.refresh or args.fork or args.suffix_tokens is not None):
        parser.error("--new-scope requires an empty index")
    if args.renew and args.expired:
        parser.error("--renew cannot be combined with --expired")
    if (args.expired or args.renew) and (args.new_scope or args.drop or args.refresh or args.fork
                         or args.suffix_tokens is not None or profile != "mixed10"):
        parser.error("expiry tests require an unmodified mixed10 index")
    if (args.drop or args.refresh) and profile != "mixed10":
        parser.error("--drop and --refresh require --profile mixed10")
    config = json.loads(Path("examples/control.json.in").read_text())
    layout = None
    if profile != "classic":
        # Synthetic stress shapes, not copies of either engine's offload spec.
        spans = [32]*8+[64, 8] if profile == "mixed10" else [256]*5
        unit = config["block_tokens"] = min(spans)
        groups = [dict(id=i, tokens=span, window=4 if i == 0 else None)
                  for i, span in enumerate(spans)]
        layout = Layout(unit, groups)
        for name, src in config["sources"].items():
            if args.legacy_peer and name == "east":
                continue
            src.update(groups=groups, protocol=2, layout_id=layout.signature)
    control = Control(config)
    east, west, *batch, q, _, _ = events()
    del q["hashes"]
    unit = config["block_tokens"]
    keys = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(131071 // unit)]
    alignment = layout.alignment if layout else unit
    expected = 131071 // alignment * alignment
    suffix = args.suffix_tokens if args.suffix_tokens is not None else (4096 if args.fork else 0)
    if not 0 <= suffix <= 131072:
        parser.error("--suffix-tokens must be in 0..131072")
    if suffix:
        split = min(len(keys), (131072 - suffix) // unit)
        expected = split * unit // alignment * alignment
    else:
        split = len(keys)

    def store(record, hashes, **fields):
        positions = range(0, len(hashes), args.batch)
        for i in reversed(positions) if args.reverse_batches else positions:
            event = dict(record, stamp_ms=int(time.time()*1000), **fields,
                         parent=hashes[i-1] if i else "", hashes=hashes[i:i+args.batch])
            control.handle(json.loads(json.dumps(event)))

    def populate(records):
        for record in records:
            if layout:
                for group in layout.groups:
                    stride = group.tokens // unit
                    store(record, keys[stride-1::stride], layout_id=layout.signature, group=group.id)
            else:
                store(record, keys)

    def ranges():
        if args.interleave_groups:
            streams = [(g, g.tokens // unit, keys[g.tokens//unit-1::g.tokens//unit])
                       for g in layout.groups]
            gap = (args.late_range or 0)*args.batch
            starts = range(gap + args.batch, len(keys), args.batch)
            if args.odd_first:
                starts = [*starts[::2], *starts[1::2]]
            elif args.shuffle_seed is not None:
                import random
                starts = list(starts)
                random.Random(args.shuffle_seed).shuffle(starts)
            for start in [*range(0, gap, args.batch), *starts, gap]:
                for group, stride, hashes in streams:
                    if start // stride < len(hashes):
                        yield group, hashes, start // stride, args.batch // stride
        else:
            for group in layout.groups:
                stride = group.tokens // unit
                hashes = keys[stride-1::stride]
                positions = range(0, len(hashes), args.batch)
                for i in [*positions[1:], 0] if args.late_head else positions:
                    yield group, hashes, i, args.batch

    repeated_acks = 0
    closing_store_ms = None

    def replay_batches():
        nonlocal repeated_acks, closing_store_ms
        records = [*batch, batch[-1]] if args.repeat_ack else batch
        for group, hashes, i, width in ranges():
            for rank, record in enumerate(records):
                if group.id == 9 and i*unit == partial_at and rank == len(batch)-1:
                    continue
                if (args.renew == "missing-batch" and group.id == 9 and rank == 3
                        and i <= 8192 < i + width):
                    continue
                event = dict(record, stamp_ms=int(time.time()*1000), layout_id=layout.signature,
                             group=group.id, parent=hashes[i-1] if i else "",
                             hashes=hashes[i:i+width])
                item = json.loads(json.dumps(event))
                if (args.interleave_groups and group.id == 9 and rank == len(batch)-1
                        and i == (args.late_range or 0)*args.batch):
                    begin = time.process_time_ns()
                    control.handle(item)
                    closing_store_ms = (time.process_time_ns()-begin)/1e6
                else:
                    control.handle(item)
                repeated_acks += int(rank == len(batch))
    try:
        if args.new_scope:
            split = expected = 0
        if delayed:
            replay_batches()
            if args.partial_before_close:
                expected = min(expected, partial_at)
        elif args.expired or args.renew:
            from unittest.mock import patch
            # Shift ingestion only, including each rank's stored time. No
            # simulated clock or synthetic TTL inside the timed decision.
            old_clock = time.time
            with patch("time.time", new=lambda: old_clock() - 100):
                populate(batch)
            if not control.index.rows or not control.syntax:
                raise RuntimeError("missing expired fixture")
            if args.renew in ("batched", "live-batched", "missing-batch"):
                shift = 30 if args.renew == "live-batched" else 0
                with patch("time.time", new=lambda: old_clock() - shift):
                    replay_batches()
                if args.renew == "missing-batch":
                    expected = 8192 // args.batch * args.batch * unit // alignment * alignment
            elif args.renew == "rolling":
                with patch("time.time", new=lambda: old_clock() - 30):
                    populate(batch)
            elif args.renew:
                populate(batch if args.renew == "all" else batch[:-1])
            if args.renew in (None, "partial"):
                expected = 0
        else:
            populate(() if args.new_scope else batch)
        if args.refresh:
            for group in layout.groups:
                if args.refresh != "all" and group.id != (9 if args.refresh == "dense" else 4):
                    continue
                stride = group.tokens // unit
                start = 32768 // unit
                record = dict(batch[3], stamp_ms=int(time.time()*1000),
                              layout_id=layout.signature, group=group.id,
                              parent=keys[start-1], hashes=keys[start+stride-1:start+128*stride:stride])
                control.handle(json.loads(json.dumps(record)))
        if args.drop:
            # Lose one shard, leaving seven copies in the metadata index.
            # A branch may also diverge *before* the missing chunk.
            pos = {"tail": len(keys) - 8, "interior": 114688 // unit,
                   "repair": 32768 // unit, "head-repair": 0}[args.drop]
            event = dict(batch[3], op="drop", group=9, layout_id=layout.signature,
                         hashes=[keys[pos]], stamp_ms=int(time.time()*1000))
            control.handle(json.loads(json.dumps(event)))
            if args.drop in ("repair", "head-repair"):
                control.handle(dict(event, op="store", parent=keys[pos-1] if pos else "",
                                    stamp_ms=int(time.time()*1000)))
            else:
                expected = min(expected, pos*unit // alignment * alignment)
        if competing:
            branch = [hashlib.sha256(f"gpu-0-{i}".encode()).hexdigest() for i in range(16)]
            for record in batch:
                store(dict(record, medium="GPU" if args.gpu_branch else "STORAGE"), branch,
                      layout_id=layout.signature, group=9)
            if len(control.index.rows) != 51206 or control.index.evictions:
                raise RuntimeError("unexpected branch eviction")
        if args.other_scopes:
            for i in range(args.other_scopes):
                # Each new session issues a small, complete TP8 store with
                # a different scope. None evicts the original index rows.
                other = hashlib.sha256(f"session-{i}".encode()).hexdigest()
                for record in batch:
                    store(dict(record, scope=other), keys[:16], layout_id=layout.signature, group=9)
            if len(control.index.rows) != 51190 + 16*args.other_scopes or control.index.evictions:
                raise RuntimeError("unexpected cross-session eviction")
        # A very short common prefix need not justify changing replicas.
        src = config["sources"]["west"]
        score = east["queue_ms"] + config["sources"]["east"]["ms_per_token"]*131072
        demand = (max(west["queue_ms"], src["read_ms"]) + src["install_ms"]
                  + (131072-expected)*src["ms_per_token"])
        target = "west" if demand <= min(score-5, score*.95) else "east"
        if target == "east":
            expected = 0
        metrics = {}
        initial_match = expected
        phases = ["fresh", "repeated"]
        if args.repair_after:
            phases.append("repaired")
        for phase_id, phase in enumerate(phases):
            if phase == "repaired":
                start = partial_at // unit
                item = dict(batch[-1], stamp_ms=int(time.time()*1000), layout_id=layout.signature,
                            group=9, parent=keys[start-1], hashes=keys[start:start+args.batch])
                item = json.loads(json.dumps(item))
                begin = time.process_time_ns()
                control.handle(item)
                metrics["repair_store_cpu_ms"] = (time.process_time_ns()-begin)/1e6
                expected = split * unit // alignment * alignment
                target = "west"
                metrics["repaired_tokens"] = expected
            compute, parsed = [], []
            accelerated = 0
            scanned = 0
            for i in range(105):
                now = int(time.time()*1000)
                for record in (east, west):
                    control.handle(dict(record, stamp_ms=now))
                if phase != "repeated":
                    control.index.recent.clear()
                query = keys[:split] + [hashlib.sha256(f"{i}-{j}".encode()).hexdigest()
                                        for j in range(split, len(keys))]
                wire = dict(hashes_hex="".join(query)) if args.compact else dict(hashes=query)
                event = dict(q, stamp_ms=now, **wire, input_tokens=131072,
                             key=f"{phase_id*200+i:064x}")
                if args.new_scope:
                    event["scope"] = event["key"]
                if args.scope_last:
                    event["scope"] = event.pop("scope")
                raw = (json.dumps(event, separators=separators)+"\n").encode("utf-8")
                start = time.perf_counter()
                request = json.loads(raw) if args.reference else decode(raw, control.syntax, scanner=scanner)
                ready = time.perf_counter()
                reply = control.handle(request)
                end = time.perf_counter()
                if reply["matched_tokens"] != expected or reply["backend"] != target:
                    raise RuntimeError("incorrect matching boundary or target")
                if i >= 5:
                    vector = request.get("hashes")
                    accelerated += int(isinstance(vector, (Prefix, LiteralTail)))
                    tail = vector.tail if isinstance(vector, Prefix) else vector
                    scanned += int(isinstance(tail, LiteralTail) and tail.scanned)
                    compute.append((end-ready)*1000)
                    parsed.append((end-start)*1000)
            metrics[phase] = dict(decision_ms=summarize(compute), with_json_ms=summarize(parsed),
                                  verified_vectors=accelerated, native_scans=scanned)
        p95 = metrics["fresh"]["with_json_ms"]["p95"]
        if args.repair_after:
            p95 = max(p95, metrics["repaired"]["with_json_ms"]["p95"])
        print(json.dumps(dict(schema="kv-shadow.control-bench.v1", source="synthetic",
                              profile=profile, fork=bool(suffix), suffix_tokens=suffix,
                              drop=args.drop, refresh=args.refresh,
                              compact=args.compact,
                              minify=args.minify, json_style=args.json_style, scope_last=args.scope_last,
                              reference=args.reference, input_tokens=131072, new_scope=args.new_scope,
                              expired=args.expired, renew=args.renew, other_scopes=args.other_scopes,
                              gpu_branch=args.gpu_branch, legacy_peer=args.legacy_peer,
                              storage_branch=args.storage_branch, reverse_batches=args.reverse_batches,
                              late_range=args.late_range, closing_store_cpu_ms=closing_store_ms,
                              late_head=args.late_head, interleave_groups=args.interleave_groups,
                              repeated_acks=repeated_acks, odd_first=args.odd_first,
                              shuffle_seed=args.shuffle_seed,
                              partial_before_close=args.partial_before_close, partial_at=partial_at,
                              wire_scan=scanner is not None,
                              wire_bytes=len(raw), gate_ms=args.gate_ms,
                              matched_tokens=initial_match, batch=args.batch,
                              metadata_rows=len(control.index.rows),
                              **metrics,
                              peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                                 / (1024 if sys.platform == "linux" else 2**20), 1))))
        if args.gate_ms is not None and not p95 < args.gate_ms:
            raise SystemExit("fresh P95 including JSON exceeded budget")
    finally:
        control.close()


if __name__ == "__main__":
    main()
