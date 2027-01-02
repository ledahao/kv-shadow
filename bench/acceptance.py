"""Standard 128K first-decision test matrix. Emits a single JSON report."""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path


CASES = {
    "hybrid5": ["--profile", "hybrid5"],
    "mixed10": ["--profile", "mixed10"],
    "mixed10_hex": ["--profile", "mixed10", "--compact"],
    # The delayed eight-key batch ends exactly where one rank is absent.
    **{f"adjacent_{case}": ["--profile", "mixed10", "--batch", "8", "--interleave-groups",
                            "--shuffle-seed", "42", "--partial-before-close", "--partial-at", str(pos),
                            "--repair-after", "--late-range", str(pos//64 - 1), *opts]
       for case, pos, opts in (("32k", 32768, []), ("64k_hex", 65536, ["--compact"]),
                               ("96k_fork", 98304, ["--fork"]), ("112k", 114688, []))},
    **{f"{phase}_{case}": ["--profile", "mixed10", "--batch", "8", "--interleave-groups",
                             "--shuffle-seed", "42", "--partial-before-close", "--partial-at", str(pos),
                             "--repair-after", *opts]
       for phase, first, second in (("early", 32768, 65536), ("late_gap", 98304, 114688))
       for case, pos, opts in (("head", first, ["--late-head"]),
                               ("hex", second, ["--late-head", "--compact"]),
                               ("fork", first, ["--late-head", "--fork"]),
                               ("gap", second, ["--late-range", "1"]),
                               ("last", second, ["--late-head"]))
       if case != "last" or phase == "late_gap"},
    **{f"partial_{case}": ["--profile", "mixed10", "--batch", "8", "--interleave-groups",
                           "--shuffle-seed", "42", "--partial-before-close", *opts]
       for case, opts in (("head", ["--late-head"]), ("hex", ["--late-head", "--compact"]),
                          ("fork", ["--late-head", "--fork"]), ("gap", ["--late-range", "1"]))},
    **{f"gap_{case}": ["--profile", "mixed10", "--batch", "8", "--late-range", str(pos),
                       "--interleave-groups", "--shuffle-seed", "42", *opts]
       for case, pos, opts in (("array", 1, []), ("hex", 1, ["--compact"]),
                               ("fork", 1, ["--fork"]), ("drop", 1, ["--drop", "interior"]),
                               ("middle", 1024, []))},
    # The last non-head range happens to be the head's immediate successor.
    "shuffled_adjacent": ["--profile", "mixed10", "--batch", "8", "--late-head",
                          "--interleave-groups", "--shuffle-seed", "1514"],
    **{f"{mode}_{case}": ["--profile", "mixed10", "--batch", "8", "--late-head", *order, *opts]
       for mode, order in (("late_head", []), ("interleaved", ["--interleave-groups"]),
                           ("repeat_ack", ["--interleave-groups", "--repeat-ack"]),
                           ("odd_first", ["--interleave-groups", "--odd-first"]),
                           ("shuffled", ["--interleave-groups", "--shuffle-seed", "42"]))
       for case, opts in (("array", []), ("hex", ["--compact"]), ("fork", ["--fork"]),
                          ("drop", ["--drop", "interior"]))},
    **{f"reverse_small_{case}": ["--profile", "mixed10", "--batch", "8", "--reverse-batches", *opts]
       for case, opts in (("array", []), ("hex", ["--compact"]), ("fork", ["--fork"]),
                          ("drop", ["--drop", "interior"]))},
    **{f"{mode}_{case}": ["--profile", "mixed10", "--batch", "128",
                          "--"+mode.replace("_", "-"), *opts]
       for mode in ("reverse_batches", "storage_branch")
       for case, opts in (("array", []), ("hex", ["--compact"]), ("fork", ["--fork"]),
                          ("drop", ["--drop", "interior"]))},
    **{f"gpu_branch_{case}": ["--profile", "mixed10", "--batch", "128", "--gpu-branch", *opts]
       for case, opts in (("array", []), ("hex", ["--compact"]), ("fork", ["--fork"]),
                          ("drop", ["--drop", "interior"]))},
    **{f"legacy_peer_{case}": ["--profile", "mixed10", "--batch", "128", "--legacy-peer", *opts]
       for case, opts in (("cold", ["--new-scope"]), ("divergent", ["--suffix-tokens", "131072"]),
                          ("fork", ["--fork"]))},
    **{f"other_scopes_{case}": ["--profile", "mixed10", "--batch", "128", "--other-scopes", "32", *opts]
       for case, opts in (("array", []), ("hex", ["--compact"]), ("fork", ["--fork"]),
                          ("drop", ["--drop", "interior"]))},
    "empty_index": ["--profile", "mixed10", "--new-scope"],
    "empty_index_hex": ["--profile", "mixed10", "--new-scope", "--compact"],
    "expired_index": ["--profile", "mixed10", "--expired"],
    "expired_index_hex": ["--profile", "mixed10", "--expired", "--compact"],
    **{f"renew_{mode}{suffix}": ["--profile", "mixed10", "--batch", "128", "--renew", mode, *opts]
       for mode in ("all", "partial", "rolling", "batched", "live-batched", "missing-batch")
       for suffix, opts in (("", []), ("_hex", ["--compact"]))},
    "fork_array": ["--profile", "mixed10", "--batch", "128", "--fork"],
    "fork_hex": ["--profile", "mixed10", "--batch", "128", "--fork", "--compact"],
    "fork_minified": ["--profile", "mixed10", "--batch", "128", "--fork", "--minify", "--scope-last"],
    "drop_tail_fork": ["--profile", "mixed10", "--batch", "128", "--fork", "--drop", "tail"],
    "drop_interior": ["--profile", "mixed10", "--batch", "128", "--drop", "interior"],
    "drop_repair": ["--profile", "mixed10", "--batch", "128", "--drop", "repair"],
    "drop_head_repair": ["--profile", "mixed10", "--batch", "128", "--drop", "head-repair"],
    **{"refresh_" + mode: ["--profile", "mixed10", "--batch", "128", "--refresh", mode]
       for mode in ("dense", "strided", "all")},
    **{f"suffix_{n}": ["--profile", "mixed10", "--batch", "128", "--suffix-tokens", str(n)]
       for n in (65, 4104, 32769, 49153, 65537, 98305, 131072)},
    **{f"compact_suffix_{n}": ["--profile", "mixed10", "--batch", "128", "--compact",
                              "--suffix-tokens", str(n)] for n in (32769, 49153, 65537, 98305, 131072)},
    **{"fork_" + style.replace("-", "_"): [
        "--profile", "mixed10", "--batch", "128", "--fork", "--scope-last", "--json-style", style]
       for style in ("tight-arrays", "tight-fields", "space-colon")},
}
GATE_MS = 5
SUITES = {"full": tuple(CASES),
          "reorder": tuple(k for k in CASES if k.startswith(
              ("late_head_", "reverse_", "interleaved_", "repeat_ack_", "odd_first_", "shuffled_",
               "gap_", "partial_", "early_", "late_gap_", "adjacent_"))),
          "adjacent": tuple(k for k in CASES if k.startswith("adjacent_")),
          "late-gap": tuple(k for k in CASES if k.startswith("late_gap_")),
          "early": tuple(k for k in CASES if k.startswith("early_")),
          "partial": tuple(k for k in CASES if k.startswith("partial_")),
          "gap": tuple(k for k in CASES if k.startswith("gap_")),
          "shuffled": tuple(k for k in CASES if k.startswith("shuffled_")),
          "odd-first": tuple(k for k in CASES if k.startswith("odd_first_")),
          "repeat-ack": tuple(k for k in CASES if k.startswith("repeat_ack_")),
          "interleaved": tuple(k for k in CASES if k.startswith("interleaved_")),
          "late-head": tuple(k for k in CASES if k.startswith("late_head_"))}


def valid_phase(phase, scans=None):
    """Use one strict, typed gate for the initial and repaired decisions."""
    if not isinstance(phase, dict) or not isinstance(phase.get("with_json_ms"), dict):
        return False
    timing = phase["with_json_ms"]
    return (type(timing.get("n")) is int and timing["n"] == 100
            and type(phase.get("verified_vectors")) is int and phase["verified_vectors"] == 100
            and type(phase.get("native_scans")) is int and 0 <= phase["native_scans"] <= 100
            and (scans is None or phase["native_scans"] == scans)
            and type(timing.get("p95")) in (int, float) and 0 < timing["p95"] < GATE_MS)


def elapsed(start):
    """Expose suspends or wall clock changes without adjusting engine time or TTL."""
    wall = time.time_ns() - start[0]
    mono = time.monotonic_ns() - start[1]
    return dict(wall_ms=round(wall / 1e6, 3), monotonic_ms=round(mono / 1e6, 3),
                clock_discontinuity=abs(wall - mono) >= 2_000_000_000)


def failure_kind(exc):
    """Retain only known failure categories, never child paths, events or stderr."""
    if isinstance(exc, subprocess.TimeoutExpired):
        return "timeout"
    lines = exc.stderr.splitlines() if isinstance(exc.stderr, str) else []
    return {"ValueError: invalid control input": "control_input",
            "RuntimeError: incorrect matching boundary or target": "match_or_target"
            }.get(lines[-1] if lines else "", "child_exit")


def measure(wire_scan=None, suite="full"):
    rows = []
    extra = ["--wire-scan", str(wire_scan.resolve(strict=True))] if wire_scan else []
    for trial in range(1, 4):
        for case in SUITES[suite]:
            options = CASES[case]
            start = time.time_ns(), time.monotonic_ns()
            try:
                out = subprocess.run([sys.executable, "-B", "-m", "bench.control", *options, *extra],
                                     capture_output=True, check=True, text=True, timeout=120)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                # Preserve earlier samples and the exact failed trial. Do
                # not turn a failed child into a latency or retry it silently.
                rows.append(dict(case=case, trial=trial, passed=False,
                                 error=failure_kind(exc),
                                 exit_code=getattr(exc, "returncode", None), **elapsed(start)))
                continue
            clock = elapsed(start)
            result = json.loads(out.stdout)
            fresh = result["fresh"]
            renew = options[options.index("--renew")+1] if "--renew" in options else None
            others = int(options[options.index("--other-scopes")+1]) if "--other-scopes" in options else 0
            branch = "--storage-branch" in options
            reverse = "--reverse-batches" in options
            delayed = "--late-head" in options
            partial = "--partial-before-close" in options
            partial_at = (int(options[options.index("--partial-at")+1]) if "--partial-at" in options
                          else 114688 if partial else None)
            interleaved = "--interleave-groups" in options
            seed = int(options[options.index("--shuffle-seed")+1]) if "--shuffle-seed" in options else None
            gap = int(options[options.index("--late-range")+1]) if "--late-range" in options else None
            closing = result["closing_store_cpu_ms"]
            repair = "--repair-after" in options
            after = result.get("repaired") or {}
            scans = 100 if wire_scan and "--fork" in options else 0
            repair_cpu = result.get("repair_store_cpu_ms")
            ok = (not clock["clock_discontinuity"] and result["schema"] == "kv-shadow.control-bench.v1"
                  and result["source"] == "synthetic" and not result["reference"]
                  and result["compact"] == ("--compact" in options)
                  and result["profile"] == options[options.index("--profile")+1]
                  and result["drop"] == (options[options.index("--drop")+1] if "--drop" in options else None)
                  and result["suffix_tokens"] == (int(options[options.index("--suffix-tokens")+1])
                       if "--suffix-tokens" in options else 4096 if "--fork" in options else 0)
                  and result["input_tokens"] == 131072 and valid_phase(fresh, scans if partial else None)
                  and result["wire_scan"] is bool(wire_scan)
                  and result["new_scope"] == ("--new-scope" in options)
                  and result["expired"] == ("--expired" in options)
                  and result["renew"] == renew
                  and result["other_scopes"] == others
                  and result["gpu_branch"] == ("--gpu-branch" in options)
                  and result["legacy_peer"] == ("--legacy-peer" in options)
                  and result["storage_branch"] == branch and result["reverse_batches"] == reverse
                  and result["late_head"] == delayed
                  and type(result["late_range"]) is type(gap) and result["late_range"] == gap
                  and (type(closing) in (float, int) and 0 < closing < float("inf")
                       if interleaved else closing is None)
                  and result["interleave_groups"] is interleaved
                  and result["partial_before_close"] is partial
                  and type(result["partial_at"]) is type(partial_at) and result["partial_at"] == partial_at
                  and (not repair or (
                      type(repair_cpu) in (int, float) and 0 < repair_cpu < float("inf")
                      and type(result.get("repaired_tokens")) is int
                      and result["repaired_tokens"] == (126976 if "--fork" in options else 131008)
                      and valid_phase(after, scans)))
                  and result["odd_first"] is ("--odd-first" in options)
                  and type(result["shuffle_seed"]) is type(seed) and result["shuffle_seed"] == seed
                  and type(result["repeated_acks"]) is int
                  and result["repeated_acks"] == (20479 if "--repeat-ack" in options else 0)
                  and ("--batch" not in options or result["batch"] == int(options[options.index("--batch")+1]))
                  and (not (reverse or branch or delayed or gap) or (result["metadata_rows"] == 51190 + 16*branch
                       and result["matched_tokens"] == (partial_at if partial else 114688 if "--drop" in options else
                                                         126976 if "--fork" in options else 131008)))
                  and (not result["gpu_branch"] or (result["metadata_rows"] == 51206
                       and result["matched_tokens"] == {"gpu_branch_drop": 114688,
                                                       "gpu_branch_fork": 126976}.get(case, 131008)))
                  and (not result["legacy_peer"] or (result["metadata_rows"] ==
                       (0 if result["new_scope"] else 51190) and result["matched_tokens"] ==
                       (126976 if case == "legacy_peer_fork" else 0)))
                  and (not others or (result["metadata_rows"] == 51190 + 16*others
                       and result["matched_tokens"] == {"other_scopes_drop": 114688,
                                                        "other_scopes_fork": 126976}.get(case, 131008)))
                  and (not renew or (result["metadata_rows"] == 51190
                       and result["matched_tokens"] == {"partial": 0, "missing-batch": 65536}.get(renew, 131008)))
                  and (not result["expired"] or (result["metadata_rows"] > 0
                                                 and result["matched_tokens"] == 0))
                  and (not result["new_scope"] or result["metadata_rows"] == result["matched_tokens"] == 0)
                  and (not wire_scan or not (result["new_scope"] or result["expired"]
                                             or result["suffix_tokens"] >= 4096)
                       or fresh["native_scans"] == 100))
            rows.append(dict(case=case, trial=trial, passed=ok, bytes=result["wire_bytes"], batch=result["batch"],
                             other_scopes=others, gpu_branch=result["gpu_branch"], legacy_peer=result["legacy_peer"],
                             storage_branch=branch, reverse_batches=reverse, late_head=delayed,
                             late_range=result["late_range"], closing_store_cpu_ms=closing,
                             interleave_groups=interleaved, repeated_acks=result["repeated_acks"],
                             odd_first=result["odd_first"], partial_before_close=result["partial_before_close"],
                             partial_at=result["partial_at"],
                             shuffle_seed=result["shuffle_seed"],
                             matched_tokens=result["matched_tokens"], metadata_rows=result["metadata_rows"],
                             rss_mib=result["peak_rss_mib"], **fresh, **clock))
            if repair:
                rows[-1].update(repair_store_cpu_ms=repair_cpu, repaired=after,
                                repaired_tokens=result.get("repaired_tokens"))
    return dict(schema="kv-shadow.acceptance.v1", source="synthetic", gate_ms=GATE_MS,
                python=platform.python_version(), os=platform.system(), machine=platform.machine(),
                suite=suite, full_matrix=suite == "full", wire_scan=bool(wire_scan),
                samples_per_trial=100, warmup=5, rows=rows,
                passed=all(r["passed"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wire-scan", type=Path, help="trusted locally built wire_scan.so")
    parser.add_argument("--suite", choices=SUITES, default="full")
    args = parser.parse_args()
    report = measure(args.wire_scan, args.suite)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["passed"]:
        raise SystemExit(1)
