"""Standard 128K first-decision test matrix. Emits a single JSON report."""
import json
import platform
import subprocess
import sys


CASES = {
    "hybrid5": ["--profile", "hybrid5"],
    "mixed10": ["--profile", "mixed10"],
    "mixed10_hex": ["--profile", "mixed10", "--compact"],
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


def measure():
    rows = []
    for trial in range(1, 4):
        for case, options in CASES.items():
            out = subprocess.run([sys.executable, "-B", "-m", "bench.control", *options],
                                 capture_output=True, check=True, text=True, timeout=120)
            result = json.loads(out.stdout)
            fresh = result["fresh"]
            timing = fresh["with_json_ms"]
            ok = (result["schema"] == "kv-shadow.control-bench.v1"
                  and result["input_tokens"] == 131072 and timing["n"] == 100
                  and 0 < timing["p95"] < GATE_MS and fresh["verified_vectors"] == 100)
            rows.append(dict(case=case, trial=trial, passed=ok, bytes=result["wire_bytes"],
                             matched_tokens=result["matched_tokens"],
                             rss_mib=result["peak_rss_mib"], **fresh))
    return dict(schema="kv-shadow.acceptance.v1", source="synthetic", gate_ms=GATE_MS,
                python=platform.python_version(), os=platform.system(), machine=platform.machine(),
                samples_per_trial=100, warmup=5, rows=rows, passed=all(r["passed"] for r in rows))


if __name__ == "__main__":
    report = measure()
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["passed"]:
        raise SystemExit(1)
