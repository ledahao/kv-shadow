"""Validate the isolated GB10 long-context protocol. Only export aggregates."""

import re
from datetime import datetime, timezone

from .comparison import compare_arms, metric
from .metrics import paired
from .pool import budget, parse_header

PROTOCOL = "fork-32-64-128k-tail1024-seed623-v3"
LENGTHS = (32768, 65536, 131072)
TAIL = 1024
# Rows and session cap in GiB. Production defaults apply only to the control.
PROFILES = {
    "control": (8192, 12),
    "zero1024": (1024, 0),
    "shared1024": (1024, 1),
    "shared2048": (2048, 1),
}
SLOTS = "model: 16 session slots, 4 of 1048576 positions and 12 of 131072 (44 units)"
DONE = re.compile(
    r"^serve: req (\d+) session ([0-9a-f]+): prompt (\d+), reused (\d+) "
    r"\((cold|snapshot|live|end)\), prefill .*?, (\d+) tokens in .*?, (stop|length); "
    r"store .*?, (\d+) window snapshots",
    re.M,
)


def startup(tag, log):
    rows, limit = PROFILES[tag]
    if (
        SLOTS not in log.splitlines()
        or f"prefill buffers and gathered weights for {rows}-row chunks:" not in log
    ):
        raise ValueError("Unexpected session layout or prefill rows")
    header = parse_header(next((s for s in log.splitlines() if s.startswith("session store:")), ""))
    kept = re.search(
        r"context 1048576, session store ([\d.]+) GiB, kept between requests ([\d.]+) GiB", log
    )
    pool = header["actual"]
    if (
        len(header["ranks"]) != 4
        or header["limit"] != limit
        or header["margin"] != 2
        or header["cache"] != 4
        or not kept
        or float(kept[1]) != pool
        or abs(float(kept[2]) - budget(pool)) > 0.011
        or pool > limit
        or (tag.startswith("shared") and (pool < 1 or float(kept[2]) < 0.75))
    ):
        raise ValueError("Session pool, margin or retention budget outside experiment")
    return dict(pool=pool, retained=float(kept[2]), ranks=header["ranks"], rows=rows)


def attach_evidence(requests, log):
    """Join successful DONE frames to completed requests, not restart plans."""
    lines = DONE.findall(log)
    if len(lines) != len(requests):
        raise ValueError("Missing or duplicate completion")
    for i, (r, match) in enumerate(zip(requests, lines), 1):
        rid, sid, n, q, source, size, reason, snapshots = match
        if (int(rid), int(sid, 16), int(n), int(q), int(size), reason) != (
            i,
            i,
            r["prompt"],
            r["cached"],
            len(r["ids"]),
            r["reason"],
        ):
            raise ValueError("Log and protocol disagree")
        r.update(source=source, snapshots=int(snapshots))


def validate_arm(name, arm):
    rows, limit = PROFILES[name]
    pool = metric(arm["pool"])
    kept = metric(arm["retained"])
    if (
        arm["protocol"] != PROTOCOL
        or arm["rows"] != rows
        or pool > limit
        or abs(kept - budget(pool)) > 0.011
        or (name.startswith("shared") and (pool != limit or kept < 0.75))
    ):
        raise ValueError("Wrong experimental arm")
    req = arm["requests"]
    if len(req) != 9 * len(LENGTHS):
        raise ValueError("Incomplete workload")
    for i, r in enumerate(req):
        n = LENGTHS[i // 9]
        fork = i % 3 == 1
        if (
            r["prompt"] != n
            or r["base"] != (i if fork else 0)
            or r["cached"] > (n - TAIL if fork else 0)
            or type(r["snapshots"]) is not int
            or r["snapshots"] < 0
        ):
            raise ValueError("Wrong fork or length")
        if (
            r["source"] not in ("cold", "live", "end", "snapshot")
            or (r["source"] == "cold") != (r["cached"] == 0)
            or (not pool and (r["snapshots"] or r["source"] == "snapshot"))
            or (r["source"] == "snapshot" and (not fork or not req[i - 1]["snapshots"]))
        ):
            raise ValueError("Invalid restoration evidence")
        if name == "zero1024" and r["cached"]:
            raise ValueError("Zero-pool fork reused state")


def evaluate(trials, rate=None, currency=None):
    if set(trials) != set(PROFILES):
        raise ValueError("Missing or unknown variant")
    if rate is not None and (not metric(rate) or not re.fullmatch("[A-Z]{3}", currency or "")):
        raise ValueError("Expected a whole-group rate and currency")
    for name, arm in trials.items():
        validate_arm(name, arm)
    report = {}
    for j, n in enumerate(LENGTHS):
        subset = {
            k: dict(pool=a["pool"], requests=a["requests"][9 * j : 9 * j + 9])
            for k, a in trials.items()
        }
        results = compare_arms(subset, PROFILES, n, True, rate, currency)
        for name, arm in results.items():
            req = subset[name]["requests"]
            hits = sum(r["source"] == "snapshot" for r in req[1::3])
            arm.update(snapshot_forks=hits, retained_GiB=trials[name]["retained"])
            if name.startswith("shared"):
                arm["snapshot_verified"] = hits == 3
        if any(not results[k]["snapshot_verified"] for k in ("shared1024", "shared2048")):
            raise ValueError(f"Snapshot restoration not verified at {n}")
        matched = paired(
            subset["shared1024"]["requests"],
            subset["zero1024"]["requests"],
            rate,
            currency,
            True,
            length=n,
        )
        report[str(n)] = dict(arms=results, pool_only=matched)
    return report


def export(report, stamp):
    records = []
    for n in LENGTHS:
        row = report[str(n)]
        for name in PROFILES:
            arm = row["arms"][name]
            records.append(
                dict(
                    variant=name,
                    baseline="control",
                    prompt_tokens=n,
                    pool_gib=arm["pool_GiB"],
                    snapshot_forks=arm["snapshot_forks"],
                    **arm["metrics"],
                )
            )
        records.append(
            dict(variant="shared1024", baseline="zero1024", prompt_tokens=n, **row["pool_only"])
        )
    return dict(
        schema="kv-shadow.long-ab.v1",
        protocol=PROTOCOL,
        generated_utc=datetime.fromtimestamp(stamp, timezone.utc).isoformat(),
        records=records,
    )
