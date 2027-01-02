"""Produce one local, bounded read-only Ardelva Nexus feed per inference group."""

import argparse
import json
import math
import os
import re
import stat
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from .long_ab import LENGTHS, PROFILES, PROTOCOL
from .wire import parse

ASSETS = ("cluster_id", "group_id", "replica_id", "model_revision", "hardware_profile")
STATES = {
    "waiting",
    "testing",
    "observing",
    "blocked",
    "blocked_by_workload",
    "building",
    "complete",
    "failed",
    "stopped",
    "stale",
    "incomplete_or_invalid",
}


def read(path):
    # Paths are snapshots, never streams. A FIFO can otherwise block an
    # unattended install or evidence check before the size limit applies.
    if not stat.S_ISREG(os.stat(path).st_mode):
        raise ValueError("Expected a regular JSON file")
    with open(path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NONBLOCK)) as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise ValueError("Expected a regular JSON file")
        data = f.read(262145)
    if len(data) > 262144:
        raise ValueError("Oversize input")
    return parse(data)


def num(x, low=0, high=1e18):
    if x is not None and (
        type(x) not in (float, int) or not math.isfinite(x) or not low <= x <= high
    ):
        raise ValueError("Invalid measurement")
    return x


def project(r, asset, variant, baseline, length, stamp):
    a, b, c, d = (r[k] for k in ("L1", "L2", "L3", "L4"))
    live = variant == "observed"
    if r["scope"] != ("engine_log" if live else "serial_fleet_ab") or (
        not live
        and (
            b["status"] != "paired"
            or r.get("quality") != "matched_outputs_small_sample"
            or a["requests"] != 9
            or a["input_tokens"] != 9 * length
        )
    ):
        raise ValueError("Inconsistent evidence")
    hours = num(d.get("group_hours_per_million_tokens"))
    price = num(d.get("cost_per_million_tokens"))
    currency = d.get("currency")
    if price is None and hours is not None and "group_hour" in asset:
        price = round(hours * num(asset["group_hour"]), 6)
        currency = asset["currency"]
    if price is not None and not re.fullmatch("[A-Z]{3}", currency or ""):
        raise ValueError("Invalid currency")
    return dict(
        variant=variant,
        baseline=baseline,
        length=length,
        stamp=stamp,
        requests=num(a["requests"]),
        hit=num(a["token_hit_pct"], 0, 100),
        saving=None if live else num(b["effective_prefill_saving_pct"], -1e12, 100),
        opportunity=num(b.get("estimated_opportunity_pct"), 0, 100),
        prefill=num((c.get("engine_prefill_ms") or {}).get("median")),
        ttft=num((c.get("client_ttft_ms") or {}).get("median")),
        tpot=num((c.get("active_tpot_ms" if live else "tpot_ms") or {}).get("median")),
        throughput=num(c.get("effective_tokens_per_second")),
        pool=num(r.get("pool_gib")),
        hours=hours,
        price=price,
        currency=currency if price is not None else None,
        rate_source=("engine" if d.get("cost_per_million_tokens") is not None else "asset")
        if price is not None
        else None,
    )


def collect(asset, src, long_dir=None, now=None):
    now = time.time() if now is None else now
    ids = {k: asset[k] for k in ASSETS}
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", v) for v in ids.values()):
        raise ValueError("Invalid asset binding")
    if src["schema"] != "kv-shadow.metrics.v1":
        raise ValueError("Unsupported schema")
    stamp = (
        datetime.strptime(src["generated_utc"], "%Y-%m-%d %H:%M:%S")
        .replace(tzinfo=timezone.utc)
        .timestamp()
    )
    if stamp > now + 60:
        raise ValueError("Clock skew")
    gates = {}
    rows = {}

    def add(r, v, base, n, at):
        key = (v, base, n)
        if key in rows or not at or at > now + 60:
            raise ValueError("Duplicate or invalid run")
        rows[key] = project(r, asset, v, base, n, at)

    for k, g in src["gates"].items():
        if k not in ("index", "fleet") or g["state"] not in STATES:
            raise ValueError("Invalid experiment gate")
        gates[k] = g["state"]
    for r in src["records"]:
        v = r["variant"]
        if v == "observed":
            if src["log_state"] == "current":
                add(dict(r, pool_gib=src.get("pool_gib")), v, "", 0, stamp)
        elif v in ("control", "compact2048", "compact512") and gates.get("fleet") == "complete":
            add(r, v, "control", 10864, num(src["gates"]["fleet"]["updated_unix"]))
        else:
            raise ValueError("Unexpected variant")
    if gates.get("fleet") == "complete" and sum(k[2] == 10864 for k in rows) != 3:
        raise ValueError("Partial short run")
    if long_dir:
        gate = read(long_dir / "gate.json")
        state = gate["state"]
        if state not in STATES:
            raise ValueError("Unknown long gate")
        gates["long"] = state
        if state == "complete":
            batch = read(long_dir / "nexus.json")
            at = datetime.fromisoformat(batch["generated_utc"])
            if (
                batch["schema"] != "kv-shadow.long-ab.v1"
                or batch["protocol"] != PROTOCOL
                or at.tzinfo is None
                or abs(at.timestamp() - num(gate["at"])) > 120
                or len(batch["records"]) != 15
            ):
                raise ValueError("Inconsistent long run")
            for r in batch["records"]:
                v, base, n = r["variant"], r["baseline"], r["prompt_tokens"]
                if n not in LENGTHS or not (
                    (base == "control" and v in PROFILES)
                    or (base == "zero1024" and v == "shared1024")
                ):
                    raise ValueError("Wrong long comparison")
                if v.startswith("shared") and base == "control" and r.get("snapshot_forks") != 3:
                    raise ValueError("Unverified snapshots")
                add(r, v, base, n, at.timestamp())
    return dict(
        schema="ardelva.kv.v1", asset=ids, generated=stamp, gates=gates, rows=list(rows.values())
    )


def publish(path, data):
    publish_bytes(path, json.dumps(data, allow_nan=False, separators=(",", ":")).encode())


def publish_bytes(path, raw):
    """Publish a snapshot from an exclusive temporary file, never a fixed .tmp."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        stage = Path(f.name)
        original = os.fstat(f.fileno())

        def owned():
            current = stage.lstat()
            return (os.path.samestat(current, original) and current.st_nlink == 1
                    and current.st_ctime_ns == original.st_ctime_ns and current.st_size == original.st_size)

        try:
            try:
                if f.write(raw) != len(raw):
                    raise OSError("short report write")
                f.flush()
            finally:
                original = os.fstat(f.fileno())
            if not owned():
                raise ValueError("Changed Nexus staging file")
            os.replace(f.name, path)
        except BaseException:
            try:
                if owned():
                    stage.unlink()
            except FileNotFoundError:
                pass
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("asset", "source", "out", "long"):
        p.add_argument("--" + key, type=Path, required=key != "long")
    args = p.parse_args()
    publish(args.out, collect(read(args.asset), read(args.source), args.long))


if __name__ == "__main__":
    main()
