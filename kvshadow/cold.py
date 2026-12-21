"""Bounded rank-zero spill telemetry. No identifiers leave this process."""

import argparse
import math
import re
import time
from pathlib import Path
from statistics import median

from .nexus import publish, read

SPILL = re.compile(r"state: session \d+ spilled to disk \(([\d.]+) MiB; ([\d.]+) of ([\d.]+) GiB")
RESTORE = re.compile(
    r"serve: session (\w+) back from disk: ([\d.]+) MiB, (\d+) positions, in ([\d.]+) ms"
)
START = re.compile(r"serve: req (\d+) restart: (.*?); reused (\d+) \((\w+)\)")
END = re.compile(
    r"serve: req (\d+) session (\w+): prompt (\d+), reused (\d+) \((\w+)\), prefill ([\d.]+) ms .*?, (length|stop|cancelled);"
)
FORK = re.compile(r"a fork of (\w+):")


def collect(lines):
    lat = []
    writes = evicted = errors = 0
    used = capacity = None
    peak = written = loaded = 0.0
    pending = {}
    starts = {}
    reads = {}
    resumed = resume_cancelled = warm = marked = 0
    candidate = None
    marker = None
    pairs = []
    cancelled = 0
    rates = {}
    for line_no, s in enumerate(lines):
        if s.startswith("session store's disk tier:"):
            capacity = float(s.split(": ")[1].split()[0])
        if "dropped from the disk tier to make room" in s:
            evicted += 1
        if "blocks read back from the disk differ" in s:
            errors += 1
        if m := SPILL.match(s):
            writes += 1
            written += float(m[1])
            used = float(m[2])
            peak = max(peak, used)
            capacity = float(m[3])
        if m := re.match(r"kv-agent: restore req=(\d+) phase=(start|warm|resume)", s):
            marker = (m[1], m[2])
        if m := RESTORE.match(s):
            lat.append(float(m[4]))
            loaded += float(m[2])
            candidate = (m[1], int(m[3]), float(m[4]), marker)
            if marker and marker[1] == "warm":
                warm += 1
            elif marker is None or marker[1] == "resume":
                reads.setdefault(m[1], []).append((line_no, int(m[3]), marker, float(m[4])))
            marker = None
            continue
        if s.startswith("serve:") and not START.match(s):
            candidate = None
        if m := START.match(s):
            starts[m[1]] = line_no
            pending.pop(m[1], None)
            if candidate and candidate[3] in (None, (m[1], "start")):
                fork = FORK.match(m[2])
                if (fork and fork[1] == candidate[0]) or m[2].startswith("its own history:"):
                    pending[m[1]] = (*candidate[:3], bool(fork), int(m[3]), m[4])
                    if candidate[3] is None:
                        reads[candidate[0]].pop()
            candidate = None
        if m := END.match(s):
            n, q, ms = int(m[3]), int(m[4]), float(m[6])
            group = n.bit_length()
            prev = pending.pop(m[1], None)
            # A session has at most one flight. A resume has no second restart.
            begin = starts.pop(m[1], line_no)
            output = re.search(r" (\d+) tokens in ", s)
            slices = re.search(r"(\d+) slices, paused .*?resumes ([\d.]+) ms", s)
            seen = reads.pop(m[2], [])
            matching = [
                (tag, duration)
                for i, pos, tag, duration in seen
                if begin < i
                and output
                and n <= pos <= n + int(output[1])
                and tag in (None, (m[1], "resume"))
            ]
            # Decode slices do not count a resume ending before the next decode.
            if (
                slices
                and float(slices[2]) > 0
                and sum(d for _, d in matching) <= float(slices[2]) + 0.05 * (1 + len(matching))
            ):
                resumed += len(matching)
                marked += sum(tag is not None for tag, _ in matching)
                if m[7] == "cancelled":
                    resume_cancelled += len(matching)
            if m[7] == "cancelled":
                if prev and (prev[3] or prev[0] == m[2]):
                    cancelled += 1
                continue
            if not prev and n and m[5] == "cold" and not q and ms > 0:
                rates.setdefault(group, []).append(ms / n)
            if prev:
                sid, positions, elapsed, fork, reuse, kind = prev
                if (
                    (fork or sid == m[2])
                    and kind == m[5]
                    and 0 < q == reuse <= min(n, positions)
                    and kind in ("snapshot", "end")
                ):
                    pairs.append((group, q, elapsed))
    lat.sort()

    def percentile(p):
        return lat[math.ceil(len(lat) * p) - 1] if lat else None

    prices = {k: median(v) for k, v in rates.items() if len(v) >= 5}
    modeled = [q * prices[k] - t for k, q, t in pairs if k in prices]
    return dict(
        Spills=writes,
        Restores=len(lat),
        Matched=len(pairs),
        Cancelled=cancelled,
        Unmatched=len(lat) - len(pairs) - cancelled - resumed - warm,
        Resumed=resumed,
        ResumeCancelled=resume_cancelled,
        ExplicitResumes=marked,
        Warm=warm,
        Reused=sum(q for _, q, _ in pairs),
        ReadMiB=round(loaded, 2),
        WriteMiB=round(written, 2),
        LastSpillGiB=used,
        PeakGiB=peak if writes else None,
        CapacityGiB=capacity,
        Evictions=evicted,
        Errors=errors,
        P50=percentile(0.5),
        P95=percentile(0.95),
        P99=percentile(0.99),
        Modeled=len(modeled),
        EstimatedNetMS=round(sum(modeled), 2) if modeled else None,
    )


def sample(log, source, out):
    feed = read(source)
    if feed["schema"] != "ardelva.kv.v2" or abs(time.time() - feed["generated"]) > 60:
        raise ValueError("stale or incompatible source")
    with log.open("rb") as f:
        end = f.seek(0, 2)
        start = max(0, end - 8 * 1024**2)
        f.seek(start)
        if start:
            f.readline(65536)

        def lines():
            while f.tell() < end:
                raw = f.readline(65536)
                if raw.endswith(b"\n"):
                    yield raw.decode(errors="replace")

        cold = collect(lines())
    cold["Partial"] = bool(start)
    publish(out, dict(feed, Cold=cold))
    return cold


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("log", "source", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    a = parser.parse_args()
    print(sample(a.log, a.source, a.out))
