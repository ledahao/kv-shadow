"""Bounded rank-zero spill telemetry. No identifiers leave this process."""

import argparse
import math
import os
import re
import stat
import time
from pathlib import Path
from statistics import median

from .nexus import publish, read

NUMBER = r"[0-9]{1,20}(?:\.[0-9]{1,12})?"
SPILL = re.compile(rf"state: session \d+ spilled to disk \(({NUMBER}) MiB; ({NUMBER}) of ({NUMBER}) GiB")
RESTORE = re.compile(
    rf"serve: session (\w+) back from disk: ({NUMBER}) MiB, (\d{{1,20}}) positions, in ({NUMBER}) ms\b"
)
START = re.compile(r"serve: req (\d+) restart: (.*?); reused (\d{1,20}) \((\w+)\)")
END = re.compile(
    r"serve: req (\d+) session (\w+): prompt (\d{1,20}), reused (\d{1,20}) "
    rf"\((\w+)\), prefill ({NUMBER}) ms .*?, (length|stop|cancelled);"
)
FORK = re.compile(r"a fork of (\w+):")
COMMON = re.compile(r"\bcommon prefix (\d{1,12}) ids\b")
MARKER = re.compile(r"kv-agent: restore req=(0|[1-9]\d{0,19}) phase=(start|warm|resume)")
EVENT = re.compile(r"serve: (?:session \w+ back from disk:|req \d+ (?:restart:|session \w+: prompt ))")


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
    epoch = 0
    for line_no, s in enumerate(lines):
        corrupt = s is not None and "blocks read back from the disk differ" in s
        # A truncated event can hide a new flight for an already used ID.
        # Do not link across it or price later reads using earlier baselines.
        restore = s and RESTORE.match(s)
        start = s and START.match(s)
        finish = s and END.match(s)
        gap = s is None or (not (restore or start or finish) and EVENT.match(s))
        if (gap or corrupt or s.startswith(("session store:", "session store's disk tier:"))
                or s.startswith("model: ") and "session slots" in s):
            # Request/session IDs can be recycled. Keep observed I/O, but
            # never join flights or price a read across a gap or restart.
            epoch += 1
            starts.clear()
            pending.clear()
            reads.clear()
            candidate = marker = None
            if corrupt:
                errors += 1
            if gap or corrupt:
                continue
        if m := re.match(rf"session store's disk tier: ({NUMBER}) GiB\b", s):
            capacity = float(m[1])
        if "dropped from the disk tier to make room" in s:
            evicted += 1
        if m := SPILL.match(s):
            writes += 1
            written += float(m[1])
            used = float(m[2])
            peak = max(peak, used)
            capacity = float(m[3])
        # The optional engine patch prints the marker immediately before
        # the disk record. Never downgrade an invalid tag to an untagged hit.
        tag, marker = marker, None
        if s.startswith("kv-agent: restore"):
            candidate = None
            m = MARKER.fullmatch(s.rstrip("\r\n"))
            marker = m.groups() if m and (m[1] == "0") == (m[2] == "warm") else False
            continue
        if m := restore:
            lat.append(float(m[4]))
            loaded += float(m[2])
            candidate = None
            if tag is False:
                continue
            if tag and tag[1] == "warm":
                warm += 1
                continue
            if tag is None or tag[1] == "start":
                candidate = (m[1], int(m[3]), float(m[4]), tag)
            if tag is None or tag[1] == "resume":
                reads.setdefault(m[1], []).append((line_no, int(m[3]), tag, float(m[4])))
            continue
        if s.startswith("serve:") and not start:
            candidate = None
        if m := start:
            starts[m[1]] = line_no
            pending.pop(m[1], None)
            if candidate and candidate[3] in (None, (m[1], "start")):
                fork = FORK.match(m[2])
                if (fork and fork[1] == candidate[0]) or m[2].startswith("its own history:"):
                    if candidate[3] is None:
                        reads[candidate[0]].pop()
                    common = COMMON.search(m[2])
                    if ("common prefix" not in m[2] or
                            common and m[2].count("common prefix") == 1 and int(m[3]) <= int(common[1])):
                        pending[m[1]] = (*candidate[:3], bool(fork), int(m[3]), m[4])
            candidate = None
        if m := finish:
            n, q, ms = int(m[3]), int(m[4]), float(m[6])
            group = epoch, n.bit_length()
            prev = pending.pop(m[1], None)
            # A session has at most one flight. A resume has no second restart.
            begin = starts.pop(m[1], line_no)
            output = re.search(r" (\d{1,20}) tokens in ", s)
            slices = re.search(rf"(\d{{1,20}}) slices, paused .*?resumes ({NUMBER}) ms", s)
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
            if not output or not int(output[1]) or q > n:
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


def scan_window(log, limit):
    with log.open("rb") as f:
        modified = os.fstat(f.fileno()).st_mtime
        end = f.seek(0, 2)
        start = max(0, end - limit)
        f.seek(max(0, start - 1))

        def lines():
            skip = bool(start and f.read(1) != b"\n")
            while f.tell() < end:
                raw = f.readline(min(65536, end - f.tell()))
                if not raw:
                    break
                if raw.endswith(b"\n"):
                    yield None if skip else raw.decode(errors="replace")
                    skip = False
                else:
                    skip = True

        cold = collect(lines())
    cold["Partial"] = bool(start)
    return cold, modified


def scan(log, limit=8 << 20):
    return scan_window(log, limit)[0]


def local_nvme(device, sysfs=Path("/sys")):
    """Only confirm direct PCIe NVMe. A volume mapper or hidden sysfs is ambiguous."""
    try:
        dev = f"{os.major(device)}:{os.minor(device)}"
        name = (sysfs / "dev/block" / dev).resolve(strict=True).name
        match = re.fullmatch(r"(nvme\d+)n\d+(?:p\d+)?", name)
        if match:
            transport = sysfs / "class/nvme" / match[1] / "transport"
            return transport.read_text().strip() == "pcie"
    except (OSError, RuntimeError, UnicodeError):
        pass
    return None


def observe(log, spill_file, out):
    """Keep rank-zero log events separate from a local file's allocation."""
    cold, modified = scan_window(log, limit=1 << 20)
    evidence = "io" if cold["Spills"] or cold["Restores"] else (
        "capacity_only" if cold["CapacityGiB"] is not None else "none"
    )
    data = dict(schema="kv-shadow.native.v1", generated=int(time.time()), Cold=cold,
                log_modified=int(modified), window_bytes=1 << 20,
                disk_evidence=evidence, nvme_verified=None, file_state="unspecified",
                logical_bytes=None, allocated_bytes=None)
    if spill_file:
        data["file_state"] = "unavailable"
        try:
            path = Path(spill_file)
            st = path.lstat()
            if stat.S_ISREG(st.st_mode) and path.resolve(strict=True) == path.absolute():
                data.update(file_state="observed", logical_bytes=st.st_size,
                            allocated_bytes=st.st_blocks * 512, nvme_verified=local_nvme(st.st_dev))
        except (OSError, RuntimeError):
            pass
    publish(out, data)
    return data


def sample(log, source, out):
    feed = read(source)
    if feed["schema"] != "ardelva.kv.v2" or abs(time.time() - feed["generated"]) > 60:
        raise ValueError("stale or incompatible source")
    cold = scan(log)
    publish(out, dict(feed, Cold=cold))
    return cold


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("log", "source", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    a = parser.parse_args()
    print(sample(a.log, a.source, a.out))
