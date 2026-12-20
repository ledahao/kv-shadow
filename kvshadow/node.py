"""One GB10 observation. Standard library only, no CUDA context or model calls."""

import argparse
import json
import os
import re
import socket
import subprocess
import time
from pathlib import Path

FIELDS = (
    "gpu",
    "temp",
    "watts",
    "free",
    "host",
    "rx",
    "tx",
    "read",
    "write",
    "rankRead",
    "ports",
    "active",
    "cudaStart",
    "offer",
    "store",
)


def rates(current, last):
    dt = current["mono"] - last.get("mono", 0)
    if last.get("boot") != current["boot"] or not 1 <= dt <= 360:
        return {}
    result = {}
    for k in ("read", "write", "rx", "tx", "rankRead"):
        if k == "rankRead" and current["proc"] != last.get("proc"):
            continue
        a, b = last.get(k), current.get(k)
        if a and b and a.keys() == b.keys() and all(b[i] >= a[i] for i in a):
            result[k] = round(sum(b[i] - a[i] for i in a) / dt / 1048576, 5)
    return result


def gpu():
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=utilization.gpu,temperature.gpu,power.draw,memory.free",
                "--format=csv,noheader,nounits",
            ],
            timeout=4,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return {
            k: float(v) / scale
            for k, v, scale in zip(
                ("gpu", "temp", "watts", "free"), raw.strip().split(","), (1, 1, 1, 1024)
            )
            if re.fullmatch(r"\d+(\.\d+)?", v.strip())
        }
    except (OSError, subprocess.SubprocessError):
        return {}


def process(rank):
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if (p / "comm").read_text().strip() != "dsgb10_rank":
                continue
            args = (p / "cmdline").read_bytes().split(b"\0")
            if args[args.index(b"--rank") + 1] == str(rank).encode():
                stat = (p / "stat").read_text().split()
                if stat[2] not in ("Z", "X"):
                    return p, stat[21]
        except (OSError, ValueError, IndexError):
            continue
    return None, None


def sample(rank, log, state):
    p, start = process(rank)
    row = dict(rank=rank, stamp=int(time.time()), running=p is not None, **gpu())
    row["host"] = round(
        int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) / 1048576, 3
    )
    cur = dict(
        mono=time.monotonic(),
        boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        proc=start,
    )
    for device in Path("/sys/block").glob("nvme*n*"):
        try:
            stats = (device / "stat").read_text().split()
            for k, i in (("read", 2), ("write", 6)):
                cur.setdefault(k, {})[device.name] = int(stats[i]) * 512
        except (OSError, IndexError, ValueError):
            continue
    ports = list(Path("/sys/class/infiniband").glob("*/ports/*"))
    if ports:
        row.update(ports=len(ports), active=0)
    for port in ports:
        try:
            row["active"] += int("ACTIVE" in (port / "state").read_text())
            for k, name in (("rx", "rcv"), ("tx", "xmit")):
                cur.setdefault(k, {})[str(port)] = 4 * int(
                    (port / "counters" / ("port_" + name + "_data")).read_text()
                )
        except (OSError, ValueError):
            continue
    if p:
        try:
            cur["rankRead"] = {
                "bytes": int(re.search(r"(?m)^read_bytes: (\d+)", (p / "io").read_text())[1])
            }
        except (OSError, TypeError):
            pass
        try:
            # Only use the current process's stdout log, bounded on both ends.
            if (p / "fd/1").samefile(log):
                with log.open("rb") as f:
                    head = f.read(32768).decode(errors="replace")
                    m = re.search(
                        rf"rank {rank}: ready after .*?free device memory ([\d.]+) GiB", head
                    )
                    if m:
                        row["cudaStart"] = float(m[1])
                    if rank == 0:
                        f.seek(max(0, os.fstat(f.fileno()).st_size - 65536))
                        store = re.findall(rb"; store ([\d.]+) MiB;", f.read())
                        if store:
                            row["store"] = float(store[-1])
        except OSError:
            pass
    try:
        row.update(rates(cur, json.loads(state.read_text())))
    except (OSError, ValueError):
        pass
    tmp = state.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur))
    tmp.replace(state)
    return row


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("rank", type=int, choices=range(4))
    parser.add_argument("host")
    parser.add_argument("log", type=Path)
    a = parser.parse_args()
    if socket.gethostname() != a.host:
        raise SystemExit("node mismatch")
    print(json.dumps(sample(a.rank, a.log, Path("counters.json")), allow_nan=False))
