"""Observe existing vLLM TP8 without generating requests or attaching to workers."""
import http.client
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from kvshadow.live import fetch, interval
from kvshadow.nexus import publish


def group(lines):
    ranks = {}
    for line in lines:
        gpu, pid, name = map(str.strip, line.split(",", 2))
        match = re.fullmatch(r"VLLM::Worker_TP([0-7])(?:_EP[0-7])?", name)
        if not match or match[1] in ranks or not gpu.startswith("GPU-"):
            raise ValueError("ambiguous rank")
        ranks[match[1]] = (gpu, int(pid))
    if len(ranks) != 8 or any(len(set(col)) != 8 for col in zip(*ranks.values())):
        raise ValueError("partial TP8")
    return tuple(sorted(ranks.items()))


def inventory():
    return group(subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name",
        "--format=csv,noheader,nounits"], text=True, timeout=5).splitlines())


def main(port):
    os.umask(0o077)
    dest = Path("tp8-watch.json")
    history = []
    prev = None
    deadline = time.monotonic() + 72 * 3600
    while time.monotonic() < deadline:
        status = "unavailable"
        baseline = None
        try:
            ranks = inventory()
            sample = fetch(port)
            if inventory() != ranks:
                raise ValueError("rank change")
            status = "observed"
            baseline = sample
            if prev and prev[0] == ranks:
                delta = interval(prev[1], sample)
                if delta and delta["counts"].get("request_prefill_time_seconds_count", 0):
                    history = history[-719:] + [dict(model=sample["model"], end=sample["at"], **delta)]
            prev = (ranks, sample)
        except (ValueError, KeyError, OSError, http.client.HTTPException, subprocess.SubprocessError):
            prev = None
        publish(dest, dict(status=status, at=time.time(), sample=baseline, recent=history,
                           connector_restore_verified=None, paired_saving_pct=None))
        time.sleep(60)


if __name__ == "__main__":
    main(int(sys.argv[1]))
