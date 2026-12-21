"""Finite standby. Fail closed on busy or unavailable telemetry. Never contact serving APIs."""

import fcntl
import json
import os
import signal
import subprocess as sp
import sys
import time
from pathlib import Path

from bench.index.reservation import reserved


def state(status, **details):
    stage = Path("gate.tmp")
    stage.write_text(json.dumps(dict(state=status, at=time.time(), **details)))
    stage.replace("gate.json")


def rows(query):
    data = sp.check_output(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"], timeout=4, text=True
    )
    return [[s.strip() for s in line.split(",")] for line in data.splitlines() if line.strip()]


def free():
    if reserved():
        return set()
    if rows("--query-compute-apps=gpu_uuid,pid"):
        return set()
    mem = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    if mem < 24 * 1024**2:
        return set()
    return {
        u
        for i, u, g, m, f in rows("--query-gpu=index,uuid,utilization.gpu,memory.used,memory.free")
        if i in ("0", "1") and int(g) == 0 and int(m) < 512 and int(f) > 16384
    }


def external(group):
    for _, pid in rows("--query-compute-apps=gpu_uuid,pid"):
        if os.getpgid(int(pid)) != group:
            return True
    return False


def run(gpu):
    if gpu not in free():
        return "blocked"
    state("testing")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpu,
        OMP_NUM_THREADS="2",
        KV_STREAM="1",
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    proc = sp.Popen(
        [sys.executable, "-B", "-m", "bench.tier_stream"], env=env, start_new_session=True
    )
    deadline = time.monotonic() + 300
    try:
        while proc.poll() is None:
            time.sleep(1)
            if time.monotonic() >= deadline or reserved() or external(proc.pid):
                return "interrupted"
        return (
            "complete"
            if proc.returncode == 0 and Path("stream-results.json").exists()
            else "failed"
        )
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=4)
            except sp.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def main():
    os.umask(0o077)
    if os.getenv("KV_STANDBY") != "1" or Path("stream-results.json").exists():
        raise SystemExit("not armed or already complete")
    deadline = time.monotonic() + 11 * 3600
    seen = {}
    while time.monotonic() < deadline:
        try:
            current = free()
            now = time.monotonic()
            seen = {u: seen.get(u, now) for u in current}
            idle = max([int(now - t) for t in seen.values()] or [0])
            state("observing" if seen else "blocked_by_workload", idle_s=idle)
            if idle >= 600:
                with (Path.home() / ".kv-shadow-gpu.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    try:
                        state(run(min(seen, key=seen.get)))
                    except Exception as e:
                        state("failed", error=type(e).__name__)
                    return
        except Exception as e:
            seen = {}
            state("blocked", error=type(e).__name__)
        time.sleep(30)
    state("expired")


if __name__ == "__main__":
    main()
