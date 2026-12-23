"""Finite single-host queue. Only dedicated GPUs. Never stop a business process."""
import fcntl
import os
import shutil
import signal
import subprocess as sp
import sys
import time
from pathlib import Path

from bench.stream_guard import rows, state

MONITOR = ("/telemetry-dcgm-exporter-1", "nvidia/dcgm-exporter:4.6.1-4.8.4-distroless")
OUT = {8: Path("tp8-results.json"), 1: Path("stream-results.json")}


def reservations(cards):
    import json

    def docker(*args):
        return sp.check_output(["docker", *args], timeout=4, text=True).splitlines()

    ids = docker("ps", "-q", "--no-trunc")
    if not ids:
        return set()
    template = "{{.Name}} {{.Config.Image}} {{.HostConfig.Runtime}} {{json .HostConfig.Devices}}|{{json .HostConfig.DeviceRequests}}"
    data = docker("inspect", "--format", template, *ids)
    if len(ids) != len(data):
        raise ValueError("changing inventory")
    busy = set()
    for line in data:
        left, requests = line.split("|", 1)
        name, image, runtime, devices = left.split(" ", 3)
        if (name, image) == MONITOR:
            continue
        if runtime == "nvidia" or "nvidia" in devices:
            return set(cards.values())
        for req in json.loads(requests) or []:
            if not req.get("DeviceIDs") or req.get("Count") != 0:
                return set(cards.values())
            for card in req["DeviceIDs"]:
                uid = cards.get(card, card)
                if uid not in cards.values():
                    raise ValueError("unknown GPU")
                busy.add(uid)
    return busy


def inventory(group=None):
    data = rows("--query-gpu=index,uuid,utilization.gpu,memory.used,memory.free")
    cards = {i: u for i, u, *_ in data}
    if set(cards) != set(map(str, range(8))) or len(set(cards.values())) != 8:
        raise ValueError("unexpected inventory")
    busy = reservations(cards)
    blocked = set(busy)
    for u, pid in rows("--query-compute-apps=gpu_uuid,pid"):
        if u not in cards.values():
            raise ValueError("unknown process")
        if group is None or os.getpgid(int(pid)) != group:
            blocked.add(u)
    mem = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) // 1024**2
    free = {u for _, u, g, m, f in data if u not in blocked and int(g) == 0
            and int(m) < 512 and int(f) >= 16384}
    return cards, blocked, free, mem, len(busy)


def choose(cards, ready, mem, pending):
    if 8 in pending and mem >= 64 and ready == set(cards.values()):
        return [cards[str(i)] for i in range(8)]
    if 1 in pending and mem >= 24:
        for i in ("0", "1"):
            if cards[i] in ready:
                return [cards[i]]
    return []


def run(selected):
    tp = len(selected)
    cards, _, free, mem, _ = inventory()
    if not set(selected) <= free or mem < (64 if tp == 8 else 24):
        return "interrupted"
    state("testing", tp=tp)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(selected), KV_TP=str(tp),
               OMP_NUM_THREADS="2", KV_STREAM="1", HF_HUB_OFFLINE="1",
               VLLM_NO_USAGE_STATS="1", VLLM_WORKER_MULTIPROC_METHOD="spawn",
               NCCL_IB_DISABLE="1", NCCL_SOCKET_IFNAME="lo", VLLM_HOST_IP="127.0.0.1")
    proc = sp.Popen([sys.executable, "-B", "-m", "bench.tier_stream"], env=env,
                    start_new_session=True)
    deadline = time.monotonic() + (2400 if os.getenv("KV_CONTEXT") == "32768" else (900 if tp == 8 else 420))
    try:
        while proc.poll() is None:
            time.sleep(1)
            current, busy, _, mem, _ = inventory(proc.pid)
            if current != cards or busy.intersection(selected) or mem < 12 or time.monotonic() > deadline:
                return "interrupted"
        return "complete" if proc.returncode == 0 and OUT[tp].exists() else "failed"
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                break
            time.sleep(1)
        proc.wait()


class IdleWindow:
    """Do not count unobserved time, partial inventories or host suspend as idle."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.since = {}
        self.last = None
        self.peak = 0

    def observe(self, free, now):
        if self.last is None or not 0 < now - self.last <= 25:
            self.since = {}
        self.last = now
        self.since = {u: self.since.get(u, now) for u in free}
        span = int(now - max(self.since.values())) if len(free) == 8 else 0
        self.peak = max(self.peak, span)
        return {u for u in free if now - self.since[u] >= 120}, span


def targets(mode):
    if mode not in ("both", "1", "8"):
        raise ValueError("invalid KV_TARGET")
    return {t: p for t, p in OUT.items() if mode == "both" or mode == str(t)}


def main():
    os.umask(0o077)
    if os.getenv("KV_STANDBY") != "1":
        raise SystemExit("not armed")
    selected_outputs = targets(os.getenv("KV_TARGET", "both"))
    context = os.getenv("KV_CONTEXT", "512")
    if context not in ("512", "32768") or (context == "32768" and
            (set(selected_outputs) != {8} or os.getenv("KV_WORKLOAD") != "repeat16")):
        raise ValueError("invalid workload for context")
    limit = 1 if context == "32768" else 2
    deadline = time.monotonic() + 72 * 3600
    window, results = IdleWindow(), {}
    attempts = {1: 0, 8: 0}
    while time.monotonic() < deadline:
        pending = [t for t in selected_outputs if not OUT[t].exists() and attempts[t] < limit]
        if not pending:
            state("complete" if all(p.exists() for p in selected_outputs.values()) else "failed", results=results)
            return
        try:
            cards, blocked, free, mem, reserved = inventory()
            if context == "32768" and shutil.disk_usage(".").free < 16 << 30:
                raise OSError("insufficient scratch")
            now = time.clock_gettime(time.CLOCK_BOOTTIME)
            ready, span = window.observe(free, now)
            selected = choose(cards, ready, mem, pending)
            state("observing" if free else "blocked_by_workload", pending=pending, context=context,
                  reserved=reserved, unavailable=len(blocked), free=len(free), ram_gib=mem,
                  results=results, attempts=attempts, tp8_idle_s=span,
                  tp8_peak_idle_s=window.peak, remaining_s=max(0,int(deadline-time.monotonic())))
            if selected:
                with (Path.home() / ".kv-shadow-gpu.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    tp = len(selected)
                    attempts[tp] += 1
                    results[tp] = run(selected)
                    window.reset()
        except Exception as exc:
            window.reset()
            state("blocked", error=type(exc).__name__, results=results)
        time.sleep(15)
    state("expired", results=results)


if __name__ == "__main__":
    main()
