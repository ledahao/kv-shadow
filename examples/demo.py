"""Deterministic synthetic contract examples. Never reads a prompt or engine file."""
import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path


def events():
    config = json.loads(Path(__file__).with_name("control.json.in").read_text())
    common = dict(model=config["model"], generation=config["generation"],
                  stamp_ms=int(time.time() * 1000))
    for backend, src in config["sources"].items():
        origin = dict(common, backend=backend, storage_generation=src["generation"], epoch=src["epoch"])
        yield dict(origin, op="health", queue_ms=2, healthy=True, kv_fill=.5,
                   host_free_mib=4096, disk_free_mib=16384)
    hashes = [f"{n:064x}" for n in range(1, 31)]
    scope = "c" * 64
    for rank in range(8):
        yield dict(origin, op="store", hashes=hashes, rank=rank, scope=scope, medium="STORAGE")
    yield dict(common, op="predict", key="d" * 64, hashes=hashes,
               scope=scope, base="east", input_tokens=512)
    yield dict(common, op="feedback", key="d" * 64, source="engine", scope=scope,
               backend="west", input_tokens=512, cached_tokens=480)
    yield dict(op="stats")


def evidence():
    common = dict(workload="a"*64, generation="b"*64)
    arm = dict(common, group="c"*64, group_hour=36, extra_cost=0)
    req = dict(pair="d"*64, input_digest="e"*64, output_digest="f"*64, finish="stop",
               input_tokens=512, output_tokens=8, cached_tokens=480, decode_ms=50)
    a = dict(req, wall_ms=150, ttft_ms=95)
    b = dict(req, wall_ms=125, ttft_ms=70, prefetch=dict(
        ticket="1"*64, submitted=True, submit_ms=50, ready_ms=80, request_ms=100,
        source="engine", consumed_ticket="1"*64, input_digest=req["input_digest"],
        tokens=480, pending_to_ready=True))
    return dict(common, source="synthetic", concurrency=1, currency="CNY",
                baseline=dict(arm, mode="demand", elapsed_s=.25, requests=[a]),
                candidate=dict(arm, mode="prefetch", elapsed_s=.225, requests=[b]))


def three_arm_evidence():
    data = evidence()
    cold = dict(data["baseline"]["requests"][0], cached_tokens=0, wall_ms=100, ttft_ms=45)
    data["recompute"] = dict(data["baseline"], mode="recompute", elapsed_s=.2, requests=[cold])
    return data


def control_check(tool):
    """Wait for the controller before timestamping this synthetic trace."""
    config = Path(__file__).resolve().with_name("control.json.in")
    with subprocess.Popen([tool, "control", config], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        try:
            proc.stdin.write(b'{"op":"stats"}\n')
            proc.stdin.flush()
            deadline = time.monotonic() + 30
            ack = bytearray()
            while not ack.endswith(b"\n"):
                left = deadline - time.monotonic()
                if left <= 0 or not select.select([proc.stdout], [], [], left)[0]:
                    raise TimeoutError("control startup timed out")
                block = os.read(proc.stdout.fileno(), 4096)
                if not block or len(ack) + len(block) > 16384:
                    raise ValueError("invalid stats frame")
                ack.extend(block)
            ready = json.loads(ack)
            if ready.get("pending") != 0 or ready.get("metadata_rows") != 0:
                raise ValueError("expected an empty controller")
            raw = b"".join(json.dumps(row).encode()+b"\n" for row in events())
            out, _ = proc.communicate(raw, timeout=15)
            rows = [json.loads(line) for line in out.splitlines()]
            if (proc.returncode or len(rows) != 13
                    or not all(r.get("ok") is True for r in rows[:10])
                    or rows[-3].get("backend") != "west" or rows[-3].get("action") != "demand"
                    or rows[-3].get("matched_tokens") != 480 or rows[-3].get("submitted") is not False
                    or rows[-2].get("ok") is not True or rows[-1].get("feedback") != 1
                    or rows[-1].get("pending") != 0):
                raise ValueError("synthetic control check failed")
            return dict(ok=True, source="synthetic", action="control-check", matched_tokens=480,
                        backend="west", submitted=False, feedback=1, pending=0)
        finally:
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    if sys.argv[1:2] == ["control-check"]:
        try:
            if len(sys.argv) > 3:
                raise ValueError("unexpected arguments")
            print(json.dumps(control_check(sys.argv[2] if len(sys.argv) == 3 else "./kv-shadow")))
        except (OSError, ValueError, TypeError, AttributeError, subprocess.TimeoutExpired):
            print(json.dumps(dict(ok=False, source="synthetic", action="control-check")))
            sys.exit(1)
    elif sys.argv[1:] == ["benefit"]:
        print(json.dumps(evidence()))
    elif sys.argv[1:] == ["three-arm"]:
        print(json.dumps(three_arm_evidence()))
    else:
        for item in events():
            print(json.dumps(item))
