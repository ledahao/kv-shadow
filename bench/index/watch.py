import json
import os
import pathlib
import subprocess as sp
import time

os.umask(0o077)
if os.environ.get("KV_RUN_GPU") != "1":
    raise SystemExit("Set KV_RUN_GPU=1 in a dedicated benchmark directory")
if not pathlib.Path("bench").is_file():
    raise SystemExit("Build ./bench first")


def status(**kw):
    pathlib.Path("state.tmp").write_text(json.dumps(dict(at=time.time(), **kw)))
    os.replace("state.tmp", "state.json")


def smi(query):
    return (
        sp.check_output(
            ["nvidia-smi", query, "--format=csv,noheader,nounits"], timeout=5, text=True
        )
        .strip()
        .splitlines()
    )


def apps():
    return [x.strip() for x in smi("--query-compute-apps=gpu_uuid")]


def idle():
    busy = set(apps())
    for line in smi("--query-gpu=index,uuid,utilization.gpu,memory.used,memory.free"):
        i, u, g, m, f = map(str.strip, line.split(","))
        if i in ("0", "1") and g == "0" and int(m) < 512 and int(f) > 8192 and u not in busy:
            yield u


def run(u):
    logs = []
    for ctx in (32768, 131072, 1048576):
        if u not in set(idle()):
            return False
        p = sp.Popen(
            ["./bench", str(ctx)],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=u),
            stdout=sp.PIPE,
            stderr=sp.STDOUT,
            text=True,
        )
        start = time.monotonic()
        try:
            while p.poll() is None:
                time.sleep(0.2)
                if p.poll() is None and (time.monotonic() - start > 20 or apps().count(u) > 1):
                    return False
            out = p.stdout.read()
            if p.returncode or out.count("equal=1") != 4:
                status(state="failed", gpu=u, rc=p.returncode, output=out[-1000:])
                return True
            logs.append(out)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
    pathlib.Path("result.txt").write_text("".join(logs))
    status(state="complete", gpu=u)
    return True


seen = {}
while True:
    try:
        now = time.monotonic()
        seen = {u: seen.get(u, now) for u in idle()}
        status(state="waiting", idle_seconds={u: int(now - t) for u, t in seen.items()})
        if seen and now - min(seen.values()) >= 300:
            u = min(seen, key=seen.get)
            status(state="testing", gpu=u)
            if run(u):
                break
            seen = {}
    except Exception as e:
        seen = {}
        status(state="waiting", error=type(e).__name__)
    time.sleep(30)
