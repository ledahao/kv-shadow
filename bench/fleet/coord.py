import concurrent.futures as cf
import json
import os
import random
import re
import shlex
import socket
import subprocess as sp
import sys
import time
from pathlib import Path

from settings import config, root

os.umask(0o077)
if root.resolve() != Path.cwd() or os.environ.get("KV_RUN_FLEET") != "1":
    raise SystemExit("Run from the dedicated workdir with KV_RUN_FLEET=1")
if Path("trials.json").exists():
    raise SystemExit("Archive the previous experiment first")
sys.path.insert(0, str(Path(config["engine_root"]) / "engine/server/tests"))
from serve_test import Engine  # noqa: E402


def state(s, **kw):
    Path("gate.tmp").write_text(json.dumps(dict(state=s, at=time.time(), **kw)))
    os.replace("gate.tmp", "gate.json")


def node(i, *args):
    cmd = ["python3", str(root / "node.py"), str(i), *args]
    return (
        cmd
        if not i
        else [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=4",
            "-o",
            "ServerAliveInterval=4",
            "-o",
            "ServerAliveCountMax=2",
            config["ssh"][i],
            shlex.join(cmd),
        ]
    )


def check(i):
    return sp.check_output(node(i, "check"), timeout=20, text=True).strip() == "free"


def free():
    if not check(0):
        return False
    with cf.ThreadPoolExecutor(3) as pool:
        return all(list(pool.map(check, [1, 2, 3])))


def trial(tag, rows, sha):
    if not free():
        raise RuntimeError("fleet busy")
    sock = root / (tag + ".sock")
    if sock.exists() or sock.is_symlink():
        raise FileExistsError(sock)
    ps = []
    try:
        for i in [1, 2, 3, 0]:
            ps.append(sp.Popen(node(i, tag, str(rows), sha), stdin=sp.PIPE))
        for _ in range(140):
            if any(p.poll() is not None for p in ps):
                raise RuntimeError("rank stopped")
            if sock.exists():
                break
            time.sleep(1)
        socket.setdefaulttimeout(30)
        e = Engine(str(sock))
        assert e.max_ctx == 1048576
        rnd = random.Random(623)
        tokens = [rnd.randrange(300, 9000) for _ in range(10864)]
        results = []
        for i in range(3):
            a = tokens.copy()
            a[0] += i
            b = a.copy()
            b[-36:] = [503] * 36
            for j, (prompt, base) in enumerate([(a, 0), (b, 10 * i + 1), (b, 0)]):
                v = e.run(10 * i + j + 1, prompt, max_new=8, base=base)
                assert v["ids"] and not v["error"]
                results.append(
                    {k: v[k] for k in ("ids", "cached", "t_first", "prefill_us", "decode_us")}
                )
            assert results[-1]["ids"] == results[-2]["ids"]
        e.s.close()
        log = Path(tag + ".log").read_text(errors="replace")
        pool = re.search(r"session store: ([0-9.]+) GiB", log)
        assert pool
        return dict(pool=float(pool[1]), requests=results)
    finally:
        for p in ps:
            p.stdin.close()
        for p in ps:
            try:
                p.wait(timeout=15)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()


def main():
    since = None
    while True:
        try:
            if free():
                now = time.monotonic()
                if since is None:
                    since = now
                state("observing", seconds=int(now - since))
                if now - since >= 600:
                    break
            else:
                since = None
                state("blocked_by_workload")
        except Exception as exc:
            since = None
            state("blocked", error=type(exc).__name__)
        time.sleep(60)
    result = {}
    for tag, rows in [("control", 8192), ("compact2048", 2048), ("compact512", 512)]:
        state("testing", profile=tag)
        sha = config["control_sha256" if tag == "control" else "candidate_sha256"]
        result[tag] = trial(tag, rows, sha)
        Path("trials.json").write_text(json.dumps(result, indent=2))
        assert [v["ids"] for v in result[tag]["requests"]] == [
            v["ids"] for v in result["control"]["requests"]
        ]
        time.sleep(12)
    state("complete")


try:
    main()
except Exception as exc:
    state("stopped", error=type(exc).__name__)
    raise
