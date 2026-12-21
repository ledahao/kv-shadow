import concurrent.futures as cf
import fcntl
import json
import os
import re
import shlex
import socket
import subprocess as sp
import sys
import time
from pathlib import Path

from measure import measure
from settings import config, root

os.umask(0o077)
if root.resolve() != Path.cwd() or os.environ.get("KV_RUN_FLEET") != "1":
    raise SystemExit("Run from the dedicated workdir with KV_RUN_FLEET=1")
long_run = config.get("protocol") == "long-v3"
paired = config.get("protocol") == "agent-v1"
if paired:
    if os.getenv("KV_RUN_AGENT") != "1" or root.name != "agent-ab":
        raise SystemExit("Agent test not armed")
    from agent_measure import measure_agent
if long_run:
    if os.environ.get("KV_RUN_LONG") != "1":
        raise SystemExit("Long workloads require KV_RUN_LONG=1")
    from long_measure import measure_long

    from kvshadow.comparison import compare
    from kvshadow.long_ab import PROFILES, evaluate, export, validate_arm

    prerequisite = Path(config["short_workdir"])
    if not prerequisite.is_absolute() or prerequisite.resolve() == root.resolve():
        raise SystemExit("Expected a separate short run")
lock = open("coordinator.lock", "a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
if any(Path(f).exists() for f in ("trials.json", "summary.json", "nexus.json")):
    raise SystemExit("Archive the previous experiment first")
sys.path.insert(0, str(Path(config["engine_root"]) / "engine/server/tests"))
from serve_test import Engine  # noqa: E402


def publish(name, data):
    tmp = Path(name + ".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2))
    tmp.replace(name + ".json")


def state(s, **kw):
    publish("gate", dict(state=s, at=time.time(), **kw))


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


def trial(tag, rows, sha, reference):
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
        else:
            raise TimeoutError("Engine socket never appeared")
        socket.setdefaulttimeout(240 if long_run or paired else 30)
        e = Engine(str(sock))
        try:
            assert e.max_ctx == 1048576
            if paired:
                return measure_agent(e, root, state)
            if long_run:

                def progress(n, rid):
                    state("testing", profile=tag, prompt_tokens=n, request=rid)

                return measure_long(e, tag, root / (tag + ".log"), progress, reference)
            measured = measure(e)
        finally:
            e.s.close()
        log = Path(tag + ".log").read_text(errors="replace")
        pool = re.search(r"session store: ([0-9.]+) GiB", log)
        assert pool
        return dict(pool=float(pool[1]), **measured)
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
            prior = compare(prerequisite, "fleet")["state"] if long_run else "complete"
            if prior != "complete":
                since = None
                state("waiting", short_run=prior)
            elif free():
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
    if paired:
        state("testing", profile="paired")
        report = trial("paired", 1024, config["candidate_sha256"], None)
        publish("summary", report)
        state("complete")
        return
    result = {}
    profiles = (
        [(k, v[0]) for k, v in PROFILES.items()]
        if long_run
        else [("control", 8192), ("compact2048", 2048), ("compact512", 512)]
    )
    for tag, rows in profiles:
        state("testing", profile=tag)
        sha = config["control_sha256" if tag == "control" else "candidate_sha256"]
        reference = result.get("control", {}).get("requests")
        result[tag] = trial(tag, rows, sha, reference)
        publish("trials", result)
        if long_run:
            validate_arm(tag, result[tag])
        assert [v["ids"] for v in result[tag]["requests"]] == [
            v["ids"] for v in result["control"]["requests"]
        ]
        time.sleep(12)
    if long_run:
        report = evaluate(result, config.get("group_rate"), config.get("currency"))
        publish("summary", report)
        publish("nexus", export(report, time.time()))
    state("complete")


try:
    main()
except Exception as exc:
    state("stopped", error=type(exc).__name__)
    raise
