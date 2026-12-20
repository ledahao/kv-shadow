import fcntl
import hashlib
import os
import socket
import subprocess as sp
import sys
import time
from pathlib import Path

os.umask(0o077)
rank = int(sys.argv[1])
os.chdir(Path(__file__).resolve().parent)
from settings import config, root  # noqa: E402

if root.resolve() != Path.cwd():
    raise SystemExit("workdir mismatch")


def ready(pid=None):
    if socket.gethostname() != config["hosts"][rank]:
        return False

    def query(*a):
        return sp.check_output(a, text=True, timeout=5)

    listen = query("ss", "-lntH")
    if any(":" + str(i) + " " in listen for i in config["ports"]):
        return False
    procs = query("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits").split()
    if any(p != str(pid) for p in procs):
        return False
    if pid is None:
        if (":" + str(config["bootstrap_port"]) + " ") in listen or "dsgb10_rank" in query(
            "ps", "-eo", "comm="
        ):
            return False
        avail = int(
            next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable:")).split()[1]
        )
        if avail < 111 * 1024**2:
            return False
    return True


if sys.argv[2] == "check":
    print("free" if ready() else "busy")
    sys.exit()
tag, rows, sha = sys.argv[2:]
assert tag in ("control", "compact2048", "compact512")
name = "control" if tag == "control" else "candidate"
binary = root / name
if sha != config[name + "_sha256"] or hashlib.sha256(binary.read_bytes()).hexdigest() != sha:
    raise SystemExit("binary mismatch")
lock = open(root / "exclusive", "w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
if not ready():
    raise SystemExit("host busy")
args = ["--max-ctx", "1048576", "--slots", "16", "--big-slots", "4"] + config["extra_args"]
sock = root / (tag + ".sock")
assert not sock.exists()
cmd = [
    str(binary),
    "--rank",
    str(rank),
    "--mode",
    "serve",
    "--fleet",
    config["fleet"],
    "--socket",
    str(sock),
    "--disk-dir",
    str(root),
    "--disk-tag",
    tag,
    "--disk-gib",
    "0",
    "--keep-gib",
    "0",
    "--prefill-rows",
    rows,
] + args
with open(root / (tag + ".log"), "w") as out:
    p = sp.Popen(cmd, stdout=out, stderr=sp.STDOUT, stdin=sp.DEVNULL)
    try:
        deadline = time.monotonic() + 210
        import select

        while p.poll() is None and time.monotonic() < deadline:
            if select.select([sys.stdin], [], [], 1)[0] or not ready(p.pid):
                break
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(5)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()
