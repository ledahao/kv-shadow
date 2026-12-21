import fcntl
import hashlib
import os
import shutil
import socket
import subprocess as sp
import sys
import time
from pathlib import Path

os.umask(0o077)
rank = int(sys.argv[1])
os.chdir(Path(__file__).resolve().parent)
from settings import config, root  # noqa: E402

if not 0 <= rank < 4 or root.resolve() != Path.cwd():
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
    if any(
        line.split(maxsplit=1)[1] == "dsgb10_rank" and line.split()[0] != str(pid)
        for line in query("ps", "-eo", "pid=,comm=").splitlines()
        if line.strip()
    ):
        return False
    if pid is None:
        if any(
            f":{port} " in listen
            for port in (config["bootstrap_port"], config["bootstrap_port"] + 1)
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
long_run = config.get("protocol") == "long-v3"
extra = []
paired = config.get("protocol") == "agent-v1"
if paired:
    if (
        tag != "paired"
        or rows != "1024"
        or root.name != "agent-ab"
        or shutil.disk_usage(root).free < 40 * 2**30
    ):
        raise SystemExit("invalid cold trial")
    extra = ["--session-gib", "1", "--setenv", "KV_AGENT_WARM=1", "--setenv", "KV_AGENT_PAIRED=1"]
elif long_run:
    from kvshadow.long_ab import PROFILES

    expected, cap = PROFILES[tag]
    if rows != str(expected):
        raise SystemExit("Wrong prefill rows")
    extra = ["--session-gib", str(cap)]
elif {"control": "8192", "compact2048": "2048", "compact512": "512"}.get(tag) != rows:
    raise SystemExit("Unknown arm")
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
assert not sock.exists() and not sock.is_symlink()
cmd = (
    [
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
        "4" if paired else "0",
        "--keep-gib",
        "0",
        "--prefill-rows",
        rows,
    ]
    + extra
    + args
)
with open(root / (tag + ".log"), "w") as out:
    p = sp.Popen(cmd, stdout=out, stderr=sp.STDOUT, stdin=sp.DEVNULL)
    try:
        if paired and rank == 0:
            (root / "trial.pid").write_text(str(p.pid))
        deadline = time.monotonic() + (2100 if long_run or paired else 210)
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
