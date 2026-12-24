"""Private single-domain trial tools. No access to production spill files."""

import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path

from .hardware import require_tier, restricted
from .nexus import publish, read


def profile(root, revision, domain, arm, now):
    # All historical trial arms explicitly allocate a session pool.
    require_tier()
    root = Path(root)
    if (
        not root.is_absolute()
        or root.resolve() != root
        or root.stat().st_uid != os.getuid()
        or root.stat().st_mode & 0o077
    ):
        raise ValueError("dedicated owner-only directory required")
    if not all(re.fullmatch("[a-zA-Z0-9_-]{1,64}", s) for s in (revision, domain)) or arm not in (
        "baseline",
        "value",
        "warm",
        "keep",
    ):
        raise ValueError("invalid identity or arm")
    if shutil.disk_usage(root).free < 40 * 2**30:
        raise ValueError("disk pressure")
    path = root / "trial.json"
    identity = dict(revision=revision, domain=domain, arm=arm)
    if path.exists():
        old = read(path)
        if arm != "keep" or old["identity"] != identity or not 0 <= now - old["created"] < 86400:
            raise ValueError("new trial directory required")
    else:
        if any(root.iterdir()):
            raise ValueError("directory not empty")
        publish(path, dict(identity=identity, created=now))
    args = [
        "--disk-dir",
        str(root),
        "--disk-tag",
        "trial",
        "--disk-gib",
        "4",
        "--keep-gib",
        "2" if arm == "keep" else "0",
        "--keep-days",
        "1",
        "--slots",
        "16",
        "--big-slots",
        "4",
        "--max-ctx",
        "1048576",
        "--prefill-rows",
        "1024",
        "--session-gib",
        "1",
    ]
    for flag in (
        ["KV_AGENT_WARM"] if arm == "warm" else ["KV_AGENT_VALUE"] if arm == "value" else []
    ):
        args.extend(["--setenv", flag + "=1"])
    return args


def hint(sock, pid, session, eta_ms, expected_ms, read_ms, probability):
    # Caller is the trusted session owner. The engine rechecks idleness and space.
    if restricted():
        return False
    if not (
        0 < pid < 2**31
        and 0 < session < 2**64
        and 0 < probability <= 1
        and 0 < read_ms <= eta_ms <= 3000
        and probability * expected_ms > read_ms
    ):
        return False
    if (
        not sock.is_socket()
        or sock.is_symlink()
        or sock.parent.stat().st_mode & 0o077
        or sock.stat().st_uid != os.getuid()
    ):
        raise ValueError("private socket required")
    tmp = Path(str(sock) + ".warm.tmp")
    with tmp.open("x") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(f"{pid} {session:x} {int(time.time()) + 4}\n")
    tmp.replace(str(sock) + ".warm")
    return True


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    for key in ("root", "revision", "domain", "arm"):
        p.add_argument("--" + key, required=True)
    a = p.parse_args()
    print(json.dumps(profile(a.root, a.revision, a.domain, a.arm, time.time())))
