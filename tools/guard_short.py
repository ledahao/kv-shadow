"""Extend the legacy short-run guard on each GB10 before dispatch."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path


def upgrade(path):
    original = path.read_bytes()
    if (
        hashlib.sha256(original).hexdigest()
        != "00b55530b34ec72cbbbc5a0bfc49954d9f91fb54a893a6911d5df355aa063e75"
    ):
        raise ValueError("Unexpected guard revision")
    data = original.replace(b"9000,18950", b"9000,9001,9002,18950").replace(
        b"if ':18620 ' in listen", b"if ':18621 ' in listen or ':18620 ' in listen"
    )
    compile(data, str(path), "exec")
    backup = path.with_suffix(".py.p4")
    os.link(path, backup)
    tmp = path.with_suffix(".py.next")
    with tmp.open("xb") as stream:
        stream.write(data)
    tmp.replace(path)


if __name__ == "__main__":
    os.umask(0o077)
    path = Path.home() / "spark-kv-shadow/four/node.py"
    if (
        subprocess.check_output(
            [sys.executable, "-B", str(path), sys.argv[1], "check"], text=True
        ).strip()
        != "busy"
    ):
        raise SystemExit("Only upgrade during a blocked window")
    upgrade(path)
