"""Retry a read-only summary fetch after an interrupted remote run."""
import json
import subprocess
import sys
from pathlib import Path

from bench.agent_cpu import summarize
from kvshadow.nexus import publish


def collect(host, directory):
    out = Path("cpu-observed.json")
    if out.exists():
        return
    if not directory.startswith("/") or any(c not in "/-_." and not c.isalnum() for c in directory):
        raise ValueError("invalid experiment path")
    raw = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o",
         "ConnectTimeout=6", "--", host, "head -c 65537 " + directory + "/cpu-v2.json"],
        timeout=15,
    )
    data = json.loads(raw)
    rows = data["rows"]
    if (len(raw) > 65536 or data["protocol"] != "cpu-direct-v2" or len(rows) != 12
            or any(r["bytes"] != 56 * 1024**2 for r in rows)):
        raise ValueError("wrong protocol")
    publish(out, dict(protocol=data["protocol"], summary=summarize(rows)))


if __name__ == "__main__":
    collect(*sys.argv[1:])
