"""Poll independent node snapshots without changing the v1 export."""

import argparse
import concurrent.futures
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

from .nexus import num, publish, read
from .node import FIELDS
from .pool import offers, parse_header


def probe(i, config):
    host = config["hosts"][i]
    target = config["ssh"][i]
    root = Path(config["root"])
    if not root.is_absolute() or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_@.-]*", target):
        raise ValueError("Invalid lab settings")
    cmd = [
        "nice",
        "-n",
        "19",
        "ionice",
        "-c",
        "3",
        "python3",
        "-B",
        "node.py",
        str(i),
        host,
        config["log"].format(rank=i),
    ]
    if i:
        cmd = [
            "ssh",
            "-nT",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ConnectTimeout=4",
            "-o",
            "ClearAllForwardings=yes",
            "-o",
            "ForwardAgent=no",
            target,
            "cd " + shlex.quote(str(root)) + " && " + shlex.join(cmd),
        ]
    raw = subprocess.check_output(cmd, cwd=root, text=True, timeout=12, stderr=subprocess.DEVNULL)
    if len(raw) > 4096:
        raise ValueError("Oversized sample")
    return json.loads(raw)


def gather(config, source, header, fetch=probe):
    if source["schema"] != "ardelva.kv.v1" or source["asset"] != config["asset"]:
        raise ValueError("Asset mismatch")
    if any(len(config[k]) != 4 or len(set(config[k])) != 4 for k in ("hosts", "ssh", "labels")):
        raise ValueError("Expected four distinct nodes")
    if not all(re.fullmatch("[A-Za-z0-9_.-]{1,32}", s) for s in config["labels"]):
        raise ValueError("Invalid label")

    def one(i):
        row = dict(rank=i, label=config["labels"][i], state="missing")
        try:
            s = fetch(i, config)
            if (
                s["rank"] != i
                or type(s["running"]) is not bool
                or abs(time.time() - s["stamp"]) > 60
            ):
                return row
            values = {k: num(s.get(k)) for k in FIELDS if k != "offer"}
            row.update(values, stamp=s["stamp"], state="running" if s["running"] else "down")
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
            pass
        return row

    with concurrent.futures.ThreadPoolExecutor(4) as workers:
        nodes = list(workers.map(one, range(4)))
    if header and len(header["ranks"]) == 4:
        for row, cap, (cuda, _) in zip(nodes, offers(header), header["ranks"]):
            if row.get("cudaStart") == cuda and row["state"] == "running":
                row["offer"] = round(min(header["limit"], cap["offer"]), 3)
                if header["actual"] == 0:
                    row["resident"] = 0
    return dict(source, schema="ardelva.kv.v2", nodes=nodes)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cfg = read(args.config)
    header = None
    try:
        with Path(cfg["log"].format(rank=0)).open("rb") as f:
            lines = f.read(32768).decode(errors="replace").splitlines()
        header = parse_header(next(s for s in lines if s.startswith("session store:")))
    except (OSError, ValueError, StopIteration):
        pass
    publish(args.out, gather(cfg, read(args.source), header))


if __name__ == "__main__":
    main()
