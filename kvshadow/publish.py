"""Trusted Agent stream to a bounded, private Nexus prediction directory."""
import json
import re
import sys
import tempfile
import time
from pathlib import Path

from .advice import probe
from .route import advice
from .tier import private


def publish(root, models, event):
    root = private(root)
    model, ids, salt = event["model"], event["ids"], event["salt"]
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 131073
            or not all(type(i) is int and 0 <= i <= 2147483647 for i in ids)
            or not isinstance(salt, str) or not salt):
        raise ValueError("invalid request")
    config = models[model]
    choices = {}
    for name, src in config["sources"].items():
        roots = [Path(p) for p in src["roots"]]
        if any(not r.is_absolute() or not r.is_dir() for r in roots):
            raise ValueError("invalid rank path")
        policy = src.get("policy")
        if policy is not None:
            # Trusted local event duration can only shorten the configured overlap.
            remaining = event.get("tool_remaining_ms", 0)
            if type(remaining) not in (int,float) or not 0 <= remaining <= 600000:
                raise ValueError("invalid tool wait")
            policy = dict(policy, wait_ms=min(policy["wait_ms"],remaining))
        choices[name] = probe(
            roots, ranks=src["ranks"], domain=config["domain"], revision=src["revision"],
            salt=salt, ids=ids, size=config["size"], queue_ms=src["queue_ms"],
            restore_ms=src["restore_ms"], ms_per_token=src["ms_per_token"],
            policy=policy)
    reply = advice(event["key"], model, choices)
    write_reply(root, reply)


def write_reply(root, reply):
    if not re.fullmatch("[a-f0-9]{64}", reply["key"]):
        raise ValueError("invalid request key")
    raw = json.dumps(reply, allow_nan=False).encode()
    now = time.time()
    if len(raw) >= 32768 or not 0 <= now * 1000 - reply["stamp_ms"] < 2000:
        raise ValueError("invalid or expired prediction")
    # One writer per dedicated directory. Never remove other service files.
    count = 0
    for p in root.iterdir():
        if re.fullmatch("[0-9a-f]{64}", p.name):
            if p.is_symlink() or not p.is_file():
                raise ValueError("unexpected route entry")
            if now - p.stat().st_mtime > 2:
                if not owned(p):
                    raise ValueError("foreign route entry")
                p.unlink()
            else:
                count += 1
    if count >= 512:
        raise ValueError("publisher full")
    dest = root / reply["key"]
    if dest.exists() and not owned(dest):
        raise ValueError("foreign prediction")
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
        stage = Path(f.name)
        try:
            f.write(raw)
            f.close()
            stage.replace(dest)
        finally:
            stage.unlink(missing_ok=True)


def owned(path):
    from .nexus import read

    obj = read(path)
    return (isinstance(obj, dict) and obj.get("key") == path.name
            and {"stamp_ms", "choices", "model"} <= obj.keys())


def main():
    models = json.loads(Path(sys.argv[2]).read_text())
    while line := sys.stdin.buffer.readline(2 << 20):
        if not line.endswith(b"\n"):
            raise ValueError("oversize event")
        try:
            publish(Path(sys.argv[1]), models, json.loads(line))
        except (KeyError, ValueError, TypeError, OSError) as exc:
            print("prediction skipped", type(exc).__name__, file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
