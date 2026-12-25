"""Trusted Agent stream to a bounded, private Nexus prediction directory."""
import json
import os
import re
import stat
import sys
import time
from pathlib import Path

from .advice import probe
from .local import Writer
from .route import advice, valid_reply
from .tier import private
from .wire import parse


def publish(root, models, event):
    with Writer(private(root)) as writer:
        _publish(writer, models, event)


def _publish(writer, models, event):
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
    publish_reply(writer, reply)


def write_reply(root, reply):
    with Writer(root) as writer:
        publish_reply(writer, reply)


def publish_reply(writer, reply):
    writer.check()
    if not re.fullmatch("[a-f0-9]{64}", reply["key"]) or not valid_reply(reply, reply["key"]):
        raise ValueError("invalid request key")
    raw = json.dumps(reply, allow_nan=False).encode()
    now = time.time()
    if len(raw) >= 32768 or not 0 <= now * 1000 - reply["stamp_ms"] < 2000:
        raise ValueError("invalid or expired prediction")
    # One writer per dedicated directory. Never remove other service files.
    count = 0
    previous = None
    key = reply["key"]
    if os.path.lexists(writer.root / "publish.sock"):
        raise ValueError("use separate V6 and route directories")
    with os.scandir(writer.fd) as entries:
        for entry in entries:
            name = entry.name
            if not re.fullmatch("[0-9a-f]{64}", name):
                continue
            st = entry.stat(follow_symlinks=False)
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_uid != os.getuid():
                raise ValueError("unexpected route entry")
            expired = now - st.st_mtime > 2
            if (expired or name == key) and not owned(writer.fd, name, st):
                raise ValueError("foreign route entry")
            if expired:
                current = os.stat(name, dir_fd=writer.fd, follow_symlinks=False)
                if not os.path.samestat(st, current) or st.st_ctime_ns != current.st_ctime_ns:
                    raise ValueError("changed route entry")
                os.unlink(name, dir_fd=writer.fd)
            elif name == key:
                previous = st
            else:
                count += 1
            if count >= 512:
                raise ValueError("publisher full")
    return writer.replace(key, raw, expected=previous)


def withdraw(writer, key, expected):
    """Withdraw only the unmodified prediction this writer published."""
    writer.check()
    if not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("invalid request key")
    try:
        current = os.stat(key, dir_fd=writer.fd, follow_symlinks=False)
        if (stat.S_ISREG(current.st_mode) and current.st_nlink == 1
                and os.path.samestat(expected, current)
                and current.st_ctime_ns == expected.st_ctime_ns
                and current.st_size == expected.st_size):
            os.unlink(key, dir_fd=writer.fd)
    except FileNotFoundError:
        pass


def owned(directory, name, expected):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as f:
        if not os.path.samestat(expected, os.fstat(fd)):
            return False
        raw = f.read(32768)
    if len(raw) == 32768:
        return False
    return valid_reply(parse(raw), name)


def main():
    models = parse(Path(sys.argv[2]).read_bytes())
    with Writer(private(Path(sys.argv[1]))) as writer:
        while line := sys.stdin.buffer.readline(2 << 20):
            if not line.endswith(b"\n"):
                raise ValueError("oversize event")
            try:
                _publish(writer, models, parse(line))
            except (KeyError, ValueError, TypeError, OSError) as exc:
                print("prediction skipped", type(exc).__name__, file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
