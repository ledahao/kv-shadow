"""Nexus local advice responder. Trusted agent publishes precomputed, scoped choices."""

import json
import os
import re
import socketserver
import stat
import time
from pathlib import Path

from .local import LocalServer
from .tier import private


def advice(key, model, choices):
    if not re.fullmatch("[0-9a-f]{64}", key) or not model or len(choices) < 2:
        raise ValueError("invalid request")
    stamp = min(row["observed_unix"] for row in choices.values())
    if any(
        row["schema"] != "kv-shadow.advice.v2" or row["rank_count"] not in (1, 8)
        for row in choices.values()
    ):
        raise ValueError("incompatible source")
    return dict(
        model=model,
        key=key,
        stamp_ms=int(stamp * 1000),
        choices=[
            dict(
                backend=name,
                **({"shadow_decision":row["decision"]} if "decision" in row else {}),
                **{
                    k: row[k]
                    for k in ("input_tokens", "matched_tokens", "estimated_ttft_ms", "rank_count")
                },
            )
            for name, row in choices.items()
        ],
    )


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(0.03)
        try:
            q = json.loads(self.rfile.readline(2048))
            key = q["key"]
            if not re.fullmatch("[0-9a-f]{64}", key):
                return
            entry = self.server.root / key
            info = entry.lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or info.st_uid != os.getuid() or info.st_size > 32768):
                return
            with os.fdopen(os.open(entry, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
                if not os.path.samestat(os.fstat(f.fileno()), info):
                    return
                data = f.read(32769)
            if len(data) > 32768:
                return
            a = json.loads(data)
            if (
                a["key"] == key
                and a["model"] == q["model"]
                and 0 <= time.time() * 1000 - a["stamp_ms"] <= 2000
            ):
                self.wfile.write(data + b"\n")
        except (OSError, ValueError, TypeError, KeyError, RecursionError):
            return


class Server(LocalServer):
    def __init__(self, root):
        self.root = private(Path(root))
        super().__init__(str(self.root / "route.sock"), Handler)


if __name__ == "__main__":
    import sys

    with Server(sys.argv[1]) as server:
        server.run()
