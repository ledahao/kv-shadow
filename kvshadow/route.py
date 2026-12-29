"""Nexus local advice responder. Trusted agent publishes precomputed, scoped choices."""

import os
import re
import socketserver
import stat
import time
from pathlib import Path

from .local import LocalServer, frame
from .native import private_dir
from .tier import private
from .wire import parse


def valid_reply(reply, key):
    """Only the bounded Nexus prediction schema is publishable and disposable."""
    if (not isinstance(reply, dict) or reply.keys() != {"model", "key", "stamp_ms", "choices"}
            or reply["key"] != key or type(reply["stamp_ms"]) is not int
            or not isinstance(reply["model"], str) or not reply["model"]
            or not isinstance(reply["choices"], list) or not 2 <= len(reply["choices"]) <= 32):
        return False
    seen, total = set(), None
    required = {"backend", "input_tokens", "matched_tokens", "estimated_ttft_ms", "rank_count"}
    for row in reply["choices"]:
        if (not isinstance(row, dict) or not required <= row.keys()
                or row.keys() - required - {"shadow_decision"}):
            return False
        name, n, hit = row["backend"], row["input_tokens"], row["matched_tokens"]
        ms, ranks = row["estimated_ttft_ms"], row["rank_count"]
        if (not isinstance(name, str) or not name or name in seen
                or type(n) is not int or not 0 < n <= 131073 or total not in (None, n)
                or type(hit) is not int or not 0 <= hit < n
                or type(ms) not in (float, int) or not 0 < ms <= 600000
                or type(ranks) is not int or ranks not in (1, 8)):
            return False
        if "shadow_decision" in row:
            decision = row["shadow_decision"]
            if (not isinstance(decision, dict) or decision.get("action") not in ("prefetch", "recompute")
                    or decision.keys() - {"action", "recompute_ms", "prefetch_expected_ms",
                                          "probability_must_exceed", "exposed_read_ms",
                                          "selected_cost_ms", "net_gain_ms", "selected_ms"}
                    or any(k != "action" and v is not None and type(v) not in (int, float)
                           for k, v in decision.items())):
                return False
        seen.add(name)
        total = n
    return True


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
            q = parse(frame(self.request, 2048, .03))
            if not isinstance(q, dict) or q.keys() != {"key", "model"}:
                return
            key = q["key"]
            if not re.fullmatch("[0-9a-f]{64}", key):
                return
            root = private_dir(self.server.root)
            if not os.path.samestat(self.server.identity, root.lstat()):
                return
            entry = root / key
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
            a = parse(data)
            if (
                valid_reply(a, key)
                and a["model"] == q["model"]
                and 0 <= time.time() * 1000 - a["stamp_ms"] <= 2000
            ):
                # A reset or replacement can race the read of the old inode.
                current = entry.lstat()
                if (not os.path.samestat(info, current) or info.st_ctime_ns != current.st_ctime_ns
                        or not self.server.owns_listener()):
                    return
                self.wfile.write(data + b"\n")
        except (OSError, ValueError, TypeError, KeyError, RecursionError):
            return


class Server(LocalServer):
    def __init__(self, root):
        self.root = private(Path(root))
        self.identity = self.root.lstat()
        if os.path.lexists(self.root / "publish.sock"):
            raise ValueError("use separate V6 and route directories")
        super().__init__(str(self.root / "route.sock"), Handler)


if __name__ == "__main__":
    import sys

    with Server(sys.argv[1]) as server:
        server.run()
