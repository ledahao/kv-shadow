"""V2 block directory, scoped prefix chains and bounded write-back."""

import hashlib
import json
import math
import queue
import threading
import time
from collections import Counter

from .hardware import require_tier
from .tier import path


def layout(root, revision, epoch, tp):
    if tp == 1:
        return revision, [root]
    if tp != 8 or not epoch:
        raise ValueError("invalid group")
    group = hashlib.sha256(json.dumps([revision, epoch, 8]).encode()).hexdigest()[:16]
    return revision + ":tp8:" + group, [root / group / str(i) for i in range(8)]


def chain(domain, revision, salt, ids, size):
    if not all((domain, revision, salt)) or size <= 0:
        raise ValueError("invalid identity")
    parent = json.dumps(["v2", domain, revision, salt, size], separators=(",", ":")).encode()
    for i in range(0, len(ids) - size + 1, size):
        parent = hashlib.sha256(
            parent + json.dumps(list(ids[i : i + size]), separators=(",", ":")).encode()
        ).digest()
        yield parent.hex()


def longest(roots, keys, ttl, now=None):
    """Roots in rank order. Stop at the first expired or incomplete block."""
    if not roots or not math.isfinite(ttl) or ttl <= 0:
        raise ValueError("invalid directory")
    now = time.time() if now is None else now
    n = 0
    for key in keys:
        try:
            for root in roots:
                st = path(root, key).stat()
                if not 0 <= now - st.st_mtime < ttl or not st.st_size:
                    return n
        except FileNotFoundError:
            break
        n += 1
    return n


def estimate(total, matched, queue_ms, restore_ms, ms_per_token):
    if not 0 <= matched <= total or not all(
        math.isfinite(x) and x >= 0 for x in (queue_ms, restore_ms, ms_per_token)
    ):
        raise ValueError("invalid inputs")
    return dict(
        input_tokens=total,
        matched_tokens=matched,
        uncached_tokens=total - matched,
        estimated_ttft_ms=max(queue_ms, restore_ms) + (total - matched) * ms_per_token,
    )


class Writer:
    def __init__(self, store, limit, encode, slots=64):
        require_tier()
        if limit <= 0 or slots <= 0:
            raise ValueError("invalid queue")
        self.store, self.limit, self.encode = store, limit, encode
        self.pending = self.peak = 0
        self.count = Counter()
        self.lock = threading.Lock()
        self.q = queue.Queue(slots)
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def submit(self, key, value, n):
        with self.lock:
            if n <= 0 or n + self.pending > self.limit or self.q.full():
                self.count["skipped"] += 1
                return False
            self.pending += n
            self.peak = max(self.peak, self.pending)
            self.q.put_nowait((key, value, n))
            return True

    def run(self):
        while True:
            item = self.q.get()
            if item is None:
                self.q.task_done()
                return
            key, value, n = item
            try:
                ok = self.store.put(key, self.encode(value))
                self.count["saved" if ok else "not_stored"] += 1
            except Exception:
                self.count["errors"] += 1
            finally:
                del item, value
                with self.lock:
                    self.pending -= n
                self.q.task_done()

    def close(self):
        self.q.put(None)
        self.thread.join()
