"""Private, single-writer KV store. Immutable NVMe backing with a bounded RAM LRU."""

import fcntl
import hashlib
import json
import mmap
import os
import re
import shutil
import socket
import tempfile
import threading
import time
from collections import Counter, OrderedDict
from pathlib import Path

from .hardware import require_tier, restricted


def prefix(domain, revision, salt, ids):
    if not domain or not revision or not salt or not ids:
        raise ValueError("missing cache identity")
    return hashlib.sha256(
        json.dumps([domain, revision, salt, list(ids)], separators=(",", ":")).encode()
    ).hexdigest()


def private(root):
    root = Path(root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.resolve() != root or root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise ValueError("private absolute directory required")
    return root


def path(root, key):
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("bad key")
    return root / (key + ".kv")


def hint(root, key, wait_ms, *, nonblocking=False):
    """Trusted local agent only. Return immediately after queueing a bounded hint."""
    if restricted():
        return False
    root = private(root)
    if not 10 <= wait_ms <= 60000 or not path(root, key).is_file():
        return False
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
        s.settimeout(0 if nonblocking else 0.01)
        s.sendto(
            f"{key} {time.monotonic_ns() + int(wait_ms * 1e6)}".encode(), str(root / "hint.sock")
        )
    return True


class Tier:
    def __init__(self, root, ram, disk, reserve=8 << 30, listen=False, audit=False, ttl=None):
        require_tier()
        if not 0 < ram <= disk or reserve < 0:
            raise ValueError("invalid limits")
        self.root = private(root)
        self.owner = (self.root / "owner").open("a")
        try:
            fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.owner.close()
            raise
        self.promote_writes = True
        self.audit = audit
        self.ttl = ttl
        self.ram, self.disk, self.reserve = ram, disk, reserve
        self.hot = OrderedDict()
        self.lock = threading.RLock()
        self.count = Counter()
        self.stop = threading.Event()
        self.thread = None
        self.ready = {}
        for f in self.root.glob(".stage-*"):
            f.unlink()
        files = sorted(self.root.glob("*.kv"), key=lambda f: f.stat().st_mtime_ns)
        self.sizes = OrderedDict((f.stem, f.stat().st_size) for f in files)
        self.used = sum(self.sizes.values())
        self.trim(0)
        if listen:
            self.addr = self.root / "hint.sock"
            self.addr.unlink(missing_ok=True)
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            self.sock.bind(str(self.addr))
            self.sock.settimeout(0.2)
            self.thread = threading.Thread(target=self.listen, daemon=True)
            self.thread.start()

    def trace(self, event, key):
        if self.audit:
            with (self.root / "events").open("a") as f:
                f.write(f"{time.monotonic_ns()} {event} {key}\n")

    def listen(self):
        while not self.stop.is_set():
            try:
                key, deadline = self.sock.recv(128).decode().split()
                remaining = int(deadline) - time.monotonic_ns()
                if not 0 < remaining <= 60_000_000_000:
                    continue
                self.get(key, int(deadline))
            except socket.timeout:
                pass
            except (OSError, ValueError):
                self.count["hint_errors"] += 1

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()
            self.sock.close()
            self.addr.unlink(missing_ok=True)
        self.hot.clear()
        self.owner.close()

    def discard(self, key):
        path(self.root, key).unlink(missing_ok=True)
        self.used -= self.sizes.pop(key, 0)
        self.evict(key)

    def trim(self, need):
        while self.used + need > self.disk:
            self.discard(next(iter(self.sizes)))
            self.count["disk_evictions"] += 1

    def evict(self, key):
        self.hot.pop(key, None)
        self.ready.pop(key, None)

    def promote(self, key, value):
        while self.hot and sum(map(len, self.hot.values())) + len(value) > self.ram:
            self.evict(next(iter(self.hot)))
            self.count["ram_evictions"] += 1
        self.hot[key] = value

    def put(self, key, data):
        f = path(self.root, key)
        if not 0 < len(data) <= self.ram:
            return False
        digest = hashlib.sha256(data).digest()
        size = ((len(data) + 40 + 4095) // 4096) * 4096
        with self.lock:
            if f.exists():
                if self.ttl is None or time.time() - f.stat().st_mtime < self.ttl:
                    return False
                self.discard(key)
            if size > self.disk or shutil.disk_usage(self.root).free < size + self.reserve:
                return False
            self.trim(size)
            with tempfile.NamedTemporaryFile(dir=self.root, prefix=".stage-", delete=False) as tmp:
                stage = Path(tmp.name)
                try:
                    tmp.write(len(data).to_bytes(8, "little") + digest)
                    tmp.write(data)
                    tmp.write(bytes(size - len(data) - 40))
                    tmp.flush()
                    os.fsync(tmp.fileno())
                    os.replace(stage, f)
                finally:
                    stage.unlink(missing_ok=True)
            self.used += size - self.sizes.get(key, 0)
            self.sizes[key] = size
            self.count["written"] += size
            if self.promote_writes:
                self.promote(key, bytes(data))
            self.trace("store", key)
            return True

    def get(self, key, deadline=None):
        f = path(self.root, key)
        with self.lock:
            if deadline and time.monotonic_ns() >= deadline:
                return None
            if self.ttl and f.exists() and time.time() - f.stat().st_mtime >= self.ttl:
                self.discard(key)
                return None
            if key in self.hot:
                self.hot.move_to_end(key)
                if not deadline:
                    self.count["ram_hits"] += 1
                    if self.ready.pop(key, None):
                        self.count["prefetched_hits"] += 1
                        self.trace("hit", key)
                return self.hot[key]
            if not f.exists():
                return None
            fd = os.open(f, os.O_RDONLY | os.O_DIRECT | os.O_NOFOLLOW)
            try:
                size = os.fstat(fd).st_size
                if not 0 < size <= self.ram + 4135 or size % 4096:
                    raise ValueError("invalid file length")
                with mmap.mmap(-1, size) as buf:
                    if os.preadv(fd, [buf], 0) != size:
                        raise OSError("short direct read")
                    n = int.from_bytes(buf[:8], "little")
                    data = buf[40 : 40 + n]
                    if (
                        not 0 < n == len(data) <= self.ram
                        or hashlib.sha256(data).digest() != buf[8:40]
                    ):
                        raise ValueError("invalid payload")
            except ValueError:
                self.count["corrupt"] += 1
                self.discard(key)
                return None
            finally:
                os.close(fd)
            self.count["read"] += size
            os.utime(f, None)
            self.sizes.move_to_end(key)
            self.promote(key, data)
            if deadline:
                self.ready[key] = time.monotonic_ns()
                event = "early" if self.ready[key] < deadline else "late"
                self.count[event] += 1
                self.trace(event, key)
            else:
                self.count["demand"] += 1
                self.trace("demand", key)
            return data
