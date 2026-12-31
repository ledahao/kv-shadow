"""Private, non-blocking vLLM hint transport. No token IDs, KV data or remote RPC."""

import json
import os
import re
import secrets
import select
import socket
import stat
import time
from collections import Counter, OrderedDict
from pathlib import Path

from .hardware import require_tier
from .native import private_dir
from .wire import parse

LIMIT = 128
MAX_WAIT_MS = 3000
DATAGRAM = 12288


def digest(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def pack(generation, ticket, keys, deadline):
    if not digest(generation) or not digest(ticket):
        raise ValueError("invalid hint binding")
    return json.dumps([generation, ticket, keys, deadline], allow_nan=False).encode()


class Channel:
    def __init__(self, directory, name=None):
        require_tier()
        self.path = private_dir(directory) / (name or ("ack-" + secrets.token_hex(8)))
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        try:
            for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
                if self.sock.getsockopt(socket.SOL_SOCKET, opt) < 2 * DATAGRAM:
                    self.sock.setsockopt(socket.SOL_SOCKET, opt, 2 * DATAGRAM)
            self.sock.bind(str(self.path))
            self.identity = self.path.lstat()
            self.peer = None
        except BaseException:
            self.sock.close()
            raise

    @staticmethod
    def same_socket(saved, current):
        return (stat.S_ISSOCK(current.st_mode) and current.st_uid == os.getuid()
                and current.st_nlink == 1 and os.path.samestat(saved, current)
                and saved.st_ctime_ns == current.st_ctime_ns)

    def submit(self, generation, ticket, keys, deadline):
        message = pack(generation, ticket, keys, deadline)
        if len(message) > DATAGRAM:
            return False
        try:
            path = self.path.parent / "prefetch.sock"
            peer = path.lstat()
            if (not self.same_socket(self.identity, self.path.lstat())
                    or not self.same_socket(self.peer or peer, peer)):
                return False
            if self.sock.sendto(message, str(path)) != len(message):
                return False
            # An engine restart must establish a new control stream. Never
            # silently rebind old tickets to the new owner of the same path.
            self.peer = peer
            return True
        except OSError:
            return False

    def bound(self):
        """A ready acknowledgement does not outlive its endpoint pair."""
        try:
            return (self.peer is not None and self.sock.fileno() >= 0
                    and self.same_socket(self.identity, self.path.lstat())
                    and self.same_socket(self.peer, (self.path.parent / "prefetch.sock").lstat()))
        except OSError:
            return False

    def receipts(self):
        for _ in range(32):
            try:
                data, address = self.sock.recvfrom(257)
            except BlockingIOError:
                return
            if (len(data) <= 256 and address == str(self.path.parent / "prefetch.sock")
                    and self.bound()):
                try:
                    ack = parse(data)
                except (ValueError, RecursionError, OSError):
                    continue
                if (isinstance(ack, list) and len(ack) == 3 and digest(ack[0])
                        and type(ack[1]) in (int, float) and 0 <= ack[1] <= time.monotonic()
                        and type(ack[2]) is bool):
                    yield ack

    def close(self):
        self.sock.close()
        try:
            if self.same_socket(self.identity, self.path.lstat()):
                self.path.unlink()
        except FileNotFoundError:
            pass


class Inbox(Channel):
    """One pending request per engine. No file access or thread creation per poll."""

    def __init__(self, directory, generation, capacity, block_bytes, layout=None):
        require_tier()
        if not digest(generation) or block_bytes <= 0:
            raise ValueError("invalid hint configuration")
        self.generation = generation
        self.layout = layout
        self.completed = []
        self.limit = min(LIMIT, min(32 << 20, capacity // 16) // block_bytes)
        super().__init__(directory, "prefetch.sock")
        self.active = None
        self.seen = OrderedDict()
        self.stats = Counter()
        self.next_at = 0
        self.reset_at = 0

    def pending(self):
        if self.active is not None or self.completed:
            return True
        if not self.limit or time.monotonic() < self.next_at:
            return False
        poll = select.poll()
        poll.register(self.sock, select.POLLIN)
        return bool(poll.poll(0))

    def receive(self, now):
        if now < self.next_at or not self.limit:
            return None
        try:
            raw, address = self.sock.recvfrom(DATAGRAM + 1)
        except BlockingIOError:
            return None
        try:
            if (len(raw) > DATAGRAM or not isinstance(address, str)
                    or Path(address).parent != self.path.parent
                    or not re.fullmatch(r"ack-[a-f0-9]{16}", Path(address).name)):
                raise ValueError()
            generation, ticket, keys, deadline = parse(raw)
            if self.layout is not None:
                if not isinstance(keys, dict) or keys["layout"] != self.layout.signature:
                    raise ValueError()
                keys = keys["chunks"]
                if not isinstance(keys, list) or not 0 < len(keys) <= self.limit:
                    raise ValueError()
                if any(type(g) is not int or g not in self.layout.ids or not digest(h)
                       for g, h in keys):
                    raise ValueError()
                keys = [tuple(row) for row in keys]
            elif isinstance(keys, list) and all(map(digest, keys)):
                keys = [(0, h) for h in keys]
            else:
                raise ValueError()
            if (generation != self.generation or not digest(ticket) or ticket in self.seen
                    or type(deadline) not in (float, int) or not 0 < deadline - now <= MAX_WAIT_MS / 1000
                    or deadline <= self.reset_at or not 0 < len(keys) <= self.limit
                    or len(set(keys)) != len(keys)):
                raise ValueError()
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
            self.stats["rejected"] += 1
            return None
        self.next_at = now + .25
        self.seen[ticket] = None
        self.reply = address, ticket
        self.waited = False
        if len(self.seen) > 256:
            self.seen.popitem(last=False)
        return ticket, keys, deadline

    def finished(self):
        result, self.completed = self.completed, []
        return result

    def poll(self, parent, context, offload_key, job_result=None):
        now = time.monotonic()
        if self.active is None:
            message = self.receive(now)
            if not message:
                return
            ticket, hashes, deadline = message
            req = context(req_id="kvshadow-" + ticket)
            keys = [offload_key(bytes.fromhex(h), group) for group, h in hashes]
            if len(set(keys)) != len(keys):
                self.stats["rejected"] += 1
                return
            parent.on_new_request(req)
            self.claimed = set()
            self.polls = 0
            self.active = (req, keys, deadline)
            self.stats["accepted"] += 1
        req, keys, deadline = self.active
        ready = False
        try:
            self.polls += 1
            if now >= deadline or self.polls > 128:
                self.stats["expired"] += 1
            else:
                # On split-phase engines lookup discovers a secondary hit.
                # Only claim secondary hits not already landing in primary.
                pending = False
                retry = False
                need = []
                for position, key in enumerate(keys):
                    state = parent.lookup(key, req).name
                    if state == "MISS":
                        self.stats["miss"] += 1
                        self.miss_index = position
                        # The isolated negative probe must show that every
                        # preceding key hit, without retaining any key data.
                        self.hits_before_miss = None if pending else position
                        break
                    if state in ("HIT_PENDING", "RETRY"):
                        if state == "RETRY":
                            retry = True
                        else:
                            if job_result is None:
                                self.waited = True
                            elif not parent.is_landing(key, req):
                                if key in self.claimed:
                                    raise ValueError("failed or evicted promotion")
                                need.append(key)
                        pending = True
                    elif state != "HIT":
                        raise ValueError("unknown native lookup state")
                else:
                    # A slow secondary lookup may yet return MISS. Resolve
                    # the whole slice before requesting any promotions.
                    if need and time.monotonic() >= deadline:
                        self.stats["expired"] += 1
                    elif retry:
                        return
                    elif need:
                        result = parent.claim_hits(need, req, promote=True)
                        # A concurrent hit can cause a job pin, including on
                        # partial rejection. Always give it back via JobResult.
                        if result.job is not None:
                            self.completed.append(job_result(job_id=result.job.job_id, success=True))
                        if result.missing_keys or result.rejected_keys:
                            raise ValueError("unavailable native chunks")
                        promoted = set(result.pending_keys)
                        # A concurrent primary hit may return a pinned job.
                        # Without a job every requested key must be pending.
                        if (len(promoted) != len(result.pending_keys)
                                or not promoted.issubset(need)
                                or (result.job is None and len(promoted) != len(need))
                                or not all(parent.is_landing(key, req) for key in promoted)):
                            raise ValueError("inconsistent native promotion receipt")
                        self.claimed.update(promoted)
                        self.waited = bool(self.claimed)
                        return
                    elif pending:
                        # Recheck the entire prefix on the next callback.
                        return
                    else:
                        ready = True
        except Exception:
            self.stats["failed"] += 1
        self.active = None
        # A failed cleanup disables the hook. It must not already have
        # acknowledged the promotion to the control stream.
        parent.on_request_finished(req)
        if ready:
            at = time.monotonic()
            if at >= deadline:
                self.stats["expired"] += 1
                return
            address, ticket = self.reply
            try:
                self.sock.sendto(json.dumps([ticket, at, self.waited]).encode(), address)
            except OSError:
                self.stats["failed"] += 1
            else:
                self.stats["ready"] += 1

    def reset(self):
        # Ignore queued datagrams for their maximum possible lifetime. A
        # manager handle is only valid during serve_external_requests().
        self.reset_at = time.monotonic() + 3
        self.next_at = self.reset_at
        if self.active:
            self.active = (*self.active[:2], 0)
