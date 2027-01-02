"""Single-writer private shadow sink. No raw messages, IDs or session handles on disk."""
import hashlib
import json
import os
import re
import selectors
import socketserver
import subprocess
import sys
import time
from collections import Counter, OrderedDict
from contextlib import suppress

from .blocks import chain
from .local import LocalServer, Writer, frame
from .tier import private
from .wire import parse

MAX_TICKETS = 512


class Receipts:
    def __init__(self):
        self.stats = Counter()
        self.pending = OrderedDict()
        self.recent = OrderedDict()

    def validate_ticket(self, ticket):
        if (not isinstance(ticket, str) or not re.fullmatch("[a-zA-Z0-9_-]{32}", ticket)
                or ticket in self.pending or ticket in self.recent):
            raise ValueError("invalid ticket")
        if len(self.pending) >= MAX_TICKETS:
            self.expire()
            if len(self.pending) >= MAX_TICKETS:
                self.stats["ticket_limit"] += 1
                raise ValueError("pending ticket limit")

    def remember(self, ticket):
        self.recent[ticket] = None
        self.recent.move_to_end(ticket)
        if len(self.recent) > MAX_TICKETS:
            self.recent.popitem(last=False)

    def issue(self, ticket, n, predicted, now):
        self.validate_ticket(ticket)
        self.stats["issued"] += 1
        self.remember(ticket)
        self.pending[ticket]=(now,n,predicted)

    def feedback(self,event):
        if not isinstance(event, dict) or event.keys() != {"ticket", "count", "cached"}:
            self.stats["unmatched"] += 1
            return
        ticket=event["ticket"]
        if not isinstance(ticket, str):
            self.stats["unmatched"] += 1
            return
        item=self.pending.get(ticket)
        q=event["cached"]
        if item and time.monotonic() - item[0] > 600:
            del self.pending[ticket]
            self.remember(ticket)
            self.stats["expired"] += 1
            return
        if (not item or (item[1] is not None and event["count"]!=item[1])
                or type(event["count"]) is not int or event["count"] <= 0
                or (q is not None and (type(q) is not int or not 0 <= q <= event["count"]))):
            self.stats["unmatched"]+=1
            return
        del self.pending[ticket]
        self.remember(ticket)
        if q is None:
            self.stats["unknown_cache"] += 1
            return
        predicted=item[2]
        self.stats["tp" if predicted and q else "fp" if predicted else "fn" if q else "tn"]+=1
        self.stats.update(dict(scored=1,actual_tokens=q,scored_inputs=event["count"],
                               exact=int(predicted==q),absolute_error=abs(predicted-q),
                               hit_correct=int(bool(predicted)==bool(q))))

    def expire(self):
        now = time.monotonic()
        while self.pending and now - next(iter(self.pending.values()))[0] > 600:
            self.remember(self.pending.popitem(last=False)[0])
            self.stats["expired"] += 1

    def report(self):
        self.expire()
        return self.snapshot()

    def snapshot(self):
        n=self.stats["scored"]
        issued=self.stats["issued"]
        positives=self.stats["tp"]+self.stats["fn"]
        alerts=self.stats["tp"]+self.stats["fp"]
        return dict(self.stats,scored_per_issued_pct=100*n/issued if issued else None,
                    recall_pct=100*self.stats["tp"]/positives if positives else None,
                    precision_pct=100*self.stats["tp"]/alerts if alerts else None,at=time.time(),mode="shadow",pending=len(self.pending),
                    token_exact_pct=100*self.stats["exact"]/n if n else None,
                    hit_accuracy_pct=100*self.stats["hit_correct"]/n if n else None,
                    paired_saving_pct=None)

class Forecast(Receipts):
    def __init__(self, revision, model):
        super().__init__()
        self.revision, self.model = revision, model
        self.scopes = OrderedDict()

    def validate_event(self, event):
        if (not isinstance(event, dict)
                or event.keys() - {"model", "count", "ticket", "scope", "request"}
                or not isinstance(event.get("scope"), str)
                or not re.fullmatch("[a-f0-9]{64}", event["scope"])
                or event.get("model") != self.model or not isinstance(event.get("request"), dict)
                or event["request"].get("model") != self.model
                or type(event.get("count")) is not int or not 0 < event["count"] <= 131073):
            raise ValueError("invalid forecast")
        if "ticket" in event:
            # Reserve capacity before tokenization. This single writer
            # cannot receive another ticket between validation and commit.
            self.validate_ticket(event["ticket"])

    def accept(self, event, ids, *, can_commit=None):
        self.validate_event(event)
        scope, n = event["scope"], event["count"]
        if (not isinstance(ids, list) or n != len(ids)
                or any(type(i) is not int or not 0 <= i < 2**31 for i in ids)):
            raise ValueError("invalid identity or token count")
        keys = list(chain("spark", self.revision, scope, ids, 16))
        now = time.monotonic()
        prior = self.scopes.get(scope)
        matched = 0
        if prior and now - prior[0] < 1800:
            for old, new in zip(prior[1], keys[:(n-1)//16]):
                if old != new:
                    break
                matched += 16
        # No updates until token validation, hashing and comparison are
        # complete. The writer or its drain budget can be lost during CPU work.
        if can_commit is not None and not can_commit():
            return None
        now = time.monotonic()
        while self.scopes and now - next(iter(self.scopes.values()))[0] >= 1800:
            self.scopes.popitem(last=False)
        if self.scopes.pop(scope, None):
            self.stats["repeat_scope"] += 1
        else:
            matched = 0
        self.scopes[scope] = now, keys
        while len(self.scopes) > 128 or sum(len(v[1]) for v in self.scopes.values()) > 65536:
            self.scopes.popitem(last=False)
        self.stats.update(dict(verified=1, inputs=n, predicted_prefix_tokens=matched))
        if ticket:=event.get("ticket"):
            self.issue(ticket,n,matched,now)
        return matched


class DrainExpired(TimeoutError):
    """The in-flight exchange outlived shutdown. Never reuse its pipe."""


def tokenize(child, body, timeout=5, drain_remaining=None):
    """One bounded exchange. Discard the pipe on timeout to avoid crossing requests."""
    deadline = time.monotonic() + timeout

    def time_left():
        # The selector may restart after SIGTERM or return a readable
        # frame after its deadline. Include JSON decoding in the budget.
        budget = drain_remaining() if drain_remaining else None
        if budget is not None and budget <= 0:
            raise DrainExpired()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("tokenizer timeout")
        if drain_remaining:
            remaining = min(remaining, .1 if budget is None else budget)
        return remaining

    with selectors.DefaultSelector() as selector:
        source, target = child.stdout.fileno(), child.stdin.fileno()
        os.set_blocking(target, False)
        os.set_blocking(source, False)
        selector.register(source, selectors.EVENT_READ)
        selector.register(target, selectors.EVENT_WRITE)
        pending = memoryview(body + b"\n")
        reply = bytearray()
        while True:
            events = selector.select(time_left())
            if not events:
                continue
            time_left()
            if pending:
                # Replies have no request ID. A frame before the terminating
                # newline cannot belong to this request, even if writable too.
                if any(key.fd == source for key, _ in events):
                    # EOF also appears as readable. Classify it the same
                    # way as a closed pipe after a complete request.
                    if not os.read(source, 1):
                        raise BrokenPipeError("tokenizer closed")
                    raise EOFError("unsolicited tokenizer output")
                pending = pending[os.write(target, pending):]
                if not pending:
                    selector.unregister(target)
            else:
                block = os.read(source, 65536)
                if not block:
                    raise BrokenPipeError("tokenizer closed")
                if len(reply) + len(block) > 2 << 20:
                    raise EOFError("invalid tokenizer frame")
                reply.extend(block)
                if b"\n" in block:
                    if not reply.endswith(b"\n") or reply.count(b"\n") != 1:
                        raise EOFError("invalid tokenizer frame")
                    ids = parse(reply)
                    time_left()
                    return ids


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        srv = self.server
        try:
            remaining = srv.remaining()
            if remaining <= 0:
                return
            event = parse(frame(self.connection, 3 << 20, min(.5, remaining)))
            if not isinstance(event, dict):
                raise ValueError("invalid message")
            if not srv.can_accept():
                return
            if "cached" in event:
                if srv.remaining() <= 0:
                    return
                srv.forecast.feedback(event)
            elif srv.drain_at is not None:
                srv.forecast.stats["rejected_during_drain"] += 1
            else:
                # Reject replays and model mismatches before sending a body
                # to the external tokenizer. Keep outstanding feedback live.
                srv.forecast.validate_event(event)
                body = json.dumps(event["request"], ensure_ascii=False, separators=(",", ":")).encode()
                # SIGTERM may arrive while validating or encoding a large
                # request. Finish only tokenization that has already started.
                # Encoding can outlive our summary, directory or listener.
                if not srv.can_accept():
                    return
                if srv.drain_at is not None:
                    srv.forecast.stats["rejected_during_drain"] += 1
                else:
                    try:
                        ids = tokenize(srv.child, body, 5, srv.drain_remaining)
                    except DrainExpired:
                        # Drain is irreversible. Only existing receipts can
                        # remain, and the child is torn down on loop exit.
                        srv.forecast.stats["late_during_drain"] += 1
                        srv.forecast.stats["skipped"] += 1
                        return
                    except (OSError, EOFError, ValueError, RecursionError) as error:
                        if srv.drain_at is not None and isinstance(error, (BrokenPipeError, TimeoutError)):
                            # No further tokenization is allowed. Keep the
                            # writer alive for already-issued tickets only.
                            reason = "timeout" if isinstance(error, TimeoutError) else "lost"
                            srv.forecast.stats[f"tokenizer_{reason}_during_drain"] += 1
                        else:
                            srv.stopping = srv.failed = True
                        raise
                    if srv.can_commit():
                        srv.forecast.accept(event, ids, can_commit=srv.can_commit)
        except (ValueError, TypeError, KeyError, OSError, AttributeError, RecursionError, EOFError):
            srv.forecast.stats["skipped"] += 1
        try:
            srv.save_summary()
        except (OSError, ValueError):
            srv.stopping = True
            srv.failed = True


class Sink(LocalServer):
    """Refuse to take over previous or externally replaced aggregate reports."""

    accept_feedback = True

    def __init__(self, writer, child, digest, model, drain_seconds=10):
        if type(drain_seconds) is not int or not 1 <= drain_seconds <= 600:
            raise ValueError("invalid drain interval")
        self.writer = writer
        self.child = child
        self.failed = False
        self.failure_reason = "shadow sink stopped after tokenizer or summary failure"
        self.drain_seconds = drain_seconds
        self.state = "running"
        self.forecast = Forecast(digest, model)
        self.summary = writer.root / "summary.json"
        self.identity = None
        if os.path.lexists(self.summary):
            raise ValueError("existing summary, archive it or use a new sink directory")
        if os.path.lexists(writer.root / "route.sock"):
            raise ValueError("use separate V6 and route directories")
        super().__init__(str(writer.root / "publish.sock"), Handler)

    def remaining(self):
        if self.drain_at is None:
            return self.drain_seconds
        return self.drain_seconds - (time.monotonic() - self.drain_at)

    def drain_remaining(self):
        return None if self.drain_at is None else self.remaining()

    def listener_lost(self):
        self.failed = self.stopping = True
        self.save_summary()
        super().listener_lost()

    def can_accept(self):
        return self.check_owner(self.tokenizer_exited())

    def check_owner(self, exited):
        # A connected stream outlives an unlink. Recheck ownership after
        # blocking reads and the last child poll, before mutating the forecast.
        try:
            self.check_summary()
            if not self.owns_listener():
                # Match the outer listener check even if the owner changed
                # while the drain notification or a frame was in flight.
                self.failure_reason = "listener removed or replaced"
            elif not exited or self.drain_at is not None:
                return True
            self.failed = self.stopping = True
            self.save_summary()
        except (OSError, ValueError):
            self.failed = self.stopping = True
        return False

    def ready_to_serve(self):
        # Publishing readiness can block on the Nexus pipe. Check both
        # before the notification and before accepting the first stream.
        return self.can_accept()

    def handle_timeout(self):
        # Detect a missing or replaced report even without incoming traffic.
        # An idle writer must not advertise a stale running/draining state.
        self.check_summary()
        if self.tokenizer_exited():
            self.save_summary()
            return
        before = len(self.forecast.pending)
        self.forecast.expire()
        if len(self.forecast.pending) != before:
            self.save_summary()

    def can_commit(self):
        exited = self.child is not None and self.child.poll() is not None
        if not self.check_owner(exited):
            return False
        if self.drain_at is None:
            return True
        # Old receipts can still arrive after the tokenizer exits.
        if self.remaining() <= 0:
            self.forecast.stats["late_during_drain"] += 1
        elif exited:
            self.forecast.stats["tokenizer_lost_during_drain"] += 1
        else:
            return True
        self.forecast.stats["skipped"] += 1
        return False

    def draining(self, notify):
        if self.state == "running":
            self.state = "draining"
            self.save_summary()
            if notify:
                # Publishing the summary can block or lose ownership.
                # Do not signal a handoff for a detached writer.
                if not self.can_accept():
                    return False
                notify("draining", pending=len(self.forecast.pending))
        # The notification can block while the listener is replaced.
        if not self.can_accept():
            return False
        self.forecast.expire()
        remaining = self.remaining()
        if self.forecast.pending and remaining > 0:
            self.timeout = min(.25, remaining)
            return True
        self.state = "timed_out" if self.forecast.pending else "drained"
        self.save_summary()
        # Publication can block. A replaced listener, directory or summary
        # during that final write must not authorize a successful handoff.
        self.can_accept()
        return False

    def tokenizer_exited(self):
        return self.drain_at is None and self.child is not None and self.child.poll() is not None

    def check_summary(self):
        self.writer.check()
        if self.identity is not None or os.path.lexists(self.summary):
            st = self.summary.lstat()
            if (self.identity is None or not os.path.samestat(self.identity, st)
                    or self.identity.st_ctime_ns != st.st_ctime_ns or st.st_nlink != 1):
                raise ValueError("foreign summary")

    def save_summary(self):
        if self.tokenizer_exited():
            self.failed = self.stopping = True
        self.check_summary()
        # Keep the same pending set used to decide the terminal state.
        stats = (self.forecast.snapshot() if self.state in ("timed_out", "drained")
                 else self.forecast.report())
        report = dict(stats, state="failed" if self.failed else self.state)
        self.identity = self.writer.replace("summary.json", json.dumps(report).encode(),
                                            expected=self.identity)


def serve(root, binary, tokenizer, digest, model, *, notify=None, drain_seconds=10):
    os.umask(0o077)
    root = private(root)
    with Writer(root) as writer, open(tokenizer,"rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError("tokenizer mismatch")
        f.seek(0)
        fd_dir = "/dev/fd" if sys.platform == "darwin" else "/proc/self/fd"
        with subprocess.Popen([binary, f"{fd_dir}/{f.fileno()}"], pass_fds=(f.fileno(),),
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL) as child:
            try:
                with Sink(writer, child, digest, model, drain_seconds) as server:
                    # Establish ownership of the aggregate before reporting
                    # readiness, even if the first request never arrives.
                    server.save_summary()
                    if server.failed:
                        raise RuntimeError("tokenizer exited during startup")
                    try:
                        server.run(notify)
                    except BaseException:
                        # A broken readiness/drain pipe must not leave an
                        # apparently live writer behind. Preserve the first
                        # error if another owner has replaced the report.
                        server.failed = server.stopping = True
                        with suppress(OSError, ValueError):
                            server.save_summary()
                        raise
                    if server.failed:
                        raise RuntimeError(server.failure_reason)
                    return server.state, len(server.forecast.pending)
            finally:
                child.terminate()
                try:
                    child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    child.kill()


if __name__ == "__main__":
    state, _ = serve(*sys.argv[1:])
    if state == "timed_out":
        sys.exit(1)
