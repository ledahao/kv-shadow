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

from .blocks import chain
from .local import LocalServer, Writer
from .tier import private


class Receipts:
    def __init__(self):
        self.stats = Counter()
        self.pending = OrderedDict()
        self.recent = OrderedDict()

    def validate_ticket(self, ticket):
        if (not isinstance(ticket, str) or not re.fullmatch("[a-zA-Z0-9_-]{32}", ticket)
                or ticket in self.pending or ticket in self.recent):
            raise ValueError("invalid ticket")

    def issue(self, ticket, n, predicted, now):
        self.validate_ticket(ticket)
        self.stats["issued"] += 1
        self.recent[ticket] = None
        if len(self.recent) > 512:
            self.recent.popitem(last=False)
        self.pending[ticket]=(now,n,predicted)
        if len(self.pending)>512:
            self.pending.popitem(last=False)
            self.stats["evicted"]+=1

    def feedback(self,event):
        ticket=event["ticket"]
        item=self.pending.get(ticket)
        q=event["cached"]
        if item and time.monotonic() - item[0] > 600:
            del self.pending[ticket]
            self.stats["expired"] += 1
            return
        if (not item or (item[1] is not None and event["count"]!=item[1])
                or type(event["count"]) is not int or event["count"] <= 0
                or (q is not None and (type(q) is not int or not 0 <= q <= event["count"]))):
            self.stats["unmatched"]+=1
            return
        del self.pending[ticket]
        if q is None:
            self.stats["unknown_cache"] += 1
            return
        predicted=item[2]
        self.stats["tp" if predicted and q else "fp" if predicted else "fn" if q else "tn"]+=1
        self.stats.update(dict(scored=1,actual_tokens=q,scored_inputs=event["count"],
                               exact=int(predicted==q),absolute_error=abs(predicted-q),
                               hit_correct=int(bool(predicted)==bool(q))))

    def report(self):
        now = time.monotonic()
        while self.pending and now - next(iter(self.pending.values()))[0] > 600:
            self.pending.popitem(last=False)
            self.stats["expired"] += 1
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

    def accept(self, event, ids):
        if "ticket" in event:
            self.validate_ticket(event["ticket"])
        scope, n = event["scope"], event["count"]
        if (not re.fullmatch("[a-f0-9]{64}", scope) or event["model"] != self.model
                or event["request"]["model"] != self.model or type(n) is not int
                or not isinstance(ids, list) or not 0 < n == len(ids) <= 131073
                or any(type(i) is not int or not 0 <= i < 2**31 for i in ids)):
            raise ValueError("invalid identity or token count")
        now = time.monotonic()
        while self.scopes and now - next(iter(self.scopes.values()))[0] >= 1800:
            self.scopes.popitem(last=False)
        prior = self.scopes.pop(scope, None)
        keys = list(chain("spark", self.revision, scope, ids, 16))
        matched = 0
        if prior:
            self.stats["repeat_scope"] += 1
            for old, new in zip(prior[1], keys[:(n-1)//16]):
                if old != new:
                    break
                matched += 16
        self.scopes[scope] = now, keys
        while len(self.scopes) > 128 or sum(len(v[1]) for v in self.scopes.values()) > 65536:
            self.scopes.popitem(last=False)
        self.stats.update(dict(verified=1, inputs=n, predicted_prefix_tokens=matched))
        if ticket:=event.get("ticket"):
            self.issue(ticket,n,matched,now)
        return matched


def tokenize(child, body, timeout=5):
    """One bounded exchange. Discard the pipe on timeout to avoid crossing requests."""
    deadline = time.monotonic() + timeout
    with selectors.DefaultSelector() as selector:
        source, target = child.stdout.fileno(), child.stdin.fileno()
        os.set_blocking(target, False)
        os.set_blocking(source, False)
        selector.register(target, selectors.EVENT_WRITE)
        pending = memoryview(body + b"\n")
        reply = bytearray()
        while (remaining := deadline - time.monotonic()) > 0 and selector.select(remaining):
            if pending:
                pending = pending[os.write(target, pending):]
                if not pending:
                    selector.unregister(target)
                    selector.register(source, selectors.EVENT_READ)
            else:
                block = os.read(source, 65536)
                if not block or len(reply) + len(block) > 2 << 20:
                    raise EOFError("invalid tokenizer frame")
                reply.extend(block)
                if b"\n" in block:
                    if not reply.endswith(b"\n") or reply.count(b"\n") != 1:
                        raise EOFError("invalid tokenizer frame")
                    return json.loads(reply)
    raise TimeoutError("tokenizer timeout")


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        srv = self.server
        self.connection.settimeout(.5)
        try:
            raw = self.rfile.readline(3 << 20)
            if not raw.endswith(b"\n"):
                raise ValueError("truncated")
            event = json.loads(raw)
            if "cached" in event:
                srv.forecast.feedback(event)
            else:
                body = json.dumps(event["request"], ensure_ascii=False, separators=(",", ":")).encode()
                try:
                    ids = tokenize(srv.child, body)
                except (OSError, EOFError, ValueError, RecursionError):
                    srv.stopping = True
                    srv.failed = True
                    raise
                srv.forecast.accept(event, ids)
        except (ValueError, TypeError, KeyError, OSError, AttributeError, RecursionError, EOFError):
            srv.forecast.stats["skipped"] += 1
        try:
            srv.save_summary()
        except (OSError, ValueError):
            srv.stopping = True
            srv.failed = True


class Sink(LocalServer):
    """Refuse to take over previous or externally replaced aggregate reports."""

    def __init__(self, writer, child, digest, model):
        self.writer = writer
        self.child = child
        self.failed = False
        self.forecast = Forecast(digest, model)
        self.summary = writer.root / "summary.json"
        self.identity = None
        if os.path.lexists(self.summary):
            raise ValueError("existing summary, archive it or use a new sink directory")
        super().__init__(str(writer.root / "publish.sock"), Handler)

    def save_summary(self):
        self.writer.check()
        if os.path.lexists(self.summary):
            st = self.summary.lstat()
            if (self.identity is None or not os.path.samestat(self.identity, st)
                    or self.identity.st_ctime_ns != st.st_ctime_ns or st.st_nlink != 1):
                raise ValueError("foreign summary")
        self.identity = self.writer.replace(
            "summary.json", json.dumps(self.forecast.report()).encode())


def serve(root, binary, tokenizer, digest, model):
    os.umask(0o077)
    root = private(root)
    with Writer(root) as writer, open(tokenizer,"rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError("tokenizer mismatch")
        f.seek(0)
        with subprocess.Popen([binary, f"/proc/self/fd/{f.fileno()}"], pass_fds=(f.fileno(),),
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL) as child:
            try:
                with Sink(writer, child, digest, model) as server:
                    server.run()
                    if server.failed:
                        raise RuntimeError("shadow sink stopped after tokenizer or summary failure")
            finally:
                child.terminate()
                try:
                    child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    child.kill()


if __name__ == "__main__":
    serve(*sys.argv[1:])
