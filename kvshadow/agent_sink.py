"""Single-writer private shadow sink. No raw messages, IDs or session handles on disk."""
import hashlib
import json
import os
import re
import socketserver
import subprocess
import sys
import tempfile
import time
from collections import Counter, OrderedDict
from pathlib import Path

from .blocks import chain
from .tier import private


class Receipts:
    def __init__(self):
        self.stats = Counter()
        self.pending = OrderedDict()

    def issue(self, ticket, n, predicted, now):
        if not re.fullmatch("[a-zA-Z0-9_-]{32}", ticket) or ticket in self.pending:
            raise ValueError("invalid ticket")
        self.stats["issued"] += 1
        self.pending[ticket]=(now,n,predicted)
        if len(self.pending)>512:
            self.pending.popitem(last=False)
            self.stats["evicted"]+=1

    def feedback(self,event):
        ticket=event["ticket"]
        item=self.pending.pop(ticket,None)
        q=event["cached"]
        if (not item or time.monotonic()-item[0]>600 or (item[1] is not None and event["count"]!=item[1])
                or type(event["count"]) is not int or event["count"] <= 0
                or (q is not None and (type(q) is not int or not 0 <= q <= event["count"]))):
            self.stats["unmatched"]+=1
            return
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
                srv.child.stdin.write(body+b"\n")
                srv.child.stdin.flush()
                line = srv.child.stdout.readline(2 << 20)
                if not line.endswith(b"\n"):
                    raise EOFError("tokenizer stopped")
                srv.forecast.accept(event, json.loads(line))
        except (ValueError, TypeError, KeyError, OSError, AttributeError):
            srv.forecast.stats["skipped"] += 1
        with tempfile.NamedTemporaryFile(dir=srv.root,delete=False) as f:
            f.write(json.dumps(srv.forecast.report()).encode())
        os.replace(f.name,srv.root/"summary.json")


def serve(root, binary, tokenizer, digest, model):
    os.umask(0o077)
    root = private(root)
    with open(tokenizer,"rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError("tokenizer mismatch")
        f.seek(0)
        with subprocess.Popen([binary, f"/proc/self/fd/{f.fileno()}"], pass_fds=(f.fileno(),),
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL) as child:
            try:
                with socketserver.UnixStreamServer(str(root/"publish.sock"),Handler) as server:
                    server.child, server.root = child, root
                    server.forecast = Forecast(digest,model)
                    server.serve_forever()
            finally:
                child.terminate()


if __name__ == "__main__":
    serve(*sys.argv[1:])
