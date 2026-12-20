"""Local metadata only. One namespace per replica; events never authorize a KV load."""

import atexit
import hashlib
import json
import os
import socket
import sqlite3
import time
from pathlib import Path


class Index:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.executescript("""create table if not exists blocks(ns text,h text,parent text,k integer,n integer,ts integer,primary key(ns,h,k));
  create index if not exists expiry on blocks(ts);""")

    def apply(self, x):
        keys = [
            "engine",
            "tenant",
            "model_digest",
            "tokenizer",
            "layout",
            "dtype",
            "adapter",
            "replica",
            "epoch",
            "group",
            "block_size",
            "ranks",
        ]
        ids = [x[k] for k in keys]
        if not all(isinstance(i, str) and 0 < len(i) <= 256 for i in ids[:-2]):
            raise ValueError()
        ranks = x["ranks"]
        n = x["block_size"]
        k = x["rank"]
        op = x["op"]
        if not all(type(i) is int for i in (ranks, k, n)) or not (
            1 <= ranks <= 4096 and 0 <= k < ranks and 0 < n <= 1048576
        ):
            raise ValueError()
        ns = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        db = self.db
        now = int(time.time())
        p = x.get("parent", "")
        hit = 0
        with db:
            if op == "clear":
                db.execute("delete from blocks where ns=? and k=?", (ns, k))
                return 0
            if op not in ("store", "drop", "lookup"):
                raise ValueError()
            if not isinstance(x["hashes"], list):
                raise ValueError("hashes must be an array")
            for h in x["hashes"]:
                if not isinstance(h, str) or not 0 < len(h) <= 256:
                    raise ValueError()
                if op == "store":
                    db.execute(
                        "insert or replace into blocks values(?,?,?,?,?,?)", (ns, h, p, k, n, now)
                    )
                if op == "drop":
                    db.execute("delete from blocks where ns=? and h=? and k=?", (ns, h, k))
                if op == "lookup":
                    if (
                        db.execute(
                            "select count(*) from blocks where ns=? and h=? and parent=? and ts>?",
                            (ns, h, p, now - 3600),
                        ).fetchone()[0]
                        != ranks
                    ):
                        break
                    hit += n
                p = h
            if op == "store":
                db.execute(
                    "delete from blocks where rowid in (select rowid from blocks order by ts desc limit -1 offset 50000)"
                )
        return hit


def serve():
    os.umask(0o077)
    Path("run").mkdir(exist_ok=True)
    db = Index("run/catalog.db")
    path = Path("run/metadata.sock")
    if path.exists():
        raise SystemExit("Socket exists. Check the running process before removing a stale socket.")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.bind(str(path))
        atexit.register(path.unlink, missing_ok=True)
        s.listen(16)
        while True:
            c, _ = s.accept()
            with c:
                c.settimeout(2)
                try:
                    x = json.loads(c.makefile("rb").readline(262144))
                    c.sendall(json.dumps({"shadow_tokens": db.apply(x)}).encode() + b"\n")
                except Exception:
                    try:
                        c.sendall(b'{"error":"invalid"}\n')
                    except OSError:
                        pass


if __name__ == "__main__":
    serve()
