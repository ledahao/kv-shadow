"""Read rank-zero counters without saving input text or token IDs."""

import argparse
import collections
import json
import os
import re
import sqlite3
import time
from pathlib import Path

from .pool import parse_header


def connect(path):
    db = sqlite3.connect(path)
    db.execute(
        "create table if not exists events(epoch text,i integer,n integer,q integer,p integer,kind text,ms real,sn integer,primary key(epoch,i))"
    )
    db.execute(
        "create table if not exists cursor(path text primary key,ino integer,off integer,epoch text,pool real,pending text)"
    )
    columns = {row[1] for row in db.execute("pragma table_info(events)")}
    for name, typ in (("generated", "integer"), ("decode_ms", "real"), ("outcome", "text")):
        if name not in columns:
            db.execute(f"alter table events add column {name} {typ}")
    db.execute("create table if not exists startup(epoch text primary key, header text)")
    return db


start = re.compile(r"req (\d+) restart: (.*?); reused")
done = re.compile(
    r"req (\d+) session \w+: prompt (\d+), reused (\d+) \((\w+)\), prefill (\d+(?:\.\d+)?) ms.*?(\d+) window snapshots"
)


finish = re.compile(
    r"(\d+) tokens in (\d+(?:\.\d+)?) ms \([^)]*\), (stop|length|cancelled|context|error);"
)


def ingest(db, f, max_bytes=None):
    with f.open("rb") as fd:
        st = os.fstat(fd.fileno())
        row = db.execute("select * from cursor where path=?", (str(f.resolve()),)).fetchone()
        off, epoch, pool, pending = (0, "", None, {})
        if row and row[1] == st.st_ino and st.st_size >= row[2]:
            off, epoch, pool = row[2:5]
            pending = json.loads(row[5])
        fd.seek(off)
        if not epoch:
            epoch = str(f.resolve()) + "-" + str(st.st_ino) + "-" + str(time.time_ns())
        end = min(st.st_size, off + max_bytes) if max_bytes else st.st_size
        while fd.tell() < end:
            pos = fd.tell()
            line = fd.readline(1 << 20)
            if len(line) == 1 << 20 and not line.endswith(b"\n"):
                # Skip oversized records in bounded chunks, even across polls.
                pending["_skip"] = True
                continue
            if not line.endswith(b"\n"):
                fd.seek(pos)
                break
            if pending.pop("_skip", False):
                continue
            s = line.decode(errors="replace")
            if s.startswith("model: ") and "session slots" in s:
                pending["_slots"] = s.startswith(
                    "model: 16 session slots, 4 of 1048576 positions and 12 of 131072 ("
                )
            if s.startswith("rank 0: prefill buffers"):
                pending["_prefill"] = "for 8192-row chunks:" in s
            if "req " not in s and not s.startswith("session store: "):
                continue
            if s.startswith("session store: "):
                compatible = pending.pop("_slots", False) and pending.get("_prefill", False)
                pending.pop("_prefill", None)
                if (
                    pool is not None
                    or db.execute("select 1 from events where epoch=? limit 1", (epoch,)).fetchone()
                ):
                    epoch = str(time.time_ns())
                pending.clear()
                try:
                    header = parse_header(s)
                    header["compatible_workspace"] = compatible
                except ValueError:
                    header = {}
                pool = header.get("actual")
                db.execute(
                    "insert or replace into startup values(?,?)", (epoch, json.dumps(header))
                )
            m = start.search(s) if " restart: " in s else None
            if m:
                t = m[2]
                p = re.search(r"common prefix (\d+)", t)
                reason = next(
                    (
                        v
                        for k, v in [
                            ("no base named", "no_base"),
                            ("no restart point up to", "unusable"),
                            ("no restart point", "no_snapshot"),
                            ("does not hold", "absent"),
                            ("under its first", "before_first"),
                            ("usable", "unusable"),
                        ]
                        if k in t
                    ),
                    "other",
                )
                pending[m[1]] = (int(p[1]) if p else 0, reason)
            m = done.search(s) if "window snapshots" in s else None
            if m:
                p, k = pending.pop(m[1], (0, "unknown"))
                if not 0 <= int(m[3]) <= int(m[2]) or not int(m[2]):
                    continue
                result = finish.search(s)
                db.execute(
                    "insert or ignore into events(epoch,i,n,q,p,kind,ms,sn,generated,decode_ms,outcome) "
                    "values(?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        epoch,
                        int(m[1]),
                        int(m[2]),
                        int(m[3]),
                        p,
                        k if m[4] == "cold" else m[4],
                        float(m[5]),
                        int(m[6]),
                        int(result[1]) if result else None,
                        float(result[2]) if result else None,
                        result[3] if result else None,
                    ),
                )
        if row and row[1] == st.st_ino and row[2] == fd.tell() and row[3] == epoch:
            return epoch, pool
        db.execute(
            "insert or replace into cursor values(?,?,?,?,?,?)",
            (
                str(f.resolve()),
                st.st_ino,
                fd.tell(),
                epoch,
                pool,
                json.dumps(dict(list(pending.items())[-512:])),
            ),
        )
        return epoch, pool


def report(db, epoch, pool):
    rows = db.execute(
        "select n,q,p,kind,ms,sn from events where epoch=? order by i desc limit 50000", (epoch,)
    ).fetchall()
    out = {"pool_GiB": pool, "pool_blocked": pool == 0}
    for lo in (0, 8192):
        a = [r for r in rows if r[0] >= lo]
        if not a:
            continue
        c = [r for r in a if not r[1]]
        candidates = [r for r in c if r[3] in ("no_snapshot", "before_first", "unusable")]

        def sim(step):
            # hypothetical complete encoder snapshots, reserve 128 positions for decoder replay
            qs = [max(0, min(p, n - 128) // step * step) for n, q, p, k, t, s in candidates]
            return dict(
                anchors=collections.Counter(x for x in qs if x > 0).most_common(4),
                eligible=sum(x > 0 for x in qs),
                tokens=sum(qs),
                large=sum(x >= 8192 for x in qs),
            )

        out[str(lo)] = dict(
            requests=len(a),
            tokens=sum(r[0] for r in a),
            reused=sum(r[1] for r in a),
            cold=len(c),
            cold_ms=round(sum(r[4] for r in c), 2),
            total_ms=round(sum(r[4] for r in a), 2),
            snapshots_nonzero=sum(r[5] > 0 for r in a),
            kinds=dict(collections.Counter(r[3] for r in a)),
            what_if_nonzero_pool={step: sim(step) for step in (256, 512, 1024, 2048)},
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path, default=Path("run"))
    parser.add_argument("--interval", type=int, default=0, help="poll seconds, 0 for a single pass")
    args = parser.parse_args()
    if args.interval < 0:
        parser.error("negative interval")
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=True)
    db = connect(args.out / "shadow.db")
    while True:
        try:
            with db:
                epoch, pool = ingest(db, args.log)
                db.execute(
                    "delete from events where rowid <= (select max(rowid)-100000 from events)"
                )
            out = report(db, epoch, pool)
            out["updated"] = time.time()
            tmp = args.out / "report.tmp"
            tmp.write_text(json.dumps(out, indent=2))
            tmp.replace(args.out / "report.json")
            if not args.interval:
                print(json.dumps(out, indent=2))
                break
        except OSError:
            if not args.interval:
                raise
            print("Log or report unavailable, retrying", flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
