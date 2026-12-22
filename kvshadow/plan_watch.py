"""Live Spark planner canary. Only forecast when the completion isn't yet readable."""
import math
import os
import re
import sys
import secrets
import time
from collections import Counter
from pathlib import Path

from .agent_sink import Receipts
from .front import PLAN, FRONT, RANK
from .nexus import publish


class Watch:
    def __init__(self):
        self.pending = {}
        self.count = Counter()
        self.last = -1
        self.receipts = Receipts()

    def feed(self, lines, now):
        # Completed in this poll? Do not count as an advance prediction.
        done = set()
        for line in lines:
            if m := FRONT.match(line):
                done.add(m[1])
                row = self.pending.get(m[1])
                if row and row["session"] == m[2]:
                    row["front"] = (int(m[3]), int(m[4]), int(m[5]), float(m[7])*1000)
        for line in lines:
            m = PLAN.match(line)
            if not m:
                continue
            if int(m[1]) <= self.last:
                self.pending.clear()
                self.receipts.pending.clear()
                self.count["out_of_order"] += 1
            self.last = int(m[1])
            self.count["plans"] += 1
            if m[1] in done:
                self.count["too_late"] += 1
                continue
            common = re.search(r"(\d+) ids in common",m[3])
            if common:
                n = int(common[1])
                predicted = n if "in place" in m[3] else n // 1024 * 1024
            elif "new:" in m[3]:
                predicted = 0
            else:
                self.count["unknown"] += 1
                continue
            if len(self.pending) >= 256:
                dropped=self.pending.pop(next(iter(self.pending)))
                self.receipts.pending.pop(dropped["ticket"],None)
                self.count["evicted"] += 1
            ticket=secrets.token_hex(16)
            self.receipts.issue(ticket,None,predicted,time.monotonic())
            self.pending[m[1]] = dict(session=m[2], predicted=predicted, at=now,ticket=ticket)
            self.count["issued"] += 1

    def check(self, lines, now):
        for line in lines:
            m = RANK.match(line)
            if m and m[1] in self.pending:
                self.pending[m[1]]["rank"] = (int(m[3]), int(m[4]), int(m[7]), float(m[6]))
        for key, row in list(self.pending.items()):
            if now-row["at"]>600:
                self.count["expired"] += 1
            elif "front" in row and "rank" in row:
                n,q,out,ttft = row["front"]
                prefill = row["rank"][3]
                if (row["rank"][:3] != (n,q,out) or not 0 <= q < n or
                        not all(math.isfinite(x) and x >= 0 for x in (ttft,prefill))):
                    self.count["mismatch"] += 1
                else:
                    self.receipts.feedback(dict(ticket=row["ticket"],count=n,cached=q))
                    guess = row["predicted"]
                    self.count.update(dict(verified=1, exact=int(q==guess),
                          hit_correct=int(bool(q)==bool(guess)), abs_error=abs(q-guess),
                          cached=q, inputs=n, ttft_ms=ttft, prefill_ms=prefill))
            else:
                continue
            self.receipts.pending.pop(row["ticket"],None)
            self.pending.pop(key)

    def summary(self):
        c = self.count
        n = c["verified"]
        return dict(mode="shadow", source="dsfront_plan",feedback=self.receipts.report(), at=time.time(), pending=len(self.pending), counts=dict(c),
                    exact_pct=100*c["exact"]/n if n else None,
                    hit_accuracy_pct=100*c["hit_correct"]/n if n else None,
                    mae=c["abs_error"]/n if n else None,paired_saving_pct=None)


def tail(f):
    lines=[]
    end=os.fstat(f.fileno()).st_size
    if end-f.tell() > 1<<20 or end < f.tell():
        raise ValueError("reset cursor")
    while f.tell() < end:
        pos=f.tell()
        line=f.readline(min(end-pos,65536))
        if not line.endswith(b"\n"):
            f.seek(pos)
            break
        lines.append(line.decode(errors="replace"))
    return lines


def main(folder, dest):
    os.umask(0o077)
    deadline=time.monotonic()+72*3600
    paths=[folder/"dsfront.log",folder/"rank.0.log"]
    while time.monotonic()<deadline:
        try:
            with paths[0].open("rb") as front, paths[1].open("rb") as rank:
                watch=Watch()
                for f in (front,rank):
                    f.seek(0,2)
                stamp=0
                while time.monotonic()<deadline:
                    now=time.monotonic()
                    if now-stamp>=15:
                        if not all(os.path.samestat(os.fstat(f.fileno()),p.stat())
                                   for f,p in zip((front,rank),paths)):
                            break
                        publish(dest,watch.summary())
                        stamp=now
                    # Exclude completions already in the rank poll before recording a plan.
                    engine=tail(rank)
                    batch=tail(front)
                    finished={m[1] for s in engine if (m:=RANK.match(s))}
                    watch.feed([s for s in batch if not ((m:=PLAN.match(s)) and m[1] in finished)],now)
                    watch.check(engine,now)
                    time.sleep(.1)
        except (OSError,ValueError):
            time.sleep(10)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
