"""One private engine, randomized prompts paired in alternating order."""

import random
import time
from statistics import median

from kvshadow.agent import hint
from kvshadow.nexus import publish


def wait_log(path, offset, needle):
    for _ in range(100):
        with path.open("rb") as f:
            f.seek(offset)
            data = f.read().decode(errors="replace")
        if needle in data:
            return data
        time.sleep(0.05)
    raise RuntimeError("missing trial evidence: " + needle)


def summarize(rows):
    if not rows or len(rows) % 2:
        raise ValueError("incomplete pairs")
    diffs = []
    for i in range(0, len(rows), 2):
        arms = {x["arm"]: x for x in rows[i : i + 2]}
        a, b = arms["baseline"], arms["warm"]
        if (
            any(a[k] != b[k] for k in ("pair", "ids", "reason", "cached", "wait_ms", "prompt"))
            or a["cached"] <= 0
        ):
            raise ValueError("inconsistent pair")
        diffs.append(a["ttft_ms"] - b["ttft_ms"])
    return dict(
        pairs=len(diffs),
        median_delta_ms=median(diffs),
        wins=sum(x > 0 for x in diffs),
        baseline_ms=median(x["ttft_ms"] for x in rows if x["arm"] == "baseline"),
        warm_ms=median(x["ttft_ms"] for x in rows if x["arm"] == "warm"),
    )


def measure_agent(e, root, state):
    log = root / "paired.log"
    sock = root / "paired.sock"
    pid = int((root / "trial.pid").read_text())
    startup = wait_log(log, 0, "kept between requests")
    for text in (
        "4 of 1048576 positions and 12 of 131072",
        "disk tier: 4.0 GiB",
        "session store: 1.00 GiB",
        "1024-row chunks",
    ):
        if text not in startup:
            raise RuntimeError(text)
    rng = random.Random(623)
    rows = []
    for pair in range(12):
        tokens = [rng.randrange(300, 9000) for _ in range(12288)]
        follow = tokens + [301, 302, 303, 304]
        wait_ms = (500, 1500)[(pair // 2) % 2]
        for arm in ("baseline", "warm") if pair % 2 == 0 else ("warm", "baseline"):
            sid = 100 + len(rows)
            state("testing", profile=arm, pair=pair, wait_ms=wait_ms)
            initial = e.run(sid, tokens, max_new=8)
            if initial["error"] or initial["cached"] or not initial["ids"]:
                raise RuntimeError("seed")
            offset = log.stat().st_size
            tmp = root / "spill.tmp"
            tmp.write_text(f"{pid} {sid:x} {int(time.time()) + 4} spill\n")
            tmp.replace(str(sock) + ".warm")
            wait_log(log, offset, f"kv-agent: paired spill {sid:016x}")
            offset = log.stat().st_size
            end = time.monotonic() + wait_ms / 1000
            if arm == "warm" and not hint(sock, pid, sid, wait_ms, 200, 30, 1):
                raise RuntimeError("hint rejected")
            time.sleep(max(0, end - time.monotonic()))
            before = log.stat().st_size
            started = time.monotonic()
            req = e.submit(sid, follow, max_new=8)
            sent = time.monotonic()
            response = e.collect(req)
            if (
                response["error"]
                or response["reason"] not in ("stop", "length")
                or not response["t_first"]
                or not response["ids"]
                or response["prompt"] != len(follow)
            ):
                raise RuntimeError("invalid completion")
            event = f"serve: req {req[0]} session {sid:016x}:"
            evidence = wait_log(log, offset, event)
            phase = "warm" if arm == "warm" else "start"
            marker = f"kv-agent: restore req={0 if arm == 'warm' else req[0]} phase={phase}"
            if (
                marker not in evidence
                or evidence.count(f"serve: session {sid:016x} back from disk:") != 1
            ):
                raise RuntimeError("missing paired disk restore")
            if (
                "kv-agent: idle prefetch finished"
                in evidence.encode()[: before - offset].decode(errors="ignore")
            ) != (arm == "warm"):
                raise RuntimeError("wrong prefetch timing")
            rows.append(
                dict(
                    pair=pair,
                    arm=arm,
                    wait_ms=wait_ms,
                    prompt=len(follow),
                    ttft_ms=1000 * (sent - started + response["t_first"]),
                    **{
                        k: response[k]
                        for k in ("cached", "ids", "reason", "queue_us", "prefill_us")
                    },
                )
            )
            e.release(sid)
            publish(root / "trials.json", dict(rows=rows))
        summarize(rows[-2:])
    return dict(
        protocol="agent-v1",
        overall=summarize(rows),
        by_wait={ms: summarize([r for r in rows if r["wait_ms"] == ms]) for ms in (500, 1500)},
    )
