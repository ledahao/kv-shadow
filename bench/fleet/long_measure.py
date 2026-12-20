"""Deterministic greedy prompts, new session numbers on every call."""

import random
import time

from kvshadow.long_ab import DONE, LENGTHS, PROTOCOL, TAIL, attach_evidence, startup

if __package__:
    from .measure import timed_request
else:
    from measure import timed_request


def measure_long(engine, tag, path, progress, reference=None):
    for _ in range(50):
        log = path.read_text(errors="replace")
        if "kept between requests " in log:
            break
        time.sleep(0.1)
    meta = startup(tag, log)
    rng = random.Random(623)
    requests = []
    for n in LENGTHS:
        for _ in range(3):
            original = [rng.randrange(300, 9000) for _ in range(n)]
            fork = original.copy()
            fork[-TAIL:] = [x + 1 for x in original[-TAIL:]]
            sid = len(requests) + 1
            for j, (tokens, base) in enumerate(((original, 0), (fork, sid), (fork, 0))):
                progress(n, sid + j)
                result = timed_request(engine, sid + j, tokens, base)
                for other in ([requests[-1]] if j == 2 else []) + (
                    [reference[sid + j - 1]] if reference else []
                ):
                    if any(result[k] != other[k] for k in ("ids", "reason")):
                        raise ValueError("Greedy output or finish reason mismatch")
                requests.append(dict(prompt=n, base=base, **result))
            for session in range(sid, sid + 3):
                engine.release(session)
    # Early DONE can precede logging. Read only this arm's private file.
    for _ in range(100):
        log = path.read_text(errors="replace")
        if len(DONE.findall(log)) >= len(requests):
            break
        time.sleep(0.1)
    attach_evidence(requests, log)
    return dict(protocol=PROTOCOL, requests=requests, **meta)
