"""One serialized synthetic workload, with the client wall clock around each call."""

import random
import time

PROTOCOL = "fork-10864-seed623-v2"


def measure(engine):
    rng = random.Random(623)
    tokens = [rng.randrange(300, 9000) for _ in range(10864)]
    results = []
    for i in range(3):
        original = tokens.copy()
        original[0] += i
        fork = original.copy()
        fork[-36:] = [503] * 36
        for j, (prompt, base) in enumerate([(original, 0), (fork, 10 * i + 1), (fork, 0)]):
            started = time.perf_counter_ns()
            response = engine.run(10 * i + j + 1, prompt, max_new=8, base=base)
            elapsed_ns = time.perf_counter_ns() - started
            if (
                response["error"]
                or response["reason"] not in ("stop", "length")
                or response["prompt"] != len(prompt)
                or not 1 <= len(response["ids"]) <= 8
                or response["completion"] != len(response["ids"])
            ):
                raise ValueError("Unsuccessful or incomplete response")
            result = {
                k: response[k]
                for k in (
                    "ids",
                    "cached",
                    "t_first",
                    "prefill_us",
                    "decode_us",
                    "queue_us",
                    "reason",
                )
            }
            results.append(dict(result, wall_ns=elapsed_ns))
        if results[-1]["ids"] != results[-2]["ids"]:
            raise ValueError("Different fork and cold outputs")
    return dict(protocol=PROTOCOL, requests=results)
