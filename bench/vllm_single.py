"""Single GPU offline vLLM experiment, synthetic IDs only. No listener or serving instance."""
import json
import random
import statistics
import time
from pathlib import Path


def main():
    from vllm import LLM, SamplingParams

    llm = LLM(model="qwen", skip_tokenizer_init=True, enforce_eager=True,
              max_model_len=4128, max_num_seqs=1, gpu_memory_utilization=0.12,
              enable_prefix_caching=True, seed=623)
    params = SamplingParams(max_tokens=1, temperature=0, detokenize=False)
    rows = []

    def run(prompt):
        t = time.monotonic_ns()
        r = llm.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)[0]
        elapsed = (time.monotonic_ns() - t) / 1e6
        out = r.outputs[0]
        if len(out.token_ids) != 1 or out.finish_reason not in ("stop", "length"):
            raise ValueError("invalid completion")
        return elapsed, r.num_cached_tokens, out.token_ids

    for i in range(13):
        rng = random.Random(623 + i)
        ids = rng.choices(range(100, 30000), k=4096)
        row = {}
        for arm in (["cold", "hit"] if i % 2 else ["hit", "cold"]):
            if not llm.reset_prefix_cache():
                raise RuntimeError("could not reset private engine")
            if arm == "hit":
                run(ids[:-4] + [10, 11, 12, 13])
            ms, cached, output = run(ids)
            if (arm == "cold" and cached != 0) or (arm == "hit" and not 0 < cached <= 4092):
                raise ValueError("cache verification failed")
            row[arm] = ms
            if arm == "hit":
                row["cached"] = cached
            if "token" in row and output != row["token"]:
                raise ValueError("output mismatch")
            row["token"] = output
        del row["token"]
        if i:
            rows.append(row)
    totals = {k: sum(x[k] for x in rows) for k in ("cold", "hit")}
    result = dict(protocol="single-vllm-prefix-only", rows=rows,
                  median_delta_ms=statistics.median(x["cold"]-x["hit"] for x in rows),
                  request_time_saved_pct=100*(1-totals["hit"]/totals["cold"]),
                  hours_per_million={k: v / 3.6 / (4097*len(rows)) for k,v in totals.items()})
    with Path("vllm-single.json").open("x") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
