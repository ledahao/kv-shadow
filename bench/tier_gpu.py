"""GPU-only private vLLM engine. Reuse one aligned prefix, evict RAM with a second."""

import json
import os
import random
import tempfile
import time
from pathlib import Path
from statistics import median

from kvshadow.tier import hint, prefix


def evidence(root, key, submit, warm):
    trace = [
        (int(t), e)
        for line in (root / "events").read_text().splitlines()
        for t, e, k in [line.split()]
        if k == key
    ]
    expected = ["store", "early", "hit"] if warm else ["store", "demand"]
    if ([e for _, e in trace] != expected or not 0 <= trace[0][0] <= trace[-2][0] < submit
            or trace[-1][0] < submit):
        raise RuntimeError("invalid restore order")


def main():
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    if os.getenv("KV_TIER") != "1" or Path("vllm-single.json").exists():
        raise SystemExit("requires an isolated tier trial")
    root = Path(tempfile.mkdtemp(dir=Path.cwd()))
    opts = dict(
        root=str(root),
        domain="lab",
        revision="qwen3-06b-bf16-16",
        prefix_tokens=512,
        ram_bytes=64 << 20,
        disk_bytes=192 << 20,
        audit=True,
    )
    transfer = KVTransferConfig(
        kv_connector="ShadowConnector",
        kv_role="kv_both",
        kv_connector_module_path="kvshadow.connector",
        kv_connector_extra_config=opts,
    )
    llm = LLM(
        model="qwen",
        dtype="bfloat16",
        skip_tokenizer_init=True,
        block_size=16,
        enforce_eager=True,
        async_scheduling=False,
        max_model_len=1024,
        max_num_seqs=1,
        gpu_memory_utilization=0.12,
        enable_prefix_caching=True,
        kv_transfer_config=transfer,
        seed=623,
    )
    params = SamplingParams(max_tokens=1, temperature=0, detokenize=False)

    def send(ids, salt):
        if not llm.reset_prefix_cache():
            raise RuntimeError("private GPU reset failed")
        start = time.monotonic_ns()
        result = llm.generate(
            [{"prompt_token_ids": ids, "cache_salt": salt}], params, use_tqdm=False
        )[0]
        elapsed = (time.monotonic_ns() - start) / 1e6
        out = result.outputs[0]
        if out.finish_reason not in ("stop", "length") or len(out.token_ids) != 1:
            raise RuntimeError("invalid generation")
        return start, elapsed, (list(out.token_ids), out.finish_reason)

    rows = []
    for i in range(13):
        rng = random.Random(623 + i)
        ids = rng.choices(range(100, 30000), k=516)
        wait = (500, 1500)[(i // 2) % 2]
        row = {"wait": wait}
        reference = send(ids, f"full{i}")[2]
        for arm in ["warm", "demand"] if i % 2 else ["demand", "warm"]:
            salt = arm + str(i)
            key = prefix(opts["domain"], opts["revision"], salt, ids[:512])
            send(ids[:512] + [1, 2, 3, 4], salt)
            send(ids, "pressure" + salt)
            if arm == "warm" and not hint(root, key, wait):
                raise RuntimeError("missing prefix")
            time.sleep(wait / 1000)
            start, elapsed, output = send(ids, salt)
            evidence(root, key, start, arm == "warm")
            if output != reference:
                raise RuntimeError("mismatched first token")
            row[arm] = elapsed
        if i:
            rows.append(row)
    with Path("vllm-single.json").open("x") as f:
        json.dump(
            dict(
                protocol="shadow-tier-v1",
                rows=rows,
                paired_ms=median(r["demand"] - r["warm"] for r in rows),
            ),
            f,
        )


if __name__ == "__main__":
    main()
