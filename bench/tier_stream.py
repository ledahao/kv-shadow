"""Isolated GPU vLLM replay. No API server, no production request or cache."""

import asyncio
import itertools
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path
from statistics import median

from bench.tier_gpu import evidence
from kvshadow.tier import hint, prefix


def prefill(metrics):
    found = [m for m in metrics if m.name == "vllm:request_prefill_time_seconds"]
    if len(found) != 1:
        raise ValueError("requires one private vLLM histogram")
    return found[0].count, found[0].sum


def elapsed(a, b):
    if b[0] - a[0] != 1 or not math.isfinite(b[1] - a[1]) or b[1] <= a[1]:
        raise ValueError("invalid prefill delta")
    return (b[1] - a[1]) * 1000


def report(rows):
    if len(rows) != 12 or sorted(r["wait"] for r in rows) != [500] * 6 + [1500] * 6:
        raise ValueError("incomplete trial")
    result = {}
    for a, b in (("cold", "demand"), ("demand", "warm"), ("cold", "warm")):
        stats = {}
        for key in ("ttft_ms", "prefill_ms", "two_turn_prefill_ms", "two_turn_active_ms"):
            x, y = ([r[arm][key] for r in rows] for arm in (a, b))
            if not all(math.isfinite(n) and n > 0 for n in x + y):
                raise ValueError("invalid metric")
            delta = [m - n for m, n in zip(x, y)]
            stats[key] = dict(
                control=median(x),
                variant=median(y),
                paired_ms=median(delta),
                wins=sum(n > 0 for n in delta),
                saving_pct=100 * (1 - sum(y) / sum(x)),
            )
        result[a + "_to_" + b] = stats
    return result


async def trial(root):
    from vllm import SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.metrics.reader import get_metrics_snapshot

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
    llm = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model="qwen",
            dtype="bfloat16",
            skip_tokenizer_init=True,
            block_size=16,
            enforce_eager=True,
            async_scheduling=False,
            max_model_len=1024,
            max_num_seqs=1,
            gpu_memory_utilization=0.12,
            disable_log_stats=False,
            enable_prefix_caching=True,
            kv_transfer_config=transfer,
            seed=623,
        )
    )
    params = SamplingParams(max_tokens=4, ignore_eos=True, temperature=0, detokenize=False)
    seq = itertools.count()
    now = time.monotonic_ns

    async def send(ids, salt, cached):
        prompt = {"prompt_token_ids": ids}
        if salt:
            prompt["cache_salt"] = salt
        before = prefill(get_metrics_snapshot())
        start = now()
        first = None
        final = None
        async for r in llm.generate(prompt, params, str(next(seq))):
            if r.outputs and r.outputs[0].token_ids and first is None:
                first = now()
                if len(r.outputs[0].token_ids) != 1:
                    raise RuntimeError("first output coalesced")
            final = r
        end = now()
        if not first or not final.finished or final.num_cached_tokens != cached:
            raise RuntimeError(
                f"expected {cached} cached tokens, got {getattr(final, 'num_cached_tokens', None)}"
            )
        out = final.outputs[0]
        if out.finish_reason != "length" or len(out.token_ids) != 4:
            raise RuntimeError("invalid output")
        after = prefill(get_metrics_snapshot())
        return (
            start,
            list(out.token_ids),
            dict(
                ttft_ms=(first - start) / 1e6,
                prefill_ms=elapsed(before, after),
                active_ms=(end - start) / 1e6,
            ),
        )

    async def reset():
        if not await llm.reset_prefix_cache():
            raise RuntimeError("private reset failed")

    rows = []
    try:
        for i in range(13):
            ids = random.Random(623 + i).choices(range(100, 30000), k=516)
            wait = (500, 1500)[(i // 2) % 2]
            row = dict(wait=wait)
            pairs = []
            for arm in list(itertools.permutations(("cold", "demand", "warm")))[i % 6]:
                salt = arm + str(i) if arm != "cold" else None
                await reset()
                _, initial, seed = await send(ids[:512] + [1, 2, 3, 4], salt, 0)
                if salt:
                    key = prefix(opts["domain"], opts["revision"], salt, ids[:512])
                    await reset()
                    await send(ids, "pressure" + salt, 0)
                await reset()
                if arm == "warm" and not hint(root, key, wait):
                    raise RuntimeError("hint not queued")
                await asyncio.sleep(wait / 1000)
                start, tokens, m = await send(ids, salt, 512 if salt else 0)
                if salt:
                    evidence(root, key, start, arm == "warm")
                pairs.append((initial, tokens))
                m["two_turn_prefill_ms"] = seed["prefill_ms"] + m["prefill_ms"]
                m["two_turn_active_ms"] = seed["active_ms"] + m["active_ms"]
                row[arm] = m
            if pairs[0] != pairs[1] or pairs[1] != pairs[2]:
                raise RuntimeError("output mismatch")
            if i:
                rows.append(row)
                print("validated pair", i, flush=True)
    finally:
        llm.shutdown()
    return dict(protocol="tier-stream-v2", rows=rows, summary=report(rows))


if __name__ == "__main__":
    out = Path("stream-results.json")
    if (
        out.exists()
        or os.getenv("KV_STREAM") != "1"
        or not os.getenv("CUDA_VISIBLE_DEVICES", "").startswith("GPU-")
    ):
        raise SystemExit("requires private guarded GPU")
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        data = asyncio.run(trial(Path(tmp)))
        stage = Path(tmp) / "result"
        stage.write_text(json.dumps(data, allow_nan=False))
        os.link(stage, out)
