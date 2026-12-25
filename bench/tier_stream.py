"""Isolated GPU vLLM replay. No API server, no production request or cache."""

import asyncio
import itertools
import json
import math
import os
import random
import tempfile
import time
from collections import Counter
from pathlib import Path
from statistics import median

from bench import long_policy
from bench.tier_gpu import evidence
from kvshadow.blocks import chain, layout
from kvshadow.tier import hint, path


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
            if not all(type(n) in (int, float) and math.isfinite(n) and n > 0 for n in x + y):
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


def validate_stream(data):
    if data["protocol"] != "block-stream-v4" or type(data["tp"]) is not int or data["tp"] not in (1, 8):
        raise ValueError("requires guarded stream result")
    rows = data["rows"]
    summary = report(rows)
    expected = {(wait, target): 2 for wait in (500, 1500) for target in (288, 496, 512)}
    if Counter((r["wait"], r["target"]) for r in rows) != expected:
        raise ValueError("unexpected prefix and wait mix")
    for row in rows:
        if type(row["target"]) is not int or type(row["wait"]) is not int:
            raise ValueError("invalid workload")
        for arm in ("cold", "demand", "warm"):
            m = row[arm]
            if (type(m["input_tokens"]) is not int or type(m["cached"]) is not int
                    or m["input_tokens"] != row["target"] + 4
                    or m["cached"] != (0 if arm == "cold" else row["target"])):
                raise ValueError("unpaired cache consumption")
            if (m["two_turn_active_ms"] < m["ttft_ms"]
                    or m["two_turn_prefill_ms"] < m["prefill_ms"]):
                raise ValueError("inconsistent two-turn timing")
    return summary


def validate_outputs(pairs):
    for arm in ("warm", "cold"):
        for turn, (lhs, rhs) in enumerate(zip(pairs["demand"], pairs[arm])):
            if lhs != rhs:
                pos = next((i for i, (x,y) in enumerate(zip(lhs,rhs)) if x != y), min(len(lhs),len(rhs)))
                raise RuntimeError(f"output mismatch vs demand arm={arm} turn={turn} position={pos}")


async def trial(root):
    from vllm import SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.metrics.reader import get_metrics_snapshot

    tp = int(os.getenv("KV_TP", "1"))
    if tp not in (1, 8) or len(set(os.environ["CUDA_VISIBLE_DEVICES"].split(","))) != tp:
        raise ValueError("invalid GPU allocation")
    workload = os.getenv("KV_WORKLOAD", "random")
    if workload not in ("random", "repeat16"):
        raise ValueError("unknown workload")
    long = os.getenv("KV_CONTEXT")=="32768"
    if long and workload!="repeat16":
        raise ValueError("32K trial requires repeat16")
    opts = dict(
        epoch=root.name,
        root=str(root),
        domain="lab",
        revision="qwen3-06b-bf16-16",
        prefix_tokens=16,
        queue_bytes=64 << 20,
        ram_bytes=(64 // tp) << 20,
        disk_bytes=(192 // tp) << 20,
        audit=True,
    )
    if long:
        opts.update(disk_trial=True, max_write_blocks=64,
                    ram_bytes=(4096//tp)<<20, disk_bytes=(6144//tp)<<20,
                    queue_bytes=(256//tp)<<20)
    revision, roots = layout(root, opts["revision"], opts["epoch"], tp)
    transfer = KVTransferConfig(
        kv_connector="BlockConnector",
        kv_role="kv_both",
        kv_connector_module_path="kvshadow.v2",
        kv_connector_extra_config=opts,
    )
    llm = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model="qwen",
            tensor_parallel_size=tp,
            disable_custom_all_reduce=True,
            dtype="bfloat16",
            skip_tokenizer_init=True,
            block_size=16,
            enforce_eager=True,
            async_scheduling=False,
            max_model_len=32800 if long else 1024,
            **(dict(max_num_batched_tokens=1024,enable_chunked_prefill=True) if long else {}),
            max_num_seqs=1,
            gpu_memory_utilization=0.12,
            disable_log_stats=False,
            enable_prefix_caching=True,
            kv_transfer_config=transfer,
            seed=623,
        )
    )
    params = SamplingParams(max_tokens=17, ignore_eos=True, temperature=0, detokenize=False)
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
        if out.finish_reason != "length" or len(out.token_ids) != 17:
            raise RuntimeError("invalid output")
        after = prefill(get_metrics_snapshot())
        return (
            start,
            list(out.token_ids),
            dict(
                cached=final.num_cached_tokens,
                ttft_ms=(first - start) / 1e6,
                prefill_ms=elapsed(before, after),
                active_ms=(end - start) / 1e6,
            ),
        )

    async def reset():
        if not await llm.reset_prefix_cache():
            raise RuntimeError("private reset failed")

    async def committed(keys):
        deadline = now() + (60 if long else 5)*1_000_000_000
        while not all(path(folder, k).exists() for folder in roots for k in keys):
            if now() > deadline:
                counts = [sum(path(f,k).exists() for k in keys) for f in roots]
                totals = [sum(1 for _ in f.glob("*.kv")) for f in roots]
                raise RuntimeError(f"writeback incomplete per rank {counts}/{len(keys)} files={totals}")
            await asyncio.sleep(0.005)

    def keys(salt, ids):
        return list(chain(opts["domain"], revision, salt, ids, 16))

    rows = []
    try:
        for i in range(13):
            # Use a deterministic continuation task instead of out-of-distribution noise.
            pattern = random.Random(623 + i).sample(range(100, 30000), 16)
            ids = (pattern * (2047 if long else 31) if workload == "repeat16" else
                   random.Random(623 + i).choices(range(100, 30000), k=496))
            wait = (500, 1500)[(i // 2) % 2]
            target = 32768 if long else (288, 496, 512)[i % 3]
            row = dict(wait=wait, target=target)
            if long:
                row["decision"] = long_policy.select(rows,target,wait)
            pairs = {}
            for arm in list(itertools.permutations(("cold", "demand", "warm")))[i % 6]:
                salt = arm + str(i) if arm != "cold" else None
                await reset()
                _, initial, seed = await send(ids, salt, 0)
                drain = now()
                full = ids + initial[:16]
                follow = full[:target] + (pattern[:4] if workload == "repeat16" else [10, 11, 12, 13])
                if salt:
                    await committed(keys(salt, full))
                    row[arm + "_drain_ms"] = (now() - drain) / 1e6
                    matched = keys(salt, full[:target])
                    for p in (() if long else ("x", "y")):
                        await reset()
                        await send(ids, p + salt, 0)
                        await committed(keys(p + salt, full))
                await reset()
                deadline = now() + wait * 1000000
                if arm == "warm":
                    for key in matched:
                        remaining = (deadline - now()) // 1000000
                        if long and remaining < 15:
                            break
                        if long:
                            # A saturated hint queue is a miss, never delay inference for it.
                            for folder in roots:
                                if now() >= deadline:
                                    break
                                try:
                                    hint(folder,key,remaining,nonblocking=True)
                                except BlockingIOError:
                                    pass
                            await asyncio.sleep(0)
                            continue
                        if not all(hint(folder, key, remaining) for folder in roots):
                            raise RuntimeError("hint rejected")
                        await asyncio.sleep(0.003)
                await asyncio.sleep(max(0, deadline - now()) / 1e9)
                start, tokens, m = await send(follow, salt, target if salt else 0)
                m["input_tokens"] = len(follow)
                if long:
                    m["overrun_ms"] = max(0,(start-deadline)/1e6)
                    m["ttft_ms"] += m["overrun_ms"]
                if salt and long:
                    m["ranks"] = [long_policy.verify(f,matched,start,arm=="warm") for f in roots]
                elif salt:
                    for key in matched:
                        for folder in roots:
                            evidence(folder, key, start, arm == "warm")
                pairs[arm] = (initial, tokens)
                m["two_turn_prefill_ms"] = seed["prefill_ms"] + m["prefill_ms"]
                m["two_turn_active_ms"] = seed["active_ms"] + m["active_ms"]
                row[arm] = m
            validate_outputs(pairs)
            if i:
                rows.append(row)
                print("validated pair", i, flush=True)
    finally:
        llm.shutdown()
    hits = {
        arm: 100 * sum(r[arm]["cached"] for r in rows) / sum(r[arm]["input_tokens"] for r in rows)
        for arm in ("cold", "demand", "warm")
    }
    if long:
        return dict(protocol="block-long-v1",workload=workload,tp=tp,rows=rows,
                    summary=report(rows),holdout=long_policy.summary(rows,tp),followup_hit_pct=hits)
    return dict(protocol="block-stream-v4", workload=workload, tp=tp, rows=rows, summary=report(rows), followup_hit_pct=hits)


if __name__ == "__main__":
    out = Path("tp8-results.json" if os.getenv("KV_TP") == "8" else "stream-results.json")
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
