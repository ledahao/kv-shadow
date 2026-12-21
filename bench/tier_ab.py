"""Paired direct reads of real Qwen3 KV. CPU-only, no model server required."""

import json
import os
import tempfile
import time
from pathlib import Path
from statistics import median

from kvshadow.tier import Tier, hint, prefix


def main():
    if os.getenv("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("CPU only")
    import torch
    from safetensors.torch import load, save
    from transformers import AutoModelForCausalLM, DynamicCache

    torch.set_num_threads(2)
    model = AutoModelForCausalLM.from_pretrained(
        "qwen", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()
    now = time.monotonic_ns
    rows = []
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as root, torch.inference_mode():
        store = Tier(root, 64 << 20, 192 << 20, listen=True)
        try:
            for i in range(13):
                ids = torch.randint(
                    100, 30000, (1, 516), generator=torch.Generator().manual_seed(623 + i)
                )
                key = prefix("lab", "qwen3", "agent", ids[0, :512].tolist())
                kv = model(ids[:, :512], logits_to_keep=1, use_cache=True).past_key_values
                data = save(
                    {
                        str(j): t.contiguous()
                        for j, t in enumerate(
                            x for layer in kv.layers for x in (layer.keys, layer.values)
                        )
                    }
                )
                if not store.put(key, data):
                    raise RuntimeError("cache admission")
                del kv, data
                wait = (500, 1500)[(i // 2) % 2]
                row = dict(wait=wait)
                tokens = []
                order = (
                    ["cold", "ram", "demand", "warm"]
                    if i % 2
                    else ["warm", "demand", "ram", "cold"]
                )
                for arm in order:
                    if arm in ("demand", "warm"):
                        with store.lock:
                            store.evict(key)
                        if arm == "warm" and not hint(root, key, wait):
                            raise RuntimeError("hint rejected")
                        time.sleep(wait / 1000)
                    if arm == "ram" and key not in store.hot:
                        raise RuntimeError("missing hot payload")
                    start = now()
                    if arm == "warm":
                        lead = start - store.ready.get(key, start)
                        if lead <= 0:
                            raise RuntimeError("late prefetch")
                        row["lead_ms"] = lead / 1e6
                    cache = None
                    if arm != "cold":
                        tensors = load(store.get(key))
                        cache = DynamicCache()
                        for j in range(len(tensors) // 2):
                            cache.update(tensors[str(2 * j)], tensors[str(2 * j + 1)], j)
                        del tensors
                    forward = now()
                    token = (
                        model(
                            ids if arm == "cold" else ids[:, -4:],
                            past_key_values=cache,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                        .logits[0, -1]
                        .argmax()
                        .item()
                    )
                    end = now()
                    del cache
                    tokens.append(token)
                    row[arm] = (end - start) / 1e6
                    row[arm + "_forward"] = (end - forward) / 1e6
                if len(set(tokens)) != 1:
                    raise RuntimeError("first token mismatch")
                if i:
                    rows.append(row)
                print(row, flush=True)
            if store.count["demand"] != 13 or store.count["early"] != 13:
                raise RuntimeError("source mismatch")
            report = dict(
                rows=rows,
                counters=dict(store.count),
                ram=sum(map(len, store.hot.values())),
                disk=sum(f.stat().st_size for f in Path(root).glob("*.kv")),
                medians={k: median(r[k] for r in rows) for k in rows[0] if k != "wait"},
                wins=sum(r["warm"] < r["demand"] for r in rows),
                delta=median(r["demand"] - r["warm"] for r in rows),
            )
            with open("tier-results.json", "x") as f:
                json.dump(report, f)
        finally:
            store.close()


if __name__ == "__main__":
    main()
