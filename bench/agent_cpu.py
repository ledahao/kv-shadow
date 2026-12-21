"""Linux CPU-only replay. Synthetic tokens and a real local Qwen3 model. Never touches serving."""
import json
import mmap
import os
import tempfile
import time
from pathlib import Path
from statistics import median

clock = time.monotonic_ns


def summarize(rows):
    result = {}
    for wait in (500, 1500):
        group = [r for r in rows if r["wait"] == wait]
        if len(group) != 6 or any(r["lead_ms"] <= 0 or not r["equal"] for r in group):
            raise ValueError("incomplete, late or inconsistent")
        deltas = [r["demand"]["first"] - r["warm"]["first"] for r in group]
        result[wait] = dict(
            wins=sum(d > 0 for d in deltas),
            paired_ms=median(deltas),
            full_ms=median(r["full_ms"] for r in group),
            **{arm: {k: median(r[arm][k] for r in group) for k in ("read", "forward", "first")}
               for arm in ("demand", "warm")},
        )
    return result


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("hide CUDA devices")
    import torch
    from transformers import AutoModelForCausalLM, DynamicCache

    torch.set_num_threads(2)
    model = AutoModelForCausalLM.from_pretrained(
        "qwen", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()
    rows = []
    with torch.inference_mode(), tempfile.TemporaryDirectory(dir=".") as tmp:
        path = Path(tmp) / "kv"
        for i in range(13):
            ids = torch.randint(100, 30000, (1, 516), generator=torch.Generator().manual_seed(623+i))
            def full():
                start = clock()
                token = model(ids, use_cache=False, logits_to_keep=1).logits[0,-1].argmax().item()
                return token, (clock() - start) / 1e6

            if i % 2:
                expected, full_ms = full()
            cache = model(ids[:, :-4], use_cache=True, logits_to_keep=1).past_key_values
            shapes = []
            with path.open("wb") as f:
                for layer in cache.layers:
                    for t in (layer.keys, layer.values):
                        shapes.append((t.shape, t.numel()))
                        f.write(t.contiguous().view(torch.uint8).numpy())
                f.flush()
                os.fsync(f.fileno())
            del cache, layer, t
            size = path.stat().st_size
            if size % 4096 or size > 128 * 1024**2:
                raise ValueError(size)

            def restore():
                fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
                buf = mmap.mmap(-1, size)
                try:
                    if os.preadv(fd, [buf], 0) != size:
                        raise IOError("short read")
                finally:
                    os.close(fd)
                kv = DynamicCache()
                pos = 0
                for j, (shape, count) in enumerate(shapes):
                    x = torch.frombuffer(buf, dtype=torch.bfloat16, count=count, offset=pos).view(shape)
                    pos += count * 2
                    if j % 2:
                        kv.update(key, x, j // 2)
                    else:
                        key = x
                return kv

            wait = (500, 1500)[(i // 2) % 2] if i else 0
            row = dict(wait=wait, equal=True, bytes=size)
            for arm in (["demand", "warm"] if i % 2 else ["warm", "demand"]):
                deadline = clock() + wait * 1000000
                if arm == "demand":
                    time.sleep(wait / 1000)
                start = clock()
                kv = restore()
                ready = clock()
                if arm == "warm":
                    time.sleep(max(0, deadline - ready) / 1e9)
                    submit = clock()
                    row["lead_ms"] = (deadline - ready) / 1e6
                else:
                    submit = start
                begin = clock()
                token = model(ids[:, -4:], past_key_values=kv, use_cache=True,
                              logits_to_keep=1).logits[0, -1].argmax().item()
                end = clock()
                del kv
                row[arm + "_token"] = token
                row[arm] = dict(read=(ready-start)/1e6, forward=(end-begin)/1e6,
                                first=(end-submit)/1e6)
            if not i % 2:
                expected, full_ms = full()
            row["full_ms"] = full_ms
            row["equal"] = row.pop("demand_token") == expected
            row["equal"] &= row.pop("warm_token") == expected
            print(json.dumps(row), flush=True)
            if i:
                rows.append(row)
        report = dict(protocol="cpu-direct-v2", rows=rows, summary=summarize(rows))
        out = Path(tmp) / "summary"
        out.write_text(json.dumps(report))
        os.link(out, "cpu-v2.json")


if __name__ == "__main__":
    main()
