"""CPU validation with eight distinct KV heads and vLLM connector instances."""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, DynamicCache
from vllm.config import KVTransferConfig
from vllm.v1.kv_cache_interface import FullAttentionSpec

from kvshadow.connector import KVConnectorRole
from kvshadow.tier import path
from kvshadow.v2 import BlockConnector


@torch.inference_mode()
def main():
    model = AutoModelForCausalLM.from_pretrained(
        "qwen", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()
    ids = torch.randint(100, 30000, (1, 516), generator=torch.Generator().manual_seed(623))
    kv = model(ids[:, :512], use_cache=True, logits_to_keep=1).past_key_values
    layers = [str(j) for j in range(len(kv.layers))]
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
        opts = dict(
            root=root,
            domain="lab",
            revision="bf16",
            epoch="fixture",
            prefix_tokens=16,
            queue_bytes=16 << 20,
            ram_bytes=8 << 20,
            disk_bytes=32 << 20,
        )
        transfer = KVTransferConfig(
            kv_connector="BlockConnector",
            kv_role="kv_both",
            kv_connector_module_path="kvshadow.v2",
            kv_connector_extra_config=opts,
        )
        cfg = NS(
            kv_transfer_config=transfer,
            cache_config=NS(block_size=16),
            parallel_config=NS(world_size=8, tensor_parallel_size=8, pipeline_parallel_size=1),
            model_config=NS(enforce_eager=True),
            scheduler_config=NS(max_num_seqs=1, async_scheduling=False),
        )
        spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
        layout = NS(kv_cache_groups=[NS(layer_names=layers, kv_cache_spec=spec)])
        sched = BlockConnector(cfg, KVConnectorRole.SCHEDULER, layout)
        r = NS(
            request_id="x",
            prompt_token_ids=ids[0].tolist(),
            all_token_ids=ids[0].tolist(),
            cache_salt="s",
            mm_features=[],
            lora_request=None,
        )
        workers = []
        try:
            plan = sched.plan(r, list(range(32)), 0, 516, 0)
            for rank in range(8):
                with patch(
                    "vllm.distributed.parallel_state.get_tensor_model_parallel_rank",
                    return_value=rank,
                ):
                    w = BlockConnector(cfg, KVConnectorRole.WORKER, layout)
                workers.append(w)
                w.bind_connector_metadata(plan)
                w.start_load_kv(None)
                for name, layer in zip(layers, kv.layers):
                    t = torch.stack([layer.keys[0, rank], layer.values[0, rank]])
                    w.save_kv_layer(name, t.reshape(2, 32, 16, 1, 128).transpose(0, 1), None)
                w.wait_for_save()
                w.writer.q.join()
                assert w.writer.count["saved"] == 32
                assert sched.get_num_new_matched_tokens(r, 0) == (512 if rank == 7 else 0, False)
                w.clear_connector_metadata()
            plan = sched.plan(r, list(reversed(range(32))), 512, 4, 512)
            for w in workers:
                for k, _ in plan.reads:
                    w.store.evict(k)
                w.register_kv_caches(
                    {
                        name: torch.empty((32, 2, 16, 1, 128), dtype=torch.bfloat16)
                        for name in layers
                    }
                )
                w.bind_connector_metadata(plan)
                w.start_load_kv(None)
            cache = DynamicCache()
            for i, name in enumerate(layers):
                t = (
                    torch.cat([w.caches[name] for w in workers], dim=3)
                    .flip(0)
                    .transpose(0, 1)
                    .reshape(2, 512, 8, 128)
                    .transpose(1, 2)
                )
                assert torch.equal(t[0:1], kv.layers[i].keys) and torch.equal(
                    t[1:2], kv.layers[i].values
                )
                cache.update(t[0:1], t[1:2], i)
            token = (
                model(ids[:, -4:], past_key_values=cache, use_cache=True, logits_to_keep=1)
                .logits[0, -1]
                .argmax()
            )
            expected = model(ids, use_cache=False, logits_to_keep=1).logits[0, -1].argmax()
            assert token == expected and not torch.cuda.is_initialized()
            path(workers[3].root, plan.reads[9][0]).unlink()
            assert sched.get_num_new_matched_tokens(r, 0) == (144, False)
            print(
                json.dumps(
                    dict(
                        ranks=8,
                        layers=len(layers),
                        equal=True,
                        missing=144,
                        read=sum(w.store.count["read"] for w in workers),
                    )
                )
            )
        finally:
            for w in workers:
                w.shutdown()
            sched.shutdown()


if __name__ == "__main__":
    main()
