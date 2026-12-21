"""Round-trip real BF16 model KV through vLLM V1 scheduler and worker callbacks."""

import tempfile
import time
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from transformers import AutoModelForCausalLM, DynamicCache
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.v1.kv_cache_interface import FullAttentionSpec

from kvshadow.connector import KVConnectorRole
from kvshadow.tier import hint


@torch.inference_mode()
def main():
    model = AutoModelForCausalLM.from_pretrained(
        "qwen", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()
    ids = torch.randint(100, 30000, (1, 516), generator=torch.Generator().manual_seed(623))
    expected = model(ids, use_cache=False, logits_to_keep=1).logits[0, -1].argmax().item()
    kv = model(ids[:, :512], use_cache=True, logits_to_keep=1).past_key_values
    layers = [str(i) for i in range(len(kv.layers))]
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
        opts = dict(
            root=root,
            domain="trial",
            revision="qwen-bf16",
            prefix_tokens=512,
            ram_bytes=64 << 20,
            disk_bytes=192 << 20,
        )
        transfer = KVTransferConfig(
            kv_connector="ShadowConnector",
            kv_role="kv_both",
            kv_connector_module_path="kvshadow.connector",
            kv_connector_extra_config=opts,
        )
        cls = KVConnectorFactory.get_connector_class(transfer)
        cfg = NS(
            kv_transfer_config=transfer,
            cache_config=NS(block_size=16),
            parallel_config=NS(world_size=1),
            model_config=NS(enforce_eager=True),
            scheduler_config=NS(max_num_seqs=1, async_scheduling=False),
        )
        spec = FullAttentionSpec(block_size=16, num_kv_heads=8, head_size=128, dtype=torch.bfloat16)
        layout = NS(kv_cache_groups=[NS(layer_names=layers, kv_cache_spec=spec)])
        scheduler = cls(cfg, KVConnectorRole.SCHEDULER, layout)
        worker = cls(cfg, KVConnectorRole.WORKER, layout)
        r = NS(
            request_id="test",
            prompt_token_ids=ids[0].tolist(),
            cache_salt="agent",
            mm_features=[],
            lora_request=None,
        )
        try:
            for arm in ("save", "disk", "prefetch", "ram"):
                key = scheduler.identity(r)
                if arm in ("disk", "prefetch"):
                    worker.store.evict(key)
                if arm == "prefetch":
                    assert hint(root, key, 500)
                    time.sleep(0.5)
                    assert key in worker.store.ready
                n, _ = scheduler.get_num_new_matched_tokens(r, 0)
                assert n == (0 if arm == "save" else 512)
                scheduler.update_state_after_alloc(r, None, n)
                blocks = list(range(32))
                if n:
                    blocks.reverse()
                new = NS(req_id="test", block_ids=(blocks,), num_computed_tokens=n)
                plan = scheduler.build_connector_meta(
                    NS(scheduled_new_reqs=[new], num_scheduled_tokens={"test": 516 - n})
                )
                worker.bind_connector_metadata(plan)
                if not n:
                    worker.start_load_kv(None)
                    for name, layer in zip(layers, kv.layers):
                        t = torch.stack([layer.keys[0], layer.values[0]]).transpose(1, 2)
                        worker.save_kv_layer(
                            name, t.reshape(2, 32, 16, 8, 128).transpose(0, 1), None
                        )
                    del kv
                else:
                    dst = {
                        name: torch.empty((32, 2, 16, 8, 128), dtype=torch.bfloat16)
                        for name in layers
                    }
                    worker.register_kv_caches(dst)
                    worker.start_load_kv(None)
                    cache = DynamicCache()
                    for j, name in enumerate(layers):
                        t = (
                            dst[name]
                            .flip(0)
                            .transpose(0, 1)
                            .reshape(2, 512, 8, 128)
                            .transpose(1, 2)
                        )
                        cache.update(t[0:1], t[1:2], j)
                    token = (
                        model(ids[:, -4:], past_key_values=cache, use_cache=True, logits_to_keep=1)
                        .logits[0, -1]
                        .argmax()
                        .item()
                    )
                    assert token == expected
                worker.wait_for_save()
                worker.clear_connector_metadata()
            assert not torch.cuda.is_initialized()
            print("PASS real model", len(layers), dict(worker.store.count))
        finally:
            worker.shutdown()


if __name__ == "__main__":
    main()
