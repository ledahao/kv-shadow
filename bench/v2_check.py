"""Round-trip real BF16 model KV through vLLM V1 scheduler and worker callbacks."""

import json
import resource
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


@torch.inference_mode()
def main():
    model = AutoModelForCausalLM.from_pretrained(
        "qwen", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()
    ids = torch.randint(100, 30000, (1, 516), generator=torch.Generator().manual_seed(623))

    initial = model(ids[:, :496], use_cache=True, logits_to_keep=1)
    kv = initial.past_key_values
    layers = [str(i) for i in range(len(kv.layers))]
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
        opts = dict(
            root=root,
            domain="trial",
            revision="qwen-bf16",
            prefix_tokens=16,
            queue_bytes=64 << 20,
            ram_bytes=64 << 20,
            disk_bytes=192 << 20,
        )
        transfer = KVTransferConfig(
            kv_connector="BlockConnector",
            kv_role="kv_both",
            kv_connector_module_path="kvshadow.v2",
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
            prompt_token_ids=ids[0, :496].tolist(),
            all_token_ids=ids[0, :496].tolist(),
            cache_salt="agent",
            mm_features=[],
            lora_request=None,
        )
        try:
            scheduler.update_state_after_alloc(r, None, 0)
            next_id = initial.logits[0, -1].argmax().item()

            def push(plan):
                worker.bind_connector_metadata(plan)
                worker.start_load_kv(None)
                for name, layer in zip(layers, kv.layers):
                    t = torch.stack([layer.keys[0], layer.values[0]]).transpose(1, 2)
                    worker.save_kv_layer(name, t.reshape(2, -1, 16, 8, 128).transpose(0, 1), None)
                begin = time.perf_counter()
                worker.wait_for_save()
                worker.clear_connector_metadata()
                return (time.perf_counter() - begin) * 1000

            new = NS(req_id="test", block_ids=(list(range(31)),), num_computed_tokens=0)
            plan = scheduler.build_connector_meta(
                NS(
                    finished_req_ids=set(),
                    scheduled_new_reqs=[new],
                    num_scheduled_tokens={"test": 496},
                )
            )
            assert len(plan.writes) == 31
            submit = push(plan)
            for j in range(16):
                r.all_token_ids.append(next_id)
                out = model(
                    torch.tensor([[next_id]]), past_key_values=kv, use_cache=True, logits_to_keep=1
                )
                next_id = out.logits[0, -1].argmax().item()
                kv = out.past_key_values
                c = NS(
                    req_ids=["test"],
                    resumed_req_ids=set(),
                    new_block_ids=[([31],) if not j else None],
                    num_computed_tokens=[496 + j],
                )
                plan = scheduler.build_connector_meta(
                    NS(
                        finished_req_ids=set(),
                        scheduled_new_reqs=[],
                        scheduled_cached_reqs=c,
                        num_scheduled_tokens={"test": 1},
                    )
                )
                assert len(plan.writes) == int(j == 15)
                if plan.writes:
                    decode_submit = push(plan)
            worker.writer.q.join()
            assert worker.writer.count["saved"] == 32
            r.prompt_token_ids = r.all_token_ids + ids[0, -4:].tolist()
            r.all_token_ids = list(r.prompt_token_ids)
            assert scheduler.get_num_new_matched_tokens(r, 0) == (512, False)
            assert scheduler.get_num_new_matched_tokens(r, 256) == (256, False)
            from copy import copy

            fork = copy(r)
            fork.prompt_token_ids = r.prompt_token_ids.copy()
            fork.prompt_token_ids[301] += 1
            assert scheduler.get_num_new_matched_tokens(fork, 0) == (288, False)
            scheduler.update_state_after_alloc(r, None, 512)
            new = NS(req_id="test", block_ids=(list(reversed(range(32))),), num_computed_tokens=512)
            plan = scheduler.build_connector_meta(
                NS(
                    finished_req_ids=set(),
                    scheduled_new_reqs=[new],
                    num_scheduled_tokens={"test": 4},
                )
            )
            assert len(plan.reads) == 32
            dst = {name: torch.empty((32, 2, 16, 8, 128), dtype=torch.bfloat16) for name in layers}
            worker.register_kv_caches(dst)
            for key, _ in plan.reads:
                worker.store.evict(key)
            worker.bind_connector_metadata(plan)
            worker.start_load_kv(None)
            cache = DynamicCache()
            for j, name in enumerate(layers):
                t = dst[name].flip(0).transpose(0, 1).reshape(2, 512, 8, 128).transpose(1, 2)
                cache.update(t[0:1], t[1:2], j)
            actual = (
                model(ids[:, -4:], past_key_values=cache, use_cache=True, logits_to_keep=1)
                .logits[0, -1]
                .argmax()
                .item()
            )
            expected = (
                model(torch.tensor([r.prompt_token_ids]), use_cache=False, logits_to_keep=1)
                .logits[0, -1]
                .argmax()
                .item()
            )
            assert actual == expected and not torch.cuda.is_initialized()
            result = dict(
                complete=512,
                fork=288,
                decode=16,
                peak_queue=worker.writer.peak,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                submit_ms=submit,
                decode_submit_ms=decode_submit,
                io=dict(worker.store.count),
            )
            print(json.dumps(result))
            with open("v2-check.json", "x") as f:
                json.dump(result, f)
        finally:
            worker.shutdown()


if __name__ == "__main__":
    main()
