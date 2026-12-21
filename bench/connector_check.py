"""Exercise installed vLLM classes against a noncontiguous CPU block mapping."""

import tempfile
import time
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from vllm.config import KVTransferConfig
from vllm.v1.kv_cache_interface import FullAttentionSpec

from kvshadow.connector import KVConnectorRole, ShadowConnector
from kvshadow.tier import hint


def main():
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
        opts = dict(
            root=root,
            domain="test",
            revision="bf16",
            prefix_tokens=32,
            ram_bytes=1 << 20,
            disk_bytes=4 << 20,
        )
        transfer = KVTransferConfig(
            kv_connector="ShadowConnector",
            kv_role="kv_both",
            kv_connector_module_path="kvshadow.connector",
            kv_connector_extra_config=opts,
        )
        cfg = NS(
            kv_transfer_config=transfer,
            cache_config=NS(block_size=16),
            parallel_config=NS(world_size=1),
            model_config=NS(enforce_eager=True),
            scheduler_config=NS(max_num_seqs=1, async_scheduling=False),
        )
        spec = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
        group = NS(layer_names=["a", "b"], kv_cache_spec=spec)
        layout = NS(kv_cache_groups=[group])
        scheduler = ShadowConnector(cfg, KVConnectorRole.SCHEDULER, layout)
        worker = ShadowConnector(cfg, KVConnectorRole.WORKER, layout)
        r = NS(
            request_id="test",
            prompt_token_ids=list(range(36)),
            cache_salt="agent",
            mm_features=[],
            lora_request=None,
        )
        src = {k: torch.randn(7, 2, 16, 2, 64, dtype=torch.bfloat16) for k in group.layer_names}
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
                assert n == (0 if arm == "save" else 32)
                scheduler.update_state_after_alloc(r, None, n)
                new = NS(
                    req_id="test",
                    block_ids=([5, 2, 1] if not n else [3, 4, 1],),
                    num_computed_tokens=n,
                )
                meta = scheduler.build_connector_meta(
                    NS(scheduled_new_reqs=[new], num_scheduled_tokens={"test": 36 - n})
                )
                worker.bind_connector_metadata(meta)
                dst = {k: torch.zeros_like(v) for k, v in src.items()}
                worker.register_kv_caches(dst)
                worker.start_load_kv(None)
                for k, v in src.items():
                    if n:
                        assert torch.equal(dst[k][[3, 4]], v[[5, 2]]) and not dst[k][1].any()
                    worker.save_kv_layer(k, v, None)
                worker.wait_for_save()
                worker.clear_connector_metadata()
            r.cache_salt = "different"
            assert scheduler.get_num_new_matched_tokens(r, 0) == (0, False)
            assert not torch.cuda.is_initialized()
            print("PASS", dict(worker.store.count))
        finally:
            worker.shutdown()


if __name__ == "__main__":
    main()
