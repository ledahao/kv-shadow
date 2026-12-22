"""vLLM V1 serial full-attention connector, one trusted replica per root."""

from dataclasses import dataclass

import torch
from safetensors.torch import load, save
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from .tier import Tier, path, prefix, private


@dataclass
class Plan(KVConnectorMetadata):
    key: str = ""
    blocks: tuple[int, ...] = ()
    restore: bool = False


class ShadowConnector(KVConnectorBase_V1):
    allow_tp8 = False

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        opts = self._kv_transfer_config.kv_connector_extra_config
        self.root = private(opts["root"])
        pc = vllm_config.parallel_config
        world = pc.world_size
        self.roots = [self.root]
        self.revision = opts["revision"]
        if world == 8 and self.allow_tp8:
            if (
                pc.tensor_parallel_size != 8
                or pc.pipeline_parallel_size != 1
                or getattr(pc, "data_parallel_size", 1) != 1
                or not opts.get("epoch")
            ):
                raise ValueError("TP8 needs a shared root and unique epoch")
            import hashlib
            import json

            group = hashlib.sha256(
                json.dumps([self.revision, opts["epoch"], 8]).encode()
            ).hexdigest()[:16]
            self.revision += ":tp8:" + group
            self.roots = [private(self.root / group / str(i)) for i in range(8)]
            if role == KVConnectorRole.WORKER:
                from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

                self.root = self.roots[get_tensor_model_parallel_rank()]
        elif world != 1:
            raise ValueError("unsupported topology")
        self.domain = opts["domain"]
        self.size = vllm_config.cache_config.block_size
        self.length = int(opts["prefix_tokens"])
        groups = kv_cache_config.kv_cache_groups
        sched = vllm_config.scheduler_config
        if (
            len(groups) != 1
            or sched.max_num_seqs != 1
            or sched.async_scheduling
            or not vllm_config.model_config.enforce_eager
            or self.length <= 0
            or self.length % self.size
            or groups[0].kv_cache_spec.block_size != self.size
            or type(groups[0].kv_cache_spec).__name__ != "FullAttentionSpec"
        ):
            raise ValueError("requires serial eager full attention and aligned prefix")
        self.layers = set(groups[0].layer_names)
        self.plans = {}
        self.saved = {}
        self.caches = {}
        self.store = None
        if role == KVConnectorRole.WORKER:
            self.store = Tier(
                self.root,
                int(opts["ram_bytes"]),
                int(opts["disk_bytes"]),
                listen=True,
                audit=opts.get("audit", False),
            )

    def identity(self, r):
        ids = r.prompt_token_ids
        if (
            not ids
            or len(ids) <= self.length
            or r.mm_features
            or r.lora_request
            or getattr(r, "prompt_embeds", None) is not None
            or not r.cache_salt
        ):
            return ""
        return prefix(self.domain, self.revision, r.cache_salt, ids[: self.length])

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        key = self.identity(request)
        if not num_computed_tokens and key and path(self.root, key).is_file():
            return self.length, False
        return 0, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        key = self.identity(request)
        if num_external_tokens and (not key or num_external_tokens != self.length):
            raise ValueError("partial external match")
        if key:
            self.plans[request.request_id] = (key, bool(num_external_tokens))

    def build_connector_meta(self, scheduler_output):
        plans, self.plans = self.plans, {}
        for req in scheduler_output.scheduled_new_reqs:
            if req.req_id not in plans:
                continue
            key, restore = plans.pop(req.req_id)
            n = self.length // self.size
            ids = tuple(req.block_ids[0][:n])
            if not restore and (
                req.num_computed_tokens
                or scheduler_output.num_scheduled_tokens[req.req_id] < self.length
            ):
                continue
            if len(ids) != n or len(set(ids)) != n:
                raise ValueError("invalid block mapping")
            return Plan(key, ids, restore)
        if any(restore for _, restore in plans.values()):
            raise RuntimeError("unsupported resumed external load")
        return Plan()

    def register_kv_caches(self, kv_caches):
        self.caches = kv_caches

    def start_load_kv(self, forward_context, **kwargs):
        self.saved.clear()
        plan = self._get_connector_metadata()
        if not plan.restore:
            return
        raw = self.store.get(plan.key)
        if raw is None:
            raise RuntimeError("KV disappeared after scheduling")
        data = load(raw)
        if set(data) != self.layers:
            raise ValueError("layer mismatch")
        with gpu_sync_allowed():
            for name, src in data.items():
                dst = self.caches.get(name)
                if dst is None:
                    dst = forward_context.no_compile_layers[name].kv_cache
                if src.shape != (len(plan.blocks), *dst.shape[1:]) or src.dtype != dst.dtype:
                    raise ValueError("KV layout mismatch")
                dst.index_copy_(0, torch.tensor(plan.blocks, device=dst.device), src.to(dst.device))

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        plan = self._get_connector_metadata()
        if plan.key and not plan.restore and layer_name in self.layers:
            with gpu_sync_allowed():
                ids = torch.tensor(plan.blocks, device=kv_layer.device)
                self.saved[layer_name] = kv_layer.detach().index_select(0, ids).cpu().contiguous()

    def wait_for_save(self):
        if self.saved and self.saved.keys() == self.layers:
            self.store.put(self._get_connector_metadata().key, save(self.saved))
        self.saved.clear()

    def shutdown(self):
        if self.store is not None:
            self.store.close()
            self.store = None
