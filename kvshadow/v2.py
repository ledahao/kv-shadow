"""Experimental serial vLLM V1 connector with incremental full-block capture."""

from dataclasses import dataclass

from safetensors.torch import load, save
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from .blocks import Writer, chain
from .capture import block_first
from .connector import ShadowConnector
from .fast import Matcher


@dataclass
class BlockPlan(KVConnectorMetadata):
    reads: tuple = ()
    writes: tuple = ()


class BlockConnector(ShadowConnector):
    allow_tp8 = True

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        opts = self._kv_transfer_config.kv_connector_extra_config
        self.ttl = int(opts.get("ttl_s", 259200))
        self.writer = None
        self.disk_trial = opts.get("disk_trial", False)
        if self.disk_trial and not opts.get("audit"):
            raise ValueError("disk trial requires private audit")
        if self.store:
            if self.disk_trial:
                self.store.promote_writes = False
            self.store.ttl = self.ttl
            self.writer = Writer(self.store, int(opts["queue_bytes"]), save)
        self.matcher = Matcher(self.roots, self.ttl) if not self.store else None
        self.audit = opts.get("capture_debug", False)
        self.active = {}
        self.cap = int(opts.get("max_write_blocks", 32))

    def keys(self, r, ids):
        if (
            not r.cache_salt
            or r.mm_features
            or r.lora_request
            or getattr(r, "prompt_embeds", None) is not None
        ):
            return []
        return list(chain(self.domain, self.revision, r.cache_salt, ids, self.size))

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if not request.prompt_token_ids or num_computed_tokens % self.size:
            return 0, False
        if (
            request.mm_features
            or request.lora_request
            or getattr(request, "prompt_embeds", None) is not None
            or not request.cache_salt
        ):
            return 0, False
        return self.matcher.match(
            (self.domain, self.revision, request.cache_salt),
            request.prompt_token_ids,
            self.size,
            num_computed_tokens,
        ), False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.plans[request.request_id] = (request, num_external_tokens)

    def build_connector_meta(self, scheduler_output):
        s = scheduler_output
        for rid in s.finished_req_ids:
            self.active.pop(rid, None)
            self.plans.pop(rid, None)
        for req in s.scheduled_new_reqs:
            if req.req_id not in self.plans:
                continue
            r, n = self.plans.pop(req.req_id)
            self.active.clear()
            self.active[req.req_id] = (r, list(req.block_ids[0]))
            return self.plan(
                r, req.block_ids[0], req.num_computed_tokens, s.num_scheduled_tokens[req.req_id], n
            )
        c = s.scheduled_cached_reqs
        for i, rid in enumerate(c.req_ids):
            if rid in c.resumed_req_ids:
                self.active.pop(rid, None)
                if self.plans.pop(rid, (None, 0))[1]:
                    raise RuntimeError("resumed external request unsupported")
                continue
            if rid in self.active:
                r, blocks = self.active[rid]
                more = c.new_block_ids[i]
                if more:
                    blocks.extend(more[0])
                return self.plan(
                    r, blocks, c.num_computed_tokens[i], s.num_scheduled_tokens[rid], 0
                )
        return BlockPlan()

    def plan(self, r, blocks, done, scheduled, external):
        stop = min(done + scheduled, len(r.all_token_ids)) // self.size
        start = done // self.size
        if external % self.size or external > done:
            raise ValueError("invalid external span")
        if not external and stop <= start:
            return BlockPlan()
        keys = self.keys(r, r.all_token_ids[: stop * self.size])
        if not keys and not external:
            return BlockPlan()
        if len(keys) != stop or len(blocks) < stop or len(set(blocks[:stop])) != stop:
            raise ValueError("invalid block mapping")
        reads = tuple(
            zip(
                keys[start - external // self.size : start],
                blocks[start - external // self.size : start],
            )
        )
        writes = tuple(zip(keys[start : start + self.cap], blocks[start:stop]))
        if self.audit and writes:
            print("KV plan", done, scheduled, len(writes), flush=True)
        return BlockPlan(reads, writes)

    def start_load_kv(self, forward_context, **kwargs):
        self.saved.clear()
        plan = self._get_connector_metadata()
        with gpu_sync_allowed():
            for key, idx in plan.reads:
                raw = self.store.get(key)
                if raw is None:
                    raise RuntimeError("missing scheduled block")
                data = load(raw)
                if data.keys() != self.layers:
                    raise ValueError("incomplete layers")
                for name, src in data.items():
                    dst = self.caches.get(name)
                    if dst is None:
                        dst = forward_context.no_compile_layers[name].kv_cache
                    dst = block_first(dst, self.size)
                    if src.shape != dst[idx].shape or src.dtype != dst.dtype:
                        raise ValueError("invalid layout")
                    dst[idx].copy_(src)

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        plan = self._get_connector_metadata()
        if not plan.writes or layer_name not in self.layers:
            return
        kv_layer = block_first(kv_layer, self.size)
        with gpu_sync_allowed():
            for key, idx in plan.writes:
                self.saved.setdefault(key, {})[layer_name] = (
                    kv_layer[idx].detach().to("cpu", copy=True).contiguous()
                )

    def wait_for_save(self):
        plan = self._get_connector_metadata()
        if plan.writes:
            # Some eager attention paths omit per-layer save callbacks. Gather
            # only missing layers before returning control to the scheduler.
            for name in self.layers:
                missing = [(k, i) for k, i in plan.writes if name not in self.saved.get(k, {})]
                if not missing:
                    continue
                if name not in self.caches:
                    raise RuntimeError(f"no registered KV layer; registered={len(self.caches)}")
                cache = block_first(self.caches[name], self.size)
                with gpu_sync_allowed():
                    for k, i in missing:
                        self.saved.setdefault(k, {})[name] = cache[i].detach().to("cpu", copy=True).contiguous()
        if self.audit and plan.writes:
            print("KV capture", len(self.saved), len(self.layers), len(next(iter(self.saved.values()), {})),
                  dict(self.writer.count), flush=True)
        for key, data in self.saved.items():
            if data.keys() == self.layers:
                size = sum(t.numel()*t.element_size() for t in data.values())
                if not self.writer.submit(key, data, size) and self.disk_trial:
                    self.writer.q.join()
                    if not self.writer.submit(key, data, size):
                        raise RuntimeError("private write queue full")
        self.saved.clear()

    def shutdown(self):
        if self.matcher:
            self.matcher.close()
        if self.writer:
            self.writer.close()
            self.writer = None
        super().shutdown()
