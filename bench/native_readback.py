"""Isolated vLLM native file-tier -> empty CPU primary verification.

Run only in a disposable, CPU-only engine environment. No engine process,
GPU, model or existing cache directory is opened. Results are JSON.
"""
import argparse
import hashlib
import inspect
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

from kvshadow.hardware import require_tier
from kvshadow.hints import Channel
from kvshadow.layout import Layout
from kvshadow.native import connector


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def fingerprint(root):
    """Bind the smoke test to the actual imported Python offload tree."""
    files = sorted(root.rglob("*.py"))
    check(files, "missing offload source")
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return dict(source_files=len(files), source_sha256=digest.hexdigest())


def verify_hook(hook, profile, spec, generation):
    """Reject stale layout metadata or a different hint extension on sys.path."""
    from kvshadow_hint.agent_tier import AgentHints
    from vllm.v1.kv_offload.base import ReqContext

    expected = Path(__file__).resolve().parents[1] / "kvshadow/agent_tier.py"
    check(type(hook) is AgentHints and Path(inspect.getfile(AgentHints)).resolve() == expected,
          "unexpected hint module")
    check(not hook.disabled and profile == hook.profile, "inactive or stale hint profile")
    layout = Layout.from_spec(spec)
    check(profile["api"] == "claim" and profile["protocol"] == 2 and
          profile["generation"] == generation and profile["block_tokens"] == layout.unit and
          profile["block_bytes"] == spec.kv_bytes_per_chunk and
          profile["layout_id"] == layout.signature and profile["groups"] == layout.export(),
          "incompatible hint layout")
    req = ReqContext(req_id="check-read-only")
    check(hook.on_new_request(req).receives_stores is False, "hint extension accepts writes")


def seed(spec, tier, keys, payload):
    import numpy as np
    from vllm.v1.kv_offload.base import ReqContext
    from vllm.v1.kv_offload.tiering.base import ParentContext
    from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
    from vllm.v1.kv_offload.tiering.manager import TieringTransferJob

    view = memoryview(bytearray(spec.num_chunks*4096)).cast("B", (spec.num_chunks, 4096))
    view.cast("B")[:len(keys)*4096] = b"".join(payload)
    ctx = ParentContext(lock=threading.Lock(), kv_view=view)
    writer = SecondaryTierFactory.create_secondary_tier(dict(tier), ctx, spec)
    req = ReqContext(req_id="seed")
    try:
        writer.on_new_request(req)
        job = TieringTransferJob(job_id=1, req_context=req, keys=keys, is_promotion=False,
                                 chunk_ids=np.arange(len(keys), dtype=np.int64))
        writer.submit_store(job)
        deadline = time.monotonic()+3
        while time.monotonic() < deadline:
            results = list(writer.get_finished_jobs())
            if results:
                result, = results
                check(result.success and result.job_id == 1, "file-tier store failed")
                return
            time.sleep(.002)
        raise TimeoutError("file-tier store timeout")
    finally:
        writer.on_request_finished(req)
        writer.shutdown()


def readback(manager, agent, keys, chunks, payload, spec, generation):
    from vllm.v1.kv_offload.base import LookupResult, ReqContext, ScheduleEndContext

    profile = json.loads((agent/"layout.json").read_text())
    primary = manager.primary_tier
    step = ScheduleEndContext(*[[] for _ in ScheduleEndContext._fields])
    hook = manager.secondary_tiers[-1]
    verify_hook(hook, profile, spec, generation)
    check(len(profile["groups"]) == len(keys), "missing offload groups")
    client = Channel(agent)

    def probe(empty):
        req = ReqContext(req_id="before" if empty else "after")
        primary.on_new_request(req)
        try:
            states = [primary.lookup(key, req) for key in keys]
            check(all(s == (LookupResult.MISS if empty else LookupResult.HIT) for s in states),
                  "unexpected primary residency")
            if not empty:
                transfer = primary.prepare_load(keys, req)
                try:
                    view = primary.get_kv_memoryview().cast("B")
                    width = profile["block_bytes"]
                    restored = [bytes(view[int(i)*width:(int(i)+1)*width])
                                for i in transfer.chunk_ids]
                    check(restored == payload, "restored bytes differ")
                finally:
                    primary.complete_load(keys, req)
        finally:
            primary.on_request_finished(req)

    try:
        probe(True)
        message = dict(layout=profile["layout_id"], chunks=chunks)
        ticket = "b"*64
        deadline = time.monotonic()+2
        check(client.submit(profile["generation"], ticket, message, deadline), "submit failed")
        while time.monotonic() < deadline:
            manager.on_schedule_end(step)
            replies = list(client.receipts())
            if replies:
                check(len(replies) == 1 and replies[0][0] == ticket and replies[0][2] is True,
                      "no confirmed pending transition")
                break
            time.sleep(.002)
        else:
            raise TimeoutError(f"no ready receipt: {dict(hook.inbox.stats)}")
        probe(False)
        # A distinct lookup must miss, with no additional ready receipt.
        time.sleep(.26)
        missing = dict(message, chunks=[[chunks[0][0], "f"*64]])
        deadline = time.monotonic()+2
        check(client.submit(profile["generation"], "d"*64, missing, deadline), "miss submit failed")
        while time.monotonic() < deadline:
            manager.on_schedule_end(step)
            check(not list(client.receipts()), "false positive on missing key")
            if hook.inbox.stats["miss"]:
                break
            time.sleep(.002)
        else:
            raise TimeoutError("miss not observed")
        check(hook.inbox.stats["ready"] == 1 and not hook.has_pending_work()
              and not manager.has_pending_work(), "pending native work")
        return dict(api=profile["api"], groups=len(keys), restored_bytes=sum(map(len, payload)),
                    initially_empty=True, byte_exact=True, miss_rejected=True,
                    pending_to_ready=True, pending_work=False)
    finally:
        client.close()


def verify(expected=None):
    require_tier()
    import vllm
    from vllm.v1.kv_offload import base, config as c
    from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

    root = Path(base.__file__).resolve().parent
    info = fingerprint(root)
    if expected:
        check(info["source_sha256"] == expected, "offload source mismatch")
    with tempfile.TemporaryDirectory(prefix="kvcheck-", dir="/tmp") as tmp:
        directory = Path(tmp).resolve()
        agent = directory / "agent"
        agent.mkdir(mode=0o700)
        options = dict(backend="fs", agent_dir=str(agent), generation="a"*64,
                       cache_root=str(directory/"cache"), cpu_mib=4)
        extra = connector(options)["kv_connector_extra_config"]
        groups = tuple(c.OffloadingGroupConfig(tokens_per_block=256, layer_names=(f"layer.{i}",),
                                               group_id=i, sliding_window_size_in_chunks=2 if i == 0 else None)
                       for i in range(5))
        parallel = c.OffloadingParallelConfig(rank=0, world_size=8, local_world_size=8, tp_size=8,
            pp_size=1, pcp_size=1, dcp_size=1, data_parallel_index=0, data_parallel_size=1,
            data_parallel_rank_local=0, is_parallelism_agnostic=False)
        cfg = c.OffloadingConfig(groups=groups, worker_kv_bytes_per_block=512,
            enable_kv_cache_events=True, extra_config=extra, engine_id=directory.name,
            model=c.OffloadingModelConfig(name="test", dtype="float16", max_model_len=131072),
            cache=c.OffloadingCacheConfig(tokens_per_hash=256, blocks_per_chunk=1), parallel=parallel)
        spec = TieringOffloadingSpec(cfg)
        width = spec.kv_bytes_per_chunk
        check(width == 4096, "unexpected fixture stride")
        chunks = [[i, hashlib.sha256(f"chunk-{i}".encode()).hexdigest()] for i in range(len(groups))]
        keys = [base.make_offload_key(bytes.fromhex(h), gid) for gid, h in chunks]
        payload = [hashlib.shake_256(key).digest(width) for key in keys]
        seed(spec, extra["secondary_tiers"][0], keys, payload)
        factory = spec.get_manager
        manager = factory(None) if "offloading_parent" in inspect.signature(factory).parameters else factory()
        try:
            result = readback(manager, agent, keys, chunks, payload, spec, options["generation"])
        finally:
            manager.shutdown()
        check(not list(agent.iterdir()), "hint files left behind")
    return dict(schema="kv-shadow.readback.v1", source="synthetic", version=vllm.__version__,
                python=sys.version.split()[0], tp_metadata=8, gpu_inference=False,
                plugin_in_target_process=True, nvme_measured=False, **info, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-sha256", help="required offload source fingerprint")
    print(json.dumps(verify(parser.parse_args().expect_sha256)))
