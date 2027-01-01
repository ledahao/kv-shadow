"""Isolated vLLM native file-tier -> empty CPU primary verification.

Run only in a disposable, CPU-only engine environment. No engine process,
GPU, model or existing cache directory is opened. Results are JSON.
"""
import hashlib
import inspect
import json
import sys
import threading
import time
from numbers import Integral
from pathlib import Path

from kvshadow.engine import imported_tree, run_check
from kvshadow.hardware import require_tier
from kvshadow.hints import Channel
from kvshadow.layout import Layout
from kvshadow.native import connector
from kvshadow.wire import parse


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_fixture(spec):
    """Compare the effective engine spec with the independent test contract."""
    # The engine may normalize or mutate its input config. Comparing only
    # the plugin's layout.json with the same spec cannot detect that drift.
    parallel = spec.config.parallel
    expected = dict(rank=0, world_size=8, local_world_size=8, tp_size=8, pp_size=1,
                    pcp_size=1, dcp_size=1, data_parallel_size=1,
                    data_parallel_index=0, data_parallel_rank_local=0)
    for name, value in expected.items():
        actual = getattr(parallel, name)
        check(type(actual) is int and actual == value, "unexpected fixture parallelism")
    check(parallel.is_parallelism_agnostic is False
          and spec.config.enable_kv_cache_events is True
          and type(spec.config.worker_kv_bytes_per_block) is int
          and spec.config.worker_kv_bytes_per_block == 512, "unexpected fixture worker config")
    layout = Layout.from_spec(spec)
    check(layout.unit == 256 and spec.blocks_per_chunk == 1 and
          layout.export() == [dict(id=i, tokens=256, window=2 if i == 0 else None)
                              for i in range(5)], "unexpected fixture groups")
    check(type(spec.kv_bytes_per_chunk) is int and spec.kv_bytes_per_chunk == 4096
          and type(spec.num_chunks) is int and 15 <= spec.num_chunks <= 1024,
          "unexpected fixture allocation")
    return parallel.tp_size


def verify_hook(hook, profile, spec, generation):
    """Reject stale layout metadata or a different hint extension on sys.path."""
    from kvshadow_hint.agent_tier import AgentHints
    from vllm.v1.kv_offload.base import ReqContext

    expected = Path(__file__).resolve().parents[1] / "kvshadow/agent_tier.py"
    check(type(hook) is AgentHints and Path(inspect.getfile(AgentHints)).resolve() == expected,
          "unexpected hint module")
    # Python mapping equality would also accept 2.0 for protocol 2 and
    # False for group 0. The wire profile must echo the typed layout.
    check(not hook.disabled and json.dumps(profile, sort_keys=True, allow_nan=False) ==
          json.dumps(hook.profile, sort_keys=True, allow_nan=False), "inactive or stale hint profile")
    capacity = hook._primary_kv_view.nbytes
    check(type(capacity) is int and 0 < capacity <= 4 << 20 and
          capacity == spec.num_chunks * spec.kv_bytes_per_chunk and
          profile["cpu_mib"] == capacity >> 20, "inconsistent primary capacity")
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
                check(result.success is True and type(result.job_id) is int and result.job_id == 1,
                      "file-tier store failed")
                return
            time.sleep(.002)
        raise TimeoutError("file-tier store timeout")
    finally:
        try:
            writer.on_request_finished(req)
        finally:
            writer.shutdown()


def readback(manager, agent, all_keys, all_chunks, payload, spec, generation):
    from vllm.v1.kv_offload.base import LookupResult, ReqContext, ScheduleEndContext, make_offload_key

    profile = parse((agent/"layout.json").read_bytes())
    primary = manager.primary_tier
    step = ScheduleEndContext(*[[] for _ in ScheduleEndContext._fields])
    hook = manager.secondary_tiers[-1]
    verify_fixture(hook._offloading_spec)
    verify_hook(hook, profile, spec, generation)
    groups = len(profile["groups"])
    check(len(all_keys) == len(payload) == len(all_chunks) == 3 * groups, "missing offload groups")
    keys, chunks = all_keys[:groups], all_chunks[:groups]
    client = Channel(agent)

    def advance(context=step):
        manager.on_schedule_end(context)
        check(not hook.disabled and not any(hook.inbox.stats[k]
              for k in ("failed", "errors", "expired", "rejected")), "native hint lifecycle failed")

    def settled():
        # has_pending_work describes scheduler progress, not whether every
        # request was released. Inspect available counters only here, in
        # the isolated fixture where there is no concurrent engine traffic.
        check(hook.inbox.active is None and not hook.inbox.completed
              and not hook.has_pending_work() and not manager.has_pending_work(),
              "pending native work")
        for name in ("_req_state", "_jobs", "_pending_load_submissions", "_deferred_releases",
                     "_inflight_promotion_keys", "_promotion_failed_requests"):
            if hasattr(manager, name):
                state = getattr(manager, name)
                check(isinstance(state, (dict, set)) and not state, "unreleased native state")

    def probe(name, order=None, *, empty=False, foreground=False, cancel=False, held=(),
              peer=None, cancel_peer=False, defer=False):
        # Keep the oracle independent even if prepare_load mutates its input.
        if order is None:
            order = range(len(keys))
        original = tuple(all_keys[i] for i in order)
        selected = list(original)
        expected = [payload[i] for i in order]
        req = ReqContext(req_id=name)
        owner = manager if foreground else primary

        def pins(pinned):
            if foreground:
                # A second request may cancel while the first is loading.
                # Releasing shared chunks must not free the other reader's pins.
                check(all(primary.is_evictable(k) is (not (k in held or pinned and k in original))
                          for k in all_keys), "wrong foreground pins")

        pins(False)
        owner.on_new_request(req)
        try:
            states = [owner.lookup(key, req) for key in selected]
            check(all(s == (LookupResult.MISS if empty else LookupResult.HIT) for s in states),
                  "unexpected primary residency")
            if foreground:
                from vllm.v1.metrics.cache_hit_source import CacheHitSource
                sources = owner.commit_hits(selected, req)
                check(tuple(selected) == original and sources is not None and set(sources) == set(original)
                      and all(sources[k] is CacheHitSource.HOST for k in original),
                      "foreground commit did not find the warmed keys")
                pins(True)
                if defer:
                    # The plan is accepted but not loading yet. A live
                    # plan must survive a scheduling boundary. Omitting
                    # it on the next step must release the committed pins
                    # before request cleanup can hide a leak.
                    advance(step._replace(live_plan_req_ids=[req.req_id]))
                    pins(True)
                    advance()
                    pins(False)
                    return
            if not empty:
                if cancel:
                    return
                transfer = owner.prepare_load(selected, req)
                try:
                    pins(True)
                    view = primary.get_kv_memoryview().cast("B")
                    width = profile["block_bytes"]
                    slots = transfer.chunk_ids
                    check(tuple(selected) == original and len(slots) == len(selected) and all(
                        isinstance(i, Integral) and not isinstance(i, bool)
                        and 0 <= int(i) < min(spec.num_chunks, len(view)//width)
                        for i in slots), "invalid primary chunk IDs")
                    indices = [int(i) for i in slots]
                    check(len(set(indices)) == len(selected), "aliased primary chunks")
                    locations = dict(zip(original, indices))
                    if peer is not None:
                        other = probe("foreground-peer" if cancel_peer else "foreground-peer-load",
                                      peer, foreground=True, cancel=cancel_peer, held=original)
                        pins(True)
                        if not cancel_peer:
                            check(all(locations[k] == other[k] for k in locations.keys() & other.keys()),
                                  "shared chunk moved during overlapping loads")
                        check(tuple(transfer.chunk_ids) == tuple(indices), "peer changed load plan")
                        view = primary.get_kv_memoryview().cast("B")
                    restored = [bytes(view[i*width:(i+1)*width]) for i in indices]
                    check(restored == expected, "restored bytes differ")
                finally:
                    owner.complete_load(list(original), req)
                pins(False)
                return locations
        finally:
            owner.on_request_finished(req)
            pins(False)

    try:
        probe("before", range(len(all_keys)), empty=True)
        message = dict(layout=profile["layout_id"], chunks=chunks)
        # All earlier negative cases had resident siblings. Exercise the
        # actual cold lookup path before any promotion populates primary.
        partial = dict(message, chunks=chunks[:-1] + [[chunks[-1][0], "f"*64]])
        deadline = time.monotonic()+2
        check(client.submit(profile["generation"], "e"*64, partial, deadline), "cold miss submit failed")
        while time.monotonic() < deadline:
            advance()
            check(not list(client.receipts()), "false ready on partial cold prefix")
            if hook.inbox.stats["miss"]:
                break
            time.sleep(.002)
        else:
            raise TimeoutError("cold miss not observed")
        check(not hook.inbox.claimed and hook.inbox.miss_index == len(keys)-1,
              "premature miss or partial promotion")
        probe("after-cold-miss", range(len(all_keys)), empty=True)
        settled()
        time.sleep(.26)
        ticket = "b"*64
        deadline = time.monotonic()+2
        check(client.submit(profile["generation"], ticket, message, deadline), "submit failed")
        while time.monotonic() < deadline:
            advance()
            replies = list(client.receipts())
            if replies:
                check(len(replies) == 1 and replies[0][0] == ticket and replies[0][2] is True,
                      "no confirmed pending transition")
                # The fixture starts with an empty primary and has no other
                # reader. Every group must be claimed by this hint itself.
                check(hook.inbox.claimed == set(keys), "incomplete group promotion")
                break
            time.sleep(.002)
        else:
            raise TimeoutError(f"no ready receipt: {dict(hook.inbox.stats)}")
        probe("after")
        # Reading the whole batch in write order cannot detect a loader
        # that always returns slots 0..N-1 independently of the key.
        for group in reversed(range(len(keys))):
            probe(f"after-{group}", (group,))
        # A bulk loader can sort keys or mishandle partial batches while
        # still satisfying every singleton and the original ordered batch.
        probe("permuted", (3, 0, 4, 1, 2))
        probe("subset", (4, 0, 2))
        settled()
        # A second tool hint can see the entire prefix in the primary.
        # It must acknowledge readiness without claiming a new promotion.
        time.sleep(.26)
        hot = "c"*64
        deadline = time.monotonic()+2
        check(client.submit(profile["generation"], hot, message, deadline), "hot submit failed")
        while time.monotonic() < deadline:
            advance()
            replies = list(client.receipts())
            if replies:
                check(len(replies) == 1 and replies[0][0] == hot and replies[0][2] is False
                      and not hook.inbox.claimed, "resident prefix promoted again")
                break
            time.sleep(.002)
        else:
            raise TimeoutError("no resident receipt")
        probe("after-hot")
        settled()
        # A completely unrelated key cannot expose a prefix shortened by
        # an adapter. Vary each byte independently at the same group ID.
        # Keep the final-byte variants for the file-tier probes below.
        absent = set()
        altered_prefixes = []
        req = ReqContext(req_id="absent-primary")
        primary.on_new_request(req)
        try:
            for gid, prefix in chunks:
                raw = bytes.fromhex(prefix)
                for pos in range(len(raw)):
                    changed = raw[:pos] + bytes([raw[pos] ^ 1]) + raw[pos+1:]
                    key = make_offload_key(changed, gid)
                    check(key not in keys and key not in absent, "aliased absent prefix")
                    absent.add(key)
                    check(primary.lookup(key, req) == LookupResult.MISS, "false primary prefix hit")
                altered_prefixes.append(changed.hex())
        finally:
            primary.on_request_finished(req)
        # Independently substitute each prefix on the secondary lookup
        # path. A valid primary MISS alone cannot exclude a false file hit.
        for attempt, group in enumerate(reversed(range(len(keys))), 1):
            time.sleep(.26)  # honour the normal Inbox admission interval
            altered = chunks.copy()
            altered[group] = [chunks[group][0], altered_prefixes[group]]
            missing = dict(message, chunks=altered)
            deadline = time.monotonic()+2
            negative = "d"*64 if attempt == 1 else f"{attempt:064x}"
            check(client.submit(profile["generation"], negative, missing, deadline), "miss submit failed")
            while time.monotonic() < deadline:
                advance()
                check(not list(client.receipts()), "false positive on missing key")
                if hook.inbox.stats["miss"] == attempt + 1:
                    break
                time.sleep(.002)
            else:
                raise TimeoutError("miss not observed")
            check(hook.inbox.hits_before_miss == group and not hook.inbox.claimed,
                  "unexpected negative probe boundary or promotion")
            # A failed promotion must not discard or overwrite resident siblings.
            probe(f"after-miss-{group}")
            settled()
        check(hook.inbox.stats["accepted"] == 3 + len(keys) and hook.inbox.stats["miss"] == 1 + len(keys)
              and hook.inbox.stats["ready"] == 2, "unexpected hint counters")
        # Extend a partially resident prefix. Each group has two distinct
        # blocks. Matching only the group ID or reloading the hot half
        # must not satisfy this independent check of the second claim.
        second = range(groups, 2 * groups)
        third = range(2 * groups, 3 * groups)
        probe("continuation-before", range(groups, len(all_keys)), empty=True)
        layout = Layout.from_spec(spec)
        warm, mixed = layout.slice([chunks[0][1], all_chunks[groups][1]], 0, 512, hook.inbox.limit)
        order = [i for group in range(groups) for i in (group, group + groups)]
        check(warm == 512 and mixed == [all_chunks[i] for i in order], "wrong continuation layout")

        def extend(ticket, plan, new):
            time.sleep(.26)
            deadline = time.monotonic()+2
            check(client.submit(generation, ticket, dict(message, chunks=plan), deadline),
                  "continuation submit failed")
            while time.monotonic() < deadline:
                advance()
                replies = list(client.receipts())
                if replies:
                    check(len(replies) == 1 and replies[0][0] == ticket and replies[0][2] is True
                          and hook.inbox.claimed == {all_keys[i] for i in new}, "wrong continuation claim")
                    break
                time.sleep(.002)
            else:
                raise TimeoutError("no continuation receipt")

        extend("a"*64, mixed, second)
        probe("continuation", order)
        probe("continuation-reversed", order[::-1])
        probe("continuation-old")
        probe("continuation-new", second)
        settled()
        # Group zero now excludes its oldest block. Full-history groups
        # still need three blocks apiece, even with a shared prefix hash.
        vector = [all_chunks[i][1] for i in (0, groups, 2 * groups)]
        warm, shifted = layout.slice(vector, 0, 768, hook.inbox.limit)
        active = [g + block*groups for g in range(groups) for block in range(3) if g or block]
        check(warm == 768 and shifted == [all_chunks[i] for i in active], "wrong sliding window")
        probe("window-before", third, empty=True)
        # A missing last chunk must not launch partial promotions.
        time.sleep(.26)
        deadline = time.monotonic()+2
        incomplete = shifted[:-1] + [[groups-1, "f"*64]]
        check(client.submit(generation, "7"*64, dict(message, chunks=incomplete), deadline),
              "window miss submit failed")
        misses = hook.inbox.stats["miss"]
        while time.monotonic() < deadline:
            advance()
            check(not list(client.receipts()), "false ready on partial window")
            if hook.inbox.stats["miss"] == misses + 1:
                break
            time.sleep(.002)
        else:
            raise TimeoutError("window miss not observed")
        check(not hook.inbox.claimed and hook.inbox.miss_index == len(active)-1,
              "premature window miss or partial promotion")
        probe("window-retained", order)
        probe("window-missing", third, empty=True)
        settled()
        extend("8"*64, shifted, third)
        probe("window", active)
        probe("window-reversed", active[::-1])
        probe("window-new", third)
        probe("window-all", range(len(all_keys)))
        settled()
        # A primary-only probe cannot prove a subsequent scheduled request
        # can commit these hits. Cancel a plan, then load in a fresh request.
        probe("foreground-cancel", active, foreground=True, cancel=True)
        settled()
        probe("foreground-load", active[::-1], foreground=True)
        settled()
        probe("foreground-deferred", active, foreground=True, defer=True)
        settled()
        # Two turns share nine blocks. The earlier turn needs the old
        # sliding-window head plus those nine. Cancelling it while the
        # longer load is outstanding must release exactly one extra block.
        shared = len(set(active).intersection(order))
        check(shared == 9 and len(order) == 10, "unexpected shared prefix")
        probe("foreground-shared", active, foreground=True, peer=order, cancel_peer=True)
        settled()
        # The longer cancelled request owns five unique chunks. Keep the
        # preceding turn's old window head pinned while releasing those five.
        probe("foreground-keep-short", order, foreground=True, peer=active, cancel_peer=True)
        settled()
        # Both requests now prepare and complete a load. Exercise each
        # completion order with the other reader still holding its plan.
        probe("foreground-long", active, foreground=True, peer=order[::-1])
        settled()
        probe("foreground-short", order, foreground=True, peer=active[::-1])
        settled()
        # Recheck every byte after both readers have released their pins.
        # There has been no pressure, new promotion or eviction in between.
        probe("post-release", range(len(all_keys)-1, -1, -1))
        settled()
        return dict(api=profile["api"], groups=groups, restored_bytes=sum(map(len, payload[:groups])),
                    continuation_bytes=sum(map(len, payload[groups:2*groups])),
                    window_bytes=sum(map(len, payload[2*groups:])), window_chunks=len(active),
                    foreground_host_chunks=len(active), cancel_released=True, load_released=True,
                    shared_chunks=shared, peer_cancel_isolated=True,
                    peer_load_orders=2, peer_cancel_orders=2, shared_slots_stable=True,
                    post_release_chunks=len(all_keys), plan_steps=2,
                    initially_empty=True, byte_exact=True, miss_rejected=True,
                    pending_to_ready=True, pending_work=False)
    finally:
        client.close()


def verify(expected=None, *, source=None, reference=None):
    """Source entry point uses the same supervisor as the packaged CLI."""
    return run_check(Path(__file__).resolve().parents[1], sys.executable, source, expected,
                     "readback", reference=reference)


def phase(expected, *, scratch, source, write, fixture_id):
    """Run one side in a fresh target interpreter. Share only the file tier."""
    require_tier()
    import vllm
    from vllm.v1.kv_offload import base, config as c
    from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

    info = imported_tree(source)
    check(info["source_sha256"] == expected, "offload source mismatch")
    directory = Path(scratch).resolve() / "fixture"
    agent = directory / "agent"
    if write:
        directory.mkdir(mode=0o700)
        agent.mkdir(mode=0o700)
    else:
        check(agent.resolve(strict=True) == agent and not list(agent.iterdir()),
              "unexpected hint state before read")
    options = dict(backend="fs", agent_dir=str(agent), generation="a"*64,
                   cache_root=str(directory/"cache"), cpu_mib=4)
    extra = connector(options)["kv_connector_extra_config"]
    if not write:
        extra["secondary_tiers"][0]["access_mode"] = "read"
    groups = tuple(c.OffloadingGroupConfig(tokens_per_block=256, layer_names=(f"layer.{i}",),
                                           group_id=i, sliding_window_size_in_chunks=2 if i == 0 else None)
                   for i in range(5))
    parallel = c.OffloadingParallelConfig(rank=0, world_size=8, local_world_size=8, tp_size=8,
        pp_size=1, pcp_size=1, dcp_size=1, data_parallel_index=0, data_parallel_size=1,
        data_parallel_rank_local=0, is_parallelism_agnostic=False)
    cfg = c.OffloadingConfig(groups=groups, worker_kv_bytes_per_block=512,
        enable_kv_cache_events=True, extra_config=extra, engine_id=directory.parent.name,
        model=c.OffloadingModelConfig(name="test", dtype="float16", max_model_len=131072),
        cache=c.OffloadingCacheConfig(tokens_per_hash=256, blocks_per_chunk=1), parallel=parallel)
    spec = TieringOffloadingSpec(cfg)
    verify_fixture(spec)
    width = spec.kv_bytes_per_chunk
    # One prefix at the same token boundary must produce independent KV
    # keys across groups. Distinct input hashes would hide a lost group ID.
    # Both processes share a fresh fixture ID. Bytes or keys cached from
    # any previous probe cannot stand in for this round's file-tier load.
    prefix = hashlib.sha256(f"kv-shadow/shared-prefix/{fixture_id}".encode()).hexdigest()
    next_prefix = hashlib.sha256(bytes.fromhex(prefix) + b"/next").hexdigest()
    third_prefix = hashlib.sha256(bytes.fromhex(next_prefix) + b"/next").hexdigest()
    chunks = [[i, h] for h in (prefix, next_prefix, third_prefix) for i in range(len(groups))]
    keys = [base.make_offload_key(bytes.fromhex(h), gid) for gid, h in chunks]
    check(len(set(keys)) == len(chunks), "aliased offload group keys")
    payload = [hashlib.shake_256(f"kv-shadow/group/{fixture_id}/{i}".encode()).digest(width)
               for i in range(len(keys))]
    if write:
        seed(spec, extra["secondary_tiers"][0], keys, payload)
        verify_fixture(spec)
        check(info == imported_tree(source), "offload source changed during seed")
        return dict(schema="kv-shadow.seed.v1", version=vllm.__version__,
                    python=sys.version.split()[0], **info)
    factory = spec.get_manager
    manager = factory(None) if "offloading_parent" in inspect.signature(factory).parameters else factory()
    try:
        result = readback(manager, agent, keys, chunks, payload, spec, options["generation"])
        verify_fixture(spec)
    finally:
        manager.shutdown()
    tp = verify_fixture(spec)
    check(not list(agent.iterdir()), "hint files left behind")
    check(info == imported_tree(source), "offload source changed")
    return dict(schema="kv-shadow.readback.v1", source="synthetic", version=vllm.__version__,
                python=sys.version.split()[0], tp_metadata=tp, gpu_inference=False,
                plugin_in_target_process=True, nvme_measured=False, **info, **result)
