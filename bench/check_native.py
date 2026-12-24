"""Offline ABI smoke for an installed vLLM 0.35.0. No model, CUDA or real disk KV."""
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

from kvshadow.hints import Channel
from kvshadow.native import connector


def check():
    from vllm.v1.kv_offload.base import LookupResult, ScheduleEndContext, make_offload_key
    from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory

    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        directory = Path(tmp).resolve()
        generation, ticket = "a"*64, "b"*64
        config = dict(backend="fs", agent_dir=str(directory), generation=generation,
                      block_tokens=16, cache_root=str(directory / "fs"), cpu_mib=1)
        tiers = connector(config)["kv_connector_extra_config"]["secondary_tiers"]
        group = NS(group_id=0, sliding_window_size_in_chunks=None, tokens_per_block=16)
        spec = NS(config=NS(groups=[group]), tokens_per_hash=16, blocks_per_chunk=1)
        view = memoryview(bytearray(1 << 20)).cast("B", (256, 4096))
        hook = SecondaryTierFactory.create_secondary_tier(tiers[1], view, spec)
        client = Channel(directory)
        try:
            parent = Mock()
            parent.lookup.side_effect = [LookupResult.RETRY, LookupResult.HIT_PENDING,
                                         LookupResult.HIT]
            assert client.submit(generation, ticket, ["c"*64], time.monotonic()+1)
            assert hook.has_pending_work()
            for i in range(3):
                hook.serve_external_requests(parent)
                hook.on_schedule_end(ScheduleEndContext([], []))
            req = parent.on_new_request.call_args.args[0]
            parent.lookup.assert_called_with(make_offload_key(bytes.fromhex("c"*64), 0), req)
            parent.on_request_finished.assert_called_once_with(req)
            response, = client.receipts()
            assert response[0] == ticket and response[2] is True
            assert not hook.disabled and not hook.has_pending_work()
            assert not hook.on_new_request(req).receives_stores
            assert not list(hook.get_finished_jobs())
            hook.drain_jobs()
        finally:
            client.close()
            hook.shutdown()
        assert not list(directory.iterdir())
        print("Native hint ABI passed with simulated lookup states")


if __name__ == "__main__":
    check()
