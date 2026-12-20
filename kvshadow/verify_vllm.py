import sys
import time

import msgspec
import torch
from vllm.distributed.kv_events import (
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVEventAggregator,
    KVEventBatch,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1

from .catalog import Index
from .vllm_events import events

print("module", sys.modules[BlockStored.__module__].__file__)
assert not torch.cuda.is_initialized()
for method in [
    "get_num_new_matched_tokens",
    "update_state_after_alloc",
    "start_load_kv",
    "save_kv_layer",
    "wait_for_save",
]:
    assert callable(getattr(KVConnectorBase_V1, method))
db = Index(":memory:")
for h in [[123, 456], [b"abc", b"def"]]:
    a = BlockStored(
        block_hashes=h,
        parent_block_hash=None,
        token_ids=list(range(32)),
        block_size=16,
        lora_id=None,
        medium="GPU",
        lora_name=None,
        group_idx=0,
    )
    b = BlockRemoved(block_hashes=h, medium="GPU", group_idx=0)
    z = AllBlocksCleared()
    wire = msgspec.msgpack.encode(
        KVEventBatch(ts=time.time(), events=[a, b, z], data_parallel_rank=0)
    )
    a, b, z = msgspec.msgpack.decode(wire, type=KVEventBatch).events

    def make(e, i):
        return next(
            events(
                e,
                dict(
                    engine="vllm",
                    tenant="isolated",
                    model_digest="test",
                    tokenizer="test",
                    layout="tp8",
                    dtype="bf16",
                    adapter="none",
                    replica="test",
                    epoch="1",
                    ranks=8,
                    rank=i,
                ),
                {0: 16},
            )
        )

    agg = KVEventAggregator(8)
    for i in range(7):
        agg.add_events([a])
    assert not agg.get_common_events()
    agg.add_events([a])
    assert agg.get_common_events() == [a]
    q = dict(make(a, 0), op="lookup")
    for i in range(8):
        assert db.apply(q) == 0
        db.apply(make(a, i))
    assert db.apply(q) == 32 and db.apply(dict(q, tenant="b")) == 0
    db.apply(make(b, 4))
    assert db.apply(q) == 0
    db.apply(make(a, 4))
    assert db.apply(q) == 32
    for i in range(8):
        db.apply(make(z, i))
    assert db.apply(q) == 0
    print(type(h[0]), "PASS aggregate+raw", len(wire), "cuda", torch.cuda.is_initialized())
