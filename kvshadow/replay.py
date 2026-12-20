from .vllm_events import events, send


def replay(n):
    scope = dict(
        engine="vllm-208c583",
        tenant="fixture",
        model_digest="synthetic",
        tokenizer="fixture",
        layout="tp" + str(n),
        dtype="bf16",
        adapter="none",
        replica="offline",
        epoch="fixture1",
    )
    groups = {0: 16}

    def e(kind, r):
        o = type(
            kind,
            (),
            dict(group_idx=0, block_size=16, parent_block_hash=None, block_hashes=[b"aa", b"bb"]),
        )()
        return next(events(o, dict(scope, ranks=n, rank=r), groups))

    q = dict(e("BlockStored", 0), op="lookup")
    for r in range(n):
        send(e("AllBlocksCleared", r))
    for r in range(n - 1):
        send(e("BlockStored", r))
    assert send(q) == 0
    send(e("BlockStored", n - 1))
    assert send(q) == 32 and send(dict(q, tenant="other")) == 0
    send(e("BlockRemoved", 0))
    assert send(q) == 0
    for r in range(n):
        send(e("AllBlocksCleared", r))
    print(n, "complete=32 missing=0 isolated=0 evicted=0")


for n in (4, 8, 16, 32):
    replay(n)
