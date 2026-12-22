"""Block-axis normalization for serial eager full-attention tensors."""


def block_first(cache, size):
    # Standard full attention packs K/V before or after the block axis.
    # Fused FlashAttention layout [blocks, heads, tokens, 2*head_size].
    if cache.ndim == 4 and cache.shape[2] == size and cache.shape[3] % 2 == 0:
        return cache
    if cache.ndim != 5 or cache.shape[2] != size:
        raise ValueError(f"unsupported KV layout {tuple(cache.shape)}")
    if cache.shape[0] == 2 and cache.shape[1] > 2:
        return cache.transpose(0, 1)
    if cache.shape[1] == 2 and cache.shape[0] > 2:
        return cache
    raise ValueError(f"ambiguous KV layout {tuple(cache.shape)}")
