"""Actual offloaded groups only. No dependency on model names or TP heuristics."""
import hashlib
import json
import math
from dataclasses import dataclass


def positive(n, max_value=131072):
    return type(n) is int and 0 < n <= max_value


@dataclass(frozen=True)
class Group:
    id: int
    tokens: int
    window: int | None = None


class Layout:
    def __init__(self, unit, groups):
        if (not positive(unit, 4096) or unit < 8 or not isinstance(groups, list)
                or not 1 <= len(groups) <= 64):
            raise ValueError("invalid hash unit or group count")
        self.unit = unit
        self.groups = tuple(sorted((Group(**g) for g in groups), key=lambda g: g.id))
        self.ids = {g.id: g for g in self.groups}
        if len(self.ids) != len(self.groups) or any(
                type(g.id) is not int or not 0 <= g.id <= 65535
                or not positive(g.tokens) or g.tokens % unit
                or g.window is not None and not positive(g.window, 16384)
                for g in self.groups):
            raise ValueError("invalid offload groups")
        self.alignment = math.lcm(*(g.tokens for g in self.groups))
        if self.alignment > 131072:
            raise ValueError("no common chunk boundary")
        # Check the dense proof before projecting any strided groups.
        # Keep protocol serialization and hint order in group-id order.
        self.history = tuple(sorted((g for g in self.groups if not g.window),
                                    key=lambda g: g.tokens))
        self.signature = hashlib.sha256(json.dumps(
            [unit, self.export()], sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @classmethod
    def from_spec(cls, spec):
        if not positive(spec.blocks_per_chunk):
            raise ValueError("invalid chunk size")
        return cls(spec.tokens_per_hash, [
            dict(id=g.group_id, tokens=g.tokens_per_block * spec.blocks_per_chunk,
                 window=g.sliding_window_size_in_chunks) for g in spec.config.groups])

    def export(self):
        return [vars(g).copy() for g in self.groups]

    def slice(self, hashes, start, target, limit):
        """Reserve the active window tails, then whole aligned full-history steps."""
        if (not 0 <= start < target <= len(hashes)*self.unit
                or start % self.alignment or target % self.alignment):
            raise ValueError("unaligned hint boundary")
        windows = [g for g in self.groups if g.window]
        history = [g for g in self.groups if not g.window]
        result = []
        earliest = target
        for g in windows:
            lo = max(start, target - g.window * g.tokens)
            earliest = min(earliest, lo)
            if (target-lo)//g.tokens > limit - len(result):
                return 0, []
            result.extend([g.id, hashes[end//self.unit-1]]
                          for end in range(lo+g.tokens, target+1, g.tokens))
        if not history:
            return target - earliest, result
        per_step = sum(self.alignment//g.tokens for g in history)
        steps = min((limit-len(result))//per_step, (target-start)//self.alignment)
        if not steps:
            return 0, []
        warm = steps*self.alignment
        for g in history:
            result.extend([g.id, hashes[end//self.unit-1]]
                          for end in range(start+g.tokens, start+warm+1, g.tokens))
        return warm, result


def runtime_layout(spec, size, generation, capacity):
    layout = Layout.from_spec(spec)
    return dict(generation=generation, block_tokens=layout.unit, groups=layout.export(),
                layout_id=layout.signature, block_bytes=size, cpu_mib=capacity >> 20)


def api(parent, tier, context, result):
    """Accept known protocols by shape. A split-phase lookup is not a promotion."""
    from inspect import signature

    def accepts(fn, *args, **kwargs):
        try:
            signature(fn).bind(*args, **kwargs)
            return True
        except (ValueError, TypeError):
            return False

    if (not accepts(context, req_id="probe")
            or not accepts(getattr(tier, "serve_external_requests", None), None, None)
            or not accepts(getattr(parent, "on_new_request", None), None, None)
            or not accepts(getattr(parent, "on_request_finished", None), None, None)
            or not accepts(getattr(parent, "lookup", None), None, None, None)):
        raise ValueError("unknown tier request interface")
    if hasattr(parent, "claim_hits"):
        if (accepts(parent.claim_hits, None, [], None, promote=True)
                and accepts(getattr(parent, "is_landing", None), None, None, None)
                and accepts(result, job_id=1, success=True)):
            return "claim"
    elif hasattr(parent, "create_store_job") and not hasattr(parent, "is_landing"):
        return "lookup"
    raise ValueError("unsupported promotion API")
