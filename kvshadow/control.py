"""Trusted local control stream. KV payloads and prompts never enter this process."""
import json
import math
import re
import time
import weakref
from collections import Counter, OrderedDict

from .catalog import Index
from .decision import choose
from .hardware import is_gb10, restricted
from .hints import LIMIT, MAX_WAIT_MS, Channel, digest
from .layout import Group, Layout
from .local import Writer
from .metrics import ratio
from .native import private_dir
from .nexus import read
from .publish import publish_reply, withdraw
from .vllm_events import check_prefill, rank_count
from .wire import HEX_TABLE, MAX_LINE, PAGE, LiteralTail, Prefix, Sequence, decode

MAX_TICKETS = 512


def check(value):
    if not value:
        raise ValueError("invalid control input")


def number(n, upper=600000):
    check(type(n) in (float, int) and 0 <= n <= upper and math.isfinite(n))
    return n


def blocks(keys):
    check(isinstance(keys, list) and len(keys) <= 16384)
    if keys:
        check(set(map(len, keys)) == {64})
        raw = "".join(keys).encode("ascii")
        check(raw.translate(HEX_TABLE) == b"0"*len(raw))
    return keys


def validate_tail(run, seen, pos, tail):
    blocks(tail)
    check(len(set(tail)) == len(tail))
    # A fork may include some hashes from the discarded suffix.
    if not seen.isdisjoint(tail):
        check(set(run[:pos]).isdisjoint(tail))


def checked_tail(run, seen, pos, tail):
    validate_tail(run, seen, pos, tail)
    merged = run[:pos]
    merged.extend(tail)
    return merged


def validated_prefix(keys, prior, now):
    """Compare each element at most once before the first changed page."""
    if prior and prior.fresh(now):
        run, seen = prior.hashes, prior.seen
        pos = 0
        limit = min(len(keys), len(run))
        while pos < limit:
            stop = min(pos+PAGE, limit)
            if keys[pos:stop] != run[pos:stop]:
                break
            pos = stop
        if pos == len(run) == len(keys):
            return run
        if pos:
            return checked_tail(run, seen, pos, keys[pos:])
    blocks(keys)
    check(len(set(keys)) == len(keys))
    return keys


def prediction_keys(event, size, count, prior, now, *, segmented=False):
    if "hashes_hex" not in event:
        keys = event["hashes"]
        if type(keys) is LiteralTail:
            # A fully checked literal carries no prior syntax proof.
            check((prior is None or not prior.fresh(now)) and len(keys)*size < count
                  and keys.unique(None, 0))
            return keys if segmented else keys[:]
        if isinstance(keys, Prefix):
            check(keys.sequence is prior and prior.fresh(now)
                  and 0 <= keys.count <= len(prior.hashes)
                  and (keys.count or type(keys.tail) is LiteralTail)
                  and (keys.count + len(keys.tail))*size < count)
            if keys.count == len(prior.hashes) and not keys.tail:
                return prior.hashes
            if type(keys.tail) is LiteralTail:
                check(keys.tail.unique(prior, keys.count))
            else:
                validate_tail(prior.hashes, prior.seen, keys.count, keys.tail)
            return keys if segmented else keys[:]
        check(isinstance(keys, list) and len(keys) * size < count)
        return validated_prefix(keys, prior, now)

    raw = event["hashes_hex"]
    check("hashes" not in event and isinstance(raw, str) and raw.isascii()
          and len(raw) % 64 == 0 and len(raw)//64*size < count)
    pos = 0
    if prior and prior.fresh(now):
        run, seen, packed = prior.hashes, prior.seen, prior.hex
        encoded = raw.encode("ascii")
        view = memoryview(packed)
        limit = min(len(raw), len(packed))
        while pos < limit:
            stop = min(pos+PAGE*64, limit)
            if not encoded.startswith(view[pos:stop], pos):
                break
            pos = stop
        if pos == len(packed) == len(raw):
            return run
    tail = [raw[i:i+64] for i in range(pos, len(raw), 64)]
    if pos:
        return checked_tail(run, seen, pos//64, tail)
    return validated_prefix(tail, None, now)


class ControlIndex(Index):
    """Process-local keys compare the full identity without serializing it."""

    def namespace(self, row):
        # Independent JSON events carry equal but distinct strings. Share the
        # full tuple across batches so a projected lookup rarely has to walk
        # all 12 fields. A cache miss still uses ordinary tuple equality.
        ns = self.identity(row)
        if len(self.namespaces) >= 128 and ns not in self.namespaces:
            self.namespaces.clear()
        return self.namespaces.setdefault(ns, ns)

    def __init__(self):
        super().__init__(None, limit=65536, ttl=90)

    def reload(self):
        super().reload()
        self.namespaces = {}
        self.tails = OrderedDict()
        # One pointer per namespace with outstanding hints, bounded by
        # tails itself. Interleaved groups never displace each other's tip.
        self.latest = {}
        self.repairs = OrderedDict()

    def remember_gap(self, ns, sequence, bounds):
        # Only a freshly built, exact dense vector can supply the suffix.
        # Keep four weak references, never a second copy of the keys.
        self.repairs[ns] = (self.evictions, self.run_ids[ns], weakref.ref(sequence),
                            len(sequence.hashes), *bounds)
        if len(self.repairs) > 4:
            self.repairs.popitem(last=False)

    def apply(self, x, *, validated_lookup=False):
        if not self.repairs or x["op"] == "lookup":
            return super().apply(x, validated_lookup=validated_lookup)
        ns = self.namespace(x)
        # Consume on the very next mutation, even a failed or unrelated
        # write in this namespace. Evictions anywhere break the proof.
        pending = self.repairs.pop(ns, None)
        result = super().apply(x, validated_lookup=validated_lookup)
        if not pending or x["op"] != "store":
            return result
        version, token, ref, end, start, width, low, high = pending
        sequence = ref()
        if (version != self.evictions or self.run_ids.get(ns) is not token or sequence is None
                or len(sequence.hashes) != end or len(x["hashes"]) != width
                or x["hashes"] != sequence.hashes[start:start+width]):
            return result
        run, oldest, newest = self.runs[ns]
        stop = start + width
        # Index.apply must itself have proven the complete missing segment.
        # A matching last key alone cannot bridge a missing rank or parent.
        now = int(time.time())
        if (len(run) == stop and run[start:] == sequence.hashes[start:stop]
                and max(newest, high) <= now < min(oldest, low) + self.ttl):
            run.extend(sequence.hashes[stop:])
            self.runs[ns] = run, min(oldest, low), max(newest, high)
            self.renewals.pop(ns, None)
        return result

    def pop_tail(self, key):
        batch = self.tails.pop(key, None)
        if batch and self.latest.get(key[0]) == key:
            del self.latest[key[0]]
        return batch

    def attest_to(self, sequence, ns, step, limit):
        """Extend a projection only as far as a complete dense peer permits."""
        info = self.runs.get(ns)
        if not info:
            sequence.verified.pop(ns, None)
            return
        run = info[0]
        token, pos = sequence.verified.get(ns, (None, 0))
        if token is not self.run_ids[ns]:
            pos = 0
        stop = min(len(run), limit // step)
        # When a dense gap is repaired, the shorter run may still be
        # exactly as long as our last proof. Resume at that boundary.
        if stop < pos or run[pos:stop] != sequence.hashes[(pos+1)*step-1:stop*step:step]:
            return
        if stop == len(run) and stop < limit // step:
            stop = self.extend_run(ns, sequence.hashes, step, stop=limit)
        if stop > pos:
            sequence.verified[ns] = self.run_ids[ns], stop

    def join_dense(self, ns, count, full, now, syntax_tail=None, gap=None):
        """Prove one unbranched path, appending only its live, complete prefix."""
        if count > 16384:
            return False
        run, low, high = self.runs[ns]
        children = {}
        blocked = set()
        stale = False
        earliest = latest = None
        expired = now - self.ttl
        # The eviction order of the OrderedDict is immaterial. Iterate
        # directly, checking the row while it is already in hand. Avoid
        # a second lookup of every (large namespace, hash) tuple.
        for (scope, key), entry in dict.items(self.rows):
            if scope != ns:
                continue
            parent, mask, _, oldest, newest = entry
            children[parent] = key
            if mask != full:
                blocked.add(key)
            elif newest > now or oldest <= expired:
                stale = True
                blocked.add(key)
            else:
                if oldest < low:
                    low, earliest = oldest, key
                if newest > high:
                    high, latest = newest, key
        # Each child has one authoritative parent. A duplicate parent
        # means a branch. Consume each edge at most once and publish
        # nothing unless the path from the live prefix accounts for all
        # remaining rows. A gap or disconnected cycle cannot qualify.
        if len(children) != count:
            return False
        key = run[-1]
        tail = []
        for _ in range(count - len(run)):
            key = children.pop(key, None)
            if not key:
                return False
            # The row already owns the validated, immutable key. Reusing
            # it does not depend on the lifetime of the interning table.
            tail.append(key)
        if key in children:
            return False
        if blocked:
            # The first bad edge in *path* order is the boundary, even
            # when the last ACK arrived for some much later range. Reject
            # damage inside the existing run. Do not borrow TTL bounds
            # from any rows beyond the cut.
            if not blocked.isdisjoint(run):
                return False
            cut = next((i for i, key in enumerate(tail) if key in blocked), None)
            if cut is None:
                return False
            # Each tighter bound has a witness. Only re-read the retained
            # rows if that witness was discarded. This avoids thousands of
            # namespace lookups for an incomplete batch near the end.
            # Re-projecting a repaired long chain costs a scan even if
            # only its last key was incomplete. Bound by the length of
            # the proven path, not the distance from the missing rank.
            # Syntax alone must never extend the residency proof.
            if syntax_tail is not None and not stale and count >= 4096:
                syntax_tail.extend(tail[cut:])
                # The traversal already verified every complete row, including
                # parents and times past the gap. Save only the bounds for a
                # single short hole followed by a substantial live suffix.
                width = len(blocked)
                if (gap is not None and width <= 128 and len(tail)-cut-width >= 1024
                        and blocked == set(tail[cut:cut+width])):
                    gap.extend((len(run)+cut, width, low, high))
            # The delayed batch can end exactly at the missing rank.
            # The entire tail is syntax in this case. Keep the existing
            # prefix and its timestamps unchanged, including on repair.
            if cut == 0:
                return True
            del tail[cut:]
            if ((earliest is not None and earliest not in tail and earliest not in run)
                    or (latest is not None and latest not in tail and latest not in run)):
                _, low, high = self.runs[ns]
                for key in tail:
                    entry = self.rows[ns, key]
                    if entry[3] < low:
                        low = entry[3]
                    if entry[4] > high:
                        high = entry[4]
        run.extend(tail)
        self.runs[ns] = run, low, high
        self.renewals.pop(ns, None)
        return True

    def join_batches(self, ns, row, now, *, dense=False, syntax_tail=None):
        """Join out-of-order store batches without retaining a second vector.

        Only endpoints are remembered. A hint is never a proof: check
        the current rows for every shard, parent and timestamp.
        Losing an endpoint only costs a normal lookup.
        """
        hashes, parent = row["hashes"], row["parent"]
        last = hashes[-1]
        info = self.runs.get(ns)
        full = (1 << row["ranks"]) - 1
        if not info or info[0][-1] != last:
            if info and len(info[0]) == self.counts.get(ns):
                return  # every row is already accounted for
            if parent and (entry := self.rows.get((ns, last))) and entry[1] == full:
                key = ns, parent
                size, stamp = len(hashes), now
                previous = self.latest.get(ns)
                if previous:
                    end, length, at = self.tails[previous]
                    # A repeated last-shard ACK is already reflected in rows.
                    # Keep the longer hint ending here, without extending
                    # its lifetime. The join still rechecks the whole chain.
                    if (end == last and at <= now < at + self.ttl
                            and (length > size or (length == size and previous == key))):
                        return
                # Tiny reverse-ordered stores would evict the far end of
                # a 128K sequence before the head arrives. Coalesce adjacent
                # hints only, keeping validation and damage from a stale
                # interior row bounded to a single 128-block segment.
                if size < 128 and (suffix := self.tails.get((ns, last))):
                    end, length, at = suffix
                    if size + length <= 128 and at <= now < at + self.ttl:
                        self.pop_tail((ns, last))
                        last, size, stamp = end, size + length, at
                # The first batch can arrive last while the rest arrive
                # in order. Check the most recent endpoint of this group
                # even when other groups reported the same token range.
                if size < 128 and (previous := self.latest.get(ns)):
                    end, length, at = self.tails[previous]
                    if end == parent and size + length <= 128 and at <= now < at + self.ttl:
                        self.pop_tail(previous)
                        key, size, stamp = previous, size + length, min(stamp, at)
                self.tails[key] = last, size, stamp
                self.latest[ns] = key
                self.tails.move_to_end(key)
                if len(self.tails) > 1024:
                    self.pop_tail(next(iter(self.tails)))
            return
        run, low, high = info
        if not high <= now < low + self.ttl:
            return
        # The newest hint can also be the very first adjoining segment.
        # Keep it locally across pop_tail so that consuming it doesn't
        # disable the single bounded recovery below.
        tip = self.latest.get(ns) if dense else None
        hint = self.tails.get(tip) if tip else None
        while len(run) < 16384:
            batch = self.pop_tail((ns, run[-1]))
            if batch:
                key, size, stamp = batch
                limit = size
            else:
                # Separated ranges can overflow the 1024 hints. In random
                # order the latest ACK may be anywhere inside the chain.
                count = self.counts.get(ns, 0)
                limit = min(16384, count) - len(run)
                if not hint or limit <= 1024:
                    break
                self.pop_tail(tip)
                key, _, stamp = hint
                if not stamp <= now < stamp + self.ttl:
                    break
                # A delayed interior range can close the same gap as
                # a delayed root. Consume one hint per recovery attempt.
                gap = []
                if self.join_dense(ns, count, full, now, syntax_tail, gap):
                    return gap
                # A branch may still have a valid shorter path to the tip.
                size = None
            if len(run) + limit > 16384 or not stamp <= now < stamp + self.ttl:
                break
            tail = []
            oldest, newest = low, high
            # The row count also bounds cycles or unrelated branches.
            while key and key != run[-1] and len(tail) < limit:
                current = self.rows.get((ns, key))
                if (not current or current[1] != full
                        or not current[4] <= now < current[3] + self.ttl):
                    return
                tail.append(self.canonical.get(key, key))
                oldest, newest = min(oldest, current[3]), max(newest, current[4])
                key = current[0]
            if key != run[-1] or not tail or (size is not None and len(tail) != size):
                break
            run.extend(reversed(tail))
            low, high = oldest, newest
            self.runs[ns] = run, low, high
            self.renewals.pop(ns, None)
            if size is None:
                break


class Control:
    def __init__(self, config, dispatch=False, nexus_dir=None):
        self.model = config["model"]
        self.generation = config["generation"]
        self.size = config["block_tokens"]
        self.sources = config["sources"]
        check(digest(self.generation) and isinstance(self.model, str) and self.model
              and type(self.size) is int and 8 <= self.size <= 4096
              and isinstance(self.sources, dict) and 1 <= len(self.sources) <= 32)
        self.layouts = {}
        # Protocol 1 has one full-history group. Keep it separate from
        # protocol 2 for hints and receipts, but use the same lookup path.
        self.single = Group(0, self.size)
        for name, src in self.sources.items():
            rank_count(src)
            check(re.fullmatch(r"[\w.-]{1,96}", name)
                  and digest(src.get("generation", self.generation))
                  and src["backend"] in ("observe", "fs", "arena", "gds", "cpu", "native_nvme_only")
                  and isinstance(src["hardware"], str) and src["hardware"]
                  and type(src["ranks"]) is int and src["ranks"] in (1, 4, 8)
                  and isinstance(src["epoch"], str) and 0 < len(src["epoch"]) <= 96
                  and number(src["ms_per_token"]) > 0)
            if is_gb10(src["hardware"]) or src["hardware"] == "unknown_arm64":
                check(src["backend"] == "native_nvme_only")
            if "groups" in src:
                layout = Layout(self.size, src["groups"])
                check(src["layout_id"] == layout.signature and type(src.get("protocol")) is int
                      and src["protocol"] == 2 and type(src.get("block_tokens", self.size)) is int
                      and src.get("block_tokens", self.size) == self.size)
                self.layouts[name] = layout
            if src.get("evidence") == "engine_group":
                check(name in self.layouts and src["backend"] in ("fs", "arena")
                      and src["ranks"] > 1)
            else:
                check(src.get("evidence", "rank") == "rank")
            if src.get("agent_dir"):
                check(src["backend"] in ("fs", "arena")
                      and (name in self.layouts or src.get("layout") == "full-single-group")
                      and isinstance(src["agent_dir"], str)
                      and type(src["block_bytes"]) is int and 0 < src["block_bytes"] <= 32 << 20)
                check(type(src.get("cpu_mib")) is int and src["cpu_mib"] > 0)
            for field in ("read_ms", "install_ms", "overhead_ms", "miss_penalty_ms"):
                number(src[field])
            number(src["probability"], 1)
            for field in ("min_host_mib", "min_disk_mib", "max_queue_ms"):
                number(src.get(field, 0), 10**12)
        self.cost_gate = config.get("min_gain_ms", 5)
        number(self.cost_gate)
        self.index = ControlIndex()
        self.syntax = OrderedDict()
        self.projections = OrderedDict()
        self.dispatch = dispatch and not restricted()
        self.output = private_dir(nexus_dir) if nexus_dir else None
        agents = [s["agent_dir"] for s in self.sources.values() if s.get("agent_dir")]
        check(len(set(agents)) == len(agents) and str(self.output) not in agents)
        self.health = {}
        self.health_marks = {}
        self.channels = {}
        self.tickets = OrderedDict()
        self.recent_tickets = OrderedDict()
        self.history = {name: Counter() for name in self.sources}
        self.watermarks = {}
        self.stats = Counter()
        self.closed = False
        self.published = OrderedDict()
        self.writer = Writer(self.output) if self.output else None

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            for channel in self.channels.values():
                channel.close()
            self.index.reload()
            self.syntax.clear()
            self.projections.clear()
            self.tickets.clear()
            self.recent_tickets.clear()
            self.published.clear()
        finally:
            if self.writer:
                self.writer.close()

    def record(self, name, medium, scope, op, hashes, rank=0, parent="", group=None):
        src = self.sources[name]
        check(digest(scope) and (not parent or digest(parent))
              and medium in ("GPU", "CPU", "STORAGE"))
        check(medium != "CPU" or src["backend"] != "native_nvme_only")
        return dict(
            engine=medium, tenant=scope, model_digest=src.get("generation", self.generation),
            tokenizer=self.generation,
            layout=src["backend"], dtype="bound", adapter="bound", replica=name,
            epoch=src["epoch"], group=str(group.id if group else 0),
            block_size=group.tokens if group else self.size, window=group.window if group else None,
            ranks=1 if src.get("evidence") == "engine_group" else src["ranks"],
            rank=rank, op=op, hashes=hashes, parent=parent)

    def entry(self, name, medium, scope, op, hashes, rank=0, parent="", group=None):
        row = self.record(name, medium, scope, op, hashes, rank, parent, group)
        return self.index.apply(row, validated_lookup=op == "lookup")

    def withdraw_key(self, key):
        if isinstance(key, str) and key in self.published:
            withdraw(self.writer, key, self.published[key][0])
            del self.published[key]

    def invalidate(self, backend=None, scope=None):
        if not self.published:
            return
        for key, (_, names, tenant) in list(self.published.items()):
            if (backend is None or backend in names) and (scope is None or tenant == scope):
                self.withdraw_key(key)

    def reset(self, now):
        # A lost eviction cannot be repaired by the next health sample.
        self.health.clear()
        self.health_marks = dict.fromkeys(self.sources, now)
        self.watermarks = {(n, r): now for n, s in self.sources.items() for r in range(s["ranks"])}
        for key in self.tickets:
            self.remember(key)
        self.tickets.clear()
        self.index.reload()
        self.syntax.clear()
        self.projections.clear()
        self.invalidate()

    def touch_scope(self, entries, scope, now):
        """Keep one admission slot. Prefer retaining expensive, live vectors."""
        entries.move_to_end(scope)
        if len(entries) <= 4:
            return

        def cost(key):
            seq = self.syntax.get(key)
            return len(seq.hashes) if seq and seq.fresh(now) else 0

        # A new long vector can arrive one small batch at a time. Give it
        # a chance to grow. Ties among the previous four use store recency.
        victim = min((key for key in entries if key != scope), key=cost)
        del entries[victim]

    def ingest(self, event, now):
        name, op = event["backend"], event["op"]
        src = self.sources[name]
        rank_count(src, event)
        check(event["epoch"] == src["epoch"] and type(event["stamp_ms"]) is int
              and event.get("storage_generation", self.generation)
              == src.get("generation", self.generation))
        age = now - number(event["stamp_ms"], 10**14)
        if op == "reset":
            self.reset(now)
        elif op == "health":
            check(0 <= age < 2000 and event["stamp_ms"] >= self.health_marks.get(name, 0))
            for field in ("queue_ms", "host_free_mib", "disk_free_mib", "kv_fill"):
                number(event[field], dict(queue_ms=600000, kv_fill=1).get(field, 10**12))
            check(type(event["healthy"]) is bool)
            self.health_marks[name] = event["stamp_ms"]
            self.health[name] = {k: event[k] for k in (
                "stamp_ms", "healthy", "queue_ms", "host_free_mib", "disk_free_mib", "kv_fill")}
            if (not event["healthy"] or event["kv_fill"] >= .90
                    or event["host_free_mib"] < src.get("min_host_mib", 2048)
                    or event["disk_free_mib"] < src.get("min_disk_mib", 8192)):
                self.invalidate(name)
        else:
            if src.get("evidence") == "engine_group":
                check("rank" not in event and event.get("complete_group") is True
                      and type(event.get("workers")) is int and event["workers"] == src["ranks"])
                rank = 0
            else:
                check("complete_group" not in event)
                rank = event["rank"]
            stream = name, rank
            check(0 <= age < 2000 and event["stamp_ms"] >= self.watermarks.get(stream, 0))
            layout = self.layouts.get(name)
            if layout:
                check(event["layout_id"] == layout.signature and type(event["group"]) is int)
                group = layout.ids[event["group"]]
            else:
                check(type(event.get("group", 0)) is int and event.get("group", 0) == 0
                      and "layout_id" not in event)
                group = self.single
            hashes = blocks(event.get("hashes", []))
            check(op == "clear" or hashes)
            unique = set(hashes)
            check(len(unique) == len(hashes))
            scope = event["scope"]
            row = self.record(name, event["medium"], scope, op, hashes,
                              rank, event.get("parent", ""), group)
            old_parents, evictions = self.index.reparents, self.index.evictions
            self.index.apply(row)
            if self.published:
                # A store can also shorten a prediction. Capacity eviction
                # may concern any namespace, not just the one being written.
                if self.index.evictions != evictions:
                    self.invalidate()
                elif op in ("drop", "clear") or self.index.reparents != old_parents:
                    self.invalidate(name, scope)
            syntax_tail, gap = [], None
            if not group.window:
                slots = self.projections.setdefault(scope, {})
                self.touch_scope(self.projections, scope, now)
                ns = self.index.namespace(row)
                slots[name, event["medium"], group.id] = ns, group.tokens // self.size
                if op == "store":
                    gap = self.index.join_batches(ns, row, now//1000, dense=group.tokens == self.size,
                                                  syntax_tail=syntax_tail)
            # Retain only the syntax of a verified dense input, never evidence
            # of residency. Every prediction still checks all native groups.
            if op == "store" and hashes and group.tokens == self.size:
                key = event["scope"]
                values = [self.index.canonical.get(h, h) for h in hashes]
                prior = self.syntax.get(key)
                if not event.get("parent"):
                    # A repaired head may be just one shard of the first
                    # chunk. Renew the longer syntax only on full replay.
                    if not (prior and prior.fresh(now) and len(values) < len(prior.hashes)):
                        self.syntax[key] = Sequence(now)
                        self.syntax[key].extend(values)
                    else:
                        # A short, unrelated root from another tier must not
                        # displace the live dense vector. A mismatch cancels
                        # replay without renewing its lifetime.
                        prior.replay("", values, now)
                    self.touch_scope(self.syntax, key, now)
                elif (prior and prior.hashes[-1] == event["parent"]
                      and len(prior.hashes)+len(hashes) <= 16384 and prior.seen.isdisjoint(unique)):
                    prior.extend(values)
                elif prior:
                    prior.replay(event["parent"], values, now)
                # The arriving batch may close a gap rather than be the
                # tail. Only the live run is eligible for a hit. Extra
                # syntax still needs a byte comparison on every request.
                prior = self.syntax.get(key)
                run = self.index.runs.get(ns) if not group.window else None
                if run and run[2] <= now//1000 < run[1]+self.index.ttl:
                    vector = run[0] + syntax_tail if syntax_tail else run[0]
                    if (len(vector) <= 16384 and (not prior or len(prior.hashes) < len(vector))
                            and len(set(vector)) == len(vector)):
                        self.syntax[key] = Sequence(run[1]*1000)
                        self.syntax[key].extend(vector)
                        if gap:
                            self.index.remember_gap(ns, self.syntax[key], gap)
                        self.touch_scope(self.syntax, key, now)
            sequence = self.syntax.get(scope)
            if sequence:
                if group.tokens == self.size and op == "store":
                    slots = self.projections.get(scope, {})
                    # A verified syntax tail can cross a rank gap. Start
                    # with the dense group of this replica and medium.
                    # Never clip the proof of another independently usable tier.
                    limit = len(sequence.hashes)
                    if not group.window:
                        sequence.attest(self.index, ns, 1)
                        proof = sequence.verified.get(ns)
                        if proof and proof[0] is self.index.run_ids.get(ns):
                            limit = min(limit, proof[1])
                    for (backend, medium, _), (other, step) in slots.items():
                        if not group.window and other == ns:
                            continue
                        if step > 1 and name == backend and event["medium"] == medium:
                            self.index.attest_to(sequence, other, step, limit)
                        else:
                            sequence.attest(self.index, other, step)
                elif not group.window:
                    sequence.attest(self.index, ns, group.tokens//self.size)
            self.watermarks[stream] = event["stamp_ms"]
        return dict(ok=True, op=op)

    def receipts(self):
        for name, channel in self.channels.items():
            for key, at, pending in channel.receipts():
                ticket = self.tickets.get(key)
                if (ticket and name == ticket["backend"] and ticket["submitted"]
                        and ticket["start"] <= at < ticket["deadline"] and "ready" not in ticket):
                    ticket.update(ready=at, pending=pending)
                    self.stats["ready"] += 1
                    self.stats["pending_to_ready"] += int(pending)

    def match(self, name, medium, scope, keys, verified=0):
        layout = self.layouts.get(name)
        if not self.index.counts:
            return 0
        end = len(keys)*self.size
        if layout:
            end -= end % layout.alignment
        segments = {}
        slots = self.projections.get(scope, {})
        sequence = self.syntax.get(scope)
        now = int(time.time())

        def lookup(group, boundary):
            step = group.tokens // self.size
            if not group.window and (verified or isinstance(keys, Prefix)) and sequence:
                slot = slots.get((name, medium, group.id))
                if slot:
                    ns = slot[0]
                    run = self.index.runs.get(ns)
                    proof = sequence.verified.get(ns)
                    if (proof and run and proof[0] is self.index.run_ids[ns]
                            and run[2] <= now < run[1]+self.index.ttl):
                        n = min(verified//step, proof[1])
                        if n*group.tokens >= boundary:
                            return boundary
                        row = self.index.rows.get((ns, keys[(n+1)*step-1]))
                        src = self.sources[name]
                        ranks = 1 if src.get("evidence") == "engine_group" else src["ranks"]
                        if (not row or row[1] != (1 << ranks) - 1
                                or row[0] != (keys[n*step-1] if n else "")
                                or not row[4] <= now < row[3] + self.index.ttl):
                            return n*group.tokens
                    elif ns not in self.index.counts:
                        return 0
            # A missing medium on a replica is common. Check the live
            # namespace before allocating an O(context) stride projection.
            record = self.record(name, medium, scope, "lookup", [], group=group)
            ns = self.index.namespace(record)
            if ns not in self.index.counts:
                return 0
            if group.window:
                return self.index.window_hit(
                    ns, keys, step, boundary // group.tokens, group.window,
                    (1 << record["ranks"]) - 1, now) * group.tokens
            # A full-attention chain must start at a live, complete root.
            # A stale namespace can retain thousands of expired rows.
            # A fresh lookup of the root also sees subsequent rank repairs.
            root = self.index.rows.get((ns, keys[step-1]))
            if (not root or root[0] or root[1] != (1 << record["ranks"]) - 1
                    or not root[4] <= now < root[3] + self.index.ttl):
                return 0
            index = (step, boundary)
            if index not in segments:
                segments[index] = keys[step-1:boundary//self.size:step]
            record["hashes"] = segments[index]
            return self.index.apply(record, validated_lookup=True)

        if not layout:
            return lookup(self.single, end) if end else 0
        # Solve for the same endpoint in all groups. Moving the endpoint
        # back requires checking each sliding window again.
        for group in layout.history:
            if end:
                end = lookup(group, end)
                end -= end % layout.alignment
        for _ in range(32):
            if not end:
                return 0
            before = end
            for group in layout.groups:
                if group.window:
                    end = lookup(group, end)
                    end -= end % layout.alignment
            if before == end:
                return end
            segments.clear()
        return 0

    def candidate(self, name, src, event, keys, now, verified=0):
        health = self.health.get(name)
        if not health or not (health["healthy"] and 0 <= now - health["stamp_ms"] < 2000):
            return None
        if health["kv_fill"] >= .90:
            return None
        total, wait = event["input_tokens"], event.get("tool_remaining_ms", 0)
        rate, queue = src["ms_per_token"], health["queue_ms"]
        cold = queue + rate * total
        best = dict(backend=name, input_tokens=total, rank_count=src["ranks"],
                    matched_tokens=0, estimated_ttft_ms=cold, action="native", medium=None,
                    predicted_gain_ms=0, stamp_ms=health["stamp_ms"], warm_tokens=0,
                    warm_offset=0, gpu_tokens=0)
        low_ram = health["host_free_mib"] < src.get("min_host_mib", 2048)
        low_disk = health["disk_free_mib"] < src.get("min_disk_mib", 8192)
        history = self.history[name]
        probability = src["probability"]
        if history["rated"] >= 8:
            probability = min(probability, (history["hit"] + 1) / (history["rated"] + 2))
        resident = 0
        for medium in ("GPU", "CPU", "STORAGE"):
            if medium == "CPU" and (src["backend"] in ("native_nvme_only", "gds") or low_ram):
                continue
            if medium == "STORAGE" and (low_disk or low_ram or src["backend"] in ("observe", "cpu")):
                continue
            hit = self.match(name, medium, event["scope"], keys, verified)
            if not hit:
                continue
            if medium == "GPU":
                best["gpu_tokens"] = hit
            if medium != "STORAGE":
                resident = max(resident, hit)
            elif resident >= hit:
                continue
            if best["action"] == "native":
                best["action"] = "recompute"
            read_ms = src["read_ms"] if medium == "STORAGE" else 0
            install_ms = 0 if medium == "GPU" else src["install_ms"]
            demand = max(queue, read_ms) + install_ms + (total - hit) * rate
            if demand < best["estimated_ttft_ms"]:
                best.update(action="demand", medium=medium, estimated_ttft_ms=demand,
                            matched_tokens=hit, predicted_gain_ms=cold - demand)
            if (medium != "STORAGE" or not src.get("agent_dir") or not wait
                    or restricted() or health["queue_ms"] > src.get("max_queue_ms", 50)):
                continue
            # Warm only the next contiguous cold slice. Even a long tool wait
            # cannot hide the unsubmitted part of the read.
            ceiling = min(32 << 20, (src["cpu_mib"] << 20) // 16)
            limit = min(LIMIT, ceiling // src["block_bytes"])
            layout = self.layouts.get(name)
            if layout:
                warm, chunks = layout.slice(keys, resident, hit, limit)
                hint = dict(layout=layout.signature, chunks=chunks)
            else:
                warm = min(hit - resident, self.size * limit)
                hint = keys[resident//self.size:(resident+warm)//self.size]
            if not warm:
                continue
            offset = resident
            if layout and all(g.window for g in layout.groups):
                offset = hit - warm
            overlap = min(wait, read_ms * warm / (hit - offset))
            plan = choose(total, hit, queue, rate, wait_ms=overlap, read_ms=read_ms,
                          install_ms=install_ms, probability=probability,
                          min_gain_ms=self.cost_gate,
                          overhead_ms=src["overhead_ms"], miss_penalty_ms=src["miss_penalty_ms"])
            # Compare against the best usable on-demand path, not just cold prefill.
            expected = plan["selected_cost_ms"]
            if plan["action"] == "prefetch" and best["estimated_ttft_ms"] - expected > self.cost_gate:
                best = dict(best, action="prefetch", medium=medium, estimated_ttft_ms=expected,
                            predicted_gain_ms=cold - expected, matched_tokens=hit,
                            warm_tokens=warm, warm_offset=offset, _hint=hint, _demand=best)
        check(0 < best["estimated_ttft_ms"] <= 600000)
        return best

    def select(self, choices, base):
        first = choices[base]
        score = first["estimated_ttft_ms"]
        threshold = min(score - max(self.cost_gate, 5), score * .95)
        eligible = (c for c in choices.values() if c["matched_tokens"]
                    and c["estimated_ttft_ms"] <= threshold)
        return min(eligible, key=lambda c: c["estimated_ttft_ms"], default=first)

    def remember(self, ticket):
        # Late settlement needs a replay window measured from settlement,
        # even if many newer requests have already been observed.
        self.recent_tickets[ticket] = None
        self.recent_tickets.move_to_end(ticket)
        if len(self.recent_tickets) > MAX_TICKETS:
            self.recent_tickets.popitem(last=False)

    def decide(self, event, now):
        started = time.monotonic()
        key, count = event["key"], event["input_tokens"]
        ticket = event.get("ticket", key)
        check(digest(key) and digest(event["scope"]) and digest(ticket) and ticket not in self.tickets
              and ticket not in self.recent_tickets
              and type(count) is int and 0 < count <= 131073 and type(event["stamp_ms"]) is int
              and 0 <= now - number(event["stamp_ms"], 10**14) < 2000)
        prior = self.syntax.get(event["scope"])
        keys = prediction_keys(event, self.size, count, prior, now, segmented=True)
        vector = event.get("hashes")
        verified = vector.count if isinstance(vector, Prefix) else 0
        wait = number(event.get("tool_remaining_ms", 0), MAX_WAIT_MS)
        base = event["base"]
        check(base in self.sources)
        if wait:
            wait = max(0, wait - (now - event["stamp_ms"]))
            if not wait:
                raise ValueError("expired tool prediction")
            event = dict(event, tool_remaining_ms=wait)
        victim = None
        if len(self.tickets) >= MAX_TICKETS:
            # Never strand an in-flight transfer. Advisory-only traffic
            # may continue even when a collector provides no feedback.
            victim = next((k for k, v in self.tickets.items() if not v["submitted"]), None)
            if victim is None:
                if not wait:
                    self.withdraw_key(key)
                self.stats["ticket_limit"] += 1
                return dict(action="fallback", reason="ticket_limit", submitted=False)
        choices = {name: row for name, src in self.sources.items()
                   if (row := self.candidate(name, src, event, keys, now, verified))}
        publishable = (self.writer and not wait and base in choices and len(choices) > 1
                       and all(c["rank_count"] in (1, 8) for c in choices.values()))
        if not wait and not publishable:
            self.withdraw_key(key)
        if base not in choices:
            return dict(action="fallback", reason="base_unavailable", submitted=False)
        best = self.select(choices, base)
        if best["action"] == "prefetch":
            # Reapply the same routing rules with all hints disabled. A
            # cheap device hit elsewhere may erase the local I/O benefit.
            demand = self.select({k: c.get("_demand", c) for k, c in choices.items()}, base)
            gain = demand["estimated_ttft_ms"] - best["estimated_ttft_ms"]
            if gain <= self.cost_gate:
                best = demand
            else:
                best.pop("_demand")
                best["prefetch_gain_ms"] = gain
        name, src = best["backend"], self.sources[best["backend"]]
        hint = best.pop("_hint", None)
        stamp = min(event["stamp_ms"], *(c["stamp_ms"] for c in choices.values()))
        check(0 <= time.time() * 1000 - stamp < 2000)
        published = False
        if publishable:
            fields = ("backend", "input_tokens", "matched_tokens", "estimated_ttft_ms", "rank_count")
            reply = dict(key=key, stamp_ms=stamp, model=self.model,
                         choices=[{k: c[k] for k in fields} for c in choices.values()])
            receipt = publish_reply(self.writer, reply)
            self.published[key] = receipt, tuple(choices), event["scope"]
            self.published.move_to_end(key)
            if len(self.published) > 512:
                self.published.popitem(last=False)
            published = True
        start = time.monotonic()
        submitted = False
        deadline = started + wait / 1000
        if best["action"] == "prefetch" and self.dispatch and start < deadline:
            try:
                if name not in self.channels:
                    self.channels[name] = Channel(src["agent_dir"])
                submitted = self.channels[name].submit(
                    src.get("generation", self.generation), ticket,
                    hint, deadline)
            except (OSError, ValueError):
                self.stats["unavailable"] += 1
        self.stats["submitted"] += int(submitted)
        self.stats["predictions"] += 1
        hit = best["matched_tokens"]
        if victim is not None:
            del self.tickets[victim]
            self.remember(victim)
            self.stats["advice_evicted"] += 1
        self.tickets[ticket] = dict(key=key, backend=name, scope=event["scope"], count=count, start=start,
                                    deadline=deadline, submitted=submitted, hit=hit, tool=bool(wait),
                                    warm=best["warm_tokens"], offset=best["warm_offset"],
                                    anchor=keys[hit // self.size - 1] if hit else None)
        self.remember(ticket)
        params = {}
        if (not wait and best["action"] != "native" and src.get("load_cap_supported") is True
                and src["backend"] in ("cpu", "fs", "arena", "gds") and not restricted()):
            params["max_load_tokens"] = (best["matched_tokens"] - best["gpu_tokens"]
                                         if best["medium"] in ("CPU", "STORAGE") else 0)
        return dict(**best, submitted=submitted, published=published,
                    kv_transfer_params=params, mode="advice", observed_saving_pct=None)

    def feedback(self, event):
        key = event["ticket"] if "ticket" in event else event["key"]
        check(digest(key))
        ticket = self.tickets.get(key)
        count = event["input_tokens"]
        check(ticket and ticket["scope"] == event["scope"] and ticket["backend"] == event["backend"]
              and type(count) is int and 0 < count <= 131073)
        check("key" not in event or event["key"] == ticket["key"])
        # Old senders bind the replica through the control stream. Never
        # ignore a contradictory engine identity on an explicit receipt.
        src = self.sources[ticket["backend"]]
        rank_count(src, event)
        if ticket["submitted"]:
            channel = self.channels.get(ticket["backend"])
            check(channel is not None and channel.bound())
        for field, expected in (("storage_generation", src.get("generation", self.generation)),
                                ("epoch", src["epoch"]), ("layout_id", src.get("layout_id"))):
            if field in event:
                check(expected is not None and event[field] == expected)
        # Optional echoes must agree with locally observed facts. They must
        # never supply missing readiness or authorization for a warm slice.
        for field, expected in (("submitted", ticket["submitted"]),
                                ("ready", "ready" in ticket),
                                ("pending_to_ready", ticket.get("pending")),
                                ("warm_offset", ticket["offset"]), ("warm_tokens", ticket["warm"]),
                                ("matched_tokens", ticket["hit"])):
            if field in event:
                check(type(event[field]) is type(expected) and event[field] == expected)
        for field, expected in (("ready_mono", ticket.get("ready")),
                                ("deadline_mono", ticket["deadline"] if ticket["submitted"] else None),
                                ("submit_mono", ticket["start"] if ticket["submitted"] else None)):
            if field in event:
                check(event[field] is None if expected is None else
                      type(event[field]) in (int, float) and event[field] == expected)
        if "request_mono" in event:
            at = event["request_mono"]
            check(type(at) in (int, float) and ticket["start"] <= at <= time.monotonic())
        cached = event["cached_tokens"]
        check(cached is None or type(cached) is int and 0 <= cached <= count)
        check(cached is None or (event.get("source") == "engine"
                                 and event.get("cache_source", "engine") == "engine"))
        claimed = event.get("consumed_ticket") is not None
        if "output_tokens" in event:
            check(type(event["output_tokens"]) is int and event["output_tokens"] >= 0)
        check_prefill(count, cached, event, consumed=ticket["warm"] if claimed else None,
                      offset=ticket["offset"] if claimed else None, output=event.get("output_tokens"))
        if event.get("consumed_ticket") is None and event.get("consumed_tokens") is not None:
            check(type(event["consumed_tokens"]) is int and event["consumed_tokens"] == 0)
        if ticket["tool"] and ticket["hit"]:
            # Tool results can extend the prompt. Match the actual engine
            # prefix at the predicted boundary, not a session handle.
            anchor = event.get("prefix_anchor")
            if count > ticket["hit"]:
                check(digest(anchor))
            else:
                # The final token is not reusable. A shorter prompt alone
                # proves this boundary cannot be used for the prediction.
                check(anchor is None or (digest(anchor) and anchor != ticket["anchor"]))
            if count <= ticket["hit"] or anchor != ticket["anchor"]:
                check(event.get("source") == "engine" and event.get("consumed_ticket") is None
                      and event.get("prefix_changed") is True and event.get("consumed") is None)
                del self.tickets[key]
                self.remember(key)
                self.stats["feedback"] += 1
                self.stats["changed_prefix"] += 1
                self.history[ticket["backend"]]["rated"] += 1
                return dict(ok=True, consumed=None, ready="ready" in ticket, prefix_changed=True)
        else:
            check(ticket["count"] == count)
        check(event.get("prefix_changed", False) is False)
        consumed = None
        if event.get("consumed_ticket") is not None:
            # Requires separate trusted proof from engine-side consumption tracing.
            check(ticket["submitted"] and event["consumed_ticket"] == key
                  and ticket.get("pending") is True and cached is not None
                  and type(event.get("consumed_tokens")) is int
                  and ticket["warm"] == event["consumed_tokens"]
                  and ticket["offset"] + ticket["warm"] <= cached
                  and (ticket["backend"] not in self.layouts or ticket["hit"] <= cached)
                  and type(event.get("request_mono")) in (int, float)
                  and ticket["ready"] < event["request_mono"]
                  <= time.monotonic())
            consumed = True
        elif (ticket["submitted"] and cached is not None and "request_mono" in event
              and type(event.get("consumed_tokens")) is int and event["consumed_tokens"] == 0):
            consumed = False
        check(event.get("consumed", consumed) is consumed)
        del self.tickets[key]
        self.remember(key)
        self.stats["feedback"] += 1
        self.stats["resolved"] += int(consumed is not None)
        self.stats["consumed"] += int(consumed is True)
        if cached is not None and ticket["hit"] and ticket["tool"]:
            history = self.history[ticket["backend"]]
            history["rated"] += 1
            history["hit"] += int(cached >= ticket["hit"])
        return dict(ok=True, consumed=consumed, ready="ready" in ticket,
                    pending_to_ready=ticket.get("pending"), ready_mono=ticket.get("ready"),
                    submit_mono=ticket["start"] if ticket["submitted"] else None,
                    deadline_mono=ticket["deadline"] if ticket["submitted"] else None)

    def handle(self, event):
        check(not self.closed)
        self.receipts()
        while self.tickets and time.monotonic() - next(iter(self.tickets.values()))["start"] > 600:
            self.remember(self.tickets.popitem(last=False)[0])
            self.stats["expired"] += 1
        op = event.get("op") if isinstance(event, dict) else None
        if op not in ("stats", "health", "store", "drop", "clear", "reset", "predict", "feedback"):
            # An unsupported event might be an eviction in a newer protocol.
            self.stats["invalidation_gaps"] += 1
            self.reset(int(time.time() * 1000))
            raise ValueError("unknown control operation")
        if op == "stats":
            return dict(**self.stats, backend_feedback=self.history,
                        consumption_pct=ratio(self.stats["consumed"], self.stats["resolved"]),
                        coverage_pct=ratio(self.stats["resolved"], self.stats["submitted"]),
                        metadata_rows=len(self.index.rows), pending=len(self.tickets))
        now = int(time.time() * 1000)
        if op in ("health", "store", "drop", "clear", "reset"):
            try:
                check(event["model"] == self.model and event["generation"] == self.generation)
                return self.ingest(event, now)
            except (TypeError, KeyError, ValueError):
                if op in ("drop", "clear", "reset"):
                    self.stats["invalidation_gaps"] += 1
                    self.reset(now)
                elif isinstance(event.get("backend"), str):
                    self.health.pop(event["backend"], None)
                    self.invalidate(event["backend"])
                raise
        if op == "predict":
            try:
                check(event["model"] == self.model and event["generation"] == self.generation)
                return self.decide(event, now)
            except (KeyError, TypeError, ValueError, OSError, OverflowError, AttributeError):
                # A rejected final retry must not leave a still-fresh route
                # for the same key. Tool forecasts never own a final route.
                wait = event.get("tool_remaining_ms", 0)
                if not (type(wait) in (int, float) and 0 < wait <= MAX_WAIT_MS):
                    self.withdraw_key(event.get("key"))
                raise
        check(event["model"] == self.model and event["generation"] == self.generation)
        check(op == "feedback")
        return self.feedback(event)


def stream(args, source, *, scanner=None):
    ctl = Control(read(args.config), args.dispatch, args.nexus_dir)
    try:
        while raw := source.readline(MAX_LINE):
            event = None
            try:
                check(raw.endswith(b"\n"))
                event = decode(raw, ctl.syntax, scanner=scanner)
                check(event is not None)
                result = ctl.handle(event)
                print(json.dumps(result, allow_nan=False), flush=True)
            except (ValueError, TypeError, KeyError, OSError, AttributeError, RecursionError, OverflowError):
                # An unreadable frame might have contained a removal. A
                # rejected but recognizable prediction/feedback is different.
                if event is None:
                    ctl.stats["invalidation_gaps"] += 1
                    ctl.reset(int(time.time()*1000))
                print('{"action":"fallback","reason":"invalid_or_unavailable"}', flush=True)
                if not raw.endswith(b"\n"):
                    break
    finally:
        ctl.close()
