"""Trusted local control stream. KV payloads and prompts never enter this process."""
import binascii
import json
import math
import re
import time
from collections import Counter, OrderedDict

from .catalog import Index
from .decision import choose
from .hardware import is_gb10, restricted
from .hints import LIMIT, Channel, digest
from .metrics import ratio
from .native import private_dir
from .nexus import read
from .publish import write_reply


def check(value):
    if not value:
        raise ValueError("invalid control input")


def number(n, upper=600000):
    check(type(n) in (float, int) and 0 <= n <= upper and math.isfinite(n))
    return n


def blocks(keys):
    check(isinstance(keys, list) and len(keys) <= 8192)
    if keys:
        check(set(map(len, keys)) == {64})
        raw = "".join(keys)
        check(binascii.unhexlify(raw).hex() == raw)
    return keys


class Control:
    def __init__(self, config, dispatch=False, nexus_dir=None):
        self.model = config["model"]
        self.generation = config["generation"]
        self.size = config["block_tokens"]
        self.sources = config["sources"]
        check(digest(self.generation) and isinstance(self.model, str) and self.model
              and type(self.size) is int and 16 <= self.size <= 4096
              and isinstance(self.sources, dict) and 1 <= len(self.sources) <= 32)
        for name, src in self.sources.items():
            check(re.fullmatch(r"[\w.-]{1,96}", name)
                  and digest(src.get("generation", self.generation))
                  and src["backend"] in ("observe", "fs", "gds", "cpu", "native_nvme_only")
                  and isinstance(src["hardware"], str) and src["hardware"]
                  and type(src["ranks"]) is int and src["ranks"] in (1, 4, 8)
                  and isinstance(src["epoch"], str) and 0 < len(src["epoch"]) <= 96
                  and number(src["ms_per_token"]) > 0)
            if is_gb10(src["hardware"]) or src["hardware"] == "unknown_arm64":
                check(src["backend"] == "native_nvme_only")
            if src.get("agent_dir"):
                check(src["backend"] == "fs" and src.get("layout") == "full-single-group"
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
        self.index = Index(":memory:", limit=32768, ttl=90)
        self.dispatch = dispatch and not restricted()
        self.output = private_dir(nexus_dir) if nexus_dir else None
        agents = [s["agent_dir"] for s in self.sources.values() if s.get("agent_dir")]
        check(len(set(agents)) == len(agents) and str(self.output) not in agents)
        self.health = {}
        self.channels = {}
        self.tickets = OrderedDict()
        self.history = {name: Counter() for name in self.sources}
        self.watermarks = {}
        self.stats = Counter()

    def close(self):
        for channel in self.channels.values():
            channel.close()
        self.index.db.close()

    def entry(self, name, medium, scope, op, hashes, rank=0, parent=""):
        src = self.sources[name]
        check(digest(scope) and (not parent or digest(parent))
              and medium in ("GPU", "CPU", "STORAGE"))
        check(medium != "CPU" or src["backend"] != "native_nvme_only")
        return self.index.apply(dict(
            engine=medium, tenant=scope, model_digest=src.get("generation", self.generation),
            tokenizer=self.generation,
            layout=src["backend"], dtype="bound", adapter="bound", replica=name,
            epoch=src["epoch"], group="0", block_size=self.size, ranks=src["ranks"],
            rank=rank, op=op, hashes=hashes, parent=parent), validated_lookup=op == "lookup")

    def ingest(self, event, now):
        name, op = event["backend"], event["op"]
        src = self.sources[name]
        check(event["epoch"] == src["epoch"] and type(event["stamp_ms"]) is int
              and event.get("storage_generation", self.generation)
              == src.get("generation", self.generation))
        age = now - number(event["stamp_ms"], 10**14)
        if op == "reset":
            # On a gap we cannot prove what survived, including other tenants.
            self.health.clear()
            self.watermarks = {(n, r): now for n, s in self.sources.items() for r in range(s["ranks"])}
            self.tickets.clear()
            with self.index.db:
                self.index.db.execute("delete from logical")
            self.index.reload()
        elif op == "health":
            check(0 <= age < 2000 and event["stamp_ms"] >= self.health.get(name, {}).get("stamp_ms", 0))
            for field in ("queue_ms", "host_free_mib", "disk_free_mib", "kv_fill"):
                number(event[field], dict(queue_ms=600000, kv_fill=1).get(field, 10**12))
            check(type(event["healthy"]) is bool)
            self.health[name] = {k: event[k] for k in (
                "stamp_ms", "healthy", "queue_ms", "host_free_mib", "disk_free_mib", "kv_fill")}
        else:
            stream = name, event["rank"]
            check(0 <= age < 2000 and event["stamp_ms"] >= self.watermarks.get(stream, 0))
            self.entry(name, event["medium"], event["scope"], op, blocks(event.get("hashes", [])),
                       event["rank"], event.get("parent", ""))
            self.watermarks[stream] = event["stamp_ms"]
        return dict(ok=True, op=op)

    def receipts(self):
        for name, channel in self.channels.items():
            for key, at, pending in channel.receipts():
                ticket = self.tickets.get(key)
                if (ticket and name == ticket["backend"] and ticket["submitted"]
                        and ticket["start"] <= at <= ticket["deadline"] and "ready" not in ticket):
                    ticket.update(ready=at, pending=pending)
                    self.stats["ready"] += 1
                    self.stats["pending_to_ready"] += int(pending)

    def candidate(self, name, src, event, keys, now):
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
            hit = self.entry(name, medium, event["scope"], "lookup", keys)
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
            warm = min(hit - resident, self.size * min(LIMIT, ceiling // src["block_bytes"]))
            if not warm:
                continue
            overlap = min(wait, read_ms * warm / (hit - resident))
            plan = choose(total, hit, queue, rate, wait_ms=overlap, read_ms=read_ms,
                          install_ms=install_ms, probability=probability,
                          overhead_ms=src["overhead_ms"], miss_penalty_ms=src["miss_penalty_ms"])
            # Compare against the best usable on-demand path, not just cold prefill.
            expected = plan["selected_cost_ms"]
            if plan["action"] == "prefetch" and best["estimated_ttft_ms"] - expected > self.cost_gate:
                best.update(action="prefetch", medium=medium, estimated_ttft_ms=expected,
                            predicted_gain_ms=cold - expected, matched_tokens=hit,
                            warm_tokens=warm, warm_offset=resident)
        check(0 < best["estimated_ttft_ms"] <= 600000)
        return best

    def decide(self, event, now):
        started = time.monotonic()
        key, count = event["key"], event["input_tokens"]
        ticket = event.get("ticket", key)
        check(digest(key) and digest(event["scope"]) and digest(ticket) and ticket not in self.tickets
              and type(count) is int and 0 < count <= 131073 and type(event["stamp_ms"]) is int
              and 0 <= now - number(event["stamp_ms"], 10**14) < 2000)
        keys = blocks(event["hashes"])
        check(len(keys) * self.size < count and len(set(keys)) == len(keys))
        wait = number(event.get("tool_remaining_ms", 0), 3000)
        base = event["base"]
        check(base in self.sources)
        if wait:
            wait = max(0, wait - (now - event["stamp_ms"]))
            if not wait:
                raise ValueError("expired tool prediction")
            event = dict(event, tool_remaining_ms=wait)
        choices = {name: row for name, src in self.sources.items()
                   if (row := self.candidate(name, src, event, keys, now))}
        if base not in choices:
            return dict(action="fallback", reason="base_unavailable", submitted=False)
        first = choices[base]
        score = first["estimated_ttft_ms"]
        eligible = [c for c in choices.values() if c["matched_tokens"]
                    and c["estimated_ttft_ms"] <= min(score - max(self.cost_gate, 5), score * .95)]
        best = min(eligible, key=lambda c: c["estimated_ttft_ms"], default=first)
        name, src = best["backend"], self.sources[best["backend"]]
        stamp = min(event["stamp_ms"], *(c["stamp_ms"] for c in choices.values()))
        check(0 <= time.time() * 1000 - stamp < 2000)
        published = False
        if self.output and not wait and len(choices) > 1 and all(
                c["rank_count"] in (1, 8) for c in choices.values()):
            fields = ("backend", "input_tokens", "matched_tokens", "estimated_ttft_ms", "rank_count")
            reply = dict(key=key, stamp_ms=stamp, model=self.model,
                         choices=[{k: c[k] for k in fields} for c in choices.values()])
            write_reply(self.output, reply)
            published = True
        start = time.monotonic()
        submitted = False
        deadline = started + wait / 1000
        if best["action"] == "prefetch" and self.dispatch and start < deadline:
            try:
                if name not in self.channels:
                    self.channels[name] = Channel(src["agent_dir"])
                offset = best["warm_offset"] // self.size
                stop = offset + best["warm_tokens"] // self.size
                submitted = self.channels[name].submit(
                    src.get("generation", self.generation), ticket,
                    keys[offset:stop], deadline)
            except (OSError, ValueError):
                self.stats["unavailable"] += 1
        self.stats["submitted"] += int(submitted)
        self.stats["predictions"] += 1
        hit = best["matched_tokens"]
        self.tickets[ticket] = dict(backend=name, scope=event["scope"], count=count, start=start,
                                    deadline=deadline, submitted=submitted, hit=hit, tool=bool(wait),
                                    warm=best["warm_tokens"], offset=best["warm_offset"],
                                    anchor=keys[hit // self.size - 1] if hit else None)
        if len(self.tickets) > 512:
            self.tickets.popitem(last=False)
            self.stats["expired"] += 1
        params = {}
        if (not wait and best["action"] != "native" and src.get("load_cap_supported") is True
                and src["backend"] in ("cpu", "fs", "gds") and not restricted()):
            params["max_load_tokens"] = (best["matched_tokens"] - best["gpu_tokens"]
                                         if best["medium"] in ("CPU", "STORAGE") else 0)
        return dict(**best, submitted=submitted, published=published,
                    kv_transfer_params=params, mode="advice", observed_saving_pct=None)

    def feedback(self, event):
        key = event.get("ticket") or event["key"]
        ticket = self.tickets.get(key)
        count = event["input_tokens"]
        check(ticket and ticket["scope"] == event["scope"] and ticket["backend"] == event["backend"]
              and type(count) is int and 0 < count <= 131073)
        if ticket["tool"] and ticket["hit"]:
            # Tool results can extend the prompt. Match the actual engine
            # prefix at the predicted boundary, not a session handle.
            if count <= ticket["hit"] or event.get("prefix_anchor") != ticket["anchor"]:
                check(event.get("source") == "engine" and event.get("consumed_ticket") is None
                      and event.get("prefix_changed") is True)
                del self.tickets[key]
                self.stats["feedback"] += 1
                self.stats["changed_prefix"] += 1
                self.history[ticket["backend"]]["rated"] += 1
                return dict(ok=True, consumed=None, ready="ready" in ticket, prefix_changed=True)
        else:
            check(ticket["count"] == count)
        cached = event["cached_tokens"]
        check(cached is None or type(cached) is int and 0 <= cached <= count)
        check(cached is None or event.get("source") == "engine")
        consumed = None
        if event.get("consumed_ticket") is not None:
            # Requires separate trusted proof from engine-side consumption tracing.
            check(ticket["submitted"] and event["consumed_ticket"] == key
                  and ticket.get("pending") is True and cached is not None
                  and type(event.get("consumed_tokens")) is int
                  and ticket["warm"] == event["consumed_tokens"]
                  and ticket["offset"] + ticket["warm"] <= cached
                  and ticket["ready"] < event["request_mono"]
                  <= time.monotonic())
            consumed = True
        elif (ticket["submitted"] and cached is not None
              and type(event.get("consumed_tokens")) is int and event["consumed_tokens"] == 0):
            consumed = False
        del self.tickets[key]
        self.stats["feedback"] += 1
        self.stats["resolved"] += int(consumed is not None)
        self.stats["consumed"] += int(consumed is True)
        if cached is not None and ticket["hit"] and ticket["tool"]:
            history = self.history[ticket["backend"]]
            history["rated"] += 1
            history["hit"] += int(cached >= ticket["hit"])
        return dict(ok=True, consumed=consumed, ready="ready" in ticket,
                    pending_to_ready=ticket.get("pending"), ready_mono=ticket.get("ready"),
                    submit_mono=ticket["start"] if ticket["submitted"] else None)

    def handle(self, event):
        self.receipts()
        while self.tickets and time.monotonic() - next(iter(self.tickets.values()))["start"] > 600:
            self.tickets.popitem(last=False)
            self.stats["expired"] += 1
        op = event["op"]
        if op == "stats":
            return dict(**self.stats, backend_feedback=self.history,
                        consumption_pct=ratio(self.stats["consumed"], self.stats["resolved"]),
                        coverage_pct=ratio(self.stats["resolved"], self.stats["submitted"]),
                        metadata_rows=len(self.index.rows), pending=len(self.tickets))
        check(event["model"] == self.model and event["generation"] == self.generation)
        now = int(time.time() * 1000)
        if op in ("health", "store", "drop", "clear", "reset"):
            try:
                return self.ingest(event, now)
            except (TypeError, KeyError, ValueError):
                if isinstance(event.get("backend"), str):
                    self.health.pop(event["backend"], None)
                raise
        if op == "predict":
            return self.decide(event, now)
        check(op == "feedback")
        return self.feedback(event)


def stream(args, source):
    ctl = Control(read(args.config), args.dispatch, args.nexus_dir)
    try:
        while raw := source.readline(1 << 20):
            try:
                check(raw.endswith(b"\n"))
                result = ctl.handle(json.loads(raw))
                print(json.dumps(result, allow_nan=False), flush=True)
            except (ValueError, TypeError, KeyError, OSError, AttributeError, RecursionError, OverflowError):
                print('{"action":"fallback","reason":"invalid_or_unavailable"}', flush=True)
                if not raw.endswith(b"\n"):
                    break
    finally:
        ctl.close()
