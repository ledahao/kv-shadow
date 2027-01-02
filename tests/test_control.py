import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from examples.demo import events
from kvshadow.control import Control
from kvshadow.hints import Inbox
from kvshadow.vllm_events import native_event, native_prefix


class ControlTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.agent = self.root / "h"
        self.agent.mkdir(mode=0o700)
        self.cfg = json.loads((Path(__file__).resolve().parents[1]/"examples/control.json.in").read_text())
        self.src = self.cfg["sources"]["west"]
        self.src.update(layout="full-single-group", agent_dir=str(self.agent),
                        block_bytes=4096, cpu_mib=16, load_cap_supported=True)
        *self.batch, self.query, self.feedback, self.stats = events()
        self.feedback["prefix_anchor"] = self.query["hashes"][-1]

    def open(self, dispatch=False):
        ctl = Control(self.cfg, dispatch, self.root)
        self.addCleanup(ctl.close)
        for event in self.batch:
            ctl.handle(event)
        return ctl

    def test_exclusive_publisher_handover(self):
        from kvshadow.publish import write_reply

        first = self.open()
        with self.assertRaisesRegex(ValueError, "writer"):
            self.open()
        with self.assertRaisesRegex(ValueError, "writer"):
            write_reply(self.root, dict(key="b"*64, stamp_ms=int(time.time()*1000)))
        self.assertTrue(first.handle(self.query)["published"])
        first.close()
        second = self.open()
        self.assertTrue(second.handle(self.query)["published"])
        with self.assertRaises(ValueError):
            first.handle(dict(self.query, key="1"*64))
        self.assertFalse((self.root / ("1"*64)).exists())

    def test_publisher_rejects_replaced_directory(self):
        folder = self.root / "routes"
        folder.mkdir(mode=0o700)
        ctl = Control(self.cfg, nexus_dir=folder)
        self.addCleanup(ctl.close)
        for event in self.batch:
            ctl.handle(event)
        folder.rename(self.root / "previous")
        folder.mkdir(mode=0o700)
        with self.assertRaises(ValueError):
            ctl.handle(self.query)
        self.assertEqual(list(folder.iterdir()), [])

    def test_missing_rank_and_reset(self):
        ctl = self.open()
        q = self.query
        result = ctl.handle(q)
        self.assertEqual(result["backend"], "west")
        self.assertEqual(result["kv_transfer_params"], {"max_load_tokens": 480})
        self.assertTrue(result["published"])
        reply = json.loads((self.root / q["key"]).read_text())
        self.assertEqual(reply["choices"][1]["matched_tokens"], 480)
        self.assertNotIn(q["hashes"][0], json.dumps(reply))
        ctl.handle(dict(self.batch[-1], op="drop", hashes=q["hashes"][15:16]))
        self.assertFalse((self.root / q["key"]).exists())
        self.assertEqual(ctl.handle(dict(q, key="0"*64))["matched_tokens"], 240)
        ctl.handle(dict(self.batch[-1], op="reset"))
        self.assertFalse((self.root / ("0"*64)).exists())
        self.assertEqual(ctl.handle(dict(q, key="1"*64))["action"], "fallback")
        self.assertEqual(ctl.handle(self.stats)["metadata_rows"], 0)

    def test_scoped_clear_and_unhealthy_backend_withdraw_advice(self):
        ctl = self.open()
        q = self.query
        other = dict(q, key="1"*64, scope="2"*64)
        for e in (q, other):
            self.assertTrue(ctl.handle(e)["published"])
        ctl.handle(dict(self.batch[-1], op="clear"))
        self.assertFalse((self.root / q["key"]).exists())
        self.assertTrue((self.root / other["key"]).exists())
        ctl.handle(dict(self.batch[1], kv_fill=.95))
        self.assertFalse((self.root / other["key"]).exists())
        for i, change in enumerate((dict(healthy=False), dict(host_free_mib=100),
                                    dict(disk_free_mib=100), dict(epoch="old"))):
            ctl.handle(self.batch[1])
            self.assertTrue(ctl.handle(dict(q, ticket=str(i+3)*64))["published"])
            if "epoch" in change:
                with self.assertRaises(ValueError):
                    ctl.handle(dict(self.batch[1], **change))
            else:
                ctl.handle(dict(self.batch[1], **change))
            self.assertFalse((self.root / q["key"]).exists())

    def test_rejected_final_retry_withdraws_only_the_owned_route(self):
        ctl = self.open()
        q = self.query
        keep = self.root / ("9"*64)
        route = self.root / q["key"]
        self.assertTrue(ctl.handle(dict(q, key=keep.name))["published"])
        for i, invalid in enumerate((dict(generation="a"), dict(model="other"),
                                     dict(hashes=["bad"]), dict(scope=None),
                                     dict(tool_remaining_ms=False), dict(stamp_ms=0))):
            self.assertTrue(ctl.handle(dict(q, ticket=f"{i:064x}"))["published"])
            with self.assertRaises(ValueError):
                ctl.handle(dict(q, ticket="f"*64, **invalid))
            self.assertFalse(route.exists())
            self.assertNotIn(q["key"], ctl.published)
            self.assertTrue(keep.exists())
        self.assertTrue(ctl.handle(q)["published"])
        with self.assertRaises(ValueError):
            ctl.handle(dict(q, tool_remaining_ms=100))
        self.assertTrue(route.exists())
        replacement = self.root / "other"
        replacement.write_bytes(b"operator")
        replacement.replace(route)
        with self.assertRaises(ValueError):
            ctl.handle(q)
        self.assertEqual(route.read_bytes(), b"operator")
        self.assertNotIn(q["key"], ctl.published)
        self.assertIn(q["key"], ctl.tickets)
        self.assertTrue(ctl.handle(self.feedback)["ok"])

    def test_store_refresh_reparent_and_cross_scope_capacity_eviction(self):
        ctl = self.open()
        original = self.root / self.query["key"]
        other = dict(self.query, key="1"*64, scope="2"*64)
        for event in (self.query, other):
            self.assertTrue(ctl.handle(event)["published"])
        hashes = self.query["hashes"]
        store = dict(self.batch[-1], hashes=hashes[15:16], parent=hashes[14])
        ctl.handle(store)
        self.assertTrue(original.exists())
        ctl.handle(dict(store, parent="9"*64))
        self.assertFalse(original.exists())
        self.assertTrue((self.root / other["key"]).exists())
        self.assertEqual(ctl.handle(dict(self.query, key="3"*64))["matched_tokens"], 240)
        ctl.index.limit = len(ctl.index.rows)
        ctl.handle(dict(store, scope="e"*64))
        self.assertEqual(ctl.index.evictions, 1)
        self.assertFalse(ctl.published or (self.root / other["key"]).exists())
        self.assertFalse((self.root / ("3"*64)).exists())

    def test_unsupported_operation_cannot_leave_stale_advice(self):
        for invalid in ("remove", None, [], 0):
            with self.subTest(op=invalid):
                ctl = self.open()
                self.assertTrue(ctl.handle(self.query)["published"])
                with self.assertRaises(ValueError):
                    ctl.handle(dict(self.batch[-1], op=invalid))
                self.assertEqual(ctl.handle(self.stats)["invalidation_gaps"], 1)
                self.assertFalse(ctl.index.rows or ctl.tickets or ctl.published)
                self.assertFalse((self.root / self.query["key"]).exists())
                ctl.close()

    def test_reset_preserves_modified_or_replaced_files(self):
        ctl = self.open()
        edited, replaced, linked, gone = paths = [self.root / (str(i)*64) for i in range(4)]
        for path in paths:
            self.assertTrue(ctl.handle(dict(self.query, key=path.name))["published"])
        edited.write_bytes(b"user data")
        edited_copy = self.root / "replacement"
        edited_copy.write_bytes(b"new")
        edited_copy.replace(replaced)
        os.link(linked, self.root / "other-name")
        gone.unlink()
        ctl.handle(dict(self.batch[-1], op="reset"))
        self.assertEqual(edited.read_bytes(), b"user data")
        self.assertEqual(replaced.read_bytes(), b"new")
        self.assertTrue(linked.exists())
        self.assertFalse(ctl.published)

    def test_eviction_gap_cannot_be_repaired_by_health(self):
        now = self.query["stamp_ms"] + 100
        with patch("kvshadow.control.time.time", return_value=now / 1000):
            for invalid in (dict(op="drop", stamp_ms=now-2001), dict(op="drop", hashes=[]),
                            dict(op="clear", epoch="unknown"), dict(op="reset", generation="old")):
                with self.subTest(invalid=invalid):
                    ctl = self.open()
                    self.assertTrue(ctl.handle(self.query)["published"])
                    with self.assertRaises(ValueError):
                        ctl.handle(dict(self.batch[-1], **invalid))
                    self.assertFalse((self.root / self.query["key"]).exists())
                    self.assertEqual(ctl.handle(self.stats)["invalidation_gaps"], 1)
                    self.assertFalse(ctl.tickets or ctl.syntax or ctl.index.rows)
                    with self.assertRaises(ValueError):
                        ctl.handle(self.batch[1])
                    for e in self.batch[:2]:
                        ctl.handle(dict(e, stamp_ms=now))
                    self.assertEqual(ctl.handle(dict(self.query, key="1"*64))["matched_tokens"], 0)
                    for e in self.batch[2:]:
                        ctl.handle(dict(e, stamp_ms=now))
                    self.assertEqual(ctl.handle(dict(self.query, key="2"*64))["matched_tokens"], 480)
                    ctl.close()

    def test_bad_health_cannot_revive_an_older_sample(self):
        ctl = self.open()
        previous = dict(self.batch[1], stamp_ms=self.query["stamp_ms"]-1)
        for _ in range(2):
            with self.assertRaises(ValueError):
                ctl.handle(previous)
        self.assertNotIn("west", ctl.health)
        ctl.handle(self.batch[1])
        self.assertEqual(ctl.handle(self.query)["matched_tokens"], 480)

    def test_jsonl_gap_resets_residency_but_bad_feedback_does_not(self):
        from contextlib import redirect_stdout
        from io import BytesIO, StringIO
        from kvshadow.control import stream

        args = NS(config=Path(__file__).resolve().parents[1]/"examples/control.json.in",
                  dispatch=False, nexus_dir=self.root)
        frames = [*self.batch, self.query, dict(self.feedback, source="bad"), self.stats,
                  b'{"op":"drop",', self.stats]
        payload = b"".join((e if isinstance(e, bytes) else json.dumps(e).encode())+b"\n"
                           for e in frames)
        out = StringIO()
        with redirect_stdout(out):
            stream(args, BytesIO(payload))
        rows = list(map(json.loads, out.getvalue().splitlines()))
        self.assertEqual(rows[-3]["pending"], 1)
        self.assertEqual(rows[-2]["action"], "fallback")
        self.assertEqual(rows[-1]["invalidation_gaps"], 1)
        self.assertEqual(rows[-1]["metadata_rows"], 0)
        self.assertFalse((self.root / self.query["key"]).exists())

    def test_scope_epoch_generation_staleness(self):
        ctl = self.open()
        for change in (dict(generation="e"*64), dict(epoch="dead"), dict(storage_generation="e"*64),
                       dict(stamp_ms=self.query["stamp_ms"] - 2100)):
            with self.assertRaises(ValueError):
                ctl.handle(dict(self.batch[1], **change))
        self.assertNotIn("west", ctl.health)
        ctl.handle(self.batch[1])
        result = ctl.handle(dict(self.query, scope="f"*64, base="west"))
        self.assertEqual(result["action"], "native")
        self.assertEqual(result["kv_transfer_params"], {})
        with self.assertRaises(ValueError):
            ctl.handle(self.query)
        with self.assertRaises(ValueError):
            ctl.handle(dict(self.feedback, source="untrusted"))

    def test_no_dispatch_under_pressure_or_covered_io(self):
        ctl = self.open(True)
        for i, change in enumerate(({"queue_ms": 30}, {"disk_free_mib": 100},
                                    {"host_free_mib": 100}, {"kv_fill": .9})):
            ctl.handle(dict(self.batch[1], **change))
            result = ctl.handle(dict(self.query, key=str(i)*64, tool_remaining_ms=250))
            self.assertFalse(result["submitted"])
            self.assertNotEqual(result["action"], "prefetch")
        self.assertFalse(ctl.channels)

    def test_prefetch_must_beat_the_best_eligible_demand_replica(self):
        # west is much faster than cold east, but a third replica already
        # has a nearly complete device hit. Extra I/O buys less than 5 ms.
        self.cfg["sources"]["near"] = dict(self.cfg["sources"]["east"])
        ctl = self.open(True)
        ctl.handle(dict(self.batch[0], backend="near"))
        store = dict(self.batch[2], backend="near", medium="GPU",
                     storage_generation=self.cfg["generation"], hashes=self.query["hashes"][:28])
        ctl.handle(store)
        query = dict(self.query, tool_remaining_ms=500)
        near = ctl.handle(query)
        self.assertEqual((near["action"], near["backend"]), ("demand", "near"))
        self.assertFalse(near["submitted"] or ctl.channels)
        ctl.handle(dict(store, op="drop", hashes=store["hashes"][24:]))
        west = ctl.handle(dict(query, key="1"*64))
        self.assertEqual((west["action"], west["backend"]), ("prefetch", "west"))
        self.assertAlmostEqual(west["prefetch_gain_ms"], 2 + (512-384)*.2 - west["estimated_ttft_ms"])
        self.assertGreater(west["prefetch_gain_ms"], self.cfg["min_gain_ms"])

    def test_prefetch_respects_sub_two_ms_local_threshold(self):
        self.cfg.update(min_gain_ms=1)
        self.src.update(ms_per_token=.01, install_ms=1.5, probability=1, overhead_ms=1.5)
        ctl = self.open()
        result = ctl.handle(dict(self.query, base="west", tool_remaining_ms=500))
        self.assertEqual(result["action"], "prefetch")
        self.assertAlmostEqual(result["prefetch_gain_ms"], 1.8)

    def test_expensive_disk_and_low_probability(self):
        self.src.update(read_ms=200, probability=.02)
        ctl = self.open()
        result = ctl.handle(dict(self.query, base="west"))
        self.assertEqual(result["action"], "recompute")
        self.assertEqual(result["kv_transfer_params"], {"max_load_tokens": 0})
        result = ctl.handle(dict(self.query, key="0"*64, base="west", tool_remaining_ms=300))
        self.assertNotEqual(result["action"], "prefetch")

    def test_bounded_partial_warmup_after_device_hit(self):
        self.src["block_bytes"] = 65536
        ctl = self.open()
        for rank in self.batch[2:]:
            ctl.handle(dict(rank, medium="GPU", hashes=rank["hashes"][:5]))
        forecast = ctl.handle(dict(self.query, tool_remaining_ms=200))
        self.assertEqual(forecast["action"], "prefetch")
        self.assertEqual(forecast["warm_offset"], 80)
        self.assertEqual(forecast["warm_tokens"], 256)
        with self.assertRaises(ValueError):
            ctl.handle(dict(self.feedback, prefix_anchor="0"*64))
        ctl.handle(dict(self.feedback, input_tokens=580))
        final = ctl.handle(dict(self.query, ticket="7"*64))
        self.assertEqual(final["kv_transfer_params"], {"max_load_tokens": 400})

    def test_inconsistent_feedback_and_replayed_prediction(self):
        ctl = self.open()
        query = dict(self.query, tool_remaining_ms=200, ticket="9"*64)
        ctl.handle(query)
        reply = dict(self.feedback, ticket=query["ticket"])
        for change in (dict(prefix_changed=True), dict(key="2"*64), dict(prefix_anchor="f"*64,
                       prefix_changed=True, cached_tokens=600), dict(consumed_tokens=10)):
            with self.assertRaises(ValueError):
                ctl.handle(dict(reply, **change))
        self.assertEqual(ctl.handle(self.stats)["pending"], 1)
        ctl.handle(reply)
        with self.assertRaises(ValueError):
            ctl.handle(query)
        self.assertEqual(ctl.handle(self.stats)["predictions"], 1)

    def test_feedback_is_not_prefetch_proof(self):
        ctl = self.open()
        for i in range(8):
            ticket = str(i)*64
            result = ctl.handle(dict(self.query, ticket=ticket, tool_remaining_ms=250))
            self.assertEqual(result["action"], "prefetch")
            self.assertFalse(result["submitted"])
            self.assertFalse(result["published"])
            self.assertIsNone(ctl.handle(dict(self.feedback, ticket=ticket, cached_tokens=0))["consumed"])
        self.assertEqual(ctl.handle(dict(self.query, tool_remaining_ms=250))["action"], "demand")
        ctl.handle(dict(self.feedback, cached_tokens=None))
        stats = ctl.handle(self.stats)
        self.assertEqual(stats["backend_feedback"]["west"]["rated"], 8)
        self.assertIsNone(stats["consumption_pct"])

    def test_bad_reasoning_counter_does_not_retire_ticket(self):
        ctl = self.open()
        ctl.handle(dict(self.query, tool_remaining_ms=500))
        detail = dict(reasoning_tokens=9)
        usage = dict(prompt_tokens=self.feedback["input_tokens"], completion_tokens=8,
                     completion_tokens_details=detail)
        event = dict(self.feedback, output_tokens=8, usage=usage)
        with self.assertRaisesRegex(ValueError, "reasoning"):
            ctl.handle(event)
        stats = ctl.handle(self.stats)
        self.assertEqual(stats["pending"], 1)
        self.assertFalse(stats["backend_feedback"]["west"])
        detail["reasoning_tokens"] = 8
        ctl.handle(event)
        self.assertEqual(ctl.handle(self.stats)["pending"], 0)

    def test_feedback_cannot_invent_dispatch_or_adjust_warm_slice(self):
        ctl = self.open()
        decision = ctl.handle(dict(self.query, tool_remaining_ms=500))
        self.assertFalse(decision["submitted"])
        for change in (dict(ready=True), dict(submitted=1), dict(submitted=True),
                       dict(consumed=True), dict(consumed=False), dict(pending_to_ready=True),
                       dict(submit_mono=1), dict(ready_mono=1), dict(warm_offset=False),
                       dict(warm_tokens=decision["warm_tokens"]+1), dict(matched_tokens=-1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ctl.handle(dict(self.feedback, **change))
        stats = ctl.handle(self.stats)
        self.assertEqual(stats["pending"], 1)
        self.assertFalse(stats["backend_feedback"]["west"])
        ok = ctl.handle(dict(self.feedback, submitted=False, consumed=None, ready=False,
                             warm_tokens=decision["warm_tokens"], warm_offset=decision["warm_offset"]))
        self.assertIsNone(ok["consumed"])

    def test_full_controller_protects_dispatch_and_allows_advice_turnover(self):
        with patch("kvshadow.control.MAX_TICKETS", 2):
            ctl = self.open(True)
            channel = unittest.mock.Mock()
            channel.receipts.return_value = []
            channel.submit.return_value = channel.bound.return_value = True
            ctl.channels["west"] = channel
            first = dict(self.query, tool_remaining_ms=200)
            self.assertTrue(ctl.handle(first)["submitted"])
            for digit in "23":
                self.assertFalse(ctl.handle(dict(self.query, ticket=digit*64))["submitted"])
            self.assertEqual(list(ctl.tickets), [first["key"], "3"*64])
            self.assertEqual(ctl.stats["advice_evicted"], 1)
            self.assertTrue(ctl.handle(dict(first, ticket="4"*64))["submitted"])
            pending = list(ctl.tickets)
            self.assertTrue((self.root / first["key"]).exists())
            for query in (first, self.query):
                self.assertEqual(ctl.handle(dict(query, ticket="5"*64)),
                                 dict(action="fallback", reason="ticket_limit", submitted=False))
            self.assertFalse((self.root / first["key"]).exists())
            self.assertEqual(list(ctl.tickets), pending)
            self.assertEqual((channel.submit.call_count, ctl.stats["ticket_limit"],
                              ctl.stats["expired"]), (2, 2, 0))
            ctl.handle(dict(self.feedback, consumed_tokens=0, request_mono=time.monotonic()))
            with self.assertRaises(ValueError):
                ctl.handle(first)
            self.assertTrue(ctl.handle(dict(first, ticket="5"*64))["submitted"])

    def test_chat_usage_mismatch_does_not_close_ticket_or_train_history(self):
        ctl = self.open()
        ctl.handle(dict(self.query, tool_remaining_ms=200))
        usage = dict(prompt_tokens=512, completion_tokens=8, total_tokens=520,
                     prompt_tokens_details=dict(cached_tokens=480))
        for change in (dict(usage=[]), dict(usage=dict(usage, prompt_tokens=511)),
                       dict(usage=dict(usage, prompt_tokens_details=dict(cached_tokens=0))),
                       dict(usage=usage, output_tokens=9), dict(usage=usage, output_tokens=True),
                       dict(usage=usage, cached_tokens=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ctl.handle(dict(self.feedback, **change))
        self.assertEqual(len(ctl.tickets), 1)
        self.assertFalse(ctl.history["west"])
        self.assertIsNone(ctl.handle(dict(self.feedback, usage=usage, output_tokens=8))["consumed"])
        self.assertEqual(ctl.history["west"]["hit"], 1)

    def test_conflicting_width_cannot_complete_or_keep_a_replica(self):
        for field in ("workers", "ranks", "rank_count"):
            with self.subTest(field=field):
                ctl = Control(self.cfg)
                self.addCleanup(ctl.close)
                for event in self.batch[:-1]:
                    ctl.handle(event)
                with self.assertRaises(ValueError):
                    ctl.handle(dict(self.batch[-1], **{field: 4}))
                self.assertNotIn("west", ctl.health)
                args = ("west", "STORAGE", self.query["scope"], self.query["hashes"])
                self.assertEqual(ctl.match(*args), 0)
                ctl.handle(dict(self.batch[-1], **{field: 8}))
                self.assertEqual(ctl.match(*args), 480)
                with self.assertRaises(ValueError):
                    ctl.handle(dict(self.batch[-1], op="drop", **{field: 8.0}))
                self.assertFalse(ctl.index.rows)
                self.assertEqual(ctl.handle(self.stats)["invalidation_gaps"], 1)

    def test_old_replica_receipt_does_not_train_or_close_ticket(self):
        ctl = self.open()
        ctl.handle(dict(self.query, tool_remaining_ms=250))
        reply = dict(self.feedback, storage_generation=self.src["generation"], epoch=self.src["epoch"],
                     rank_count=self.src["ranks"])
        for change in (dict(epoch="old"), dict(storage_generation=self.cfg["generation"]),
                       dict(rank_count=4), dict(rank_count=8.0), dict(rank_count=True),
                       dict(workers=4), dict(ranks=8.0), dict(workers=None),
                       dict(layout_id="c"*64), dict(epoch=None), dict(cache_source="estimate")):
            with self.assertRaises(ValueError):
                ctl.handle(dict(reply, **change))
        stats = ctl.handle(self.stats)
        self.assertEqual(stats["pending"], 1)
        self.assertFalse(stats["backend_feedback"]["west"])
        self.assertIsNone(ctl.handle(reply)["consumed"])
        self.assertEqual(ctl.handle(self.stats)["backend_feedback"]["west"]["hit"], 1)

    def test_gb10(self):
        self.src["hardware"] = "NVIDIA GB10"
        with self.assertRaises(ValueError):
            Control(self.cfg, True)
        self.src.pop("agent_dir")
        self.src.update(backend="native_nvme_only", ranks=4)
        del self.batch[6:]
        ctl = self.open(True)
        result = ctl.handle(dict(self.query, tool_remaining_ms=200))
        self.assertEqual(result["action"], "demand")
        self.assertFalse(result["submitted"])
        self.assertFalse(result["published"])
        with self.assertRaises(ValueError):
            ctl.handle(dict(self.batch[-1], medium="CPU"))
        with patch.dict(os.environ, KV_SHADOW_HARDWARE="gb10"):
            with self.assertRaises(ValueError):
                Inbox(self.root, "b"*64, 1 << 24, 4096)

    def test_private_hint_roundtrip(self):
        inbox = Inbox(self.agent, "b"*64, 1 << 24, 4096)
        self.addCleanup(inbox.close)
        ctl = self.open(True)
        result = ctl.handle(dict(self.query, tool_remaining_ms=500))
        self.assertTrue(result["submitted"])
        self.assertTrue(inbox.pending())
        states = ["HIT"]*29 + ["HIT_PENDING"] + ["HIT"]*30
        started, ended = [], []
        parent = NS(on_new_request=started.append, on_request_finished=ended.append,
                    lookup=lambda key, req: NS(name=states.pop(0)))
        for _ in range(2):
            inbox.poll(parent, NS, lambda h, group: h + bytes(4))
        self.assertFalse(states)
        self.assertEqual(len(started), 1)
        self.assertEqual(started, ended)
        stats = ctl.handle(self.stats)
        self.assertEqual(stats["pending_to_ready"], 1)
        self.assertIsNone(stats["consumption_pct"])
        proof = dict(self.feedback, consumed_tokens=480, consumed_ticket=self.query["key"])
        with self.assertRaises(ValueError):
            ctl.handle(dict(proof, request_mono=0))
        for change in (dict(ready=False), dict(consumed=False), dict(consumed=1),
                       dict(num_cached_tokens=0), dict(num_computed_tokens=512),
                       dict(num_local_cached_tokens=16, num_external_cached_tokens=464),
                       dict(pending_to_ready=False), dict(warm_offset=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ctl.handle(dict(proof, request_mono=time.monotonic(), **change))
        ok = ctl.handle(dict(proof, request_mono=time.monotonic(), ready=True,
                             num_local_cached_tokens=0, num_external_cached_tokens=480,
                             consumed=True, pending_to_ready=True))
        self.assertTrue(ok["consumed"])
        self.assertEqual(ctl.handle(self.stats)["consumption_pct"], 100)
        with self.assertRaises(ValueError):
            ctl.handle(self.feedback)

    def test_engine_rebind_cannot_confirm_an_old_hint(self):
        inbox = Inbox(self.agent, "b"*64, 16 << 20, 4096)
        self.addCleanup(inbox.close)
        ctl = self.open(True)
        self.assertTrue(ctl.handle(dict(self.query, tool_remaining_ms=1500))["submitted"])
        address = str(ctl.channels["west"].path)
        inbox.close()
        other = Inbox(self.agent, "e"*64, 16 << 20, 4096)
        self.addCleanup(other.close)
        other.sock.sendto(json.dumps([self.query["key"], time.monotonic(), True]).encode(), address)
        self.assertEqual(ctl.handle(self.stats).get("ready", 0), 0)
        with self.assertRaises(ValueError):
            ctl.handle(dict(self.feedback, consumed_tokens=480, consumed_ticket=self.query["key"],
                            request_mono=time.monotonic()))
        self.assertFalse(ctl.handle(dict(self.query, ticket="7"*64,
                                         tool_remaining_ms=1500))["submitted"])
        self.assertFalse(other.pending())
        self.assertTrue(other.path.is_socket())

    def test_engine_rebind_after_ready_invalidates_positive_and_negative_feedback(self):
        inbox = Inbox(self.agent, "b"*64, 16 << 20, 4096)
        self.addCleanup(inbox.close)
        ctl = self.open(True)
        self.assertTrue(ctl.handle(dict(self.query, tool_remaining_ms=1500))["submitted"])
        key = self.query["key"]
        inbox.sock.sendto(json.dumps([key, time.monotonic(), True]).encode(),
                          str(ctl.channels["west"].path))
        self.assertEqual(ctl.handle(self.stats)["ready"], 1)
        inbox.close()
        other = Inbox(self.agent, "b"*64, 16 << 20, 4096)
        self.addCleanup(other.close)
        for fields in (dict(consumed_ticket=key, consumed_tokens=480),
                       dict(consumed_tokens=0), dict(prefix_anchor="0"*64, prefix_changed=True)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                ctl.handle(dict(self.feedback, request_mono=time.monotonic(), **fields))
        stats = ctl.handle(self.stats)
        self.assertEqual(stats["pending"], 1)
        self.assertIsNone(stats["consumption_pct"])
        self.assertFalse(stats["backend_feedback"]["west"])
        ctl.handle(dict(self.batch[-1], op="reset"))
        self.assertEqual(ctl.handle(self.stats)["pending"], 0)

    def test_hint_channel_rejects_shared_ack_path_and_keeps_links(self):
        from kvshadow.hints import Channel

        inbox = Inbox(self.agent, "b"*64, 16 << 20, 4096)
        self.addCleanup(inbox.close)
        client = Channel(self.agent)
        self.addCleanup(client.close)
        alias = self.agent / "alias"
        os.link(client.path, alias)
        self.assertFalse(client.submit("b"*64, "c"*64, ["d"*64], time.monotonic()+1))
        client.close()
        self.assertTrue(client.path.is_socket() and alias.is_socket())
        self.assertFalse(inbox.pending())

    def test_receipt_at_deadline_is_not_ready_and_echo_must_match(self):
        inbox = Inbox(self.agent, "b"*64, 1 << 24, 4096)
        self.addCleanup(inbox.close)
        ctl = self.open(True)
        self.assertTrue(ctl.handle(dict(self.query, tool_remaining_ms=500))["submitted"])
        key = self.query["key"]
        start = ctl.tickets[key]["start"]
        deadline = ctl.tickets[key]["deadline"]
        inbox.sock.sendto(json.dumps([key, deadline, True]).encode(),
                          str(ctl.channels["west"].path))
        with patch("time.monotonic", return_value=deadline + 1):
            self.assertEqual(ctl.handle(self.stats).get("ready", 0), 0)
            receipt = dict(self.feedback, request_mono=deadline + .1, consumed_tokens=0)
            for invalid in (None, False, start, deadline + .1):
                with self.assertRaises(ValueError):
                    ctl.handle(dict(receipt, deadline_mono=invalid))
            self.assertEqual(ctl.handle(self.stats)["pending"], 1)
            result = ctl.handle(dict(receipt, deadline_mono=deadline))
        self.assertEqual(result["deadline_mono"], deadline)
        self.assertFalse(result["ready"])
        self.assertIs(result["consumed"], False)

    def test_invalid_ready_and_negative_proofs_do_not_score(self):
        inbox = Inbox(self.agent, "b"*64, 1 << 24, 4096)
        self.addCleanup(inbox.close)
        ctl = self.open(True)
        result = ctl.handle(dict(self.query, tool_remaining_ms=500))
        self.assertTrue(result["submitted"])
        address = str(ctl.channels["west"].path)
        for at, pending in ((time.monotonic(), "yes"), (time.monotonic()+1, True)):
            inbox.sock.sendto(json.dumps([self.query["key"], at, pending]).encode(), address)
        inbox.sock.sendto(b"[]", address)
        self.assertEqual(ctl.handle(self.stats).get("ready", 0), 0)
        reply = dict(self.feedback, consumed_tokens=0)
        for at in (0, time.monotonic()+5, False, float("nan")):
            with self.assertRaises(ValueError):
                ctl.handle(dict(reply, request_mono=at))
        self.assertEqual(ctl.handle(self.stats)["pending"], 1)
        self.assertIsNone(ctl.handle(reply)["consumed"])
        self.assertEqual(ctl.handle(self.stats)["coverage_pct"], 0)
        second = dict(self.query, ticket="a"*64, tool_remaining_ms=500)
        self.assertTrue(ctl.handle(second)["submitted"])
        self.assertFalse(ctl.handle(dict(reply, ticket=second["ticket"],
                                         request_mono=time.monotonic()))["consumed"])
        stats = ctl.handle(self.stats)
        self.assertEqual((stats["coverage_pct"], stats["consumption_pct"]), (50, 0))

    def test_tool_prefix_change_and_malformed_blocks(self):
        ctl = self.open()
        for item in ("z"*64, "a"*63, "A"*64):
            with self.assertRaises(ValueError):
                ctl.handle(dict(self.query, hashes=[item]))
        ctl.handle(dict(self.query, tool_remaining_ms=300))
        reply = ctl.handle(dict(self.feedback, prefix_anchor="0"*64, prefix_changed=True))
        self.assertTrue(reply["prefix_changed"])
        self.assertIsNone(reply["consumed"])
        self.assertEqual(ctl.handle(self.stats)["backend_feedback"]["west"]["rated"], 1)

    def test_prefix_change_needs_an_observable_boundary(self):
        ctl = self.open()
        ctl.handle(dict(self.query, tool_remaining_ms=300))
        event = dict(self.feedback, prefix_changed=True)
        for anchor in (None, False, "short", {}, "f"*63, self.feedback["prefix_anchor"]):
            with self.subTest(anchor=anchor), self.assertRaises(ValueError):
                ctl.handle(dict(event, prefix_anchor=anchor))
        self.assertEqual(ctl.handle(self.stats)["pending"], 1)
        self.assertFalse(ctl.handle(self.stats)["backend_feedback"].get("west", {}).get("rated"))
        self.assertTrue(ctl.handle(dict(event, prefix_anchor="0"*64))["prefix_changed"])
        ctl.handle(dict(self.query, ticket="e"*64, tool_remaining_ms=300))
        short = dict(event, ticket="e"*64, input_tokens=24, cached_tokens=0)
        with self.assertRaises(ValueError):
            ctl.handle(short)
        del short["prefix_anchor"]
        self.assertTrue(ctl.handle(short)["prefix_changed"])
        self.assertEqual(ctl.handle(self.stats)["backend_feedback"]["west"]["rated"], 2)

    def test_limits_and_unknown_receipt(self):
        inbox = Inbox(self.agent, "b"*64, 16 * 4096, 4096)
        self.addCleanup(inbox.close)
        ctl = self.open(True)
        ctl.handle(dict(self.query, tool_remaining_ms=500))
        inbox.poll(None, None, None)
        self.assertEqual(inbox.stats["rejected"], 1)
        self.assertIsNone(ctl.handle(self.feedback)["consumed"])
        stats = ctl.handle(self.stats)
        self.assertEqual(stats["coverage_pct"], 0)
        self.assertIsNone(stats["consumption_pct"])

    def test_native_adapters(self):
        req = NS(cache_salt="my-private-salt", num_tokens=32,
                 block_hashes=[b"a"*32, b"b"*32], prompt_token_ids=[9999])
        info = native_prefix(req, 16, cache_salt=req.cache_salt)
        self.assertEqual(info, dict(hashes=[(b"a"*32).hex()], input_tokens=32))
        with self.assertRaises(ValueError):
            native_prefix(req, 16, cache_salt="other")
        stored = type("BlockStored", (), {})()
        stored.block_hashes, stored.token_ids, stored.medium = req.block_hashes, [9999], "CPU"
        binding = dict(self.batch[-1], secret="must not leak")
        result = native_event(stored, binding, 16)
        self.assertNotIn("token_ids", result)
        self.assertNotIn("secret", result)
        self.assertEqual(result["hashes"][0], info["hashes"][0])
        stored.block_hashes = [123]
        with self.assertRaises(ValueError):
            native_event(stored, binding, 16)
        clear = type("AllBlocksCleared", (), {})()
        self.assertEqual(native_event(clear, binding, 16)["op"], "reset")
