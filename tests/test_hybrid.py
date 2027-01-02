"""No engine, model, network or persistent KV data required."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from examples.demo import events
from kvshadow.control import Control, prediction_keys, validated_prefix
from kvshadow.hints import Channel, Inbox
from kvshadow.layout import Layout, api
from kvshadow.native import add_hints
from kvshadow.vllm_events import native_event, native_prefix, offload_events
from kvshadow.wire import Sequence

ROOT = Path(__file__).resolve().parents[1]


class Hybrid(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(d.cleanup)
        self.root = Path(d.name).resolve()
        self.layout = Layout(8, [dict(id=2, tokens=16), dict(id=7, tokens=32),
                                 dict(id=9, tokens=8, window=2)])
        cfg = self.cfg = json.loads((ROOT/"examples/control.json.in").read_text())
        cfg["block_tokens"] = 8
        self.src = cfg["sources"]["west"]
        self.src.update(groups=self.layout.export(), protocol=2, layout_id=self.layout.signature,
                        backend="arena", agent_dir=str(self.root), cpu_mib=16,
                        block_bytes=4096, probability=1)
        self.east, self.west, *self.batch, self.query, self.feedback, self.stats = events()
        self.keys = [f"{i:064x}" for i in range(1, 65)]
        self.query.update(hashes=self.keys, input_tokens=513)

    def event(self, gid, rank=7, **extra):
        step = self.layout.ids[gid].tokens // 8
        e = dict(self.batch[rank], group=gid, layout_id=self.layout.signature,
                 hashes=self.keys[step-1::step])
        if self.src.get("evidence") == "engine_group":
            del e["rank"]
            e.update(complete_group=True, workers=8)
        return dict(e, **extra)

    def control(self, dispatch=False):
        ctl = Control(self.cfg, dispatch)
        self.addCleanup(ctl.close)
        for event in (self.east, self.west):
            ctl.handle(event)
        for gid in self.layout.ids:
            for rank in range(1 if self.src.get("evidence") else 8):
                ctl.handle(self.event(gid, rank))
        return ctl

    def test_common_boundary_and_window_tail(self):
        ctl = self.control()
        def matched():
            return ctl.match("west", "STORAGE", self.query["scope"], self.keys)
        self.assertEqual(matched(), 512)
        ctl.handle(self.event(9, op="drop", hashes=self.keys[:12]))
        self.assertEqual(matched(), 512)
        ctl.handle(self.event(9, op="drop", hashes=self.keys[-2:-1]))
        self.assertEqual(matched(), 480)
        ctl.handle(self.event(2, op="drop", hashes=self.keys[19:20]))
        self.assertEqual(matched(), 128)
        ctl.handle(self.event(7, op="clear"))
        self.assertEqual(matched(), 0)
        with self.assertRaises(ValueError):
            ctl.handle(self.event(2, layout_id="e"*64))
        self.assertNotIn("west", ctl.health)

    def test_group_attestation_and_coalescing(self):
        self.src.update(evidence="engine_group")
        ctl = self.control()
        self.assertEqual(ctl.handle(self.query)["matched_tokens"], 512)
        for bad in (dict(workers=7), dict(rank=0), dict(complete_group=False), dict(rank_count=4)):
            with self.assertRaises(ValueError):
                ctl.handle(dict(self.event(2), **bad))
        event = type("BlockStored", (), {})()
        event.medium, event.block_size, event.group_idx = "STORAGE", 8, 7
        event.block_hashes = list(map(bytes.fromhex, self.keys))
        binding = self.event(7, start_token=0)
        got = native_event(event, binding, 8, layout=self.layout)
        self.assertEqual(got["hashes"], self.keys[3::4])
        self.assertTrue(got["complete_group"])
        self.assertNotIn("rank", got)
        self.assertEqual(got["rank_count"], 8)
        for bad in (dict(start_token=8), dict(layout_id="b"*64), dict(ranks=1)):
            with self.assertRaises(ValueError):
                native_event(event, dict(binding, **bad), 8, layout=self.layout)

    def test_claim_and_receipt(self):
        inbox = Inbox(self.root, "b"*64, 16 << 20, 4096, self.layout)
        self.addCleanup(inbox.close)
        ctl = self.control(True)
        reply = ctl.handle(dict(self.query, tool_remaining_ms=1000))
        self.assertTrue(reply["submitted"])
        self.assertEqual(reply["warm_tokens"], 512)
        parent = Mock()
        parent.lookup.return_value = NS(name="HIT_PENDING")
        parent.is_landing.return_value = False
        def claim(keys, ctx, *, promote):
            self.assertTrue(promote)
            self.assertEqual(len(keys), 50)
            self.assertEqual([h for g,h in keys if g == 9], self.keys[-2:])
            self.assertEqual([h for g,h in keys if g == 2], self.keys[1::2])
            self.assertEqual([h for g,h in keys if g == 7], self.keys[3::4])
            parent.is_landing.return_value = True
            return NS(job=NS(job_id=91), pending_keys=keys[1:], missing_keys=[], rejected_keys=[])
        parent.claim_hits.side_effect = claim
        def poll():
            inbox.poll(parent, NS, lambda h,g: (g, h.hex()), NS)
        poll()
        self.assertEqual(inbox.finished(), [NS(job_id=91, success=True)])
        poll()
        parent.lookup.return_value = NS(name="HIT")
        poll()
        parent.claim_hits.assert_called_once()
        parent.on_request_finished.assert_called_once()
        self.assertEqual(ctl.handle(self.stats)["pending_to_ready"], 1)
        self.assertIsNone(ctl.handle(self.stats)["consumption_pct"])
        fb = dict(self.feedback, input_tokens=513, prefix_anchor=self.keys[-1],
                  consumed_ticket=self.query["key"], consumed_tokens=512,
                  request_mono=time.monotonic())
        with self.assertRaises(ValueError):
            ctl.handle(fb)
        self.assertTrue(ctl.handle(dict(fb, cached_tokens=512))["consumed"])

    def test_split_claim_waits_for_every_group_and_rechecks_budget(self):
        inbox = Inbox(self.root, "b"*64, 16 << 20, 4096, self.layout)
        client = Channel(self.root)
        self.addCleanup(inbox.close)
        self.addCleanup(client.close)
        chunks = [[g, "a"*64] for g in (2, 7, 9)]
        msg = dict(layout=self.layout.signature, chunks=chunks)
        for i, outcome in enumerate(("MISS", "HIT", "expired")):
            parent = Mock()
            parent.is_landing.return_value = False
            now = time.monotonic()
            deadline = now + 2
            inbox.next_at = 0
            ticket = str(i)*64
            self.assertTrue(client.submit("b"*64, ticket, msg, deadline))
            state = "RETRY"

            def lookup(key, req):
                return NS(name=state if key == 9 else "HIT_PENDING")

            def claim(keys, req, *, promote):
                self.assertEqual(keys, [2, 7])
                parent.is_landing.return_value = True
                return NS(job=None, pending_keys=keys, missing_keys=[], rejected_keys=[])

            parent.lookup.side_effect = lookup
            parent.claim_hits.side_effect = claim

            def poll():
                inbox.poll(parent, NS, lambda h, g: g, NS)

            poll()
            parent.claim_hits.assert_not_called()
            self.assertTrue(inbox.pending())
            self.assertFalse(list(client.receipts()))
            if outcome == "expired":
                state = "HIT"
                with patch("kvshadow.hints.time.monotonic", side_effect=[now, deadline]):
                    poll()
                self.assertEqual(inbox.stats["expired"], 1)
            else:
                state = outcome
                poll()
            if outcome == "HIT":
                parent.claim_hits.assert_called_once()
                parent.lookup.side_effect = None
                parent.lookup.return_value = NS(name="HIT")
                poll()
                receipt, = client.receipts()
                self.assertEqual(receipt[::2], [ticket, True])
            else:
                parent.claim_hits.assert_not_called()
                self.assertFalse(list(client.receipts()))
            self.assertFalse(inbox.pending())
            parent.on_request_finished.assert_called_once()

    def test_manager_positions_and_drop(self):
        codec = NS(make_offload_key=lambda raw,g: (g,raw), get_offload_group_idx=lambda k:k[0],
                   get_offload_block_hash=lambda k:k[1])
        request = NS(request_id="private", num_tokens=513, cache_salt="tenant",
                     block_hashes=list(map(bytes.fromhex, self.keys)))
        event = type("OffloadingEvent", (), {})()
        event.req_id, event.medium, event.removed = "private", NS(value="STORAGE"), False
        event.positions = [64, 16, 512, 504, 32]
        event.keys = [(gid, request.block_hashes[p//8-1])
                      for gid,p in zip([2,2,9,9,2], event.positions)]
        def translate(**binding):
            return offload_events(event, self.event(2, **binding), self.layout, request,
                                  cache_salt="tenant", codec=codec)
        records = translate()
        self.assertEqual([e["rank_count"] for e in translate(workers=8)], [8]*3)
        for bad in (dict(rank_count=4), dict(workers=8, ranks=1), dict(workers=True)):
            with self.assertRaises(ValueError):
                translate(**bad)
        self.assertEqual([e["group"] for e in records], [2,2,9])
        self.assertEqual(records[0]["hashes"], [self.keys[1], self.keys[3]])
        self.assertEqual(records[1]["parent"], self.keys[5])
        self.assertEqual(records[2]["hashes"], self.keys[-2:])
        self.assertNotIn("private", json.dumps(records))
        for bad in (None, 30, 128):
            event.positions[0] = bad
            with self.assertRaises(ValueError):
                translate()
        event.positions, event.removed = None, True
        self.assertEqual([e["op"] for e in translate()], ["drop", "drop"])
        event.locality = NS(value="REMOTE")
        with self.assertRaises(ValueError):
            translate()

    def test_reject_layout_and_release_partial_pin(self):
        inbox = Inbox(self.root, "b"*64, 16 << 20, 4096, self.layout)
        client = Channel(self.root)
        self.addCleanup(inbox.close)
        self.addCleanup(client.close)
        parent = Mock()
        parent.lookup.return_value = NS(name="HIT_PENDING")
        parent.is_landing.return_value = False
        parent.claim_hits.return_value = NS(job=NS(job_id=1), missing_keys=["x"])
        msg = dict(layout=self.layout.signature, chunks=[[2, "c"*64]])
        for i, data in enumerate((dict(msg, layout="z"), dict(msg, chunks=[[0, "f"*64]]),
                                  ["f"*64], msg)):
            self.assertTrue(client.submit("b"*64, str(i)*64, data, time.monotonic()+1))
            inbox.poll(parent, NS, lambda h,g: h, NS)
        self.assertEqual(inbox.stats["rejected"], 3)
        self.assertEqual(inbox.stats["failed"], 1)
        self.assertEqual(inbox.finished(), [NS(job_id=1, success=True)])
        self.assertFalse(inbox.finished())
        self.assertFalse(list(client.receipts()))
        parent.on_request_finished.assert_called_once()

    def test_bounded_window_and_chunk_stride(self):
        self.assertEqual(self.layout.slice(self.keys, 0, 512, 4), (0, []))
        warm, keys = self.layout.slice(self.keys, 32, 512, 5)
        self.assertEqual(warm, 32)
        self.assertEqual(keys[:2], [[9,h] for h in self.keys[-2:]])
        self.assertEqual(keys[2:], [[2,self.keys[5]], [2,self.keys[7]], [7,self.keys[7]]])
        sw = Layout.from_spec(NS(tokens_per_hash=8, blocks_per_chunk=2,
            config=NS(groups=[NS(group_id=8, sliding_window_size_in_chunks=3, tokens_per_block=16)])))
        self.assertEqual(sw.slice(self.keys, 0, 512, 2), (0, []))
        self.assertEqual(sw.slice(self.keys, 0, 512, 3), (96, [[8,h] for h in self.keys[-9::4]]))
        for groups in ([], [dict(id=0, tokens=7)], [dict(id=1, tokens=8)]*2):
            with self.assertRaises(ValueError):
                Layout(8, groups)

    def test_hint_overlay_and_gb10(self):
        writer = dict(type="KVShadow", generation="b"*64, module_path="kvshadow", slots=512)
        base = dict(kv_connector="OffloadingConnector", kv_role="kv_both",
                    kv_connector_extra_config=dict(spec_name="TieringOffloadingSpec",
                        cpu_bytes_to_use=1 << 30, secondary_tiers=[writer]))
        out = add_hints(base, self.root)
        tiers = out["kv_connector_extra_config"]["secondary_tiers"]
        self.assertEqual(tiers[0], writer)
        self.assertEqual(len(base["kv_connector_extra_config"]["secondary_tiers"]), 1)
        self.assertEqual(tiers[1]["module_path"], "kvshadow_hint.agent_tier")
        self.assertEqual(tiers[1]["access_mode"], "read")
        for cfg, generation in ((base, "e"*64), (out, None), (dict(base, kv_role="kv_producer"), None)):
            with self.assertRaises(ValueError):
                add_hints(cfg, self.root, generation)
        with patch.dict(os.environ, KV_SHADOW_HARDWARE="gb10"):
            with self.assertRaises(ValueError):
                add_hints(base, self.root)
        command = [sys.executable, "-B", str(ROOT/"manage.py"), "hint-config",
                   "--agent-dir", str(self.root)]
        rc = subprocess.run(command, input=json.dumps(base), capture_output=True, text=True)
        self.assertEqual(json.loads(rc.stdout), out)
        rc = subprocess.run(command+["--hardware", "gb10"], input=json.dumps(base),
                            capture_output=True, text=True)
        self.assertNotEqual(rc.returncode, 0)
        self.assertFalse(list(self.root.iterdir()))

    def test_writer_stays_importable(self):
        (self.root/"kvshadow.py").write_text("writer = True")
        subprocess.run([sys.executable, "-I", "-B", "-c",
            "import sys; sys.path[:0] = sys.argv[1:]; import kvshadow; "
            "from kvshadow_hint.vllm_events import offload_events; "
            "from kvshadow_hint.hints import Inbox; assert kvshadow.writer",
            str(self.root), str(ROOT)], check=True)

    def test_layout_protocol_and_unit_require_integer_fields(self):
        for change in (dict(protocol=2.0), dict(block_tokens=8.0), dict(protocol=True)):
            with self.subTest(change=change), patch.dict(self.src, change):
                with self.assertRaises(ValueError):
                    Control(self.cfg)

    def test_matching_keys_cannot_authorize_residency(self):
        del self.src["groups"], self.src["layout_id"], self.src["protocol"]
        self.src["layout"] = "full-single-group"
        ctl = Control(self.cfg)
        self.addCleanup(ctl.close)
        run = [f"{n:064x}" for n in range(640)]
        for rank in range(8):
            for pos in range(0, 640, 64):
                ctl.handle(dict(self.batch[rank], hashes=run[pos:pos+64],
                                parent=run[pos-1] if pos else ""))
        for e in (self.east, self.west):
            ctl.handle(e)
        q = dict(self.query, input_tokens=5121, hashes_hex="".join(run))
        del q["hashes"]
        self.assertEqual(ctl.handle(q)["matched_tokens"], 5120)
        ctl.handle(dict(self.batch[-1], op="drop", hashes=run[400:401]))
        self.assertEqual(ctl.handle(dict(q,key="0"*64))["matched_tokens"], 3200)
        self.assertEqual(ctl.handle(dict(q,key="1"*64,scope="e"*64))["matched_tokens"], 0)
        ctl.handle(dict(self.batch[-1], op="reset"))
        self.assertFalse(ctl.syntax)

    def test_api_and_malformed_tail(self):
        parent = NS(on_new_request=lambda p,r: None, on_request_finished=lambda p,r: None,
                    lookup=lambda p,k,r: None, create_store_job=True)
        tier = NS(serve_external_requests=lambda t,p: None)
        ctx = lambda req_id: None
        self.assertEqual(api(parent, tier, ctx, None), "lookup")
        parent.claim_hits = lambda p,k,r: None
        with self.assertRaises(ValueError):
            api(parent, tier, ctx, None)
        parent.claim_hits = lambda p,k,r,promote: None
        parent.is_landing = parent.lookup
        self.assertEqual(api(parent, tier, ctx, lambda job_id,success: None), "claim")
        run = [f"{i:064x}" for i in range(1200)]
        prior = Sequence(100)
        prior.extend(run)
        for bad in ("z"*64, run[10], run[1100]):
            with self.assertRaises(ValueError):
                validated_prefix(run[:-1]+[bad], prior, 101)
        self.assertEqual(validated_prefix(run[:999], prior, 101), run[:999])

    def test_compact_exact_fork_and_malformed(self):
        run = [f"{i:064x}" for i in range(1200)]
        packed = "".join(run)
        prior = Sequence(100)
        prior.extend(run)
        request = NS(cache_salt="tenant", num_tokens=len(run)*8+1,
                     block_hashes=list(map(bytes.fromhex, run)))
        event = native_prefix(request, 8, cache_salt="tenant", compact=True)
        def unpack(e):
            return prediction_keys(e, 8, request.num_tokens, prior, 101)
        self.assertEqual(unpack(event), run)
        self.assertEqual(unpack(dict(hashes_hex=packed[:-64]+"f"*64)), run[:-1]+["f"*64])
        for s in (packed[1:], packed[:-64]+"g"*64, packed[:-64]+run[2], packed+run[0]):
            with self.assertRaises(ValueError):
                unpack(dict(hashes_hex=s))
        with self.assertRaises(ValueError):
            unpack(dict(event, hashes=run))
