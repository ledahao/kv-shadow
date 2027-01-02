"""Replay the observed five-group split-claim lifecycle on a local socket."""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from bench.native_readback import fingerprint, verify, verify_hook
from kvshadow.engine import native_reference
from kvshadow.hints import Channel, Inbox
from kvshadow.layout import Layout


class ReadbackTests(unittest.TestCase):
    def test_no_gb10_cpu_fixtures(self):
        from bench.source_readback import measure
        from bench.source_events import measure as measure_events

        with patch.dict(os.environ, KV_SHADOW_HARDWARE="gb10"):
            with self.assertRaisesRegex(ValueError, "NVMe"):
                verify()
            with self.assertRaisesRegex(ValueError, "NVMe"):
                measure(Path("unused"))
            with self.assertRaisesRegex(ValueError, "NVMe"):
                measure_events(Path("unused"))

    def test_native_event_report_is_not_a_readback_receipt(self):
        from bench.source_readback import SUPPORT_DIGEST
        from kvshadow.source_check import compare_source, DIGEST

        docs = Path(__file__).resolve().parents[1] / "docs/validation"
        raw = (docs / "offload-events-109-1.3.35.json").read_bytes()
        report = json.loads(raw)
        self.assertEqual(report["schema"], "kv-shadow.offload-events.v1")
        self.assertEqual(report["source_sha256"], DIGEST)
        self.assertEqual(report["support_sha256"], SUPPORT_DIGEST)
        self.assertEqual((report["groups"], report["keys"], report["matched_tokens"]), (5, 15, 768))
        for field in ("target_image_tested", "origin_verified", "gpu_inference", "nvme_measured"):
            self.assertIs(report[field], False)
        for field in ("incomplete_groups_rejected", "missing_position_rejected",
                      "wrong_request_rejected", "conflicting_width_rejected"):
            self.assertIs(report[field], True)
        with self.assertRaises(ValueError):
            compare_source(raw, docs / "native-109.json")

    def test_source_check_rejects_different_tree_before_import(self):
        from bench.source_readback import OFFLOAD, measure

        with tempfile.TemporaryDirectory() as home:
            root = Path(home)
            (root / OFFLOAD).mkdir(parents=True)
            (root / OFFLOAD / "base.py").write_text("raise RuntimeError('unexpected import')")
            with patch("bench.source_readback.require_tier"), patch("bench.source_readback.run_check") as child:
                with self.assertRaisesRegex(ValueError, "unexpected 109"):
                    measure(root)
                child.assert_not_called()

    def test_109_source_result_is_not_an_engine_receipt(self):
        from bench.source_readback import DIGEST, OFFLOAD, SUPPORT, UPSTREAM
        from kvshadow.engine import validate

        docs = Path(__file__).resolve().parents[1] / "docs/validation"
        path = docs / "offload-source-109-1.3.16.json"
        result = json.loads(path.read_bytes())
        ref = native_reference(docs / "native-109.json", DIGEST)
        self.assertEqual(result["schema"], "kv-shadow.offload-source.v1")
        self.assertEqual(result["upstream"], UPSTREAM)
        for field in ("source_sha256", "source_files"):
            self.assertEqual(result[field], ref[field])
        self.assertEqual(result["adapted_modules"], sorted(SUPPORT))
        self.assertFalse(any(Path(k).is_relative_to(OFFLOAD) for k in SUPPORT))
        self.assertEqual((result["api"], result["groups"], result["restored_bytes"]),
                         ("claim", 5, 20480))
        for key in ("byte_exact", "pending_to_ready", "miss_rejected", "initially_empty",
                    "plugin_in_source_test"):
            self.assertIs(result[key], True)
        for key in ("target_image_tested", "gpu_inference", "nvme_measured", "pending_work"):
            self.assertIs(result[key], False)
        with self.assertRaises(ValueError):
            native_reference(path, DIGEST)
        with self.assertRaises(ValueError):
            validate(result, DIGEST, "readback", False)

    def test_offline_source_comparison_is_bounded_and_distinct_from_target(self):
        from kvshadow.engine import verify_receipt
        from kvshadow.source_check import compare_source, DIGEST

        docs = Path(__file__).resolve().parents[1] / "docs/validation"
        native = docs / "native-109.json"
        raw = (docs / "offload-source-109-1.3.30.json").read_bytes()
        report = json.loads(raw)
        with patch("kvshadow.engine.subprocess.run") as run:
            result = compare_source(raw, native)
            self.assertTrue(result["source_matches_reference"])
            self.assertEqual(result["plan_steps"], 2)
            self.assertNotIn("matches_reference", result)
            for field in ("target_image_tested", "engine_executed", "origin_verified",
                          "gpu_inference", "nvme_measured"):
                self.assertIs(result[field], False)
            for invalid in (native.read_bytes(), (docs / "offload-source-109-1.3.29.json").read_bytes(),
                            b'{"plan_steps":2,' + raw[1:], raw + b" "*4096, json.dumps(result).encode()):
                with self.assertRaises(ValueError):
                    compare_source(invalid, native)
            with self.assertRaises(ValueError):
                verify_receipt(raw, native, DIGEST)
            for field, value in (("plan_steps", 2.0), ("plan_steps", 1), ("adapted_modules", []),
                                 ("source_files", 75), ("source_sha256", "b"*64), ("byte_exact", 1),
                                 ("target_image_tested", True), ("plugin_in_target_process", True),
                                 ("probe_bundle_sha256", "0"*64), ("probe_sha256", "1"*64),
                                 ("upstream", "2"*40), ("nvme_measured", True), ("extra", None)):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    compare_source(json.dumps(dict(report, **{field: value})).encode(), native)
            with tempfile.TemporaryDirectory() as tmp:
                file = Path(tmp) / "reference"
                os.mkfifo(file)
                with self.assertRaisesRegex(ValueError, "regular JSON"):
                    compare_source(raw, file)
                with self.assertRaisesRegex(ValueError, "regular JSON"):
                    native_reference(file, DIGEST)
                file.unlink()
                original = json.loads(native.read_bytes())
                file.write_text(json.dumps(original, sort_keys=True))
                self.assertEqual(compare_source(raw, file), result)
                for field in ("node", "filesystem", "plugin_test", "vllm", "python",
                              "origin_verified", "target_image_tested", "engine_executed"):
                    file.write_text(json.dumps(dict(original, **{field: True if field not in original else "other"})))
                    with self.subTest(field=field), self.assertRaises(ValueError):
                        compare_source(raw, file)
            run.assert_not_called()

    def test_source_staging_rejects_same_name_adapter_drift_before_import(self):
        import hashlib
        from bench import source_readback as source

        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp).resolve()
            source.verify_support()
            for table, key in ((source.SUPPORT, "torch.py"), (source.EXTERNAL, "vllm/utils/math_utils.py")):
                with patch.dict(table, {key: table[key]+"x"}), self.assertRaisesRegex(
                        ValueError, "source adapters changed"):
                    source.prepare(root, root / "out")
            self.assertFalse((root / "out").exists())
            # Use a small synthetic staging tree, never an installed engine.
            with patch.dict(source.EXTERNAL, {k: hashlib.sha256(b"aux").hexdigest()
                                              for k in source.EXTERNAL}):
                hashes = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in source.SUPPORT.items()}
                manifest = json.dumps(hashes | source.EXTERNAL, sort_keys=True, separators=(",", ":"))
                for path in hashes.keys() | source.EXTERNAL.keys():
                    p = root / path
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(source.SUPPORT.get(path, "aux"))
                with patch.object(source, "SUPPORT_DIGEST", hashlib.sha256(manifest.encode()).hexdigest()):
                    source.verify_support(root)
                    for name in ("torch.py", "vllm/utils/math_utils.py"):
                        p = root / name
                        original = p.read_bytes()
                        p.write_bytes(original+b"# drift")
                        with self.assertRaisesRegex(ValueError, "staged source adapter changed"):
                            source.verify_support(root)
                        p.write_bytes(original)

    def test_source_staging_requires_the_same_109_reference_as_verification(self):
        from bench import source_readback as source

        relative = "docs/validation/native-109.json"
        original = json.loads((source.PROJECT / relative).read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / relative
            reference.parent.mkdir(parents=True)
            (root / source.OFFLOAD).mkdir(parents=True)
            with patch.object(source, "PROJECT", root), patch.object(source, "fingerprint") as fingerprint:
                for change in (dict(node="107"), dict(python="3.14.4"), dict(target_image_tested=True)):
                    reference.write_text(json.dumps(dict(original, **change)))
                    with self.subTest(change=change), self.assertRaisesRegex(ValueError, "wrong native reference"):
                        source.prepare(root, root / "out")
                fingerprint.assert_not_called()
                self.assertFalse((root / "out").exists())

    def test_source_report_rejects_a_replaced_probe(self):
        from bench import source_readback as source

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe = root / "kvshadow/readback.py"
            probe.parent.mkdir()
            probe.write_text("# original")

            def replace(*args):
                probe.write_text("# changed")
                return dict(version="source-test." + source.UPSTREAM[:12])

            with (patch.object(source, "PROJECT", root), patch.object(source, "require_tier"),
                  patch.object(source, "prepare"), patch.object(source, "run_check", side_effect=replace)):
                with self.assertRaisesRegex(ValueError, "wrong source harness"):
                    source.measure(root)

    def test_source_report_cannot_switch_plugin_during_readback(self):
        from bench import source_readback as source

        result = dict(version="source-test." + source.UPSTREAM[:12], probe_bundle_sha256="a"*64)
        with (patch.object(source, "require_tier"), patch.object(source, "prepare"),
              patch.object(source, "probe_identity", side_effect=["a"*64, "b"*64]),
              patch.object(source, "run_check", return_value=result)):
            with self.assertRaisesRegex(ValueError, "wrong source harness"):
                source.measure(Path("unused"))

    def test_fingerprint_tracks_nested_engine_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"tiering").mkdir()
            module = folder/"tiering"/"manager.py"
            module.write_text("x = 1")
            initial = fingerprint(folder)
            self.assertEqual(initial["source_files"], 1)
            module.write_text("x = 2")
            self.assertNotEqual(fingerprint(folder), initial)

    def test_agent_extension_split_claim_and_layout_binding(self):
        """Actual plugin + synthetic engine surfaces. No vLLM or KV allocation."""
        class Tier:
            def __init__(self, access_mode):
                self._offloading_spec = spec
                self._primary_kv_view = NS(nbytes=4 << 20)
                self.block_size_bytes = 4096

            def serve_external_requests(self, parent):
                raise NotImplementedError

        class Parent:
            def on_new_request(self, req):
                self.active = req

            def on_request_finished(self, req):
                self.done = req

            def lookup(self, key, req):
                return NS(name=self.state)

            def claim_hits(self, keys, req, *, promote):
                self.claims.append((keys, promote))
                return NS(job=None, pending_keys=keys, missing_keys=[], rejected_keys=[])

            def is_landing(self, key, req):
                return bool(self.claims)

        groups = [NS(group_id=i, tokens_per_block=256, sliding_window_size_in_chunks=2 if not i else None)
                  for i in range(5)]
        spec = NS(blocks_per_chunk=1, tokens_per_hash=256, kv_bytes_per_chunk=4096, num_chunks=1024,
                  config=NS(groups=groups))
        base = NS(ReqContext=lambda req_id: NS(req_id=req_id), LookupResult=NS(MISS="MISS"),
                  make_offload_key=lambda raw, group: (group, raw))
        tier = NS(ParentManager=Parent, SecondaryTierManager=Tier, SecondaryTierRequestContext=NS,
                  JobResult=lambda job_id, success: NS(job_id=job_id, success=success))
        with patch.dict(sys.modules, {"vllm.v1.kv_offload.base": base,
                                      "vllm.v1.kv_offload.tiering.base": tier}), \
                tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            import kvshadow_hint
            # Import the external plugin by its configured name, without leaving
            # synthetic engine bindings in the parent package after the test.
            with patch.dict(vars(kvshadow_hint)):
                sys.modules.pop("kvshadow_hint.agent_tier", None)
                from kvshadow_hint.agent_tier import AgentHints
                root = Path(tmp).resolve()
                generation = "a"*64
                invalid = AgentHints(root, generation, access_mode="read", protocol=2.0)
                self.assertTrue(invalid.disabled)
                invalid.shutdown()
                self.assertFalse(list(root.iterdir()))
                hook = AgentHints(root, generation, access_mode="read", protocol=2)
                try:
                    profile = json.loads((root/"layout.json").read_bytes())
                    verify_hook(hook, profile, spec, generation)
                    for field, value in (("generation", "b"*64), ("layout_id", "c"*64),
                                         ("groups", []), ("block_bytes", 128),
                                         ("protocol", 2.0), ("cpu_mib", 4.0)):
                        with self.assertRaises(RuntimeError):
                            verify_hook(hook, dict(profile, **{field: value}), spec, generation)
                    with self.assertRaises(RuntimeError):
                        hook.submit_store(None)
                    parent = Parent()
                    parent.claims = []
                    chunks = [[i, f"{i+1:064x}"] for i in range(5)]
                    client = Channel(root)
                    try:
                        self.assertTrue(client.submit(generation, "d"*64, dict(
                            layout=profile["layout_id"], chunks=chunks), time.monotonic()+2))
                        for parent.state in ("RETRY", "HIT_PENDING", "HIT_PENDING", "HIT"):
                            hook.serve_external_requests(parent)
                            self.assertFalse(hook.disabled)
                            if parent.state != "HIT":
                                self.assertTrue(hook.has_pending_work())
                                self.assertFalse(list(client.receipts()))
                        receipt, = client.receipts()
                        self.assertEqual(receipt[::2], ["d"*64, True])
                        self.assertEqual(parent.claims, [([(g, bytes.fromhex(h)) for g,h in chunks], True)])
                        self.assertIs(parent.active, parent.done)
                        self.assertFalse(hook.has_pending_work())
                        self.assertFalse(hook.get_finished_jobs())
                    finally:
                        client.close()
                finally:
                    hook.shutdown()
                self.assertFalse(list(root.iterdir()))
                for action in ("edit", "link"):
                    with self.subTest(action=action):
                        hook = AgentHints(root, generation, access_mode="read", protocol=2)
                        path = root / "layout.json"
                        if action == "edit":
                            path.write_bytes(b"operator notes")
                        else:
                            (root / "copy").hardlink_to(path)
                        expected = path.read_bytes()
                        hook.shutdown()
                        self.assertEqual(path.read_bytes(), expected)
                        self.assertFalse((root / "prefetch.sock").exists())
                        path.unlink()

    def test_claim_trace(self):
        # Replay the aggregate transitions captured in the native-only check.
        # The keys are synthetic. No plugin or GPU ran in that captured process.
        path = Path(__file__).resolve().parents[1] / "docs/validation/native-109.json"
        trace = json.loads(path.read_bytes())
        self.assertEqual(native_reference(path, trace["source_sha256"]),
                         dict(version="0.35.0", python="3.14.11", source_files=76,
                              source_sha256=trace["source_sha256"]))
        self.assertEqual(trace["schema"], "kv-shadow.native-check.v1")
        self.assertEqual(trace["source_sha256"],
                         "59f63ebd7c600a6c290afb14f70b7797608c63451ee2155577fe82697241442f")
        self.assertTrue(trace["live_tree_matches_test"])
        self.assertFalse(trace["plugin_in_target_process"] or trace["gpu_inference"]
                         or trace["nvme_measured"])
        self.assertEqual(trace["initial_primary"], "MISS")
        self.assertEqual(trace["lookup"], ["RETRY", "HIT_PENDING", "HIT"])
        self.assertEqual(trace["absent_key"], "MISS")
        self.assertEqual(trace["groups"], 5)
        self.assertEqual(trace["claim"], dict(pending=5, landing=5, missing=0, rejected=0))
        self.assertEqual(trace["restored_bytes"], trace["chunk_bytes"] * trace["byte_exact"])
        self.assertEqual(trace["byte_exact"], trace["groups"])
        temp = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(temp.cleanup)
        path = Path(temp.name).resolve()
        layout = Layout(256, [dict(id=i, tokens=256, window=2 if i == 0 else None)
                              for i in range(5)])
        inbox = Inbox(path, "a"*64, trace["cpu_pool_mib"] << 20, trace["chunk_bytes"], layout)
        client = Channel(path)
        self.addCleanup(inbox.close)
        self.addCleanup(client.close)
        chunks = [[i, "c"*64] for i in range(trace["groups"])]
        expected = [(g, bytes.fromhex(h)) for g, h in chunks]
        claims = []
        started, finished = [], []

        def claim(keys, ctx, *, promote):
            claims.append((keys, promote))
            return NS(job=None, pending_keys=keys, missing_keys=[], rejected_keys=[])

        retry, waiting, loaded = trace["lookup"]
        state = retry
        parent = NS(on_new_request=started.append, on_request_finished=finished.append,
                    lookup=lambda key, ctx: NS(name=state), claim_hits=claim,
                    is_landing=lambda key, ctx: bool(claims) and key in claims[0][0])
        def poll():
            inbox.poll(parent, NS, lambda raw, gid: (gid, raw), NS)

        def submit(ticket, records):
            message = dict(layout=layout.signature, chunks=records)
            self.assertTrue(client.submit("a"*64, ticket, message, time.monotonic()+2))

        submit("b"*64, chunks)
        poll()
        self.assertFalse(claims)
        state = waiting
        poll()
        self.assertEqual(claims, [(expected, True)])
        self.assertEqual(len(inbox.claimed), trace["claim"]["pending"])
        self.assertEqual(len(inbox.claimed), trace["claim"]["landing"])
        self.assertFalse(list(client.receipts()))
        state = loaded
        poll()
        receipt, = client.receipts()
        self.assertEqual(receipt[0], "b"*64)
        self.assertIs(receipt[2], True)
        self.assertEqual(inbox.pending(), trace["pending_work"])
        inbox.next_at = 0
        submit("d"*64, [[3, (b"x"*32).hex()]])
        state = trace["absent_key"]
        poll()
        self.assertFalse(list(client.receipts()))
        self.assertEqual(inbox.stats["miss"], 1)
        self.assertEqual(started, finished)
        self.assertEqual(len(finished), 2)
        self.assertEqual(int(inbox.active is not None), trace["requests_left"])
        self.assertEqual(len(inbox.finished()), trace["jobs_left"])

        def fail_release(ctx):
            raise RuntimeError("release failed")

        inbox.next_at = 0
        parent.on_request_finished = fail_release
        state = loaded
        submit("e"*64, chunks)
        with self.assertRaisesRegex(RuntimeError, "release failed"):
            poll()
        self.assertFalse(list(client.receipts()))
        self.assertEqual(inbox.stats["ready"], 1)
