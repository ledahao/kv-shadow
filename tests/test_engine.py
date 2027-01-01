"""Synthetic vLLM interfaces. These tests make no inference compatibility claim."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import manage
from kvshadow.engine import fingerprint, probe_identity, run_check, validate, verify_receipt
from kvshadow.native import probe

SOURCE = Path(__file__).resolve().parents[1]


class EngineTests(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(home.cleanup)
        self.root = Path(home.name).resolve()
        self.engine = self.root / "engine"
        self.offload = self.engine / "vllm/v1/kv_offload"
        self.offload.mkdir(parents=True)
        self.prefix = self.root / "instance"
        self.env = dict(os.environ, HOME=str(self.root), KV_SHADOW_OFFLINE="1",
                        KV_SHADOW_PYTHON=sys.executable)
        self.env.pop("KV_SHADOW_RUNTIME_ARCHIVE", None)
        self.cfg = dict(backend="cpu", vllm_python=sys.executable, vllm_root=str(self.engine))
        (self.engine/"vllm/__init__.py").write_text(
            'import os,sys\nassert os.environ["CUDA_VISIBLE_DEVICES"] == ""\n'
            'assert not sys.stdin.read()\nprint("do not forward engine logs")\n'
            '__version__ = "0.0.fixture"\n')
        (self.offload/"base.py").touch()
        (self.offload/"factory.py").write_text("""
class CPUOffloadingSpec:
    pass
class OffloadingSpecFactory:
    @staticmethod
    def get_spec_cls(cfg):
        return CPUOffloadingSpec
""")

    def cli(self, *args, fail=False, raw=b""):
        result = subprocess.run([self.prefix/"kv-shadow", *args], env=self.env, cwd=self.root,
                                input=raw, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, int(fail), result.stdout)
        self.assertFalse(result.stderr)
        reply = json.loads(result.stdout)
        self.assertEqual(reply["ok"], not fail)
        return reply

    def test_no_op_interpreter_and_invalid_receipt(self):
        stub = self.root / "noop"
        stub.write_text("#!/bin/sh\necho private-log\nexit 0\n")
        stub.chmod(0o700)
        for mode in ("cpu", "arena", "readback"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "vLLM check failed"):
                run_check(SOURCE, stub, None, "a"*64, mode)
        result = dict(schema="kv-shadow.import.v1", backend="fs", api="claim",
                      source_sha256="a"*64, source_files=76)
        self.assertEqual(validate(result, "a"*64, "fs", True), result)
        for change in (dict(api=None), dict(source_files=True), dict(extra="private"),
                       dict(backend="arena"), dict(source_sha256="b"*64)):
            with self.assertRaises(ValueError):
                validate(dict(result, **change), "a"*64, "fs", True)
        with self.assertRaises(ValueError):
            validate(result, "a"*64, "readback", False)

    def test_install_recheck_drift_and_teardown(self):
        # Exercise the real isolated child, lifecycle, factory and manifest,
        # simulating Linux resource discovery only. No model or KV allocated.
        opts = ["install", "--prefix", str(self.prefix), "--manifest",
                str(SOURCE/"examples/kv-tier.json.in"), "--cpu-mib", "8", "--vllm-python",
                sys.executable, "--vllm-root", str(self.engine)]
        expected = fingerprint(self.offload)
        self.addCleanup(os.umask, os.umask(0o077))

        def install(*extra):
            return manage.main(manage.parser().parse_args(opts+list(extra)))[1]

        with patch.object(manage.sys, "platform", "linux"), \
                patch.object(manage.sys, "path", list(sys.path)), \
                patch("kvshadow.native.memory_available", return_value=1 << 30), \
                patch.dict(os.environ, self.env):
            with self.assertRaisesRegex(ValueError, "vLLM check failed"):
                install("--vllm-sha256", "b"*64)
            self.assertFalse(self.prefix.exists())
            self.assertFalse(list(self.root.glob(".kv-stage-*")))
            installed = install()
            self.assertTrue(installed["vllm_import_checked"])
            self.assertTrue(installed["changed"])
            self.assertEqual(installed["engine_check"], dict(expected,
                schema="kv-shadow.import.v1", backend="cpu", api=None))
            self.assertFalse(install()["changed"])
            self.assertEqual(self.cli("doctor")["engine_check"], installed["engine_check"])
            (self.offload/"base.py").write_text("changed = True\n")
            self.assertTrue(self.cli("status")["installed"])
            self.assertIn("changed", self.cli("doctor", fail=True)["error"])
            self.assertFalse(install("--dry-run")["changed"])
            with self.assertRaisesRegex(ValueError, "changed"):
                install()
            self.assertTrue(self.cli("uninstall")["changed"])
        self.assertTrue((self.offload/"base.py").is_file())

    def test_import_uses_exact_tree_and_rejects_changed_spec(self):
        self.prepare_import()
        expected = fingerprint(self.offload)["source_sha256"]
        self.assertEqual(probe(self.root, dict(self.cfg, vllm_sha256=expected))["source_sha256"],
                         expected)
        (self.offload/"factory.py").write_text(
            (self.offload/"factory.py").read_text().replace("CPUOffloadingSpec", "DifferentSpec"))
        with self.assertRaises(ValueError):
            probe(self.root, self.cfg)
        (self.offload/"foreign.py").symlink_to(self.offload/"base.py")
        with self.assertRaises(ValueError):
            fingerprint(self.offload)

    def prepare_import(self):
        (self.root/"kvshadow").mkdir()
        for path in ("__init__.py", "engine.py", "wire.py", "hardware.py"):
            shutil.copyfile(SOURCE/"kvshadow"/path, self.root/"kvshadow"/path)
        (self.root/"kv-transfer.json").write_text(json.dumps(
            dict(kv_connector_extra_config=dict(spec_name="CPUOffloadingSpec"))))

    def test_import_verifies_source_instead_of_stale_bytecode(self):
        import py_compile

        self.prepare_import()
        factory = self.offload / "factory.py"
        valid = factory.read_bytes()
        changed = valid.replace(b"CPUOffloadingSpec", b"BadOffloadingSpec")
        self.assertEqual(len(valid), len(changed))
        mtime = factory.stat().st_mtime_ns
        cached = Path(py_compile.compile(str(factory), doraise=True,
                     invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP))
        original = cached.read_bytes()
        factory.write_bytes(changed)
        os.utime(factory, ns=(mtime, mtime))
        expected = fingerprint(self.offload)["source_sha256"]
        with self.assertRaisesRegex(ValueError, "vLLM check failed"):
            run_check(self.root, sys.executable, self.engine, expected, "cpu")
        self.assertEqual(cached.read_bytes(), original)
        factory.write_bytes(valid)
        self.assertEqual(run_check(self.root, sys.executable, self.engine,
                                   fingerprint(self.offload)["source_sha256"], "cpu")["backend"], "cpu")

    def test_gb10_does_not_launch_child(self):
        with patch.dict(os.environ, KV_SHADOW_HARDWARE="gb10"), \
                patch("kvshadow.engine.subprocess.run") as child:
            with self.assertRaisesRegex(ValueError, "native NVMe only"):
                run_check(SOURCE, sys.executable, self.engine, "a"*64, "readback")
            child.assert_not_called()
        subprocess.run([SOURCE/"kv-shadow", "install", "--prefix", self.prefix,
                        "--hardware", "gb10"], env=self.env, check=True, stdout=subprocess.DEVNULL)
        result = self.cli("readback", "--vllm-python", sys.executable, "--vllm-root", self.engine,
                          "--vllm-sha256", "a"*64, fail=True)
        self.assertIn("native NVMe only", result["error"])
        self.assertIsNone(self.cli("status")["engine_check"])
        self.cli("uninstall")

    def test_probe_identity_includes_plugin_package_entry(self):
        code = self.root / "kvshadow"
        shutil.copytree(SOURCE / "kvshadow", code, ignore=shutil.ignore_patterns("__pycache__"))
        entry = self.root / "kvshadow_hint" / "__init__.py"
        entry.parent.mkdir()
        original = SOURCE / "kvshadow_hint" / "__init__.py"
        entry.write_bytes(original.read_bytes())
        expected = probe_identity()
        with patch("kvshadow.engine.__file__", str(code / "engine.py")):
            self.assertEqual(probe_identity(), expected)
            entry.write_bytes(entry.read_bytes() + b"\n")
            self.assertNotEqual(probe_identity(), expected)
            entry.unlink()
            entry.symlink_to(original)
            with self.assertRaisesRegex(ValueError, "plugin entry"):
                probe_identity()

    def test_offline_comparison_rejects_partial_evidence(self):
        native = SOURCE / "docs/validation/native-109.json"
        source = native.with_name("offload-source-109-1.3.26.json")
        expected = json.loads(native.read_bytes())["source_sha256"]
        with patch("kvshadow.engine.subprocess.run") as child:
            for data in (source.read_bytes(), native.read_bytes(), b'{"ok":false,"ok":true}',
                         b'{"ok":true,"action":"readback"}', b'{}' + b' ' * 4095):
                with self.assertRaises(ValueError):
                    verify_receipt(data, native, expected)
            child.assert_not_called()

    def test_isolated_readback_and_corruption(self):
        # Build an interface fixture under a temporary import root. numpy is
        # not installed on the test host. The fixture is never packaged.
        for module, body in MODULES.items():
            target = self.offload / module
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body)
        (self.engine/"numpy.py").write_text("int64 = int\ndef arange(n, dtype): return range(n)\n")
        metrics = self.offload.parent / "metrics"
        metrics.mkdir()
        (metrics / "cache_hit_source.py").write_text(
            "from enum import StrEnum\nclass CacheHitSource(StrEnum): HOST='host'\n")
        subprocess.run([SOURCE/"kv-shadow", "install", "--prefix", self.prefix],
                       env=self.env, check=True, stdout=subprocess.DEVNULL)
        args = ["readback", "--vllm-python", sys.executable, "--vllm-root", self.engine,
                "--vllm-sha256"]
        before = list(self.prefix.iterdir())
        expected = fingerprint(self.offload)["source_sha256"]
        ok = self.cli(*args, expected)
        self.assertEqual(ok["version"], "0.0.fixture")
        self.assertTrue(ok["byte_exact"] and ok["pending_to_ready"] and ok["miss_rejected"])
        self.assertEqual(ok["restored_bytes"], 20480)
        self.assertEqual(ok["continuation_bytes"], 20480)
        self.assertEqual((ok["window_bytes"], ok["window_chunks"]), (20480, 14))
        self.assertEqual(ok["foreground_host_chunks"], 14)
        self.assertTrue(ok["cancel_released"] and ok["load_released"])
        self.assertEqual(ok["shared_chunks"], 9)
        self.assertIs(ok["peer_cancel_isolated"], True)
        self.assertEqual(ok["peer_load_orders"], 2)
        self.assertEqual(ok["peer_cancel_orders"], 2)
        self.assertEqual(ok["post_release_chunks"], 15)
        self.assertEqual(ok["plan_steps"], 2)
        self.assertIs(ok["shared_slots_stable"], True)
        fields = {k: v for k, v in ok.items() if k not in ("ok", "action")}
        for field in ("window_bytes", "window_chunks", "foreground_host_chunks",
                      "cancel_released", "load_released", "shared_chunks", "peer_cancel_isolated",
                      "peer_load_orders", "peer_cancel_orders", "post_release_chunks", "shared_slots_stable",
                      "plan_steps"):
            for bad in (None, False, float(ok[field]), ok[field]-1):
                result = dict(fields)
                if bad is None:
                    del result[field]
                else:
                    result[field] = bad
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    validate(result, expected, "readback", False)
        self.assertFalse(ok["nvme_measured"] or ok["gpu_inference"] or ok["pending_work"])
        self.assertEqual(ok["source_sha256"], expected)
        # Use a synthetic reference bound to the fixture, never claim its
        # success constitutes verification of the captured target engine.
        recorded = SOURCE / "docs/validation/native-109.json"
        reference = self.root / "reference.json"
        with patch("kvshadow.engine.subprocess.run") as child:
            with self.assertRaisesRegex(ValueError, "incompatible native"):
                run_check(SOURCE, sys.executable, self.engine, expected,
                          "readback", reference=recorded)
            child.assert_not_called()
        mock_trace = dict(json.loads(recorded.read_bytes()), node="fixture",
                          vllm=ok["version"], python=ok["python"], **fingerprint(self.offload))
        reference.write_text(json.dumps(mock_trace))
        self.assertEqual(self.cli(*args, expected, "--native-reference", reference), ok)
        verify = ["verify-readback", "--vllm-sha256", expected, "--native-reference", reference]
        raw = json.dumps(ok).encode()
        comparison = self.cli(*verify, raw=raw)
        self.assertIs(comparison["matches_reference"], True)
        self.assertFalse(comparison["origin_verified"] or comparison["engine_executed"])
        self.assertEqual(comparison["source_sha256"], expected)
        self.assertEqual(ok["probe_bundle_sha256"], probe_identity())
        self.assertEqual(comparison["probe_bundle_sha256"], probe_identity())
        old = dict(ok)
        del old["probe_bundle_sha256"]
        self.cli(*verify, raw=json.dumps(old).encode(), fail=True)
        with patch("kvshadow.engine.probe_identity", return_value="0"*64):
            with self.assertRaisesRegex(ValueError, "incomplete engine receipt"):
                verify_receipt(raw, reference, expected)
        with patch("kvshadow.engine.subprocess.run") as child:
            for change in (dict(ok=1), dict(action="other"), dict(plugin_in_target_process=1),
                           dict(version="different"), dict(python="0.1"), dict(source_files=1000),
                           dict(probe_bundle_sha256="a"*64), dict(source_sha256="a"*64), dict(extra=True)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    verify_receipt(json.dumps(dict(ok, **change)).encode(), reference, expected)
            for bad in (b'{"ok":false,' + raw[1:], raw + b" " * 4096):
                with self.assertRaises(ValueError):
                    verify_receipt(bad, reference, expected)
            child.assert_not_called()
        self.cli(*verify, raw=json.dumps(comparison).encode(), fail=True)
        self.cli(*args, expected, "--native-reference", recorded, fail=True)
        for field, value in (("vllm", "0.0.other"), ("python", "0.0.0"), ("source_files", 99),
                             ("chunk_bytes", 4096.0), ("initial_primary", "HIT"),
                             ("plugin_in_target_process", True), ("lookup", ["HIT"])):
            with self.subTest(field=field):
                reference.write_text(json.dumps(dict(mock_trace, **{field: value})))
                self.cli(*args, expected, "--native-reference", reference, fail=True)
        # The standalone benchmark must follow the same two-phase path,
        # including explicit root binding under isolated Python.
        reference.write_text(json.dumps(mock_trace))
        standalone = subprocess.run([sys.executable, "-B", "-m", "bench.native_readback",
                                     "--native-reference", reference,
                                     "--expect-sha256", expected, "--vllm-root", self.engine],
                                    cwd=SOURCE, env=self.env, capture_output=True, check=True,
                                    timeout=20)
        self.assertEqual(dict(ok=True, action="readback", **json.loads(standalone.stdout)), ok)
        self.cli(*args, "f"*64, fail=True)
        for fault in ("CORRUPT", "IGNORE_GROUP", "BAD_SLOT", "NEGATIVE_SLOT", "MISSING_FIFTH",
                      "PARTIAL_CLAIM", "DUPLICATE_CLAIM", "FOREIGN_CLAIM", "NO_LANDING",
                      "ALREADY_LANDING", "RELEASE_HIT", "RELEASE_MISS", "EARLY_MISS",
                      "EARLY_RETRY", "POSITION_ONLY", "FALSE_ACK", "BOOL_ID", "GROUP_ONLY",
                      "SECONDARY_GROUP_ONLY", "SORT_KEYS", "SUBSET_ONLY", "RECLAIM_HOT",
                      "ORPHAN_REQ", "ORPHAN_JOB", "COLD_LEAK", "COLD_EARLY_MISS",
                      "TRUNCATED_OFFLOAD_KEY", "TRUNCATED_PRIMARY", "TRUNCATED_SECONDARY",
                      "EAGER_NEXT", "ALIAS_NEXT", "OVERWRITE_OLD", "DROP_NEXT",
                      "WINDOW_MISS", "WINDOW_LEAK", "WINDOW_ALIAS", "WINDOW_OLD",
                      "FOREGROUND_MISS", "COMMIT_SHORT", "COMMIT_DEVICE", "COMMIT_UNPINNED",
                      "CANCEL_PIN", "LOAD_PIN", "LOAD_UNPINNED", "COMMIT_STALE",
                      "PEER_LEAK", "PEER_CLEAR", "PEER_SHARED", "PEER_SKIP", "PEER_OVERWRITE",
                      "LONG_CANCEL_LEAK", "LONG_CANCEL_HEAD", "CORRUPT_RELEASE",
                      "PLAN_DROPPED", "PLAN_LEAK", "PLAN_STALE",
                      "DUAL_UNPIN", "DUAL_LEAK", "DUAL_RELOCATE", "DUAL_REORDER", "DUAL_SHORT",
                      "WRONG_CAPACITY", "POST_MISS", "DROP_WINDOW", "WRONG_GROUP_SIZE",
                      "WRONG_TP", "FLOAT_TP", "MUTATE_WORLD", "WRITER_DRIFT", "READER_DRIFT",
                      "AGNOSTIC", "DISABLE_EVENTS", "WRONG_STRIDE", "RAM_ONLY", "SHARED_SPEC",
                      "SHARED_PROCESS", "WRONG_ROOT", "LINKED_FILE", "HARDLINK", "SHORT_FILE",
                      "VERSION_DRIFT", "STALE_BYTES", "REWRITE"):
            with self.subTest(fault=fault), patch.dict(self.env, {"KV_TEST_"+fault: "1"}):
                self.cli(*args, expected, fail=True)
        self.assertCountEqual(list(self.prefix.iterdir()), before)
        self.cli("uninstall")

    def test_interrupted_child_preserves_replaced_scratch(self):
        def interrupted(command, **kwargs):
            path = Path(kwargs["env"]["TMPDIR"]).resolve()
            path.rename(self.root / "moved")
            path.mkdir()
            self.addCleanup(path.rmdir)
            note = path / "operator"
            self.addCleanup(note.unlink, missing_ok=True)
            note.write_text("keep")
            paths.append(note)
            raise subprocess.TimeoutExpired(command, 90)

        paths = []
        with patch("kvshadow.engine.require_tier"), \
                patch("kvshadow.engine.subprocess.run", side_effect=interrupted):
            with self.assertRaises(ValueError):
                run_check(SOURCE, sys.executable, self.engine, "a"*64, "readback")
        self.assertEqual([p.read_text() for p in paths], ["keep"])

    def test_interrupted_child_releases_scratch_and_descriptors(self):
        paths, descriptors = [], []

        def interrupted(command, **kwargs):
            path = Path(kwargs["env"]["TMPDIR"]).resolve()
            self.assertEqual(path.parent, Path("/tmp").resolve())
            self.assertTrue(path.name.startswith("kvr-"))
            (path/"partial").write_bytes(b"fixture")
            paths.append(path)
            descriptors.extend(kwargs["pass_fds"])
            raise subprocess.TimeoutExpired(command, 90)

        with patch("kvshadow.engine.require_tier"), \
                patch("kvshadow.engine.subprocess.run", side_effect=interrupted):
            with self.assertRaises(ValueError):
                run_check(SOURCE, sys.executable, self.engine, "a"*64, "readback")
        self.assertEqual(len(paths), 1)
        self.assertFalse(paths[0].exists())
        self.assertEqual(len(descriptors), 1)
        with self.assertRaises(OSError):
            os.fstat(descriptors[0])


MODULES = {
    "base.py": """
import os
from collections import namedtuple
from types import SimpleNamespace as NS
LookupResult = NS(**{s:NS(name=s) for s in ("HIT","HIT_PENDING","MISS","RETRY")})
ScheduleEndContext = namedtuple("ScheduleEndContext", "new_req_ids preempted_req_ids live_plan_req_ids")
def ReqContext(req_id): return NS(req_id=req_id)
def make_offload_key(raw, group):
    if os.getenv("KV_TEST_TRUNCATED_OFFLOAD_KEY"): raw = raw[:16]
    return raw if os.getenv("KV_TEST_IGNORE_GROUP") else raw + bytes([group])
""",
    "config.py": """
from types import SimpleNamespace as NS
OffloadingConfig = OffloadingModelConfig = OffloadingParallelConfig = NS
OffloadingCacheConfig = OffloadingGroupConfig = NS
""",
    "tiering/base.py": """
import os
from types import SimpleNamespace as NS
ParentContext = SecondaryTierRequestContext = NS
def JobResult(job_id, success): return NS(job_id=job_id, success=success)
class SecondaryTierManager:
    def __init__(self, access_mode, spec):
        self._offloading_spec = spec
        self._primary_kv_view = NS(nbytes=(8 if os.getenv("KV_TEST_WRONG_CAPACITY") else 4) << 20)
        self.block_size_bytes = 4096
    def serve_external_requests(self, parent): pass
class ParentManager:
    def on_new_request(self, req): pass
    def on_request_finished(self, req): pass
    def lookup(self, key, req): pass
    def is_landing(self, key, req): return key in self.landing
    def claim_hits(self, keys, req, *, promote):
        assert promote
        self.landing.update(keys)
        if os.getenv("KV_TEST_PARTIAL_CLAIM"): keys = keys[:1]
        if os.getenv("KV_TEST_DUPLICATE_CLAIM"): keys = [keys[0]] * len(keys)
        if os.getenv("KV_TEST_FOREIGN_CLAIM"):
            keys = [*keys[:-1], b"unexpected"]
            self.landing.update(keys)
        if os.getenv("KV_TEST_NO_LANDING"): self.landing.discard(keys[-1])
        return NS(job=None, pending_keys=keys, missing_keys=[], rejected_keys=[])
""",
    "tiering/factory.py": """
import json
import os
from types import SimpleNamespace as NS
class SecondaryTierFactory:
    @staticmethod
    def create_secondary_tier(tier, ctx, spec):
        class Writer:
            def on_new_request(self, req): pass
            def on_request_finished(self, req): pass
            def submit_store(self, job):
                from . import spec as module
                spec.keys = job.keys
                module.in_process = job.keys
                spec.ram = bytes(ctx.kv_view.cast("B")[:len(job.keys)*4096])
                if os.getenv("KV_TEST_RAM_ONLY"): return
                spec.file.parent.mkdir(parents=True, exist_ok=True)
                spec.file.write_bytes(spec.ram[:1] if os.getenv("KV_TEST_SHORT_FILE") else spec.ram)
                if os.getenv("KV_TEST_HARDLINK"):
                    os.link(spec.file, spec.file.parent.parent / "other")
                if os.getenv("KV_TEST_LINKED_FILE"):
                    other = spec.file.rename(spec.file.parent.parent / "other")
                    spec.file.symlink_to(other)
                if not (os.getenv("KV_TEST_SHARED_SPEC") or os.getenv("KV_TEST_SHARED_PROCESS")):
                    spec.file.with_suffix(".keys").write_text(json.dumps([k.hex() for k in job.keys]))
            def get_finished_jobs(self):
                return [NS(job_id=True if os.getenv("KV_TEST_BOOL_ID") else 1,
                           success="false" if os.getenv("KV_TEST_FALSE_ACK") else True)]
            def shutdown(self):
                if os.getenv("KV_TEST_WRITER_DRIFT"): spec.config.parallel.tp_size = 1
        return Writer()
""",
    "tiering/manager.py": "from types import SimpleNamespace as TieringTransferJob\n",
    "tiering/spec.py": """
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
from .base import ParentManager
from ..base import LookupResult as L
from kvshadow_hint.agent_tier import AgentHints

class TieringOffloadingSpec:
    num_chunks = 1024
    tokens_per_hash = 256
    blocks_per_chunk = 1
    kv_bytes_per_chunk = 4096
    def __init__(self, cfg):
        self.config = cfg
        if os.getenv("KV_TEST_DROP_WINDOW"): cfg.groups[0].sliding_window_size_in_chunks = None
        if os.getenv("KV_TEST_WRONG_GROUP_SIZE"): cfg.groups[1].tokens_per_block = 512
        if os.getenv("KV_TEST_WRONG_TP"): cfg.parallel.tp_size = 1
        if os.getenv("KV_TEST_FLOAT_TP"): cfg.parallel.tp_size = 8.0
        if os.getenv("KV_TEST_AGNOSTIC"): cfg.parallel.is_parallelism_agnostic = True
        if os.getenv("KV_TEST_DISABLE_EVENTS"): cfg.enable_kv_cache_events = False
        if os.getenv("KV_TEST_WRONG_STRIDE"): cfg.worker_kv_bytes_per_block = 1024
        self.tier = cfg.extra_config["secondary_tiers"][-1]
        root = Path(cfg.extra_config["secondary_tiers"][0]["root_dir"])
        self.file = (root.parent if os.getenv("KV_TEST_WRONG_ROOT") else root) / "fixture.blocks"
    def get_manager(self, offloading_parent):
        return Manager(self)

class Manager(ParentManager):
    def on_request_finished(self, req):
        if req.req_id == "foreground-deferred":
            self.pinned.clear()
        if req.req_id == "foreground-cancel" and not os.getenv("KV_TEST_CANCEL_PIN"):
            self.pinned.clear()
        if req.req_id == "foreground-peer":
            if os.getenv("KV_TEST_LONG_CANCEL_LEAK") and len(self.peer) == 14: return
            if os.getenv("KV_TEST_PEER_CLEAR"): self.pinned.clear()
            elif os.getenv("KV_TEST_PEER_SHARED"): self.pinned.difference_update(self.peer)
            elif not os.getenv("KV_TEST_PEER_LEAK"): self.pinned.difference_update(self.peer - self.held)
            if os.getenv("KV_TEST_LONG_CANCEL_HEAD") and len(self.peer) == 14:
                self.pinned.discard(self.spec.keys[0])
            if os.getenv("KV_TEST_PEER_OVERWRITE"):
                self.view = memoryview(bytearray(self.view))
                self.view[4096] ^= 1
        if os.getenv("KV_TEST_ORPHAN_REQ"): self._req_state = {req.req_id: req}
        if os.getenv("KV_TEST_ORPHAN_JOB"): self._jobs = {999: req}
        if ((os.getenv("KV_TEST_RELEASE_HIT") and req.req_id == "kvshadow-"+"b"*64)
                or (os.getenv("KV_TEST_RELEASE_MISS") and req.req_id == "kvshadow-"+"d"*64)):
            raise RuntimeError("simulated unfinished native request")

    def __init__(self, spec):
        self.spec = spec
        self.pinned = set()
        self.deferred = False
        assert spec.config.extra_config["secondary_tiers"][0]["access_mode"] == "read"
        if os.getenv("KV_TEST_VERSION_DRIFT"):
            import vllm
            vllm.__version__ = "0.0.other"
        if os.getenv("KV_TEST_SHARED_PROCESS"):
            spec.keys = in_process
        elif not (os.getenv("KV_TEST_SHARED_SPEC") or os.getenv("KV_TEST_RAM_ONLY")):
            spec.keys = list(map(bytes.fromhex, json.loads(spec.file.with_suffix(".keys").read_text())))
        args = dict(spec.tier)
        del args["type"],args["module_path"]
        self.hook = AgentHints(spec=spec, **args)
        self.secondary_tiers = [self.hook]
        self.primary_tier = self
        self.landing = set()
        self.resident = set()
        self.retried = set()
        self.view = None
    def lookup(self, key, req):
        if req.req_id == "foreground-load" and os.getenv("KV_TEST_FOREGROUND_MISS"):
            return L.MISS
        if os.getenv("KV_TEST_WINDOW_MISS") and req.req_id == "kvshadow-"+"7"*64 and key[-1] == 2:
            return L.MISS
        if os.getenv("KV_TEST_WINDOW_LEAK") and req.req_id == "window-missing" and key[-1] == 1:
            return L.HIT
        if os.getenv("KV_TEST_WINDOW_OLD") and req.req_id == "window-all" and key == self.spec.keys[0]:
            return L.MISS
        if (self.view is not None and key not in self.spec.keys
                and any(other[:-2] == key[:-2] and other[-1] == key[-1] for other in self.spec.keys)
                and os.getenv("KV_TEST_TRUNCATED_" +
                              ("SECONDARY" if req.req_id.startswith("kvshadow-") else "PRIMARY"))):
            return L.HIT
        if req.req_id == "kvshadow-"+"e"*64:
            if os.getenv("KV_TEST_COLD_EARLY_MISS") and key[-1] == 2: return L.MISS
            if key not in self.spec.keys and key not in self.retried:
                self.retried.add(key)
                return L.RETRY
            return L.HIT_PENDING if key in self.spec.keys else L.MISS
        if os.getenv("KV_TEST_COLD_LEAK") and req.req_id == "after-cold-miss" and key[-1] == 2:
            return L.HIT
        if (os.getenv("KV_TEST_RECLAIM_HOT") and self.view is not None and
                req.req_id == "kvshadow-"+"c"*64 and not getattr(self, "reclaimed", False)):
            self.reclaimed = True
            self.landing.discard(key)
            return L.HIT_PENDING
        if os.getenv("KV_TEST_POST_MISS") and req.req_id.startswith("after-miss-"): return L.MISS
        if os.getenv("KV_TEST_GROUP_ONLY") and self.view is not None and key[-1] == 2:
            return L.HIT
        if (os.getenv("KV_TEST_SECONDARY_GROUP_ONLY") and self.view is not None
                and req.req_id.startswith("kvshadow-") and key[-1] == 2):
            return L.HIT
        if req.req_id == "kvshadow-"+"d"*64 and key[-1] == 0:
            if os.getenv("KV_TEST_EARLY_MISS"): return L.MISS
            if os.getenv("KV_TEST_EARLY_RETRY"): return L.RETRY
        if os.getenv("KV_TEST_ALREADY_LANDING") and req.req_id.startswith("kvshadow-") and key[-1] == 4:
            self.landing.add(key)
        if os.getenv("KV_TEST_MISSING_FIFTH") and self.view is not None and key[-1] == 4:
            return L.HIT
        if key not in self.spec.keys: return L.MISS
        if key in self.resident: return L.HIT
        if not req.req_id.startswith("kvshadow-"): return L.MISS
        if req.req_id.startswith("kvshadow-") and key not in self.retried:
            self.retried.add(key)
            return L.RETRY
        return L.MISS if req.req_id in ("before", "after-cold-miss") else L.HIT_PENDING
    def is_evictable(self, key):
        return key not in self.pinned if key in self.resident else None
    def commit_hits(self, keys, req):
        from vllm.v1.metrics.cache_hit_source import CacheHitSource
        if req.req_id in ("foreground-peer", "foreground-peer-load"):
            self.held, self.peer = set(self.pinned), set(keys)
            if os.getenv("KV_TEST_PEER_SKIP"): return dict.fromkeys(keys, CacheHitSource.HOST)
        self.pinned.update(keys)
        if os.getenv("KV_TEST_COMMIT_UNPINNED"): self.pinned.clear()
        if os.getenv("KV_TEST_COMMIT_STALE"): self.pinned.add(self.spec.keys[0])
        result = dict.fromkeys(keys, CacheHitSource.HOST)
        if os.getenv("KV_TEST_COMMIT_DEVICE"): result[keys[0]] = "device"
        if os.getenv("KV_TEST_COMMIT_SHORT"): result.pop(keys[-1])
        return result
    def prepare_load(self, keys, req):
        if req.req_id == "foreground-peer-load":
            slots = [self.spec.keys.index(k) for k in keys]
            if os.getenv("KV_TEST_DUAL_RELOCATE"):
                # A second copy with the correct bytes still violates
                # the native one-pinned-slot-per-key contract.
                pos = next(i for i, k in enumerate(keys) if k in self.held)
                start = slots[pos] * 4096
                slots[pos] = len(self.view) // 4096
                self.view = memoryview(bytes(self.view) + bytes(self.view[start:start+4096]))
            if os.getenv("KV_TEST_DUAL_REORDER"): slots.reverse()
            return NS(chunk_ids=slots)
        if req.req_id == "foreground-load" and os.getenv("KV_TEST_LOAD_UNPINNED"):
            self.pinned.clear()
        if os.getenv("KV_TEST_WINDOW_ALIAS") and len(keys) == 14:
            return NS(chunk_ids=[self.spec.keys.index(k) % 10 for k in keys])
        if os.getenv("KV_TEST_ALIAS_NEXT"):
            return NS(chunk_ids=[self.spec.keys.index(k) % 5 for k in keys])
        if os.getenv("KV_TEST_BAD_SLOT"): return NS(chunk_ids=[i+.5 for i in range(len(keys))])
        if os.getenv("KV_TEST_NEGATIVE_SLOT"): return NS(chunk_ids=range(-len(keys)-1, -1))
        if os.getenv("KV_TEST_POSITION_ONLY"): return NS(chunk_ids=range(len(keys)))
        if os.getenv("KV_TEST_SORT_KEYS"):
            keys.sort(key=self.spec.keys.index)
        if os.getenv("KV_TEST_SUBSET_ONLY") and 1 < len(keys) < len(self.spec.keys):
            return NS(chunk_ids=range(len(keys)))
        return NS(chunk_ids=[self.spec.keys.index(k) for k in keys])
    def complete_load(self, keys, req):
        if os.getenv("KV_TEST_CORRUPT_RELEASE") and req.req_id == "foreground-short":
            self.view = memoryview(bytearray(self.view))
            self.view[-1] ^= 1
        if req.req_id == "foreground-peer-load":
            if os.getenv("KV_TEST_DUAL_LEAK"): return
            if os.getenv("KV_TEST_DUAL_UNPIN") or (os.getenv("KV_TEST_DUAL_SHORT") and len(keys) == 14):
                self.pinned.clear()
            else:
                self.pinned.difference_update(set(keys) - self.held)
            return
        if not os.getenv("KV_TEST_LOAD_PIN"): self.pinned.difference_update(keys)
    def get_kv_memoryview(self): return self.view
    def on_schedule_end(self, step):
        if "foreground-deferred" in step.live_plan_req_ids:
            self.deferred = True
            if os.getenv("KV_TEST_PLAN_DROPPED"): self.pinned.clear()
            if os.getenv("KV_TEST_PLAN_STALE"): self.pinned.add(self.spec.keys[0])
        elif self.deferred:
            self.deferred = False
            if not os.getenv("KV_TEST_PLAN_LEAK"): self.pinned.clear()
        if os.getenv("KV_TEST_MUTATE_WORLD"): self.spec.config.parallel.world_size = 1
        if self.landing:
            self.resident.update(self.landing)
            if os.getenv("KV_TEST_EAGER_NEXT"):
                self.resident.update(self.spec.keys)
            if os.getenv("KV_TEST_DROP_NEXT"):
                self.resident.discard(self.spec.keys[9])
            data = self.spec.ram if os.getenv("KV_TEST_RAM_ONLY") else self.spec.file.read_bytes()
            if os.getenv("KV_TEST_OVERWRITE_OLD") and len(self.resident) > 5:
                data = data[5*4096:] * 2
            if os.getenv("KV_TEST_STALE_BYTES"):
                import hashlib
                data = b"".join(hashlib.shake_256(f"kv-shadow/group/{i}".encode()).digest(4096)
                                for i in range(5))
            if os.getenv("KV_TEST_CORRUPT"): data = data[::-1]
            if os.getenv("KV_TEST_NEGATIVE_SLOT"): data += bytes(4096)
            self.view = memoryview(data)
        self.hook.serve_external_requests(self)
    def has_pending_work(self): return self.hook.has_pending_work()
    def shutdown(self):
        self.hook.shutdown()
        if os.getenv("KV_TEST_REWRITE"): self.spec.file.unlink()
        if os.getenv("KV_TEST_READER_DRIFT"): self.spec.config.parallel.data_parallel_index = 1
""",
}
