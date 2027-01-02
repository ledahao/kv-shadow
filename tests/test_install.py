"""Local lifecycle tests. No production traffic, system units, or real platform changes."""
import fcntl
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
ASSET = REPO / "examples/nexus-asset.example.json.in"
LOG = REPO / "examples/synthetic.txt"
TIER = REPO / "examples/kv-tier.json.in"


class Lifecycle(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.root = self.home / ".kv-shadow"
        self.env = dict(os.environ, HOME=str(self.home), KV_SHADOW_OFFLINE="1",
                        KV_SHADOW_PYTHON=sys.executable, TMPDIR=str(self.home))
        self.env.pop("KV_SHADOW_RUNTIME_ARCHIVE", None)

    def call(self, *params, fail=False, installed=False, script="kv-shadow"):
        command = (self.root if installed else REPO) / script
        proc = subprocess.run([command, *map(str, params)], env=self.env, cwd=self.home,
                              text=True, capture_output=True, timeout=60)
        self.assertEqual(proc.returncode, int(fail), proc.stdout + proc.stderr)
        outcome = json.loads(proc.stdout)
        self.assertEqual(outcome["ok"], not fail)
        return outcome

    def test_metrics_child_does_not_inherit_nexus_input(self):
        import manage
        with patch.object(manage.subprocess, "run") as child:
            manage.run_module(REPO, sys.executable, "p0", [], self.home)
        self.assertIs(child.call_args.kwargs["stdin"], subprocess.DEVNULL)

    def test_edited_staged_feed_is_neither_published_nor_deleted(self):
        import manage
        self.call("install", "--native", "off", "--log", LOG, "--asset", ASSET)
        self.call("sample")
        d = manage.metadata(self.root)
        collect = manage.collect_sample
        run = self.root / "run"
        before = {n: manage.output_stamp(run / n) for n in ("feed.json", "summary.json")}
        for action in ("edit", "replace"):
            def edit(root, config, stage, created):
                result = collect(root, config, stage, created)
                feed = stage / "feed.json"
                if action == "edit":
                    feed.write_text("operator")
                else:
                    replacement = self.home / "copy"
                    replacement.write_bytes(feed.read_bytes())
                    replacement.replace(feed)
                observed.append(manage.output_stamp(feed))
                return result

            observed = []
            with self.subTest(action=action), patch.object(manage, "collect_sample", side_effect=edit):
                with self.assertRaisesRegex(ValueError, "stag"):
                    manage.sample(self.root, d)
                self.assertEqual(before, {n: manage.output_stamp(run / n) for n in before})
                stage, = run.glob(".kv-poll-*")
                self.call("uninstall", fail=True)
                self.assertEqual(manage.output_stamp(stage / "feed.json"), observed[0])
                stage.rename(self.home / action)
        self.call("uninstall")

    def test_standalone_spark_nexus_and_repeated_teardown(self):
        params = ("--native", "off", "--log", LOG, "--asset", ASSET)
        self.assertFalse(self.call("install", *params, "--dry-run")["changed"])
        self.assertEqual(list(self.home.iterdir()), [])
        self.assertTrue(self.call(*params, script="install.sh")["changed"])
        self.assertFalse(self.call("install", *params)["changed"])
        self.call("install", "--port", 9021, fail=True)
        self.assertEqual(self.root.stat().st_mode & 0o777, 0o700)
        result = self.call("doctor", installed=True)
        self.assertEqual((result["hardware"], result["kv_policy"]), ("gb10", "native_nvme_only"))
        self.assertFalse(result["inference_modified"])
        self.assertEqual(self.call("sample", installed=True)["disk_evidence"], "none")
        report = json.loads(Path(result["cold_report"]).read_text())
        self.assertIsNone(report["Cold"]["CapacityGiB"])
        self.assertIsNone(report["nvme_verified"])
        feed = json.loads(Path(result["feed"]).read_text())
        self.assertEqual(feed["schema"], "ardelva.kv.v1")
        self.assertEqual(feed["asset"], json.loads(ASSET.read_text()))
        self.assertTrue(self.call("uninstall", "--dry-run")["installed"])
        self.assertTrue(self.call(installed=True, script="unstall.sh")["changed"])
        self.assertFalse(self.call(script="uninstall.sh")["changed"])
        self.assertEqual(list(self.home.iterdir()), [])

    def test_gb10_policy_rejects_tier_before_install(self):
        opts = ("--manifest", TIER, "--cpu-mib", 8, "--disk-mib", 4)
        for flags in (("--hardware", "gb10"), ("--log", LOG, "--asset", ASSET)):
            for args in (opts, ("--disk-mib", 4), ("--cpu-mib", 1),
                         ("--vllm-python", sys.executable), ("--manifest", TIER)):
                with self.subTest(flags=flags, args=args):
                    error = self.call("install", *flags, *args, fail=True)["error"]
                    self.assertIn("native NVMe only", error)
                    self.assertEqual(list(self.home.iterdir()), [])
        self.call("install", "--hardware", "gb10", "--native", "required", fail=True)
        for flags in ((), ("--dry-run",)):
            self.call("install", "--hardware", "gb10", "--wire-scan", "required", *flags, fail=True)
        installed = self.call("install", "--hardware", "gb10", "--wire-scan", "auto")
        self.assertEqual(installed["native"], [])
        self.assertFalse((self.root / "kvshadow/wire_scan.so").exists())
        self.call("uninstall", installed=True)
        manifest = self.home / "tier"
        manifest.write_text(json.dumps(dict(json.loads(TIER.read_text()), hardware_profile="4xGB10")))
        result = self.call("install", "--dry-run", "--manifest", manifest, *opts[2:], fail=True)
        self.assertIn("native NVMe only", result["error"])
        self.assertEqual(list(self.home.iterdir()), [manifest])

    def test_wire_scan_compiler_missing(self):
        import manage

        with patch.object(manage.shutil, "which", return_value=None):
            self.assertEqual(manage.build_scanner(self.home, "auto"), [])
            with self.assertRaisesRegex(ValueError, "C11"):
                manage.build_scanner(self.home, "required")
        self.assertFalse(list(self.home.iterdir()))

    def test_compiler_never_overwrites_or_cleans_a_foreign_destination(self):
        import manage
        module = self.home / "kvshadow"
        (module / "nvme").mkdir(parents=True)
        (module / "prefix.so").write_bytes(b"operator")
        (module / "nvme/reader.so").symlink_to("missing")
        target = module / "wire_scan.so"
        target.write_bytes(b"notes")
        for tool in (None, "cc"):
            with patch.object(manage.sys, "platform", "linux"), \
                 patch.object(manage.shutil, "which", return_value=tool), \
                 patch.object(manage.subprocess, "run") as run:
                self.assertEqual(manage.build_scanner(self.home, "auto"), [])
                self.assertEqual(list(manage.build(self.home, "auto")), [])
                run.assert_not_called()
            self.assertEqual(target.read_bytes(), b"notes")
            self.assertEqual((module / "prefix.so").read_bytes(), b"operator")
            self.assertEqual(os.readlink(module / "nvme/reader.so"), "missing")

    def test_later_required_compiler_failure_cleans_only_unmodified_outputs(self):
        import manage
        args = manage.parser().parse_args(["install", "--native", "required"])
        self.addCleanup(os.umask, os.umask(0o077))

        def compile_file(stage, target, command, timeout, verify):
            if target.name == "prefix.so":
                target.write_bytes(b"known")
                return
            if edited:
                (stage / "kvshadow/prefix.so").write_bytes(b"operator")
            raise OSError("reader compiler failed")

        for edited in (False, True):
            with self.subTest(edited=edited), patch.object(manage.sys, "platform", "linux"), \
                 patch.object(manage, "compile_library", side_effect=compile_file), \
                 patch.object(manage.shutil, "which", return_value="cc"), \
                 patch("kvshadow.hardware.detect", return_value="discrete"):
                with self.assertRaisesRegex(ValueError, "unexpected files" if edited else "cannot build reader"):
                    manage.install(self.root, args)
                self.assertFalse(self.root.exists())
                if edited:
                    saved, = self.home.glob(".kv-stage-*/kvshadow/prefix.so")
                    self.assertEqual(saved.read_bytes(), b"operator")
                else:
                    self.assertFalse(list(self.home.iterdir()))

    def test_private_compiler_output_and_publish_race(self):
        import manage
        module = self.home / "kvshadow"
        module.mkdir()
        target = module / "wire_scan.so"

        def compile_file(command, **kwargs):
            self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
            candidate = Path(command[-1])
            self.assertEqual(candidate.parent.parent, self.home)
            self.assertEqual(candidate.parent.stat().st_mode & 0o777, 0o700)
            candidate.write_bytes(b"compiled")
            if fault == "failed":
                target.write_bytes(b"operator")
                raise subprocess.CalledProcessError(1, command)

        def verify(candidate):
            self.assertEqual(candidate.read_bytes(), b"compiled")
            if fault == "raced":
                target.write_bytes(b"operator")
            if fault == "replaced":
                candidate.write_bytes(b"replacement")

        for fault in ("ok", "failed", "raced", "replaced"):
            with self.subTest(fault=fault), patch.object(manage.shutil, "which", return_value="cc"), \
                 patch.object(manage.subprocess, "run", side_effect=compile_file), \
                 patch("kvshadow.wire.load_scanner", side_effect=verify):
                self.assertEqual(manage.build_scanner(self.home, "auto"), ["wire_scan"] if fault == "ok" else [])
                if fault == "replaced":
                    self.assertFalse(target.exists())
                    saved, = self.home.glob(".kv-build-*/wire_scan.so")
                    self.assertEqual(saved.read_bytes(), b"replacement")
                else:
                    self.assertEqual(target.read_bytes(), b"compiled" if fault == "ok" else b"operator")
                    self.assertEqual(target.stat().st_nlink, 1)
                    self.assertFalse(list(self.home.glob(".kv-build-*")))
                    target.unlink()

    def test_native_protection_and_metering(self):
        for backend in ("fs", "gds", "cpu", "arena"):
            error = self.call("install", "--hardware", "gb10", "--backend", backend,
                              fail=True)["error"]
            self.assertIn("native NVMe only", error)
        params = ("install", "--hardware", "gb10", "--log", LOG, "--group-hour", 20)
        self.call(*params, fail=True)
        self.call(*params, "--currency", "CNY")
        self.assertEqual(self.call("status")["group_hour"], 20)
        self.call("sample", installed=True)
        self.call("uninstall")

    @unittest.skipUnless(sys.platform == "linux", "native vLLM config requires Linux")
    def test_engine_owned(self):
        data = self.home / "data"
        data.mkdir(mode=0o700)
        external = data / "sentinel"
        external.write_text("keep")
        args = ("install", "--manifest", TIER)
        fs = ("--cache-root", data)
        self.call(*args, *fs, "--cpu-mib", 2, "--disk-mib", 4, fail=True)
        self.call(*args, *fs, "--backend", "gds", fail=True)
        self.call(*args, *fs, "--cpu-mib", 2, "--vllm-python", "/missing", fail=True)
        self.assertFalse(self.root.exists())
        for extra, name in ((("--cpu-mib", 2), "CPUOffloadingSpec"),
                            ((*fs, "--cpu-mib", 2), "TieringOffloadingSpec"),
                            ((*fs, "--backend", "gds", "--gds-verified"), "FSOffloadingSpec")):
            result = self.call(*args, *extra, "--cache-decode")
            self.assertFalse((self.root / "cache").exists())
            cfg = json.loads(Path(result["connector"]).read_text())
            self.assertEqual(cfg["kv_connector"], "OffloadingConnector")
            native = cfg["kv_connector_extra_config"]
            self.assertEqual(native["spec_name"], name)
            self.assertFalse(native["offload_prompt_only"])
            if name == "TieringOffloadingSpec":
                tier, = native["secondary_tiers"]
                self.assertEqual(tier["type"], "fs")
                self.assertEqual(Path(tier["root_dir"]), data / result["generation"])
                self.assertTrue(result["resources"]["storage_ok"])
            if name == "FSOffloadingSpec":
                self.assertNotIn("cpu_bytes_to_use", native)
            self.call("doctor", installed=True)
            self.call("uninstall", installed=True)
            self.assertEqual(external.read_text(), "keep")
            self.assertEqual(list(self.home.iterdir()), [data])

    def test_detected_gb10_stays_restricted_after_removing_probe(self):
        smi = self.home / "nvidia-smi"
        smi.write_text('#!/bin/sh\necho "NVIDIA RTX PRO 6000"\necho "NVIDIA GB10"\n')
        smi.chmod(0o700)
        self.env["PATH"] = str(self.home) + ":" + self.env["PATH"]
        params = ("install", "--port", 9021)
        cfg = self.call(*params, "--dry-run")["config"]
        self.assertEqual(cfg["kv_policy"], "native_nvme_only")
        self.assertEqual(cfg["native"], "off")
        self.assertIn("native NVMe only", self.call(*params, "--cpu-mib", 1, fail=True)["error"])
        result = self.call(*params)
        smi.unlink()
        self.assertEqual(result["cpu_mib"], 0)
        self.assertEqual(result["disk_mib"], 0)
        self.assertIsNone(result["connector"])
        self.assertIsNone(result["cold_report"])
        self.assertFalse((self.root / "cache").exists())
        self.assertFalse((self.root / "kv-transfer.json").exists())
        self.assertEqual(self.call("doctor", installed=True)["hardware"], "gb10")
        script = """import sys
sys.path.insert(0, sys.argv[1])
from kvshadow.tier import Tier
try:
    Tier(sys.argv[2], 1, 4096)
except ValueError as e:
    assert 'native NVMe only' in str(e)
else:
    raise AssertionError("unprotected install")
"""
        subprocess.run([sys.executable, "-I", "-B", "-c", script, self.root, self.home / "tier"],
                       cwd=self.home, env=self.env, check=True)
        self.call("uninstall", installed=True)
        self.assertEqual(list(self.home.iterdir()), [])

    def test_native_spill_file_and_recovery_are_independent(self):
        log, spill = self.home / "rank.log", self.home / "original.spill"
        log.write_bytes(LOG.read_bytes() + b"\nsession store's disk tier: 32.0 GiB\n")
        spill.write_bytes(b"external")
        opts = ("install", "--hardware", "gb10", "--log", log, "--spill-file")
        self.call("install", "--hardware", "gb10", "--log", spill, fail=True)
        self.call(*opts, log, fail=True)
        installed = self.call(*opts, spill)
        cold = Path(installed["cold_report"])
        cold.write_text("personal")
        self.call("sample", fail=True)
        self.assertEqual(cold.read_text(), "personal")
        cold.unlink()
        self.assertEqual(self.call("sample")["disk_evidence"], "capacity_only")
        data = json.loads(cold.read_text())
        self.assertEqual(data["Cold"]["CapacityGiB"], 32)
        self.assertEqual(data["Cold"]["Restores"], 0)
        self.assertEqual(data["allocated_bytes"], spill.stat().st_blocks * 512)
        self.assertEqual(data["logical_bytes"], 8)
        with log.open("a") as f:
            f.write("state: session 12 spilled to disk (30 MiB; 2.5 of 32 GiB)\n"
                    "serve: session 99 back from disk: 30 MiB, 100 positions, in 8 ms\n")
        os.utime(log, (1700000000, 1700000000))
        sampled = self.call("sample")
        self.assertEqual(sampled["disk_evidence"], "io")
        self.assertEqual(sampled["log_modified"], 1700000000)
        data = json.loads(cold.read_text())
        self.assertEqual(data["Cold"]["Restores"], 1)
        self.assertEqual(data["Cold"]["P95"], 8)
        self.assertEqual(data["Cold"]["Matched"], 0)
        self.assertEqual(data["Cold"]["LastSpillGiB"], 2.5)
        self.assertNotIn("session 99", cold.read_text())
        self.assertNotIn(str(spill), cold.read_text())
        self.assertEqual(spill.read_bytes(), b"external")
        saved = spill.rename(self.home / "original")
        spill.symlink_to(saved)
        self.call("sample")
        self.assertEqual(json.loads(cold.read_text())["file_state"], "unavailable")
        spill.unlink()
        os.link(log, spill)
        self.call("sample", fail=True)
        spill.unlink()
        self.call("sample")
        original_log = log.rename(self.home / "source.log")
        log.symlink_to(saved)
        self.call("sample", fail=True)
        self.call("uninstall")
        self.assertEqual(saved.read_bytes(), b"external")
        self.assertTrue(log.is_symlink() and original_log.exists())
        self.assertFalse(self.root.exists())

    def test_redirected_spill_parent_cannot_supply_storage_evidence(self):
        folder = self.home / "disk"
        folder.mkdir()
        spill = folder / "spill"
        spill.write_bytes(b"owned by the engine")
        log = self.home / "rank.log"
        log.write_bytes(LOG.read_bytes())
        result = self.call("install", "--hardware", "gb10", "--log", log, "--spill-file", spill)
        report = Path(result["cold_report"])
        self.call("sample")
        self.assertEqual(json.loads(report.read_text())["file_state"], "observed")
        saved = folder.rename(self.home / "saved")
        other = self.home / "other"
        other.mkdir()
        (other / "spill").write_bytes(b"foreign")
        folder.symlink_to(other)
        self.call("sample")
        data = json.loads(report.read_text())
        self.assertEqual(data["file_state"], "unavailable")
        for key in ("allocated_bytes", "logical_bytes", "nvme_verified"):
            self.assertIsNone(data[key])
        (other / "spill").unlink()
        (other / "spill").symlink_to(log)
        self.call("sample", fail=True)
        self.call("uninstall")
        self.assertEqual((saved / "spill").read_bytes(), b"owned by the engine")
        self.assertEqual(log.read_bytes(), LOG.read_bytes())
        self.assertTrue(folder.is_symlink() and spill.is_symlink())

    def test_vllm_metrics_only(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append(self.path)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'vllm:prefix_cache_queries_total{model_name="dummy"} 44\n')

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as http:
            self.call("install", "--port", http.server_port, "--native", "off")
            snapshot = self.root / f"run/live-{http.server_port}.json"
            self.assertFalse(seen)
            thread = threading.Thread(target=http.handle_request, daemon=True)
            thread.start()
            self.call("sample")
            thread.join(timeout=3)
            self.assertEqual(seen, ["/metrics"])
            self.assertEqual(json.loads(snapshot.read_text())["status"], "observed")
        self.call("sample", fail=True)
        self.assertEqual(json.loads(snapshot.read_text())["status"], "unavailable")
        self.call("unstall")
        self.assertEqual(list(self.home.iterdir()), [])

    def test_fail_closed(self):
        self.call("install", "--port", 0, fail=True)
        self.call("install", "--interval", 5, fail=True)
        self.call("install", "--disk-mib", 512, fail=True)
        self.call("install", "--systemd", fail=True)
        self.call("install", "--prefix", self.home, fail=True)
        self.call("install", "--prefix", self.home / "a/../b", fail=True)
        self.root.mkdir()
        self.call("install", fail=True)
        self.call("uninstall", fail=True)
        self.root.rmdir()
        self.root.symlink_to(self.home)
        self.call("uninstall", fail=True)
        self.root.unlink()
        self.assertEqual(list(self.home.iterdir()), [])

    def test_sample_rejects_program_and_hardware_drift_before_writing(self):
        self.call("install", "--native", "off", "--hardware", "gb10", "--log", LOG)
        for rel in ("kvshadow/p0.py", "kvshadow/.native-nvme-only"):
            file = self.root / rel
            saved = file.read_bytes()
            file.write_bytes(saved + b"\n# local edit\n")
            self.call("sample", installed=True, fail=True)
            self.assertEqual(list((self.root / "run").iterdir()), [])
            self.assertEqual(file.read_bytes(), saved + b"\n# local edit\n")
            file.write_bytes(saved)
        self.assertTrue(self.call("sample", installed=True)["sampled"])
        self.call("uninstall")

    def test_ambiguous_installation_identity_does_not_authorize_uninstall(self):
        self.call("install", "--native", "off")
        mark = self.root / ".kv-shadow.json"
        original = mark.read_bytes()
        for field in ("uid", "identity"):
            data = json.loads(original)
            if field == "uid":
                data[field] = float(data[field])
            else:
                data[field][0] = float(data[field][0])
            mark.write_text(json.dumps(data))
            self.call("uninstall", fail=True)
            self.assertTrue(self.root.is_dir())
        mark.write_bytes(original)
        self.call("uninstall")

    def test_unrecognized_inventory_or_ambiguous_state_stops_teardown(self):
        self.call("install", "--native", "off", "--log", LOG)
        mark = self.root / ".kv-shadow.json"
        original = mark.read_bytes()
        for field in ("operator_notes", "state", "tracks_outputs", "private_runtime", "arena"):
            d = json.loads(original)
            if field == "state":
                d["state"]["run"][0] = float(d["state"]["run"][0])
            elif field in ("private_runtime", "tracks_outputs"):
                d[field] = int(d[field])
            else:
                d[field] = "external note"
            changed = json.dumps(d).encode()
            mark.write_bytes(changed)
            with self.subTest(field=field):
                self.call("uninstall", "--dry-run", fail=True)
                self.call("unstall", installed=True, fail=True)
                self.assertEqual(mark.read_bytes(), changed)
        mark.write_bytes(original)
        self.call("uninstall")

    def test_absent_default_instance_without_python_has_canonical_nexus_reply(self):
        home = self.home / '路径*?[] "quote" and \\ path'
        home.mkdir()
        self.env["HOME"] = str(home)
        for cmd in (("status",), ("uninstall",), ("unstall",), ("uninstall", "--dry-run"),
                    ("unstall", "--dry-run")):
            with self.subTest(cmd=cmd):
                expected = self.call(*cmd)
                with patch.dict(self.env, PATH=str(self.home), KV_SHADOW_PYTHON=""):
                    self.assertEqual(self.call(*cmd), expected)
        self.assertFalse(list(home.iterdir()))

    def test_offline_absent_custom_prefix_is_idempotent_without_python(self):
        path = self.home / 'quoted " name and \\ slash\\\\\"'
        self.call("install", "--prefix", path, "--native", "off")
        self.call("uninstall", "--prefix", path)
        for args in (("status", "--prefix", path), ("unstall", "--prefix="+str(path)),
                     ("uninstall", "--dry-run", "--prefix", path),
                     ("uninstall", "--prefix="+str(path), "--dry-run")):
            with self.subTest(args=args):
                expected = self.call(*args)
                with patch.dict(self.env, PATH=str(self.home), KV_SHADOW_PYTHON=""):
                    self.assertEqual(self.call(*args), expected)
        blocked = self.home / "other"
        blocked.mkdir()
        (blocked / ".kv-shadow.json").write_text("operator")
        bad_link = self.home / "redirect"
        bad_link.symlink_to(path)
        with patch.dict(self.env, PATH=str(self.home), KV_SHADOW_PYTHON=""):
            for given in (blocked/"nested", blocked, bad_link, self.home / "missing/child",
                          self.home / "missing/../test", "relative", self.home):
                self.call("uninstall", "--prefix", given, fail=True)
            self.call("uninstall", "--prefix", path, "--prefix", path, fail=True)
            self.call("status", "--prefix", path, "--dry-run", fail=True)
        self.assertTrue(bad_link.is_symlink())
        self.assertFalse(path.exists())

    def test_offline_python_discovery_cannot_consume_nexus_input(self):
        from examples.demo import three_arm_evidence
        uv = self.home / "uv"
        uv.write_text('#!/bin/sh\nIFS= read -r ignored || :\nprintf "%s\\n" "$PROBE_PYTHON"\n')
        uv.chmod(0o700)
        self.env.update(PATH=str(self.home), KV_SHADOW_PYTHON="", PROBE_PYTHON=sys.executable)
        proc = subprocess.run([REPO / "kv-shadow", "benefit"], env=self.env, cwd=self.home,
                              input=json.dumps(three_arm_evidence())+"\n", capture_output=True,
                              text=True, timeout=10, check=True)
        self.assertTrue(json.loads(proc.stdout)["paired"])
        self.assertFalse(proc.stderr)

    def test_doctor_and_repeat_install_cannot_report_success_after_a_probe_edit(self):
        import manage

        self.call("install", "--native", "off")
        file = self.root / "kvshadow" / "p0.py"
        saved = file.read_bytes()
        self.addCleanup(os.umask, os.umask(0o077))
        for command, check in ((["doctor"], "self_test"),
                               (["install", "--native", "off"], "verify_engine")):
            file.write_bytes(saved)
            with (self.subTest(command=command),
                  patch.object(manage, check, side_effect=lambda *_: file.write_bytes(b"operator")),
                  patch.object(sys, "path", list(sys.path))):
                args = manage.parser().parse_args([*command, "--prefix", str(self.root)])
                with self.assertRaisesRegex(ValueError, "changed"):
                    manage.main(args)
                self.assertEqual(file.read_bytes(), b"operator")
                self.call("uninstall", fail=True)
        file.write_bytes(saved)
        self.call("uninstall")

    def test_smoke_failure_and_edits_do_not_delete_unowned_reports(self):
        import manage
        from kvshadow.nexus import read

        def stopped(*args):
            (args[-1] / "summary.md").write_text("operator")
            raise OSError("interrupted")

        def edited(path):
            data = read(path)
            (path.parent / "summary.md").write_text("operator")
            return data

        for fault in (patch.object(manage, "run_module", side_effect=stopped),
                      patch("kvshadow.nexus.read", side_effect=edited)):
            with tempfile.TemporaryDirectory(dir=self.home) as tmp, fault:
                (Path(tmp) / "examples").symlink_to(REPO / "examples")
                (Path(tmp) / "kvshadow").symlink_to(REPO / "kvshadow")
                with self.assertRaisesRegex(ValueError, "staging"):
                    manage.self_test(Path(tmp), sys.executable)
                note, = Path(tmp).glob(".kv-poll-*/summary.md")
                self.assertEqual(note.read_text(), "operator")
                self.assertEqual(list(note.parent.iterdir()), [note])

    def test_install_self_test_checks_actual_nexus_measurements(self):
        import manage

        args = manage.parser().parse_args(["install", "--native", "off"])
        normal = manage.run_module

        def corrupt(*cmd):
            normal(*cmd)
            path = Path(cmd[-1]) / "nexus.json"
            d = json.loads(path.read_bytes())
            if bad == "unavailable":
                d.update(log_state=bad, records=[])
            else:
                d["records"][0]["L1"]["reused_tokens"] = bad
            path.write_text(json.dumps(d))

        for bad in ("unavailable", 0, 10872.0):
            with self.subTest(bad=bad), patch.object(manage, "run_module", side_effect=corrupt):
                with self.assertRaisesRegex(ValueError, "smoke"):
                    manage.install(self.root, args)
                self.assertFalse(self.root.exists())
                self.assertFalse(list(self.home.glob(".kv-stage-*")))

    def test_copy_failure_only_cleans_verified_package_files(self):
        import manage
        args = manage.parser().parse_args(["install", "--native", "off"])
        self.addCleanup(os.umask, os.umask(0o077))
        original = manage.sha

        def interrupt(path):
            result = original(path)
            if path.parent.name.startswith(".kv-stage-"):
                if foreign:
                    (path.parent / foreign).write_text("operator")
                if stop:
                    raise OSError("copy interrupted")
            return result

        for i, (foreign, stop) in enumerate(((None, True), ("notes", True), ("notes", False),
                                             ("kv-shadow", True), ("manage.py", False),
                                             ("interpreter", False), (manage.MARK, False))):
            with self.subTest(path=foreign, stop=stop), patch.object(manage, "sha", side_effect=interrupt):
                with self.assertRaises(ValueError if foreign else OSError):
                    manage.install(self.root, args)
                self.assertFalse(self.root.exists())
                if not foreign:
                    self.assertFalse(list(self.home.glob(".kv-stage-*")))
                    continue
                stage, = self.home.glob(".kv-stage-*")
                self.assertEqual((stage / foreign).read_text(), "operator")
                stage.rename(self.home / f"saved-copy-{i}")

    def test_runtime_copy_does_not_adopt_or_delete_operator_files(self):
        import manage
        runtime = self.home / "python"
        runtime.mkdir()
        (runtime / "python3").write_bytes(b"test runtime")
        args = manage.parser().parse_args(["--bootstrap-runtime", str(runtime), "install",
                                           "--native", "off", "--wire-scan", "off"])
        self.addCleanup(os.umask, os.umask(0o077))
        after = manage.verify_copies

        def insert(stage, owned):
            after(stage, owned)
            if not (stage / "python").exists() and not (stage / target).exists():
                (stage / target).write_bytes(b"operator")

        with patch.object(sys, "base_prefix", str(runtime)), patch.object(manage, "self_test"):
            for i, target in enumerate(("notes", manage.RECEIPTS, "python", "run/extra")):
                with self.subTest(target=target), patch.object(manage, "verify_copies", side_effect=insert):
                    with self.assertRaises(ValueError):
                        manage.install(self.root, args)
                    stage, = self.home.glob(".kv-stage-*")
                    self.assertFalse(self.root.exists())
                    self.assertEqual((stage / target).read_bytes(), b"operator")
                    stage.rename(self.home / f"saved-runtime-{i}")

    def test_interrupted_runtime_copy_keeps_only_ambiguous_trees(self):
        import manage
        runtime = self.home / "python"
        runtime.mkdir()
        (runtime / "python3").write_bytes(b"runtime")
        (runtime / "python").symlink_to("python3")
        args = manage.parser().parse_args(["--bootstrap-runtime", str(runtime), "install",
                                           "--native", "off", "--wire-scan", "off"])
        self.addCleanup(os.umask, os.umask(0o077))

        def stop(src, dst, **kw):
            dst.write(b"partial")
            if foreign:
                (Path(dst.name).parent / "notes").write_bytes(b"operator")
            raise OSError("disk error")

        with patch.object(sys, "base_prefix", str(runtime)), patch.object(
                manage.shutil, "copyfileobj", side_effect=stop):
            for foreign in (False, True):
                with self.subTest(foreign=foreign), self.assertRaises(ValueError if foreign else OSError):
                    manage.install(self.root, args)
                self.assertFalse(self.root.exists())
                stages = list(self.home.glob(".kv-stage-*"))
                self.assertEqual(len(stages), int(foreign))
                if foreign:
                    self.assertEqual((stages[0]/"python/notes").read_bytes(), b"operator")

    def test_runtime_link_escape_and_timer_name_conflicts(self):
        import manage
        runtime = self.home / "python"
        runtime.mkdir()
        (runtime / "external").symlink_to("../operator")
        (self.home / "operator").write_bytes(b"operator")
        with self.assertRaisesRegex(ValueError, "runtime link"):
            manage.stage_runtime(runtime, self.home / "copy", {})
        self.assertFalse((self.home / "copy/external").is_symlink())
        for name in ("poll.service", "poll.timer"):
            stage = self.home / (name + ".d")
            stage.mkdir()
            (stage / name).write_bytes(b"operator")
            with self.assertRaises(FileExistsError):
                manage.timer_files(stage, self.root, dict(interval=15), {})
            self.assertEqual((stage / name).read_bytes(), b"operator")

    def test_build_cannot_adopt_or_remove_unexpected_files(self):
        import manage
        args = manage.parser().parse_args(["install", "--wire-scan", "auto", "--native", "off"])
        self.addCleanup(os.umask, os.umask(0o077))

        def build(stage, mode):
            (stage / name).write_text("operator")
            if failure:
                raise OSError("compiler failed")
            return []

        for i, (name, failure) in enumerate((("notes", False), ("run/notes", True),
                                             ("kvshadow/p0.py", False), ("interpreter", True),
                                             (manage.MARK, False), (manage.RECEIPTS, True),
                                             ("kvshadow/reader.so", False))):
            with self.subTest(name=name), patch.object(manage, "build_scanner", side_effect=build):
                with self.assertRaises(ValueError):
                    manage.install(self.root, args)
                self.assertFalse(self.root.exists())
                stage, = self.home.glob(".kv-stage-*")
                self.assertEqual((stage / name).read_text(), "operator")
                stage.rename(self.home / f"saved-build-{i}")

    def test_self_test_cannot_adopt_operator_files_or_edits(self):
        import manage

        args = manage.parser().parse_args(["install", "--native", "off"])

        def insert(stage, py):
            (stage / target).write_text("operator")

        for target in ("run/notes.txt", "notes.txt", "kvshadow/p0.py", manage.RECEIPTS, manage.MARK):
            with self.subTest(target=target), patch.object(manage, "self_test", side_effect=insert):
                with self.assertRaises(ValueError):
                    manage.install(self.root, args)
                self.assertFalse(self.root.exists())
                stage, = self.home.glob(".kv-stage-*")
                self.assertEqual((stage / target).read_text(), "operator")
                stage.rename(self.home / ("saved-" + target.replace("/", "-")))

    def test_replaced_metadata_during_engine_probe_is_never_installer_owned(self):
        import manage

        args = manage.parser().parse_args(
            ["install", "--backend", "cpu", "--cpu-mib", "8", "--vllm-python",
             sys.executable, "--manifest", str(TIER)])
        self.addCleanup(os.umask, os.umask(0o077))

        def edited(stage, config):
            (stage / target).write_text("operator")
            if failure:
                raise ValueError("import failure")
            return {"backend": "cpu"}

        with patch.object(manage.sys, "platform", "linux"), \
                patch("kvshadow.native.memory_available", return_value=1 << 30), \
                patch("kvshadow.native.probe", side_effect=edited):
            for target, failure in (("notes", False), ("kv-transfer.json", True),
                                    ("run/notes", True), (manage.MARK, False), (manage.RECEIPTS, False)):
                with self.subTest(target=target), self.assertRaises(ValueError):
                    manage.install(self.root, args)
                self.assertFalse(self.root.exists())
                stage, = self.home.glob(".kv-stage-*")
                self.assertEqual((stage / target).read_text(), "operator")
                stage.rename(self.home / ("saved-" + target.replace("/", "-")))

    def test_second_prefix_requires_intact_source_including_gb10_policy(self):
        self.call("install", "--native", "off", "--hardware", "gb10")
        dst = self.home / "second"
        options = ("--prefix", dst, "--native", "off")
        for name in ("agent.py", ".native-nvme-only"):
            src = self.root / "kvshadow" / name
            original = src.read_bytes()
            src.write_text("operator")
            for args in (("--dry-run",), ()):
                with self.subTest(name=name, args=args):
                    self.call("install", *options, *args, installed=True, fail=True)
                    self.assertFalse(dst.exists())
                    self.assertEqual(src.read_text(), "operator")
            src.write_bytes(original)
        self.assertEqual(self.call("install", *options, installed=True)["kv_policy"],
                         "native_nvme_only")
        self.call("uninstall", installed=True)
        self.assertEqual(self.call("doctor", "--prefix", dst)["kv_policy"], "native_nvme_only")
        self.call("unstall", "--prefix", dst)
        self.assertFalse(list(self.home.iterdir()))

    def test_offline_python_without_versioned_name(self):
        (self.home / "dirname").symlink_to(shutil.which("dirname"))
        (self.home / "python").symlink_to(sys.executable)
        self.env.update(PATH=str(self.home), KV_SHADOW_PYTHON="")
        self.assertTrue(self.call("install", "--native", "off")["changed"])
        self.call("doctor", installed=True)
        self.assertTrue(self.call("uninstall", installed=True)["changed"])
        self.assertFalse(self.root.exists())

    def test_interpreter_probe_rejects_noop_and_falls_back_offline(self):
        stub = self.home / "python-stub"
        stub.write_text("#!/bin/sh\necho unavailable\nexit 0\n")
        stub.chmod(0o700)
        self.env.update(KV_SHADOW_PYTHON=str(stub))
        (self.home / "python3").symlink_to(sys.executable)
        self.env["PATH"] = str(self.home) + ":" + self.env["PATH"]
        result = self.call("install", "--native", "off", "--log", LOG)
        self.assertFalse(result["private_runtime"])
        self.assertTrue(self.call("sample", installed=True)["sampled"])
        self.call("unstall")
        self.assertTrue(stub.exists())

    def test_probe_checks_sqlite_schema_updates_and_lock_flags(self):
        for name in ("dirname", "rm", "mktemp", "uname", "stat"):
            (self.home / name).symlink_to(shutil.which(name))
        (self.home / "python").symlink_to(sys.executable)
        stub = self.home / "python3"
        stub.write_text('#!/bin/sh\ncase "$*" in\n'
                        ' *"alter table"*|*LOCK_NB*) exit 1 ;;\n'
                        ' *kv-shadow.python.v1*) echo kv-shadow.python.v1 ;;\n'
                        ' *) exit 77 ;;\nesac\n')
        stub.chmod(0o700)
        self.env.update(KV_SHADOW_PYTHON="", PATH=str(self.home))
        self.assertTrue(self.call("install", "--native", "off")["changed"])
        self.assertEqual((self.root / "interpreter").read_text().strip(), str(self.home / "python"))
        self.call("uninstall", installed=True)

    def test_local_interpreter_removed_after_install(self):
        original = self.home / "python-ephemeral"
        original.symlink_to(sys.executable)
        self.env["KV_SHADOW_PYTHON"] = str(original)
        self.call("install", "--native", "off", "--log", LOG)
        stored = self.root / "interpreter"
        self.assertEqual(stored.read_text().strip(), str(original))
        original.unlink()
        self.env["KV_SHADOW_PYTHON"] = sys.executable
        self.assertTrue(self.call("doctor", installed=True)["installed"])
        self.assertTrue(self.call("sample", installed=True)["sampled"])
        self.assertEqual(stored.read_text().strip(), str(original))
        self.call("uninstall")

    def test_empty_interpreter_record_still_reports_inventory_error(self):
        self.call("install", "--native", "off")
        path = self.root / "interpreter"
        old = path.read_bytes()
        path.write_bytes(b"")
        self.assertIn("interpreter", self.call("uninstall", installed=True, fail=True)["error"])
        path.write_bytes(old)
        self.call("uninstall", installed=True)

    def test_runtime_archive_rejected_before_unpack(self):
        archive = self.home / "not-python.tgz"
        archive.write_text("invalid")
        self.env["KV_SHADOW_RUNTIME_ARCHIVE"] = str(archive)
        self.assertIn("checksum", self.call("install", fail=True)["error"])
        self.assertEqual(list(self.home.iterdir()), [archive])

    def test_offline_archive_never_waits_for_a_stream_or_leaves_staging_without_rm(self):
        archive = self.home / "operator.fifo"
        os.mkfifo(archive)
        self.env["KV_SHADOW_RUNTIME_ARCHIVE"] = str(archive)
        proc = subprocess.run([REPO / "kv-shadow", "install", "--dry-run"],
                              env=self.env, cwd=self.home, capture_output=True, timeout=4)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("regular runtime archive", json.loads(proc.stdout)["error"])
        self.assertFalse(proc.stderr)
        self.assertTrue(archive.is_fifo())
        self.assertEqual(list(self.home.iterdir()), [archive])
        for name in ("dirname", "uname", "mktemp", "stat", "cp"):
            (self.home / name).symlink_to(shutil.which(name))
        invalid = self.home / "-runtime.tgz"
        invalid.write_bytes(b"operator")
        self.env["KV_SHADOW_RUNTIME_ARCHIVE"] = invalid.name
        self.assertIn("checksum mismatch", self.call("install", fail=True)["error"])
        self.env["PATH"] = str(self.home)
        self.assertIn("cleanup", self.call("install", fail=True)["error"])
        self.assertEqual(invalid.read_bytes(), b"operator")
        self.assertFalse(list(self.home.glob("kv-bootstrap.*")))
        self.assertFalse(self.root.exists())

    def test_installed_entry_honors_explicit_archive_before_second_install(self):
        self.call("install", "--native", "off", "--hardware", "gb10")
        archive = self.home / "operator.tgz"
        archive.write_bytes(b"invalid")
        self.env["KV_SHADOW_RUNTIME_ARCHIVE"] = str(archive)
        dst = self.home / "second"
        for extra in (("--dry-run",), ()):
            result = self.call("install", "--prefix", dst, *extra, installed=True, fail=True)
            self.assertIn("checksum", result["error"])
            self.assertFalse(dst.exists())
        self.assertFalse(list(self.home.glob("kv-bootstrap.*")))
        self.assertEqual(self.call("doctor", installed=True)["kv_policy"], "native_nvme_only")
        self.call("uninstall", installed=True)
        self.assertEqual(archive.read_bytes(), b"invalid")

    def test_bootstrap_checksum_tool_failure_is_json_and_does_not_bypass_a_mismatch(self):
        archive = self.home / "invalid.tgz"
        archive.write_bytes(b"invalid")
        self.env.update(KV_SHADOW_RUNTIME_ARCHIVE=str(archive),
                        PATH=str(self.home) + ":" + self.env["PATH"])
        first, second = self.home / "sha256sum", self.home / "shasum"
        for tool in (first, second):
            tool.write_text("#!/bin/sh\nexit 127\n")
            tool.chmod(0o700)
        self.assertIn("SHA-256", self.call("install", fail=True)["error"])
        second.write_text("#!/bin/sh\necho fallback > \"$HOME/called\"\necho invalid\n")
        self.assertIn("checksum mismatch", self.call("install", fail=True)["error"])
        marker = self.home / "called"
        self.assertTrue(marker.is_file())
        marker.unlink()
        first.write_text("#!/bin/sh\necho invalid\n")
        self.assertIn("checksum mismatch", self.call("install", fail=True)["error"])
        self.assertFalse(marker.exists())
        self.assertFalse(self.root.exists())
        self.assertFalse(list(self.home.glob("kv-bootstrap.*")))

    def test_broken_stat_never_opens_bootstrap_stage(self):
        archive = self.home / "runtime.tgz"
        archive.write_bytes(b"invalid")
        self.env.update(KV_SHADOW_RUNTIME_ARCHIVE=str(archive),
                        PATH=str(self.home) + ":" + self.env["PATH"])
        tool = self.home / "stat"
        tool.write_text("#!/bin/sh\nexit 126\n")
        tool.chmod(0o700)
        self.assertIn("working stat", self.call("install", "--dry-run", fail=True)["error"])
        self.assertFalse(list(self.home.glob("kv-bootstrap.*")))
        self.assertFalse(self.root.exists())

    def test_bootstrap_refuses_unknown_entries_and_changed_archive(self):
        archive = self.home / "saved.tgz"
        archive.write_bytes(b"invalid")
        self.env.update(KV_SHADOW_RUNTIME_ARCHIVE=str(archive),
                        PATH=str(self.home) + ":" + self.env["PATH"])
        tool = self.home / "sha256sum"
        for name, command in (("notes", "printf operator > notes"),
                              (".notes", "printf operator > .notes"),
                              ("..notes", "printf operator > ..notes"),
                              ("python", "ln -s missing python"),
                              ("runtime.tgz", "mv runtime.tgz ../original; printf operator > runtime.tgz")):
            with self.subTest(name=name), tempfile.TemporaryDirectory(dir=self.home) as folder:
                self.env["TMPDIR"] = folder
                tool.write_text("#!/bin/sh\nset -eu\n" + command + "\necho invalid\n")
                tool.chmod(0o700)
                self.assertIn("checksum mismatch", self.call("install", fail=True)["error"])
                stage, = Path(folder).glob("kv-bootstrap.*")
                if name == "python":
                    self.assertEqual(os.readlink(stage / name), "missing")
                else:
                    self.assertEqual((stage / name).read_text(), "operator")
                self.assertEqual(archive.read_bytes(), b"invalid")
                self.assertFalse(self.root.exists())

    def test_bootstrap_keeps_replacement_after_checksum_failure(self):
        archive = self.home / "invalid.tgz"
        archive.write_bytes(b"invalid")
        self.env.update(KV_SHADOW_RUNTIME_ARCHIVE=str(archive),
                        PATH=str(self.home) + ":" + self.env["PATH"])
        tool = self.home / "sha256sum"
        tool.write_text('#!/bin/sh\nset -eu\nold="$PWD"\nmv "$old" "$HOME/owned"\n'
                        'mkdir "$old"\nprintf operator > "$old/notes"\necho invalid\n')
        tool.chmod(0o700)
        self.call("install", fail=True)
        self.assertEqual([p.read_text() for p in self.home.glob("kv-bootstrap.*/notes")],
                         ["operator"])
        self.assertFalse(self.root.exists())
        self.assertEqual(archive.read_bytes(), b"invalid")

    def test_nested_install_refuses_dangling_parent_marker(self):
        marker = self.home / ".kv-shadow.json"
        marker.symlink_to("missing")
        note = self.home / "notes"
        note.write_text("keep")
        for args in (("--dry-run",), ()):
            self.assertIn("nested installation", self.call("install", *args, fail=True)["error"])
            self.assertFalse(self.root.exists())
            self.assertEqual(os.readlink(marker), "missing")
            self.assertEqual(note.read_text(), "keep")

    def test_install_rejects_fifo_assets_and_manifests_without_waiting(self):
        pipe = self.home / "input"
        os.mkfifo(pipe)
        for name in ("--asset", "--manifest"):
            proc = subprocess.run([REPO / "kv-shadow", "install", "--dry-run", "--log", LOG, name, pipe],
                                  env=self.env, cwd=self.home, capture_output=True, timeout=10)
            self.assertEqual(proc.returncode, 1)
            self.assertFalse(json.loads(proc.stdout)["ok"])
            self.assertFalse(self.root.exists())

    def test_download_retry_requires_the_same_private_file(self):
        for name in ("uname", "mktemp", "stat", "rm", "tar", "ln", "mv"):
            (self.home / name).symlink_to(shutil.which(name))
        self.env.update(PATH=str(self.home), KV_SHADOW_PYTHON="", KV_SHADOW_OFFLINE="0")
        checksum = self.home / "sha256sum"
        checksum.write_text("#!/bin/sh\necho invalid\n")
        checksum.chmod(0o700)
        tool = self.home / "curl"
        tool.touch(mode=0o700)
        for change in ('ln -s "$TMPDIR/notes" "$dest"', 'ln "$TMPDIR/notes" "$dest"',
                       'printf operator > "$dest"'):
            with self.subTest(change=change), tempfile.TemporaryDirectory(dir=self.home) as tmp:
                self.env["TMPDIR"] = tmp
                note = Path(tmp) / "notes"
                note.write_text("operator")
                tool.write_text('''#!/bin/sh
set -eu
for dest in "$@"; do
    case "$dest" in */runtime.tgz) break ;; esac
done
if [ -e "$TMPDIR/first" ]; then
    printf overwritten > "$dest"
    printf retry > "$TMPDIR/retried"
    exit 1
fi
mv "$dest" "$TMPDIR/first"
''' + change + '\nexit 1\n')
                self.assertIn("download failed", self.call("install", fail=True)["error"])
                self.assertFalse((Path(tmp) / "retried").exists())
                self.assertEqual(note.read_text(), "operator")
                stage, = Path(tmp).glob("kv-bootstrap.*")
                self.assertEqual((stage / "runtime.tgz").read_text(), "operator")
                self.assertFalse(self.root.exists())

    def test_downloader_fallback_is_limited_to_transport_failure(self):
        # No real network or Python executable is visible in this PATH.
        for name in ("dirname", "uname", "mktemp", "stat", "rm"):
            (self.home / name).symlink_to(shutil.which(name))
        self.env.update(PATH=str(self.home), KV_SHADOW_PYTHON="", KV_SHADOW_OFFLINE="0")
        for name in ("curl", "wget", "sha256sum"):
            tool = self.home / name
            tool.write_text('#!/bin/sh\necho ' + name + ' >> "$HOME/calls"\n' +
                            ('exit "$FAIL_CURL"\n' if name == "curl" else
                             "exit 0\n" if name == "wget" else "echo invalid\n"))
            tool.chmod(0o700)
        calls = self.home / "calls"
        self.assertIn("Supply tar", self.call("install", fail=True)["error"])
        (self.home / "tar").symlink_to(shutil.which("tar"))
        checksum = self.home / "sha256sum"
        checksum.rename(self.home / "saved")
        self.assertIn("Supply sha256sum", self.call("install", fail=True)["error"])
        (self.home / "saved").rename(checksum)
        self.assertFalse(calls.exists())
        self.assertFalse(list(self.home.glob("kv-bootstrap.*")))
        for code, expected in (("1", ["curl", "curl", "wget", "sha256sum"]),
                               ("0", ["curl", "sha256sum"])):
            self.env["FAIL_CURL"] = code
            self.assertIn("checksum mismatch", self.call("install", fail=True)["error"])
            self.assertEqual(calls.read_text().splitlines(), expected)
            calls.unlink()
            self.assertFalse(self.root.exists())
            self.assertFalse(list(self.home.glob("kv-bootstrap.*")))

    def test_minimal_host_without_dirname_or_bootstrap_tools(self):
        self.env.update(PATH=str(self.home), KV_SHADOW_PYTHON="")
        for tool in ("uname", "stat", "rm", "mktemp"):
            proc = subprocess.run([REPO / "kv-shadow", "install", "--dry-run"], env=self.env,
                                  cwd=self.home, text=True, capture_output=True, timeout=5)
            self.assertEqual(proc.returncode, 1)
            self.assertFalse(proc.stderr)
            self.assertIn("Supply " + tool, json.loads(proc.stdout)["error"])
            self.assertFalse(list(self.home.glob("kv-bootstrap.*")))
            (self.home / tool).symlink_to(shutil.which(tool))
        self.env["KV_SHADOW_PYTHON"] = sys.executable
        self.assertTrue(self.call("install", "--dry-run")["ok"])
        for script in ("install.sh", "uninstall.sh", "unstall.sh"):
            self.assertEqual(self.call("--dry-run", script=script)["action"], script[:-3])

    def test_offline_copy_and_checksum_do_not_consume_supervisor_input(self):
        archive = self.home / "operator.tgz"
        archive.write_bytes(b"input")
        self.env.update(PATH=str(self.home)+os.pathsep+self.env["PATH"],
                        KV_SHADOW_RUNTIME_ARCHIVE=str(archive))
        for name in ("uname", "stat", "id", "mktemp", "rm"):
            tool = self.home / name
            tool.write_text('#!/bin/sh\ncat >> "$HOME/seen"\nexec "' + shutil.which(name) + '" "$@"\n')
            tool.chmod(0o700)
        for name, action in (("cp", 'cat "$1" > "$2"'), ("sha256sum", "echo invalid")):
            tool = self.home / name
            tool.write_text('#!/bin/sh\ncat >> "$HOME/seen"\n' + action + '\n')
            tool.chmod(0o700)
        proc = subprocess.run([REPO / "kv-shadow", "install"], env=self.env, cwd=self.home,
                              input=b"supervisor\n", capture_output=True, timeout=10)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("checksum mismatch", json.loads(proc.stdout)["error"])
        self.assertEqual((self.home / "seen").read_bytes(), b"")
        self.assertFalse(list(self.home.glob("kv-bootstrap.*")))

    def test_failed_offline_copy_preserves_replaced_archive(self):
        archive = self.home / "operator.tgz"
        archive.write_bytes(b"input")
        self.env.update(PATH=str(self.home)+os.pathsep+self.env["PATH"],
                        KV_SHADOW_RUNTIME_ARCHIVE=str(archive))
        tool = self.home / "cp"
        tool.write_text('#!/bin/sh\nif [ -e "$2" ]; then mv "$2" "$HOME/reserved"; fi\n'
                        'printf other > "$2"\nexit 1\n')
        tool.chmod(0o700)
        self.assertIn("Cannot read runtime archive", self.call("install", fail=True)["error"])
        self.assertEqual(archive.read_bytes(), b"input")
        self.assertFalse(self.root.exists())
        self.assertEqual([p.read_bytes() for p in self.home.glob("kv-bootstrap.*/runtime.tgz")], [b"other"])

    def test_minimal_offline_archive_falls_back_to_cat(self):
        for name in ("dirname", "uname", "mktemp", "stat", "rm"):
            (self.home / name).symlink_to(shutil.which(name))
        archive = self.home / "runtime.tgz"
        archive.write_bytes(b"operator")
        self.env.update(PATH=str(self.home), KV_SHADOW_RUNTIME_ARCHIVE=str(archive))
        self.assertIn("cp or cat", self.call("install", fail=True)["error"])
        (self.home / "cat").symlink_to(shutil.which("cat"))
        tool = self.home / "sha256sum"
        tool.write_text('#!/bin/sh\ncat "$1" > "$HOME/observed"\necho invalid\n')
        tool.chmod(0o700)
        self.assertIn("checksum mismatch", self.call("install", fail=True)["error"])
        self.assertEqual((self.home / "observed").read_bytes(), b"operator")
        self.assertEqual(archive.read_bytes(), b"operator")
        self.assertFalse(self.root.exists())
        self.assertFalse(list(self.home.glob("kv-bootstrap.*")))

    def test_bootstrap_relative_tmpdir_cleanup(self):
        archive = self.home / "invalid.tgz"
        archive.write_bytes(b"invalid")
        stage = self.home / "temp files"
        stage.mkdir()
        self.env.update(TMPDIR=stage.name, KV_SHADOW_RUNTIME_ARCHIVE=str(archive))
        self.assertIn("checksum", self.call("install", "--dry-run", fail=True)["error"])
        self.assertFalse(self.root.exists())
        self.assertEqual(list(stage.iterdir()), [])
        self.assertEqual(archive.read_bytes(), b"invalid")

    def test_uninstall_checks_bytecode_before_removing_it(self):
        import py_compile
        self.call("install", "--native", "off")
        source = self.root / "kvshadow/agent_sink.py"
        cache = Path(py_compile.compile(str(source), doraise=True,
                     invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP))
        self.assertTrue(self.call("uninstall", "--dry-run")["installed"])
        original = cache.read_bytes()
        for raw in (b"operator notes", original[:8]+bytes(8)+original[16:]):
            cache.write_bytes(raw)
            self.assertIn("bytecode", self.call("uninstall", fail=True)["error"])
            self.assertEqual(cache.read_bytes(), raw)
        cache.write_bytes(original)
        alias = self.home / "unmanaged"
        os.link(cache, alias)
        self.call("unstall", "--dry-run", fail=True)
        self.assertEqual(alias.read_bytes(), original)
        alias.unlink()
        py_compile.compile(str(source), doraise=True, optimize=1,
                           invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH)
        self.assertTrue(self.call("uninstall")["changed"])
        self.assertFalse(self.root.exists())

    def test_reports_are_owned_only_after_collection(self):
        self.call("install", "--native", "off", "--log", LOG, "--asset", ASSET)
        out = self.root / "run"
        for name in ("summary.md", "feed.json", "shadow.db", "summary.md.tmp", "shadow.db-wal"):
            with self.subTest(name=name):
                foreign = out / name
                foreign.write_text("foreign data")
                self.call("uninstall", "--dry-run", fail=True)
                self.call("sample", fail=True)
                self.assertEqual(foreign.read_text(), "foreign data")
                foreign.unlink()
        self.call("sample")
        self.call("sample")
        report = out / "summary.md"
        report.write_text("user edit")
        self.call("uninstall", fail=True)
        self.call("sample", fail=True)
        self.assertEqual(report.read_text(), "user edit")
        report.rename(self.home / "notes")
        self.call("sample")
        replaced = out / "feed.json"
        tmp = self.home / "replacement"
        shutil.copyfile(replaced, tmp)
        tmp.replace(replaced)
        self.call("uninstall", fail=True)
        replaced.unlink()
        self.call("uninstall")
        self.assertEqual((self.home / "notes").read_text(), "user edit")

    def test_failed_sample_does_not_adopt_a_foreign_report(self):
        import manage

        self.call("install", "--native", "off", "--log", LOG, "--asset", ASSET)
        d = manage.metadata(self.root)
        output = self.root / "run/feed.json"

        def fail(*_):
            output.write_text("operator notes")
            raise OSError("interrupted poll")

        with patch.object(manage, "run_module", side_effect=fail):
            with self.assertRaisesRegex(OSError, "interrupted poll"):
                manage.sample(self.root, d)
        self.assertNotIn(output.name, manage.read_receipts(self.root, d))
        self.call("uninstall", "--dry-run", fail=True)
        self.assertEqual(output.read_text(), "operator notes")
        output.unlink()
        self.call("sample")
        self.call("uninstall")

    def test_collection_cannot_publish_after_program_or_marker_change(self):
        import manage
        self.addCleanup(os.umask, os.umask(0o077))
        self.call("install", "--native", "off", "--log", LOG, "--asset", ASSET)
        self.call("sample")
        d = manage.metadata(self.root)
        original = manage.collect_sample
        feed = self.root / "run/feed.json"
        for name in ("kvshadow/p0.py", "kvshadow/.native-nvme-only", manage.MARK):
            changed = self.root / name
            saved = changed.read_bytes()
            before = manage.output_stamp(feed)

            def replace(*args):
                result = original(*args)
                replacement = self.home / "replacement"
                replacement.write_bytes(saved if name == manage.MARK else b"operator edit")
                replacement.replace(changed)
                return result

            with self.subTest(name=name), patch.object(manage, "collect_sample", side_effect=replace):
                with self.assertRaisesRegex(ValueError, "changed"):
                    manage.sample(self.root, d)
                self.assertEqual(manage.output_stamp(feed), before)
                self.assertEqual(changed.read_bytes(), saved if name == manage.MARK else b"operator edit")
                self.assertFalse(list((self.root/"run").glob(".kv-poll-*")))
            changed.write_bytes(saved)
            if name != manage.MARK:
                self.call("sample")
        # The marker swap stopped publication of the database receipt too.
        # Preserve the changed database, do not adopt it at teardown.
        self.call("uninstall", fail=True)
        (self.root/"run/shadow.db").rename(self.home/"saved.db")
        self.call("uninstall")
        self.assertTrue((self.home/"saved.db").is_file())

    def test_inflight_edits_survive_collection_and_uninstall(self):
        import manage

        self.call("install", "--native", "off", "--log", LOG, "--asset", ASSET)
        d = manage.metadata(self.root)
        run = self.root / "run"
        real = manage.run_module
        for name in ("feed.json", "summary.md"):
            output = run / name

            def collect(*args):
                real(*args)
                output.write_text("external edit")

            with self.subTest(name=name), patch.object(manage, "run_module", side_effect=collect):
                with self.assertRaisesRegex(ValueError, "changed during sample"):
                    manage.sample(self.root, d)
                self.assertEqual(output.read_text(), "external edit")
                self.call("uninstall", fail=True)
                output.unlink()
                self.call("sample")
        self.assertFalse(list(run.glob(".kv-poll-*")))
        self.call("unstall")

    def test_swapped_receipt_staging_file_is_neither_published_nor_removed(self):
        import manage

        self.call("install", "--native", "off", "--log", LOG)
        d = manage.metadata(self.root)
        original = self.root / manage.RECEIPTS
        owner = manage.identity(original)
        notes = []

        def replace(fd):
            staged = next(p for p in self.root.iterdir() if os.path.samestat(p.lstat(), os.fstat(fd)))
            staged.unlink()
            staged.write_text("operator")
            notes.append(staged)

        with patch.object(manage.os, "fsync", side_effect=replace):
            with self.assertRaisesRegex(ValueError, "changed receipt staging"):
                manage.save_receipts(self.root, d, {}, owner, {"shadow.db": [1, 2, 3, 4, 5]})
        self.assertEqual(manage.identity(original), owner)
        self.assertEqual(manage.read_receipts(self.root, d), {})
        self.assertEqual(notes[0].read_text(), "operator")
        self.call("uninstall", fail=True)
        notes[0].unlink()
        self.call("uninstall")

    def test_replaced_poll_directory_is_not_published_or_recursively_deleted(self):
        import manage

        self.call("install", "--native", "off", "--log", LOG)
        d = manage.metadata(self.root)
        replacement = []

        def swap(root, data, stage, created):
            stage.rename(self.home / "original")
            stage.mkdir()
            replacement.append(stage)
            for name in manage.output_names(data["config"]) - {"shadow.db"}:
                (stage / name).write_text("operator")
            return {}

        with patch.object(manage, "collect_sample", side_effect=swap):
            with self.assertRaisesRegex(ValueError, "changed sample staging"):
                manage.sample(self.root, d)
        self.assertFalse((self.root / "run/summary.md").exists())
        self.call("uninstall", fail=True)
        self.assertEqual((replacement[0] / "summary.md").read_text(), "operator")
        replacement[0].rename(self.home / "operator")
        self.call("uninstall")

    def test_replaced_receipts_stop_publication_even_with_identical_contents(self):
        import manage

        self.call("install", "--native", "off", "--log", LOG, "--asset", ASSET)
        self.call("sample")
        d = manage.metadata(self.root)
        original = manage.read_receipts(self.root, d)
        receipt = self.root / manage.RECEIPTS
        copy = self.home / "replacement"
        copy.write_bytes(receipt.read_bytes())
        owner = manage.identity(copy)
        collect = manage.collect_sample

        def replace(*args):
            result = collect(*args)
            copy.replace(receipt)
            return result

        with patch.object(manage, "collect_sample", side_effect=replace):
            with self.assertRaisesRegex(ValueError, "receipts changed"):
                manage.sample(self.root, d)
        self.assertEqual(manage.identity(receipt), owner)
        self.assertEqual(manage.read_receipts(self.root, d), original)
        for name, stamp in original.items():
            if name != "shadow.db":
                self.assertEqual(manage.output_stamp(self.root / "run" / name), stamp)

    def test_redirected_input_blocked_for_discrete_nodes(self):
        log = self.home / "engine.log"
        log.write_bytes(LOG.read_bytes())
        self.call("install", "--native", "off", "--log", log)
        log.rename(self.home / "saved")
        log.symlink_to(self.home / "saved")
        self.call("sample", fail=True)
        self.assertFalse((self.root / "run/summary.json").exists())
        self.call("uninstall")
        self.assertTrue(log.is_symlink())

    def test_database_swap_does_not_publish_or_reassign_ownership(self):
        import manage

        self.call("install", "--native", "off", "--log", LOG, "--asset", ASSET)
        self.call("sample")
        d = manage.metadata(self.root)
        run = self.root / "run"
        original = manage.read_receipts(self.root, d)
        real = manage.run_module

        def swap(*args):
            real(*args)
            (run / "shadow.db").rename(self.home / "saved.db")
            (run / "shadow.db").write_bytes(b"operator data")

        with patch.object(manage, "run_module", side_effect=swap):
            with self.assertRaisesRegex(ValueError, "database changed"):
                manage.sample(self.root, d)
        self.assertEqual(manage.read_receipts(self.root, d), original)
        self.assertEqual(manage.output_stamp(run / "feed.json"), original["feed.json"])
        self.call("uninstall", fail=True)
        self.assertEqual((run / "shadow.db").read_bytes(), b"operator data")
        (run / "shadow.db").rename(self.home / "notes")
        self.call("uninstall")

    def test_archive_inventory_and_manifest(self):
        import tarfile
        from manage import VERSION, verify_release
        from tools.package_release import package

        package(self.home)
        folder = self.home / f"kv-shadow-{VERSION}"
        with tarfile.open(self.home / f"kv-shadow-{VERSION}.tar.gz") as archive:
            for entry in archive:
                self.assertTrue(entry.isfile())
                self.assertNotIn("..", Path(entry.name).parts)
                self.assertFalse(Path(entry.name).is_absolute())
                dst = self.home / entry.name
                dst.parent.mkdir(exist_ok=True, parents=True)
                dst.write_bytes(archive.extractfile(entry).read())
        verify_release(folder)
        # A standalone archive can also execute foreground commands without
        # installation. Refuse those if its release inventory has drifted.
        import manage
        with patch.object(manage, "BASE", folder), patch.object(sys, "path", list(sys.path)):
            with manage.foreground():
                pass
            entry = folder / "kvshadow/readback.py"
            original = entry.read_bytes()
            entry.write_bytes(original + b"# local edit")
            with self.assertRaisesRegex(ValueError, "checksum"), manage.foreground():
                self.fail("corrupt release reached foreground action")
            entry.write_bytes(original)
        for rel in ("kvshadow/nvme/plugin.py", "kvshadow/hardware.py",
                    "docs/install.md", "examples/kv-tier.json.in", "examples/demo.py",
                    "kvshadow/agent_tier.py", "kvshadow/local.py", "docs/control.md",
                    "kvshadow/engine.py", "kvshadow/readback.py", "kvshadow/wire_scan.c",
                    "bench/acceptance.py", "bench/control.py", "docs/validation/native-109.json",
                    "kvshadow/source_check.py", "docs/validation/offload-source-109-1.3.30.json"):
            with self.subTest(rel=rel):
                f = folder / rel
                data = f.read_bytes()
                f.unlink()
                with self.assertRaises(ValueError):
                    verify_release(folder)
                f.write_bytes(data + b"edit")
                with self.assertRaises(ValueError):
                    verify_release(folder)
                f.write_bytes(data)
        checks = folder / "SHA256SUMS"
        checks.write_text(checks.read_text() * 2)
        with self.assertRaises(ValueError):
            verify_release(folder)
        checks.unlink()
        with self.assertRaises(ValueError):
            verify_release(folder)

    def test_missing_and_replaced_receipts(self):
        from manage import RECEIPTS
        self.call("install", "--native", "off", "--log", LOG)
        self.call("sample")
        receipt = self.root / RECEIPTS
        initial = receipt.read_bytes()
        receipt.unlink()
        self.call("sample", fail=True)
        receipt.write_text('{"instance":[0,0],"files":{}}')
        self.call("uninstall", fail=True)
        receipt.write_bytes(initial)
        self.call("uninstall")
        self.assertEqual(list(self.home.iterdir()), [])

    def test_foreign_or_mistyped_receipt_survives_sample_and_uninstall(self):
        from manage import RECEIPTS
        self.call("install", "--native", "off", "--log", LOG)
        self.call("sample")
        receipt = self.root / RECEIPTS
        original = receipt.read_bytes()
        summary = self.root / "run/summary.json"
        identity = summary.stat()
        for change in ("notes", "owner", "report", "database", "dangling"):
            data = json.loads(original)
            if change == "notes":
                data["operator_notes"] = "preserve"
            elif change == "owner":
                data["instance"][0] = float(data["instance"][0])
            elif change == "dangling":
                data["files"]["summary.md"] = [0]
                (self.root / "run/summary.md").unlink()
            else:
                stamp = data["files"]["shadow.db" if change == "database" else "summary.json"]
                stamp[2] = float(stamp[2])
            edited = json.dumps(data).encode()
            receipt.write_bytes(edited)
            with self.subTest(change=change):
                self.call("sample", fail=True)
                self.call("uninstall", fail=True)
                self.assertEqual(receipt.read_bytes(), edited)
                self.assertEqual(summary.stat(), identity)
        receipt.write_bytes(original)
        self.call("uninstall")

    def test_conflicting_inventory_cannot_authorize_removal(self):
        from manage import MARK, RECEIPTS
        self.call("install", "--log", LOG)
        self.call("sample")
        for name, field in ((MARK, "identity"), (RECEIPTS, "instance")):
            path = self.root/name
            original = path.read_text()
            path.write_text('{"' + field + '":[0,0],' + original[1:])
            self.assertIn("duplicate", self.call("uninstall", fail=True)["error"])
            self.assertTrue((self.root/"run/summary.md").is_file())
            path.write_text(original)
        self.call("uninstall")

    def test_foreign_files_links_and_copy_protection(self):
        self.call("install", "--native", "off")
        self.call("install", "--prefix", self.root / "run/nested", fail=True)
        foreign = self.home / "model.weights"
        foreign.write_text("untouched")
        mixed = self.root / "run/model.weights"
        mixed.write_text("user data")
        self.call("uninstall", fail=True)
        self.assertEqual(mixed.read_text(), "user data")
        mixed.unlink()
        alias = self.root / "run/summary.md"
        alias.symlink_to(foreign)
        self.call("uninstall", fail=True)
        alias.unlink()
        os.link(foreign, alias)
        self.call("uninstall", fail=True)
        alias.unlink()
        other = self.home / "copy"
        shutil.copytree(self.root, other)
        self.call("uninstall", "--prefix", other, fail=True)
        self.assertTrue(other.exists())
        self.call("uninstall")
        self.assertEqual(foreign.read_text(), "untouched")

    def test_invalid_arguments_return_json_without_echoing_values(self):
        for argv in (("install", "--port", "private-value"), ("uninstall", "--private-value"),
                     ("uninstall", "--pre", str(self.root)), ("uninstall", "--dry"),
                     ("install", "--dry-run", "--dry-run"),
                     ("unstall", "--dry-run", "--dry-run"),
                     ("install", "--cache-decode", "--cache-decode"),
                     ("install", "--systemd", "--systemd"),
                     ("install", "--gds-verified", "--gds-verified"),
                     ("control", "private-value", "--dispatch", "--dispatch"),
                     ("uninstall", "--prefix", str(self.root), "--prefix", str(self.home)),
                     ("install", "--hardware", "gb10", "--hardware", "auto"),
                     ("install", "--backend", "cpu", "--backend=observe"),
                     ("install", "--wire-scan=auto", "--wire-scan", "required"),
                     ("install", "--port", "9000", "--port=9002"),
                     ("install", "--cpu-mib=512", "--cpu-mib", "0"),
                     ("install", "--cache-root", "private-value", "--cache-root", str(self.home)),
                     ("install", "--group-hour", "4", "--group-hour", "40"),
                     ("install", "--log", "private-value", "--log", str(LOG)),
                     ("control", "private-value", "--nexus-dir", "a", "--nexus-dir", "b"),
                     ("hint-config", "--agent-dir", "private-value", "--agent-dir", "b"),
                     ("install", "--manifest", str(TIER), "--manifest", str(TIER)),
                     ("private-value",)):
            proc = subprocess.run([REPO / "kv-shadow", *argv], env=self.env, cwd=self.home,
                                  text=True, capture_output=True, timeout=8)
            self.assertEqual(proc.returncode, 2)
            self.assertNotIn("private-value", proc.stdout + proc.stderr)
            self.assertEqual(json.loads(proc.stdout), dict(ok=False, error="invalid_arguments"))
        self.assertEqual(list(self.home.iterdir()), [])

    def test_missing_custom_marker_never_selects_default(self):
        self.call("install")
        other = self.home / "custom"
        self.call("install", "--prefix", other)
        marker = other / ".kv-shadow.json"
        saved = marker.rename(self.home / "saved")
        for cmd in ([other / "uninstall.sh", "--dry-run"], [other / "unstall.sh"],
                    [sys.executable, "-IBS", other / "manage.py", "uninstall"]):
            result = subprocess.run(cmd, env=self.env, cwd=self.home, capture_output=True, timeout=12)
            self.assertEqual(result.returncode, 1)
            self.assertIn("metadata", json.loads(result.stdout)["error"])
            self.assertTrue(other.exists() and self.root.exists())
        saved.rename(marker)
        self.call("uninstall", "--prefix", other)
        self.call("uninstall")

    def test_duplicate_hardware_identity_cannot_mask_gb10(self):
        for flag, raw in (("--asset", ASSET.read_text()), ("--manifest", TIER.read_text())):
            path = self.home / "input"
            path.write_text(raw.rstrip()[:-1] + ', "hardware_profile":"gb10","hardware_profile":"other"}')
            result = self.call("install", "--log", LOG, flag, path, fail=True)
            self.assertIn("duplicate", result["error"])
            self.assertFalse(self.root.exists())

    def test_control_demo_waits_for_installed_instance_and_rejects_fallback(self):
        self.call("install", "--hardware", "gb10")
        tool = self.home / "slow-tool"
        demo = [sys.executable, "-B", REPO/"examples/demo.py", "control-check", tool]
        tool.write_text(f"#!{sys.executable}\nimport os,sys,time\ntime.sleep(2.1)\n"
                        "os.execv(os.path.expanduser('~/.kv-shadow/kv-shadow'),sys.argv)\n")
        tool.chmod(0o700)
        result = subprocess.run(demo, env=self.env, capture_output=True, timeout=20, check=True)
        self.assertEqual(json.loads(result.stdout), dict(ok=True, source="synthetic", action="control-check",
                         backend="west", matched_tokens=480, submitted=False, feedback=1, pending=0))
        tool.write_text(f"#!{sys.executable}\nimport sys\nsys.stdin.readline()\n"
                        "print('{\"pending\":0,\"metadata_rows\":0}',flush=True)\n"
                        "for line in sys.stdin: print('{\"action\":\"fallback\"}')\n")
        result = subprocess.run(demo, env=self.env, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout), dict(ok=False, source="synthetic", action="control-check"))
        self.call("uninstall")

    def test_drain_control_before_removal(self):
        self.call("install", "--native", "off", "--log", LOG)
        config = REPO / "examples/control.json.in"
        routes = self.home / "routes"
        routes.mkdir(mode=0o700)
        with subprocess.Popen([self.root / "kv-shadow", "control", config, "--nexus-dir", routes],
                              env=self.env, cwd=self.home, text=True, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            def ping():
                proc.stdin.write('{"op":"stats"}\n')
                proc.stdin.flush()
                self.assertTrue(select.select([proc.stdout], [], [], 8)[0])
                self.assertEqual(json.loads(proc.stdout.readline())["pending"], 0)

            try:
                ping()
                self.assertTrue(self.call("status")["installed"])
                self.call("sample")
                busy = self.call("control", config, "--nexus-dir", routes, fail=True)
                self.assertIn("writer", busy["error"])
                for argv in (("uninstall", "--dry-run"), ("uninstall",), ("unstall",)):
                    self.assertIn("drain", self.call(*argv, fail=True)["error"])
                ping()
            finally:
                out, err = proc.communicate(timeout=8)
            self.assertEqual((proc.returncode, out, err), (0, "", ""))
        self.assertTrue(self.call("uninstall", "--dry-run")["installed"])
        self.assertTrue(self.call("unstall", installed=True)["changed"])
        routes.rmdir()
        self.assertEqual(list(self.home.iterdir()), [])

    def test_lock_blocks_install_and_delete(self):
        fd = os.open(self.home, os.O_RDONLY | os.O_DIRECTORY)
        self.addCleanup(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX)
        self.call("install", fail=True)
        fcntl.flock(fd, fcntl.LOCK_UN)
        self.call("install", "--native", "off")
        fcntl.flock(fd, fcntl.LOCK_EX)
        self.call("uninstall", fail=True)
        self.assertTrue(self.root.exists())

    def test_timer_shutdown_preserves_same_target_replacement(self):
        import manage

        args = manage.parser().parse_args(["install", "--log", str(LOG), "--systemd", "--native", "off"])

        def replace_link(*cmd):
            if cmd[0] == "stop":
                link, target = manage.timer_paths(self.root)[1]
                new = self.home / "replacement"
                new.symlink_to(target)
                new.replace(link)

        with (patch.object(Path, "home", return_value=self.home), patch.object(manage, "check_timer"),
              patch.object(manage, "ctl") as ctl):
            manage.install(self.root, args)
            record = manage.metadata(self.root)
            ctl.side_effect = replace_link
            with self.assertRaisesRegex(ValueError, "unit changed"):
                manage.uninstall(self.root, record, False)
            self.assertTrue(all(link.is_symlink() for link, _ in manage.timer_paths(self.root)))
            self.assertEqual(manage.metadata(self.root), record)

    def test_timer_setup_does_not_adopt_replaced_receipts(self):
        import manage

        args = manage.parser().parse_args(["install", "--log", str(LOG), "--systemd", "--native", "off"])
        receipt = self.root / manage.RECEIPTS

        def swap(*cmd):
            if cmd[0] == "start":
                new = self.home / "new"
                new.write_bytes(receipt.read_bytes())
                new.replace(receipt)

        with (patch.object(Path, "home", return_value=self.home), patch.object(manage, "check_timer"),
              patch.object(manage, "ctl", side_effect=swap)):
            with self.assertRaisesRegex(ValueError, "installation changed"):
                manage.install(self.root, args)
            self.assertTrue(receipt.is_file())
            self.assertFalse(any(os.path.lexists(p) for p, _ in manage.timer_paths(self.root)))

    def test_replaced_unit_before_start_preserves_installation(self):
        import manage

        args = manage.parser().parse_args(["install", "--log", str(LOG), "--systemd", "--native", "off"])
        with (patch.object(Path, "home", return_value=self.home), patch.object(manage, "check_timer"),
              patch.object(manage, "ctl") as ctl):
            link, target = manage.timer_paths(self.root)[0]

            def swap(*cmd):
                if cmd[0] == "daemon-reload" and not (self.home / "original").exists():
                    link.rename(self.home / "original")
                    link.symlink_to(target)

            ctl.side_effect = swap
            with self.assertRaisesRegex(ValueError, "unit remains"):
                manage.install(self.root, args)
            self.assertTrue(link.is_symlink() and target.is_file())
            self.assertFalse(any(c.args[0] == "start" for c in ctl.call_args_list))

    def test_timer_reload_never_restarts_edited_service(self):
        import manage

        args = manage.parser().parse_args(["install", "--log", str(LOG), "--systemd", "--native", "off"])
        service = self.root / "poll.service"

        def fail_reload(*cmd):
            if cmd[0] == "daemon-reload":
                service.write_text("operator")
                raise RuntimeError("failed reload")

        with (patch.object(Path, "home", return_value=self.home), patch.object(manage, "check_timer"),
              patch.object(manage, "ctl") as ctl):
            manage.install(self.root, args)
            ctl.reset_mock()
            ctl.side_effect = fail_reload
            with self.assertRaisesRegex(ValueError, "poll.service"):
                manage.uninstall(self.root, manage.metadata(self.root), False)
            self.assertEqual(service.read_text(), "operator")
            self.assertFalse(any(c.args[0] == "start" for c in ctl.call_args_list))
            self.assertFalse(any(os.path.lexists(p) for p, _ in manage.timer_paths(self.root)))

    def test_timer_shutdown_keeps_replaced_output_receipts(self):
        import manage

        args = manage.parser().parse_args(["install", "--log", str(LOG), "--systemd", "--native", "off"])
        receipt = self.root / manage.RECEIPTS

        def swap(*cmd):
            if cmd[0] == "stop":
                new = self.home / "new"
                new.write_bytes(receipt.read_bytes())
                new.replace(receipt)

        with (patch.object(Path, "home", return_value=self.home), patch.object(manage, "check_timer"),
              patch.object(manage, "ctl") as ctl):
            manage.install(self.root, args)
            record = manage.metadata(self.root)
            original = receipt.read_bytes()
            ctl.side_effect = swap
            with self.assertRaisesRegex(ValueError, "installation changed"):
                manage.uninstall(self.root, record, False)
            self.assertEqual(receipt.read_bytes(), original)
            self.assertTrue(all(link.is_symlink() for link, _ in manage.timer_paths(self.root)))

    def test_timer_reload_preserves_replaced_installation_marker(self):
        import manage

        args = manage.parser().parse_args(["install", "--log", str(LOG), "--systemd", "--native", "off"])
        mark = self.root / manage.MARK

        def swap(*cmd):
            if cmd[0] == "daemon-reload":
                new = self.home / "replacement"
                new.write_bytes(mark.read_bytes())
                new.replace(mark)

        with (patch.object(Path, "home", return_value=self.home), patch.object(manage, "check_timer"),
              patch.object(manage, "ctl") as ctl):
            manage.install(self.root, args)
            record = manage.metadata(self.root)
            ctl.side_effect = swap
            with self.assertRaisesRegex(ValueError, "installation changed"):
                manage.uninstall(self.root, record, False)
            self.assertEqual(manage.metadata(self.root), record)

    def test_timer_failure_only_cleans_paths_created_by_this_attempt(self):
        import manage

        with patch.object(Path, "home", return_value=self.home), patch.object(manage, "ctl"):
            planned = manage.missing_dirs(self.root)
            planned[-1].mkdir()
            with self.assertRaises(FileExistsError):
                manage.enable(self.root, planned)
            self.assertTrue(planned[-1].exists())
            first, (link, target), last = manage.timer_paths(self.root)
            last[0].parent.mkdir(parents=True)
            link.symlink_to(target)
            with self.assertRaises(FileExistsError):
                manage.enable(self.root, [])
            self.assertTrue(link.is_symlink())
            self.assertFalse(os.path.lexists(first[0]))
            self.assertFalse(os.path.lexists(last[0]))

    def test_timer_failure_preserves_an_edit_during_startup(self):
        import manage

        args = manage.parser().parse_args(["install", "--log", str(LOG), "--systemd", "--native", "off"])
        note = self.root / "user.txt"

        def start(*cmd):
            if cmd[0] == "start":
                if modified:
                    note.write_text("preserve")
                raise RuntimeError("start failed")

        with (patch.object(Path, "home", return_value=self.home), patch.object(manage, "check_timer"),
              patch.object(manage, "ctl", side_effect=start)):
            for modified in (False, True):
                with self.subTest(modified=modified):
                    with self.assertRaisesRegex(ValueError if modified else RuntimeError,
                                                "user.txt" if modified else "start failed"):
                        manage.install(self.root, args)
                    self.assertEqual(self.root.exists(), modified)
                    self.assertFalse((self.home / ".config").exists())
                    self.assertFalse(list(self.home.glob(".kv-stage*")))
            self.assertEqual(note.read_text(), "preserve")
            note.rename(self.home / "saved.txt")
            record = manage.metadata(self.root)
            with patch.object(manage.subprocess, "run") as show:
                show.return_value.stdout = b"active\n"
                with self.assertRaisesRegex(ValueError, "unconfirmed state"):
                    manage.uninstall(self.root, record, False)
                self.assertTrue(self.root.exists())
                show.return_value.stdout = b"inactive\n"
                self.assertEqual(manage.uninstall(self.root, record, True)["plan"], "uninstall")
                self.assertTrue(manage.uninstall(self.root, record, False)["changed"])
                self.assertFalse(self.root.exists())
            self.assertEqual((self.home / "saved.txt").read_text(), "preserve")

    @unittest.skipUnless(sys.platform == "linux", "Linux user units")
    def test_timer_rollback_clean_and_foreign_unit(self):
        ctl = self.home / "systemctl"
        ctl.write_text('#!/bin/sh\necho "$@" >> "$HOME/commands"\n'
                       'if [ "$2" = "$FAIL_AT" ]; then exit 2; fi\nexit 0\n')
        ctl.chmod(0o700)
        self.env["PATH"] = str(self.home) + ":" + self.env["PATH"]
        opts = ("install", "--log", LOG, "--systemd", "--native", "off")
        self.env["FAIL_AT"] = "start"
        self.call(*opts, fail=True)
        self.assertFalse(self.root.exists())
        self.assertFalse((self.home / ".config").exists())
        self.assertFalse(list(self.home.glob(".kv-stage*")))
        self.env["FAIL_AT"] = ""
        timer = self.call(*opts)["timer"]
        link = self.home / ".config/systemd/user" / timer
        self.assertTrue(link.is_symlink())
        self.assertIn("ExecStart=", (self.root / "poll.service").read_text())
        self.call("doctor")
        self.env["FAIL_AT"] = "stop"
        self.call("uninstall", fail=True)
        self.assertTrue(link.exists())
        self.env["FAIL_AT"] = ""
        link.unlink()
        link.write_text("someone else")
        self.call("uninstall", "--dry-run", fail=True)
        self.call("uninstall", fail=True)
        self.assertEqual(link.read_text(), "someone else")
        link.unlink()
        link.symlink_to(self.root / "poll.timer")
        self.call("uninstall")
        self.assertFalse((self.home / ".config").exists())
        self.assertIn("--user stop kv-shadow-", (self.home / "commands").read_text())

    @unittest.skipUnless(sys.platform == "linux", "Linux direct I/O")
    def test_tier_and_writer_lock(self):
        args = ("install", "--manifest", TIER, "--disk-mib", "4", "--cpu-mib", "8",
                "--native", os.environ.get("KV_TEST_NATIVE", "off"))
        self.call(*args, "--vllm-python", str(self.home / "none"), fail=True)
        self.assertEqual(list(self.home.iterdir()), [])
        self.call(*args, "--disk-mib", "99999999999", fail=True)
        info = self.call(*args)
        self.assertEqual(info["kv_policy"], "vllm_cpu_nvme")
        cfg = json.loads(Path(info["connector"]).read_text())["kv_connector_extra_config"]
        self.assertEqual(cfg["cpu_bytes_to_use"], 8 << 20)
        tier = cfg["secondary_tiers"][0]
        self.assertEqual(tier["module_path"], "kvshadow.nvme.plugin")
        arena = Path(tier["root_dir"]) / "arena"
        self.assertGreaterEqual(arena.stat().st_blocks * 512, 4 << 20)
        code = """
import sys
sys.path.insert(0,sys.argv[1])
from kvshadow.nvme.arena import Arena
a=Arena(sys.argv[2], 4096, sys.argv[3])
data=memoryview(bytearray(4096))
a.transfer([b'test'],[0],data,True)
a.close()
"""
        subprocess.run([sys.executable, "-I", "-c", code, self.root,
                        tier["root_dir"], tier["generation"]], check=True, cwd=self.home)
        with arena.open("rb") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            self.assertIn("in use", self.call("uninstall", fail=True)["error"])
            self.assertTrue(arena.exists())
        extra = arena.parent / "index.sqlite-wal"
        extra.write_bytes(b"not a managed WAL")
        self.call("uninstall", fail=True)
        extra.unlink()
        log = arena.parent / "io.jsonl"
        saved = self.home / "saved"
        log.rename(saved)
        log.write_text("another log")
        self.call("uninstall", fail=True)
        self.assertEqual(log.read_text(), "another log")
        log.unlink()
        saved.rename(log)
        self.call("uninstall", installed=True)
        self.assertEqual(list(self.home.iterdir()), [])

    @unittest.skipUnless(sys.platform == "linux", "Linux direct I/O")
    def test_index_lock_reopen_corruption_and_python_reader(self):
        from kvshadow.nvme.arena import Arena
        path = self.home / "arena"
        with path.open("xb") as f:
            os.posix_fallocate(f.fileno(), 0, 4 * 4096)
        a = Arena(self.home, 256, "first")
        with self.assertRaises(BlockingIOError):
            Arena(self.home, 256, "first")
        src = memoryview(os.urandom(256 * 4))
        a.transfer([b"a", b"b", b"c", b"d"], range(4), src, True)
        a.transfer([b"e"], [0], src, True)
        a.close()
        with self.assertRaises(ValueError):
            Arena(self.home, 256, "wrong")
        with path.open("r+b") as f:
            f.seek(4096)
            f.write(bytes([src[256] ^ 1]))
        b = Arena(self.home, 256, "first")
        self.addCleanup(b.close)
        self.assertNotIn(b"a", b.index)
        dst = memoryview(bytearray(len(src)))
        b.transfer([b"e"], [0], dst, False)
        self.assertEqual(src[:256], dst[:256])
        with self.assertRaisesRegex(OSError, "damaged"):
            b.transfer([b"b"], [1], dst, False)
        self.assertNotIn(b"b", b.index)
