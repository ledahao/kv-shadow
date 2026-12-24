"""Local lifecycle tests. No production traffic, system units, or real platform changes."""
import fcntl
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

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

    def test_standalone_spark_nexus_and_repeated_teardown(self):
        params = ("--native", "off", "--log", LOG, "--asset", ASSET)
        self.assertFalse(self.call("install", *params, "--dry-run")["changed"])
        self.assertEqual(list(self.home.iterdir()), [])
        self.assertTrue(self.call(*params, script="install.sh")["changed"])
        self.assertFalse(self.call("install", *params)["changed"])
        self.call("install", "--port", 9021, fail=True)
        self.assertEqual(self.root.stat().st_mode & 0o777, 0o700)
        result = self.call("doctor", installed=True)
        self.assertFalse(result["inference_modified"])
        self.call("sample", installed=True)
        feed = json.loads(Path(result["feed"]).read_text())
        self.assertEqual(feed["schema"], "ardelva.kv.v1")
        self.assertEqual(feed["asset"], json.loads(ASSET.read_text()))
        self.assertTrue(self.call("uninstall", "--dry-run")["installed"])
        self.assertTrue(self.call(installed=True, script="unstall.sh")["changed"])
        self.assertFalse(self.call(script="uninstall.sh")["changed"])
        self.assertEqual(list(self.home.iterdir()), [])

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
            self.assertFalse(seen)
            thread = threading.Thread(target=http.handle_request, daemon=True)
            thread.start()
            self.call("sample")
            thread.join(timeout=3)
            self.assertEqual(seen, ["/metrics"])
        self.call("sample", fail=True)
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

    def test_runtime_archive_rejected_before_unpack(self):
        archive = self.home / "not-python.tgz"
        archive.write_text("invalid")
        self.env["KV_SHADOW_RUNTIME_ARCHIVE"] = str(archive)
        self.assertIn("checksum", self.call("install", fail=True)["error"])
        self.assertEqual(list(self.home.iterdir()), [archive])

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
        for rel in ("kvshadow/nvme/plugin.py", "docs/install.md", "examples/kv-tier.json.in"):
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
