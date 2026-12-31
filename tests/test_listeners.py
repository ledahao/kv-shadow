"""Installed V6 and route CLI tests. Private sockets and synthetic IDs only."""
import hashlib
import json
import os
import select
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from kvshadow.local import Writer

REPO = Path(__file__).resolve().parents[1]


class Listeners(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.env = dict(os.environ, HOME=str(self.root), KV_SHADOW_OFFLINE="1",
                        KV_SHADOW_PYTHON=sys.executable)
        self.env.pop("KV_SHADOW_RUNTIME_ARCHIVE", None)
        self.tool = self.root / ".kv-shadow/kv-shadow"
        self.call(REPO / "kv-shadow", "install", "--hardware", "gb10")
        self.folder = self.root / "external"
        self.folder.mkdir(mode=0o700)
        self.address = self.folder / "publish.sock"
        self.aggregate = self.folder / "summary.json"
        self.lexicon = self.root / "tokens"
        self.lexicon.write_bytes(b"test")
        self.binary = self.root / "fixture"
        self.binary.write_text(f"#!{sys.executable}\n"
                               "import sys\n"
                               "with open(sys.argv[1], 'rb') as f: assert f.read()==b'test'\n"
                               "for line in sys.stdin: print([1,2,3],flush=True)\n")
        self.binary.chmod(0o700)
        self.sink = [self.tool, "agent-sink", self.folder, "--binary", self.binary,
                     "--tokenizer", self.lexicon, "--sha256", hashlib.sha256(b"test").hexdigest(),
                     "--model", "m"]
        self.request = dict(ticket="y"*32, model="m", count=3, scope="a"*64,
                            request=dict(model="m", message="private-text"))

    def call(self, *cmd, fail=False):
        proc = subprocess.run(cmd, env=self.env, cwd=self.root, capture_output=True, timeout=15)
        self.assertEqual(proc.returncode, int(fail), (proc.stdout, proc.stderr))
        return json.loads(proc.stdout)

    def start(self, *cmd):
        proc = subprocess.Popen(cmd, env=self.env, cwd=self.root, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, bufsize=0)
        def cleanup():
            if proc.poll() is None:
                proc.kill()
            proc.communicate(timeout=5)
        self.addCleanup(cleanup)
        self.read(proc, "ready")
        return proc

    def read(self, proc, state):
        self.assertTrue(select.select([proc.stdout], [], [], 10)[0], state)
        line = proc.stdout.readline()
        self.assertTrue(line, state)
        event = json.loads(line)
        self.assertEqual(event["state"], state, event)
        self.assertEqual(event["ok"], state != "timed_out")
        return event

    def send(self, message):
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(3)
            client.connect(str(self.address))
            raw = message if isinstance(message, bytes) else json.dumps(message).encode()
            client.sendall(raw + b"\n")
            self.assertEqual(client.recv(1), b"")

    def test_feedback_only_drain_then_release_and_uninstall(self):
        proc = self.start(*self.sink, "--drain-seconds", "6")
        initial = json.loads(self.aggregate.read_bytes())
        self.assertEqual((initial["state"], initial["pending"]), ("running", 0))
        self.assertIsNone(initial["recall_pct"])
        self.send(self.request)
        self.assertEqual(json.loads(self.aggregate.read_bytes())["pending"], 1)
        self.assertIn("drain", self.call(self.tool, "uninstall", "--dry-run", fail=True)["error"])
        proc.terminate()
        self.assertEqual(self.read(proc, "draining")["pending"], 1)
        proc.terminate()
        with self.assertRaisesRegex(ValueError, "writer"):
            Writer(self.folder)
        self.send(dict(self.request, ticket="z"*32))
        self.send(b'{"ticket":"' + b"y"*32 + b'","count":3,"cached":3,"cached":0}')
        self.send(dict(ticket="y"*32, count=4, cached=2))
        self.assertEqual(json.loads(self.aggregate.read_bytes())["pending"], 1)
        self.send(dict(ticket="y"*32, count=3, cached=0))
        self.assertEqual(self.read(proc, "drained")["pending"], 0)
        self.assertEqual(proc.wait(timeout=5), 0)
        data = json.loads(self.aggregate.read_bytes())
        self.assertEqual((data["verified"], data["scored"], data["rejected_during_drain"]), (1, 1, 1))
        self.assertEqual((data["state"], data["pending"], data["skipped"]), ("drained", 0, 1))
        self.assertNotIn("private-text", self.aggregate.read_text())
        self.assertNotIn("y"*32, self.aggregate.read_text())
        self.assertFalse(self.address.exists())
        with Writer(self.folder):
            pass
        self.call(*self.sink, fail=True)
        self.call(self.tool, "unstall")
        self.assertEqual(data, json.loads(self.aggregate.read_bytes()))
        self.assertTrue(self.binary.is_file() and self.lexicon.is_file())

    def test_timeout_is_not_clean_drain(self):
        proc = self.start(*self.sink, "--drain-seconds", "1")
        self.send(self.request)
        start = time.monotonic()
        proc.terminate()
        self.read(proc, "draining")
        self.assertEqual(self.read(proc, "timed_out")["pending"], 1)
        self.assertEqual(proc.wait(timeout=4), 1)
        self.assertLess(time.monotonic()-start, 5)
        data = json.loads(self.aggregate.read_bytes())
        self.assertEqual(data["state"], "timed_out")
        self.assertIsNone(data["hit_accuracy_pct"])
        self.assertFalse(self.address.exists())
        self.call(self.tool, "uninstall")
        self.assertTrue(self.aggregate.is_file())

    def test_drain_during_tokenizer_eof_scores_only_previous_ticket(self):
        self.check_unavailable_tokenizer("lost")

    def test_tokenizer_timeout_does_not_shorten_a_longer_drain(self):
        self.check_unavailable_tokenizer("timeout")

    def check_unavailable_tokenizer(self, reason):
        self.binary.write_text(
            f"#!{sys.executable}\nimport pathlib,sys,time\n"
            "sys.stdin.readline()\nprint([1,2,3], flush=True)\nsys.stdin.readline()\n"
            "root = pathlib.Path(__file__).parent\n(root/'waiting').touch()\n"
            "while not (root/'release').exists(): time.sleep(.01)\n")
        proc = self.start(*self.sink, "--drain-seconds", "10")
        self.send(self.request)
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(8)
            client.connect(str(self.address))
            client.sendall(json.dumps(dict(self.request, ticket="z"*32)).encode()+b"\n")
            deadline = time.monotonic() + 3
            while not (self.root/"waiting").exists():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.01)
            proc.terminate()
            if reason == "lost":
                (self.root/"release").touch()
            self.assertEqual(client.recv(1), b"")
        self.assertEqual(self.read(proc, "draining")["pending"], 1)
        self.send(dict(ticket="y"*32, count=3, cached=0))
        self.assertEqual(self.read(proc, "drained")["pending"], 0)
        self.assertEqual(proc.wait(timeout=5), 0)
        data = json.loads(self.aggregate.read_bytes())
        self.assertEqual((data["verified"], data["scored"], data["skipped"],
                          data[f"tokenizer_{reason}_during_drain"]), (1, 1, 1, 1))
        self.assertFalse(self.address.exists())
        with Writer(self.folder):
            pass
        self.call(self.tool, "uninstall")

    def test_eof_during_partial_write_keeps_old_feedback_and_drain_lock(self):
        # A large second frame cannot fit in the pipe. Close stdout while
        # keeping stdin open so the writer sees readable EOF, not EPIPE.
        self.binary.write_text(
            f"#!{sys.executable}\nimport os,pathlib,sys,time\n"
            "sys.stdin.buffer.readline()\nprint([1,2,3],flush=True)\nsys.stdin.buffer.read(1)\n"
            "root = pathlib.Path(__file__).parent\n(root/'waiting').touch()\n"
            "while not (root/'release').exists(): time.sleep(.01)\n"
            "os.close(1)\ntime.sleep(12)\n")
        proc = self.start(*self.sink, "--drain-seconds", "6")
        self.send(self.request)
        event = dict(self.request, ticket="z"*32, request=dict(model="m", body="x"*(2 << 20)))
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(4)
            client.connect(str(self.address))
            client.sendall(json.dumps(event).encode()+b"\n")
            deadline = time.monotonic()+4
            while not (self.root/"waiting").exists():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.01)
            proc.terminate()
            (self.root/"release").touch()
            self.assertEqual(client.recv(1), b"")
        self.assertEqual(self.read(proc, "draining")["pending"], 1)
        with self.assertRaisesRegex(ValueError, "writer"):
            Writer(self.folder)
        self.send(dict(ticket="y"*32, count=3, cached=1))
        self.assertEqual(self.read(proc, "drained")["pending"], 0)
        self.assertEqual(proc.wait(timeout=5), 0)
        data = json.loads(self.aggregate.read_bytes())
        self.assertEqual((data["verified"], data["scored"], data["tokenizer_lost_during_drain"],
                          data["skipped"]), (1, 1, 1, 1))
        self.assertFalse(self.address.exists())
        with Writer(self.folder):
            pass
        self.call(self.tool, "uninstall")

    def test_invalid_or_duplicate_forecasts_never_reach_tokenizer(self):
        # Fail hard if another request reaches the shared tokenizer.
        self.binary.write_text(f"#!{sys.executable}\nimport sys\n"
                               "sys.stdin.readline()\nprint([1,2,3],flush=True)\n"
                               "if sys.stdin.readline(): sys.exit(3)\n")
        proc = self.start(*self.sink)
        self.send(self.request)
        other = dict(self.request, ticket="z"*32)
        for event in (self.request, dict(other, scope="wrong"), dict(other, count=True),
                      dict(other, request=dict(model="other")), dict(other, count=131074)):
            self.send(event)
        self.send(dict(ticket=self.request["ticket"], count=3, cached=2))
        proc.terminate()
        self.read(proc, "draining")
        self.read(proc, "drained")
        self.assertEqual(proc.wait(timeout=5), 0)
        data = json.loads(self.aggregate.read_text())
        self.assertEqual((data["verified"], data["skipped"], data["scored"]), (1, 5, 1))
        self.call(self.tool, "uninstall")

    def test_exit_after_prediction_does_not_leave_running_summary(self):
        self.binary.write_text(f"#!{sys.executable}\nimport sys\n"
                               "sys.stdin.readline()\nprint([1,2,3],flush=True)\n")
        proc = self.start(*self.sink)
        self.send(self.request)
        self.assertEqual(proc.wait(timeout=5), 1)
        data = json.loads(self.aggregate.read_bytes())
        self.assertEqual((data["state"], data["pending"]), ("failed", 1))
        self.assertIsNone(data["hit_accuracy_pct"])
        self.assertFalse(self.address.exists())
        with Writer(self.folder):
            pass
        self.call(self.tool, "uninstall")

    def test_replaced_socket_aborts_drain_and_keeps_foreign_file(self):
        proc = self.start(*self.sink, "--drain-seconds", "8")
        self.send(self.request)
        proc.terminate()
        self.assertEqual(self.read(proc, "draining")["pending"], 1)
        self.address.unlink()
        self.address.write_bytes(b"operator data")
        self.assertEqual(proc.wait(timeout=5), 1)
        failure = json.loads(proc.stdout.readline())
        self.assertFalse(failure["ok"])
        self.assertIn("listener", failure["error"])
        self.assertEqual(self.address.read_bytes(), b"operator data")
        data = json.loads(self.aggregate.read_bytes())
        self.assertEqual((data["state"], data["pending"]), ("failed", 1))
        self.assertIsNone(data["hit_accuracy_pct"])
        with Writer(self.folder):
            pass
        self.call(self.tool, "uninstall")

    def test_idle_foreign_summary_fails_closed_and_releases_owner(self):
        for mode in ("replace", "remove", "draining"):
            with self.subTest(mode=mode):
                proc = self.start(*self.sink)
                self.send(self.request)
                if mode == "draining":
                    proc.terminate()
                    self.read(proc, "draining")
                if mode == "remove":
                    self.aggregate.unlink()
                else:
                    note = self.folder / "new"
                    note.write_bytes(b"operator notes")
                    note.replace(self.aggregate)
                self.assertEqual(proc.wait(timeout=4), 1)
                self.assertFalse(json.loads(proc.stdout.readline())["ok"])
                self.assertFalse(self.address.exists())
                if mode == "remove":
                    self.assertFalse(self.aggregate.exists())
                else:
                    self.assertEqual(self.aggregate.read_bytes(), b"operator notes")
                    self.aggregate.unlink()
                with Writer(self.folder):
                    pass
        self.call(self.tool, "uninstall")

    def test_route_exits_on_missing_socket(self):
        proc = self.start(self.tool, "route", self.folder)
        (self.folder / "route.sock").unlink()
        self.assertEqual(proc.wait(timeout=5), 1)
        self.assertFalse(json.loads(proc.stdout.readline())["ok"])
        self.assertEqual(list(self.folder.iterdir()), [])
        self.call(self.tool, "uninstall")

    def test_tokenizer_integrity_and_early_exit(self):
        self.lexicon.write_bytes(b"unexpected")
        self.assertIn("mismatch", self.call(*self.sink, fail=True)["error"])
        self.assertFalse(self.address.exists())
        self.lexicon.write_bytes(b"test")
        self.binary.write_text("#!/bin/sh\nexit 1\n")
        failed = subprocess.run(self.sink, env=self.env, cwd=self.root, capture_output=True, timeout=8)
        self.assertEqual(failed.returncode, 1)
        self.assertFalse(json.loads(failed.stdout.splitlines()[-1])["ok"])
        self.assertFalse(self.address.exists())
        self.call(self.tool, "uninstall")

    def test_route_lock_and_dedicated_directories(self):
        self.call(self.tool, "route", self.tool.parent / "run", fail=True)
        self.call(self.tool, "control", REPO / "examples/control.json.in",
                  "--nexus-dir", self.tool.parent / "run", fail=True)
        proc = self.start(self.tool, "route", self.folder)
        self.call(*self.sink, fail=True)
        self.assertTrue((self.folder / "route.sock").is_socket())
        self.assertIn("drain", self.call(self.tool, "uninstall", fail=True)["error"])
        proc.terminate()
        self.read(proc, "stopped")
        self.assertEqual(proc.wait(timeout=5), 0)
        self.assertEqual(list(self.folder.iterdir()), [])
        self.call(self.tool, "uninstall")
