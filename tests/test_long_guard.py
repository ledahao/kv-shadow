"""Exercise node guards without network, CUDA, service processes or real model files."""

import hashlib
import json
import os
import runpy
import socket
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
FLEET = ROOT / "bench/fleet"


class Guards(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        self.addCleanup(os.umask, os.umask(0o077))
        (self.root / "node.py").write_bytes((FLEET / "node.py").read_bytes())
        (self.root / "candidate").write_bytes(b"placeholder")
        self.settings = types.ModuleType("settings")
        self.settings.root = self.root
        self.settings.config = dict(
            protocol="long-v3",
            ports=[9002],
            bootstrap_port=18620,
            hosts=[socket.gethostname()],
            fleet=str(self.root / "test.conf"),
            extra_args=[],
            candidate_sha256=hashlib.sha256(b"placeholder").hexdigest(),
            engine_root=str(self.root),
            short_workdir=str(self.root / "prior"),
        )
        self.popen = Mock()
        self.queries = {"ss": "", "nvidia-smi": "", "ps": ""}
        self.mock(patch.dict(sys.modules, settings=self.settings))
        self.mock(patch("subprocess.Popen", self.popen))
        self.mock(
            patch("subprocess.check_output", side_effect=lambda cmd, **kw: self.queries[cmd[0]])
        )
        original = open
        mem = self.root / "mem"
        mem.write_text("MemAvailable: 125000000 kB\n")
        self.handles = []

        def track(path, *a, **kw):
            handle = original(mem if path == "/proc/meminfo" else path, *a, **kw)
            self.handles.append(handle)
            self.addCleanup(handle.close)
            return handle

        self.mock(patch("builtins.open", new=track))

    def mock(self, patcher):
        patcher.start()
        self.addCleanup(patcher.stop)

    def node(self, rows="1024", sha=None):
        argv = ["node.py", "0", "shared1024", rows, sha or self.settings.config["candidate_sha256"]]
        try:
            with patch.object(sys, "argv", argv):
                runpy.run_path(str(self.root / "node.py"))
        finally:
            # Each real invocation ends the child process and releases its flock.
            for handle in self.handles:
                handle.close()

    def test_busy_conditions(self):
        for cmd, value in (
            ("ss", "LISTEN 0 100 *:9002 *:*"),
            ("ss", "LISTEN 0 100 *:18621 *:*"),
            ("ps", "123 dsgb10_rank"),
            ("nvidia-smi", "321"),
        ):
            with (
                self.subTest(cmd=cmd),
                patch.dict(self.queries, {cmd: value}),
                self.assertRaisesRegex(SystemExit, "host busy"),
            ):
                self.node()
        (self.root / "mem").write_text("MemAvailable: 80000000 kB\n")
        with self.assertRaisesRegex(SystemExit, "host busy"):
            self.node()
        self.popen.assert_not_called()

    def test_bad_profile_and_hash(self):
        with self.assertRaisesRegex(SystemExit, "Wrong prefill"):
            self.node("512")
        with self.assertRaisesRegex(SystemExit, "binary mismatch"):
            self.node(sha="0" * 64)
        self.popen.assert_not_called()

    def test_services_return(self):
        child = self.popen.return_value
        child.pid = 800
        child.poll.return_value = None

        def foreign(*args):
            self.queries["nvidia-smi"] = "800\n901"
            return ([], [], [])

        with patch("select.select", side_effect=foreign):
            self.node()
        cmd = self.popen.call_args.args[0]
        self.assertEqual(cmd[0], str(self.root / "candidate"))
        for flag, want in [
            ("--big-slots", "4"),
            ("--max-ctx", "1048576"),
            ("--slots", "16"),
            ("--disk-gib", "0"),
            ("--keep-gib", "0"),
            ("--session-gib", "1"),
        ]:
            self.assertEqual(cmd[cmd.index(flag) + 1], want)
        child.terminate.assert_called_once()
        child.wait.assert_called_once_with(5)

    def test_missing_short_run_never_starts(self):
        serve = types.ModuleType("serve_test")
        serve.Engine = Mock()
        self.mock(patch.dict(sys.modules, serve_test=serve))
        self.mock(patch.dict(os.environ, KV_RUN_FLEET="1", KV_RUN_LONG="1"))
        self.mock(patch.object(sys, "path", [str(FLEET), *sys.path]))
        with patch("time.sleep", side_effect=SystemExit), self.assertRaises(SystemExit):
            runpy.run_path(str(FLEET / "coord.py"))
        self.assertEqual(json.loads((self.root / "gate.json").read_text())["state"], "waiting")
        self.popen.assert_not_called()
        serve.Engine.assert_not_called()
