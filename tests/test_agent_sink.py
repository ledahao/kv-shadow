import hashlib
import json
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from kvshadow.agent_sink import Forecast, Sink, tokenize
from kvshadow.local import Writer


class Agent(unittest.TestCase):
    def test_tokens(self):
        f = Forecast("rev","m")
        e = dict(scope="a"*64,model="m",request=dict(model="m"),count=49)
        ids = list(range(49))
        self.assertEqual(f.accept(e,ids),0)
        self.assertEqual(f.accept(e,ids),48)
        self.assertEqual(f.accept(e,ids[:17]+[1]*32),16)
        self.assertEqual(f.accept(dict(e,scope="b"*64),ids),0)
        for bad in [ids[:-1],None,[True]*49]:
            with self.assertRaises(ValueError):
                f.accept(e,bad)
        self.assertEqual(f.stats["verified"],4)

    def test_feedback(self):
        f=Forecast("r","m")
        e=dict(scope="a"*64,model="m",request=dict(model="m"),count=49,ticket="x"*32)
        f.accept(e,list(range(49)))
        f.feedback(dict(ticket=e["ticket"],count=49,cached=0))
        f.feedback(dict(ticket=e["ticket"],count=49,cached=0))
        e["ticket"]="y"*32
        f.accept(e,list(range(49)))
        f.feedback(dict(ticket=e["ticket"],count=49,cached=32))
        self.assertEqual(f.report()["token_exact_pct"],50)
        self.assertEqual(f.report()["hit_accuracy_pct"],100)
        self.assertEqual(f.report()["unmatched"],1)
        self.assertEqual(f.report()["absolute_error"],16)

    def test_rejected_events_preserve_tickets_and_verified_history(self):
        f = Forecast("r", "m")
        event = dict(scope="a"*64, model="m", request=dict(model="m"), count=49, ticket="x"*32)
        ids = list(range(49))
        f.accept(event, ids)
        with self.assertRaises(ValueError):
            f.accept(event, ids[::-1])
        self.assertEqual(f.stats["verified"], 1)
        self.assertEqual(f.accept(dict(event, ticket="y"*32), ids), 48)
        for count, cached in ((48, 32), (49, True), (49, 50)):
            f.feedback(dict(ticket=event["ticket"], count=count, cached=cached))
        self.assertEqual(f.report()["pending"], 2)
        f.feedback(dict(ticket=event["ticket"], count=49, cached=0))
        self.assertEqual(f.report()["scored"], 1)
        self.assertEqual(f.report()["unmatched"], 3)
        self.assertEqual(f.report()["pending"], 1)
        with self.assertRaises(ValueError):
            f.accept(event, ids)
        self.assertEqual(f.report()["verified"], 2)

    def test_owned_summary_and_listener(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            root = Path(folder).resolve()
            summary = root / "summary.json"
            with Writer(root) as owner:
                with Sink(owner, None, "r", "m") as sink:
                    sink.save_summary()
                    sink.save_summary()
                    summary.write_bytes(b"edited by operator")
                    with self.assertRaises(ValueError):
                        sink.save_summary()
                self.assertFalse((root / "publish.sock").exists())
                with self.assertRaises(ValueError):
                    Sink(owner, None, "r", "m")
            self.assertEqual(summary.read_bytes(), b"edited by operator")

    def test_stalled_tokenizer_is_bounded(self):
        with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
            try:
                with self.assertRaises(TimeoutError):
                    tokenize(child, b"x" * (2 << 20), timeout=.05)
            finally:
                child.terminate()

    def test_v6_sigterm_finishes_current_request_and_releases_owner(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            root = Path(folder).resolve()
            binary = root / "fake"
            binary.write_text(f"#!{sys.executable}\n"
                              "import pathlib, sys, time\n"
                              "for line in sys.stdin:\n"
                              "    marker = pathlib.Path(__file__).with_name('processing')\n"
                              "    marker.touch()\n"
                              "    while not marker.with_name('finish').exists(): time.sleep(.01)\n"
                              "    print([1, 2, 3], flush=True)\n")
            binary.chmod(0o700)
            lexicon = root / "synthetic"
            lexicon.write_bytes(b"fixture")
            digest = hashlib.sha256(lexicon.read_bytes()).hexdigest()
            address = root / "publish.sock"
            cmd = [sys.executable, "-B", "-m", "kvshadow.agent_sink", root, binary, lexicon, digest, "m"]
            with subprocess.Popen(cmd, stderr=subprocess.PIPE) as proc:
                def wait_for(path):
                    deadline = time.monotonic() + 7
                    while not path.exists() and proc.poll() is None and time.monotonic() < deadline:
                        time.sleep(.01)
                    self.assertTrue(path.exists(), path)

                try:
                    wait_for(address)
                    with self.assertRaisesRegex(ValueError, "writer"):
                        Writer(root)
                    with socket.socket(socket.AF_UNIX) as client:
                        client.settimeout(2)
                        client.connect(str(address))
                        event = dict(model="m", request=dict(model="m"), scope="a"*64, count=3)
                        client.sendall(json.dumps(event).encode() + b"\n")
                        wait_for(root / "processing")
                        proc.terminate()
                        (root / "finish").touch()
                    _, stderr = proc.communicate(timeout=9)
                    self.assertEqual(proc.returncode, 0, stderr)
                finally:
                    (root / "finish").touch()
                    if proc.poll() is None:
                        proc.kill()
            self.assertFalse(address.exists())
            self.assertEqual(json.loads((root / "summary.json").read_text())["verified"], 1)
            with Writer(root):
                pass

    def test_unavailable_feedback_and_expiry(self):
        from unittest.mock import patch
        f=Forecast("r","m")
        with patch("kvshadow.agent_sink.time.monotonic",return_value=1000):
            f.issue("z"*32,49,32,100)
            f.issue("a"*32,49,32,900)
            f.issue("b"*32,49,32,900)
            f.feedback(dict(ticket="a"*32,count=49,cached=None))
            f.feedback(dict(ticket="a"*32,count=49,cached=0))
            f.feedback(dict(ticket="b"*32,count=49,cached=32))
            r=f.report()
        self.assertEqual((r["expired"],r["unknown_cache"],r["unmatched"],r["scored"]),(1,1,1,1))
        self.assertEqual(r["pending"],0)
        self.assertEqual(r["precision_pct"],100)
        self.assertAlmostEqual(r["scored_per_issued_pct"],100/3)
