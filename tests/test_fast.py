import json
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path

from kvshadow.blocks import chain
from kvshadow.fast import Matcher
from kvshadow.route import Server, advice
from kvshadow.tier import path


class Fast(unittest.TestCase):
    def test_epoch(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / str(i) for i in range(8)]
            scope = ("a", "b", "c")
            ids = list(range(65))
            keys = list(chain(*scope, ids, 16))
            for root in roots:
                root.mkdir()
                for k in keys:
                    path(root, k).write_bytes(b"x")
            m = Matcher(roots, 100)
            self.addCleanup(m.close)
            self.assertEqual(m.match(scope, ids, 16), 64)
            self.assertEqual(m.match(scope, ids, 16, 16), 48)
            self.assertEqual(m.match(scope, ids[:64], 16), 48)
            self.assertEqual(m.match(("z", "b", "c"), ids, 16), 0)
            path(roots[7], keys[1]).unlink()
            self.assertEqual(m.match(scope, ids, 16), 16)

    def test_nexus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            key = "a" * 64
            item = dict(
                schema="kv-shadow.advice.v2",
                input_tokens=512,
                matched_tokens=0,
                estimated_ttft_ms=80,
                rank_count=1,
                observed_unix=time.time(),
            )
            record = advice(
                key,
                "m",
                dict(
                    east=item,
                    west=dict(item, matched_tokens=480, rank_count=8, estimated_ttft_ms=25),
                ),
            )
            (root / key).write_text(json.dumps(record))
            with Server(root) as s:
                t = threading.Thread(target=s.handle_request)
                t.start()
                with socket.socket(socket.AF_UNIX) as c:
                    c.settimeout(1)
                    c.connect(s.server_address)
                    c.sendall(json.dumps(dict(key=key, model="m")).encode() + b"\n")
                    self.assertEqual(json.loads(c.recv(4096)), record)
                t.join()
