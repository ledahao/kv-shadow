import json
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_failed_bind_preserves_existing_socket_or_file(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp).resolve()
            path = root / "route.sock"
            path.write_bytes(b"user data")
            with self.assertRaises(OSError):
                Server(root)
            self.assertEqual(path.read_bytes(), b"user data")
            path.unlink()
            with Server(root):
                inode = path.stat().st_ino
                with self.assertRaises(OSError):
                    Server(root)
                self.assertEqual(path.stat().st_ino, inode)
                path.unlink()
                path.write_bytes(b"replacement")
            self.assertEqual(path.read_bytes(), b"replacement")

    def test_nexus_does_not_return_a_withdrawn_reply(self):
        from kvshadow.publish import write_reply
        from kvshadow.route import valid_reply

        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp).resolve()
            key = "e"*64
            row = dict(backend="east", input_tokens=17, matched_tokens=0, estimated_ttft_ms=6,
                       rank_count=1)
            write_reply(root, dict(key=key, model="m", stamp_ms=int(time.time()*1000),
                                   choices=[row, dict(row, backend="west")]))

            def invalidate(reply, name):
                (root / key).unlink()
                return valid_reply(reply, name)

            with Server(root) as server, socket.socket(socket.AF_UNIX) as client:
                client.settimeout(2)
                client.connect(server.server_address)
                client.sendall(json.dumps(dict(key=key, model="m")).encode() + b"\n")
                with patch("kvshadow.route.valid_reply", side_effect=invalidate):
                    server.handle_request()
                self.assertFalse((root / key).exists())
                self.assertEqual(client.recv(4096), b"")

    def test_nexus_drops_reply_if_listener_is_replaced_during_read(self):
        from kvshadow.publish import write_reply
        from kvshadow.route import valid_reply

        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp).resolve()
            key = "e"*64
            row = dict(backend="east", input_tokens=17, matched_tokens=0, estimated_ttft_ms=6,
                       rank_count=1)
            write_reply(root, dict(key=key, model="m", stamp_ms=int(time.time()*1000),
                                   choices=[row, dict(row, backend="west")]))
            listener = root / "route.sock"

            def replace(reply, name):
                listener.unlink()
                listener.write_bytes(b"operator")
                return valid_reply(reply, name)

            with Server(root) as server, socket.socket(socket.AF_UNIX) as client:
                client.settimeout(2)
                client.connect(server.server_address)
                client.sendall(json.dumps(dict(key=key, model="m")).encode()+b"\n")
                with patch("kvshadow.route.valid_reply", side_effect=replace):
                    server.handle_request()
                self.assertEqual(client.recv(4096), b"")
            self.assertEqual(listener.read_bytes(), b"operator")

    def test_nexus_rejects_linked_prediction(self):
        from kvshadow.publish import write_reply

        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp).resolve()
            key = "b"*64
            record = dict(key=key, model="m", choices=[], stamp_ms=int(time.time()*1000))
            original = root / "customer"
            original.write_text(json.dumps(record))
            (root / key).symlink_to(original)
            with self.assertRaises(ValueError):
                write_reply(root, record)
            with Server(root) as server:
                with socket.socket(socket.AF_UNIX) as client:
                    client.settimeout(2)
                    client.connect(server.server_address)
                    client.sendall(json.dumps(dict(key=key, model="m")).encode() + b"\n")
                    server.handle_request()
                    self.assertEqual(client.recv(4096), b"")
            self.assertTrue((root / key).is_symlink())
            self.assertEqual(json.loads(original.read_text()), record)

    def test_malformed_or_foreign_prediction_is_not_replaced(self):
        from kvshadow.publish import write_reply

        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp).resolve()
            key = "c"*64
            row = dict(backend="east", input_tokens=17, matched_tokens=0, estimated_ttft_ms=6,
                       rank_count=1)
            data = dict(key=key, model="m", stamp_ms=int(time.time()*1000),
                        choices=[row, dict(row, backend="west")])
            foreign = dict(data, notes="keep")
            (root / key).write_text(json.dumps(foreign))
            with self.assertRaisesRegex(ValueError, "foreign"):
                write_reply(root, data)
            self.assertEqual(json.loads((root / key).read_text()), foreign)
            with Server(root) as server, socket.socket(socket.AF_UNIX) as client:
                client.settimeout(2)
                client.connect(server.server_address)
                client.sendall(json.dumps(dict(key=key, model="m")).encode() + b"\n")
                server.handle_request()
                self.assertEqual(client.recv(4096), b"")
            (root / key).unlink()
            for change in (dict(backend="east"), dict(rank_count=True), dict(matched_tokens=17),
                           dict(input_tokens=19), dict(estimated_ttft_ms=float("nan"))):
                with self.assertRaises(ValueError):
                    write_reply(root, dict(data, choices=[row, dict(data["choices"][1], **change)]))
            self.assertFalse((root / key).exists())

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
