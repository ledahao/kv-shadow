"""Replay the observed five-group split-claim lifecycle on a local socket."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from bench.native_readback import fingerprint, verify
from kvshadow.hints import Channel, Inbox
from kvshadow.layout import Layout


class ReadbackTests(unittest.TestCase):
    def test_no_gb10_cpu_fixtures(self):
        with patch.dict(os.environ, KV_SHADOW_HARDWARE="gb10"):
            with self.assertRaisesRegex(ValueError, "NVMe"):
                verify()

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

    def test_claim_trace(self):
        temp = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(temp.cleanup)
        path = Path(temp.name).resolve()
        layout = Layout(256, [dict(id=i, tokens=256, window=2 if i == 0 else None)
                              for i in range(5)])
        inbox = Inbox(path, "a"*64, 4 << 20, 4096, layout)
        client = Channel(path)
        self.addCleanup(inbox.close)
        self.addCleanup(client.close)
        chunks = [[i, (bytes([10+i])*32).hex()] for i in range(5)]
        expected = [(g, bytes.fromhex(h)) for g, h in chunks]
        claims = []
        started, finished = [], []

        def claim(keys, ctx, *, promote):
            claims.append((keys, promote))
            return NS(job=None, pending_keys=keys, missing_keys=[], rejected_keys=[])

        state = "RETRY"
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
        state = "HIT_PENDING"
        poll()
        self.assertEqual(claims, [(expected, True)])
        self.assertFalse(list(client.receipts()))
        state = "HIT"
        poll()
        receipt, = client.receipts()
        self.assertEqual(receipt[0], "b"*64)
        self.assertIs(receipt[2], True)
        self.assertFalse(inbox.pending())
        inbox.next_at = 0
        submit("d"*64, [[3, (b"x"*32).hex()]])
        state = "MISS"
        poll()
        self.assertFalse(list(client.receipts()))
        self.assertEqual(inbox.stats["miss"], 1)
        self.assertEqual(started, finished)
        self.assertEqual(len(finished), 2)
        self.assertFalse(inbox.active)
        self.assertFalse(inbox.finished())
