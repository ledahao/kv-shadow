"""Differential tests for the bounded JSONL decoder and group proofs."""
import hashlib
import json
import random
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from examples.demo import events
from kvshadow.control import Control, prediction_keys
from kvshadow.layout import Layout
from kvshadow.wire import MAX_LINE, Prefix, Sequence, decode


class WireTests(unittest.TestCase):
    def setUp(self):
        self.keys = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(2048)]
        self.now = int(time.time()*1000)
        self.seq = Sequence(self.now)
        self.scope = "c"*64
        self.index = {self.scope: self.seq}
        for i in range(0, len(self.keys), 37):
            self.seq.extend(self.keys[i:i+37])

    def unpack(self, raw):
        msg = decode(raw, self.index)
        return prediction_keys(msg, 8, 131073, self.seq, self.now)

    def test_standard_equivalence(self):
        for mode in ("hashes", "hashes_hex"):
            for sep in (None, (",", ":"), (",  ", " : ")):
                for length in (0, 511, 512, 513, 1023, 1024, 2047, 2048):
                    keys = self.keys[:length]+["e"*64]
                    data = keys if mode == "hashes" else "".join(keys)
                    event = dict(op="predict", scope=self.scope, **{mode:data}, base="east")
                    raw = json.dumps(event, separators=sep).encode()
                    self.assertEqual(self.unpack(raw), keys)
                    if length >= 512 and sep != (",  ", " : "):
                        self.assertIsInstance(decode(raw, self.index)["hashes"], Prefix)
                    raw = json.dumps(event, sort_keys=True, indent=1).encode()
                    self.assertEqual(self.unpack(raw), keys)
                    raw = json.dumps(event, sort_keys=True).encode()
                    self.assertEqual(self.unpack(raw), keys)
                    if length >= 512:
                        self.assertIsInstance(decode(raw, self.index)["hashes"], Prefix)

    def test_invalid_empty_and_nonfinite(self):
        prefix = json.dumps(dict(op="predict", scope=self.scope, hashes=self.keys)).encode()
        for bad in (prefix[:-1], prefix+b"extra", prefix[:-2]+b',]}',
                    prefix[:-1]+b',"hashes":[]}', prefix[:-1]+b',"hashes_hex":""}',
                    prefix[:-1]+b',"x":NaN}', prefix[:-1]+b',"x":1e9999}',
                    prefix[:-1]+b',"scope":"other"}', b" "*MAX_LINE+b"1"):
            with self.assertRaises(ValueError):
                decode(bad, self.index)
        for tail in ["x"*64, "", self.keys[0], "A"*64, "0"*63]:
            for fields in [dict(hashes=self.keys+[tail]), dict(hashes_hex="".join(self.keys)+tail)]:
                if fields.get("hashes_hex") and not tail:
                    continue
                raw = json.dumps(dict(op="predict", scope=self.scope, **fields)).encode()
                with self.assertRaises(ValueError):
                    self.unpack(raw)

    def test_no_cross_scope_or_nested_substitution(self):
        for event in [dict(op="predict", scope="e"*64, hashes=self.keys),
                      dict(op="predict", scope=self.scope, nested=dict(hashes=self.keys)),
                      dict(op="store", scope=self.scope, hashes=self.keys),
                      dict(op="predict", scope=self.scope, tag='"hashes": ["', hashes=self.keys)]:
            raw = json.dumps(event).encode()
            self.assertEqual(decode(raw, self.index), json.loads(raw))
        event = dict(op="predict", scope=self.scope, hashes=self.keys)
        raw = json.dumps(event).encode()
        parsed = decode(raw, self.index)
        self.assertIsInstance(parsed["hashes"], Prefix)
        with self.assertRaises(ValueError):
            prediction_keys(parsed, 8, 131073, self.seq, self.now+90000)
        with self.assertRaises(ValueError):
            prediction_keys(parsed, 8, 131073, Sequence(self.now), self.now)
        with patch("kvshadow.wire.time.time", return_value=(self.now+90010)/1000):
            self.assertEqual(decode(raw, self.index), event)

    def test_randomized_matches_and_invalidations(self):
        cfg = json.loads((Path(__file__).resolve().parents[1]/"examples/control.json.in").read_text())
        cfg["block_tokens"] = 8
        layout = Layout(8, [dict(id=0,tokens=16,window=3),dict(id=7,tokens=32),dict(id=9,tokens=8)])
        cfg["sources"]["west"].update(protocol=2,layout_id=layout.signature,groups=layout.export())
        ctl = Control(cfg)
        self.addCleanup(ctl.close)
        east, west, *batch, q, _, _ = events()
        for e in (east,west):
            ctl.handle(e)
        def store(gid, rank, pos=0, drop=False):
            stride = layout.ids[gid].tokens//8
            data = self.keys[stride-1::stride]
            rec = dict(batch[rank], group=gid, layout_id=layout.signature, op="drop" if drop else "store",
                       hashes=data[pos:pos+1] if drop else data[pos:], parent=data[pos-1] if pos else "")
            ctl.handle(rec)
        for gid in (7,9,0):
            for rank in range(8):
                store(gid,rank)
        self.assertEqual(len(ctl.syntax[self.scope].verified), 2)
        rng = random.Random(316)
        for i in range(60):
            if i == 10:
                store(7, 4, 200, True)
            elif i == 20:
                store(7, 4)
            elif i == 30:
                store(9, 3, 1200, True)
            elif i == 40:
                store(9, 3)
            elif i == 50:
                store(0, 2, 1023, True)
            cut = rng.randrange(512,len(self.keys)) if i%2 else len(self.keys)
            hashes = self.keys[:cut]+["e"*64]
            raw = json.dumps(dict(q, hashes=hashes, input_tokens=16400, ticket=f"{i*2:064x}")).encode()
            fast = decode(raw, ctl.syntax)
            self.assertIsInstance(fast["hashes"], Prefix)
            ctl.index.recent.clear()
            observed = ctl.handle(fast)
            ctl.index.recent.clear()
            slow = ctl.handle(dict(json.loads(raw),ticket=f"{i*2+1:064x}"))
            self.assertEqual(observed, slow)
            if 10 <= i < 20 and i%2 == 0:
                self.assertEqual(observed["matched_tokens"], 6400)
        with patch("kvshadow.catalog.time.time", return_value=self.now//1000+91):
            self.assertEqual(ctl.match("west", "STORAGE", self.scope, self.keys, 2048), 0)
        ctl.handle(dict(batch[-1], op="reset"))
        self.assertFalse(ctl.projections)
        self.assertFalse(ctl.index.run_ids)
