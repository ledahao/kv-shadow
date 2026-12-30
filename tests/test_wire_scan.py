"""Run the installed optional decoder against standard JSONL and the Python path."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from examples.demo import events
from kvshadow.control import prediction_keys
from kvshadow.hardware import restricted
from kvshadow.wire import LiteralTail, Prefix, Sequence, decode, load_scanner


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform in ("linux", "darwin") and shutil.which("cc")
                     and not restricted(), "requires C11 and an unrestricted host")
class WireScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.home = Path(tmp.name).resolve()
        instance = cls.home / ".kv-shadow"
        cls.tool = instance / "kv-shadow"
        cls.env = dict(os.environ, HOME=str(cls.home), KV_SHADOW_PYTHON=sys.executable,
                       KV_SHADOW_OFFLINE="1")
        cls.env.pop("KV_SHADOW_RUNTIME_ARCHIVE", None)
        setup = subprocess.check_output([ROOT / "kv-shadow", "install", "--native", "off",
                                         "--wire-scan", "required"], env=cls.env)
        cls.native = json.loads(setup)["native"]
        cls.scan = load_scanner(instance / "kvshadow/wire_scan.so")
        cls.keys = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(4096)]

    @classmethod
    def tearDownClass(cls):
        subprocess.check_output([cls.tool, "uninstall"], env=cls.env)
        if cls.tool.parent.exists():
            raise AssertionError("scanner left in installation")

    def test_installed_control(self):
        self.assertEqual(self.native, ["wire_scan"])
        doctor = json.loads(subprocess.check_output([self.tool, "doctor"], env=self.env))
        self.assertEqual(doctor["native"], self.native)
        east, west, *_, query, _, _ = events()
        query.update(hashes=self.keys, input_tokens=131072)
        data = "".join(json.dumps(row)+"\n" for row in (east, west, query)).encode()
        out = subprocess.check_output([self.tool, "control", ROOT / "examples/control.json.in"],
                                      input=data, env=self.env)
        self.assertEqual(json.loads(out.splitlines()[-1])["matched_tokens"], 0)

    def test_exact_and_fallback(self):
        now = int(time.time()*1000)
        seq = Sequence(now)
        seq.extend(self.keys[:1024])
        for field, sep in (("hashes", None), ("hashes", (",", ":")), ("hashes_hex", None)):
            for prior in (None, seq):
                scope = "c"*64
                index = {scope: seq} if prior else {}

                def unpack(raw, scanner):
                    event = decode(raw, index, scanner=scanner)
                    return prediction_keys(event, 8, 131073, prior, now, segmented=True)

                def encode(keys):
                    data = keys if field == "hashes" else "".join(keys)
                    return json.dumps(dict(op="predict", scope=scope, **{field: data}),
                                      separators=sep).encode()

                raw = encode(self.keys)
                fast = unpack(raw, self.scan)
                tail = fast.tail if prior else fast
                self.assertIsInstance(tail, LiteralTail)
                self.assertTrue(tail.scanned)
                self.assertEqual(isinstance(fast, Prefix), bool(prior))
                self.assertEqual(fast[:], self.keys)
                self.assertEqual(unpack(raw, None)[:], self.keys)
                key = self.keys[2000].encode()
                escaped = raw.replace(key, b"\\u00"+key[:1].hex().encode()+key[1:])
                self.assertEqual(unpack(escaped, self.scan)[:], self.keys)
                for bad in (key.upper(), b"\x00"+key[1:], self.keys[0].encode(),
                            self.keys[2001].encode(), key[:-1], b'"'+key[1:]):
                    for scanner in (None, self.scan):
                        with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                            unpack(raw.replace(key, bad), scanner)
                with self.assertRaises(ValueError):
                    unpack(raw[:-1]+b',"scope":"bad"}', self.scan)
                if field == "hashes":
                    with self.assertRaises(ValueError):
                        unpack(raw.replace(b'"]', b'",]'), self.scan)

    def test_expired_scope_scans_every_key_without_reusing_syntax(self):
        now = int(time.time()*1000)
        seq = Sequence(now - 100000)
        seq.extend(self.keys)
        scope = "d"*64
        for name in ("hashes", "hashes_hex"):
            def parse(keys):
                data = keys if name == "hashes" else "".join(keys)
                raw = json.dumps(dict(op="predict", scope=scope, **{name: data})).encode()
                event = decode(raw, {scope: seq}, scanner=self.scan)
                return prediction_keys(event, 8, 131073, seq, now, segmented=True)

            result = parse(self.keys)
            self.assertIsInstance(result, LiteralTail)
            self.assertTrue(result.scanned)
            self.assertEqual(result[:], self.keys)
            for replacement in (self.keys[0], "z"*64):
                with self.assertRaises(ValueError):
                    parse(self.keys[:-1]+[replacement])

    def test_short_fork_scans_and_validates_the_split(self):
        now = int(time.time()*1000)
        seq = Sequence(now)
        seq.extend(self.keys[:2048])
        scope = "c"*64
        for size in (255, 256, 511, 512):
            split = len(seq.hashes) - size
            keys = seq.hashes[:split] + self.keys[-size:]
            raw = json.dumps(dict(op="predict", hashes=keys, scope=scope)).encode()
            msg = decode(raw, {scope: seq}, scanner=self.scan)
            self.assertEqual(msg["hashes"].count, split)
            self.assertEqual(getattr(msg["hashes"].tail, "scanned", False), size >= 256)
            self.assertEqual(prediction_keys(msg, 8, 131073, seq, now), keys)
            pos = raw.index(keys[split].encode())
            for bad in (raw[:pos-3]+b" "+raw[pos-2:],
                        raw.replace(keys[split].encode(), keys[0].encode()),
                        raw.replace(keys[split-1].encode(), b"X"*64)):
                with self.subTest(size=size), self.assertRaises(ValueError):
                    prediction_keys(decode(bad, {scope: seq}, scanner=self.scan),
                                    8, 131073, seq, now)

    def test_probing_limit_and_bounds(self):
        scope = "e"*64
        keys = ["0"*16 + f"{i:08x}" + "0"*40 for i in range(800)]
        raw = json.dumps(dict(op="predict", hashes=keys, scope=scope)).encode()
        event = decode(raw, {}, scanner=self.scan)
        self.assertFalse(event["hashes"].scanned)
        self.assertEqual(prediction_keys(event, 8, 131073, None, 0), keys)
        duplicate = decode(raw.replace(keys[-1].encode(), keys[0].encode()), {}, scanner=self.scan)
        with self.assertRaises(ValueError):
            prediction_keys(duplicate, 8, 131073, None, 0)
        blob = b"0"*(64*16385)
        for begin, stop, width in ((0, len(blob), 64), (0, len(blob)+1, 64),
                                   (1, 65, 65), (1, 1, 64), (1, 66, 64)):
            self.assertEqual(self.scan(blob, len(blob), begin, stop, width, 0), -1)
        self.assertEqual(self.scan(blob, len(blob), 0, 64, 64, 2), -1)
        for invalid in (b'" "', b'",\t"', b'"" "', b'",, "'):
            data = b"a"*64 + invalid + b"b"*64
            self.assertEqual(self.scan(data, len(data), 0, len(data), 64+len(invalid), 1), -1)

    def test_every_byte_and_position(self):
        for pos in range(64):
            for value in range(256):
                key = b"0"*pos + bytes([value]) + b"0"*(63-pos)
                expected = 1 if value in b"0123456789abcdef" else -1
                self.assertEqual(self.scan(key, 64, 0, 64, 64, 0), expected, (pos, value))
