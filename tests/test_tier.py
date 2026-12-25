import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench.tier_gpu import evidence
from kvshadow.tier import Tier, path, prefix


class TestTier(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.keys = [prefix("test", "revision", str(i), [1, 2]) for i in range(4)]
        self.store = Tier(self.root, 8, 8192, reserve=0)
        self.addCleanup(self.store.close)

    def test_limits(self):
        a, b, c, d = self.keys
        t = self.store
        self.assertFalse(t.put(d, b"too large"))
        self.assertTrue(t.put(a, b"12345"))
        self.assertFalse(t.put(a, b"12345"))
        self.assertTrue(t.put(b, b"12345"))
        self.assertNotIn(a, t.hot)
        self.assertEqual(t.get(b), b"12345")
        self.assertTrue(t.put(c, b"12345"))
        self.assertEqual(len(list(self.root.glob("*.kv"))), 2)
        self.assertEqual(len(t.hot), 1)

    def test_scope(self):
        with self.assertRaises(BlockingIOError):
            Tier(self.root, 8, 8192)
        with self.assertRaises(ValueError):
            self.store.get("../x")
        self.assertNotEqual(self.keys[0], prefix("other", "revision", "0", [1, 2]))
        self.assertIsNone(self.store.get(self.keys[0], 1))

    def test_corruption(self):
        k = self.keys[0]
        self.store.put(k, b"abc")
        self.store.evict(k)
        p = path(self.root, k)
        p.write_bytes(bytes(4096))
        with (
            patch("os.O_DIRECT", 0, create=True),
            patch("os.preadv", return_value=4096, create=True),
        ):
            self.assertIsNone(self.store.get(k))
        self.assertFalse(p.exists())

    def test_proof(self):
        p = self.root / "events"
        p.write_text("1 store key\n2 early key\n4 hit key\n")
        evidence(self.root, "key", 3, True)
        with self.assertRaises(RuntimeError):
            evidence(self.root, "key", 2, True)
        with self.assertRaises(RuntimeError):
            evidence(self.root, "key", 3, False)
        p.write_text("2 store key\n1 early key\n4 hit key\n")
        with self.assertRaises(RuntimeError):
            evidence(self.root, "key", 3, True)
