import unittest
from unittest.mock import patch

from kvshadow.catalog import Index
from tools.bench_catalog import request


class Catalog(unittest.TestCase):
    def test_long(self):
        i = Index(":memory:")
        x = request(8)
        for rank in range(8):
            self.assertEqual(i.apply(x), 0)
            i.apply(dict(x, rank=rank, op="store"))
        i.reload()
        self.assertEqual(i.apply(x), 131072)
        self.assertEqual(i.apply(dict(x, tenant="other")), 0)
        i.apply(dict(x, rank=7, op="drop", hashes=x["hashes"][4:5]))
        self.assertEqual(i.apply(x), 64)
        i.apply(dict(x, rank=7, op="store", parent=x["hashes"][3], hashes=x["hashes"][4:5]))
        self.assertEqual(i.apply(x), 131072)
        i.apply(dict(x, rank=6, op="clear"))
        self.assertEqual(i.apply(x), 0)

    def test_ttl(self):
        i = Index(":memory:", 2)
        x = dict(request(2), hashes=["a", "b"])
        with patch("kvshadow.catalog.time.time", return_value=10000):
            i.apply(dict(x, op="store"))
        with patch("kvshadow.catalog.time.time", return_value=13600):
            i.apply(dict(x, op="store", rank=1))
            self.assertEqual(i.apply(x), 0)
            i.apply(dict(x, op="store"))
            self.assertEqual(i.apply(x), 32)
            i.apply(dict(x, op="store", parent="bad", hashes=["b"]))
            self.assertEqual(i.apply(x), 16)
            i.apply(dict(x, op="store", hashes=["c"]))
            self.assertEqual(i.apply(x), 0)
