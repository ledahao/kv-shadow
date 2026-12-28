import unittest
from unittest.mock import patch

from kvshadow.catalog import Index
from tools.bench_catalog import request


class Catalog(unittest.TestCase):
    def test_split_ingest_and_drop_preserve_exact_result(self):
        idx = Index(None, ttl=90)
        hashes = [str(i) for i in range(640)]
        x = dict(request(8), hashes=hashes)
        for pos in range(0, len(hashes), 64):
            for rank in reversed(range(8)):
                idx.apply(dict(x, rank=rank, op="store", hashes=hashes[pos:pos+64],
                               parent=hashes[pos-1] if pos else ""))
        self.assertEqual(next(iter(idx.runs.values()))[0], hashes)
        self.assertEqual(idx.apply(x, validated_lookup=True), 640*16)
        ns = idx.namespace(x)
        token = idx.run_ids[ns]
        idx.apply(dict(x, rank=3, op="drop", hashes=["400"]))
        self.assertIsNot(idx.run_ids[ns], token)
        self.assertEqual(idx.runs[ns][0], hashes[:400])
        self.assertEqual(idx.apply(x, validated_lookup=True), 400*16)
        idx.apply(dict(x, rank=3, op="drop", hashes=["553", "370", "88", "91"]))
        self.assertEqual(idx.runs[ns][0], hashes[:88])
        self.assertEqual(idx.apply(x, validated_lookup=True), 88*16)
        idx.apply(dict(x, rank=6, op="drop", hashes=["0"]))
        self.assertFalse(idx.runs or idx.run_ids)
        self.assertEqual(idx.apply(x, validated_lookup=True), 0)
        idx.reload()
        self.assertFalse(idx.canonical)

    def test_first_decision_runs_cross_rank_invalidation_and_ttl(self):
        idx = Index(None, limit=300, ttl=90)
        hashes = [str(i) for i in range(300)]
        x = dict(request(2), hashes=hashes)
        def hit(**kwargs):
            idx.recent.clear()
            return idx.apply(dict(x, **kwargs), validated_lookup=True)
        with patch("kvshadow.catalog.time.time", return_value=10000):
            idx.apply(dict(x, op="store"))
            self.assertEqual(hit(), 0)
            idx.apply(dict(x, op="store", rank=1))
            self.assertTrue(idx.runs)
            self.assertEqual(hit(), 300*16)
            self.assertEqual(hit(hashes=hashes[:179]+["changed"]+hashes[180:]), 179*16)
            idx.apply(dict(x, op="drop", hashes=["171"]))
            self.assertEqual(hit(), 171*16)
            idx.apply(dict(x, op="store"))
            self.assertEqual(hit(), 300*16)
        with patch("kvshadow.catalog.time.time", return_value=10090):
            self.assertEqual(hit(), 0)
            for rank in (0, 1):
                idx.apply(dict(x, op="store", rank=rank))
            idx.apply(dict(x, op="store", tenant="other", hashes=["a"]))
            self.assertEqual(hit(), 0)
            self.assertEqual(sum(idx.counts.values()), len(idx.rows))

    def test_validated_run_ttl_fork_and_eviction(self):
        i = Index(":memory:", limit=3, ttl=90)
        x = dict(request(1), hashes=["a", "b", "c"])
        def hit(**kwargs):
            return i.apply(dict(x, **kwargs), validated_lookup=True)
        with patch("kvshadow.catalog.time.time", return_value=10000):
            i.apply(dict(x, op="store"))
            self.assertEqual(hit(), 48)
            self.assertEqual(hit(hashes=["a", "x", "c"]), 16)
            self.assertEqual(hit(), 48)
            self.assertEqual(hit(hashes=["a"]), 16)
            self.assertEqual(hit(), 48)
        with patch("kvshadow.catalog.time.time", return_value=10090):
            self.assertEqual(hit(), 0)
            i.apply(dict(x, op="store"))
            self.assertEqual(hit(), 48)
            i.apply(dict(x, op="store", tenant="elsewhere", hashes=["other"]))
            self.assertEqual(hit(), 0)
        i.db.close()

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
