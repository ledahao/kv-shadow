import hashlib
import json
import unittest
from unittest.mock import patch

from kvshadow.catalog import Index
from tools.bench_catalog import request


class Catalog(unittest.TestCase):
    def test_transient_identity_isolated_like_v1_persisted_namespace(self):
        from kvshadow.control import ControlIndex
        idx = ControlIndex()
        row = dict(request(1), hashes=["a"])
        fields = ("engine", "tenant", "model_digest", "tokenizer", "layout", "dtype",
                  "adapter", "replica", "epoch", "group", "block_size", "ranks")
        ids = [row[k] for k in fields]
        self.assertEqual(Index.namespace(row), hashlib.sha256(json.dumps(ids).encode()).digest())
        self.assertEqual(idx.namespace(row), tuple(ids))
        idx.apply(dict(row, op="store"))
        self.assertEqual(idx.apply(row), 16)
        for field in fields:
            value = row[field]
            other = value + ("x" if isinstance(value, str) else 1)
            with self.subTest(field=field):
                self.assertEqual(idx.apply(dict(row, **{field: other})), 0)
        idx.reload()
        self.assertFalse(idx.counts)

    def test_clear_after_refresh_discards_run_and_query_proof(self):
        idx = Index(None)
        x = dict(request(8), hashes=["a", "b", "c"])
        ns = idx.namespace(x)
        for rank in range(8):
            idx.apply(dict(x, op="store", rank=rank))
        idx.apply(dict(x, op="store", rank=7, hashes=["c"], parent="b"))
        self.assertEqual(idx.apply(x, validated_lookup=True), 48)
        idx.apply(dict(x, op="clear", rank=7))
        for cache in (idx.runs, idx.run_ids, idx.recent):
            self.assertNotIn(ns, cache)
        self.assertEqual(idx.apply(x, validated_lookup=True), 0)
        idx.apply(dict(x, op="store", rank=7))
        self.assertEqual(idx.apply(x, validated_lookup=True), 48)

    def test_repeated_store_keeps_membership_but_cannot_extend_peer_ttl(self):
        idx = Index(None, ttl=90)
        x = dict(request(8), hashes=[str(i) for i in range(640)])
        ns = idx.namespace(x)
        def hit():
            idx.recent.clear()
            return idx.apply(x, validated_lookup=True)

        with patch("kvshadow.catalog.time.time", return_value=10000):
            for rank in range(8):
                idx.apply(dict(x, rank=rank, op="store"))
        token = idx.run_ids[ns]
        with patch("kvshadow.catalog.time.time", return_value=10089):
            for i in (384, 0, 128, 128):
                idx.apply(dict(x, op="store", rank=3, parent=x["hashes"][i-1] if i else "",
                               hashes=x["hashes"][i:i+128]))
                self.assertIs(idx.run_ids[ns], token)
                self.assertEqual(idx.runs[ns][0], x["hashes"])
                self.assertEqual(hit(), 640*16)
        with patch("kvshadow.catalog.time.time", return_value=10090):
            self.assertEqual(hit(), 0)
        with patch("kvshadow.catalog.time.time", return_value=10089):
            idx.apply(dict(x, op="store", rank=3, parent="other", hashes=["320"]))
            self.assertNotIn(ns, idx.run_ids)
            self.assertEqual(hit(), 320*16)

    def test_clock_rollback_during_rank_refresh_does_not_keep_expired_row(self):
        idx = Index(None, ttl=90)
        x = dict(request(1), hashes=["a", "b", "c"])
        with patch("kvshadow.catalog.time.time", return_value=10000):
            idx.apply(dict(x, op="store"))
        with patch("kvshadow.catalog.time.time", return_value=9990):
            idx.apply(dict(x, op="store", parent="a", hashes=["b"]))
        with patch("kvshadow.catalog.time.time", return_value=10080):
            self.assertEqual(idx.apply(x, validated_lookup=True), 16)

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
        self.addCleanup(i.db.close)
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
        self.addCleanup(i.db.close)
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
