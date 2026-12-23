import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from kvshadow.blocks import Writer, chain, estimate, longest
from kvshadow.tier import Tier, path


class Blocks(unittest.TestCase):
    def test_chain(self):
        def keys(ids):
            return list(chain("team", "model", "agent", ids, 16))

        original = keys(range(64))
        self.assertEqual(len(original), 4)
        fork = keys(list(range(33)) + [1] * 31)
        self.assertEqual(original[:2], fork[:2])
        self.assertNotEqual(original[-1], fork[-1])
        self.assertNotEqual(keys(range(16)), list(chain("other", "model", "agent", range(16), 16)))
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / str(i) for i in range(8)]
            for root in roots:
                root.mkdir()
                for k in original:
                    p = path(root, k)
                    p.write_bytes(b"data")
                    os.utime(p, (10, 10))
            self.assertEqual(longest(roots, original, 100, 20), 4)
            self.assertEqual(longest(roots, fork, 100, 20), 2)
            self.assertEqual(longest(roots, original, 100, 110), 0)
            path(roots[7], original[1]).unlink()
            self.assertEqual(longest(roots, original, 100, 20), 1)

    def test_queue(self):
        wait = threading.Event()

        def write(k, v):
            wait.wait(2)
            if k == "bad":
                raise OSError()
            return True

        w = Writer(SimpleNamespace(put=write), 4, bytes)
        self.assertTrue(w.submit("bad", b"test", 4))
        self.assertFalse(w.submit("no", b"t", 1))
        wait.set()
        w.q.join()
        self.assertTrue(w.submit("ok", b"tt", 2))
        w.close()
        self.assertEqual(w.count, dict(errors=1, saved=1, skipped=1))
        self.assertEqual(w.pending, 0)

    def test_expiry(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Tier(Path(tmp).resolve(), 32, 8192, reserve=0, ttl=60)
            self.addCleanup(t.close)
            k = "1" * 64
            t.put(k, b"test")
            os.utime(path(t.root, k), (1, 1))
            self.assertIsNone(t.get(k))
            self.assertTrue(t.put(k, b"new"))
            self.assertEqual(t.get(k), b"new")

    def test_shadow(self):
        self.assertEqual(estimate(512, 496, 20, 10, 0.5)["estimated_ttft_ms"], 28)
        with self.assertRaises(ValueError):
            estimate(12, 16, 0, 0, 1)

    def test_restart_and_evict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            t = Tier(root, 32, 8192, reserve=0)
            t.put("a" * 64, b"aaa")
            t.put("b" * 64, b"bbb")
            t.close()
            t = Tier(root, 32, 8192, reserve=0)
            self.addCleanup(t.close)
            self.assertEqual(t.used, 8192)
            t.put("c" * 64, b"ccc")
            self.assertEqual(t.used, 8192)
            self.assertEqual(len(t.sizes), 2)
            self.assertEqual(t.count["disk_evictions"], 1)

    def test_advice(self):
        from kvshadow.advice import probe

        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / str(i) for i in range(8)]
            args = dict(
                ranks=8,
                domain="team",
                revision="v",
                salt="agent",
                ids=list(range(33)),
                size=16,
                queue_ms=5,
                restore_ms=9,
                ms_per_token=0.5,
            )
            keys = list(chain("team", "v", "agent", args["ids"], 16))
            for root in roots:
                root.mkdir()
                for k in keys:
                    path(root, k).write_bytes(b"sample")
            data = probe(roots, **args)
            self.assertEqual(data["estimated_ttft_ms"], 9.5)
            self.assertNotIn("salt", data)
            path(roots[2], keys[1]).unlink()
            self.assertEqual(probe(roots, **args)["matched_tokens"], 16)
            with self.assertRaises(ValueError):
                probe([roots[0]] * 8, **args)

    def test_advice_is_shadow_only(self):
        from kvshadow.advice import probe
        from kvshadow.route import advice
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ids=list(range(33))
            for k in chain("team","v","agent",ids,16):
                path(root,k).write_bytes(b"sample")
            args=dict(ranks=1,domain="team",revision="v",salt="agent",ids=ids,
                      size=16,queue_ms=5,restore_ms=90,ms_per_token=.5)
            base=probe([root],**args)
            new=probe([root],**args,policy=dict(wait_ms=500,read_ms=55,install_ms=35,
                      probability=1,overhead_ms=0,miss_penalty_ms=0))
            a,b=advice("a"*64,"model",dict(old=base,new=new))["choices"]
            self.assertNotIn("shadow_decision",a)
            self.assertEqual(b["shadow_decision"]["action"],"recompute")
            self.assertEqual(a["estimated_ttft_ms"],b["estimated_ttft_ms"])
