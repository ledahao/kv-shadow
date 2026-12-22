import unittest
from kvshadow.front import sample


class Front(unittest.TestCase):
    plan = "req 3 plan: session aa, a fork of cc: it shares 3100 of 4000 bytes, 1234 ids in common"
    front = "req 3 session aa: prompt 1500 (cached 1024), completion 24, tool_calls; ttft 0.231 s, 12 tok/s"
    rank = "serve: req 3 session bb: prompt 1500, reused 1024 (snapshot), prefill 210.0 ms (12 tok/s), 24 tokens in 5 ms, stop;"

    def test_join(self):
        report = sample([self.plan, self.front], [self.rank])
        self.assertEqual(report["exact"], 1)
        self.assertEqual(report["tool_calls"], 1)
        self.assertEqual(report["ttft_ms"], 231)
        self.assertIsNone(report["paired_saving_pct"])
        self.assertEqual(sample([self.front], [self.rank])["predicted"], 0)

    def test_mismatch(self):
        for lines in ([self.rank]*2, [self.rank.replace("24 tokens","25 tokens")],
                      [self.rank.replace("req 3","req 4")]):
            with self.assertRaises(ValueError):
                sample([self.plan, self.front], lines)

    def test_live(self):
        from kvshadow.plan_watch import Watch
        w=Watch()
        w.feed([self.plan,self.front],1)
        w.check([self.rank],1)
        self.assertIsNone(w.summary()["exact_pct"])
        w=Watch()
        w.feed([self.plan],1)
        w.check([self.rank],2)
        w.feed([self.front],3)
        w.check([],3)
        self.assertEqual(w.summary()["exact_pct"],100)
        self.assertEqual(w.summary()["counts"]["verified"],1)
        w=Watch()
        w.feed([self.plan],1)
        w.check([],602)
        self.assertEqual(w.summary()["pending"],0)

    def test_receipt(self):
        from kvshadow.plan_watch import Watch
        w=Watch()
        w.feed([self.plan],1)
        w.feed([self.front],2)
        w.check([self.rank],3)
        self.assertEqual(w.summary()["feedback"]["recall_pct"],100)
        self.assertEqual(w.summary()["feedback"]["pending"],0)
        w.feed([self.plan.replace("req 3","req 4")],4)
        w.check([],605)
        self.assertEqual(w.summary()["feedback"]["pending"],0)
