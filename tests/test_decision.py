import unittest
from kvshadow.decision import choose


class Decision(unittest.TestCase):
    def test_gates(self):
        opts=dict(wait_ms=500, read_ms=60, install_ms=34, probability=.95,
                  overhead_ms=2, miss_penalty_ms=10)
        def action(n, **kw):
            return choose(n+4,n,0,.02,**{**opts,**kw})["action"]
        self.assertEqual(action(512),"recompute")
        self.assertEqual(action(4096),"prefetch")
        self.assertEqual(action(4096,wait_ms=0),"recompute")
        self.assertEqual(action(4096,probability=.1),"recompute")
        self.assertEqual(action(0),"recompute")
        self.assertEqual(action(4096,overhead_ms=80),"recompute")
        for bad in (-1,1.01,float("nan"),True):
            with self.assertRaises(ValueError):
                action(4096,probability=bad)

    def test_queue_overlap(self):
        row=choose(1028,1024,10,.1,wait_ms=12,read_ms=30,install_ms=3,
                   probability=1,overhead_ms=0,miss_penalty_ms=0)
        self.assertAlmostEqual(row["selected_ms"],21.4)

    def test_break_even_and_exposed_io(self):
        # 100 ms saved compute, 10 ms exposed read and 10 ms install.
        def plan(p, n=100, install=10):
            return choose(104,n,20,1,wait_ms=30,read_ms=60,install_ms=install,
                          probability=p,overhead_ms=3,miss_penalty_ms=20)
        at = plan(.25)
        self.assertEqual(at["probability_must_exceed"], .25)
        self.assertEqual(at["action"], "recompute")
        self.assertEqual(at["selected_cost_ms"], 124)
        yes = plan(.5)
        self.assertEqual(yes["action"], "prefetch")
        self.assertEqual(yes["exposed_read_ms"], 10)
        self.assertEqual(yes["selected_cost_ms"], yes["selected_ms"] + 3)
        self.assertEqual(yes["net_gain_ms"], 124 - yes["selected_cost_ms"])
        self.assertIsNone(plan(1, install=85)["probability_must_exceed"])
        self.assertIsNone(plan(1, n=0)["probability_must_exceed"])

    def test_holdout_cannot_change_calibration(self):
        from bench.decision_replay import replay
        rows=[]
        for i in range(12):
            n=(288,496,512)[i%3]
            row=dict(target=n,wait=(500,1500)[i%2])
            for name,t in (("cold",10),("demand",50),("warm",5 if n==512 else 20)):
                row[name]=dict(input_tokens=n+4,cached=0 if name=="cold" else n,
                               ttft_ms=t,prefill_ms=t,two_turn_active_ms=t,two_turn_prefill_ms=t)
            rows.append(row)
        trial=dict(rows=rows,tp=1,protocol="block-stream-v4")
        self.assertEqual(replay(trial)["prefetch"],2)
        for r in rows[6:]:
            r["warm"]["ttft_ms"]=1
        self.assertEqual(replay(trial)["prefetch"],2)
