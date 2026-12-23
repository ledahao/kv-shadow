import unittest
import tempfile
from pathlib import Path
from bench.long_policy import verify, select, summary, by_wait
from kvshadow.tier import Tier


class LongPolicy(unittest.TestCase):
    def test_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"events").write_text("1 store a\n1 store b\n2 early a\n4 hit a\n5 demand b\n")
            self.assertEqual(verify(root,["a","b"],3,True),{"early":1,"demand":1})
            with self.assertRaises(RuntimeError):
                verify(root,["a","b","c"],3,True)
            with self.assertRaises(RuntimeError):
                verify(root,["a","b"],3,False)
            tier=Tier(root.resolve(),1024,8192,reserve=0)
            try:
                tier.promote_writes=False
                self.assertTrue(tier.put("a"*64,b"abc"))
                self.assertEqual(len(tier.hot),0)
            finally:
                tier.close()

    def test_heldout(self):
        rows=[]
        for i in range(12):
            wait=(500,1500)[(i+1)//2%2]
            row=dict(wait=wait,target=32768,decision=select(rows,32768,wait))
            for arm,ms in (("cold",500),("warm",200),("demand",1300)):
                row[arm]=dict(ttft_ms=ms,prefill_ms=ms,two_turn_active_ms=2*ms,
                              input_tokens=32772,cached=0 if arm=="cold" else 32768,
                              ranks=[dict(demand=2048) for _ in range(8)])
            rows.append(row)
        self.assertEqual(summary(rows,8)["prefetch"],4)
        for row in rows:
            for arm in ("cold", "warm", "demand"):
                row[arm]["overrun_ms"] = 10 if arm == "warm" else 0
                row[arm]["two_turn_prefill_ms"] = 2 * row[arm]["prefill_ms"]
            row.update(warm_drain_ms=350, demand_drain_ms=100)
        data = dict(rows=rows, tp=8, protocol="block-long-v1", workload="repeat16",
                    holdout=summary(rows, 8))
        view = by_wait(data)
        self.assertEqual(view["500"]["warm_blocks"], {"demand": 65536})
        self.assertEqual(view["500"]["gains_vs_recompute"]["policy"]["ttft_ms"], 0)
        policy = view["1500"]["gains_vs_recompute"]["policy"]
        self.assertEqual(policy["ttft_ms"], 300)
        self.assertEqual(policy["serial_drain_ttft_ms"], -50)
        self.assertEqual(policy["serial_wins"], 0)
        self.assertEqual(policy["two_turn_serial_ms"], 240)
        self.assertEqual(policy["two_turn_serial_wins"], 4)
        self.assertEqual(view["500"]["prefetch_vs_demand_ms"], 1100)
        self.assertEqual(view["500"]["prefetch_vs_demand_wins"], 4)
        rows[-1]["warm"]["overrun_ms"] = float("nan")
        with self.assertRaises(ValueError):
            by_wait(data)
        rows[-1]["warm"]["overrun_ms"] = 10
        rows[-1]["warm"]["ranks"][-1] = dict(early=2049, demand=-1)
        with self.assertRaises(ValueError):
            by_wait(data)
        rows[-1]["warm"]["ranks"].pop()
        with self.assertRaises(ValueError):
            summary(rows,8)
