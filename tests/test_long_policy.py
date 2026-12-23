import unittest
import tempfile
from pathlib import Path
from bench.long_policy import verify, select, summary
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
        rows[-1]["warm"]["ranks"].pop()
        with self.assertRaises(ValueError):
            summary(rows,8)
