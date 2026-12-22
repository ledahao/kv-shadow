import unittest
from kvshadow.agent_sink import Forecast


class Agent(unittest.TestCase):
    def test_tokens(self):
        f = Forecast("rev","m")
        e = dict(scope="a"*64,model="m",request=dict(model="m"),count=49)
        ids = list(range(49))
        self.assertEqual(f.accept(e,ids),0)
        self.assertEqual(f.accept(e,ids),48)
        self.assertEqual(f.accept(e,ids[:17]+[1]*32),16)
        self.assertEqual(f.accept(dict(e,scope="b"*64),ids),0)
        for bad in [ids[:-1],None,[True]*49]:
            with self.assertRaises(ValueError):
                f.accept(e,bad)
        self.assertEqual(f.stats["verified"],4)

    def test_feedback(self):
        f=Forecast("r","m")
        e=dict(scope="a"*64,model="m",request=dict(model="m"),count=49,ticket="x"*32)
        f.accept(e,list(range(49)))
        f.feedback(dict(ticket=e["ticket"],count=49,cached=0))
        f.feedback(dict(ticket=e["ticket"],count=49,cached=0))
        e["ticket"]="y"*32
        f.accept(e,list(range(49)))
        f.feedback(dict(ticket=e["ticket"],count=49,cached=32))
        self.assertEqual(f.report()["token_exact_pct"],50)
        self.assertEqual(f.report()["hit_accuracy_pct"],100)
        self.assertEqual(f.report()["unmatched"],1)
        self.assertEqual(f.report()["absolute_error"],16)
