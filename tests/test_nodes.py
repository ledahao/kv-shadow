import time
import unittest
from pathlib import Path

from kvshadow.fleet_feed import gather
from kvshadow.node import rates
from kvshadow.pool import parse_header


class Fleet(unittest.TestCase):
    def test_rates(self):
        prev = dict(boot="a", mono=50, read={"a": 0}, rankRead={"bytes": 20}, proc=1)
        now = dict(boot="a", mono=52, read={"a": 2**20}, rankRead={"bytes": 20}, proc=1)
        self.assertEqual(rates(now, prev), {"read": 0.5, "rankRead": 0})
        for changes in [
            dict(boot="b"),
            dict(mono=500),
            dict(mono=50),
            dict(read={"b": 1}, proc=2),
            dict(read={"a": -1}, rankRead={"bytes": 0}),
        ]:
            self.assertEqual(rates(dict(now, **changes), prev), {})
        self.assertEqual(rates(now, {}), {})

    def test_partial(self):
        cfg = dict(
            asset={"group": "test"}, hosts=list("abcd"), ssh=list("abcd"), labels=list("abcd")
        )
        feed = dict(schema="ardelva.kv.v1", asset=cfg["asset"], rows=[{"requests": 30}])
        log = Path(__file__).resolve().parents[1] / "examples/synthetic.txt"
        header = parse_header(log.read_text().splitlines()[2])

        def fetch(i, c):
            if i == 0:
                raise TimeoutError
            return dict(
                rank=i,
                stamp=time.time() - (400 if i == 2 else 0),
                running=i != 3,
                cudaStart=header["ranks"][i][0],
                secret="x",
            )

        res = gather(cfg, feed, header, fetch)
        self.assertEqual(res["rows"], feed["rows"])
        self.assertEqual(
            [n["state"] for n in res["nodes"]], ["missing", "running", "missing", "down"]
        )
        self.assertEqual(res["nodes"][1]["offer"], 0)
        self.assertNotIn("secret", res["nodes"][1])
        self.assertNotIn("offer", res["nodes"][3])
        with self.assertRaises(ValueError):
            gather(dict(cfg, labels=list("aaaa")), feed, header, fetch)
        with self.assertRaises(ValueError):
            gather(dict(cfg, asset={}), feed, header, fetch)
