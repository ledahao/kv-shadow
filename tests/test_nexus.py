import json
import tempfile
import unittest
from pathlib import Path

from kvshadow.nexus import collect, publish, read
from kvshadow.p0 import collect as sample
from kvshadow.reporting import nexus_snapshot

EX = Path(__file__).resolve().parents[1] / "examples"


class Nexus(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.asset = read(EX / "nexus-asset.example.json.in")
        self.src = nexus_snapshot(
            dict(utc="2026-01-01 00:00:00", **sample(EX / "synthetic.txt", self.root))
        )

    def test_project(self):
        r = self.src["records"][0]
        r["sensitive"] = "secret"
        r["L4"]["group_hours_per_million_tokens"] = 2
        data = collect(self.asset, self.src)
        row = data["rows"][0]
        self.assertEqual(row["pool"], 0)
        self.assertIsNone(row["saving"])
        self.assertIsNone(row["price"])
        self.assertNotIn("secret", json.dumps(data))
        self.asset.update(group_hour=3, currency="CNY")
        self.assertEqual(collect(self.asset, self.src)["rows"][0]["price"], 6)
        path = self.root / "out/feed.json"
        publish(path, data)
        publish(path, data)
        self.assertEqual(read(path), data)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_reject(self):
        self.src["records"] *= 2
        with self.assertRaises(ValueError):
            collect(self.asset, self.src)
        self.src["records"] = []
        self.src["schema"] = "future"
        with self.assertRaises(ValueError):
            collect(self.asset, self.src)

    def test_gate(self):
        publish(self.root / "gate.json", {"state": "waiting"})
        self.assertEqual(collect(self.asset, self.src, self.root)["gates"]["long"], "waiting")
        publish(self.root / "gate.json", {"state": "complete", "at": 1})
        publish(
            self.root / "nexus.json",
            {"generated_utc": "1970-01-01T00:00:01+00:00", "schema": "bad"},
        )
        with self.assertRaises(ValueError):
            collect(self.asset, self.src, self.root)
