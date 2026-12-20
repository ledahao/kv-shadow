"""End-to-end synthetic data tests. No model or network calls."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench.fleet.measure import measure
from kvshadow.comparison import fleet_ab
from kvshadow.metrics import economics, summarize, window
from kvshadow.p0 import collect, markdown
from kvshadow.reporting import nexus_snapshot
from kvshadow.shadow import connect, ingest

LOG = (Path(__file__).resolve().parents[1] / "examples/synthetic.txt").read_text()


class Fake:
    def run(self, rid, prompt, max_new, base):
        return dict(
            ids=[12345, 2],
            prompt=len(prompt),
            completion=2,
            error="",
            reason="stop",
            queue_us=2000,
            prefill_us=40000,
            decode_us=20000,
            t_first=0.045,
            cached=10240 if base else 0,
        )


def synthetic_arm(non_decode_ms):
    clock = iter([0, (non_decode_ms + 20) * 1000000] * 9)
    with patch("bench.fleet.measure.time.perf_counter_ns", side_effect=clock):
        return dict(measure(Fake()), pool=1.0)


class Layers(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "test.txt"
        self.log.write_text(LOG)

    def test_success_and_idle(self):
        db = connect(":memory:")
        self.addCleanup(db.close)
        epoch, _ = ingest(db, self.log)

        def sample(now):
            return window(db, epoch, True, 36, "CNY", now)

        self.assertEqual(sample(100)["state"], "warming_up")
        self.assertEqual(sample(110)["status"], "no_successful_tokens")
        with self.log.open("a") as file:
            line = LOG.splitlines()[-1]
            file.write(line.replace("req 3", "req 4") + "\n")
            file.write(line.replace("req 3", "req 5").replace("length;", "cancelled;") + "\n")
        ingest(db, self.log)
        result = sample(120)
        self.assertEqual(result["effective_tokens"], 10908)
        self.assertEqual(result["completed_requests"], 2)
        self.assertEqual(result["successful_requests"], 1)
        self.assertAlmostEqual(result["cost_per_million_tokens"], 200000 / 10908, places=5)
        self.assertEqual(sample(130)["effective_tokens"], 10908)
        self.assertEqual(sample(800)["state"], "warming_up")
        self.assertEqual(window(db, epoch, False, None, None, 810)["state"], "backlog")
        self.assertEqual(sample(820)["state"], "warming_up")
        self.assertEqual(window(db, "new", True, None, None, 830)["state"], "warming_up")

    def test_window_eviction(self):
        db = connect(":memory:")
        self.addCleanup(db.close)
        epoch, _ = ingest(db, self.log)
        for now in range(0, 4201, 600):
            w = window(db, epoch, True, None, None, now)
        self.assertEqual(w["elapsed_s"], 3600)
        self.assertEqual(w["start_unix"], 600)
        self.assertIsNone(w["cost_per_million_tokens"])

    def test_change_rate_and_unknown(self):
        db = connect(":memory:")
        self.addCleanup(db.close)
        epoch, _ = ingest(db, self.log)
        window(db, epoch, True, 8, "CNY", 100)
        self.assertEqual(window(db, epoch, True, 12, "CNY", 200)["state"], "warming_up")
        with self.log.open("a") as file:
            file.write(
                LOG.splitlines()[-1].replace("req 3", "req 4").replace("length;", "other;") + "\n"
            )
        ingest(db, self.log)
        self.assertEqual(window(db, epoch, True, 12, "CNY", 300)["state"], "incomplete")

    def test_meter_and_privacy(self):
        data = collect(self.log, self.root, meter=True)
        m = data["metrics"]
        self.assertEqual(m["L3"]["successful_output_tokens"], 24)
        self.assertEqual(m["L2"]["by_input_length"]["8k_32k"]["estimated_share_pct"], 100)
        self.assertEqual(m["L3"]["active_tpot_ms"]["median"], 10)
        self.assertIsNone(m["L3"]["client_ttft_ms"])
        self.assertIsNone(m["L2"]["effective_prefill_saving_pct"])
        self.assertGreater(m["L2"]["estimated_opportunity_pct"], 0)
        self.assertEqual(m["L4"]["state"], "warming_up")
        d = dict(
            utc="2026-12-20 00:00:00",
            **data,
            index=dict(state="waiting", path="private", gpu="GPU-12345"),
        )
        report = nexus_snapshot(d)
        self.assertNotIn("private", json.dumps(report))
        self.assertNotIn("GPU-12345", json.dumps(report))
        self.assertNotIn(str(self.root), json.dumps(report))
        self.assertIn("每百万有效 Token", markdown(d))

    def test_cost_missing_and_zero(self):
        spend = economics(3600, 900000, 100000, None, None)
        self.assertEqual(spend["group_hours_per_million_tokens"], 1)
        self.assertIsNone(spend["cost_per_million_tokens"])
        self.assertEqual(economics(3600, 900000, 100000, 40, "USD")["cost_per_million_tokens"], 40)
        self.assertIsNone(economics(3600, 0, 0, 40, "USD")["cost_per_million_tokens"])
        self.assertIsNone(summarize([1] * 19)["p95"])
        self.assertEqual(summarize(range(1, 21))["p95"], 19)

    def test_paired(self):
        trials = dict(
            control=synthetic_arm(100), compact2048=synthetic_arm(120), compact512=synthetic_arm(75)
        )
        ab = fleet_ab(trials, 36, "CNY")
        m = ab["compact512"]["metrics"]
        self.assertEqual(m["L2"]["effective_prefill_saving_pct"], 25)
        self.assertEqual(ab["compact2048"]["metrics"]["L2"]["effective_prefill_saving_pct"], -20)
        self.assertAlmostEqual(m["L4"]["cost_per_million_tokens"], 950 / 10866, places=5)
        self.assertEqual(m["L3"]["tpot_ms"]["median"], 20)
        data = dict(utc="now", fleet=dict(state="complete", values=ab))
        self.assertNotIn("12345", json.dumps(nexus_snapshot(data)))
        self.assertIn("25.0000%", markdown(data))
        trials["control"]["requests"][0]["wall_ns"] = 1000
        with self.assertRaises(ValueError):
            fleet_ab(trials)
        del trials["control"]["protocol"]
        with self.assertRaises(ValueError):
            fleet_ab(trials)

    def test_schema_upgrade(self):
        db = sqlite3.connect(self.root / "shadow.db")
        db.execute(
            "create table events(epoch text,i integer,n integer,q integer,p integer,kind text,ms real,sn integer,primary key(epoch,i))"
        )
        db.close()
        self.assertEqual(collect(self.log, self.root)["metrics"]["L3"]["successful_requests"], 3)
