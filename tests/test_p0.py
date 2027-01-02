"""Exercise P0 reports without real prompts, CUDA, inference endpoints or SSH."""

import json
import tempfile
import time
import unittest
from pathlib import Path

from kvshadow.capacity import estimate, trace
from kvshadow.comparison import compare
from kvshadow.p0 import collect, markdown

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
LOG = (EXAMPLES / "synthetic.txt").read_text()
TABLE = EXAMPLES / "workspace.txt"


class Reports(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.log = self.root / "rank0.log"

    def test_existing_staging_paths_never_supply_the_report(self):
        from kvshadow.p0 import publish

        notes = self.root / "notes"
        notes.write_text("operator")
        for name in ("summary.md", "summary.json", "nexus.json"):
            staged = self.root / (name + ".tmp")
            if name == "summary.json":
                staged.write_text("operator")
            else:
                staged.symlink_to(notes)
            for content in ("first", "second"):
                publish(self.root, name, content)
                self.assertEqual(staged.read_text(), "operator")
                self.assertEqual(notes.read_text(), "operator")
                self.assertFalse((self.root / name).is_symlink())
                self.assertEqual((self.root / name).read_text(), content)

    def test_pressure_reserve(self):
        result = estimate(EXAMPLES / "synthetic.txt", TABLE, trace(EXAMPLES / "history.txt"))
        rows = {v["chunk"]: v for v in result["estimates"]}
        self.assertEqual(rows[4096]["snapshot_resident_proxy"], [1, 10240])
        self.assertEqual(rows[4096]["snapshot_resident_under_pressure"], [0, 0])
        self.assertEqual(rows[512]["snapshot_resident_under_pressure"], [1, 10240])

    def test_no_rounding_before_lru(self):
        history = trace(EXAMPLES / "history.txt")
        # 2048 rows leave 557.78 MiB, rounded display would suggest 558.08 MiB.
        history[0] = (*history[0][:-1], 558.0)
        result = estimate(EXAMPLES / "synthetic.txt", TABLE, history)
        medium = next(v for v in result["estimates"] if v["chunk"] == 2048)
        self.assertEqual(medium["snapshot_resident_proxy"], [0, 0])

    def test_incremental_and_boundaries(self):
        self.log.write_text(LOG.rstrip())
        self.assertEqual(collect(self.log, self.root)["costs"]["requests"], 2)
        with self.log.open("a") as f:
            f.write("\n")
        report = collect(self.log, self.root, TABLE, rate=20)
        self.assertEqual(collect(self.log, self.root, TABLE, rate=20), report)
        d, c = report["pool"], report["costs"]
        self.assertEqual(d["zero_offer_ranks"], [1, 3])
        self.assertEqual(d["candidate_rows"], 512)
        self.assertFalse(d["pressure_ok"])
        self.assertEqual(c["matched_recomputed_tokens"], 10828)
        self.assertEqual(c["candidate_tokens"], 10240)
        self.assertEqual(c["sweep"][1024]["tokens"], c["candidate_tokens"])
        self.assertEqual(c["sweep"][256]["max_chunk"], 2048)
        self.assertEqual(c["sweep"][256]["tokens"], 10496)
        self.assertEqual(c["unknown_prefix_requests"], 1)
        self.assertAlmostEqual(c["estimated_candidate_cost"], 0.006127, places=5)
        self.assertEqual(c["requests"], 3)
        self.assertIn("zero_pool", markdown(dict(utc="", **report)))
        with self.log.open("a") as f:
            f.write(LOG.replace("8192-row", "2048-row").split("serve: req 2")[0])
        report = collect(self.log, self.root, TABLE)
        self.assertNotIn("estimates", report["pool"])
        self.assertEqual(report["costs"]["requests"], 1)
        self.assertIsNone(report["costs"]["estimated_candidate_cost"])
        self.assertEqual(report["costs"]["candidate_tokens"], 0)

    def test_rotation_and_host_limit(self):
        self.log.write_text(LOG.replace("24.05", "5.00"))
        d = collect(self.log, self.root, TABLE)["pool"]
        self.assertIn(0, d["zero_offer_ranks"])
        self.assertNotIn("candidate_rows", d)
        self.log.rename(self.root / "old")
        self.log.write_text("session store: unknown\n")
        report = collect(self.log, self.root, TABLE)
        self.assertEqual(report["pool"]["status"], "missing_header")
        self.assertEqual(report["costs"]["requests"], 0)

    def test_partial_live(self):
        self.log.write_text(LOG.replace("reused 10872", "reused 8192"))
        c = collect(self.log, self.root)["costs"]
        self.assertEqual(c["repeated_by_kind"]["live"], 2680)
        self.assertEqual(c["candidate_tokens"], 10240 + 2048)

    def test_fleet_checks(self):
        status = self.root / "gate.json"
        path = self.root / "trials.json"
        status.write_text(json.dumps(dict(state="testing", at=time.time())))
        self.assertEqual(compare(self.root, "fleet")["state"], "testing")
        status.write_text(json.dumps(dict(state="complete", at=time.time())))
        self.assertEqual(compare(self.root, "fleet")["state"], "incomplete_or_invalid")
        trials = {}
        for tag in ["control", "compact2048", "compact512"]:
            rows = []
            for i in range(9):
                warm = i % 3 == 1 and tag != "control"
                rows.append(
                    dict(
                        ids=[8267, 8118, 123],
                        cached=10240 if warm else 0,
                        t_first=0.5 if warm else 1,
                        prefill_us=3000,
                        decode_us=2400,
                    )
                )
            trials[tag] = dict(pool=0 if tag == "control" else 1, requests=rows)
        path.write_text(json.dumps(trials))
        result = compare(self.root, "fleet")
        fork = result["values"]["compact512"]["groups"]["fork"]
        self.assertEqual(fork["ttft_delta_pct"], -50)
        self.assertEqual(fork["tpot_ms"]["median"], 1.2)
        self.assertIsNone(fork["ttft_ms"]["p95"])
        self.assertNotIn("8267", json.dumps(result))
        rows[0]["ids"].append(44)
        path.write_text(json.dumps(trials))
        self.assertEqual(compare(self.root, "fleet")["state"], "incomplete_or_invalid")
        rows.pop()
        path.write_text(json.dumps(trials))
        self.assertEqual(compare(self.root, "fleet")["state"], "incomplete_or_invalid")

    def test_index_checks(self):
        status = self.root / "state.json"
        raw = self.root / "result.txt"
        lines = [
            f"ctx={ctx} batch={batch} ms={ms} equal=1"
            for ctx in [32768, 131072, 1048576]
            for batch, ms in [(128, 1), (16, 1.5), (32, 0.75), (128, 2)]
        ]
        raw.write_text("\n".join(lines))
        status.write_text(json.dumps(dict(state="waiting", at=time.time() - 400)))
        self.assertEqual(compare(self.root, "index")["state"], "stale")
        status.write_text(json.dumps(dict(state="complete", at=time.time())))
        result = compare(self.root, "index")
        self.assertEqual(result["values"]["32768"]["delta32_pct"], -50)
        raw.write_text(raw.read_text().replace("equal=1", "equal=0", 1))
        self.assertEqual(compare(self.root, "index")["state"], "incomplete_or_invalid")
