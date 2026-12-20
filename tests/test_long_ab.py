"""Exercise all 108 requests offline. No GPU, rank process or business endpoint."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench.fleet.long_measure import measure_long
from kvshadow.capacity import estimate
from kvshadow.long_ab import LENGTHS, PROFILES, TAIL, attach_evidence, evaluate, export, startup
from kvshadow.nexus import collect, publish, read
from kvshadow.pool import STATIC_BYTES, budget

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def header(name):
    rows, cap = PROFILES[name]
    lines = (EXAMPLES / "synthetic.txt").read_text().splitlines()[:3]
    lines[1] = lines[1].replace("8192-row", str(rows) + "-row")
    lines[2] = (
        lines[2]
        .replace("0.00 GiB on", f"{cap}.00 GiB on")
        .replace("12.0;", f"{cap}.0;")
        .replace("1.05 /", "16.05 /")
        .replace("1.30 /", "16.30 /")
    )
    lines.append(
        f"serve: listening on private (context 1048576, session store {cap:.2f} GiB, kept between requests {budget(cap):.2f} GiB)"
    )
    return "\n".join(lines) + "\n"


class Stub:
    def __init__(self, tag, path):
        self.path = path
        self.path.write_text(header(tag))
        self.sessions = {}
        self.hit = tag.startswith("shared")
        self.counter = 0
        self.ns = 0

    def run(self, sid, tokens, max_new, base):
        self.counter += 1
        assert sid == self.counter and max_new == 8
        assert len(tokens) == LENGTHS[(sid - 1) // 9]
        if base:
            assert base == sid - 1
            assert self.sessions[base][:-TAIL] == tokens[:-TAIL]
            assert self.sessions[base][-TAIL] != tokens[-TAIL]
        if sid % 3 == 0:
            assert not base and tokens == self.sessions[sid - 1]
        self.sessions[sid] = tokens
        n = len(tokens)
        q = n - TAIL if base and self.hit else 0
        self.ns += (60 if q else 120) * 1000000
        with self.path.open("a") as f:
            f.write(
                f"serve: req {sid} session {sid:016x}: prompt {n}, reused {q} ({'snapshot' if q else 'cold'}), prefill 31.0 ms (23 tok/s), 2 tokens in 20 ms (100 tok/s), stop; store 65.0 MiB; session {n + 2} positions, 32.0 MiB, {int(self.hit)} window snapshots\n"
            )
        return dict(
            ids=[tokens[-1], 2],
            prompt=n,
            completion=2,
            error="",
            reason="stop",
            queue_us=1000,
            prefill_us=31000,
            decode_us=20000,
            t_first=0.035,
            cached=q,
        )

    def release(self, sid):
        del self.sessions[sid]


class LongAB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials = {}
        with tempfile.TemporaryDirectory() as d:
            for name in PROFILES:
                path = Path(d) / name
                stub = Stub(name, path)
                with patch("bench.fleet.measure.time.perf_counter_ns", side_effect=lambda: stub.ns):
                    cls.trials[name] = measure_long(
                        stub,
                        name,
                        path,
                        lambda n, i: None,
                        cls.trials.get("control", {}).get("requests"),
                    )
                assert not stub.sessions

    def test_protocol_and_pricing(self):
        report = evaluate(self.trials, 36, "CNY")
        for n in LENGTHS:
            arm = report[str(n)]["arms"]["shared1024"]
            self.assertEqual(arm["snapshot_forks"], 3)
            m = report[str(n)]["pool_only"]
            self.assertEqual(m["L1"]["input_tokens"], n * 9)
            self.assertEqual(m["L1"]["reused_tokens"], 3 * (n - TAIL))
            self.assertEqual(m["L2"]["effective_prefill_saving_pct"], 20)
            self.assertAlmostEqual(
                m["L4"]["cost_per_million_tokens"], 9000 / (9 * n + 18), places=5
            )
        payload = export(evaluate(self.trials), 100)
        self.assertEqual(len(payload["records"]), 15)
        self.assertIsNone(payload["records"][0]["L4"]["cost_per_million_tokens"])
        self.assertNotIn('"ids"', json.dumps(payload))
        self.assertNotIn('"ranks"', json.dumps(payload))

    def test_nexus_long_baselines(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            publish(d / "gate.json", dict(state="complete", at=100))
            publish(d / "nexus.json", export(evaluate(self.trials), 100))
            asset = read(EXAMPLES / "nexus-asset.example.json.in")
            feed = collect(
                asset,
                dict(
                    schema="kv-shadow.metrics.v1",
                    generated_utc="1970-01-01 00:01:40",
                    records=[],
                    gates={},
                ),
                d,
                now=100,
            )
            self.assertEqual(len(feed["rows"]), 15)
            pairs = [r for r in feed["rows"] if r["baseline"] == "zero1024"]
            self.assertEqual([r["length"] for r in pairs], list(LENGTHS))
            self.assertTrue(all(r["saving"] == 20 for r in pairs))

    def test_layout_and_zero_guard(self):
        for before, after in [
            ("4 of ", "3 of "),
            ("1.00 GiB", "0.00 GiB"),
            ("1024-row", "8192-row"),
            ("0.75 GiB", "0.00 GiB"),
            ("margin of 2", "margin of 1"),
        ]:
            with self.assertRaises(ValueError):
                startup("shared1024", header("shared1024").replace(before, after))
        with self.assertRaises(ValueError):
            attach_evidence([{}], "serve: req 1 restart: missing; reused 0 (cold)")

    def test_evidence_and_equality(self):
        for k, v in [
            ("source", "live"),
            ("snapshots", -1),
            ("cached", 32768),
            ("ids", [9]),
            ("reason", "length"),
            ("wall_ns", 1),
            ("prompt", 10864),
            ("base", 0),
        ]:
            with self.subTest(k=k):
                t = copy.deepcopy(self.trials)
                t["shared1024"]["requests"][1][k] = v
                with self.assertRaises(ValueError):
                    evaluate(t)
        t = copy.deepcopy(self.trials)
        t["shared2048"]["requests"].pop()
        with self.assertRaises(ValueError):
            evaluate(t)
        del t["shared2048"]
        with self.assertRaises(ValueError):
            evaluate(t)

    def test_four_long_slots(self):
        self.assertEqual(STATIC_BYTES / 2**20, 656.390625)
        d = estimate(EXAMPLES / "synthetic.txt", EXAMPLES / "workspace.txt", [], shared_static=True)
        rows = {r["chunk"]: r for r in d["estimates"]}
        self.assertEqual(len(rows), 7)
        self.assertTrue(all(r["big_slots"] == 4 for r in rows.values()))
        self.assertEqual(rows[1024]["pool"], 1.628)
        self.assertEqual(rows[2048]["pool_with_512MiB_pressure"], 0.936)
        self.assertEqual(rows[1024]["budget_with_512MiB_pressure"], 0.878)
        for rank in range(4):
            buf = [None] * 3
            for k in range(4):
                if k != rank:
                    buf[k - (k > rank)] = k
            self.assertEqual(
                [rank if k == rank else buf[k - (k > rank)] for k in range(4)], list(range(4))
            )
