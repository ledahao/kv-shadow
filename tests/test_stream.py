import unittest
from types import SimpleNamespace
from unittest.mock import patch

from bench.stream_guard import external, free
from bench.tier_stream import elapsed, prefill, report


class Stream(unittest.TestCase):
    def test_metrics(self):
        a = prefill([SimpleNamespace(name="vllm:request_prefill_time_seconds", count=2, sum=1)])
        self.assertAlmostEqual(elapsed(a, (3, 1.01)), 10)
        for bad in [(4, 2), (3, 0), (3, float("nan"))]:
            with self.assertRaises(ValueError):
                elapsed(a, bad)

    def test_paired(self):
        def arm(x):
            return dict(
                ttft_ms=x, prefill_ms=x, two_turn_prefill_ms=100 + x, two_turn_active_ms=150 + x
            )

        rows = [
            dict(wait=w, cold=arm(200), demand=arm(100), warm=arm(50))
            for w in (500, 1500)
            for _ in range(6)
        ]
        x = report(rows)["demand_to_warm"]
        self.assertEqual(x["ttft_ms"]["saving_pct"], 50)
        self.assertEqual(x["two_turn_prefill_ms"]["saving_pct"], 25)
        with self.assertRaises(ValueError):
            report(rows[1:])

    @patch("bench.stream_guard.rows")
    @patch("bench.stream_guard.reserved")
    def test_busy(self, reserved, rows):
        reserved.return_value = True
        self.assertFalse(free())
        rows.assert_not_called()
        reserved.return_value = False
        rows.return_value = [["GPU-other", "12"]]
        self.assertFalse(free())
        with patch("os.getpgid", return_value=7):
            self.assertTrue(external(8))
            self.assertFalse(external(7))
