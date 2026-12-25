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

    def test_prefetch_attribution(self):
        from bench.tp8_eval import evaluate
        rows = []
        for i in range(12):
            target = (288, 496, 512)[i % 3]
            row = dict(wait=(500, 1500)[i % 2], target=target)
            for arm, ms in (("cold", 80), ("demand", 50), ("warm", 40)):
                row[arm] = dict(ttft_ms=ms, prefill_ms=ms, two_turn_prefill_ms=ms+20,
                                two_turn_active_ms=ms+25, input_tokens=target+4,
                                cached=0 if arm == "cold" else target)
            rows.append(row)
        data = dict(protocol="block-stream-v4", tp=8, rows=rows)
        result = evaluate(data)
        self.assertEqual(result["prefetch_paired_ms"][500]["ttft_ms"], 10)
        self.assertIsNone(result["net_cost_saved"])
        rows[0]["wait"], rows[1]["wait"] = 1500, 500
        with self.assertRaisesRegex(ValueError, "prefix and wait"):
            evaluate(data)
        rows[0]["wait"], rows[1]["wait"] = 500, 1500
        for field, value in (("cached", False), ("ttft_ms", True), ("two_turn_prefill_ms", 1)):
            original = rows[0]["cold"][field]
            rows[0]["cold"][field] = value
            with self.assertRaises(ValueError):
                evaluate(data)
            rows[0]["cold"][field] = original
        rows[0]["warm"]["cached"] = 0
        with self.assertRaises(ValueError):
            evaluate(data)

    def test_capture_axes(self):
        from kvshadow.capture import block_first
        from unittest.mock import Mock
        cache = Mock(shape=(1024, 2, 16, 8, 128), ndim=5)
        self.assertIs(block_first(cache, 16), cache)
        cache.shape = (2, 1024, 16, 8, 128)
        self.assertIs(block_first(cache, 16), cache.transpose.return_value)
        cache.transpose.assert_called_once_with(0, 1)
        for shape in ((2, 2, 16, 8, 128), (256, 2, 32, 8, 128), (256, 3, 16, 8, 128)):
            cache.shape = shape
            with self.assertRaises(ValueError):
                block_first(cache, 16)
        cache.ndim = 4
        cache.shape = (4096, 1, 16, 256)
        self.assertIs(block_first(cache, 16), cache)
        cache.shape = (4096, 1, 16, 255)
        with self.assertRaises(ValueError):
            block_first(cache, 16)

    def test_mismatch_stops_trial(self):
        from bench.tier_stream import validate_outputs
        pairs = dict(cold=([1], [2]), demand=([1], [2]), warm=([1], [2]))
        validate_outputs(pairs)
        pairs["warm"] = ([1], [3])
        with self.assertRaisesRegex(RuntimeError, "warm turn=1 position=0"):
            validate_outputs(pairs)
        pairs["warm"] = pairs["demand"]
        pairs["cold"] = ([2], [2])
        with self.assertRaisesRegex(RuntimeError, "cold turn=0 position=0"):
            validate_outputs(pairs)
