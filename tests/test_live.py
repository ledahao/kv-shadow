import unittest
from unittest.mock import patch

from bench.agent_cpu import summarize
from bench.index.reservation import reserved
from kvshadow.live import interval, parse


class Live(unittest.TestCase):
    def test_live(self):
        def sample(n):
            counters = dict(prefix_cache_queries_total=10, prefix_cache_hits_total=4,
                            request_prompt_tokens_sum=10, request_generation_tokens_sum=1,
                            request_prompt_tokens_count=1, request_generation_tokens_count=1,
                            request_success_total=1)
            lines = [f'vllm:{k}{{model_name="m",finished_reason="stop"}} {v*n}'
                     for k, v in counters.items()]
            lines.append(f'vllm:prompt_tokens_cached_by_source_total{{model_name="m",source="disk"}} {4*n}')
            return dict(parse("\n".join(lines)), at=n*60)

        a, b = sample(1), sample(2)
        r = interval(a, b)
        self.assertEqual(r["counts"]["disk"], 4)
        self.assertEqual(r["prefix_hit_pct"], 40)
        self.assertEqual(r["cost"]["status"], "missing_rate")
        self.assertIsNone(r["prefetch_verified"])
        self.assertIsNone(r["paired_saving_pct"])
        self.assertEqual(interval(a,b,60,"CNY")["cost"]["group_cost"], 1)
        self.assertIsNone(interval(a, dict(b, at=500)))
        self.assertIsNone(interval(a, dict(a, model="m2", at=130)))
        b["counters"]["request_generation_tokens_count"] = 1
        self.assertNotIn("cost", interval(a,b))
        b["counters"]["disk"] = 0
        self.assertIsNone(interval(a,b))

    @patch("bench.index.reservation.sp.check_output")
    def test_reserved(self, output):
        output.side_effect = ["abc", '[{"Count":-1}] runc null', "abc", "null runc null"]
        self.assertTrue(reserved())
        self.assertFalse(reserved())

    def test_direct(self):
        arm = dict(first=25, read=10, forward=15)
        rows = [dict(wait=w, full_ms=200, equal=True, lead_ms=100, demand=arm, warm=dict(arm, first=15))
                for w in (500, 1500) for _ in range(6)]
        self.assertEqual(summarize(rows)[500]["wins"], 6)
        rows[0]["lead_ms"] = -1
        with self.assertRaises(ValueError):
            summarize(rows)
