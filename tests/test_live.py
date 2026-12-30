import json
import unittest
from unittest.mock import patch

from bench.agent_cpu import summarize
from bench.index.reservation import reserved
from kvshadow.live import interval, parse


class Live(unittest.TestCase):
    def test_reset_or_churn_hidden_by_aggregation(self):
        def sample(n, m, stamp, second="e2", reorder=False):
            lines = []
            for engine, count in (("e1", n), (second, m)):
                labels = [f'engine="{engine}"', 'model_name="m"']
                if reorder:
                    labels.reverse()
                lines.append("vllm:prefix_cache_queries_total{" + ",".join(labels) + "} " + str(count))
            return dict(parse("\n".join(lines)), at=stamp)

        previous = sample(100, 100, 10)
        self.assertIsNone(interval(previous, sample(1, 230, 30)))
        self.assertIsNone(interval(previous, sample(120, 120, 30, second="e3")))
        self.assertIsNotNone(interval(previous, sample(120, 120, 30, reorder=True)))
        with self.assertRaises(ValueError):
            sample(100, 120, 30, second="e1")

    def test_inconsistent_hits_and_label_suffixes(self):
        def sample(n, hit, stamp):
            text = (f'vllm:prefix_cache_queries_total{{model_name="m"}} {n}\n'
                    f'vllm:prefix_cache_hits_total{{model_name="m"}} {hit}\n'
                    f'vllm:request_success_total{{model_name="m",other_finished_reason="stop"}} {n}\n'
                    f'vllm:prompt_tokens_cached_by_source_total{{model_name="m",other_source="disk"}} {n}')
            return dict(parse(text), at=stamp)

        first = sample(100, 5, 10)
        self.assertNotIn("ok", first["counters"])
        self.assertNotIn("disk", first["counters"])
        self.assertIsNone(interval(first, sample(110, 16, 30)))

    def test_partial_hit_counters_do_not_imply_zero(self):
        def sample(value, at):
            lines = [f'vllm:prefix_cache_queries_total{{engine="{i}",model_name="m"}} {value}'
                     for i in (1, 2)]
            lines.append(f'vllm:prefix_cache_hits_total{{engine="1",model_name="m"}} {value}')
            return dict(parse("\n".join(lines)), at=at)

        delta = interval(sample(10, 10), sample(20, 30))
        self.assertNotIn("prefix_hit_pct", delta)
        self.assertEqual(delta["counts"]["prefix_cache_queries_total"], 20)

    def test_latency_mean_requires_coverage_of_active_replicas(self):
        def sample(n, active, other):
            rows = []
            for engine, ok in (("a", 1), ("b", active)):
                tags = f'model_name="m",engine="{engine}"'
                rows.append(f'vllm:prefix_cache_queries_total{{{tags}}} {n*100}')
                rows.append(f'vllm:request_success_total{{{tags},finished_reason="stop"}} {ok*n}')
                for name in ("time_to_first_token", "request_prefill_time"):
                    count = 1 if engine == "a" else other
                    if count is not None:
                        rows.append(f'vllm:{name}_seconds_count{{{tags}}} {count*n}')
                        rows.append(f'vllm:{name}_seconds_sum{{{tags}}} {count*n*.25}')
            return dict(parse("\n".join(rows)), at=10*n)

        for active, other, expected in ((1, None, None), (1, 0, None), (1, 1, 250), (0, None, 250)):
            delta = interval(sample(1, active, other), sample(2, active, other))
            for name in ("time_to_first_token", "request_prefill_time"):
                with self.subTest(active=active, other=other, name=name):
                    self.assertEqual(delta.get(name+"_mean_ms"), expected)

    def test_latency_pairs_require_matching_series_and_positive_counts(self):
        def sample(n, at, label, count):
            rows = [f'vllm:prefix_cache_queries_total{{model_name="m"}} {50*n}',
                    f'vllm:prefix_cache_hits_total{{model_name="m"}} {20*n}']
            for name in ("time_to_first_token", "request_prefill_time"):
                for kind, tags, value in (("sum", 'engine="a"', .6*n),
                                          ("count", label, count*n),
                                          ("sum", 'engine="c"', .4*n),
                                          ("count", 'engine="c"', 3*n)):
                    rows.append(f'vllm:{name}_seconds_{kind}{{model_name="m",{tags}}} {value}')
            return dict(parse("\n".join(rows)), at=at)

        for label, count in [('engine="b"', 2), ('engine="a",finished_reason="stop"', 2),
                             ('engine="a"', 0), ('engine="a"', 2)]:
            delta = interval(sample(1, 10, label, count), sample(2, 30, label, count))
            self.assertEqual(delta["prefix_hit_pct"], 40)
            for name in ("time_to_first_token", "request_prefill_time"):
                self.assertEqual(delta["counts"][name+"_seconds_sum"], 1)
                self.assertEqual(delta.get(name+"_mean_ms"),
                                 200 if count and label == 'engine="a"' else None)

    def test_latency_preserves_small_delta_beside_large_idle_counter(self):
        def sample(n, at):
            rows = [f'vllm:prefix_cache_queries_total{{model_name="m"}} {50*n}']
            for engine, count, value in (("idle", 1, 1e16), ("active", n, .1*n)):
                labels = f'model_name="m",engine="{engine}"'
                rows += [f'vllm:time_to_first_token_seconds_sum{{{labels}}} {value}',
                         f'vllm:time_to_first_token_seconds_count{{{labels}}} {count}']
            return dict(parse("\n".join(rows)), at=at)

        delta = interval(sample(1, 10), sample(2, 30))
        self.assertEqual(delta["time_to_first_token_mean_ms"], 100)
        self.assertNotIn("request_prefill_time_mean_ms", delta)

    def test_exact_token_billing_beside_idle_replica(self):
        def sample(n):
            rows = []
            for replica, tokens, requests in (("idle", "1e16", 1), ("active", n, n)):
                labels = f'model_name="m",engine="{replica}"'
                for metric in ("prefix_cache_queries_total", "prefix_cache_hits_total",
                               "request_prompt_tokens_sum"):
                    rows.append(f"vllm:{metric}{{{labels}}} {tokens}")
                for metric in ("request_generation_tokens_sum", "request_generation_tokens_count",
                               "request_prompt_tokens_count"):
                    rows.append(f"vllm:{metric}{{{labels}}} {requests}")
                rows.append(f'vllm:request_success_total{{{labels},finished_reason="stop"}} {requests}')
            return dict(parse("\n".join(rows)), at=10+n*20)

        a, b = sample(0), sample(1)
        r = interval(json.loads(json.dumps(a)), b, 20, "CNY")
        self.assertEqual(r["prefix_hit_pct"], 100)
        self.assertEqual(r["cost"]["effective_tokens"], 2)
        self.assertEqual(r["counts"]["prefix_cache_queries_total"], 1)
        for series in a["series"].values():
            series[0] = float(series[0])
        self.assertIsNone(interval(a, b))

    def test_large_decimal_counter_units_survive_scientific_notation(self):
        def sample(value, at):
            return dict(parse(f'vllm:prefix_cache_queries_total{{model_name="m"}} {value}'), at=at)
        a = sample("10000000000000000", 10)
        b = sample("1.0000000000000001e16", 30)
        self.assertEqual(interval(a, b)["counts"]["prefix_cache_queries_total"], 1)
        for value in ("10000000000000000.1", "1e-1000"):
            with self.assertRaises(ValueError):
                sample(value, 10)

    def test_cost_requires_per_engine_reconciliation(self):
        def sample(stamp, a, b):
            rows = []
            for engine, (n, successes) in (("e1", a), ("e2", b)):
                values = dict(prefix_cache_queries_total=10*n, request_prompt_tokens_sum=10*n,
                              request_prompt_tokens_count=n, request_generation_tokens_count=n,
                              request_generation_tokens_sum=3*n, request_success_total=successes)
                for metric, value in values.items():
                    labels = f'engine="{engine}",model_name="m"'
                    if metric == "request_success_total":
                        labels += ',finished_reason="stop"'
                    rows.append(f"vllm:{metric}{{{labels}}} {value}")
            return dict(parse("\n".join(rows)), at=stamp)

        start = sample(10, (10, 10), (10, 10))
        mismatch = sample(30, (11, 12), (12, 11))
        self.assertNotIn("cost", interval(start, mismatch, 20, "CNY"))
        ok = interval(start, sample(30, (11, 11), (12, 12)), 20, "CNY")
        self.assertEqual(ok["cost"]["effective_tokens"], 39)

    def test_billing_reconciles_finish_reasons_inside_each_replica(self):
        def sample(n, prompt="stop", generation="stop", extra=False):
            rows = [f'vllm:prefix_cache_queries_total{{model_name="m"}} {10*n}',
                    f'vllm:request_success_total{{model_name="m",finished_reason="stop"}} {n}']
            for kind, reason in (("prompt", prompt), ("generation", generation)):
                label = f',finished_reason="{reason}"' if reason else ""
                for suffix in ("sum", "count"):
                    name = f"vllm:request_{kind}_tokens_{suffix}"
                    rows.append(f'{name}{{model_name="m"{label}}} {n}')
                    if extra:
                        rows.append(f'{name}{{model_name="m"}} 0')
            return dict(parse("\n".join(rows)), at=n*20)

        for args in ((), (None, None), ("private", "private"), ("length", "stop"),
                     (None, "stop"), ("stop", "stop", True)):
            with self.subTest(args=args):
                a, b = sample(1, *args), sample(2, *args)
                self.assertNotIn("private", json.dumps(b))
                result = interval(a, b, 20, "CNY")
                self.assertEqual("cost" in result, args in ((), (None, None)))
                self.assertEqual(result["counts"]["request_prompt_tokens_sum"], 1)

    def test_series_bounds_and_private_labels(self):
        common = 'vllm:prefix_cache_queries_total{model_name="m",engine="sensitive-value"} 9'
        self.assertNotIn("sensitive-value", json.dumps(parse(common)))
        with patch("kvshadow.live.MAX_SERIES", 1), self.assertRaises(ValueError):
            parse(common + "\n" + common.replace("sensitive-value", "other"))
        for bad in ('model_name="m",model_name="n"', 'model_name="m",bad'):
            with self.assertRaises(ValueError):
                parse(f'vllm:prefix_cache_queries_total{{{bad}}} 9')

    def test_labelled_cost_cannot_shift_successes_between_reasons(self):
        def sample(n, mismatch=False):
            rows = [f'vllm:prefix_cache_queries_total{{model_name="m"}} {10*n}']
            for reason, success in (("stop", 2), ("length", 1)):
                labels = f'model_name="m",finished_reason="{reason}"'
                rows.append(f'vllm:request_success_total{{{labels}}} {success*n}')
                counted = (3-success if mismatch else success)*n
                for kind in ("prompt", "generation"):
                    for suffix in ("sum", "count"):
                        rows.append(f"vllm:request_{kind}_tokens_{suffix}{{{labels}}} {counted}")
            return dict(parse("\n".join(rows)), at=n*20)

        a, b = sample(0), sample(1)
        self.assertEqual(interval(a, b)["cost"]["effective_tokens"], 6)
        self.assertNotIn("cost", interval(a, sample(1, True)))
        for row in a["series"].values():
            row[1] = row[1][-64:]
        self.assertIsNone(interval(a, b))

    def test_old_baseline_rewarms_and_serialized_samples_round_trip(self):
        raw = r'vllm:prefix_cache_queries_total{model_name="m",engine="a,b=\"x\""} 5 1234'
        baseline = dict(parse(raw), at=10)
        current = dict(parse(raw.replace(" 5 ", " 9 ")), at=30)
        prior = json.loads(json.dumps(baseline))
        self.assertEqual(interval(prior, current)["counts"]["prefix_cache_queries_total"], 4)
        del prior["series"]
        self.assertIsNone(interval(prior, current))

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
