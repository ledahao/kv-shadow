import unittest

from examples.demo import evidence
from kvshadow.benefit import report


class Benefit(unittest.TestCase):
    def test_prefill_and_window_differ(self):
        case = evidence()
        result = report(case)
        self.assertEqual(result["effective_prefill_saving_pct"], 25)
        self.assertEqual(result["paired_ttft_delta_ms"]["median"], 25)
        self.assertIsNone(result["paired_ttft_delta_ms"]["p95"])
        self.assertEqual(result["cost_saving_pct"], 10)
        self.assertFalse(result["prefetch_attributable"])
        case["source"] = "isolated"
        case["candidate"]["extra_cost"] = .001
        result = report(case)
        self.assertTrue(result["prefetch_attributable"])
        self.assertLess(result["cost_saving_pct"], 0)

    def test_unknown_evidence_and_fee(self):
        case = evidence()
        case["source"] = "business"
        del case["baseline"]["extra_cost"]
        del case["candidate"]["requests"][0]["prefetch"]["consumed_ticket"]
        result = report(case)
        self.assertIsNone(result["cost_saving_pct"])
        self.assertIsNone(result["arms"]["candidate"]["consumption_pct"])
        self.assertFalse(result["prefetch_attributable"])
        del case["candidate"]["group_hour"]
        self.assertIsNone(report(case)["effective_prefill_saving_pct"])

    def test_bad_comparisons_suppressed(self):
        for change in ({"output_digest": "0"*64}, {"pair": "0"*64}, {"input_digest": "0"*64},
                       {"finish": "cancelled"}, {"output_tokens": 1}):
            case = evidence()
            case["baseline"]["requests"][0].update(change)
            result = report(case)
            self.assertFalse(result["paired"])
            self.assertIsNone(result["effective_prefill_saving_pct"])
            self.assertIsNone(result["cost_saving_pct"])
        case = evidence()
        case["candidate"]["group"] = "d"*64
        self.assertFalse(report(case)["paired"])

    def test_bad_proof_rejected(self):
        for change in ({"ready_ms": 100}, {"pending_to_ready": False}, {"tokens": 481},
                       {"consumed_ticket": "2"*64}, {"source": "agent"}):
            case = evidence()
            case["candidate"]["requests"][0]["prefetch"].update(change)
            with self.assertRaises(ValueError):
                report(case)
        for field, value in (("concurrency", 2), ("concurrency", True)):
            with self.assertRaises(ValueError):
                report(dict(evidence(), **{field: value}))
        case = evidence()
        case["baseline"]["elapsed_s"] = .12
        with self.assertRaises(ValueError):
            report(case)

    def test_prefetch_attribution_requires_matching_demand_reuse(self):
        for count in (None, 0, 479):
            case = evidence()
            case["source"] = "isolated"
            case["baseline"]["requests"][0]["cached_tokens"] = count
            result = report(case)
            self.assertTrue(result["paired"])
            self.assertFalse(result["prefetch_attributable"])

    def test_serial_window_rejects_overlapping_consumption(self):
        case = evidence()
        case["source"] = "isolated"
        for arm in ("baseline", "candidate"):
            other = dict(case[arm]["requests"][0], pair="9"*64)
            if "prefetch" in other:
                other["prefetch"] = dict(other["prefetch"], ticket="2"*64, consumed_ticket="2"*64)
            case[arm]["requests"].append(other)
            case[arm]["elapsed_s"] *= 2
        with self.assertRaises(ValueError):
            report(case)
        case["candidate"]["requests"][1]["prefetch"].update(
            submit_ms=250, ready_ms=275, request_ms=300)
        self.assertTrue(report(case)["prefetch_attributable"])

    def test_slo_from_successful_requests(self):
        arms = report(dict(evidence(), slo={"ttft_ms": 80, "tpot_ms": 10}))["arms"]
        self.assertEqual(arms["baseline"]["slo_rps"], 0)
        self.assertGreater(arms["candidate"]["slo_rps"], 4)
        self.assertIsNone(arms["baseline"]["ttft_ms"]["p99"])
        self.assertEqual(arms["candidate"]["success_pct"], 100)
