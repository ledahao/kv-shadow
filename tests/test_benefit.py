import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from examples.demo import evidence, three_arm_evidence
from kvshadow.benefit import report


class Benefit(unittest.TestCase):
    def test_placement_conflicts_cannot_credit_prefetch(self):
        for factory in (evidence, three_arm_evidence):
            case = dict(factory(), source="isolated")
            row = case["candidate"]["requests"][0]
            row.update(backend="west", rank_count=8)
            row["prefetch"].update(backend="west", rank_count=8)
            self.assertTrue(report(case)["paired"])
            for obj in (case["candidate"], row, row["prefetch"]):
                for bad in (dict(backend="east"), dict(backend=""), dict(rank_count=4),
                            dict(workers=4), dict(ranks=4), dict(workers=8.0), dict(ranks=False),
                            dict(rank_count=True), dict(rank_count=8.0), dict(rank_count=0)):
                    with self.subTest(bad=bad), patch.dict(obj, bad), self.assertRaises(ValueError):
                        report(case)
            for arm in ("baseline", "recompute") if "recompute" in case else ("baseline",):
                for diff in (dict(backend="east"), dict(rank_count=4), dict(workers=4), dict(ranks=4)):
                    with patch.dict(case[arm]["requests"][0], diff):
                        result = report(case)
                        self.assertFalse(result["paired"])
                        self.assertEqual(result["excluded_reason"], "different_engine_placement")

    def test_reasoning_tokens_cannot_exceed_the_single_generation(self):
        from kvshadow.vllm_events import check_usage
        for factory in (evidence, three_arm_evidence):
            case = dict(factory(), source="isolated")
            row = case["candidate"]["requests"][0]
            for record in (row, row["prefetch"]):
                for prompt, output in (("prompt_tokens", "completion_tokens"),
                                       ("input_tokens", "output_tokens")):
                    usage = {prompt: 512, output: 8}
                    detail = output + "_details"
                    record["usage"] = usage
                    for count in (0, 8, None):
                        usage[detail] = dict(reasoning_tokens=count)
                        self.assertTrue(report(case)["paired"])
                    for bad in ([], *[dict(reasoning_tokens=n) for n in (-1, 9, True, 1.0)]):
                        usage[detail] = bad
                        with self.subTest(bad=bad), self.assertRaises(ValueError):
                            report(case)
                    del record["usage"]
                    with self.assertRaisesRegex(ValueError, "reasoning"):
                        check_usage({prompt: 512, "total_tokens": 520,
                                     detail: dict(reasoning_tokens=9)}, 512, 480, None)

    def test_reasoning_echoes_must_agree_for_the_same_request(self):
        for factory in (evidence, three_arm_evidence):
            case = dict(factory(), source="isolated")
            row = case["candidate"]["requests"][0]
            row["usage"] = dict(input_tokens=512, output_tokens_details=dict(reasoning_tokens=8))
            proof = row["prefetch"]
            for key, detail in (("prompt_tokens", "completion_tokens_details"),
                                ("input_tokens", "output_tokens_details")):
                for n in (0, 1, 7):
                    proof["usage"] = {key: 512, detail: dict(reasoning_tokens=n)}
                    with self.assertRaisesRegex(ValueError, "conflicting reasoning"):
                        report(case)
                for n in (None, 8):
                    proof["usage"] = {key: 512, detail: dict(reasoning_tokens=n)}
                    self.assertTrue(report(case)["paired"])

    def test_raw_clock_echoes_must_share_the_arm_origin(self):
        for factory in (evidence, three_arm_evidence):
            case = dict(factory(), source="isolated")
            row = case["candidate"]["requests"][0]
            proof = row["prefetch"]
            proof.update(submit_mono=10.05, ready_mono=10.08, deadline_ms=110,
                         deadline_mono=10.11, request_mono=10.1)
            row.update(request_mono=10.1, ready_mono=10.08)
            baseline = case["baseline"]["requests"][0]
            baseline.update(request_ms=0, request_mono=99)
            self.assertTrue(report(case)["paired"])
            for record, change in ((proof, dict(submit_mono=10, ready_mono=9)),
                                   (proof, dict(ready_mono=None)), (row, dict(request_mono=False)),
                                   (proof, dict(deadline_mono=10.12)), (row, dict(ready_mono=10.09)),
                                   (baseline, dict(submit_mono=98.99))):
                with patch.dict(record, change), self.assertRaises(ValueError):
                    report(case)
            del proof["deadline_ms"]
            with self.assertRaises(ValueError):
                report(case)

    def test_clock_tolerance_never_changes_strict_consumption_order(self):
        for factory in (evidence, three_arm_evidence):
            case = dict(factory(), source="isolated")
            row = case["candidate"]["requests"][0]
            proof = row["prefetch"]
            proof.update(submit_mono=5.05, ready_ms=99.9999, ready_mono=5.0999999)
            row["request_mono"] = 5.1
            self.assertTrue(report(case)["paired"])
            for change in (dict(ready_mono=5.1), dict(ready_mono=5.1000001),
                           dict(ready_mono=5.0499999, ready_ms=50),
                           dict(deadline_ms=100, deadline_mono=5.0999999),
                           dict(request_mono=5.1000001)):
                with self.subTest(change=change), patch.dict(proof, change), self.assertRaises(ValueError):
                    report(case)

    def test_monotonic_echo_cannot_extend_the_tool_budget_by_rounding(self):
        for factory in (evidence, three_arm_evidence):
            case = dict(factory(), source="isolated")
            row = case["candidate"]["requests"][0]
            proof = row["prefetch"]
            proof.update(submit_mono=10.05, ready_ms=79.9999, ready_mono=10.0799999)
            for record in (row, proof):
                with patch.dict(record, tool_remaining_ms=30):
                    self.assertTrue(report(case)["paired"])
                    with patch.dict(proof, ready_mono=10.08), self.assertRaises(ValueError):
                        report(case)
                with patch.dict(record, tool_remaining_ms=40), patch.dict(
                        proof, deadline_ms=90, deadline_mono=10.09):
                    self.assertTrue(report(case)["paired"])
                    with patch.dict(proof, deadline_mono=10.0900001), self.assertRaises(ValueError):
                        report(case)
            case["candidate"]["elapsed_s"] = 5
            proof.update(ready_ms=3049.9999, ready_mono=13.05, request_ms=3200)
            with self.assertRaises(ValueError):
                report(case)

    def test_cross_arm_tool_counts_must_agree_per_pair(self):
        for factory in (evidence, three_arm_evidence):
            case = dict(factory(), source="isolated")
            def usage(n):
                return dict(input_tokens=512, output_tokens_details=dict(tool_output_tokens_per_turn=[n]))
            proof = case["candidate"]["requests"][0]["prefetch"]
            proof["usage"] = usage(24)
            # Missing counters remain optional in old traces.
            self.assertTrue(report(case)["paired"])
            for arm in ("baseline", "recompute"):
                if arm not in case:
                    continue
                row = case[arm]["requests"][0]
                for n in (0, 23):
                    row["usage"] = usage(n)
                    result = report(case)
                    self.assertEqual(result["excluded_reason"], "different_tool_output_tokens")
                    self.assertFalse(result["paired"])
                    for diff in result.get("comparisons", {"pair": result}).values():
                        self.assertIsNone(diff["cost_saving_pct"])
                        self.assertIsNone(diff["paired_ttft_delta_ms"])
                        self.assertFalse(diff["prefetch_attributable"])
                row["usage"] = usage(24)
                self.assertTrue(report(case)["paired"])

    def test_engine_and_request_tool_output_must_agree(self):
        for factory in (evidence, three_arm_evidence):
            case = dict(factory(), source="isolated")
            row = case["candidate"]["requests"][0]
            usage = dict(input_tokens=512, output_tokens=8)
            row["usage"] = dict(usage, output_tokens_details=dict(tool_output_tokens=24))
            proof = row["prefetch"]
            for count in (0, 23, 25):
                proof["usage"] = dict(usage, output_tokens_details=dict(tool_output_tokens_per_turn=[count]))
                with self.subTest(count=count), self.assertRaisesRegex(ValueError, "conflicting tool"):
                    report(case)
            for detail in ({}, dict(tool_output_tokens=24), dict(tool_output_tokens_per_turn=[24])):
                proof["usage"] = dict(usage, output_tokens_details=detail)
                result = report(case)
                if "comparisons" in result:
                    result = result["comparisons"]["demand_to_candidate"]
                self.assertTrue(result["prefetch_attributable"])

    def test_tool_output_usage_cannot_merge_turns_on_one_prefetch_ticket(self):
        case = dict(three_arm_evidence(), source="isolated")
        row = case["candidate"]["requests"][0]
        for record in (row, row["prefetch"]):
            detail = dict(output_tokens_per_turn=[8], tool_output_tokens=24,
                          tool_output_tokens_per_turn=[24])
            record["usage"] = dict(input_tokens=512, output_tokens=8, output_tokens_details=detail)
            self.assertTrue(report(case)["comparisons"]["demand_to_candidate"]["prefetch_attributable"])
            for turns, total in (([0, 0], 0), ([23], 24), ([-1], None), ([False], 0),
                                 ([24], 24.0), (None, 0), ([], -1)):
                with self.subTest(turns=turns, total=total), patch.dict(
                        detail, tool_output_tokens_per_turn=turns, tool_output_tokens=total
                ), self.assertRaises(ValueError):
                    report(case)

    def test_responses_usage_rejects_multi_turn_or_conflicting_totals(self):
        case = dict(three_arm_evidence(), source="isolated")
        row = case["candidate"]["requests"][0]
        details = dict(cached_tokens=480, input_tokens_per_turn=[512], cached_tokens_per_turn=[480])
        usage = dict(input_tokens=512, output_tokens=8, total_tokens=520, input_tokens_details=details,
                     output_tokens_details=dict(output_tokens_per_turn=[8]))
        row["usage"] = usage
        self.assertTrue(report(case)["comparisons"]["demand_to_candidate"]["prefetch_attributable"])
        for bad in (dict(prompt_tokens=512), dict(output_tokens=9),
                    dict(input_tokens_details=dict(details, cached_tokens_per_turn=[0])),
                    dict(input_tokens_details=dict(details, cached_tokens_per_turn=[480.0])),
                    dict(input_tokens_details=dict(details, input_tokens_per_turn=[256, 256])),
                    dict(output_tokens_details=dict(output_tokens_per_turn=[4, 4])),
                    dict(output_tokens_details=dict(output_tokens_per_turn=[False]))):
            with self.subTest(change=bad), patch.dict(usage, bad), self.assertRaises(ValueError):
                report(case)
        # The nested receipt may use another API for the same turn.
        row["prefetch"]["usage"] = dict(prompt_tokens=512, prompt_tokens_details=dict(cached_tokens=480))
        self.assertTrue(report(case)["paired"])
        row["prefetch"]["usage"]["prompt_tokens_details"]["cached_tokens"] = 0
        with self.assertRaises(ValueError):
            report(case)

    def test_chat_usage_is_corroboration_only_and_cannot_conflict_with_engine(self):
        usage = dict(prompt_tokens=512, completion_tokens=8, total_tokens=520,
                     prompt_tokens_details=dict(cached_tokens=480, created_cache_tokens=32))
        for factory in (evidence, three_arm_evidence):
            case = dict(factory(), source="isolated")
            row = case["candidate"]["requests"][0]
            proof = row["prefetch"]
            row["usage"] = proof["usage"] = usage
            demand = case["baseline"]["requests"][0]
            for record in (row, proof, demand):
                for change in (dict(prompt_tokens=511), dict(prompt_tokens=512.0),
                               dict(total_tokens=521), dict(total_tokens=False),
                               dict(completion_tokens=7, total_tokens=519),
                               dict(prompt_tokens_details=[]),
                               dict(prompt_tokens_details=dict(cached_tokens=0)),
                               dict(prompt_tokens_details=dict(cached_tokens=480.0))):
                    with patch.dict(record, usage=dict(usage, **change)), self.assertRaises(ValueError):
                        report(case)
            for details in (None, {}, dict(cached_tokens=None), dict(cached_tokens=480)):
                with patch.dict(row, usage=dict(usage, prompt_tokens_details=details)):
                    result = report(case)
                    if "comparisons" in result:
                        result = result["comparisons"]["demand_to_candidate"]
                    self.assertTrue(result["prefetch_attributable"])
            del row["cached_tokens"]
            with self.assertRaises(ValueError):
                report(case)

    def test_matching_aggregate_does_not_replace_per_request_cache_splits(self):
        case = dict(evidence(), source="isolated")
        for name, first in (("baseline", 0), ("candidate", 224)):
            arm = case[name]
            arm["elapsed_s"] = 1
            row = arm["requests"][0]
            other = dict(row, pair="2"*64)
            arm["requests"].append(other)
            for i, (request, local) in enumerate(((row, first), (other, 224-first))):
                request.update(num_local_cached_tokens=local, num_external_cached_tokens=480-local)
                if name == "candidate":
                    ticket = str(4+i)*64
                    request["prefetch"] = dict(request["prefetch"], submit_ms=50+i*250,
                                               ready_ms=80+i*250, request_ms=100+i*250,
                                               ticket=ticket, consumed_ticket=ticket,
                                               warm_offset=224, warm_tokens=256, tokens=256)
        result = report(case)
        self.assertTrue(result["paired"])
        self.assertIs(result["same_cache_split"], False)
        self.assertFalse(result["prefetch_attributable"])
        self.assertEqual(result["effective_prefill_saving_pct"], 25)

    def test_native_prefill_counters_cannot_credit_device_only_hits(self):
        for factory in (evidence, three_arm_evidence):
            case = dict(factory(), source="isolated")
            row = case["candidate"]["requests"][0]
            proof = row["prefetch"]
            stats = dict(num_prompt_tokens=512, num_cached_tokens=480, num_computed_tokens=32,
                         num_local_cached_tokens=0, num_external_cached_tokens=480)
            for obj in (row, proof):
                for bad in (dict(num_cached_tokens=0), dict(num_cached_tokens=480.0),
                            dict(num_prompt_tokens=511), dict(num_computed_tokens=512),
                            dict(num_external_cached_tokens=480),
                            dict(prefill_stats=dict(stats, num_local_cached_tokens=False)),
                            dict(prefill_stats=dict(stats, num_external_cached_tokens=0)),
                            dict(prefill_stats=dict(stats, num_local_cached_tokens=480,
                                                    num_external_cached_tokens=0)),
                            dict(prefill_stats={}), dict(source="synthetic")):
                    with self.subTest(change=bad), patch.dict(obj, bad), self.assertRaises(ValueError):
                        report(case)
            row.update(prefill_stats=dict(stats, num_external_cached_tokens=256,
                                          num_local_cached_tokens=224))
            proof.update(tokens=256, warm_tokens=256, warm_offset=0)
            with self.assertRaises(ValueError):
                report(case)
            proof["warm_offset"] = 224
            with patch.dict(proof, stats), self.assertRaises(ValueError):
                report(case)
            proof.update(num_cached_tokens=480)
            baseline = case["baseline"]["requests"][0]
            for split in ({}, dict(num_local_cached_tokens=480, num_external_cached_tokens=0)):
                with patch.dict(baseline, split):
                    data = report(case)
                    delta = data.get("comparisons", {}).get("demand_to_candidate", data)
                    self.assertIs(delta["same_cache_split"], False)
                    self.assertFalse(delta["prefetch_attributable"])
                    self.assertEqual(delta["cost_saving_pct"], 10)
            baseline.update(num_local_cached_tokens=224, num_external_cached_tokens=256)
            delta = report(case)
            comparison = delta.get("comparisons", {}).get("demand_to_candidate", delta)
            self.assertIs(comparison["same_cache_split"], True)
            self.assertTrue(comparison["prefetch_attributable"])
            if factory == three_arm_evidence:
                case["recompute"]["requests"][0]["num_cached_tokens"] = 480
                with self.assertRaises(ValueError):
                    report(case)

    def test_no_receipt_cannot_hide_preload_in_other_arms(self):
        for factory in (evidence, three_arm_evidence):
            for name in ("baseline", "candidate", "recompute"):
                case = dict(factory(), source="isolated")
                if name not in case:
                    continue
                row = case[name]["requests"][0]
                row.pop("prefetch", None)
                for key, value in (("submitted", True), ("consumed", True), ("ready", True),
                                   ("pending_to_ready", True), ("consumed_ticket", "6"*64),
                                   ("consumed_tokens", 1), ("warm_tokens", 16),
                                   ("warm_offset", 1), ("ready_ms", 0), ("deadline_ms", 100),
                                   ("submit_ms", 0), ("consumed_tokens", False), ("ready", 0)):
                    row[key] = value
                    with self.subTest(arm=name, key=key), self.assertRaises(ValueError):
                        report(case)
                    del row[key]
                row.update(submitted=False, consumed=None, ready=False, consumed_tokens=0,
                           warm_tokens=0, warm_offset=0, consumed_ticket=None, ready_ms=None)
                self.assertTrue(report(case)["paired"])

    def test_request_warm_slice_must_echo_ticket_and_common_end(self):
        for factory in (evidence, three_arm_evidence):
            case = dict(factory(), source="isolated")
            row = case["candidate"]["requests"][0]
            proof = row["prefetch"]
            row.update(matched_tokens=480, warm_offset=128, warm_tokens=256)
            with self.assertRaises(ValueError):
                report(case)
            proof.update(matched_tokens=480, warm_offset=128, warm_tokens=256, tokens=256)
            self.assertTrue(report(case)["paired"])
            for field, bad in (("matched_tokens", 400), ("warm_offset", 0), ("warm_tokens", 256.0)):
                row[field] = bad
                with self.subTest(field=field), self.assertRaises(ValueError):
                    report(case)
                row[field] = proof[field]

    def test_engine_row_cannot_disagree_with_its_prefetch_receipt(self):
        for factory in (evidence, three_arm_evidence):
            case = dict(factory(), source="isolated")
            row = case["candidate"]["requests"][0]
            proof = row["prefetch"]
            for field, value in (("consumed_ticket", "8"*64), ("consumed_tokens", 0),
                                 ("consumed", False), ("pending_to_ready", False),
                                 ("prefix_changed", True), ("submitted", False), ("ready", False)):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    row[field] = value
                    report(case)
                del row[field]
            row.update(consumed_ticket=proof["ticket"], consumed_tokens=480, consumed=True,
                       ready=True, submitted=True, pending_to_ready=True, prefix_changed=False)
            result = report(case)
            self.assertTrue(result.get("comparisons", {}).get(
                "demand_to_candidate", result)["prefetch_attributable"])
            del proof["consumed_ticket"]
            row.update(consumed_ticket=None, consumed=False, consumed_tokens=0)
            proof["tokens"] = 0
            self.assertEqual(report(case)["arms"]["candidate"]["resolution_pct"], 100)
            proof["consumed"] = None
            with self.assertRaises(ValueError):
                report(case)
            row["consumed"] = None
            self.assertEqual(report(case)["arms"]["candidate"]["unresolved"], 1)

    def test_ready_outside_tool_deadline_is_not_valid_prefetch_evidence(self):
        case = dict(three_arm_evidence(), source="isolated")
        proof = case["candidate"]["requests"][0]["prefetch"]
        for deadline in (49, 80, True, None, 3051):
            with self.subTest(deadline=deadline), self.assertRaises(ValueError):
                proof["deadline_ms"] = deadline
                report(case)
        proof["deadline_ms"] = 110
        self.assertTrue(report(case)["comparisons"]["demand_to_candidate"]["prefetch_attributable"])

    def test_echoed_tool_budget_caps_receipts_with_or_without_deadline(self):
        for factory in (evidence, three_arm_evidence):
            for location in ("row", "receipt", "both"):
                case = dict(factory(), source="isolated")
                row = case["candidate"]["requests"][0]
                proof = row["prefetch"]
                for wait in (None, False, 0, 30, 30.01, 3000, 3001):
                    if location != "row":
                        proof["tool_remaining_ms"] = wait
                    if location != "receipt":
                        row["tool_remaining_ms"] = wait
                    with self.subTest(wait=wait, location=location):
                        if wait in (30.01, 3000):
                            self.assertTrue(report(case)["paired"])
                        else:
                            with self.assertRaises(ValueError):
                                report(case)
                proof.update(tool_remaining_ms=60, deadline_ms=110)
                row["tool_remaining_ms"] = 60
                self.assertTrue(report(case)["paired"])
                row["tool_remaining_ms"] = 61
                with self.assertRaises(ValueError):
                    report(case)
                proof["tool_remaining_ms"] = row["tool_remaining_ms"] = 59
                with self.assertRaises(ValueError):
                    report(case)

    def test_legacy_receipt_cannot_exceed_transport_lifetime(self):
        for factory in (evidence, three_arm_evidence):
            case = dict(factory(), source="isolated")
            candidate = case["candidate"]
            candidate["elapsed_s"] = 5
            proof = candidate["requests"][0]["prefetch"]
            proof.update(ready_ms=3049.99, request_ms=4000)
            self.assertEqual(report(case)["arms"]["candidate"]["resolution_pct"], 100)
            for ready in (3050, 3500):
                proof["ready_ms"] = ready
                with self.subTest(ready=ready), self.assertRaises(ValueError):
                    report(case)

    def test_pair_requires_consistent_request_scope_and_ticket(self):
        for factory in (evidence, three_arm_evidence):
            case = dict(factory(), source="isolated")
            for name in ("baseline", "candidate", "recompute"):
                if name in case:
                    case[name]["requests"][0]["scope"] = "a"*64
            row = case["candidate"]["requests"][0]
            proof = row["prefetch"]
            row["ticket"] = proof["ticket"]
            proof["scope"] = row["scope"]
            result = report(case)
            self.assertTrue(result.get("comparisons", {}).get(
                "demand_to_candidate", result)["prefetch_attributable"])
            for field, value in (("scope", "b"*64), ("ticket", "9"*64)):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    row[field] = value
                    report(case)
                row[field] = proof[field]
            for name in ("baseline", "recompute"):
                if name not in case:
                    continue
                other = case[name]["requests"][0]
                for scope in (None, "8"*64):
                    if scope is None:
                        del other["scope"]
                    else:
                        other["scope"] = scope
                    result = report(case)
                    self.assertEqual(result["excluded_reason"], "different_request_scope")
                    for comparison in result.get("comparisons", {"two": result}).values():
                        self.assertIsNone(comparison["effective_prefill_saving_pct"])
                        self.assertIsNone(comparison["cost_saving_pct"])
                        self.assertFalse(comparison["prefetch_attributable"])
                other["scope"] = proof["scope"]
            for key, value in (("ticket", None), ("scope", None), ("scope", "tenant")):
                row[key] = value
                with self.assertRaises(ValueError):
                    report(case)
                row[key] = proof[key]

    def test_candidate_cannot_claim_credit_from_another_engine_boot_or_estimate(self):
        for factory in (evidence, three_arm_evidence):
            case = dict(factory(), source="isolated")
            for name in ("recompute", "baseline", "candidate"):
                if name in case:
                    case[name]["epoch"] = "boot1"
            row = case["candidate"]["requests"][0]
            proof = row["prefetch"]
            for target, values in ((proof, dict(epoch="boot2", cache_source="prediction")),
                                   (row, dict(epoch="boot2"))):
                for key, value in values.items():
                    target[key] = value
                    with self.subTest(key=key), self.assertRaises(ValueError):
                        report(case)
                    del target[key]
            proof.update(epoch="boot1", cache_source="engine")
            row.update(epoch="boot1", cache_source="engine")
            self.assertTrue(report(case)["paired"])
            case["baseline"]["epoch"] = "boot2"
            d = report(case)
            self.assertFalse(d["paired"])
            self.assertEqual(d["excluded_reason"], "different_engine_epoch")
            for comparison in d.get("comparisons", {"two": d}).values():
                self.assertIsNone(comparison["cost_saving_pct"])
                self.assertFalse(comparison["prefetch_attributable"])
            del case["baseline"]["epoch"]
            self.assertFalse(report(case)["paired"])

    def test_storage_generation_is_separate_from_model_generation(self):
        for factory in (evidence, three_arm_evidence):
            case = dict(factory(), source="isolated")
            for name in ("recompute", "baseline", "candidate"):
                if name in case:
                    case[name]["storage_generation"] = "1"*64
            row = case["candidate"]["requests"][0]
            for obj in (row, row["prefetch"]):
                obj["storage_generation"] = "2"*64
                with self.assertRaises(ValueError):
                    report(case)
                obj["storage_generation"] = "1"*64
            self.assertTrue(report(case)["paired"])
            case["baseline"]["storage_generation"] = "2"*64
            result = report(case)
            self.assertEqual(result["excluded_reason"], "different_storage_generation")
            del case["baseline"]["storage_generation"]
            self.assertFalse(report(case)["paired"])

    def test_explicit_cache_source_is_not_an_engine_measurement(self):
        for factory in (evidence, three_arm_evidence):
            case = dict(factory(), source="business")
            for name in ("baseline", "candidate"):
                row = case[name]["requests"][0]
                row["cache_source"] = "estimate"
                with self.assertRaises(ValueError):
                    report(case)
                row["cache_source"] = "engine"
            self.assertTrue(report(case)["paired"])

    def test_arm_cannot_change_window_or_currency(self):
        for key, value in (("currency", "USD"), ("concurrency", True), ("source", "synthetic")):
            with self.subTest(key=key):
                case = three_arm_evidence()
                case["source"] = "business"
                case["candidate"][key] = value
                with self.assertRaises(ValueError):
                    report(case)
                case["candidate"][key] = case[key]
                report(case)

    def test_window_terms_cannot_be_overridden_by_a_request_or_ticket(self):
        for factory in (evidence, three_arm_evidence):
            data = dict(factory(), source="isolated")
            for name in ("baseline", "candidate", "recompute"):
                if name not in data:
                    continue
                arm = data[name]
                row = arm["requests"][0]
                for record in ([row, row["prefetch"]] if "prefetch" in row else [row]):
                    for field, bad in (("currency", "USD"), ("concurrency", True),
                                       ("mode", "adaptive"), ("elapsed_s", .01),
                                       ("group_hour", 99), ("extra_cost", False)):
                        record[field] = bad
                        with self.subTest(arm=name, field=field), self.assertRaises(ValueError):
                            report(data)
                        record[field] = arm[field] if field in arm else data[field]
            result = report(data)
            delta = result.get("comparisons", {}).get("demand_to_candidate", result)
            self.assertTrue(delta["prefetch_attributable"])
            self.assertEqual(delta["cost_saving_pct"], 10)
            if factory == three_arm_evidence:
                self.assertFalse(result["candidate_beats_both"]["cost"])
            del data["candidate"]["group_hour"]
            with self.assertRaises(ValueError):
                report(data)

    def test_three_arm_net_can_lose_despite_incremental_win(self):
        case = three_arm_evidence()
        result = report(case)
        self.assertEqual(result["schema"], "kv-shadow.benefit.v2")
        self.assertEqual(result["candidate_beats_both"],
                         dict(median_ttft=False, effective_prefill=False, cost=False))
        comp = result["comparisons"]
        self.assertEqual(comp["recompute_to_candidate"]["cost_saving_pct"], -12.5)
        self.assertEqual(comp["recompute_to_demand"]["cost_saving_pct"], -25)
        inc = comp["demand_to_candidate"]
        self.assertEqual(inc["cost_saving_pct"], 10)
        self.assertAlmostEqual(inc["cost_saved_per_million"], 250 / 520, places=6)
        self.assertFalse(inc["prefetch_attributable"])
        case["source"] = "isolated"
        case["recompute"].update(elapsed_s=.3)
        case["recompute"]["requests"][0].update(wall_ms=180, ttft_ms=110)
        result = report(case)
        self.assertTrue(all(result["candidate_beats_both"].values()))
        self.assertTrue(result["comparisons"]["demand_to_candidate"]["prefetch_attributable"])
        self.assertFalse(result["comparisons"]["recompute_to_candidate"]["prefetch_attributable"])
        case["candidate"]["mode"] = "adaptive"
        self.assertFalse(report(case)["comparisons"]["demand_to_candidate"]["prefetch_attributable"])

    def test_three_arm_cost_and_pair_gates(self):
        for field, value in (("group_hour", 37), ("extra_cost", None)):
            case = three_arm_evidence()
            case["recompute"][field] = value
            self.assertIsNone(report(case)["candidate_beats_both"]["cost"])
        for field, value in (("output_digest", "2"*64), ("cached_tokens", None), ("pair", "a"*64)):
            case = three_arm_evidence()
            case["source"] = "business"
            case["recompute"]["requests"][0][field] = value
            result = report(case)
            self.assertFalse(result["paired"])
            self.assertTrue(all(x is None for x in result["candidate_beats_both"].values()))
            for comp in result["comparisons"].values():
                self.assertFalse(comp["prefetch_attributable"])
                self.assertIsNone(comp["cost_saved_per_million"])
                self.assertIsNone(comp["paired_ttft_delta_ms"])
        case = evidence()
        case["baseline"]["mode"] = "recompute"
        with self.assertRaises(ValueError):
            report(case)
        case = three_arm_evidence()
        case["recompute"]["mode"] = "demand"
        with self.assertRaises(ValueError):
            report(case)

    def test_missing_request_time_still_has_a_submit_lower_bound(self):
        case = evidence()
        arm = case["candidate"]
        row = arm["requests"][0]
        proof = row["prefetch"]
        del proof["request_ms"], proof["ready_ms"], proof["consumed_ticket"]
        proof.update(tokens=0, pending_to_ready=None, submit_ms=100)
        self.assertEqual(report(case)["arms"]["candidate"]["unresolved"], 1)
        proof["submit_ms"] = 101
        with self.assertRaises(ValueError):
            report(case)
        arm["elapsed_s"] = .5
        next_row = dict(row, pair="8"*64, request_ms=225)
        del next_row["prefetch"]
        arm["requests"].append(next_row)
        with self.assertRaises(ValueError):
            report(case)
        next_row["request_ms"] = 226
        self.assertEqual(report(case)["arms"]["candidate"]["unresolved"], 1)

    def test_conflicting_engine_echo_cannot_credit_a_different_request(self):
        case = three_arm_evidence()
        case["source"] = "isolated"
        row = case["candidate"]["requests"][0]
        proof = row["prefetch"]
        for obj, field, value in ((row, "workload", "3"*64), (row, "generation", "4"*64),
                                  (row, "group", "5"*64), (row, "layout_id", "6"*64),
                                  (proof, "finish", "length"),
                                  (proof, "wall_ms", row["wall_ms"] + 1),
                                  (proof, "ttft_ms", row["ttft_ms"] + 1),
                                  (proof, "decode_ms", row["decode_ms"] + 1),
                                  (proof, "output_digest", "6"*64), (proof, "output_tokens", 8.0)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                obj[field] = value
                report(case)
            del obj[field]
        proof.update({k: row[k] for k in ("finish", "output_tokens", "output_digest",
                                          "wall_ms", "ttft_ms", "decode_ms")})
        self.assertTrue(report(case)["comparisons"]["demand_to_candidate"]["prefetch_attributable"])

    def test_negative_feedback_requires_identity_window_and_engine(self):
        case = evidence()
        row = case["candidate"]["requests"][0]
        p = row["prefetch"]
        del p["consumed_ticket"]
        p.update(tokens=0)

        def arm():
            return report(case)["arms"]["candidate"]

        self.assertEqual(arm()["resolution_pct"], 100)
        self.assertEqual(arm()["consumption_pct"], 0)
        for obj, field in ((p, "source"), (p, "input_digest"), (p, "request_ms"),
                           (p, "submit_ms"), (row, "cached_tokens")):
            val = obj.pop(field)
            self.assertEqual(arm()["unresolved"], 1)
            self.assertIsNone(arm()["consumption_pct"])
            obj[field] = val
        for field, value in (("input_digest", "a"*64), ("request_ms", 5000),
                             ("submit_ms", 101), ("ready_ms", 1), ("tokens", False)):
            val = p[field]
            p[field] = value
            with self.assertRaises(ValueError):
                report(case)
            p[field] = val
        row["finish"] = "cancelled"
        self.assertEqual(arm()["resolved"], 0)

    def test_cli_rejects_ambiguous_evidence(self):
        raw = json.dumps(evidence())
        for changed in (raw.replace('"tokens": 480', '"tokens": 0, "tokens": 480'),
                        raw[:-1] + ', "unused": 1e500}'):
            proc = subprocess.run([sys.executable, "-B", "manage.py", "benefit"],
                                  input=changed, text=True, capture_output=True,
                                  cwd=Path(__file__).resolve().parents[1])
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(json.loads(proc.stdout)["ok"])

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
        self.assertIsNone(result["same_cache_split"])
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
                       {"finish": "cancelled"}, {"output_tokens": 1, "decode_ms": 0}):
            case = evidence()
            case["baseline"]["requests"][0].update(change)
            result = report(case)
            self.assertFalse(result["paired"])
            self.assertIsNone(result["effective_prefill_saving_pct"])
            self.assertIsNone(result["cost_saving_pct"])
        case = evidence()
        case["candidate"]["group"] = "d"*64
        self.assertFalse(report(case)["paired"])

    def test_single_token_has_no_decode_interval(self):
        case = evidence()
        for name in ("baseline", "candidate"):
            case[name]["requests"][0].update(output_tokens=1, wall_ms=125, ttft_ms=5,
                                             decode_ms=0)
        case["slo"] = dict(ttft_ms=10, tpot_ms=10)
        result = report(case)
        self.assertEqual(result["effective_prefill_saving_pct"], 0)
        self.assertIsNone(result["arms"]["candidate"]["slo_rps"])
        case["candidate"]["requests"][0]["decode_ms"] = 120
        with self.assertRaises(ValueError):
            report(case)

    def test_unknown_slo_fields_and_contradictory_wait(self):
        case = evidence()
        case["slo"] = dict(ttft_ms=10, tpot_ms=10, private="unrelated")
        with self.assertRaises(ValueError):
            report(case)
        del case["slo"]
        receipt = case["candidate"]["requests"][0]["prefetch"]
        del receipt["consumed_ticket"], receipt["ready_ms"]
        receipt["tokens"] = 0
        for bad in (True, 1, "false"):
            receipt["pending_to_ready"] = bad
            with self.assertRaises(ValueError):
                report(case)
        receipt["pending_to_ready"] = False
        self.assertEqual(report(case)["arms"]["candidate"]["resolved"], 1)

    def test_explicit_receipt_bindings_and_consumed_span(self):
        case = dict(evidence(), source="isolated")
        arm = case["candidate"]
        row = arm["requests"][0]
        proof = row["prefetch"]
        proof.update({k: arm[k] for k in ("generation", "workload", "group")})
        proof.update({k: row[k] for k in ("pair", "input_tokens", "cached_tokens")})
        proof.update(warm_offset=80, warm_tokens=256, tokens=256, consumed_tokens=256)
        self.assertTrue(report(case)["prefetch_attributable"])
        for field, bad in (("generation", "0"*64), ("workload", "0"*64),
                           ("group", "0"*64), ("pair", "0"*64), ("input_tokens", 512.0),
                           ("cached_tokens", 479), ("consumed_tokens", 255),
                           ("warm_tokens", 128), ("warm_offset", True),
                           ("warm_offset", 225), ("warm_offset", -1)):
            with self.subTest(field=field, value=bad):
                row["prefetch"] = dict(proof, **{field: bad})
                with self.assertRaises(ValueError):
                    report(case)
        row["prefetch"] = proof
        del proof["consumed_ticket"]
        self.assertEqual(report(case)["arms"]["candidate"]["unresolved"], 1)
        proof.update(tokens=0, consumed_tokens=0, warm_offset=256)
        with self.assertRaises(ValueError):
            report(case)
        proof["warm_offset"] = 224
        self.assertEqual(report(case)["arms"]["candidate"]["consumption_pct"], 0)
        del proof["warm_tokens"]
        with self.assertRaises(ValueError):
            report(case)

    def test_consumed_span_must_fit_predicted_prefix(self):
        case = dict(three_arm_evidence(), source="isolated")
        proof = case["candidate"]["requests"][0]["prefetch"]
        for matched in (True, None, 0, 256, 480.0, 512, 513):
            proof["matched_tokens"] = matched
            with self.subTest(matched=matched), self.assertRaises(ValueError):
                report(case)
        proof.update(matched_tokens=400, warm_offset=145, warm_tokens=256, tokens=256)
        with self.assertRaises(ValueError):
            report(case)
        proof.update(warm_offset=144)
        self.assertTrue(report(case)["comparisons"]["demand_to_candidate"]["prefetch_attributable"])

    def test_hybrid_slice_needs_common_endpoint_and_paired_layout(self):
        for factory in (evidence, three_arm_evidence):
            case = dict(factory(), source="isolated")
            proof = case["candidate"]["requests"][0]["prefetch"]
            for name in ("baseline", "candidate", "recompute"):
                if name in case:
                    case[name]["layout_id"] = "3"*64
            proof.update(warm_offset=0, warm_tokens=256, tokens=256)
            result = report(case)
            self.assertEqual(result["arms"]["candidate"]["unresolved"], 1)
            self.assertFalse(result.get("comparisons", {}).get(
                "demand_to_candidate", result)["prefetch_attributable"])
            proof["matched_tokens"] = 480
            self.assertEqual(report(case)["arms"]["candidate"]["consumed"], 1)
            proof["layout_id"] = "4"*64
            with self.assertRaises(ValueError):
                report(case)
            proof["layout_id"] = "3"*64
            case["baseline"]["layout_id"] = "4"*64
            self.assertEqual(report(case)["excluded_reason"], "different_cache_layout")
            for name in ("baseline", "candidate"):
                del case[name]["layout_id"]
                case[name]["requests"][0]["cached_tokens"] = 256
            with self.assertRaises(ValueError):
                report(case)

    def test_implicit_hit_cannot_include_final_token(self):
        for fields in (dict(tokens=512), dict(tokens=480, warm_offset=32, warm_tokens=480)):
            case = dict(three_arm_evidence(), source="isolated")
            for name in ("candidate", "baseline"):
                case[name]["requests"][0]["cached_tokens"] = 512
            case["candidate"]["requests"][0]["prefetch"].update(fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                report(case)

    def test_receipt_only_layout_cannot_establish_paired_prefetch(self):
        case = dict(three_arm_evidence(), source="isolated")
        proof = case["candidate"]["requests"][0]["prefetch"]
        proof.update(layout_id="7"*64, matched_tokens=480)
        result = report(case)
        self.assertEqual(result["arms"]["candidate"]["consumed"], 1)
        comp = result["comparisons"]["demand_to_candidate"]
        self.assertFalse(comp["prefetch_attributable"])
        self.assertEqual(comp["cost_saving_pct"], 10)
        for name in ("baseline", "candidate", "recompute"):
            case[name]["layout_id"] = proof["layout_id"]
        self.assertTrue(report(case)["comparisons"]["demand_to_candidate"]["prefetch_attributable"])

    def test_shortened_tool_result_keeps_cost_without_credit(self):
        case = dict(three_arm_evidence(), source="isolated")
        proof = case["candidate"]["requests"][0]["prefetch"]
        del proof["consumed_ticket"]
        proof.update(prefix_changed=True, consumed=None, tokens=0,
                     matched_tokens=768, warm_offset=512, warm_tokens=256)
        result = report(case)
        self.assertEqual(result["arms"]["candidate"]["unresolved"], 1)
        comp = result["comparisons"]["demand_to_candidate"]
        self.assertFalse(comp["prefetch_attributable"])
        self.assertEqual(comp["cost_saving_pct"], 10)
        for field, bad in (("tokens", 1), ("consumed", False), ("matched_tokens", 131073),
                           ("warm_tokens", 257), ("prefix_changed", False)):
            case["candidate"]["requests"][0]["prefetch"] = dict(proof, **{field: bad})
            with self.subTest(field=field), self.assertRaises(ValueError):
                report(case)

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

    def test_window_includes_every_timed_request_even_without_prefetch(self):
        for name in ("recompute", "baseline", "candidate"):
            case = three_arm_evidence()
            arm = case[name]
            row = arm["requests"][0]
            for start in (-1, True, arm["elapsed_s"] * 1000 - row["wall_ms"] + 1):
                row["request_ms"] = start
                with self.subTest(arm=name, start=start), self.assertRaises(ValueError):
                    report(case)
            row["request_ms"] = 100
            self.assertTrue(report(case)["paired"])
        row["request_ms"] = 99
        with self.assertRaises(ValueError):
            report(case)
        del row["prefetch"]["request_ms"]
        row["request_ms"] = 100
        case["source"] = "isolated"
        self.assertTrue(report(case)["comparisons"]["demand_to_candidate"]["prefetch_attributable"])
        arm = case["baseline"]
        arm["elapsed_s"] = 1
        arm["requests"].append(dict(arm["requests"][0], pair="2"*64, request_ms=140))
        with self.assertRaises(ValueError):
            report(case)

    def test_explicit_outcomes_must_agree_with_proof(self):
        case = dict(evidence(), source="business")
        row = case["candidate"]["requests"][0]
        proof = row["prefetch"]
        proof.update(ready=True, consumed=True, prefix_changed=False)
        self.assertTrue(report(case)["prefetch_attributable"])
        for change in (dict(consumed=False), dict(consumed=1), dict(consumed=None),
                       dict(ready=False), dict(ready=1), dict(prefix_changed=True)):
            row["prefetch"] = dict(proof, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                report(case)
        row["prefetch"] = proof
        del proof["consumed_ticket"]
        proof.update(tokens=0)
        with self.assertRaises(ValueError):
            report(case)
        for status in (dict(consumed=None), dict(consumed=None, prefix_changed=True)):
            proof.update(status)
            self.assertEqual(report(case)["arms"]["candidate"]["unresolved"], 1)
        proof.update(consumed=False, prefix_changed=False)
        self.assertEqual(report(case)["arms"]["candidate"]["consumption_pct"], 0)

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
        second = case["candidate"]["requests"][1]["prefetch"]
        second["submit_ms"] = 125  # Tool wait may overlap the first request.
        self.assertTrue(report(case)["prefetch_attributable"])
        second["submit_ms"] = 25
        with self.assertRaises(ValueError):
            report(case)

    def test_slo_from_successful_requests(self):
        arms = report(dict(evidence(), slo={"ttft_ms": 80, "tpot_ms": 10}))["arms"]
        self.assertEqual(arms["baseline"]["slo_rps"], 0)
        self.assertGreater(arms["candidate"]["slo_rps"], 4)
        self.assertIsNone(arms["baseline"]["ttft_ms"]["p99"])
        self.assertEqual(arms["candidate"]["success_pct"], 100)
