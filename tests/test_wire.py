"""Differential tests for the bounded JSONL decoder and group proofs."""
import hashlib
import json
import random
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from examples.demo import events
from kvshadow.control import Control, prediction_keys
from kvshadow.layout import Layout
from kvshadow.wire import MAX_LINE, LiteralTail, Prefix, Sequence, decode


class WireTests(unittest.TestCase):
    def test_acceptance_keeps_failed_trials_without_inventing_timings(self):
        from bench import acceptance as bench
        failures = [bench.subprocess.CalledProcessError(1, ["private"]),
                    bench.subprocess.TimeoutExpired(["private"], 120)]
        with patch.object(bench.subprocess, "run", side_effect=failures*6):
            report = bench.measure(suite="interleaved")
        self.assertFalse(report["passed"])
        self.assertNotIn("private", json.dumps(report))
        self.assertEqual(len(report["rows"]), 12)
        for row in report["rows"]:
            self.assertGreaterEqual(row["monotonic_ms"], 0)
            self.assertIn("clock_discontinuity", row)
            self.assertNotIn("with_json_ms", row)
        self.assertEqual(report["rows"][0]["error"], "child_exit")
        self.assertEqual(report["rows"][0]["exit_code"], 1)
        self.assertEqual(report["rows"][-1]["error"], "timeout")
        self.assertIsNone(report["rows"][-1]["exit_code"])
        for message, expected in (("ValueError: invalid control input", "control_input"),
                                  ("RuntimeError: incorrect matching boundary or target", "match_or_target"),
                                  ("ValueError: invalid control input private", "child_exit")):
            exc = bench.subprocess.CalledProcessError(1, [], stderr="private\n"+message+"\n")
            self.assertEqual(bench.failure_kind(exc), expected)

    def test_elapsed_detects_clock_jumps_in_both_directions(self):
        from bench import acceptance as bench
        with patch.object(bench.time, "monotonic_ns", return_value=11_000_000_000):
            for delta in (0, 1_999_999_999, 2_000_000_000, -2_000_000_000, 100_000_000_000):
                with patch.object(bench.time, "time_ns", return_value=13_000_000_000+delta):
                    row = bench.elapsed((3_000_000_000, 1_000_000_000))
                    self.assertEqual(row["monotonic_ms"], 10000)
                    self.assertIs(row["clock_discontinuity"], abs(delta) >= 2_000_000_000)

    def test_acceptance_uses_explicit_suite_and_checks_timed_input(self):
        from bench import acceptance as bench
        self.assertEqual(bench.SUITES["full"], tuple(bench.CASES))
        self.assertEqual((len(bench.SUITES["reorder"]), len(bench.SUITES["late-head"])), (51, 4))
        self.assertEqual(len(bench.SUITES["adjacent"]), 4)
        self.assertLess(set(bench.SUITES["adjacent"]), set(bench.SUITES["reorder"]))
        for case in bench.SUITES["adjacent"]:
            opts = bench.CASES[case]
            self.assertEqual((int(opts[opts.index("--late-range")+1])+1)*64,
                             int(opts[opts.index("--partial-at")+1]))
        self.assertEqual(len(bench.SUITES["late-gap"]), 5)
        self.assertLess(set(bench.SUITES["late-gap"]), set(bench.SUITES["reorder"]))
        self.assertEqual(len(bench.SUITES["early"]), 4)
        self.assertLess(set(bench.SUITES["early"]), set(bench.SUITES["reorder"]))
        self.assertEqual(len(bench.SUITES["partial"]), 4)
        self.assertLess(set(bench.SUITES["partial"]), set(bench.SUITES["reorder"]))
        self.assertEqual(len(bench.SUITES["gap"]), 5)
        self.assertLess(set(bench.SUITES["gap"]), set(bench.SUITES["reorder"]))
        self.assertEqual(len(bench.SUITES["shuffled"]), 5)
        self.assertLess(set(bench.SUITES["shuffled"]), set(bench.SUITES["reorder"]))
        self.assertEqual(len(bench.SUITES["odd-first"]), 4)
        self.assertLess(set(bench.SUITES["odd-first"]), set(bench.SUITES["reorder"]))
        self.assertEqual(len(bench.SUITES["repeat-ack"]), 4)
        self.assertLess(set(bench.SUITES["repeat-ack"]), set(bench.SUITES["reorder"]))
        self.assertEqual(len(bench.SUITES["interleaved"]), 4)
        self.assertLess(set(bench.SUITES["interleaved"]), set(bench.SUITES["reorder"]))
        self.assertLess(set(bench.SUITES["late-head"]), set(bench.SUITES["reorder"]))
        self.assertLess(set(bench.SUITES["reorder"]), set(bench.SUITES["full"]))
        for name, options in bench.CASES.items():
            self.assertIn("--profile", options, name)

        def runner(cmd, **kwargs):
            drop, fork = "--drop" in cmd, "--fork" in cmd
            partial = "--partial-before-close" in cmd
            boundary = (int(cmd[cmd.index("--partial-at")+1]) if "--partial-at" in cmd
                        else 114688 if partial else None)
            result = dict(schema="kv-shadow.control-bench.v1", source="synthetic", reference=False,
                          input_tokens=131072, wire_scan="--wire-scan" in cmd, profile="mixed10",
                          batch=8, wire_bytes=100,
                          fresh=dict(with_json_ms=dict(n=100, p95=.5), verified_vectors=100,
                                     native_scans=100 if "--wire-scan" in cmd and (not partial or fork) else 0),
                          compact="--compact" in cmd, drop="interior" if drop else None,
                          suffix_tokens=4096 if fork else 0, gpu_branch=False, legacy_peer=False,
                          storage_branch=False, late_head="--late-head" in cmd, reverse_batches=False,
                          late_range=int(cmd[cmd.index("--late-range")+1]) if "--late-range" in cmd else None,
                          closing_store_cpu_ms=1.5 if "--interleave-groups" in cmd else None,
                          interleave_groups="--interleave-groups" in cmd,
                          odd_first="--odd-first" in cmd,
                          shuffle_seed=int(cmd[cmd.index("--shuffle-seed")+1]) if "--shuffle-seed" in cmd else None,
                          repeated_acks=20479 if "--repeat-ack" in cmd else 0,
                          new_scope=False, expired=False, renew=None, other_scopes=0,
                          partial_before_close=partial, partial_at=boundary, metadata_rows=51190,
                          matched_tokens=boundary if partial else 114688 if drop else 126976 if fork else 131008,
                          peak_rss_mib=10)
            if "--repair-after" in cmd:
                result.update(repair_store_cpu_ms=2.5, repaired_tokens=126976 if fork else 131008,
                              repaired=result["fresh"])
            return unittest.mock.Mock(stdout=json.dumps(dict(result, **bad)))

        for suite in ("late-head", "interleaved", "repeat-ack", "odd-first", "shuffled", "gap",
                      "partial", "early", "late-gap"):
            for bad in ({}, dict(compact=True), dict(suffix_tokens=0), dict(drop="tail"),
                        dict(partial_before_close=suite not in ("partial", "early", "late-gap")),
                        dict(partial_before_close=1),
                        dict(partial_at=32768.0),
                        dict(matched_tokens=131008),
                        dict(profile="hybrid5"), dict(late_head=suite == "gap"), dict(reference=True),
                        dict(late_range=True), dict(late_range=33), dict(closing_store_cpu_ms=False),
                        dict(interleave_groups=suite == "late-head"),
                        dict(odd_first=suite != "odd-first"), dict(odd_first=0),
                        dict(shuffle_seed=43), dict(shuffle_seed=42.0),
                        dict(repeated_acks=0 if suite == "repeat-ack" else 1), dict(repeated_acks=False)):
                with self.subTest(suite=suite, bad=bad), patch.object(bench.subprocess, "run", side_effect=runner):
                    report = bench.measure(suite=suite)
                    self.assertFalse(report["full_matrix"])
                    self.assertEqual(len(report["rows"]), 3*len(bench.SUITES[suite]))
                    self.assertEqual(report["passed"], not bad)
        with patch.object(bench.subprocess, "run", side_effect=runner):
            bad = {}
            self.assertTrue(bench.measure(Path(__file__), suite="partial")["passed"])
            self.assertTrue(bench.measure(Path(__file__), suite="early")["passed"])
            self.assertTrue(bench.measure(Path(__file__), suite="late-gap")["passed"])
            self.assertTrue(bench.measure(Path(__file__), suite="adjacent")["passed"])
            with patch.object(bench, "elapsed", return_value=dict(
                    wall_ms=125000, monotonic_ms=23000, clock_discontinuity=True)):
                report = bench.measure(suite="adjacent")
                self.assertFalse(report["passed"])
                self.assertTrue(all(r["clock_discontinuity"] and r["repaired"] and not r["passed"]
                                    for r in report["rows"]))
            for phase in ("fresh", "repaired"):
                sample = dict(with_json_ms=dict(n=100, p95=1), verified_vectors=100, native_scans=0)
                for field in (dict(verified_vectors=100.0), dict(native_scans=False),
                              dict(with_json_ms=dict(n=100.0, p95=1)), dict(with_json_ms=dict(n=100, p95=True)),
                              dict(with_json_ms=dict(n=100, p95=5))):
                    bad = {phase: dict(sample, **field)}
                    self.assertFalse(bench.measure(suite="late-gap")["passed"])
            for bad in (dict(repaired={}), dict(repaired_tokens=131008.0), dict(repair_store_cpu_ms=True),
                        dict(repaired=dict(verified_vectors=100, native_scans=0, with_json_ms=dict(n=100, p95=5)))):
                self.assertFalse(bench.measure(suite="early")["passed"])
            bad = dict(fresh=dict(with_json_ms=dict(n=100, p95=.5), verified_vectors=100, native_scans=99))
            self.assertFalse(bench.measure(Path(__file__), suite="partial")["passed"])

    def setUp(self):
        self.keys = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(2048)]
        self.now = int(time.time()*1000)
        self.seq = Sequence(self.now)
        self.scope = "c"*64
        self.index = {self.scope: self.seq}
        for i in range(0, len(self.keys), 37):
            self.seq.extend(self.keys[i:i+37])

    def unpack(self, raw):
        msg = decode(raw, self.index)
        return prediction_keys(msg, 8, 131073, self.seq, self.now)

    def test_standard_equivalence(self):
        for mode in ("hashes", "hashes_hex"):
            for sep in (None, (",", ":"), (",", ": "), (", ", ":"), (", ", " : "),
                        (",", "\t:\t"), (",  ", " : ")):
                for length in (0, 511, 512, 513, 1023, 1024, 2047, 2048):
                    keys = self.keys[:length]+["e"*64]
                    data = keys if mode == "hashes" else "".join(keys)
                    event = dict(op="predict", scope=self.scope, **{mode:data}, base="east")
                    raw = json.dumps(event, separators=sep).encode()
                    self.assertEqual(self.unpack(raw), keys)
                    if length >= 512 and sep != (",  ", " : "):
                        self.assertIsInstance(decode(raw, self.index)["hashes"], Prefix)
                    raw = json.dumps(event, sort_keys=True, indent=1).encode()
                    self.assertEqual(self.unpack(raw), keys)
                    raw = json.dumps(event, sort_keys=True).encode()
                    self.assertEqual(self.unpack(raw), keys)
                    if length >= 512:
                        self.assertIsInstance(decode(raw, self.index)["hashes"], Prefix)

    def test_longest_literal_run_inside_changed_page(self):
        for mode in ("hashes", "hashes_hex"):
            for sep in (None, (",", ":")):
                for split in (1, 31, 254, 511, 512, 513, 639, 1023, 1028, 2047):
                    with self.subTest(mode=mode, sep=sep, split=split):
                        # One changed literal with an identical suffix must
                        # never advance the proof across the changed key.
                        keys = self.keys.copy()
                        keys[split] = hashlib.sha256(b"fork").hexdigest()
                        values = keys if mode == "hashes" else "".join(keys)
                        raw = json.dumps(dict(op="predict", scope=self.scope, **{mode: values}),
                                         separators=sep).encode()
                        vector = decode(raw, self.index)["hashes"]
                        self.assertIsInstance(vector, Prefix)
                        self.assertEqual(vector.count, split)
                        self.assertEqual(self.unpack(raw), keys)
                        with self.assertRaises(ValueError):
                            self.unpack(raw.replace(keys[split].encode(), keys[0].encode()))

    def test_canonical_fork_tail_preserves_full_json_validation(self):
        tail = [hashlib.sha256(f"fork{i}".encode()).hexdigest() for i in range(700)]
        keys = self.keys[:831] + tail
        for sep in (None, (",", ":")):
            raw = json.dumps(dict(hashes=keys, scope=self.scope, op="predict"), separators=sep).encode()
            self.assertIsInstance(decode(raw, self.index)["hashes"].tail, LiteralTail)
            self.assertEqual(self.unpack(raw), keys)
            key = tail[471].encode()
            escaped = raw.replace(key, b"\\u00"+key[:1].hex().encode()+key[1:])
            self.assertEqual(self.unpack(escaped), keys)
            for bad in (key.upper(), keys[0].encode(), tail[20].encode(), key[:-1],
                        b"\\x"+key[2:], b'"'+key[1:], b"\x00"+key[1:]):
                with self.assertRaises(ValueError):
                    self.unpack(raw.replace(key, bad))
            for bad in (raw.replace(b'"]', b'",]'), raw.replace(b'"]', b'"]x'),
                        raw[:-1]+b',"hashes":[]}', raw[:-1]+b',"scope":"bad"}'):
                with self.assertRaises(ValueError):
                    self.unpack(bad)

    def test_packed_fork_tail_and_invalid_json(self):
        for length in (511, 512, 513, 1025):
            tail = [hashlib.sha256(f"packed-{i}".encode()).hexdigest() for i in range(length)]
            keys = self.keys[:713] + tail
            raw = json.dumps(dict(hashes_hex="".join(keys), scope=self.scope, op="predict")).encode()
            vector = decode(raw, self.index)["hashes"]
            self.assertEqual(vector.count, 713)
            self.assertEqual(isinstance(vector.tail, LiteralTail), length >= 512)
            self.assertEqual(self.unpack(raw), keys)
            key = tail[347].encode()
            escaped = raw.replace(key, b"\\u00"+key[:1].hex().encode()+key[1:])
            self.assertEqual(self.unpack(escaped), keys)
            for bad in (key.upper(), keys[0].encode(), tail[0].encode(), key[1:],
                        b'"'+key[1:], b"\\x"+key[2:], b"\x00"+key[1:]):
                with self.assertRaises(ValueError):
                    self.unpack(raw.replace(key, bad))
            for bad in (raw[:-1]+b',"hashes":[]}', raw[:-1]+b',"hashes_hex":""}',
                        raw[:-1]+b',"scope":"bad"}', raw+b'}'):
                with self.assertRaises(ValueError):
                    self.unpack(bad)

    def test_independent_field_and_array_delimiters(self):
        raw = json.dumps(dict(op="predict", hashes=self.keys, scope=self.scope)).encode()
        raw = raw.replace(b'"hashes": [', b'"hashes" :[\t').replace(b'"scope": ', b'"scope":')
        self.assertIsInstance(decode(raw, self.index)["hashes"], Prefix)
        self.assertEqual(self.unpack(raw), self.keys)
        cut = raw.index(self.keys[1024].encode())
        mixed = raw[:cut] + raw[cut:].replace(b'", "', b'",\t"')
        self.assertEqual(self.unpack(mixed), self.keys)
        with self.assertRaises(ValueError):
            self.unpack(raw[:cut] + raw[cut:].replace(b'", "', b'" "', 1))
        for invalid in (raw.replace(b'"hashes"', b'"hashes_hex"'),
                        raw.replace(b'"hashes" :', b'"hashes"\v:')):
            with self.assertRaises((ValueError, TypeError)):
                self.unpack(invalid)

    def test_entire_vector_changed_and_partial_key_collisions(self):
        for field, sep in (("hashes_hex", None), ("hashes", None), ("hashes", (",", ":"))):
            def encode(keys):
                data = "".join(keys) if field == "hashes_hex" else keys
                return json.dumps(dict(op="predict", scope=self.scope, **{field: data}),
                                  separators=sep).encode()

            for split in (0, 1, 511, 512, 513, 1024):
                # Force the exact fallback within the tail and across the
                # split. No two full keys match until the negative cases.
                tail = [self.keys[0][:12] + f"{i:052x}" for i in range(1025)]
                tail[512] = self.keys[split+1]
                keys = self.keys[:split] + tail
                raw = encode(keys)
                view = decode(raw, self.index)["hashes"]
                self.assertEqual(view.count, split)
                self.assertIsInstance(view.tail, LiteralTail)
                self.assertEqual(view[4::7], keys[4::7])
                self.assertEqual(view[-1], keys[-1])
                self.assertEqual(self.unpack(raw), keys)
                for duplicate in (keys[0], tail[511], tail[512]):
                    with self.assertRaises(ValueError):
                        self.unpack(encode(keys[:-1]+[duplicate]))
                for bad in (raw.replace(keys[0].encode(), b"g"*64),
                            raw.replace(keys[-1].encode(), b"0"*63),
                            raw[:-1]+b',"scope":"bad"}'):
                    with self.assertRaises(ValueError):
                        self.unpack(bad)

    def test_disjoint_vector_retains_no_prefix_proof(self):
        hashes = [hashlib.sha256(f"new{i}".encode()).hexdigest() for i in range(2048)]
        for split in (0, 512, 1025):
            keys = self.keys[:split]+hashes[split:]
            raw = json.dumps(dict(op="predict", scope=self.scope, hashes=keys)).encode()
            event = decode(raw, self.index)
            view = prediction_keys(event, 8, 131073, self.seq, self.now, segmented=True)
            self.assertEqual(view.count, split)
            self.assertEqual(view[:], keys)
            for k in (keys[0], keys[split], keys[split+512]):
                with self.assertRaises(ValueError):
                    self.unpack(raw.replace(keys[-1].encode(), k.encode()))

    def test_segmented_view_matches_list_at_stride_boundaries(self):
        rng = random.Random(128)
        for cut in (512, 1024, 1537, 2048):
            tail = [f"{n:064x}" for n in range(63)]
            view = Prefix(self.seq, cut, tail)
            expected = self.keys[:cut] + tail
            self.assertIs(prediction_keys(dict(hashes=view), 8, 131073, self.seq, self.now,
                                          segmented=True), view)
            for pos in (0, -1, -len(view), cut, cut-1, len(view)-1):
                self.assertEqual(view[pos], expected[pos])
            for pos in (len(view), -len(view)-1):
                with self.assertRaises(IndexError):
                    _ = view[pos]
            for step in (-2, 1, 2, 3, 8, 32, 128):
                for _ in range(30):
                    idx = slice(rng.randrange(-2200, 2200), rng.randrange(-2200, 2200), step)
                    self.assertEqual(view[idx], expected[idx])
            for bad in (self.keys[0], "z"*64, tail[1]):
                with self.assertRaises(ValueError):
                    prediction_keys(dict(hashes=Prefix(self.seq, cut, tail+[bad])),
                                    8, 131073, self.seq, self.now, segmented=True)

    def test_invalid_empty_and_nonfinite(self):
        prefix = json.dumps(dict(op="predict", scope=self.scope, hashes=self.keys)).encode()
        for bad in (prefix[:-1], prefix+b"extra", prefix[:-2]+b',]}',
                    prefix[:-1]+b',"hashes":[]}', prefix[:-1]+b',"hashes_hex":""}',
                    prefix[:-1]+b',"x":NaN}', prefix[:-1]+b',"x":1e9999}',
                    prefix[:-1]+b',"scope":"other"}', b" "*MAX_LINE+b"1"):
            with self.assertRaises(ValueError):
                decode(bad, self.index)
        for tail in ["x"*64, "", self.keys[0], "A"*64, "0"*63]:
            for fields in [dict(hashes=self.keys+[tail]), dict(hashes_hex="".join(self.keys)+tail)]:
                if fields.get("hashes_hex") and not tail:
                    continue
                raw = json.dumps(dict(op="predict", scope=self.scope, **fields)).encode()
                with self.assertRaises(ValueError):
                    self.unpack(raw)

    def test_no_cross_scope_or_nested_substitution(self):
        raw = json.dumps(dict(op="predict", scope="e"*64, hashes=self.keys)).encode()
        msg = decode(raw, self.index)
        self.assertIsInstance(msg["hashes"], LiteralTail)
        self.assertEqual(prediction_keys(msg, 8, 131073, None, self.now), self.keys)
        with self.assertRaises(ValueError):
            prediction_keys(msg, 8, 131073, self.seq, self.now)
        for event in [dict(op="predict", scope=self.scope, nested=dict(hashes=self.keys)),
                      dict(op="store", scope=self.scope, hashes=self.keys),
                      dict(op="predict", scope=self.scope, tag='"hashes": ["', hashes=self.keys)]:
            raw = json.dumps(event).encode()
            self.assertEqual(decode(raw, self.index), json.loads(raw))
        event = dict(op="predict", scope=self.scope, hashes=self.keys)
        raw = json.dumps(event).encode()
        parsed = decode(raw, self.index)
        self.assertIsInstance(parsed["hashes"], Prefix)
        with self.assertRaises(ValueError):
            prediction_keys(parsed, 8, 131073, self.seq, self.now+90000)
        with self.assertRaises(ValueError):
            prediction_keys(parsed, 8, 131073, Sequence(self.now), self.now)
        with patch("kvshadow.wire.time.time", return_value=(self.now+90010)/1000):
            expired = decode(raw, self.index)
            self.assertIsInstance(expired["hashes"], LiteralTail)
            self.assertEqual(prediction_keys(expired, 8, 131073, self.seq, self.now+90010), self.keys)
            with self.assertRaises(ValueError):
                prediction_keys(expired, 8, 131073, self.seq, self.now)

    def test_sparse_tail_checks_use_only_needed_positions(self):
        class Dense(list):
            reads = 0

            def __getitem__(self, key):
                if isinstance(key, slice):
                    raise AssertionError("unexpected full projection")
                self.reads += 1
                return super().__getitem__(key)

        cfg = json.loads((Path(__file__).resolve().parents[1]/"examples/control.json.in").read_text())
        cfg["block_tokens"] = 8
        layout = Layout(8, [dict(id=1, tokens=32, window=4)])
        cfg["sources"]["west"].update(protocol=2, layout_id=layout.signature, groups=layout.export())
        ctl = Control(cfg)
        self.addCleanup(ctl.close)
        keys = Dense(self.keys)
        def match():
            return ctl.match("west", "STORAGE", self.scope, keys)

        self.assertEqual(match(), 0)
        self.assertEqual(keys.reads, 0)
        projected = self.keys[3::4]
        for rank in range(8):
            ctl.entry("west", "STORAGE", self.scope, "store", projected, rank, group=layout.groups[0])
        self.assertEqual(match(), 16384)
        self.assertEqual(keys.reads, 7)
        for slot in (-3, -8, -12):
            ctl.entry("west", "STORAGE", self.scope, "drop", [projected[slot]], 4, group=layout.groups[0])
            reference = ctl.entry("west", "STORAGE", self.scope, "lookup",
                                  projected, group=layout.groups[0])
            self.assertEqual(match(), reference)
        with patch("kvshadow.catalog.time.time", return_value=self.now//1000+91):
            self.assertEqual(match(), 0)

    def test_expired_first_block_skips_projection_and_accepts_refresh(self):
        class Dense(list):
            def __getitem__(self, key):
                if isinstance(key, slice):
                    raise AssertionError("projected an expired dense vector")
                return super().__getitem__(key)

        cfg = json.loads((Path(__file__).resolve().parents[1]/"examples/control.json.in").read_text())
        cfg["block_tokens"] = 8
        layout = Layout(8, [dict(id=3, tokens=16)])
        cfg["sources"]["west"].update(protocol=2, layout_id=layout.signature, groups=layout.export())
        ctl = Control(cfg)
        self.addCleanup(ctl.close)

        def write(keys):
            for rank in range(8):
                ctl.entry("west", "STORAGE", self.scope, "store", keys, rank, group=layout.groups[0])

        with patch("kvshadow.catalog.time.time", return_value=self.now//1000-100):
            write(self.keys[1::2])
        self.assertEqual(ctl.match("west", "STORAGE", self.scope, Dense(self.keys)), 0)
        write(self.keys[1:13:2])
        self.assertEqual(ctl.match("west", "STORAGE", self.scope, self.keys), 96)

    def test_repeated_segments_require_full_exact_syntax_replay(self):
        for start in range(0, len(self.keys), 128):
            for rank in range(8):
                now = self.now + 70000 + start + rank
                self.seq.replay(self.keys[start-1] if start else "",
                                self.keys[start:start+128], now)
                if start+128 < len(self.keys):
                    self.assertEqual(self.seq.stamp, self.now)
        self.assertEqual(self.seq.stamp, self.now + 70007)
        self.seq.replay("", self.keys[:256], now)
        self.seq.replay(self.keys[255], self.keys[256:512], now)
        self.seq.replay(self.keys[255], self.keys[256:511]+["f"*64], now)
        self.seq.replay(self.keys[511], self.keys[512:], now)
        self.assertEqual(self.seq.stamp, self.now + 70007)

    def test_partial_refresh_cannot_extend_syntax_lifetime(self):
        earlier = self.seq.stamp
        now = earlier + 60000
        for parent, tail in (("f"*64, self.keys[128:]),
                             (self.keys[127], self.keys[128:-1]+["e"*64]),
                             (self.keys[255], self.keys[256:])):
            self.seq.replay("", self.keys[:128], now)
            self.seq.replay(parent, tail, now)
            self.assertEqual(self.seq.stamp, earlier)
        self.seq.replay("", self.keys[:128], now)
        self.seq.replay(self.keys[127], self.keys[128:], now+200)
        self.assertEqual(self.seq.stamp, now)
        self.assertFalse(self.seq.fresh(now+90000))

    def test_repair_checks_each_shard_parent_and_timestamp(self):
        cfg = json.loads((Path(__file__).resolve().parents[1]/"examples/control.json.in").read_text())
        cfg["block_tokens"] = 8
        layout = Layout(8, [dict(id=3, tokens=16), dict(id=9, tokens=8)])
        for src in cfg["sources"].values():
            src.update(protocol=2, layout_id=layout.signature, groups=layout.export())
        ctl = Control(cfg)
        self.addCleanup(ctl.close)
        _, _, *batch, q, _, _ = events()
        raw = json.dumps(dict(q, hashes=self.keys, input_tokens=16385)).encode()

        def emit(gid, rank, op, positions, parent=None):
            keys = self.keys if gid == 9 else self.keys[1::2]
            if parent is None:
                parent = keys[positions[0]-1] if positions[0] else ""
            ctl.handle(dict(batch[rank], group=gid, layout_id=layout.signature,
                            op=op, hashes=[keys[i] for i in positions], parent=parent))

        def expect(tokens):
            vector = decode(raw, ctl.syntax)["hashes"]
            self.assertIsInstance(vector, Prefix)
            ctl.index.recent.clear()
            self.assertEqual(ctl.match("west", "STORAGE", self.scope, vector, vector.count), tokens)
            ctl.index.recent.clear()
            self.assertEqual(ctl.match("west", "STORAGE", self.scope, self.keys), tokens)

        for rank in range(8):
            emit(3, rank, "store", range(1024))
            emit(9, rank, "store", range(2048))
        expect(16384)
        original = ctl.syntax[self.scope]
        emit(9, 4, "drop", [0])
        expect(0)
        emit(9, 4, "store", [0])
        self.assertIs(ctl.syntax[self.scope], original)
        expect(16384)
        # Compare against a shard set independent of both index lookup
        # paths, including multiple losses in the same physical chunk.
        rng = random.Random(809)
        lost = set()
        for _ in range(80):
            if lost and rng.randrange(2):
                gid, rank, pos = rng.choice(sorted(lost))
                emit(gid, rank, "store", [pos])
                lost.remove((gid, rank, pos))
            else:
                gid, rank = rng.choice([3, 9]), rng.randrange(8)
                pos = rng.choice([0, 1, 32, 450, 700, 999])
                lost.add((gid, rank, pos))
                emit(gid, rank, "drop", [pos])
            tokens = min((pos*layout.ids[gid].tokens for gid, _, pos in lost), default=16384)
            expect(tokens//16*16)
        for gid, rank, pos in sorted(lost, reverse=True):
            emit(gid, rank, "store", [pos])
        expect(16384)
        emit(3, 1, "drop", [900, 256])
        emit(3, 4, "drop", [256])
        expect(4096)
        emit(3, 1, "store", [256])
        expect(4096)
        emit(3, 4, "store", [256])
        expect(14400)
        emit(3, 1, "store", [900])
        expect(16384)
        ns = ctl.projections[self.scope]["west", "STORAGE", 3][0]
        self.assertEqual(len(ctl.index.runs[ns][0]), 1024)
        emit(9, 2, "drop", [770, 1500])
        for rank in range(8):
            emit(9, rank, "store", [1500], parent="f"*64)
        emit(9, 2, "store", [770])
        expect(12000)
        with patch("kvshadow.catalog.time.time", return_value=self.now//1000+91):
            self.assertEqual(ctl.match("west", "STORAGE", self.scope, self.keys, 2048), 0)

    def test_reverse_store_batches_require_live_contiguous_shards(self):
        cfg = json.loads((Path(__file__).resolve().parents[1]/"examples/control.json.in").read_text())
        cfg["block_tokens"] = 8
        layout = Layout(8, [dict(id=2, tokens=16), dict(id=9, tokens=8)])
        cfg["sources"]["west"].update(protocol=2, layout_id=layout.signature, groups=layout.export())
        _, _, *batch, q, _, _ = events()
        raw = json.dumps(dict(q, hashes=self.keys, input_tokens=16385)).encode()
        for fault, blocks in ((None, 2048), ("drop", 1492), ("reparent", 1492),
                              ("expired", 1024), ("clear", 1024), ("rank", 1024)):
            with self.subTest(fault=fault), patch("time.time", return_value=10000) as clock:
                ctl = Control(cfg)
                self.addCleanup(ctl.close)

                def emit(gid, hashes, parent="", ranks=batch, op="store"):
                    for item in ranks:
                        ctl.handle(dict(item, stamp_ms=int(clock.return_value*1000), op=op,
                                        group=gid, layout_id=layout.signature,
                                        hashes=hashes, parent=parent))

                emit(9, self.keys[1536:], self.keys[1535])
                emit(9, self.keys[1024:1536], self.keys[1023],
                     batch[1:] if fault == "rank" else batch)
                if fault == "expired":
                    clock.return_value += 90
                if fault in ("drop", "clear", "reparent"):
                    emit(9, self.keys[1493:1494], "f"*64, batch[3:4],
                         "store" if fault == "reparent" else fault)
                emit(2, self.keys[1025::2], self.keys[1023])
                emit(2, self.keys[1:1024:2])
                emit(9, self.keys[:512])
                emit(9, self.keys[512:1024], self.keys[511])
                vector = decode(raw, ctl.syntax)["hashes"]
                self.assertEqual(ctl.match("west", "STORAGE", self.scope, vector, vector.count),
                                 blocks*8)
                if not fault:
                    self.assertEqual(vector.count, 2048)
                    self.assertEqual(sorted(n for _, n in vector.sequence.verified.values()), [1024, 2048])
                    self.assertFalse(ctl.index.tails)
                    emit(9, ["e"*64, "b"*64])
                    with patch.object(ctl.index, "apply", side_effect=AssertionError("rescanned")):
                        self.assertEqual(ctl.match("west", "STORAGE", self.scope, vector, 2048), 16384)
                    emit(9, self.keys[1599:1600], ranks=batch[2:3], op="drop")
                    self.assertEqual(ctl.match("west", "STORAGE", self.scope, vector, 2048), 1598*8)
                ctl.reset(0)
                self.assertFalse(ctl.index.tails)

    def test_small_reverse_batches_share_endpoints_but_never_bypass_rank_checks(self):
        cfg = json.loads((Path(__file__).resolve().parents[1]/"examples/control.json.in").read_text())
        _, _, *batch, _, _, _ = events()
        for fault in (None, "drop", "expired", "reparent"):
            with self.subTest(fault=fault), patch("time.time", return_value=10000) as clock:
                ctl = Control(cfg)
                self.addCleanup(ctl.close)

                def store(i, rows=batch, op="store", parent=None):
                    for row in rows:
                        ctl.handle(dict(row, op=op, stamp_ms=int(clock.return_value*1000),
                                        parent=parent if parent is not None else self.keys[i-1] if i else "",
                                        hashes=self.keys[i:i+1]))

                for i in range(len(self.keys)-1, 0, -1):
                    if i == 1492 and fault == "expired":
                        clock.return_value += 90
                    store(i)
                self.assertLessEqual(len(ctl.index.tails), 17)
                if fault == "reparent":
                    store(1493, batch[:1], parent="a"*64)
                elif fault == "drop":
                    store(1493, batch[:1], op="drop")
                store(0)
                ns, = ctl.index.counts
                run = ctl.index.runs[ns][0]
                end = 1493 if fault else len(self.keys)
                self.assertLessEqual(len(run), end)
                self.assertEqual(ctl.match("west", "STORAGE", self.scope, self.keys), end*16)
                if not fault:
                    self.assertEqual(run, self.keys)
                    self.assertEqual(ctl.syntax[self.scope].hashes, self.keys)
                    self.assertFalse(ctl.index.tails)

    def test_reorder_memory_bound_and_namespace_isolation(self):
        cfg = json.loads((Path(__file__).resolve().parents[1]/"examples/control.json.in").read_text())
        ctl = Control(cfg)
        self.addCleanup(ctl.close)
        _, _, *batch, _, _, _ = events()
        # Non-adjacent endpoints still exercise the hard eviction limit.
        for i in range(1030):
            ctl.handle(dict(batch[0], backend="east", storage_generation=cfg["generation"],
                            parent=self.keys[i], hashes=[self.keys[i+2]], stamp_ms=int(time.time()*1000)))
        self.assertEqual(len(ctl.index.tails), 1024)
        for item in batch:
            ctl.handle(dict(item, hashes=self.keys[:12], stamp_ms=int(time.time()*1000)))
        self.assertEqual(ctl.match("west", "STORAGE", self.scope, self.keys), 12*16)
        self.assertEqual(ctl.syntax[self.scope].hashes, self.keys[:12])
        ctl.close()
        self.assertFalse(ctl.index.tails)

    def test_late_head_coalesces_forward_batches_without_trusting_their_contents(self):
        cfg = json.loads((Path(__file__).resolve().parents[1]/"examples/control.json.in").read_text())
        _, _, *ranks, _, _, _ = events()
        for fault in (None, "drop", "reparent", "expired"):
            with self.subTest(fault=fault), patch("time.time", return_value=10000) as clock:
                ctl = Control(cfg)
                self.addCleanup(ctl.close)

                def store(i, records=ranks, **overrides):
                    for rank in records:
                        event = dict(rank, stamp_ms=int(clock.return_value*1000),
                                     parent=self.keys[i-1] if i else "", hashes=self.keys[i:i+1])
                        ctl.handle(dict(event, **overrides))

                for i in range(1, len(self.keys)):
                    if fault == "expired" and i == 1200:
                        clock.return_value += 90
                    store(i)
                self.assertLessEqual(len(ctl.index.tails), 17)
                self.assertTrue(all(length <= 128 for _, length, _ in ctl.index.tails.values()))
                if fault == "drop":
                    store(1493, ranks[2:3], op="drop")
                elif fault == "reparent":
                    store(1493, ranks[2:3], parent="a"*64)
                store(0)
                ns, = ctl.index.counts
                end = 1 if fault == "expired" else 1493 if fault else len(self.keys)
                self.assertLessEqual(len(ctl.index.runs[ns][0]), end)
                self.assertEqual(ctl.match("west", "STORAGE", self.scope, self.keys), end*16)
                if not fault:
                    self.assertEqual(ctl.index.runs[ns][0], self.keys)
                    self.assertEqual(ctl.syntax[self.scope].hashes, self.keys)
                    self.assertFalse(ctl.index.tails)

    def test_interleaved_groups_join_only_their_own_live_rows(self):
        cfg = json.loads((Path(__file__).resolve().parents[1]/"examples/control.json.in").read_text())
        cfg["block_tokens"] = 8
        layout = Layout(8, [dict(id=0, tokens=16), dict(id=1, tokens=8)])
        cfg["sources"]["west"].update(protocol=2, layout_id=layout.signature, groups=layout.export())
        _, _, *ranks, _, _, _ = events()
        for lost in (None, 0, 1):
            ctl = Control(cfg)
            self.addCleanup(ctl.close)
            def store(i):
                for gid, start in ((0, i+1), (1, i)):
                    for rank in ranks:
                        ctl.handle(dict(rank, group=gid, layout_id=layout.signature, stamp_ms=int(time.time()*1000),
                                        hashes=self.keys[start:i+2], parent=self.keys[i-1] if i else ""))
            for i in range(2, len(self.keys), 2):
                store(i)
            self.assertEqual(len(ctl.index.latest), 2)
            self.assertEqual(len(ctl.index.tails), 24)
            if lost is not None:
                ctl.handle(dict(ranks[-1], group=lost, layout_id=layout.signature, op="drop",
                                hashes=self.keys[1493:1494], stamp_ms=int(time.time()*1000)))
            store(0)
            self.assertEqual(ctl.match("west", "STORAGE", self.scope, self.keys),
                             (1492 if lost is not None else 2048)*8)
            if lost is None:
                self.assertFalse(ctl.index.latest or ctl.index.tails)
                self.assertEqual(ctl.syntax[self.scope].hashes, self.keys)
            ctl.reset(0)
            self.assertFalse(ctl.index.latest or ctl.index.tails)

    def test_dense_head_can_bridge_evicted_hints_but_never_a_gap(self):
        from kvshadow.control import ControlIndex
        ns = ("west", 9)
        for fault in (None, "expired", "future", "missing", "reparent", "cycle", "other", "sparse"):
            with self.subTest(fault=fault):
                idx = ControlIndex()
                for i in [*range(1, 2048, 2), *range(2, 2048, 2)]:
                    key, parent = self.keys[i], self.keys[i-1]
                    idx.rows[ns, key] = (parent, 255, b"", 1000, 1001)
                    idx.join_batches(ns, dict(hashes=[key], parent=parent, ranks=8), 1001)
                # Remove the short adjoining hints, leaving only the
                # endpoint of a range far beyond the 1024-hint limit.
                end = self.keys[-1]
                idx.tails.clear()
                idx.latest.clear()
                idx.join_batches(ns, dict(hashes=[end], parent=self.keys[-2], ranks=8), 1001)
                idx.rows[ns, self.keys[0]] = ("", 255, b"", 1002, 1002)
                idx.runs[ns] = ([self.keys[0]], 1002, 1002)
                idx.counts[ns] = 2048
                pos = ns, self.keys[512]
                if fault == "other":
                    idx.rows[("west", 8), self.keys[512]] = idx.rows.pop(pos)
                else:
                    idx.rows[pos] = ("bad" if fault == "reparent" else end if fault == "cycle"
                                     else self.keys[511], 254 if fault == "missing" else 255, b"",
                                     912 if fault == "expired" else 1000, 1003 if fault == "future" else 1001)
                idx.join_batches(ns, dict(hashes=self.keys[:1], parent="", ranks=8),
                                 1002, dense=fault != "sparse")
                if fault in ("expired", "future", "missing"):
                    self.assertEqual(idx.runs[ns], (self.keys[:512], 1000, 1002))
                else:
                    self.assertEqual(idx.runs[ns], (self.keys[:1], 1002, 1002) if fault else
                                     (self.keys, 1000, 1002))

    def test_shuffled_interior_tip_never_proves_a_missing_shard(self):
        from kvshadow.control import ControlIndex
        ns = ("west", 9)
        for seed in (0, 7, 42, 1514, 2026):
            for damaged in (False, True):
                with self.subTest(seed=seed, damaged=damaged):
                    idx = ControlIndex()
                    starts = list(range(1, len(self.keys)))
                    random.Random(seed).shuffle(starts)
                    if seed == 1514:
                        self.assertEqual(starts[-1], 1)
                    for i in starts:
                        key, parent = self.keys[i], self.keys[i-1]
                        idx.rows[ns, key] = (parent, 255, b"", 1000, 1001)
                        idx.join_batches(ns, dict(hashes=[key], parent=parent, ranks=8), 1001)
                    self.assertLessEqual(len(idx.tails), 1024)
                    idx.rows[ns, self.keys[0]] = ("", 255, b"", 1002, 1002)
                    idx.counts[ns] = len(self.keys)
                    idx.runs[ns] = (self.keys[:1], 1002, 1002)
                    if damaged:
                        idx.rows[ns, self.keys[-1]] = (self.keys[-2], 127, b"", 1000, 1001)
                    idx.join_batches(ns, dict(hashes=self.keys[:1], parent="", ranks=8),
                                     1002, dense=True)
                    run = idx.runs[ns][0]
                    self.assertEqual(run, self.keys[:len(run)])
                    self.assertEqual(len(run) == len(self.keys), not damaged)

    def test_long_chain_syntax_does_not_depend_on_missing_rank_position(self):
        from kvshadow.control import ControlIndex

        ns = ("west", 9)
        keys = [f"{i:064x}" for i in range(16383)]
        for n, missing, fault in ((4095, 1, None), (4096, 1, None), (16383, 4096, None),
                                  (16383, 4095, None), (16383, 2047, None), (16383, 1, None),
                                  (16383, 2047, "expired"), (16383, 2047, "future"),
                                  (16383, 16375, None), (16383, 16375, "expired"),
                                  (16383, 16375, "future")):
            with self.subTest(n=n, missing=missing, fault=fault):
                idx = ControlIndex()
                cut = n - missing
                for i, key in enumerate(keys[:n]):
                    stamp = 1000
                    if fault and i == n-1:
                        stamp = 1001 if fault == "future" else 1000 - idx.ttl
                    idx.rows[ns, key] = (keys[i-1] if i else "", 127 if i == cut else 255,
                                         b"", stamp, stamp)
                idx.runs[ns] = (keys[:8], 1000, 1000)
                tail = []
                self.assertTrue(idx.join_dense(ns, n, 255, 1000, tail))
                self.assertEqual(idx.runs[ns], (keys[:cut], 1000, 1000))
                self.assertEqual(tail, keys[cut:n] if n >= 4096 and not fault else [])

    def test_partial_join_rechecks_only_discarded_time_bounds(self):
        from collections import OrderedDict
        from kvshadow.control import ControlIndex

        class Counted(OrderedDict):
            reads = 0

            def __getitem__(self, key):
                self.reads += 1
                return super().__getitem__(key)

        ns = ("west", 9)
        for reverse in (False, True):
            for lost in ("", "low", "high", "low+high"):
                with self.subTest(reverse=reverse, lost=lost):
                    idx = ControlIndex()
                    idx.rows = Counted()
                    indices = range(len(self.keys))
                    for i in reversed(indices) if reverse else indices:
                        times = (1000, 1001)
                        if i == 77:
                            times = (995, 1003)
                        if i == 1700:
                            times = (992 if "low" in lost else 999, 1004 if "high" in lost else 1002)
                        mask = 127 if i in (1599, 1600) else 255
                        idx.rows[ns, self.keys[i]] = (self.keys[i-1] if i else "", mask, b"", *times)
                    idx.runs[ns] = (self.keys[:8], 1000, 1001)
                    self.assertTrue(idx.join_dense(ns, len(self.keys), 255, 1004))
                    self.assertEqual(idx.runs[ns], (self.keys[:1599], 995, 1003))
                    self.assertEqual(idx.rows.reads, 1599-8 if lost else 0)

    def test_interior_completion_rebuilds_only_one_live_chain(self):
        from kvshadow.control import ControlIndex
        ns = ("west", 9)
        for fault in (None, "expired", "future", "partial", "cycle", "gap", "branch", "other"):
            with self.subTest(fault=fault):
                idx = ControlIndex()
                for i, key in enumerate(self.keys):
                    idx.rows[ns, key] = (self.keys[i-1] if i else "", 255, b"", 1001, 1002)
                idx.runs[ns] = (self.keys[:32], 1001, 1002)
                idx.counts[ns] = len(self.keys)
                end = self.keys[-1]
                idx.join_batches(ns, dict(hashes=[end], parent=self.keys[-2], ranks=8), 1002)
                idx.rows[ns, self.keys[1800]] = (self.keys[1799], 255, b"", 995, 1004)
                k = ns, self.keys[64]
                if fault == "other":
                    idx.rows[("east", 9), k[1]] = idx.rows.pop(k)
                else:
                    parent = {"cycle": end, "gap": "unknown", "branch": self.keys[62]}.get(
                        fault, self.keys[63])
                    idx.rows[k] = (parent, 127 if fault == "partial" else 255, b"",
                                   914 if fault == "expired" else 1001, 1005 if fault == "future" else 1002)
                idx.join_batches(ns, dict(hashes=self.keys[24:32], parent=self.keys[23], ranks=8),
                                 1004, dense=True)
                if fault == "branch":
                    # The tip still has a valid shorter path through key 62.
                    # Do not manufacture the missing edge from key 63.
                    self.assertEqual(idx.runs[ns], (self.keys[:63]+self.keys[64:], 995, 1004))
                elif fault in ("expired", "future", "partial"):
                    self.assertEqual(idx.runs[ns], (self.keys[:64], 1001, 1002))
                else:
                    self.assertEqual(idx.runs[ns], (self.keys[:32], 1001, 1002) if fault else
                                     (self.keys, 995, 1004))
                self.assertFalse(idx.latest or idx.tails)

    def test_single_gap_reuse_requires_unchanged_chain_and_live_suffix(self):
        from kvshadow.control import ControlIndex
        from tools.bench_catalog import request

        keys = request(2)["hashes"][:4096]
        row = dict(request(2), op="store")
        for fault in ("none", "split", "wrong_parent", "drop", "evict", "changed", "expired",
                      "future", "reset", "different_key", "missing_shard"):
            with self.subTest(fault=fault), patch("time.time", return_value=1000) as clock:
                idx = ControlIndex()
                ns = idx.namespace(row)
                def store(rank, start, end, **fields):
                    event = dict(row, hashes=keys[start:end], rank=rank,
                                 parent=keys[start-1] if start else "")
                    idx.apply(dict(event, **fields))

                # Suffix has tighter time bounds than the known prefix.
                for rank in (0, 1):
                    clock.return_value = 995 if rank == 0 else 1002
                    store(rank, 10, len(keys))
                clock.return_value = 1000
                for rank in (0, 1):
                    store(rank, 0, 8)
                store(0, 8, 10)
                clock.return_value = 1002
                tail, gap = [], []
                self.assertTrue(idx.join_dense(ns, len(keys), 3, 1002, tail, gap))
                self.assertEqual(gap, [8, 2, 995, 1002])
                sequence = Sequence(1002000)
                sequence.extend(idx.runs[ns][0] + tail)
                idx.remember_gap(ns, sequence, gap)
                if fault == "drop":
                    store(1, 99, 100, op="drop")
                elif fault == "evict":
                    idx.limit = len(keys)
                    store(0, 0, 1, tenant="other")
                elif fault == "changed":
                    sequence.extend(["extra"])
                elif fault == "expired":
                    clock.return_value = 1085
                elif fault == "future":
                    clock.return_value = 1001
                elif fault == "reset":
                    idx.reload()
                if fault == "different_key":
                    store(1, 8, 10, hashes=["other", keys[9]])
                elif fault == "wrong_parent":
                    store(1, 8, 10, parent="other")
                else:
                    store(0 if fault == "missing_shard" else 1, 8, 9 if fault == "split" else 10)
                self.assertFalse(idx.repairs)
                if fault == "none":
                    self.assertEqual(idx.runs[ns], (keys, 995, 1002))
                else:
                    self.assertLessEqual(len(idx.runs.get(ns, ([],))[0]), 10)

    def test_clipped_stride_resumes_on_repair_without_reading_past_a_gap(self):
        from kvshadow.control import ControlIndex

        ns = ("west", 7)
        for fault in ("none", "rank", "parent", "expired", "future"):
            with self.subTest(fault=fault), patch("time.time", return_value=1000):
                idx = ControlIndex()
                seq = Sequence(1000000)
                seq.extend(self.keys)
                keys = self.keys[3::4]
                for i, key in enumerate(keys):
                    parent = keys[i-1] if i else ""
                    mask, low, high = 255, 991, 1000
                    if i == 281:
                        if fault == "parent":
                            parent = "unknown"
                        if fault == "rank":
                            mask = 127
                        if fault == "expired":
                            low = 910
                        if fault == "future":
                            high = 1001
                    idx.rows[ns, key] = (parent, mask, b"", low, high)
                idx.runs[ns] = (keys[:1], 995, 1000)
                idx.run_ids[ns] = object()
                for limit, stop in ((1027, 256), (1027, 256), (1124, 281),
                                    (2048, 512 if fault == "none" else 281)):
                    idx.attest_to(seq, ns, 4, limit)
                    self.assertEqual(idx.runs[ns], (keys[:stop], 991, 1000))
                    self.assertEqual(seq.verified[ns], (idx.run_ids[ns], stop))
                idx.truncate_run(ns, [keys[17]])
                idx.rows[ns, keys[17]] = (keys[16], 127, b"", 0, 0)
                idx.attest_to(seq, ns, 4, 2048)
                self.assertEqual(seq.verified[ns], (idx.run_ids[ns], 17))
                idx.forget_run(ns)
                idx.attest_to(seq, ns, 4, 2048)
                self.assertNotIn(ns, seq.verified)

    def test_syntax_past_an_early_gap_never_proves_residency(self):
        cfg = json.loads((Path(__file__).resolve().parents[1]/"examples/control.json.in").read_text())
        cfg["block_tokens"] = 8
        layout = Layout(8, [dict(id=2, tokens=32), dict(id=9, tokens=8)])
        cfg["sources"]["west"].update(protocol=2, layout_id=layout.signature, groups=layout.export())
        ctl = Control(cfg)
        self.addCleanup(ctl.close)
        _, _, *ranks, q, _, _ = events()
        keys = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(6144)]

        def write(gid, rank, start, stop, op="store"):
            chain = keys if gid == 9 else keys[3::4]
            ctl.handle(dict(ranks[rank], op=op, stamp_ms=int(time.time()*1000),
                            layout_id=layout.signature, group=gid,
                            hashes=chain[start:stop], parent=chain[start-1] if start else ""))

        def expect(count, query):
            raw = json.dumps(dict(q, hashes=query, input_tokens=49153)).encode()
            request = decode(raw, ctl.syntax)
            vector = request["hashes"]
            self.assertIsInstance(vector, Prefix)
            self.assertEqual(vector.count, len(query) if query == keys else 416)
            self.assertEqual(prediction_keys(request, 8, 49153, ctl.syntax[self.scope],
                                             int(time.time()*1000)), query)
            for hashes, verified in ((vector, vector.count), (query, 0)):
                ctl.index.recent.clear()
                self.assertEqual(ctl.match("west", "STORAGE", self.scope, hashes, verified), count*8)

        # Without a head or a surviving hint the stride must be recovered
        # from the dense vector, including after both later repairs.
        for rank in range(8):
            write(2, rank, 1, 1536)
        ctl.index.tails.clear()
        ctl.index.latest.clear()
        for rank in range(8):
            write(2, rank, 0, 1)
        for start, stop in ((1, 1024), (1024, 1025), (1025, 2048), (2048, 2049), (2049, 6144)):
            for rank in range(7 if start in (1024, 2048) else 8):
                write(9, rank, start, stop)
        ctl.index.tails.clear()
        ctl.index.latest.clear()
        write(9, 7, 6143, 6144)
        for rank in range(8):
            write(9, rank, 0, 1)
        self.assertEqual(ctl.syntax[self.scope].hashes, keys)
        stride = ctl.projections[self.scope]["west", "STORAGE", 2][0]
        self.assertEqual(len(ctl.index.runs[stride][0]), 256)
        expect(1024, keys)
        expect(416, keys[:416] + ["a"*64] + keys[417:])
        write(9, 7, 1024, 1025)
        self.assertEqual(len(ctl.index.runs[stride][0]), 512)
        expect(2048, keys)
        write(2, 0, 800, 801, "drop")
        write(9, 7, 2048, 2049)
        self.assertEqual(len(ctl.index.runs[stride][0]), 800)
        expect(3200, keys)
        write(2, 0, 800, 801)
        expect(6144, keys)
        write(9, 0, 0, 1, "drop")
        expect(0, keys)

    def test_partial_chain_repair_stops_at_each_rank_and_respects_strided_groups(self):
        cfg = json.loads((Path(__file__).resolve().parents[1]/"examples/control.json.in").read_text())
        cfg["block_tokens"] = 8
        layout = Layout(8, [dict(id=2, tokens=32), dict(id=9, tokens=8)])
        cfg["sources"]["west"].update(protocol=2, layout_id=layout.signature, groups=layout.export())
        ctl = Control(cfg)
        self.addCleanup(ctl.close)
        _, _, *ranks, q, _, _ = events()
        def write(gid, rank, start, stop, op="store"):
            keys = self.keys if gid == 9 else self.keys[3::4]
            ctl.handle(dict(ranks[rank], stamp_ms=int(time.time()*1000), op=op,
                            layout_id=layout.signature, group=gid,
                            hashes=keys[start:stop], parent=keys[start-1] if start else ""))
        def expect(n):
            raw = json.dumps(dict(q, hashes=self.keys, input_tokens=16385)).encode()
            vec = decode(raw, ctl.syntax)["hashes"]
            self.assertIsInstance(vec, Prefix)
            for keys, length in ((vec, vec.count), (self.keys, 0)):
                ctl.index.recent.clear()
                self.assertEqual(ctl.match("west", "STORAGE", self.scope, keys, length), n//4*32)
        for r in range(8):
            write(2, r, 0, 512)
        # Leave two incomplete blocks, with their final ACKs arriving in
        # reverse order. Retain no adjoining hint at the delayed head.
        for start, stop in ((1601, 2048), (1600, 1601), (706, 1600), (705, 706), (1, 705)):
            for r in range(7 if start in (705, 1600) else 8):
                write(9, r, start, stop)
        ctl.index.tails.clear()
        ctl.index.latest.clear()
        write(9, 7, 2047, 2048)
        for r in range(8):
            write(9, r, 0, 1)
        self.assertEqual(ctl.syntax[self.scope].hashes, self.keys[:705])
        expect(705)
        write(9, 7, 1600, 1601)
        expect(705)
        write(2, 0, 300, 301, "drop")
        write(9, 7, 705, 706)
        expect(1200)
        write(2, 0, 300, 301)
        expect(2048)
        write(9, 2, 0, 1, "drop")
        expect(0)

    def test_pending_tips_are_evicted_with_their_only_hint(self):
        from kvshadow.control import ControlIndex
        index = ControlIndex()
        for pos in range(1200):
            ns = ("group", pos)
            index.rows[ns, "b"] = ("a", 1)
            index.join_batches(ns, dict(parent="a", hashes=["b"], ranks=1), 1000)
        self.assertEqual(len(index.latest), 1024)
        self.assertEqual(set(index.latest.values()), set(index.tails))
        self.assertNotIn(("group", 0), index.latest)

    def test_duplicate_ack_does_not_fragment_hints_or_renew_the_chain(self):
        from kvshadow.control import ControlIndex
        for failure in ("none", "missing", "parent", "expired", "future"):
            idx = ControlIndex()
            ns = b"scope"
            def store(i, now):
                key, parent = self.keys[i], self.keys[i-1] if i else ""
                idx.rows[ns, key] = (parent, 255, b"", now, now)
                idx.join_batches(ns, dict(hashes=[key], parent=parent, ranks=8), now)

            for i in range(1, 2048):
                store(i, 1000)
                store(i, 1001)
            self.assertEqual(len(idx.tails), 16)
            self.assertEqual({stamp for _, _, stamp in idx.tails.values()}, {1000})
            index = ns, self.keys[63]
            if failure != "none":
                idx.rows[index] = ("other" if failure == "parent" else self.keys[62],
                                   127 if failure == "missing" else 255, b"",
                                   890 if failure == "expired" else 1000,
                                   1100 if failure == "future" else 1001)
            idx.runs[ns] = ([self.keys[0]], 1002, 1002)
            store(0, 1002)
            self.assertEqual(idx.runs[ns][0], self.keys if failure == "none" else self.keys[:1])
            if failure == "none":
                self.assertFalse(idx.tails or idx.latest)

        # After the original tip expires a new ACK can form a new hint.
        idx.reload()
        store(1, 1000)
        store(1, 1090)
        self.assertEqual(idx.tails[ns, self.keys[0]][2], 1090)

    def test_competing_tier_keeps_longer_live_vector_until_another_run_is_proven(self):
        cfg = json.loads((Path(__file__).resolve().parents[1]/"examples/control.json.in").read_text())
        cfg["block_tokens"] = 8
        layout = Layout(8, [dict(id=7, tokens=16), dict(id=9, tokens=8)])
        cfg["sources"]["west"].update(protocol=2, layout_id=layout.signature, groups=layout.export())
        ctl = Control(cfg)
        self.addCleanup(ctl.close)
        east, west, *batch, query, _, _ = events()
        ctl.handle(east)
        ctl.handle(west)

        def write(group, medium, values, ranks=batch, parent=""):
            for rank in ranks:
                ctl.handle(dict(rank, group=group, layout_id=layout.signature,
                                medium=medium, hashes=values, parent=parent))

        write(7, "STORAGE", self.keys[1:1024:2])
        write(9, "STORAGE", self.keys[:1024])
        original = ctl.syntax[self.scope]
        original.stamp -= 5000
        stamp = original.stamp
        branch = self.keys[1024:] + ["a"*64]
        write(9, "GPU", branch[:16])
        write(9, "GPU", branch[16:], batch[:-1], branch[15])
        self.assertIs(ctl.syntax[self.scope], original)
        self.assertEqual(original.stamp, stamp)
        raw = json.dumps(dict(query, hashes=self.keys[:1024], input_tokens=8193)).encode()
        fast = decode(raw, ctl.syntax)
        self.assertEqual(fast["hashes"].count, 1024)
        self.assertEqual(ctl.handle(fast)["matched_tokens"], 8192)
        self.assertEqual(ctl.match("west", "GPU", self.scope, branch), 0)
        write(9, "GPU", branch[16:], batch[-1:], branch[15])
        self.assertEqual(ctl.syntax[self.scope].hashes, branch)
        self.assertEqual(ctl.match("west", "GPU", self.scope, branch), 0)
        write(7, "GPU", branch[1::2])
        self.assertEqual(ctl.match("west", "GPU", self.scope, branch), 8192)
        self.assertEqual(ctl.match("west", "STORAGE", self.scope, branch), 0)
        self.assertEqual(ctl.handle(dict(decode(raw, ctl.syntax), key="2"*64))["matched_tokens"], 8192)

    def test_mixed_protocol_cold_legacy_peer_does_not_expand_unseen_vector(self):
        cfg = json.loads((Path(__file__).resolve().parents[1]/"examples/control.json.in").read_text())
        layout = Layout(16, [dict(id=3, tokens=32), dict(id=0, tokens=16)])
        cfg["sources"]["west"].update(protocol=2, layout_id=layout.signature, groups=layout.export())
        ctl = Control(cfg)
        self.addCleanup(ctl.close)
        east, west, *batch, query, _, _ = events()
        ctl.handle(east)
        ctl.handle(west)
        raw = json.dumps(dict(query, hashes=self.keys, input_tokens=32769)).encode()
        msg = decode(raw, ctl.syntax)
        self.assertIsInstance(msg["hashes"], LiteralTail)
        with patch.object(LiteralTail, "__getitem__", side_effect=AssertionError("materialized")):
            self.assertEqual(ctl.handle(msg)["matched_tokens"], 0)
        store = dict(batch[0], backend="east", storage_generation=east["storage_generation"],
                     medium="GPU", hashes=self.keys)
        ctl.handle(store)
        for i, expected in enumerate((32768, 8192, 0)):
            msg = dict(decode(raw, ctl.syntax), key=f"{i:064x}")
            self.assertEqual(ctl.handle(msg)["matched_tokens"], expected)
            if not i:
                ctl.handle(dict(store, op="drop", hashes=self.keys[512:513]))
            else:
                ctl.handle(dict(store, op="clear", hashes=[]))

    def test_short_scopes_cannot_flush_live_long_vector_or_borrow_its_proofs(self):
        cfg = json.loads((Path(__file__).resolve().parents[1]/"examples/control.json.in").read_text())
        cfg["block_tokens"] = 8
        layout = Layout(8, [dict(id=7, tokens=32), dict(id=9, tokens=8)])
        for src in cfg["sources"].values():
            src.update(protocol=2, layout_id=layout.signature, groups=layout.export())
        ctl = Control(cfg)
        self.addCleanup(ctl.close)
        _, _, *batch, q, _, _ = events()

        def store(scope, start, stop, groups=(7, 9)):
            for gid in groups:
                step = layout.ids[gid].tokens // 8
                for rank in batch:
                    ctl.handle(dict(rank, group=gid, layout_id=layout.signature, scope=scope,
                                    stamp_ms=int(time.time()*1000),
                                    hashes=self.keys[start+step-1:stop:step],
                                    parent=self.keys[start-1] if start else ""))

        store(self.scope, 0, 2048)
        original = ctl.syntax[self.scope]
        for i in range(32):
            other = f"{i:064x}"
            store(other, 0, 16, groups=(9,))
            self.assertLessEqual(max(len(ctl.syntax), len(ctl.projections)), 4)
            self.assertIs(ctl.syntax[self.scope], original)
            self.assertEqual(len(ctl.projections[self.scope]), 2)
            self.assertEqual(ctl.match("west", "STORAGE", other, self.keys, 16), 0)
        self.assertEqual(ctl.match("west", "STORAGE", f"{0:064x}", self.keys), 0)
        # A new short head can grow. An expired long head is no longer protected.
        store(other, 0, 16)
        store(other, 16, 1024)
        self.assertEqual(len(ctl.syntax[other].hashes), 1024)
        raw = json.dumps(dict(q, hashes=self.keys, input_tokens=16385)).encode()
        self.assertEqual(decode(raw, ctl.syntax)["hashes"].count, len(self.keys))
        ctl.handle(dict(batch[2], op="drop", group=7, layout_id=layout.signature,
                        hashes=[self.keys[511]], stamp_ms=int(time.time()*1000)))
        self.assertEqual(ctl.match("west", "STORAGE", self.scope, self.keys, 2048), 508*8)
        original.stamp -= 90000
        store("f"*64, 0, 16)
        self.assertNotIn(self.scope, ctl.syntax)
        self.assertNotIn(self.scope, ctl.projections)
        self.assertEqual(ctl.match("west", "STORAGE", self.scope, self.keys), 508*8)
        self.assertEqual(ctl.match("west", "STORAGE", other, self.keys), 1024*8)

    def test_randomized_matches_and_invalidations(self):
        cfg = json.loads((Path(__file__).resolve().parents[1]/"examples/control.json.in").read_text())
        cfg["block_tokens"] = 8
        layout = Layout(8, [dict(id=0,tokens=16,window=3),dict(id=7,tokens=32),dict(id=9,tokens=8)])
        for src in cfg["sources"].values():
            src.update(protocol=2,layout_id=layout.signature,groups=layout.export())
        ctl = Control(cfg)
        self.addCleanup(ctl.close)
        east, west, *batch, q, _, _ = events()
        for e in (east,west):
            ctl.handle(e)
        def store(gid, rank, pos=0, drop=False):
            stride = layout.ids[gid].tokens//8
            data = self.keys[stride-1::stride]
            rec = dict(batch[rank], group=gid, layout_id=layout.signature, op="drop" if drop else "store",
                       hashes=data[pos:pos+1] if drop else data[pos:], parent=data[pos-1] if pos else "")
            ctl.handle(rec)
        for gid in (7,9,0):
            for rank in range(8):
                store(gid,rank)
        self.assertEqual(len(ctl.syntax[self.scope].verified), 2)
        rng = random.Random(316)
        for i in range(60):
            if i == 10:
                store(7, 4, 200, True)
            elif i == 20:
                store(7, 4)
            elif i == 30:
                store(9, 3, 1200, True)
            elif i == 40:
                store(9, 3)
            elif i == 50:
                store(0, 2, 1023, True)
            cut = rng.randrange(512,len(self.keys)) if i%2 else len(self.keys)
            hashes = self.keys[:cut]+["e"*64]
            raw = json.dumps(dict(q, hashes=hashes, input_tokens=16400, ticket=f"{i*2:064x}")).encode()
            fast = decode(raw, ctl.syntax)
            self.assertIsInstance(fast["hashes"], Prefix)
            ctl.index.recent.clear()
            observed = ctl.handle(fast)
            ctl.index.recent.clear()
            slow = ctl.handle(dict(json.loads(raw),ticket=f"{i*2+1:064x}"))
            self.assertEqual(observed, slow)
            if 10 <= i < 20 and i%2 == 0:
                self.assertEqual(observed["matched_tokens"], 6400)
        with patch("kvshadow.catalog.time.time", return_value=self.now//1000+91):
            self.assertEqual(ctl.match("west", "STORAGE", self.scope, self.keys, 2048), 0)
        ctl.handle(dict(batch[-1], op="reset"))
        self.assertFalse(ctl.projections)
        self.assertFalse(ctl.index.run_ids)
