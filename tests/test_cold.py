import socket
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from kvshadow.agent import hint, profile
from kvshadow.cold import collect, scan
from kvshadow.cold_ab import replay, run


class Tests(unittest.TestCase):
    def test_malformed_restore_breaks_adjacency_and_cold_baseline(self):
        disk = "serve: session a back from disk: 1 MiB, 100 positions, in 2 ms"
        start = "serve: req 2 restart: a fork of a: common prefix 96 ids; reused 90 (snapshot)"
        end = ("serve: req 2 session b: prompt 100, reused 90 (snapshot), prefill 10 ms "
               "(1000 tok/s), 1 tokens in 1 ms, stop;")
        cold = end.replace("90 (snapshot)", "0 (cold)").replace("10 ms", "100 ms")
        for bad in (disk.replace("2 ms", "2..0 ms"), "serve: req 2 restart: truncated",
                    end.replace("10 ms", "10..0 ms")):
            d = collect([cold]*5+[disk, start, bad, end])
            self.assertEqual((d["Matched"], d["Unmatched"], d["EstimatedNetMS"]), (0, 1, None))
        # Observed I/O must not be reused as an uninstrumented cold baseline.
        contradictory = ["kv-agent: restore req=2 phase=start", disk, start, cold]
        d = collect([cold]*4+contradictory+[disk, start, end])
        self.assertEqual((d["Matched"], d["Modeled"]), (1, 0))

    def test_resume(self):
        start = "serve: req 1 restart: no base named; reused 0 (cold)"
        disk = "serve: session a back from disk: 1 MiB, 101 positions, in 2 ms"
        end = "serve: req 1 session a: prompt 100, reused 0 (cold), prefill 100 ms (1000 tok/s), 3 tokens in 1 ms, cancelled; 0 slices, paused 1 s, resumes 4 ms"
        a = collect([start, disk, "kv-agent: restore req=1 phase=resume", disk, end])
        self.assertEqual(
            (a["Resumed"], a["ResumeCancelled"], a["ExplicitResumes"], a["Reused"]), (2, 2, 1, 0)
        )
        for bad in [
            end.replace("4 ms", "1 ms"),
            end.replace("session a", "session b"),
            end.replace("100,", "105,"),
        ]:
            self.assertEqual(collect([start, disk, bad])["Unmatched"], 1)
        self.assertEqual(
            collect([start, "kv-agent: restore req=0 phase=warm", disk, end])["Warm"], 1
        )
        self.assertEqual(collect([disk, start, end])["Unmatched"], 1)

    def test_pair(self):
        from bench.fleet.agent_measure import summarize

        a = dict(
            pair=0,
            ids=[1],
            cached=123,
            wait_ms=500,
            prompt=200,
            reason="length",
            ttft_ms=11,
            arm="baseline",
        )
        b = dict(a, arm="warm", ttft_ms=5)
        self.assertEqual(summarize([b, a])["median_delta_ms"], 6)
        with self.assertRaises(ValueError):
            summarize([a, dict(b, ids=[2])])

    def test_incomplete_or_contradictory_restores_never_price_reuse(self):
        disk = "serve: session a back from disk: 1 MiB, 100 positions, in 2 ms"
        start = "serve: req 2 restart: a fork of a: common prefix 96 ids; reused 90 (snapshot)"
        end = ("serve: req 2 session b: prompt 100, reused 90 (snapshot), prefill 10 ms "
               "(1000 tok/s), 1 tokens in 1 ms, stop;")
        rates = [end.replace("90 (snapshot)", "0 (cold)").replace("10 ms", "100 ms")] * 5
        event = [disk, start, end]
        warm = "kv-agent: restore req=0 phase=warm"
        self.assertEqual(collect(rates + event)["EstimatedNetMS"], 88)
        for marker in (warm + "up", warm.replace("0", "2"), warm.replace("warm", "start"),
                       warm.replace("warm", "resume"), "kv-agent: restore req=9 phase=start"):
            sample = collect(rates + [marker] + event)
            self.assertEqual((sample["Restores"], sample["Unmatched"], sample["Warm"]), (1, 1, 0))
            self.assertIsNone(sample["EstimatedNetMS"])
        self.assertEqual(collect([warm, "unrelated", disk])["Warm"], 0)
        self.assertEqual(collect([disk.replace("2 ms", "2..3 ms")])["Restores"], 0)
        for broken in ([disk, start.replace("96", "32"), end],
                       [disk, start.replace("96", "?"), end],
                       [disk, start.replace("96 ids", "96 ids, common prefix 31 ids"), end],
                       [disk, start, end.replace("10 ms", "10..0 ms")],
                       [disk, start, end.replace("1 tokens", "0 tokens")]):
            self.assertEqual(collect(rates+broken)["Unmatched"], 1)
        for fence in ("session store: new", "session store's disk tier: 32 GiB",
                      "model: 16 session slots", "blocks read back from the disk differ"):
            for pos in (1, 2):
                self.assertEqual(collect(event[:pos]+[fence]+event[pos:])["Unmatched"], 1)
            sample = collect(rates + [fence] + event)
            self.assertEqual((sample["Matched"], sample["EstimatedNetMS"]), (1, None))
        with TemporaryDirectory() as d:
            log = Path(d) / "rank"
            log.write_text("\n".join([disk, "x"*65537, start, end, ""]))
            self.assertEqual(scan(log)["Unmatched"], 1)

    def test_resume_never_crosses_engine_restart(self):
        lines = ["serve: req 1 restart: no base named; reused 0 (cold)",
                 "kv-agent: restore req=1 phase=resume",
                 "serve: session a back from disk: 1 MiB, 101 positions, in 2 ms",
                 "serve: req 1 session a: prompt 100, reused 0 (cold), prefill 100 ms "
                 "(1000 tok/s), 3 tokens in 1 ms, length; 0 slices, paused 1 s, resumes 4 ms"]
        self.assertEqual(collect(lines)["ExplicitResumes"], 1)
        self.assertEqual(collect(lines[:3]+["session store: new"]+lines[3:])["Unmatched"], 1)

    def test_join(self):
        lines = [
            "serve: req 1 session a: prompt 100, reused 0 (cold), prefill 100 ms (1000 tok/s), 1 tokens in 1 ms, stop;"
        ] * 5
        event = [
            "serve: session a back from disk: 1 MiB, 100 positions, in 2 ms",
            "serve: req 2 restart: a fork of a: common prefix 90 ids; reused 90 (snapshot)",
            "serve: req 2 session b: prompt 100, reused 90 (snapshot), prefill 10 ms (1000 tok/s), 1 tokens in 1 ms, stop;",
        ]
        d = collect(
            lines
            + event
            + ["kv-agent: restore req=2 phase=resume"]
            + event
            + event[:2]
            + [event[2].replace("stop", "cancelled")]
        )
        self.assertEqual(
            [d[x] for x in ("Restores", "Matched", "Unmatched", "Cancelled", "EstimatedNetMS")],
            [3, 1, 1, 1, 88],
        )
        self.assertIsNone(collect(event)["EstimatedNetMS"])
        self.assertEqual(
            collect([event[0], event[1].replace("of a", "of x"), event[2]])["Matched"], 0
        )
        self.assertEqual(
            replay([("a", "a", 0, 100, 1), ("a", "b", 90, 100, 1)], 1, "value")[
                "hot_reused_tokens"
            ],
            90,
        )

    @patch("shutil.disk_usage", return_value=SimpleNamespace(free=50 * 2**30))
    def test_keep(self, _):
        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            args = profile(root, "m", "tenant", "keep", 1)
            self.assertEqual(args, profile(root, "m", "tenant", "keep", 2))
            for rev, domain, now in (
                ("m", "other", 3),
                ("m2", "tenant", 3),
                ("m", "tenant", 90000),
            ):
                with self.assertRaises(ValueError):
                    profile(root, rev, domain, "keep", now)

    def test_small_log(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "test"
            path.write_text(
                "serve: req 1 session a: prompt 100, reused 0 (cold), prefill 100 ms (1000 tok/s), 1 tokens in 1 ms, stop; store 5 MiB; session 100 positions, 1 MiB, 1 window snapshots\n"
            )
            self.assertEqual(run(path)["rows"], 1)

    def test_warm(self):
        with TemporaryDirectory(dir="/tmp") as d, socket.socket(socket.AF_UNIX) as sock:
            path = Path(d) / "lab"
            sock.bind(str(path))
            self.assertFalse(hint(path, 1, 4, 100, 2, 10, 1))
            self.assertTrue(hint(path, 1, 4, 100, 100, 10, 1))
            self.assertEqual(Path(str(path) + ".warm").stat().st_mode & 0o777, 0o600)
