import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kvshadow.capacity import estimate
from tools.ab_tick import tick


class Dispatch(unittest.TestCase):
    def test_estimate(self):
        base = Path(__file__).resolve().parents[1] / "examples"
        args = (base / "synthetic.txt", base / "workspace.txt", [])
        with self.assertRaises(ValueError):
            estimate(*args, local_engram=True)
        result = estimate(*args, shared_static=True, local_engram=True)
        self.assertEqual(result["observed_pool_GiB"], 0)
        self.assertEqual(
            next(o["pool_with_512MiB_pressure"] for o in result["estimates"] if o["chunk"] == 1024),
            1.202,
        )

    @patch("tools.ab_tick.os.execve")
    @patch("tools.ab_tick.os.chdir")
    @patch("tools.ab_tick.subprocess.check_output")
    def test_tick(self, query, cd, execute):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("four", "long-v3"):
                path = root / name
                path.mkdir()
                (path / "gate.json").write_text('{"state":"waiting","at":1}')
            short = root / "four"
            (short / "staged").touch()
            query.return_value = "busy"
            tick(root)
            self.assertEqual(
                json.loads((short / "gate.json").read_text())["state"], "blocked_by_workload"
            )
            execute.assert_not_called()
            query.return_value = "free"
            tick(root)
            cd.assert_called_once_with(short)
            self.assertEqual(execute.call_args.args[1][-1], "coord_metrics.py")
            (short / "trials.json").touch()
            tick(root)
            execute.assert_called_once()
            with patch("tools.ab_tick.compare", return_value={"state": "complete"}):
                tick(root)
                self.assertEqual(execute.call_args.args[1][-1], "coord.py")
                (root / "long-v3/gate.json").write_text('{"state":"stopped"}')
                tick(root)
                self.assertEqual(execute.call_count, 2)
            lab = root / "agent-ab"
            lab.mkdir()
            (lab / "armed").touch()
            (lab / "gate.json").write_text('{"state":"waiting"}')
            tick(root)
            cd.assert_called_with(lab)
            self.assertEqual(execute.call_args.args[2]["KV_RUN_AGENT"], "1")
            (lab / "trials.json").touch()
            tick(root)
            self.assertEqual(execute.call_count, 3)
