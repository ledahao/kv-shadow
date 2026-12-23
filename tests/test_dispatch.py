import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench.dispatch import MONITOR, choose, reservations
from kvshadow.blocks import chain, layout
from kvshadow.publish import publish
from kvshadow.tier import path


class Dispatch(unittest.TestCase):
    def test_selection(self):
        cards = {str(i): f"GPU-{i}" for i in range(8)}
        ready = set(cards.values())
        self.assertEqual(len(choose(cards, ready, 64, [1,8])), 8)
        self.assertEqual(choose(cards, ready, 63, [8]), [])
        ready.remove("GPU-0")
        self.assertEqual(choose(cards, ready, 64, [1,8]), ["GPU-1"])
        ready.remove("GPU-1")
        self.assertEqual(choose(cards, ready, 64, [1,8]), [])

    @patch("bench.dispatch.sp.check_output")
    def test_reservations(self, run):
        cards = {"0":"GPU-A","1":"GPU-B"}
        all_cards = ' runc []|[{"Count":-1}]'
        run.side_effect = ["abc", " ".join(MONITOR)+all_cards]
        self.assertFalse(reservations(cards))
        run.side_effect = ["abc", MONITOR[0]+" other"+all_cards]
        self.assertEqual(reservations(cards), set(cards.values()))
        run.side_effect = ["abc", '/x y runc []|[{"Count":0,"DeviceIDs":["1"]}]']
        self.assertEqual(reservations(cards), {"GPU-B"})
        run.side_effect = ["abc", ""]
        with self.assertRaises(ValueError):
            reservations(cards)

    def test_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            revision, dirs = layout(root,"r","test",8)
            event = dict(key="a"*64,model="m",ids=list(range(33)),salt="s")
            key = next(chain("lab",revision,"s",event["ids"],16))
            for folder in dirs:
                folder.mkdir(parents=True)
                path(folder,key).write_bytes(b"x")
            src = dict(roots=dirs,ranks=8,revision=revision,queue_ms=0,restore_ms=1,ms_per_token=1)
            models = dict(m=dict(domain="lab",size=16,sources=dict(a=src,b=src)))
            for salt, expect in [("s",16),("foreign",0)]:
                publish(root,models,dict(event,salt=salt))
                result = json.loads((root/event["key"]).read_text())
                self.assertEqual(result["choices"][0]["matched_tokens"],expect)
            src["policy"]=dict(wait_ms=500, read_ms=20, install_ms=2, probability=1,
                               overhead_ms=1, miss_penalty_ms=1)
            for extra,expected in [({},"recompute"),({"tool_remaining_ms":50},"prefetch")]:
                publish(root,models,dict(event,**extra))
                choice=json.loads((root/event["key"]).read_text())["choices"][0]
                self.assertEqual(choice["shadow_decision"]["action"],expected)
            with self.assertRaises(ValueError):
                publish(root,models,dict(event,key="../invalid"))

class Watch(unittest.TestCase):
    def test_physical(self):
        from bench.tp8_watch import group
        rows = [f"GPU-{i}, {100+i}, VLLM::Worker_TP{i}_EP{i}" for i in range(8)]
        self.assertEqual(len(group(rows)), 8)
        for data in (rows[:-1], rows + rows[:1], rows[:-1]+[rows[-1].replace("GPU-7","GPU-1")]):
            with self.assertRaises(ValueError):
                group(data)

    def test_target(self):
        from bench.dispatch import targets
        self.assertEqual(set(targets("both")), {1, 8})
        self.assertEqual(set(targets("8")), {8})
        self.assertEqual(set(targets("1")), {1})
        with self.assertRaises(ValueError):
            targets("")

    def test_continuous_idle_window(self):
        from bench.dispatch import IdleWindow
        window = IdleWindow()
        cards = set(range(8))
        for t in range(0,120,15):
            self.assertEqual(window.observe(cards,t), (set(),t))
        self.assertEqual(window.observe(cards,120), (cards,120))
        self.assertEqual(window.observe(cards-{0},135), (cards-{0},0))
        self.assertEqual(window.observe(cards,150), (cards-{0},0))
        self.assertEqual(window.peak,120)
        self.assertEqual(window.observe(cards,300), (set(),0))
        self.assertEqual(window.observe(cards,299), (set(),0))
        window.reset()
        self.assertEqual(window.observe(cards,315), (set(),0))
