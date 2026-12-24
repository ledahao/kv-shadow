"""Test a Linux Nexus test binary against real scoped KV Shadow responses."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from kvshadow.publish import publish
from kvshadow.blocks import chain
from kvshadow.route import Server
from kvshadow.tier import path


def native(root, request):
    from examples.demo import events
    from kvshadow.control import Control

    config = json.loads(Path("examples/control.json.in").read_text())
    ctl = Control(config, nexus_dir=root)
    try:
        for row in events():
            if row["op"] == "predict":
                result = ctl.handle(dict(row, key=request["key"]))
                assert result["published"] and result["backend"] == "west"
                return
            ctl.handle(row)
    finally:
        ctl.close()


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        choices = {}
        ids = list(range(512))
        for backend, n in (("east", 0), ("west", 30)):
            folder = root / backend
            folder.mkdir()
            for key in chain("lab", "bf16", "scope", ids[: n * 16], 16):
                path(folder, key).write_bytes(b"x")
            choices[backend] = dict(roots=[str(folder)], ranks=1, revision="bf16",
                                    queue_ms=0, restore_ms=1, ms_per_token=0.1)
        models = {"m": dict(domain="lab", size=16, sources=choices)}
        with Server(root) as srv:
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with subprocess.Popen(
                    [
                        "./kvroute.test",
                        "-test.run",
                        "TestKVPython|TestKVForecast|TestCold",
                        "-test.v",
                    ],
                    env=dict(os.environ, KV_TEST_BRIDGE_DIR=tmp),
                ) as p:
                    for _ in range(200):
                        fixture = root / "fixture-input"
                        if fixture.exists() and fixture.stat().st_size:
                            line = subprocess.check_output(["./nexus-kv-publish"], input=fixture.read_bytes())
                            if "--native" in sys.argv:
                                native(root, json.loads(line))
                            else:
                                publish(root, models, json.loads(line))
                            break
                        time.sleep(0.005)
                    if p.wait(timeout=10):
                        raise RuntimeError("bridge failed")
            finally:
                srv.shutdown()
                t.join()


if __name__ == "__main__":
    main()
