"""Test a Linux Nexus test binary against real scoped KV Shadow responses."""

import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from kvshadow.advice import probe
from kvshadow.blocks import chain
from kvshadow.route import Server, advice
from kvshadow.tier import path


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        choices = {}
        ids = list(range(512))
        for backend, n in (("east", 0), ("west", 30)):
            folder = root / backend
            folder.mkdir()
            for key in chain("lab", "bf16", "test", ids[: n * 16], 16):
                path(folder, key).write_bytes(b"x")
            choices[backend] = probe(
                [folder],
                ranks=1,
                domain="lab",
                revision="bf16",
                salt="test",
                ids=ids,
                size=16,
                queue_ms=0,
                restore_ms=1,
                ms_per_token=0.1,
            )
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
                        if (root / "fixture-key").exists():
                            key = (root / "fixture-key").read_text()
                            if len(key) == 64:
                                (root / key).write_text(json.dumps(advice(key, "m", choices)))
                                break
                        time.sleep(0.005)
                    if p.wait(timeout=10):
                        raise RuntimeError("bridge failed")
            finally:
                srv.shutdown()
                t.join()


if __name__ == "__main__":
    main()
