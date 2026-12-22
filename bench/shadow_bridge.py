"""Private ARM64 integration. Synthetic input, no inference endpoint."""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
    root = Path(tmp)
    sock = root/"publish.sock"
    with subprocess.Popen([sys.executable,"-B","-m","kvshadow.agent_sink",tmp,*sys.argv[1:]]) as proc:
        try:
            for _ in range(150):
                if sock.is_socket() or proc.poll() is not None:
                    break
                time.sleep(.05)
            if not sock.is_socket():
                raise RuntimeError("missing listener")
            subprocess.run(["./kvshadow.test","-test.run","^TestShadowRust$","-test.v"],
                           env=dict(os.environ, KV_RUST_TEST_SOCKET=str(sock)),check=True,timeout=10)
            for _ in range(100):
                if (root/"summary.json").exists():
                    data=json.loads((root/"summary.json").read_text())
                    if data.get("scored")==3:
                        break
                time.sleep(.05)
            print(data)
            assert data["scored"]==3 and data["token_exact_pct"]==100
            assert data["verified"]==3 and data["repeat_scope"]==1 and data["predicted_prefix_tokens"]==2304
        finally:
            proc.terminate()
