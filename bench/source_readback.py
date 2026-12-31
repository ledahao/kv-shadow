"""Developer-only integration check of the 109 offload subtree, without a GPU.

Pass a trusted checkout. No download, packaged install, inference or live cache.
This emits a source-only report, never an engine or deployment receipt.
"""
import argparse
import hashlib
import json
import platform
import sys
import tempfile
from pathlib import Path

from kvshadow.engine import fingerprint, native_reference, probe_identity, run_check
from kvshadow.hardware import require_tier

PROJECT = Path(__file__).resolve().parents[1]
UPSTREAM = "eab04b9062770ddf333ece8f31bbc6e21a6fa467"
DIGEST = "59f63ebd7c600a6c290afb14f70b7797608c63451ee2155577fe82697241442f"
EXTERNAL = {
    "vllm/utils/math_utils.py": "2e0c831ea789923d17c06956f708361ccc318535d924bcf0a70c0bb504317231",
    "vllm/v1/metrics/cache_hit_source.py": "ac29a9fea0c0fc7ac5b7ef79c26a97ab7ec73c686d229dc260c95b98fcfafd6f",
}
OFFLOAD = Path("vllm/v1/kv_offload")

# Only import surfaces outside kv_offload are adapted. NumPy views must
# survive the original manager's zero-copy pointer check against the mmap.
SUPPORT = {
    "vllm/__init__.py": f'__version__ = "source-test.{UPSTREAM[:12]}"\n',
    "vllm/logger.py": """import logging
def init_logger(name):
    log = logging.getLogger(name)
    log.warning_once = log.warning
    log.info_once = log.info
    return log
""",
    "vllm/utils/host_memory.py": "def exclude_from_core_dump(region): pass\n",
    "vllm/utils/torch_utils.py": "PIN_MEMORY = False\n",
    "vllm/v1/kv_hints.py": """class KvHintsEnvelope:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError
""",
    "vllm/distributed/device_communicators/shm_broadcast.py": """import os
import shutil
SHM_PATH = os.environ["TMPDIR"]

def check_shm_free_space(size, *, shm_path, allocation_name):
    if shm_path != SHM_PATH or not 0 < size <= 4 << 20 or shutil.disk_usage(shm_path).free < size:
        raise ValueError("unexpected fixture region")
""",
    "vllm/platforms.py": """from enum import Enum
from types import SimpleNamespace
PlatformEnum = Enum("PlatformEnum", ["CUDA", "ROCM", "XPU", "CPU"])
current_platform = SimpleNamespace(_enum=PlatformEnum.CPU, device_name="cpu")
""",
    "vllm/distributed/kv_transfer/kv_connector/v1/offloading/metrics.py": """class OffloadingConnectorStats:
    def set_gauge(self, *args, **kwargs):
        pass
    observe_histogram = increase_counter = set_gauge
    def is_empty(self):
        return True
""",
    "vllm/distributed/kv_transfer/kv_connector/v1/offloading/canonical_mapping.py": """
def canonical_format_id(*args, **kwargs):
    raise NotImplementedError
""",
    "torch.py": """import numpy as np
int8 = np.int8

class Tensor:
    def __init__(self, array):
        self.array = array

    def data_ptr(self):
        return self.array.ctypes.data

    def view(self, *shape):
        return Tensor(self.array.reshape(*shape))

    def numpy(self):
        return self.array

def frombuffer(view, *, dtype):
    if dtype is not np.int8:
        raise ValueError("unexpected dtype")
    return Tensor(np.frombuffer(view, dtype=dtype))
""",
}


def prepare(checkout, dst):
    """Only stage the pinned Python files. Never import the checkout in place."""
    checkout = checkout.resolve(strict=True)
    target = native_reference(PROJECT / "docs/validation/native-109.json", DIGEST)
    identity = dict(source_files=target["source_files"], source_sha256=DIGEST)
    root = checkout / OFFLOAD
    if root.resolve(strict=True) != root or fingerprint(root) != identity:
        raise ValueError("unexpected 109 offload source")

    def put(rel, data):
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as f:
            f.write(data)

    for module in root.rglob("*.py"):
        put(module.relative_to(checkout), module.read_bytes())
    if fingerprint(dst / OFFLOAD) != identity:
        raise ValueError("source changed while staging")
    for name, digest in EXTERNAL.items():
        module = checkout / name
        if module.resolve(strict=True) != module or not module.is_file():
            raise ValueError("invalid support module")
        data = module.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("unexpected support module")
        put(name, data)
    for name, code in SUPPORT.items():
        put(name, code.encode())


def measure(checkout):
    require_tier()
    from importlib.metadata import version

    probe = PROJECT / "kvshadow/readback.py"
    probe_digest = hashlib.sha256(probe.read_bytes()).hexdigest()
    bundle = probe_identity()
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="kvs-source-") as tmp:
        dst = Path(tmp).resolve()
        prepare(checkout, dst)
        result = run_check(PROJECT, sys.executable, dst, DIGEST, "readback")
    if (result["version"] != "source-test." + UPSTREAM[:12]
            or hashlib.sha256(probe.read_bytes()).hexdigest() != probe_digest
            or result.get("probe_bundle_sha256") != bundle or probe_identity() != bundle):
        raise ValueError("wrong source harness")
    fields = ("source_files", "source_sha256", "tp_metadata", "api", "groups", "restored_bytes",
              "continuation_bytes", "window_bytes", "window_chunks",
              "foreground_host_chunks", "cancel_released", "load_released",
              "shared_chunks", "peer_cancel_isolated",
              "peer_load_orders", "peer_cancel_orders", "shared_slots_stable", "post_release_chunks",
              "initially_empty", "byte_exact", "miss_rejected", "pending_to_ready", "pending_work")
    return dict(schema="kv-shadow.offload-source.v1", source="synthetic", upstream=UPSTREAM,
                reference="native-109.json", probe_sha256=probe_digest, probe_bundle_sha256=bundle,
                python=result["python"], os=platform.system(),
                machine=platform.machine(), numpy=version("numpy"),
                typing_extensions=version("typing-extensions"), adapted_modules=sorted(SUPPORT),
                plugin_in_source_test=True, target_image_tested=False, gpu_inference=False,
                nvme_measured=False, **{key: result[key] for key in fields})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(measure(args.vllm_root), indent=2, allow_nan=False))
