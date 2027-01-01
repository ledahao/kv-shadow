"""Offline comparison of the pinned five-group source test and native trace."""
import hashlib
import json
from pathlib import Path
import re

from .engine import native_fields, probe_identity, readback_contract
from .nexus import read
from .wire import parse

UPSTREAM = "eab04b9062770ddf333ece8f31bbc6e21a6fa467"
DIGEST = "59f63ebd7c600a6c290afb14f70b7797608c63451ee2155577fe82697241442f"
# Pin the full synthetic reference, including the scope of its claims.
# Object ordering and pretty printing do not change this identity.
REFERENCE = "2bc75ad059b599229489d23fa83b26a3286fdd602bbbfb086722770fdcc6944a"
ADAPTED = [
    "torch.py", "vllm/__init__.py", "vllm/distributed/device_communicators/shm_broadcast.py",
    "vllm/distributed/kv_transfer/kv_connector/v1/offloading/canonical_mapping.py",
    "vllm/distributed/kv_transfer/kv_connector/v1/offloading/metrics.py", "vllm/logger.py",
    "vllm/platforms.py", "vllm/utils/host_memory.py", "vllm/utils/torch_utils.py",
    "vllm/v1/kv_hints.py",
]


def reference_109(reference):
    """Pin the same native trace before source staging and offline verification."""
    trace = read(reference)
    target = native_fields(trace, DIGEST)
    canonical = json.dumps(trace, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != REFERENCE:
        raise ValueError("wrong native reference")
    return target


def compare_source(raw, reference):
    """Require the source-only envelope. Never construct an engine receipt."""
    if len(raw) > 4096:
        raise ValueError("oversize source evidence")
    report = parse(raw)
    target = reference_109(reference)
    environment = ("python", "os", "machine", "numpy", "typing_extensions")
    if not isinstance(report, dict) or any(
            not isinstance(report.get(k), str) or not re.fullmatch(r"[\w.+-]{1,96}", report[k])
            for k in environment):
        raise ValueError("invalid source environment")
    bundle = probe_identity()
    probe = Path(__file__).resolve().with_name("readback.py")
    expected = dict(schema="kv-shadow.offload-source.v1", upstream=UPSTREAM,
                    reference="native-109.json", probe_bundle_sha256=bundle,
                    probe_sha256=hashlib.sha256(probe.read_bytes()).hexdigest(),
                    source_files=target["source_files"], source_sha256=DIGEST, adapted_modules=ADAPTED,
                    plugin_in_source_test=True, target_image_tested=False,
                    **readback_contract(), **{k: report[k] for k in environment})
    if report != expected or any(type(report[k]) is not type(v) for k, v in expected.items()):
        raise ValueError("incompatible source evidence")
    return dict(schema="kv-shadow.offload-comparison.v1", source="synthetic",
                source_matches_reference=True, target_image_tested=False, engine_executed=False,
                origin_verified=False, gpu_inference=False, nvme_measured=False,
                source_python=report["python"], native_python=target["python"],
                native_version=target["version"], source_files=target["source_files"],
                source_sha256=DIGEST, probe_bundle_sha256=bundle, plan_steps=report["plan_steps"])
