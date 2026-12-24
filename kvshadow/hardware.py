"""Choose the KV data path without loading a GPU runtime or exposing host identifiers."""

import os
import platform
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

MARKER = Path(__file__).with_name(".native-nvme-only")
NATIVE_ONLY = "native_nvme_only"
GB10 = re.compile(r"gb10(?!\d)|dgx[\s_.-]*spark", re.I)
MODEL_FILES = (
    "/sys/firmware/devicetree/base/model",
    "/sys/firmware/devicetree/base/compatible",
    "/proc/device-tree/model",
    "/sys/class/dmi/id/product_name",
)


def is_gb10(label):
    return isinstance(label, str) and GB10.search(label) is not None


def gpu_names():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            timeout=2, stderr=subprocess.DEVNULL, text=True, errors="replace",
        ).splitlines()
    except (OSError, subprocess.SubprocessError):
        return []


@lru_cache(maxsize=1)
def host():
    for name in MODEL_FILES:
        try:
            with Path(name).open("rb") as f:
                if is_gb10(f.read(4096).decode(errors="replace")):
                    return "gb10"
        except OSError:
            continue
    names = gpu_names()
    if any(map(is_gb10, names)):
        return "gb10"
    # Hidden GPUs are common inside containers. An inconclusive ARM probe is
    # enough to prohibit CPU KV, but never enough to identify a GB10.
    if sys.platform == "linux" and platform.machine().lower() in ("aarch64", "arm64"):
        if not names or not all(re.match(r"^NVIDIA\s+[\w-]+", n.strip(), re.I) for n in names):
            return "unknown_arm64"
    return "other"


def detect(*labels):
    if any(map(is_gb10, (*labels, os.getenv("KV_SHADOW_HARDWARE")))):
        return "gb10"
    return runtime()


@lru_cache(maxsize=1)
def runtime():
    # Published installations are immutable. Hints never probe the GPU per request.
    if MARKER.is_file():
        return "gb10" if MARKER.read_text().strip() == "gb10" else "unknown_arm64"
    return host()


def restricted(hardware=None):
    return (hardware or detect()) in ("gb10", "unknown_arm64")


def require_tier(hardware=None):
    hardware = hardware or detect()
    if restricted(hardware):
        raise ValueError(
            f"{hardware}: native NVMe only. CPU KV, prefetch and a second cache writer "
            "are disabled. Use --log or --port without vLLM tier options."
        )
