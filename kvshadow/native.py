"""Native connector configuration. The inference engine owns all block files."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .hardware import require_tier


def private_dir(folder):
    p = Path(folder)
    if (not p.is_absolute() or not p.is_dir() or p.resolve() != p
            or p.stat().st_uid != os.getuid() or p.stat().st_mode & 0o077
            or not os.access(p, os.R_OK | os.W_OK | os.X_OK)):
        raise ValueError("private absolute directory required")
    return p


def memory_available():
    if sys.platform != "linux":
        return None
    try:
        available = next(int(s.split()[1]) << 10 for s in Path("/proc/meminfo").read_text()
                         .splitlines() if s.startswith("MemAvailable:"))
        cg = Path("/sys/fs/cgroup")
        candidates = {cg}
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::/"):
                p = (cg / line[4:]).resolve()
                if p.is_relative_to(cg):
                    candidates.update(q for q in (p, *p.parents) if q.is_relative_to(cg))
        for p in candidates:
            if (p / "memory.max").exists():
                cap = (p / "memory.max").read_text().strip()
                if cap != "max":
                    available = min(available, int(cap) - int((p / "memory.current").read_text()))
        return max(0, available)
    except (OSError, StopIteration, ValueError, IndexError):
        return None


def resources(c):
    ram = memory_available()
    result = dict(available_bytes=ram, storage_free_bytes=None, storage_floor_bytes=None,
                  storage_ok=None, quota_enforced_by=None, requested_cpu_bytes=c.get("cpu_mib", 0) << 20)
    result["cpu_budget_ok"] = (ram is not None and result["requested_cpu_bytes"] <= ram // 2
                               if result["requested_cpu_bytes"] else None)
    if c.get("cache_root"):
        result["quota_enforced_by"] = "external"
        try:
            p = private_dir(c["cache_root"])
            space = shutil.disk_usage(p)
            floor = max(256 << 20, min(256 << 30, space.total // 32))
            result.update(storage_free_bytes=space.free, storage_floor_bytes=floor,
                          storage_ok=space.free > floor)
        except (OSError, ValueError):
            result["storage_ok"] = False
    return result


def add_hints(config, directory, generation=None):
    """Return a copy with exactly one reader. Never replace an existing writer."""
    import copy
    import re

    require_tier()
    result = copy.deepcopy(config)
    extra = result["kv_connector_extra_config"]
    tiers = extra["secondary_tiers"]
    if (result.get("kv_connector") != "OffloadingConnector"
            or result.get("kv_role") not in ("kv_both", "kv_consumer")
            or extra.get("spec_name") != "TieringOffloadingSpec"
            or extra.get("access_mode", "readwrite") not in ("read", "readwrite")
            or not isinstance(tiers, list) or len(tiers) != 1
            or tiers[0].get("type") not in ("KVShadow", "fs")
            or tiers[0].get("access_mode", "readwrite") not in ("read", "readwrite")
            or tiers[0].get("locality", "LOCAL") != "LOCAL"
            or type(extra.get("cpu_bytes_to_use")) is not int or extra["cpu_bytes_to_use"] <= 0):
        raise ValueError("expected a single existing local file tier")
    saved = tiers[0].get("generation")
    root = tiers[0].get("root_dir")
    if root:
        hint_path, storage = Path(directory).resolve(), Path(root).resolve()
        if hint_path.is_relative_to(storage) or storage.is_relative_to(hint_path):
            raise ValueError("hint and storage directories must be separate")
    if saved is not None and generation is not None and generation != saved:
        raise ValueError("storage generation mismatch")
    generation = saved or generation
    if not re.fullmatch("[a-f0-9]{64}", generation or ""):
        raise ValueError("missing storage generation")
    # On 107 an existing top-level kvshadow.py owns the fixed arena.
    # Its directory must precede the installation prefix on PYTHONPATH.
    tiers.append(dict(type="AgentHints", module_path="kvshadow_hint.agent_tier",
                      directory=str(directory), generation=generation, protocol=2,
                      access_mode="read"))
    return result


def connector(c):
    require_tier()
    mode = c["backend"]
    if mode == "cpu":
        extra = dict(spec_name="CPUOffloadingSpec", cpu_bytes_to_use=c["cpu_mib"] << 20)
    elif mode in ("fs", "gds"):
        root = str(Path(c["cache_root"]) / c["generation"])
        if mode == "gds":
            extra = dict(spec_name="FSOffloadingSpec", fs_backend="gds", root_dir=root,
                         fs_index_size=8192, gds_max_io_threads=2)
        else:
            fs = dict(type="fs", root_dir=root, n_read_threads=2, n_write_threads=1,
                      enable_kv_events=True, locality="LOCAL")
            tiers = [fs]
            extra = dict(spec_name="TieringOffloadingSpec", secondary_tiers=tiers,
                         cpu_bytes_to_use=c["cpu_mib"] << 20)
    else:
        raise ValueError("not a native offloading backend")
    extra["self_describing_kv_events"] = True
    if c.get("decode"):
        extra["offload_prompt_only"] = False
    result = dict(kv_connector="OffloadingConnector", kv_role="kv_both",
                  kv_connector_extra_config=extra)
    if c.get("agent_dir"):
        if mode != "fs":
            raise ValueError("Agent hints require a file tier")
        return add_hints(result, c["agent_dir"], c["generation"])
    return result


def probe(folder, c):
    """Import check only, in the target interpreter. Does not call an engine."""
    code = """
import inspect,json,sys
if sys.argv[2]:
    sys.path.insert(0,sys.argv[2])
sys.path.insert(0,sys.argv[1])
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
cfg = json.load(open(sys.argv[1]+"/kv-transfer.json"))["kv_connector_extra_config"]
spec = OffloadingSpecFactory.get_spec_cls(cfg)
if spec.__name__ != cfg["spec_name"]:
    raise ValueError("incompatible spec")
if cfg.get("fs_backend") == "gds":
    from vllm.v1.kv_offload.fs.factory import FSWorkerFactory
    FSWorkerFactory.get_worker_cls(cfg)
for t in cfg.get("secondary_tiers", []):
    from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
    cls = SecondaryTierFactory.get_tier_class(t)
    if inspect.isabstract(cls):
        raise ValueError("incompatible tier")
    if t["type"] == "AgentHints":
        cls.check_api()
"""
    try:
        subprocess.run([c["vllm_python"], "-I", "-B", "-c", code, str(folder),
                        c.get("vllm_root") or ""],
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=60,
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("native vLLM API check failed, check version and tier support") from exc
