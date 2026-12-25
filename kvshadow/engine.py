"""Bounded, isolated vLLM compatibility checks. Never load vLLM in the agent."""
import hashlib
import inspect
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

from .hardware import require_tier
from .wire import parse


def fingerprint(root):
    """Use the same relative paths and file order as the captured engine checks."""
    root = root.resolve(strict=True)
    files = sorted(itertools.islice(root.rglob("*.py"), 4097))
    if not files or len(files) > 4096:
        raise ValueError("missing or oversized offload source tree")
    digest = hashlib.sha256()
    for path in files:
        if path.resolve() != path or not path.is_file():
            raise ValueError("invalid offload source file")
        digest.update(str(path.relative_to(root)).encode())
        digest.update(b"\0")
        part = hashlib.sha256()
        with path.open("rb") as source:
            while chunk := source.read(65536):
                part.update(chunk)
        digest.update(part.digest())
    return dict(source_files=len(files), source_sha256=digest.hexdigest())


def imported_tree(source=None):
    import vllm
    from vllm.v1.kv_offload import base

    package = Path(vllm.__file__).resolve().parent
    if source and package != Path(source) / "vllm":
        raise ValueError("unexpected vLLM package")
    root = package / "v1/kv_offload"
    if Path(base.__file__).resolve().parent != root or root.resolve() != root:
        raise ValueError("unexpected vLLM offload root")
    for name, mod in tuple(sys.modules.items()):
        if name.startswith("vllm.v1.kv_offload.") and getattr(mod, "__file__", None):
            if not Path(mod.__file__).resolve().is_relative_to(root):
                raise ValueError("mixed vLLM offload sources")
    return fingerprint(root)


def check_import(folder, backend):
    """Load the generated config's factories without creating a cache or a worker."""
    if backend == "arena":
        from .nvme.plugin import FileSystemTierManager, KVShadow

        if (not issubclass(KVShadow, FileSystemTierManager) or inspect.isabstract(KVShadow)
                or not callable(getattr(FileSystemTierManager, "_materialize_under_lock", None))):
            raise ValueError("incompatible arena")
        return None
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory

    cfg = parse((folder / "kv-transfer.json").read_bytes())["kv_connector_extra_config"]
    spec = OffloadingSpecFactory.get_spec_cls(cfg)
    if not inspect.isclass(spec) or inspect.isabstract(spec) or spec.__name__ != cfg["spec_name"]:
        raise ValueError("incompatible spec")
    if cfg.get("fs_backend") == "gds":
        from vllm.v1.kv_offload.fs.factory import FSWorkerFactory

        FSWorkerFactory.get_worker_cls(cfg)
    api = None
    for tier in cfg.get("secondary_tiers", []):
        from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory

        cls = SecondaryTierFactory.get_tier_class(tier)
        if not inspect.isclass(cls) or inspect.isabstract(cls):
            raise ValueError("incompatible tier")
        if tier["type"] == "AgentHints":
            if (tier.get("access_mode") != "read" or api is not None
                    or Path(inspect.getfile(cls)).resolve() != folder / "kvshadow/agent_tier.py"):
                raise ValueError("wrong hint module or mode")
            api = cls.check_api()
    return api


def child(folder, source, expected, backend, fd):
    """Use a separate descriptor because libraries can print during imports."""
    os.set_inheritable(fd, False)
    require_tier()
    if backend == "readback":
        from .readback import verify

        result = verify(expected, scratch=Path(os.environ["TMPDIR"]), source=source)
    else:
        info = imported_tree(source)
        if expected and expected != info["source_sha256"]:
            raise ValueError("offload source mismatch")
        api = check_import(Path(folder), backend)
        result = dict(schema="kv-shadow.import.v1", backend=backend, api=api, **info)
        if info != imported_tree(source):
            raise ValueError("offload source changed during verification")
    raw = json.dumps(result, allow_nan=False).encode()
    if len(raw) > 1024 or os.write(fd, raw) != len(raw):
        raise ValueError("invalid engine receipt")


def validate(result, expected, backend, hints):
    if (not isinstance(result, dict) or type(result.get("source_files")) is not int
            or not 1 <= result["source_files"] <= 4096
            or not isinstance(result.get("source_sha256"), str)
            or not re.fullmatch("[a-f0-9]{64}", result["source_sha256"])
            or expected is not None and result["source_sha256"] != expected):
        raise ValueError("invalid engine identity")
    if backend == "readback":
        fields = dict(schema="kv-shadow.readback.v1", source="synthetic", tp_metadata=8,
                      gpu_inference=False, plugin_in_target_process=True, nvme_measured=False,
                      api="claim", groups=5, restored_bytes=20480, initially_empty=True,
                      byte_exact=True, miss_rejected=True, pending_to_ready=True, pending_work=False)
        if any(not isinstance(result.get(k), str) or not re.fullmatch(r"[\w.+-]{1,96}", result[k])
               for k in ("python", "version")):
            raise ValueError("invalid engine version")
        fields.update(python=result["python"], version=result["version"])
    else:
        if result.get("api") not in (("claim", "lookup") if hints else (None,)):
            raise ValueError("unexpected hint protocol")
        fields = dict(schema="kv-shadow.import.v1", backend=backend, api=result.get("api"))
    fields.update(source_files=result["source_files"], source_sha256=result["source_sha256"])
    if result != fields or any(type(result[k]) is not type(v) for k, v in fields.items()):
        raise ValueError("incomplete engine receipt")
    return fields


def run_check(folder, interpreter, source, expected, backend, hints=False):
    require_tier()
    if backend == "readback" or expected is not None:
        if not isinstance(expected, str) or not re.fullmatch("[a-f0-9]{64}", expected):
            raise ValueError("expected offload SHA-256 required")
    if not Path(interpreter).is_absolute() or (source and not Path(source).is_absolute()):
        raise ValueError("absolute interpreter and source paths required")
    if source and (Path(source).resolve() != Path(source)
                   or not (Path(source) / "vllm/__init__.py").is_file()):
        raise ValueError("invalid vLLM source root")
    code = """
import sys
from pathlib import Path
folder, source, expected, backend, fd = sys.argv[1:]
if source:
    sys.path.insert(0,source)
sys.path.insert(0,folder)
from kvshadow.engine import child
actual = Path(sys.modules["kvshadow.engine"].__file__).resolve()
if actual != Path(folder).resolve() / "kvshadow/engine.py":
    raise RuntimeError("wrong engine check module")
child(folder, source, expected, backend, int(fd))
"""
    rx, tx = os.pipe()
    try:
        os.set_blocking(rx, False)
        os.set_blocking(tx, False)
        # Keep the directory under the supervisor's lifetime even if the
        # engine times out or exits before its own cleanup can run.
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        staging = (tempfile.TemporaryDirectory(dir="/tmp", prefix="kvr-")
                   if backend == "readback" else nullcontext())
        with staging as tmp:
            if tmp:
                env["TMPDIR"] = tmp
            subprocess.run([interpreter, "-I", "-B", "-c", code, str(folder), str(source or ""),
                            expected or "", backend, str(tx)], pass_fds=(tx,), timeout=90, check=True,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, env=env)
            return validate(parse(os.read(rx, 1025)), expected, backend, hints)
    except (OSError, TypeError, ValueError, RecursionError, subprocess.SubprocessError):
        raise ValueError("vLLM check failed, verify dependencies, offload source and API") from None
    finally:
        os.close(rx)
        os.close(tx)
