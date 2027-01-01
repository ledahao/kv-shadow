"""Bounded, isolated vLLM compatibility checks. Never load vLLM in the agent."""
import hashlib
import inspect
import itertools
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

from .hardware import require_tier
from .wire import parse


def probe_identity():
    """Bind readback to the same packaged probe and its local dependencies."""
    folder = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in ("__init__", "agent_tier", "engine", "hardware", "hints", "layout",
                 "native", "readback", "wire"):
        path = folder / (name + ".py")
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("unexpected readback probe path")
        digest.update(path.name.encode("ascii") + b"\0")
        with path.open("rb") as f:
            digest.update(hashlib.file_digest(f, "sha256").digest())
    # vLLM imports the adapter through this separate package. Its search
    # path is part of the probe, even when the target module is unchanged.
    entry = folder.parent / "kvshadow_hint/__init__.py"
    if entry.resolve(strict=True) != entry or not entry.is_file():
        raise ValueError("unexpected plugin entry path")
    digest.update(b"kvshadow_hint/__init__.py\0")
    with entry.open("rb") as f:
        digest.update(hashlib.file_digest(f, "sha256").digest())
    return digest.hexdigest()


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
    if backend in ("seed", "readback"):
        from .readback import phase

        probe = probe_identity()
        result = phase(expected, scratch=Path(os.environ["TMPDIR"]), source=source,
                       write=backend == "seed", fixture_id=os.environ["KV_SHADOW_FIXTURE_ID"])
        if probe_identity() != probe:
            raise ValueError("readback probe changed")
        result["probe_bundle_sha256"] = probe
    else:
        info = imported_tree(source)
        if expected and expected != info["source_sha256"]:
            raise ValueError("offload source mismatch")
        api = check_import(Path(folder), backend)
        result = dict(schema="kv-shadow.import.v1", backend=backend, api=api, **info)
        if info != imported_tree(source):
            raise ValueError("offload source changed during verification")
    raw = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
    if len(raw) > 1024 or os.write(fd, raw) != len(raw):
        raise ValueError("invalid engine receipt")


def readback_contract():
    """Shared behavioral assertions. Source and target envelopes stay distinct."""
    return dict(source="synthetic", tp_metadata=8, gpu_inference=False, nvme_measured=False,
                api="claim", groups=5, restored_bytes=20480, continuation_bytes=20480,
                window_bytes=20480, window_chunks=14, initially_empty=True,
                foreground_host_chunks=14, cancel_released=True, load_released=True,
                shared_chunks=9, peer_cancel_isolated=True,
                peer_load_orders=2, peer_cancel_orders=2, shared_slots_stable=True,
                post_release_chunks=15, plan_steps=2, byte_exact=True, miss_rejected=True,
                pending_to_ready=True, pending_work=False)


def validate(result, expected, backend, hints):
    if (not isinstance(result, dict) or type(result.get("source_files")) is not int
            or not 1 <= result["source_files"] <= 4096
            or not isinstance(result.get("source_sha256"), str)
            or not re.fullmatch("[a-f0-9]{64}", result["source_sha256"])
            or expected is not None and result["source_sha256"] != expected):
        raise ValueError("invalid engine identity")
    if backend in ("seed", "readback"):
        fields = dict(schema="kv-shadow.seed.v1")
        if backend == "readback":
            fields = dict(schema="kv-shadow.readback.v1", plugin_in_target_process=True,
                          **readback_contract())
        if any(not isinstance(result.get(k), str) or not re.fullmatch(r"[\w.+-]{1,96}", result[k])
               for k in ("python", "version")):
            raise ValueError("invalid engine version")
        fields.update(python=result["python"], version=result["version"],
                      probe_bundle_sha256=probe_identity())
    else:
        if result.get("api") not in (("claim", "lookup") if hints else (None,)):
            raise ValueError("unexpected hint protocol")
        fields = dict(schema="kv-shadow.import.v1", backend=backend, api=result.get("api"))
    fields.update(source_files=result["source_files"], source_sha256=result["source_sha256"])
    if result != fields or any(type(result[k]) is not type(v) for k, v in fields.items()):
        raise ValueError("incomplete engine receipt")
    return fields


def native_reference(path, expected):
    """Compare with a trusted, native-only five-group trace, never a plugin receipt."""
    from .nexus import read

    return native_fields(read(path), expected)


def native_fields(data, expected):
    required = dict(schema="kv-shadow.native-check.v1", source="synthetic",
                    source_sha256=expected, live_tree_matches_test=True, backend="vllm-native-fs",
                    cpu_pool_mib=4, tp_metadata=8, groups=5, chunk_bytes=4096, byte_exact=5,
                    restored_bytes=20480, initial_primary="MISS", absent_key="MISS",
                    lookup=["RETRY", "HIT_PENDING", "HIT"],
                    claim=dict(pending=5, landing=5, missing=0, rejected=0),
                    pending_work=False, requests_left=0, jobs_left=0,
                    plugin_in_target_process=False, gpu_inference=False, nvme_measured=False)
    if (not isinstance(data, dict) or type(data.get("source_files")) is not int
            or not 1 <= data["source_files"] <= 4096
            or any(not isinstance(data.get(k), str) or not re.fullmatch(r"[\w.+-]{1,96}", data[k])
                   for k in ("python", "vllm"))
            or json.dumps({k: data.get(k) for k in required}, sort_keys=True) !=
            json.dumps(required, sort_keys=True)):
        raise ValueError("incompatible native readback reference")
    return dict(version=data["vllm"], python=data["python"], source_files=data["source_files"],
                source_sha256=expected)


def verify_receipt(raw, reference, expected):
    """Check trusted CLI evidence offline. This cannot authenticate its origin."""
    if not isinstance(expected, str) or not re.fullmatch("[a-f0-9]{64}", expected):
        raise ValueError("expected offload SHA-256 required")
    if len(raw) > 4096:
        raise ValueError("oversize readback receipt")
    result = parse(raw)
    if (not isinstance(result, dict) or result.pop("ok", None) is not True
            or result.pop("action", None) != "readback"):
        raise ValueError("expected successful readback CLI receipt")
    checked = validate(result, expected, "readback", False)
    target = native_reference(reference, expected)
    if any(checked[k] != v for k, v in target.items()):
        raise ValueError("reader differs from reference")
    return dict(schema="kv-shadow.readback-comparison.v1", source="synthetic",
                matches_reference=True, engine_executed=False, origin_verified=False,
                gpu_inference=False, nvme_measured=False,
                probe_bundle_sha256=checked["probe_bundle_sha256"], **target)


@contextmanager
def scratch():
    """Only clean up the directory this invocation created, including on timeout."""
    path = Path(tempfile.mkdtemp(dir="/tmp", prefix="kvr-")).resolve(strict=True)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        def check():
            if not os.path.samestat(path.lstat(), os.fstat(fd)):
                raise ValueError("replaced readback scratch")
        try:
            yield str(path), check
        finally:
            check()
            shutil.rmtree(path)
    finally:
        os.close(fd)


def check_files(tmp):
    """Track the small private fixture across reader startup and shutdown."""
    root = Path(tmp).resolve() / "fixture" / "cache" / ("a"*64)
    if root.resolve(strict=True) != root:
        raise ValueError("redirected file tier")
    total = 0
    manifest = {}
    for path in root.rglob("*"):
        st = path.lstat()
        if stat.S_ISDIR(st.st_mode):
            continue
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise ValueError("unexpected cache file")
        if len(manifest) >= 4096:
            raise ValueError("unexpected file count")
        manifest[path.relative_to(root)] = (st.st_dev, st.st_ino, st.st_size,
                                            st.st_mtime_ns, st.st_ctime_ns)
        total += st.st_size
    if total < 61440:
        raise ValueError("missing file-tier data")
    return manifest


def run_check(folder, interpreter, source, expected, backend, hints=False, *, reference=None):
    require_tier()
    if backend == "seed":
        raise ValueError("seed is an internal readback phase")
    if reference is not None and backend != "readback":
        raise ValueError("native reference requires readback")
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

    def invoke(mode):
        rx, tx = os.pipe()
        try:
            os.set_blocking(rx, False)
            os.set_blocking(tx, False)
            # -B prevents writes, but CPython may still read stale timestamp
            # caches from the engine tree. Give each child a fresh cache
            # namespace so imported source agrees with the measured files.
            prefix = "/tmp/kvr-pyc-" + secrets.token_hex(16)
            subprocess.run([interpreter, "-I", "-B", "-X", "pycache_prefix=" + prefix,
                            "-c", code, str(folder), str(source or ""),
                            expected or "", mode, str(tx)], pass_fds=(tx,), check=True,
                           timeout=max(0, deadline - time.monotonic()), stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
            return validate(parse(os.read(rx, 1025)), expected, mode, hints)
        finally:
            os.close(rx)
            os.close(tx)

    target = native_reference(reference, expected) if reference is not None else None
    try:
        # Keep the directory under the supervisor's lifetime even if the
        # engine times out or exits before its own cleanup can run.
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        context = scratch() if backend == "readback" else nullcontext()
        with context as staging:
            deadline = time.monotonic() + 90
            if staging:
                tmp, check = staging
                env["TMPDIR"] = tmp
                env["KV_SHADOW_FIXTURE_ID"] = secrets.token_hex(16)
                written = invoke("seed")
                check()
                if target and any(written[k] != v for k, v in target.items()):
                    raise ValueError("writer differs from reference")
                manifest = check_files(tmp)
            result = invoke(backend)
            if staging:
                check()
                if manifest != check_files(tmp):
                    raise ValueError("file tier changed during native readback")
                fields = ("version", "python", "source_files", "source_sha256", "probe_bundle_sha256")
                if any(written[k] != result[k] for k in fields):
                    raise ValueError("writer and reader differ")
            return result
    except (OSError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError):
        raise ValueError("vLLM check failed, verify dependencies, offload source and API") from None
