"""KV Shadow user-local lifecycle. The CLI never starts or edits an inference engine."""
import argparse
import contextlib
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import tempfile

BASE = Path(__file__).resolve().parent
MARK = ".kv-shadow.json"
RECEIPTS = ".kv-shadow-outputs.json"
VERSION = "1.3.35"
SCHEMA = "kv-shadow.install.v1"
RUN_FILES = {"shadow.db", "nexus.json", "summary.json", "summary.md", "feed.json"}
CACHE_FILES = {"arena", "index.sqlite", "index.sqlite-shm", "index.sqlite-wal",
               "index.sqlite-journal", "io.jsonl"}
ENTRY = ("manage.py", "kv-shadow", "install.sh", "uninstall.sh", "unstall.sh")
# Explicit release inventory. A missing plugin must not shrink the expected payload.
MODULES = """
__init__ advice agent agent_sink agent_tier benefit blocks capacity capture catalog cold cold_ab comparison
control engine hints native layout local readback source_check wire
connector cost decision fast fleet_feed front hardware live long_ab metrics nexus node p0 plan_watch
pool publish replay reporting route shadow tier v2 verify_vllm vllm_events
nvme/__init__ nvme/arena nvme/loader nvme/plugin nvme/shadow_resources
""".split()
EXTRAS = ("bench/acceptance.py", "bench/control.py", "docs/validation/native-109.json",
          "docs/validation/offload-source-109-1.3.30.json",
          "examples/demo.py", "docs/install.md", "docs/control.md", "examples/control.json.in",
          "examples/kv-tier.json.in", "examples/nexus-asset.example.json.in")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def payload(base):
    files = [base / f for f in ENTRY]
    files.append(base / "kvshadow_hint/__init__.py")
    files.extend(base / "kvshadow" / (m + ".py") for m in MODULES)
    files.extend(base / "kvshadow" / f for f in ("prefix.cc", "nvme/reader.c", "wire_scan.c"))
    files.extend(base / "examples" / f for f in ("synthetic.txt", "workspace.txt"))
    for p in sorted(files):
        require(p.is_file() and p.resolve() == p, f"invalid package file {p.name}")
        yield p.relative_to(base)


def verify_release(base):
    src = {str(rel): sha(base / rel) for rel in payload(base)}
    manifest = base / "SHA256SUMS"
    require(manifest.is_file() or (base / "tools/package_release.py").is_file()
            or (base / MARK).is_file(), "missing release manifest")
    if os.path.lexists(manifest):
        require(manifest.is_file() and not manifest.is_symlink(), "invalid release manifest")
        expected = src.copy()
        for name in EXTRAS:
            file = base / name
            require(file.is_file() and file.resolve() == file, f"invalid package file {name}")
            expected[name] = sha(file)
        lines = manifest.read_text().splitlines()
        require(sorted(lines) == sorted(f"{v}  {k}" for k, v in expected.items()),
                "release checksum mismatch")
    return src


def metadata(root):
    from kvshadow.wire import parse

    require(not root.is_symlink() and root.is_dir() and not root.is_mount(),
            "not a private installation directory")
    st = root.stat()
    require(st.st_uid == os.getuid() and not st.st_mode & 0o077, "unsafe owner or mode")
    mark = root / MARK
    require(mark.is_file() and not mark.is_symlink() and not mark.is_mount()
            and mark.stat().st_uid == os.getuid() and mark.stat().st_nlink == 1,
            "unmanaged directory, refusing")
    d = parse(mark.read_bytes())
    require(isinstance(d, dict) and d.get("schema") == SCHEMA and d["prefix"] == str(root)
            and [st.st_dev, st.st_ino] == d["identity"]
            and all(type(v) is int for v in d["identity"])
            and type(d["uid"]) is int and d["uid"] == os.getuid(),
            "installation identity mismatch")
    # Keep the v1 envelope closed. Older releases omit engine_check,
    # tracks_outputs or cache_files. A foreign note must survive teardown.
    required = {"schema", "prefix", "version", "uid", "source", "config", "identity",
                "private_runtime", "native", "created_dirs", "state", "files"}
    optional = {"engine_check", "tracks_outputs"}
    state = {"run"}
    if d["config"]["disk_mib"]:
        required.add("arena")
        optional.add("cache_files")
        state.add("cache")
    require(required <= d.keys() <= required | optional
            and type(d["private_runtime"]) is bool and d.get("tracks_outputs", True) is True
            and isinstance(d["state"], dict) and d["state"].keys() == state,
            "unexpected installation metadata")
    identities = list(d["state"].values())
    if "arena" in required:
        identities.append(d["arena"])
        if "cache_files" in d:
            require(isinstance(d["cache_files"], dict)
                    and d["cache_files"].keys() == {"index.sqlite", "io.jsonl"},
                    "unexpected cache inventory")
            identities.extend(d["cache_files"].values())
    require(all(isinstance(item, list) and len(item) == 2
                and all(type(x) is int for x in item) for item in identities),
            "invalid installation file identity")
    return d


def module_cache(path):
    """Recognize CPython cache headers without loading or executing bytecode."""
    match = re.fullmatch(r"(\w+)\.cpython-(3\d{2}t?)(?:\.opt-[12])?\.pyc", path.name)
    if (not match or path.parent.name != "__pycache__" or path.is_symlink()
            or not path.is_file() or path.is_mount()):
        return False
    source = path.parent.parent / (match[1] + ".py")
    if not source.is_file() or source.is_symlink():
        return False
    info = path.stat()
    if info.st_uid != os.getuid() or info.st_nlink != 1 or not 32 < info.st_size <= 16 << 20:
        return False
    with path.open("rb") as f:
        header = f.read(17)
    # The engine and the launcher can use different CPython versions.
    # Cross-version timestamp headers have the same source metadata layout.
    if (header[2:4] != b"\r\n" or header[16:] not in (b"c", b"\xe3")
            or ("cpython-" + match[2] == sys.implementation.cache_tag
                and header[:4] != importlib.util.MAGIC_NUMBER)):
        return False
    flags = int.from_bytes(header[4:8], "little")
    if flags == 0:
        st = source.stat()
        return (int.from_bytes(header[8:12], "little") == int(st.st_mtime) & 0xffffffff
                and int.from_bytes(header[12:16], "little") == st.st_size)
    return (flags in (1, 3) and header[:4] == importlib.util.MAGIC_NUMBER
            and header[8:16] == importlib.util.source_hash(source.read_bytes()))


def inventory(root, *, skip_runtime=False):
    """Compare all paths without following aliases. Hash program files, never hash the arena."""
    result = {}
    for here, dirs, files in os.walk(root, onerror=raise_walk):
        if Path(here) == root:
            dirs[:] = [name for name in dirs if name not in ("run", "cache")]
            if skip_runtime:
                runtime = root / "python"
                require(runtime.is_dir() and not runtime.is_symlink() and not runtime.is_mount(),
                        "unexpected private runtime directory")
                dirs.remove("python")
                result["python"] = "dir"
        for name in dirs + files:
            p = Path(here) / name
            rel = p.relative_to(root)
            if rel.as_posix() in (MARK, RECEIPTS):
                continue
            if rel.parts[0] in ("kvshadow", "kvshadow_hint") and "__pycache__" in rel.parts:
                if p.is_dir() and not p.is_symlink() and not p.is_mount() and p.name == "__pycache__":
                    continue
                require(module_cache(p), f"unexpected bytecode file {rel}")
                continue
            if p.is_symlink():
                require(rel.parts[0] == "python" and p.resolve().is_relative_to(root / "python"),
                        f"unexpected link {rel}")
                record = "link:" + os.readlink(p)
            elif p.is_dir():
                require(not p.is_mount(), f"nested mount {rel}")
                record = "dir"
            else:
                require(p.is_file(), f"unexpected object {rel}")
                record = sha(p)
            result[str(rel)] = record
    return result


def raise_walk(err):
    raise err


def validate(root, d, *, full=True):
    check_inventory(root, d, skip_runtime=not full and d["private_runtime"])
    check_state(root, d)


def check_inventory(root, d, *, skip_runtime=False):
    actual = inventory(root, skip_runtime=skip_runtime)
    expected = d["files"]
    if skip_runtime:
        expected = {k: v for k, v in expected.items() if not k.startswith("python/")}
    if actual != expected:
        mismatches = sorted(k for k in actual.keys() | expected.keys()
                            if actual.get(k) != expected.get(k))
        raise ValueError("unexpected, missing or changed files: " + ", ".join(mismatches[:5]))


def output_stamp(p):
    # Do not stream a potentially large SQLite database through SHA on every poll.
    st = p.stat()
    stamp = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    if p.name != "shadow.db":
        stamp.append(sha(p))
    return stamp


def output_names(config):
    allowed = set(RUN_FILES) if config["log"] else set()
    if config["log"] and config.get("kv_policy") == "native_nvme_only":
        allowed.add("cold.json")
    if not config["asset"]:
        allowed.discard("feed.json")
    if config["port"]:
        allowed.add(f'live-{config["port"]}.json')
    return allowed


def valid_receipt(name, stamp):
    database = name == "shadow.db"
    return (isinstance(stamp, list) and len(stamp) == (5 if database else 6)
            and all(type(v) is int for v in stamp[:5])
            and (database or isinstance(stamp[5], str) and re.fullmatch("[a-f0-9]{64}", stamp[5])))


def read_receipts(root, d):
    from kvshadow.wire import parse

    if not d.get("tracks_outputs"):
        require(not os.path.lexists(root / RECEIPTS), "unmanaged receipt file")
        return {}
    path = root / RECEIPTS
    require(path.is_file() and not path.is_symlink() and not path.is_mount()
            and path.stat().st_nlink == 1 and path.stat().st_uid == os.getuid()
            and path.stat().st_size < 8192, "missing or invalid output receipts")
    records = parse(path.read_bytes())
    require(isinstance(records, dict) and records.keys() == {"instance", "files"}
            and records["instance"] == d["identity"]
            and all(type(v) is int for v in records["instance"])
            and isinstance(records.get("files"), dict)
            and records["files"].keys() <= output_names(d["config"])
            and all(valid_receipt(name, stamp) for name, stamp in records["files"].items()),
            "inconsistent output receipts")
    return records["files"]


def check_receipts(root, d, before, owner):
    require(identity(root / RECEIPTS) == owner and read_receipts(root, d) == before,
            "output receipts changed during sample")


def save_receipts(root, d, before, owner, files):
    # Never infer ownership by enumerating public filenames after a poll.
    check_receipts(root, d, before, owner)
    if files != before:
        with tempfile.NamedTemporaryFile(dir=root, mode="w", delete=False) as f:
            stage = Path(f.name)
            saved = os.fstat(f.fileno())

            def owned(path):
                current = path.lstat()
                return (os.path.samestat(saved, current) and current.st_nlink == 1
                        and current.st_ctime_ns == saved.st_ctime_ns and current.st_size == saved.st_size)

            try:
                json.dump(dict(instance=d["identity"], files=files), f, sort_keys=True)
                f.flush()
                saved = os.fstat(f.fileno())
                os.fsync(f.fileno())
                check_receipts(root, d, before, owner)
                require(owned(stage), "changed receipt staging file")
                os.replace(stage, root / RECEIPTS)
                stage = None
                saved = os.fstat(f.fileno())
                require(owned(root / RECEIPTS), "changed receipt publication")
            finally:
                if stage is not None:
                    with contextlib.suppress(FileNotFoundError):
                        if owned(stage):
                            stage.unlink()


def check_state(root, d):
    outputs = read_receipts(root, d)
    for name, allowed in (("run", RUN_FILES), ("cache", CACHE_FILES)):
        folder = root / name
        if name == "cache" and not d["config"]["disk_mib"]:
            require(not os.path.lexists(folder), "foreign cache directory")
            continue
        require(folder.is_dir() and not folder.is_symlink() and not folder.is_mount()
                and [folder.stat().st_dev, folder.stat().st_ino] == d["state"][name],
                f"replaced {name} directory")
        if name == "run":
            allowed = output_names(d["config"])
        for p in folder.iterdir():
            require(p.name in allowed and p.is_file() and not p.is_symlink() and not p.is_mount()
                    and p.stat().st_nlink == 1 and p.stat().st_uid == os.getuid(),
                    f"unmanaged {name} entry {p.name}")
            if name == "run":
                require(outputs.get(p.name) == output_stamp(p),
                        f"untracked or modified report {p.name}, move it outside the prefix")
            elif p.name in ("index.sqlite", "io.jsonl"):
                require(d.get("cache_files", {}).get(p.name) == identity(p),
                        f"replaced cache file {p.name}")
    if d["config"]["disk_mib"]:
        arena = root / "cache/arena"
        require(arena.stat().st_size == d["config"]["disk_mib"] << 20
                and [arena.stat().st_dev, arena.stat().st_ino] == d["arena"],
                "arena missing, replaced or resized")


def config(args):
    from kvshadow.hardware import NATIVE_ONLY, detect, require_tier, restricted
    from kvshadow.native import private_dir
    from kvshadow.nexus import ASSETS, read

    require(args.port is None or 1 <= args.port <= 65535, "invalid metrics port")
    require(15 <= args.interval <= 300, "interval must be 15..300 seconds")
    require(not args.systemd or args.port or args.log, "timer requires --port or --log")
    require(not args.asset or args.log, "Nexus feed needs --log and --asset")
    log = str(args.log.resolve(strict=True)) if args.log else None
    if log:
        require(Path(log).is_file() and os.access(log, os.R_OK), "invalid input log")
        require(not log.lower().endswith(".spill"), "use --spill-file for spill metadata, not --log")
    asset = None
    if args.asset:
        a = read(args.asset)
        require(isinstance(a, dict) and set(a) == set(ASSETS) and all(isinstance(v, str) and
                re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", v) for v in a.values()), "invalid asset")
        asset = a
    manifest = read(args.manifest) if args.manifest else {}
    require(isinstance(manifest, dict), "invalid manifest")
    hardware = detect(args.hardware, (asset or {}).get("hardware_profile"),
                      manifest.get("hardware_profile"), manifest.get("hardware"))
    policy = NATIVE_ONLY if restricted(hardware) else "observe"
    if args.group_hour is not None or args.currency is not None:
        require(args.group_hour and 0 < args.group_hour < math.inf
                and re.fullmatch("[A-Z]{3}", args.currency or "") and (log or args.port),
                "pricing needs an input, positive --group-hour and three-letter --currency")
    backend = args.backend
    if backend == "auto":
        # Retain the original explicit arena budget contract for 1.0 clients.
        backend = ("fs" if args.cache_root else "arena" if args.disk_mib else
                   "cpu" if args.cpu_mib else "observe")
    if (backend != "observe" or args.manifest or args.cpu_mib or args.disk_mib
            or args.vllm_python or args.agent_dir or args.cache_root or args.cache_decode):
        require_tier(hardware)
    require(not args.cache_decode or backend in ("cpu", "fs", "gds"), "invalid decode backend")
    require(not args.agent_dir or backend == "fs", "Agent hints require native fs")
    require(not args.cache_root or backend in ("fs", "gds"), "unexpected --cache-root")
    require(not args.disk_mib or backend == "arena", "native storage uses an external quota")
    require(not args.gds_verified or backend == "gds", "unexpected --gds-verified")
    require(backend != "gds" or args.gds_verified, "GDS needs verified device and filesystem")
    cache_root = agent_dir = None
    if backend in ("fs", "gds"):
        require(args.cache_root, "native filesystem needs --cache-root")
        cache_root = str(private_dir(args.cache_root))
        if args.agent_dir:
            require(args.vllm_python, "Agent hints require --vllm-python API validation")
            agent_dir = str(private_dir(args.agent_dir))
            require(not Path(agent_dir).is_relative_to(cache_root)
                    and not Path(cache_root).is_relative_to(agent_dir), "use separate directories")
    spill = None
    if args.spill_file:
        require(log and policy == NATIVE_ONLY, "--spill-file needs native NVMe mode and --log")
        require(not args.spill_file.is_symlink() and args.spill_file.is_file(),
                "expected a regular native spill file")
        spill = str(args.spill_file.resolve(strict=True))
        require(not Path(spill).samefile(log), "spill file cannot be the input log")
    if restricted(hardware):
        require(args.native != "required", "native NVMe observation does not build tier libraries")
        require(args.wire_scan != "required", "native NVMe observation skips optional compilation")
    ns = None
    if backend != "observe" or args.manifest or args.cpu_mib:
        from kvshadow.nvme.shadow_resources import namespace
        require(sys.platform == "linux" and args.manifest and backend != "observe",
                "tier needs Linux, --manifest and an offloading backend")
        require((args.cpu_mib == 0 if backend == "gds" else args.cpu_mib > 0)
                and (backend != "arena" or args.disk_mib > 0), "invalid tier budget")
        require(all(isinstance(manifest.get(k), str)
                and manifest[k].strip() for k in
                ("tenant", "weights", "engine", "dtype", "tokenizer", "template")),
                "nonempty tenant, weights, engine, dtype, tokenizer and template required")
        parallel = manifest.get("parallel")
        require(isinstance(parallel, dict) and type(parallel.get("tp")) is int
                and parallel["tp"] > 0 and all(type(parallel.get(k)) is int and parallel[k] == 1
                                               for k in ("pp", "dp"))
                and isinstance(manifest.get("layout"), dict) and manifest["layout"],
                "requires one replica and an explicit KV layout")
        ns = namespace(**manifest)
        policy = "vllm_cpu_nvme" if backend == "arena" else "vllm_native_" + backend
        if cache_root:
            path = Path(cache_root) / ns
            require(not os.path.lexists(path) or private_dir(path), "invalid cache namespace")
    require(not args.vllm_python or ns, "--vllm-python requires a tier")
    if args.vllm_sha256 is not None:
        require(args.vllm_python and re.fullmatch("[0-9a-f]{64}", args.vllm_sha256),
                "--vllm-sha256 requires an interpreter and offload source digest")
    if args.vllm_root:
        root = args.vllm_root
        require(args.vllm_python and backend in ("cpu", "fs", "gds")
                and root.is_absolute() and root.resolve() == root
                and (root/"vllm"/"__init__.py").is_file()
                and (root/"vllm").resolve() == root/"vllm",
                "--vllm-root requires an absolute source root and native --vllm-python")
    return dict(port=args.port, log=log, interval=args.interval, systemd=args.systemd,
                hardware=hardware, kv_policy=policy, spill_file=spill,
                wire_scan="off" if restricted(hardware) else args.wire_scan,
                asset=asset, native="off" if args.native == "auto" and backend != "arena" else args.native,
                backend=backend, cache_root=cache_root, agent_dir=agent_dir,
                vllm_sha256=args.vllm_sha256,
                vllm_root=str(args.vllm_root) if args.vllm_root else None,
                group_hour=args.group_hour, currency=args.currency, decode=args.cache_decode,
                generation=ns, cpu_mib=args.cpu_mib,
                disk_mib=args.disk_mib, vllm_python=str(args.vllm_python.absolute())
                if args.vllm_python else None)


def reserve_check(parent, c, private):
    from kvshadow.native import resources
    budget = resources(c)
    require(budget["storage_ok"] is not False, "native cache filesystem under pressure")
    space = shutil.disk_usage(parent)
    floor = min(256 << 30, space.total // 32) if c["disk_mib"] else 0
    need = (c["disk_mib"] + (256 if private else 8)) << 20
    require(space.free >= need + floor, "not enough disk after free-space reserve")
    if c["cpu_mib"]:
        ram = budget["available_bytes"]
        require(ram is not None and c["cpu_mib"] << 20 <= ram // 2,
                "CPU staging exceeds half of available RAM or headroom unknown")
    return dict(free_bytes=space.free, minimum_free_bytes=need + floor, resources=budget)


def compile_library(stage, target, command, timeout, verify):
    """Verify a private output, then publish without replacing any path."""
    require(target.parent.resolve(strict=True) == target.parent and not os.path.lexists(target),
            "unexpected compiler destination")
    parent = identity(target.parent)
    work = Path(tempfile.mkdtemp(dir=stage, prefix=".kv-build-"))
    original = identity(work)
    candidate = work / target.name
    stamp = None

    def check_work():
        require(work.resolve(strict=True) == work and not work.is_mount()
                and identity(work) == original, "compiler directory changed")

    try:
        try:
            subprocess.run([*command, "-o", str(candidate)], cwd=stage, check=True,
                           timeout=timeout, stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        finally:
            check_work()
            if os.path.lexists(candidate):
                st = candidate.lstat()
                require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and not candidate.is_mount(),
                        "unexpected compiler output")
                stamp = st.st_dev, st.st_ino, st.st_ctime_ns
        require(stamp is not None, "missing compiler output")
        verify(candidate)
        check_work()
        require(file_stamp(candidate) == stamp and target.parent.resolve(strict=True) == target.parent
                and identity(target.parent) == parent, "compiler paths changed during verification")
        os.link(candidate, target, follow_symlinks=False)
        # Linking advances ctime. Do not clean up a substituted inode.
        linked = file_stamp(candidate)
        require(linked[:2] == stamp[:2] and file_stamp(target) == linked,
                "compiler output changed during publication")
        stamp = linked
    finally:
        check_work()
        if stamp is not None and file_stamp(candidate) == stamp:
            candidate.unlink()
        work.rmdir()  # Unknown files keep the stage for inspection.


def build_scanner(stage, mode):
    """Build the optional controller-only C11 scanner. No engine or crypto ABI."""
    if mode == "off":
        return []
    target = stage / "kvshadow/wire_scan.so"
    try:
        from kvshadow.wire import load_scanner
        require(sys.platform in ("linux", "darwin") and shutil.which("cc"), "C11 compiler missing")
        shared = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        compile_library(stage, target, ["cc", "-std=c11", "-O3", "-fPIC", shared,
                                       "kvshadow/wire_scan.c"], 30, load_scanner)
        return ["wire_scan"]
    except (OSError, AttributeError, ValueError, subprocess.SubprocessError) as exc:
        if mode == "required":
            raise ValueError("cannot build wire scanner, need Linux or macOS with C11 cc") from exc
        return []


def build(stage, mode):
    """Register each output before another required compiler can fail."""
    if mode == "off":
        return
    for name, compiler, opts, src, out in (
        ("prefix", "c++", ["-std=c++17"], "prefix.cc", "prefix.so"),
        ("reader", "cc", ["-std=c11", "-pthread"], "nvme/reader.c", "nvme/reader.so"),
    ):
        target = stage / "kvshadow" / out
        try:
            require(sys.platform == "linux" and shutil.which(compiler),
                    f"native {name} needs Linux and {compiler}")
            import ctypes
            symbol = "lookup" if name == "prefix" else "read_kv"
            compile_library(stage, target, [compiler, *opts, "-O3", "-fPIC", "-shared",
                                            "kvshadow/" + src, "-l:libcrypto.so.3"], 90,
                            lambda path: getattr(ctypes.CDLL(str(path)), symbol))
        except (OSError, AttributeError, ValueError, subprocess.SubprocessError) as exc:
            if mode == "required":
                raise ValueError(f"cannot build {name}, need Linux, {compiler} and libcrypto.so.3") from exc
        else:
            yield name


def run_module(root, py, module, args, cwd):
    code = ("import sys,runpy;sys.path.insert(0,sys.argv.pop(1));"
            "runpy.run_module('kvshadow.'+sys.argv.pop(1),run_name='__main__')")
    subprocess.run([py, "-I", "-B", "-S", "-c", code, str(root), module, *map(str, args)],
                   check=True, timeout=45, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)


def self_test(root, py):
    from kvshadow.nexus import read

    # P0 can exit normally with log_state=unavailable. Confirm the bundled
    # three-request log made it through SQLite and the Nexus projection.
    reports = {"shadow.db", "nexus.json", "summary.json", "summary.md"}
    created = {}
    with poll_stage(root, reports, created=created) as (tmp, check):
        run_module(root, py, "p0", ["--log", root / "examples/synthetic.txt", "--out", tmp], tmp)
        check()
        # A failed child never transfers ownership by filename alone.
        # Seal successful output before opening it for smoke validation.
        for name in reports:
            stamp = report_stamp(tmp / name)
            require(stamp is not None, "missing P0 smoke output")
            created[name] = stamp
        path = tmp / "nexus.json"
        require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1,
                "missing P0 smoke output")
        result = read(path)
        expected = dict(requests=3, hit_requests=1, input_tokens=32628, reused_tokens=10872)
        require(isinstance(result, dict) and result.get("schema") == "kv-shadow.metrics.v1"
                and result.get("log_state") == "current" and isinstance(result.get("records"), list)
                and len(result["records"]) == 1, "P0 smoke unavailable")
        record = result["records"][0]
        require(isinstance(record, dict) and record.get("variant") == "observed"
                and record.get("scope") == "engine_log" and isinstance(record.get("L1"), dict)
                and all(type(record["L1"].get(k)) is int and record["L1"][k] == value
                        for k, value in expected.items()), "P0 smoke totals differ")


def tier(stage, root, c, owned):
    from kvshadow.nvme.shadow_resources import workers
    cache = stage / "cache"
    cache.mkdir()
    owned[cache] = identity(cache)
    for name in ("index.sqlite", "io.jsonl"):
        with stage_file(cache / name, owned):
            pass
    with stage_file(cache / "arena", owned) as f:
        os.posix_fallocate(f.fileno(), 0, c["disk_mib"] << 20)
    # Use a disposable file on the target filesystem, never live KV.
    code = """
import os,sys,tempfile
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from kvshadow.nvme.arena import Arena
with tempfile.TemporaryDirectory(dir=sys.argv[1]) as tmp:
    with (Path(tmp)/"arena").open("xb") as f:
        os.posix_fallocate(f.fileno(),0,4096*32)
    a=Arena(tmp,4096,"dryrun")
    src=memoryview(os.urandom(4096*32))
    dst=memoryview(bytearray(len(src)))
    keys=[i.to_bytes(4,"big") for i in range(32)]
    assert a.transfer(keys,range(32),src,True)==32
    assert a.transfer(keys,range(32),dst,False)==32 and src==dst
    a.close()
"""
    subprocess.run([sys.executable, "-I", "-S", "-B", "-c", code, str(stage)],
                   check=True, timeout=30, stdin=subprocess.DEVNULL)
    threads = max(1, workers() // 2)
    manager = dict(type="KVShadow", module_path="kvshadow.nvme.plugin",
                   root_dir=str(root / "cache"), generation=c["generation"],
                   n_read_threads=threads, n_write_threads=threads)
    extra = dict(spec_name="TieringOffloadingSpec", cpu_bytes_to_use=c["cpu_mib"] << 20,
                 secondary_tiers=[manager])
    connector = dict(kv_connector="OffloadingConnector", kv_role="kv_both",
                     kv_connector_extra_config=extra)
    return connector


def timer_paths(root):
    unit = "kv-shadow-" + hashlib.sha256(os.fsencode(root)).hexdigest()[:12]
    folder = Path.home() / ".config/systemd/user"
    return [(folder / (unit + ".service"), root / "poll.service"),
            (folder / (unit + ".timer"), root / "poll.timer"),
            (folder / "timers.target.wants" / (unit + ".timer"), root / "poll.timer")]


def ctl(*args):
    return subprocess.run(["systemctl", "--user", *args], timeout=20, check=True,
                          stdout=subprocess.DEVNULL, stdin=subprocess.DEVNULL)


def check_timer(root, existing):
    require(sys.platform == "linux" and shutil.which("systemctl"), "user systemd required")
    require(re.fullmatch(r"/[a-zA-Z0-9_./-]+", str(root)), "unsupported unit path")
    ctl("show-environment")
    for link, target in timer_paths(root):
        require(link.parent.resolve() == link.parent, "linked systemd directory")
        if os.path.lexists(link):
            require(existing and link.is_symlink() and os.readlink(link) == str(target),
                    f"unmanaged unit {link.name}")
        elif existing:
            raise ValueError(f"missing managed unit {link.name}")


def timer_files(stage, root, c, owned):
    name = timer_paths(root)[0][0].name
    stage_text(stage / "poll.service", owned,
        "[Unit]\nDescription=KV Shadow read-only collector\n"
        "[Service]\nType=oneshot\nUMask=0077\nNoNewPrivileges=yes\nNice=15\n"
        "MemoryMax=128M\nCPUQuota=20%\nTimeoutStartSec=55\n"
        f"ExecStart={root}/kv-shadow sample\n")
    stage_text(stage / "poll.timer", owned,
        "[Unit]\nDescription=KV Shadow observation\n[Timer]\n"
        f"OnActiveSec=15s\nOnUnitInactiveSec={c['interval']}s\nAccuracySec=2s\nUnit={name}\n")


def missing_dirs(root):
    result = []
    p = timer_paths(root)[-1][0].parent
    while not p.exists() and p != Path.home():
        result.append(p)
        p = p.parent
    return result


def file_stamp(path):
    st = path.lstat()
    return st.st_dev, st.st_ino, st.st_ctime_ns


def unit_stamp(link, target):
    require(link.parent.resolve() == link.parent and link.is_symlink()
            and os.readlink(link) == str(target), "unit changed during timer shutdown")
    return file_stamp(link)


def unlink_units(root, created, owned):
    paths = timer_paths(root)
    # A stop callback may recreate even a link with the exact same text.
    # Check the whole set before removing the first link.
    require(all(unit_stamp(link, target) == owned[link] for link, target in paths),
            "unit changed during timer shutdown")
    for link, target in reversed(paths):
        require(unit_stamp(link, target) == owned[link], "unit changed during timer shutdown")
        link.unlink()
    for p in created:
        with contextlib.suppress(OSError):
            p.rmdir()


def enable(root, created, verify=None):
    paths = timer_paths(root)
    started = False
    made = []
    owned = {}

    def check_setup():
        if verify:
            verify()
        for link, target in paths:
            require(unit_stamp(link, target) == owned[link], "unit changed during timer setup")

    try:
        for p in reversed(created):
            require(p.parent.resolve() == p.parent, "linked systemd directory")
            p.mkdir(mode=0o700)
            made.append((p, p.lstat()))
        for link, target in paths:
            require(link.parent.resolve() == link.parent, "linked systemd directory")
            link.symlink_to(target)
            st = link.lstat()
            made.append((link, st))
            owned[link] = st.st_dev, st.st_ino, st.st_ctime_ns
        ctl("daemon-reload")
        check_setup()
        started = True
        ctl("start", paths[1][0].name)
        ctl("is-active", paths[1][0].name)
        check_setup()
    except BaseException:
        if started:
            with contextlib.suppress(Exception):
                ctl("stop", paths[1][0].name, paths[0][0].name)
        # A concurrent installer may have won mkdir or symlink even if its
        # target is identical. Never infer ownership from the planned paths.
        for path, owned in reversed(made):
            with contextlib.suppress(OSError):
                if path.parent.resolve() != path.parent or not os.path.samestat(owned, path.lstat()):
                    continue
                if stat.S_ISLNK(owned.st_mode):
                    if path.lstat().st_ctime_ns == owned.st_ctime_ns:
                        path.unlink()
                else:
                    path.rmdir()
        with contextlib.suppress(Exception):
            ctl("daemon-reload")
        raise


def lifecycle_stamp(root, d):
    return file_stamp(root / MARK), (file_stamp(root / RECEIPTS) if d.get("tracks_outputs") else None)


def verify_instance(root, d, original, phase):
    require(metadata(root) == d and lifecycle_stamp(root, d) == original,
            f"installation changed during {phase}")
    validate(root, d)


def verify_timer_install(root, d, original):
    verify_instance(root, d, original, "timer setup or rollback")


def disable(root, d, original):
    check_timer(root, True)
    paths = timer_paths(root)
    owned = {link: unit_stamp(link, target) for link, target in paths}
    require(lifecycle_stamp(root, d) == original, "installation changed before timer shutdown")
    ctl("stop", paths[1][0].name, paths[0][0].name)
    check_timer(root, True)
    require(metadata(root) == d and lifecycle_stamp(root, d) == original,
            "installation changed during timer shutdown")
    validate(root, d)
    allowed = [paths[2][0].parent, paths[0][0].parent,
               Path.home() / ".config/systemd", Path.home() / ".config"]
    unlink_units(root, [p for p in allowed if str(p) in d["created_dirs"]], owned)
    try:
        ctl("daemon-reload")
    except BaseException:
        # Never restart units referencing a modified or substituted installation.
        verify_timer_install(root, d, original)
        enable(root, missing_dirs(root), lambda: verify_timer_install(root, d, original))
        raise


def timer_attached(root):
    """A cancelled installation may have removed every unit before stopping cleanup."""
    paths = timer_paths(root)
    if any(os.path.lexists(link) for link, _ in paths):
        check_timer(root, True)
        return True
    check_timer(root, False)
    for link, _ in paths[:2]:
        state = subprocess.run(
            ["systemctl", "--user", "show", "--property=ActiveState", "--value", link.name],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, timeout=20, check=True)
        require(state.stdout.strip() == b"inactive", "missing timer links with unconfirmed state")
    check_timer(root, False)
    return False


def status(root, d):
    from kvshadow.native import resources
    c = d["config"]
    require(c["generation"] is None or re.fullmatch("[0-9a-f]{64}", c["generation"]),
            "invalid cache generation")
    return dict(installed=True, version=d["version"], native=d["native"],
                backend=c.get("backend"), generation=c["generation"], resources=resources(c),
                agent_hints=bool(c.get("agent_dir")), group_hour=c.get("group_hour"),
                currency=c.get("currency"),
                hardware=c.get("hardware"), kv_policy=c.get("kv_policy"),
                cold_report=str(root / "run/cold.json") if "cold.json" in output_names(c) else None,
                private_runtime=d["private_runtime"], cpu_mib=c["cpu_mib"],
                disk_mib=c["disk_mib"], timer=timer_paths(root)[1][0].name if c["systemd"] else None,
                connector=str(root / "kv-transfer.json") if c["generation"] else None,
                vllm_import_checked=bool(d.get("engine_check")), engine_check=d.get("engine_check"),
                feed=str(root / "run/feed.json")
                if c["asset"] else None, inference_modified=False)


def interpreter(root, d):
    if d["private_runtime"]:
        return root / "python/bin/python3"
    # The launcher already tried the recorded interpreter, then checked local
    # alternatives. Reusing its selection keeps child probes on the same runtime.
    return Path(sys.executable)


def report_stamp(path):
    if not os.path.lexists(path):
        return None
    require(path.is_file() and not path.is_symlink() and not path.is_mount()
            and path.stat().st_nlink == 1 and path.stat().st_uid == os.getuid(),
            f"unexpected output {path.name}")
    return output_stamp(path)


@contextlib.contextmanager
def poll_stage(run, reports, *, created):
    stage = Path(tempfile.mkdtemp(prefix=".kv-poll-", dir=run))
    fd = os.open(stage, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        def check():
            require(os.path.samestat(os.fstat(fd), stage.lstat()) and not stage.is_mount(),
                    "changed sample staging directory")

        try:
            check()
            yield stage, check
        finally:
            check()
            # Never recursively delete unexpected files in the staging area.
            for name in os.listdir(fd):
                if name in reports:
                    if name not in created or report_stamp(stage / name) != created[name]:
                        continue
                    st = os.stat(name, dir_fd=fd, follow_symlinks=False)
                    if stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_uid == os.getuid():
                        os.unlink(name, dir_fd=fd)
            check()
            require(not os.listdir(fd), "unexpected or changed sample staging files")
            stage.rmdir()
    finally:
        os.close(fd)


def sample(root, d):
    require(d.get("tracks_outputs") and d["version"] == VERSION,
            "use the matching installed version to sample")
    run = root / "run"
    marker = file_stamp(root / MARK)

    def same_installation():
        require(not root.is_symlink() and identity(root) == d["identity"]
                and file_stamp(root / MARK) == marker, "installation changed during sample")

    same_installation()
    require(metadata(root) == d, "installation changed before sample")
    names = output_names(d["config"])
    owner = identity(root / RECEIPTS)
    before = read_receipts(root, d)
    files = {}
    for name in names:
        stamp = report_stamp(run / name)
        if stamp is not None:
            require(before.get(name) == stamp, f"{name} changed during sample")
            files[name] = stamp

    # Keep the incremental SQLite database in place. Reserve its name with
    # exclusive creation and track that inode even when a later step fails.
    db = run / "shadow.db"
    if db.name in names and db.name not in files:
        with db.open("xb") as f:
            created = os.fstat(f.fileno())
            stamp = report_stamp(db)
            require(stamp and stamp[:2] == [created.st_dev, created.st_ino],
                    "database changed during sample")
            files[db.name] = stamp
    reports = names - {db.name}

    def record_database():
        require(not run.is_symlink() and identity(run) == d["state"]["run"],
                "run directory changed during sample")
        if db.name in files:
            stamp = report_stamp(db)
            require(stamp and files[db.name][:2] == stamp[:2], "database changed during sample")
            files[db.name] = stamp

    def unchanged(name):
        require(not run.is_symlink() and identity(run) == d["state"]["run"]
                and report_stamp(run / name) == files.get(name),
                f"{name} changed during sample")

    try:
        created = {}
        with poll_stage(run, reports, created=created) as (stage, check_stage):
            try:
                result = collect_sample(root, d, stage, created)
            finally:
                record_database()
            check_stage()
            # A collector may be blocked on metrics or SQLite. Do not
            # publish after a change of program, policy or installation.
            same_installation()
            check_inventory(root, d, skip_runtime=d["private_runtime"])
            require({p.name for p in stage.iterdir()} == reports, "incomplete sample")
            for name in reports:
                require(name in created and report_stamp(stage / name) == created[name],
                        "changed staged report")
                unchanged(name)
            # Publish the Nexus feed last. Record each successful move separately
            # so a later failure cannot claim untouched reports or a foreign edit.
            for name in sorted(reports, key=lambda n: n == "feed.json"):
                src, dest = stage / name, run / name
                made = report_stamp(src)
                require(made is not None and made == created[name], "missing or changed staged report")
                same_installation()
                check_receipts(root, d, before, owner)
                unchanged(name)
                check_stage()
                if name in files:
                    src.replace(dest)
                else:
                    os.link(src, dest)
                    src.unlink()
                actual = report_stamp(dest)
                # Linking or renaming changes ctime, but not identity, size, mtime or SHA.
                require(actual and made[:4] == actual[:4] and made[5:] == actual[5:],
                        f"{name} changed during sample")
                files[name] = actual
        # A failed metrics endpoint still publishes a verified unavailable snapshot.
        require(result.pop("available", True), "metrics endpoint unavailable")
        return result
    finally:
        require(not run.is_symlink() and identity(run) == d["state"]["run"],
                "run directory changed during sample")
        same_installation()
        save_receipts(root, d, before, owner, files)


def collect_sample(root, d, out, created):
    def record(*names):
        for name in names:
            stamp = report_stamp(out / name)
            require(stamp is not None, "missing staged report")
            created[name] = stamp

    c = d["config"]
    py = interpreter(root, d)
    require(c["log"] or c["port"], "no input configured, use --log or --port at install")
    run = root / "run"
    results = dict(sampled=True, output=str(run))
    price = ["--group-hour", c["group_hour"], "--currency", c["currency"]] if c.get("group_hour") else []
    if c["log"]:
        log = Path(c["log"])
        require(log.is_file() and log.resolve() == log, "invalid or redirected input log")
        if "cold.json" in output_names(c):
            if c.get("spill_file"):
                spill = Path(c["spill_file"])
                if spill.is_file():
                    require(not spill.samefile(log), "spill file cannot be the input log")
        summaries = ("nexus.json", "summary.md", "summary.json")
        require(not any(os.path.lexists(out / n) for n in summaries), "occupied sample staging")
        try:
            run_module(root, py, "p0", ["--log", c["log"], "--meter", "--state-dir", run,
                                        "--out", out, *price], out)
        except subprocess.CalledProcessError:
            # P0 intentionally completes a diagnostic set before reporting an input error.
            if all(report_stamp(out / n) for n in summaries) and "log_error" in json.loads(
                    (out / "summary.json").read_bytes()):
                record(*summaries)
            raise
        record(*summaries)
        if "cold.json" in output_names(c):
            from kvshadow.cold import observe
            require(not os.path.lexists(out / "cold.json"), "occupied sample staging")
            report = observe(Path(c["log"]), c.get("spill_file"), out / "cold.json")
            record("cold.json")
            results["disk_evidence"] = report["disk_evidence"]
            results["log_modified"] = report["log_modified"]
            results["nvme_verified"] = report["nvme_verified"]
        if c["asset"]:
            from kvshadow.nexus import collect, read
            data = collect(c["asset"], read(out / "nexus.json"))
            payload = json.dumps(data, allow_nan=False)
            with (out / "feed.json").open("x", encoding="utf-8") as stream:
                stream.write(payload)
            record("feed.json")
    if c["port"]:
        name = f'live-{c["port"]}.json'
        require(not os.path.lexists(out / name), "occupied sample staging")
        run_module(root, py, "live", [c["port"], "--previous", run / name, *price], out)
        record(name)
        result = json.loads((out / name).read_text())
        results["available"] = result.get("status") == "observed"
    return results


def verify_engine(root, d):
    from kvshadow.native import probe

    if d["config"].get("vllm_python"):
        require(d.get("engine_check"), "missing import receipt, use matching release")
        require(probe(root, d["config"]) == d["engine_check"],
                "vLLM sources or interface changed since installation")


@contextlib.contextmanager
def stage_file(path, owned):
    """Claim only the inode we created, even after an interrupted write."""
    with path.open("xb") as f:
        try:
            yield f
        finally:
            try:
                f.flush()
            finally:
                st = os.fstat(f.fileno())
                owned[path] = (st.st_dev, st.st_ino, st.st_ctime_ns)


def stage_text(path, owned, text):
    with stage_file(path, owned) as f:
        f.write(text.encode("utf-8"))


def stage_runtime(runtime, destination, owned):
    """Stream the private interpreter without following or replacing links."""
    for here, dirs, files in os.walk(runtime, onerror=raise_walk):
        folder = destination / Path(here).relative_to(runtime)
        folder.mkdir()
        owned[folder] = identity(folder)
        for name in dirs:
            if (Path(here) / name).is_symlink():
                files.append(name)
        for name in files:
            src, dst = Path(here) / name, folder / name
            if src.is_symlink():
                target = os.readlink(src)
                require(not os.path.isabs(target) and src.resolve().is_relative_to(runtime),
                        "unexpected private runtime link")
                dst.symlink_to(target)
                owned[dst] = ("link", file_stamp(dst))
            else:
                require(src.is_file(), "unexpected private runtime object")
                with src.open("rb") as source, stage_file(dst, owned) as out:
                    shutil.copyfileobj(source, out, length=256 << 10)
                    if os.fstat(source.fileno()).st_mode & stat.S_IXUSR:
                        os.fchmod(out.fileno(), 0o700)


def stage_sources(stage, src, private, hardware, owned):
    """Create the initial tree exclusively, including on a partial copy."""

    def folder(path):
        if path == stage:
            return
        if path not in owned:
            folder(path.parent)
            path.mkdir()
            owned[path] = identity(path)
        else:
            require(not path.is_symlink() and identity(path) == owned[path], "staging directory replaced")

    def put(name, data, expected=None, executable=False):
        path = stage / name
        folder(path.parent)
        # Never truncate a file that arrived between two package copies.
        with stage_file(path, owned) as f:
            require(f.write(data) == len(data), "short installation write")
            if executable:
                os.fchmod(f.fileno(), 0o700)
        if expected is not None:
            require(sha(path) == expected, "source changed during installation")

    for name, expected in src.items():
        put(name, (BASE / name).read_bytes(), expected, name in ENTRY)
    if not private:
        put("interpreter", (sys.executable + "\n").encode())
    folder(stage / "run")
    if hardware:
        from kvshadow.hardware import MARKER
        put("kvshadow/" + MARKER.name, (hardware + "\n").encode())


def verify_copies(stage, owned):
    # os.walk must include run/, unexpected metadata and bytecode too.
    seen = set()
    for here, dirs, files in os.walk(stage, onerror=raise_walk):
        for name in dirs + files:
            path = Path(here) / name
            st = path.lstat()
            expected = owned.get(path)
            require(expected is not None and not path.is_mount() and
                    (stat.S_ISDIR(st.st_mode) and [st.st_dev, st.st_ino] == expected
                     or stat.S_ISLNK(st.st_mode) and st.st_nlink == 1
                     and expected == ("link", file_stamp(path))
                     or stat.S_ISREG(st.st_mode) and st.st_nlink == 1
                     and (st.st_dev, st.st_ino, st.st_ctime_ns) == expected),
                    "unexpected files during installation copy")
            seen.add(path)
    require(seen == owned.keys(), "staging files lost during installation copy")


def install(root, args):
    src = verify_release(BASE)
    runtime = args.bootstrap_runtime
    if root != BASE and os.path.lexists(BASE / MARK):
        # A second prefix must not adopt local changes as release files or
        # depend on an interpreter removed with the first installation.
        source = metadata(BASE)
        check_inventory(BASE, source)
        require(src == source["source"], "source installation changed")
        if source["private_runtime"] and Path(sys.base_prefix).resolve() == BASE / "python":
            runtime = BASE / "python"
    c = config(args)
    for path in (c["cache_root"], c["agent_dir"]):
        if path:
            require(not root.is_relative_to(path) and not Path(path).is_relative_to(root),
                    "engine data and sockets must be outside the installation")
    private = bool(runtime)
    if os.path.lexists(root):
        d = metadata(root)
        original = lifecycle_stamp(root, d)
        validate(root, d)
        require(d["source"] == src and d["config"] == c,
                "different release or configuration, use a separate prefix")
        if not args.dry_run:
            verify_engine(root, d)
        if c["systemd"]:
            check_timer(root, True)
            ctl("is-active", timer_paths(root)[1][0].name)
        if not args.dry_run or c["systemd"]:
            verify_instance(root, d, original, "repeat install")
        return dict(**status(root, d), changed=False)
    if c["systemd"]:
        check_timer(root, False)
    budget = reserve_check(root.parent, c, private)
    if args.dry_run:
        return dict(plan="install", **budget, private_runtime=private, config=c, changed=False)
    created = missing_dirs(root) if c["systemd"] else []
    stage = Path(tempfile.mkdtemp(dir=root.parent, prefix=".kv-stage-"))
    staged = identity(stage)
    sealed = None
    marker = None
    compiling = None
    copying = {}

    def verify_build():
        require(not stage.is_symlink() and not stage.is_mount() and identity(stage) == staged
                and not any(os.path.lexists(stage / path) for path in (MARK, RECEIPTS, "cache"))
                and identity(stage / "run") == run_id and not (stage / "run").is_symlink()
                and not (stage / "run").is_mount() and not any((stage / "run").iterdir()),
                "staging directory changed during compilation")
        require(inventory(stage) == compiling, "staging files changed during compilation")

    def verify_stage():
        require(not stage.is_symlink() and not stage.is_mount() and identity(stage) == staged,
                "staging directory changed")
        if marker is None:
            require(not os.path.lexists(stage / MARK) and file_stamp(stage / RECEIPTS) == sealed,
                    "staging metadata changed during engine probe")
        else:
            require(lifecycle_stamp(stage, d) == sealed and (stage / MARK).read_bytes() == marker,
                    "staging metadata changed")
        validate(stage, d)

    try:
        stage_sources(stage, src, private,
                      c["hardware"] if c["kv_policy"] == "native_nvme_only" else None, copying)
        verify_copies(stage, copying)
        native = []
        if c["native"] != "off" or c["wire_scan"] != "off":
            # Only compiler outputs explicitly reported by their build
            # step may join the manifest. Keep the private runtime out of
            # this small, temporary inventory.
            run_id = identity(stage / "run")
            compiling = inventory(stage)
            for builder, mode, outputs in (
                (build, c["native"], {"prefix": "kvshadow/prefix.so",
                                      "reader": "kvshadow/nvme/reader.so"}),
                (build_scanner, c["wire_scan"], {"wire_scan": "kvshadow/wire_scan.so"}),
            ):
                if mode == "off":
                    continue
                for name in builder(stage, mode):
                    path = outputs[name]
                    file = stage / path
                    require(path not in compiling and file.is_file() and file.resolve() == file
                            and file.stat().st_nlink == 1 and not file.is_mount(),
                            "unexpected compiler output")
                    compiling[path] = sha(file)
                    copying[file] = file_stamp(file)
                    native.append(name)
                verify_build()
            compiling = None
        if private:
            runtime = runtime.resolve()
            require(runtime == Path(sys.base_prefix).resolve() and runtime.name == "python",
                    "untrusted runtime path")
            stage_runtime(runtime, stage / "python", copying)
        if c["disk_mib"]:
            connector = tier(stage, root, c, copying)
        elif c["generation"]:
            from kvshadow import native as backend
            connector = backend.connector(c)
        if c["generation"]:
            stage_text(stage / "kv-transfer.json", copying, json.dumps(connector, indent=2) + "\n")
        if c["systemd"]:
            timer_files(stage, root, c, copying)
        d = dict(schema=SCHEMA, prefix=str(root), version=VERSION, uid=os.getuid(),
                 source=src, config=c, identity=identity(stage), private_runtime=private,
                 native=native, created_dirs=list(map(str, created)),
                 engine_check=None, tracks_outputs=True, state={"run": identity(stage / "run")})
        stage_text(stage / RECEIPTS, copying, json.dumps(dict(instance=d["identity"], files={})))
        if c["disk_mib"]:
            d["state"]["cache"] = identity(stage / "cache")
            d["arena"] = identity(stage / "cache/arena")
            d["cache_files"] = {n: identity(stage / "cache" / n)
                                for n in ("index.sqlite", "io.jsonl")}
        # Freeze the inventory before the subprocess. Neither success nor
        # failure permits adopting its extra files or deleting a local edit.
        verify_copies(stage, copying)
        d["files"] = inventory(stage)
        verify_copies(stage, copying)
        sealed = file_stamp(stage / RECEIPTS)
        copying = None
        if c["vllm_python"]:
            from kvshadow.native import probe

            d["engine_check"] = probe(stage, c)
            verify_stage()
        data = (json.dumps(d, sort_keys=True) + "\n").encode()
        with (stage / MARK).open("xb") as f:
            f.write(data)
        marker = data
        sealed = lifecycle_stamp(stage, d)
        self_test(stage, interpreter(stage, d))
        verify_stage()
        require(not os.path.lexists(root), "prefix changed during staging")
        original = sealed
        stage.rename(root)
        try:
            if c["systemd"]:
                enable(root, created, lambda: verify_timer_install(root, d, original))
        except BaseException:
            # systemctl can take many seconds. Recheck the same installation
            # and its inventory before putting it back on the cleanup path.
            with instance_lock(root, fcntl.LOCK_EX):
                verify_timer_install(root, d, original)
                require(not any(os.path.lexists(link) for link, _ in timer_paths(root)),
                        "unit remains after timer setup")
                require(not os.path.lexists(stage), "staging path reused during timer setup")
                root.rename(stage)
            raise
        return dict(**status(root, d), changed=True)
    finally:
        if (stage.is_dir() and not stage.is_symlink() and not stage.is_mount()
                and identity(stage) == staged):
            if copying is not None:
                verify_copies(stage, copying)
            if compiling is not None:
                verify_build()
            if sealed is not None:
                verify_stage()
            shutil.rmtree(stage)


def identity(path):
    st = path.stat()
    return [st.st_dev, st.st_ino]


@contextlib.contextmanager
def instance_lock(root, mode):
    # Separate from the short lifecycle lock on the parent. Readers can run
    # concurrently with sample, doctor and commands for other installations.
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("installation busy, drain active commands before uninstall") from None
        require(os.path.samestat(os.fstat(fd), root.lstat()), "installation replaced")
        yield
    finally:
        os.close(fd)


@contextlib.contextmanager
def foreground():
    os.umask(0o077)
    sys.path.insert(0, str(BASE))
    if os.path.lexists(BASE / MARK):
        with instance_lock(BASE, fcntl.LOCK_SH):
            check_inventory(BASE, metadata(BASE))
            yield
    else:
        require((BASE / "tools/package_release.py").is_file() or (BASE / "SHA256SUMS").is_file(),
                "missing installation metadata")
        if os.path.lexists(BASE / "SHA256SUMS"):
            verify_release(BASE)
        yield


def uninstall(root, d, dry):
    with contextlib.ExitStack() as stack:
        stack.enter_context(instance_lock(root, fcntl.LOCK_EX))
        require(identity(root) == d["identity"], "installation replaced")
        original = lifecycle_stamp(root, d)
        require(metadata(root) == d, "installation changed before uninstall")
        if d["config"]["disk_mib"]:
            fd = stack.enter_context((root / "cache/arena").open("rb"))
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("KV arena in use, detach the tier before uninstall") from None
            for suffix in ("-shm", "-wal", "-journal"):
                require(not os.path.lexists(root / "cache" / ("index.sqlite" + suffix)),
                        "unresolved SQLite sidecars, check shutdown before uninstall")
        attached = d["config"]["systemd"] and timer_attached(root)
        if dry:
            return dict(plan="uninstall", changed=False, **status(root, d))
        if attached:
            disable(root, d, original)
        validate(root, d)
        require(metadata(root) == d and lifecycle_stamp(root, d) == original,
                "installation changed during uninstall")
        # Never traverse or delete any directory recorded in input flags or KV config.
        # The directory inode, owner, inventory, mounts and mutable file types were checked.
        require(shutil.rmtree.avoids_symlink_attacks, "safe recursive removal unavailable")
        shutil.rmtree(root)
    return dict(installed=False, changed=True)


class CliParser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, allow_abbrev=False, **kwargs)
        # An agent must never silently override a path, budget or price.
        # Register the default store action for every parser, including
        # options added through a mutually exclusive argument group.
        self.register("action", None, UniqueOption)
        self.register("action", "store_true", UniqueFlag)

    def error(self, message):
        # Never echo untrusted option values into the agent's logs.
        print(json.dumps(dict(ok=False, error="invalid_arguments")))
        self.exit(2)


class UniqueOption(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if option_string is not None:
            seen = "_seen_" + self.dest
            if getattr(namespace, seen, False):
                parser.error("duplicate option")
            setattr(namespace, seen, True)
        setattr(namespace, self.dest, values)


class UniqueFlag(UniqueOption):
    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, default=False, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, True, option_string)


def parser():
    p = CliParser(description=__doc__)
    p.add_argument("--bootstrap-runtime", type=Path, help=argparse.SUPPRESS)
    cmds = p.add_subparsers(dest="action", required=True)
    control = cmds.add_parser("control", help="process trusted JSONL from stdin")
    control.add_argument("config", type=Path)
    control.add_argument("--dispatch", action="store_true", help="allow local Agent hints")
    control.add_argument("--nexus-dir", type=Path, help="publish final request choices")
    route = cmds.add_parser("route", help="answer local Nexus routing queries")
    route.add_argument("directory", type=Path)
    sink = cmds.add_parser("agent-sink", help="receive V6 shadow requests and feedback")
    sink.add_argument("directory", type=Path)
    sink.add_argument("--binary", required=True, type=Path)
    sink.add_argument("--tokenizer", required=True, type=Path)
    sink.add_argument("--sha256", required=True)
    sink.add_argument("--model", required=True)
    sink.add_argument("--drain-seconds", type=int, default=10)
    readback = cmds.add_parser("readback", help="verify a disposable vLLM file tier in isolation")
    readback.add_argument("--vllm-python", type=Path, required=True)
    readback.add_argument("--vllm-root", type=Path)
    readback.add_argument("--vllm-sha256", required=True)
    readback.add_argument("--native-reference", type=Path,
                          help="also require a matching trusted native-only five-group JSON trace")
    verify = cmds.add_parser("verify-readback", help="compare a trusted CLI receipt offline")
    verify.add_argument("--vllm-sha256", required=True)
    verify.add_argument("--native-reference", type=Path, required=True)
    source = cmds.add_parser("verify-source", help="compare source-only evidence offline")
    source.add_argument("--native-reference", type=Path, required=True)
    cmds.add_parser("benefit", help="analyse paired JSON from stdin")
    hints = cmds.add_parser("hint-config", help="derive read-only hint overlay from stdin")
    hints.add_argument("--agent-dir", type=Path, required=True)
    hints.add_argument("--generation", help="storage digest if absent from the tier")
    hints.add_argument("--hardware", choices=["auto", "gb10"], default="auto")
    for cmd in ("install", "uninstall", "status", "doctor", "sample"):
        sub = cmds.add_parser(cmd, aliases=["unstall"] if cmd == "uninstall" else [])
        default = BASE if os.path.lexists(BASE / MARK) else Path.home() / ".kv-shadow"
        sub.add_argument("--prefix", type=Path, default=default)
        if cmd in ("install", "uninstall"):
            sub.add_argument("--dry-run", action="store_true")
        if cmd == "install":
            src = sub.add_mutually_exclusive_group()
            src.add_argument("--log", type=Path, help="read dsgb10 rank 0 log")
            src.add_argument("--port", type=int, help="read loopback vLLM metrics")
            sub.add_argument("--asset", type=Path, help="emit Nexus v1 file for --log")
            sub.add_argument("--hardware", choices=["auto", "gb10"], default="auto",
                             help="GB10 permits only engine-owned NVMe and observation")
            sub.add_argument("--spill-file", type=Path,
                             help="optional native file for allocation and device metadata only")
            sub.add_argument("--interval", type=int, default=120)
            sub.add_argument("--systemd", action="store_true", help="user observation timer")
            sub.add_argument("--native", choices=["auto", "off", "required"], default="auto")
            sub.add_argument("--wire-scan", choices=["auto", "off", "required"], default="off",
                             help="optional C11 JSON vector validation for control only")
            sub.add_argument("--manifest", type=Path, help="opt-in vLLM tier identity")
            sub.add_argument("--backend", choices=["auto", "observe", "cpu", "fs", "gds", "arena"],
                             default="auto")
            sub.add_argument("--cache-root", type=Path, help="engine-owned private filesystem root")
            sub.add_argument("--agent-dir", type=Path, help="private directory for Agent hint socket")
            sub.add_argument("--cache-decode", action="store_true", help="also save decode blocks")
            sub.add_argument("--gds-verified", action="store_true", help="operator verified GDS support")
            sub.add_argument("--group-hour", type=float, help="whole replica group hourly cost")
            sub.add_argument("--currency")
            sub.add_argument("--cpu-mib", type=int, default=0)
            sub.add_argument("--disk-mib", type=int, default=0)
            sub.add_argument("--vllm-python", type=Path, help="check existing host engine imports")
            sub.add_argument("--vllm-sha256", help="expected vLLM offload source digest")
            sub.add_argument("--vllm-root", type=Path, help="trusted source tree containing vllm/")
    return p


def main(args):
    os.umask(0o077)
    sys.path.insert(0, str(BASE))
    if not os.path.lexists(BASE / MARK):
        require(not os.path.lexists(BASE / RECEIPTS) and not os.path.lexists(BASE / "interpreter")
                and ((BASE / "tools/package_release.py").is_file() or (BASE / "SHA256SUMS").is_file()),
                "missing installation metadata or release manifest")
    given = args.prefix.expanduser()
    require(given.is_absolute() and given.name and ".." not in given.parts, "use absolute prefix")
    root = given.parent.resolve(strict=True) / given.name
    require(not root.is_symlink() and root != Path.home().resolve(), "unsafe prefix")
    require(not any(os.path.lexists(p / MARK) for p in root.parents), "nested installation")
    require(root.parent.is_dir(), "prefix parent must exist")
    with contextlib.ExitStack() as stack:
        # Directory lock leaves no lock file. Never wait for a concurrent install or sample.
        fd = os.open(root.parent, os.O_RDONLY | os.O_DIRECTORY)
        stack.callback(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "install":
            if root != BASE and os.path.lexists(BASE / MARK):
                stack.enter_context(instance_lock(BASE, fcntl.LOCK_SH))
            return root, install(root, args)
        if not os.path.lexists(root):
            require(args.action in ("status", "uninstall", "unstall"), "not installed")
            return root, dict(installed=False, changed=False)
        d = metadata(root)
        validate(root, d, full=args.action != "sample")
        if args.action in ("uninstall", "unstall"):
            return root, uninstall(root, d, args.dry_run)
        if args.action == "sample":
            return root, sample(root, d)
        if args.action == "doctor":
            original = lifecycle_stamp(root, d)
            if d["config"]["generation"]:
                from kvshadow.hardware import require_tier
                require_tier()
            self_test(root, interpreter(root, d))
            verify_engine(root, d)
            if d["config"]["systemd"]:
                check_timer(root, True)
                ctl("is-active", timer_paths(root)[1][0].name)
            verify_instance(root, d, original, "doctor")
        return root, status(root, d)


def external_directory(path):
    from kvshadow.native import private_dir
    root = private_dir(path)
    require(not root.is_relative_to(BASE) and not BASE.is_relative_to(root)
            and not any(os.path.lexists(p / MARK) for p in (root, *root.parents)),
            "use a dedicated directory outside the installation")
    return root


def listener(args):
    root = external_directory(args.directory)

    def notify(state, **counts):
        print(json.dumps(dict(ok=state != "timed_out", action=args.action,
                              state=state, **counts)), flush=True)

    if args.action == "route":
        from kvshadow.route import Server
        with Server(root) as server:
            server.run(notify)
        notify("stopped")
    else:
        from kvshadow.agent_sink import serve
        require(args.binary.is_absolute() and args.binary.is_file()
                and os.access(args.binary, os.X_OK) and args.tokenizer.is_absolute()
                and args.tokenizer.is_file() and args.model and re.fullmatch("[a-f0-9]{64}", args.sha256)
                and 1 <= args.drain_seconds <= 600, "invalid V6 configuration")
        state, pending = serve(root, args.binary, args.tokenizer, args.sha256, args.model,
                               notify=notify, drain_seconds=args.drain_seconds)
        notify(state, pending=pending)
        if state == "timed_out":
            sys.exit(1)


def run_foreground(args):
    if args.action == "control":
        from kvshadow.control import stream
        from kvshadow.hardware import restricted
        if args.nexus_dir is not None:
            external_directory(args.nexus_dir)
        scanner = None
        if os.path.lexists(BASE / MARK) and "wire_scan" in metadata(BASE)["native"] and not restricted():
            from kvshadow.wire import load_scanner
            scanner = load_scanner(BASE / "kvshadow/wire_scan.so")
        stream(args, sys.stdin.buffer, scanner=scanner)
    elif args.action in ("route", "agent-sink"):
        listener(args)
    elif args.action == "readback":
        from kvshadow.engine import run_check

        result = run_check(BASE, args.vllm_python, args.vllm_root, args.vllm_sha256,
                           "readback", reference=args.native_reference)
        print(json.dumps(dict(ok=True, action="readback", **result), allow_nan=False))
    elif args.action == "verify-readback":
        from kvshadow.engine import verify_receipt

        result = verify_receipt(sys.stdin.buffer.read(4097), args.native_reference, args.vllm_sha256)
        print(json.dumps(dict(ok=True, action=args.action, **result), allow_nan=False))
    elif args.action == "verify-source":
        from kvshadow.source_check import compare_source

        result = compare_source(sys.stdin.buffer.read(4097), args.native_reference)
        print(json.dumps(dict(ok=True, action=args.action, **result), allow_nan=False))
    elif args.action == "hint-config":
        from kvshadow.hardware import detect, require_tier
        from kvshadow.native import add_hints, private_dir
        require_tier(detect(args.hardware))
        raw = sys.stdin.buffer.read(262145)
        require(len(raw) <= 262144, "oversize configuration")
        from kvshadow.wire import parse
        result = add_hints(parse(raw), private_dir(args.agent_dir), args.generation)
        print(json.dumps(result, allow_nan=False))
    else:
        from kvshadow.benefit import report
        from kvshadow.wire import parse
        raw = sys.stdin.buffer.read((4 << 20) + 1)
        require(len(raw) <= 4 << 20, "oversize evidence")
        print(json.dumps(report(parse(raw)), allow_nan=False))
    sys.stdout.flush()


if __name__ == "__main__":
    args = parser().parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    try:
        if args.action in ("control", "benefit", "hint-config", "route", "agent-sink",
                           "readback", "verify-readback", "verify-source"):
            with foreground():
                run_foreground(args)
            sys.exit(0)
        root, result = main(args)
        print(json.dumps(dict(ok=True, action=args.action, prefix=str(root), **result)))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError,
            OverflowError, sqlite3.Error, subprocess.SubprocessError, RuntimeError) as e:
        print(json.dumps(dict(ok=False, action=args.action, error=str(e))))
        sys.exit(1)
